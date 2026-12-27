// =============================================================================
// File: verify.rs
// Description: Group 22's words on a served model: `verify_rows` checks one run of proposed tokens on each of several
//              seats in one engine pass, and `commit_verified` keeps a prefix of each.
// Example: let rows = served.verify_rows(&runs, output_bytes)?; served.commit_verified(&[(slot, kept)])?;
// =============================================================================

//! A verified seat is **pending** until its commit: every word naming it but `commit_verified` and `release_seat` is
//! refused `BUSY`. Its cache holds `first + len` positions meanwhile; the commit cuts the pool's blocks back to
//! `first + kept`, and the engine replays the kept rows over the real recurrent state (see
//! `crate::engine::Engine::commit_verified`).
//!
//! **Verify lanes.** A recurrent engine holds the lanes its limits name (`EngineLimits::verify_lanes`, allocated at the
//! seal): each run of more than one token holds one from its verify to its commit or release. With no lane the model
//! was planned never to verify and the word is refused `UNSUPPORTED` by name; runs that would hold more lanes than
//! there are are refused `BUSY` before anything moves, and a smaller call is served once a lane is free.

use std::time::Instant;

use tenta_device::plugin::repr::{
    DraftProposalRepr, GreedyPickRepr, SampledPickRepr, SamplingParamsRepr, SpeculativePickRepr,
};

use super::{ServedModel, StepEngine, engine_failed, index, malformed, position};
use crate::engine::{
    SpeculativeRun, StepRow, VERIFY_MAX_TOKENS, VERIFY_PASS_ROWS, VERIFY_SAVED_SETS,
};
use crate::plugin::error::{NvidiaHandleKind, NvidiaRefusal, NvidiaResult};

/// One run as the word names it.
pub(crate) struct RunIn {
    pub slot: u32,
    pub first: u64,
    pub tokens: Vec<u32>,
}

/// **What a verify answers**: the rows of kind 0, then the picks of each other kind, each in run order.
pub(crate) struct VerifyAnswer {
    pub rows: Vec<f32>,
    pub greedy: Vec<GreedyPickRepr>,
    pub sampled: Vec<SampledPickRepr>,
    pub speculative: Vec<SpeculativePickRepr>,
}

impl<E: StepEngine> ServedModel<E> {
    /// **The rows one verify call takes on this model** (ABI 84): the engine's, no more than one pass carries, and never
    /// below the ABI's default (an engine whose pass carries fewer refuses the rows past it, as it always did).
    pub(crate) fn verify_call_rows(&self) -> usize {
        self.engine
            .verify_call_rows()
            .min(self.max_rows)
            .max(VERIFY_PASS_ROWS)
    }

    /// **The word's answer** (ABI 84, `verify_call_rows`): zero for the default, else the rows.
    pub(crate) fn verify_call_rows_answer(&self) -> u64 {
        match self.verify_call_rows() {
            VERIFY_PASS_ROWS => 0,
            rows => rows as u64,
        }
    }

    /// Refuses `BUSY` a word that names a verify-pending seat.
    pub(super) fn not_pending(&self, seat: usize) -> NvidiaResult<()> {
        self.not_verifying(seat)?;
        // a seat a group 44 move holds takes no word that would change what its copies read or write
        self.transfers
            .admit_not_moving(u32::try_from(seat).map_err(|_| NvidiaRefusal::TooLarge)?)?;
        if self.holds_chained(seat) {
            return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Model));
        }
        Ok(())
    }

    /// Refuses a seat with a verified run waiting for its commit (group 22).
    pub(super) fn not_verifying(&self, seat: usize) -> NvidiaResult<()> {
        if self.pending.contains_key(&seat) {
            return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Model));
        }
        Ok(())
    }

    /// **`verify_rows`**: the logits row of every token of every run, in run order then token order (`output_bytes`
    /// is the room of the destination, which must hold every row). Everything is admitted before the first seat
    /// moves; afterwards each named seat holds `first + len` positions and is pending.
    pub(crate) fn verify_rows(
        &mut self,
        runs: &[RunIn],
        output_bytes: usize,
    ) -> NvidiaResult<Vec<f32>> {
        let kinds = vec![0u8; runs.len()];
        let params = vec![SamplingParamsRepr::default(); runs.len()];
        Ok(self
            .verify_kinds(runs, &kinds, &params, &[], output_bytes)?
            .rows)
    }

    /// **`verify_greedy`** (ABI 33, ADR-0063): [`Self::verify_rows`] with a flag a run. Every row of a run flagged `1`
    /// answers the greedy pick of its logits row (`GreedyPickRepr::of_row`; made on the card by an engine that makes
    /// them there, over the rows read otherwise) and the row never crosses; the rows of the other runs come back as
    /// `verify_rows`' do. The seats move exactly as `verify_rows` moves them (verify-pending).
    pub(crate) fn verify_greedy(
        &mut self,
        runs: &[RunIn],
        flags: &[u8],
        output_bytes: usize,
    ) -> NvidiaResult<(Vec<f32>, Vec<GreedyPickRepr>)> {
        if flags.len() != runs.len() || flags.iter().any(|flag| *flag > 1) {
            return Err(malformed("one flag, zero or one, a run"));
        }
        let params = vec![SamplingParamsRepr::default(); runs.len()];
        let answer = self.verify_kinds(runs, flags, &params, &[], output_bytes)?;
        Ok((answer.rows, answer.greedy))
    }

    /// **`verify_sampled`** (ABI 45, group 42): [`Self::verify_greedy`] with a kind a run. Every row of a run of kind
    /// `2` answers its sampled pick (`SampledPickRepr::of_row` under the run's parameters, the generator counter moved
    /// on by the row's index in the run; drawn on the card by an engine that draws there, over the rows read otherwise)
    /// and the row never crosses. The seats move exactly as `verify_rows` moves them.
    pub(crate) fn verify_sampled(
        &mut self,
        runs: &[RunIn],
        kinds: &[u8],
        params: &[SamplingParamsRepr],
        output_bytes: usize,
    ) -> NvidiaResult<(Vec<f32>, Vec<GreedyPickRepr>, Vec<SampledPickRepr>)> {
        if kinds.len() != runs.len()
            || params.len() != runs.len()
            || kinds.iter().any(|kind| *kind > 2)
        {
            return Err(malformed("one kind, zero to two, and one record a run"));
        }
        let answer = self.verify_kinds(runs, kinds, params, &[], output_bytes)?;
        Ok((answer.rows, answer.greedy, answer.sampled))
    }

    /// **`verify_speculative`** (ABI 46, group 42): [`Self::verify_sampled`] with runs of kind `3`, whose rows each judge the token
    /// after them by the next record of `proposals` (`SpeculativePickRepr::of_row`), a run's last row none.
    pub(crate) fn verify_speculative(
        &mut self,
        runs: &[RunIn],
        kinds: &[u8],
        params: &[SamplingParamsRepr],
        proposals: &[DraftProposalRepr],
        output_bytes: usize,
    ) -> NvidiaResult<VerifyAnswer> {
        let judged = runs.iter().zip(kinds).filter(|(_, kind)| **kind == 3);
        let owed: usize = judged
            .map(|(run, _)| run.tokens.len().saturating_sub(1))
            .sum();
        if kinds.len() != runs.len()
            || params.len() != runs.len()
            || kinds.iter().any(|kind| *kind > 3)
            || proposals.len() != owed
        {
            return Err(malformed(
                "one kind, zero to three, one record a run and a proposal a drafted token",
            ));
        }
        self.verify_kinds(runs, kinds, params, proposals, output_bytes)
    }

    fn verify_kinds(
        &mut self,
        runs: &[RunIn],
        kinds: &[u8],
        params: &[SamplingParamsRepr],
        proposals: &[DraftProposalRepr],
        output_bytes: usize,
    ) -> NvidiaResult<VerifyAnswer> {
        if runs.is_empty() {
            return Err(NvidiaRefusal::Empty);
        }
        if self.verify_lanes == Some(0) {
            return Err(NvidiaRefusal::VerifyNotPlanned);
        }
        let total: usize = runs.iter().map(|r| r.tokens.len()).sum();
        if total > self.verify_call_rows() {
            return Err(malformed(
                "a verify call of more rows than the model's verify_call_rows",
            ));
        }
        if total > self.max_rows {
            return Err(malformed(
                "a verify call of more rows than one pass carries",
            ));
        }
        let row_flags: Vec<u8> = runs
            .iter()
            .zip(kinds)
            .flat_map(|(run, kind)| std::iter::repeat_n(*kind, run.tokens.len()))
            .collect();
        // a run's sampled rows draw at its counter moved on by the row's index
        let row_params: Vec<SamplingParamsRepr> = runs
            .iter()
            .zip(params)
            .flat_map(|(run, entry)| (0..run.tokens.len() as u64).map(|row| entry.at_row(row)))
            .collect();
        // a run's judged rows take the next proposals, its last row none
        let mut next_proposal = proposals.iter();
        let row_proposals: Vec<Option<DraftProposalRepr>> = runs
            .iter()
            .zip(kinds)
            .flat_map(|(run, kind)| {
                let last = run.tokens.len().saturating_sub(1);
                (0..run.tokens.len()).map(move |row| *kind == 3 && row < last)
            })
            .map(|judges| judges.then(|| next_proposal.next().copied()).flatten())
            .collect();
        let carried = row_flags.iter().filter(|flag| **flag == 0).count();
        let needed = self
            .row_bytes()
            .checked_mul(carried)
            .ok_or(NvidiaRefusal::TooLarge)?;
        if needed > output_bytes {
            return Err(malformed("verify rows wider than the output window"));
        }
        let mut reaches: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
        let mut engine_runs = Vec::with_capacity(runs.len());
        let mut undrafted = Vec::new();
        for run in runs {
            let seat = index(run.slot)?;
            self.seats.admit(seat)?;
            self.not_pending(seat)?;
            if reaches.iter().any(|&(other, _)| other == seat) {
                return Err(malformed("a verify call that names one seat twice"));
            }
            if run.tokens.is_empty() || run.tokens.len() > VERIFY_MAX_TOKENS {
                return Err(malformed("a run of one to 32 tokens"));
            }
            // the staged seat's pass reads the tier layer by layer and verifies no run (decision 8, AMD's wait)
            if run.tokens.len() > 1 && self.seats.staged_seat() == Some(seat) {
                return Err(NvidiaRefusal::VerifyStaged { seat });
            }
            if run.tokens.len() > 1 && !self.engine.state_drafts(seat) {
                undrafted.push(seat);
            }
            let first = position(run.first)?;
            if first != self.seats.held(seat) {
                return Err(malformed("a run that does not start where its seat stands"));
            }
            self.seats.admit_ring_step(seat, first, run.tokens.len())?;
            let reach = first
                .checked_add(run.tokens.len())
                .filter(|reach| *reach <= self.seats.window())
                .ok_or_else(|| malformed("positions past the workspace's window"))?;
            self.admit_pass_room(first, run.tokens.len())?;
            if run
                .tokens
                .iter()
                .any(|token| *token as usize >= self.vocabulary)
            {
                return Err(malformed("a token outside the vocabulary"));
            }
            reaches.push((seat, reach));
            engine_runs.push(SpeculativeRun {
                slot: run.slot,
                first: u32::try_from(first).map_err(|_| NvidiaRefusal::TooLarge)?,
                tokens: run.tokens.clone(),
            });
        }
        // a run of more than one row takes its seat's verify shadow
        let shadows: Vec<usize> = engine_runs
            .iter()
            .filter(|run| run.tokens.len() > 1)
            .map(|run| run.slot as usize)
            .collect();
        // **an undrafted seat verifies a run only in room nobody is promised** (the series review's H2; ADR-0013 amendment of
        // 2026-12-26): `P` holds no shadow for it, so a run of more than one token (a prompt lookup's draft) answers the
        // ordinary `BUSY` before any block is admitted where the budget has none, nothing is given for it, and the host
        // steps its tokens plain; a run of one token is a step and runs
        if let Some(&seat) = undrafted.first()
            && !self.undrafted_runs_have_room(&undrafted)
        {
            return Err(NvidiaRefusal::VerifyUndrafted { seat });
        }
        // a pass whose runs of more than one token wait for their commits keeps its saved set
        let mut waiting: Vec<u64> = self
            .pending
            .values()
            .filter(|&&(_, len, _)| len > 1)
            .map(|&(_, _, pass)| pass)
            .collect();
        waiting.sort_unstable();
        waiting.dedup();
        if waiting.len() >= VERIFY_SAVED_SETS {
            return Err(NvidiaRefusal::VerifyPassesPending {
                sets: VERIFY_SAVED_SETS,
            });
        }
        if let Some(lanes) = self.verify_lanes {
            let held = self
                .pending
                .values()
                .filter(|&&(_, len, _)| len > 1)
                .count();
            let wanted = runs.iter().filter(|run| run.tokens.len() > 1).count();
            if held + wanted > lanes {
                return Err(NvidiaRefusal::VerifyLanesFull { lanes });
            }
        }
        if self.images.is_some() {
            let rows: Vec<crate::engine::StepRow> = engine_runs
                .iter()
                .flat_map(|run| {
                    run.tokens.iter().zip(run.first..).map(|(token, position)| {
                        crate::engine::StepRow {
                            slot: run.slot,
                            token: *token,
                            position,
                        }
                    })
                })
                .collect();
            self.precheck_images(&[&rows], &[], true)?;
        }
        self.admit_blocks(&reaches)?;
        // the shadows' maps are admitted with the pages
        self.admit_state_records(&reaches, &shadows)?;
        let ring_runs: Vec<(usize, usize, usize)> = engine_runs
            .iter()
            .zip(&reaches)
            .map(|(run, &(seat, reach))| (seat, run.first as usize, reach))
            .collect();
        self.admit_rings(&ring_runs)?;
        // **the shadows are taken here, last, and not counted alone**: a shortage met inside the pass ends the requests it
        // carried, and met here it is the ordinary `BUSY` the host answers with a shorter round or a plain one. A seat alone
        // is mapped before them (a batch is by its admission), so no room of its blocks is asked behind them either
        if let ([(seat, reach)], true) = (reaches.as_slice(), self.seats.card_spills()) {
            self.seats.map_and_rows(*seat, *reach)?;
        }
        if !self
            .engine
            .take_verify_shadows(&shadows)
            .map_err(engine_failed("engine-verify-shadows"))?
        {
            let maps = self.engine.state_takes_map_bytes(shadows.len());
            self.name_state_short(maps);
            return Err(NvidiaRefusal::RecordsShort {
                bytes: self
                    .bytes_still_short(maps)
                    .max(self.engine.one_budget_shadow_record()),
                need: "state",
            });
        }
        let seats: Vec<usize> = reaches.iter().map(|&(seat, _)| seat).collect();
        let started = Instant::now();
        let answer = self.run(&seats, |served| {
            for &(seat, reach) in &reaches {
                served.prepare(seat, reach, false)?;
            }
            // a verify run may be rolled back to its own first row: its mark stands there
            let marks = served
                .seats
                .take_marks(engine_runs.iter().zip(&reaches).map(|(run, &(seat, _))| {
                    (
                        seat,
                        tenta_pool_runtime::next_pass_first(
                            run.first as usize,
                            run.tokens.len(),
                            true,
                        ),
                    )
                }));
            let verify_rows: Vec<crate::engine::StepRow> = engine_runs
                .iter()
                .flat_map(|run| {
                    run.tokens.iter().zip(run.first..).map(|(token, position)| {
                        crate::engine::StepRow {
                            slot: run.slot,
                            token: *token,
                            position,
                        }
                    })
                })
                .collect();
            served.stepped(&verify_rows, true, |engine| {
                engine.verify_step(&engine_runs)
            })?;
            // one page-locked copy of every row carried (the step word's road, `logits_into`: the rows of a 16-token verify
            // read a row at a time took 8 ms on a 4090), the same bits; an engine that cannot read them so reads them a
            // row at a time. A row of kind 1 or 2 is picked on the card where the engine picks there and never read.
            let vocabulary = served.vocabulary;
            let wanted: Vec<usize> = (0..total).filter(|at| row_flags[*at] == 0).collect();
            let picked: Vec<usize> = (0..total).filter(|at| row_flags[*at] != 0).collect();
            let mut logits = vec![0.0f32; carried * vocabulary];
            let greedy_on_card = if row_flags.contains(&1) {
                served
                    .engine
                    .greedy_picks(total)
                    .map_err(engine_failed("engine-greedy-picks"))?
            } else {
                None
            };
            let drawn_rows: Vec<(u32, SamplingParamsRepr)> = (0..total)
                .filter(|at| row_flags[*at] == 2)
                .map(|at| (at as u32, row_params[at]))
                .collect();
            let sampled_on_card = if drawn_rows.is_empty() {
                None
            } else {
                served
                    .engine
                    .sampled_picks(&drawn_rows)
                    .map_err(engine_failed("engine-sampled-picks"))?
            };
            let judged_rows: Vec<(u32, SamplingParamsRepr, Option<DraftProposalRepr>)> = (0..total)
                .filter(|at| row_flags[*at] == 3)
                .map(|at| (at as u32, row_params[at], row_proposals[at]))
                .collect();
            let judged_on_card = if judged_rows.is_empty() {
                None
            } else {
                served
                    .engine
                    .speculative_picks(&judged_rows)
                    .map_err(engine_failed("engine-speculative-picks"))?
            };
            let read_picked = (row_flags.contains(&1) && greedy_on_card.is_none())
                || (!drawn_rows.is_empty() && sampled_on_card.is_none())
                || (!judged_rows.is_empty() && judged_on_card.is_none());
            served.name_host_draws(
                if sampled_on_card.is_none() {
                    drawn_rows.len()
                } else {
                    0
                },
                if judged_on_card.is_none() {
                    judged_rows.len()
                } else {
                    0
                },
            );
            let mut scratch = Vec::new();
            if !read_picked {
                if !wanted.is_empty() {
                    let mut rows: Vec<&mut [f32]> = logits.chunks_mut(vocabulary).collect();
                    served
                        .engine
                        .logits_rows_into(&wanted, &mut rows)
                        .map_err(engine_failed("engine-logits-rows"))?;
                }
            } else {
                scratch = vec![0.0f32; picked.len() * vocabulary];
                let batched = {
                    let mut rows: Vec<&mut [f32]> = Vec::with_capacity(total);
                    let mut carried_rows = logits.chunks_mut(vocabulary);
                    let mut spare = scratch.chunks_mut(vocabulary);
                    for flag in &row_flags {
                        let slot = if *flag != 0 {
                            spare.next()
                        } else {
                            carried_rows.next()
                        };
                        rows.extend(slot);
                    }
                    served.engine.logits_into(&mut rows)
                };
                if batched.is_err() {
                    logits.clear();
                    scratch.clear();
                    for (at, flag) in row_flags.iter().enumerate() {
                        let row = served.read_row(at)?;
                        if *flag != 0 {
                            scratch.extend(row);
                        } else {
                            logits.extend(row);
                        }
                    }
                }
            }
            let record = |words: [u32; 4]| GreedyPickRepr {
                token: words[0],
                candidates: words[1],
                value: words[2],
                reserved: words[3],
            };
            let mut records = Vec::new();
            let mut draws = Vec::new();
            let mut judged = Vec::new();
            let (mut next_drawn, mut next_scratch) = (0, 0);
            for (at, flag) in row_flags.iter().enumerate() {
                if *flag == 0 {
                    continue;
                }
                let row = scratch.chunks(vocabulary).nth(next_scratch);
                if read_picked {
                    next_scratch += 1;
                }
                if *flag == 1 {
                    records.push(match (&greedy_on_card, row) {
                        (Some(all), _) => record(all[at]),
                        (None, Some(row)) => GreedyPickRepr::of_row(row),
                        (None, None) => return Err(malformed("a pick without its row")),
                    });
                } else if *flag == 3 {
                    judged.push(match (&judged_on_card, row) {
                        (Some(all), _) => all[judged.len()],
                        (None, Some(row)) => SpeculativePickRepr::of_row(
                            row,
                            &row_params[at],
                            row_proposals[at].as_ref(),
                        ),
                        (None, None) => return Err(malformed("a pick without its row")),
                    });
                } else {
                    draws.push(match (&sampled_on_card, row) {
                        (Some(all), _) => {
                            let [token, candidates, rounds, reserved] = all[next_drawn];
                            SampledPickRepr {
                                token,
                                candidates,
                                draws: rounds,
                                reserved,
                            }
                        }
                        (None, Some(row)) => SampledPickRepr::of_row(row, &row_params[at]),
                        (None, None) => return Err(malformed("a pick without its row")),
                    });
                    next_drawn += 1;
                }
            }
            let answer = VerifyAnswer {
                rows: logits,
                greedy: records,
                sampled: draws,
                speculative: judged,
            };
            Ok((answer, marks))
        });
        let (answer, marks) = match answer {
            Ok(answer) => answer,
            Err(error) => {
                for run in &engine_runs {
                    self.engine.cancel_verify(run.slot);
                }
                self.engine.give_verify_shadows(&shadows);
                return Err(error);
            }
        };
        // **each run's next draft, as its greedy or its judged picks name it** (the shared plan's `expect_run`: a refused
        // token's row picks another): the round's first ask drafts every such seat in one pass; a run of rows read or drawn
        // names none
        // (a record with no candidate is no token: the shared walk stops at it and anchors nothing)
        let mut greedy = answer.greedy.iter();
        let mut judged = answer.speculative.iter();
        for (run, kind) in engine_runs.iter().zip(kinds) {
            let rows = run.tokens.len();
            let picks: Option<Vec<u32>> = match *kind {
                1 => Some(
                    greedy
                        .by_ref()
                        .take(rows)
                        .map(|record| record.chosen().unwrap_or(GreedyPickRepr::NONE_TOKEN))
                        .collect(),
                ),
                3 => Some(
                    judged
                        .by_ref()
                        .take(rows)
                        .map(|record| record.token)
                        .collect(),
                ),
                _ => None,
            };
            self.engine.dflash_expect(
                run.slot as usize,
                run.first as usize,
                &run.tokens,
                picks.as_deref(),
            );
        }
        let share = started.elapsed().as_nanos() / total as u128;
        let pass = self.verify_passes;
        self.verify_passes += 1;
        for (run, &(seat, reach)) in runs.iter().zip(&reaches) {
            self.seats.set_held(seat, reach);
            self.seats.set_occupancy(seat, share);
            self.pending
                .insert(seat, (position(run.first)?, run.tokens.len(), pass));
        }
        self.commit_ring_marks(marks);
        Ok(answer)
    }

    /// **`commit_verified`**: keeps `kept` tokens of each named pending run and answers the seats committed. A run
    /// of one token keeps it (`kept == 1`). Everything is admitted before the first seat moves.
    pub(crate) fn commit_verified(&mut self, commits: &[(u32, u64)]) -> NvidiaResult<u64> {
        if commits.is_empty() {
            return Err(NvidiaRefusal::Empty);
        }
        // the runs one commit names are the model's verify-call rows (ABI 84), whoever calls
        if commits.len() > self.verify_call_rows() {
            return Err(malformed(
                "a commit of more runs than the model's verify_call_rows",
            ));
        }
        let mut plan: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(commits.len());
        for &(slot, kept) in commits {
            let seat = index(slot)?;
            self.seats.admit(seat)?;
            if plan.iter().any(|&(other, ..)| other == seat) {
                return Err(malformed("a commit that names one seat twice"));
            }
            let &(first, len, _) = self
                .pending
                .get(&seat)
                .ok_or_else(|| malformed("a commit for a seat that is not verify-pending"))?;
            let kept = position(kept)?;
            if kept > len || (len == 1 && kept != 1) {
                return Err(malformed(
                    "a commit that keeps more than its run, or less than a run of one",
                ));
            }
            plan.push((seat, first, len, kept));
        }
        let engine_commits: Vec<(u32, usize)> = plan
            .iter()
            .filter(|&&(_, _, len, _)| len > 1)
            .map(|&(seat, _, _, kept)| (seat as u32, kept))
            .collect();
        if !engine_commits.is_empty() {
            self.engine
                .commit_verified(&engine_commits)
                .map_err(engine_failed("engine-commit-verified"))?;
        }
        for &(seat, first, len, kept) in &plan {
            if kept < len {
                self.seats.cut_to(seat, first + kept)?;
                self.send_lane_rows(seat)?;
            }
            self.pending.remove(&seat);
            if self.let_go_due.remove(&seat) {
                self.give_the_draft_records_back(seat);
            }
        }
        Ok(plan.len() as u64)
    }

    /// Forgets seat `seat`'s pending run (a release): the engine's real state is as it was before the run.
    pub(super) fn forget_pending(&mut self, seat: usize) {
        self.let_go_due.remove(&seat);
        self.drafts_held.remove(&seat);
        if self.pending.remove(&seat).is_some() {
            self.engine.cancel_verify(seat as u32);
        }
    }
}

// Silence the unused import when the tests do not build `StepRow` here.
#[allow(dead_code)]
type _Row = StepRow;
