// =============================================================================
// File: chained.rs
// Description: ABI 44 group 41 `ChainedGreedy` on a served NVIDIA model: the two greedy decode rounds a model's engine may
//              hold on the card at once (`enqueue_step_greedy`), the second reading its tokens from the first's picks
//              on the card, and their collects. The rules around them: admission and pool blocks at enqueue, a
//              `BUSY` with no effect for every case that would make the host wait for the card, seat positions that
//              move at collect, and a row behind a source pick that is no token answering the no-token record. The
//              rounds' book is the shared runtime's `ChainedRounds` (ADR-0069 step 5); the pick slots are NVIDIA's.
// Example: served.enqueue_chained(key, ChainedWord::Greedy, &steps, &[])?; served.collect_chained(key, ChainedWord::Greedy, &mut picks, &mut [])?;
// =============================================================================

//! **What is in flight, and what owns what.** The engine owns the passes on the card (launches, the token copy, the
//! pick kernel and the copy of its records into pinned staging, behind one event each); the model owns the tickets'
//! rounds in the shared [`ChainedRounds`], oldest first, at most two. A ticket's pick slot is its own, alternating with
//! the previous ticket's, and lives until both that ticket is collected and the ticket that reads it has been collected.
//! The seats' held positions move at collect; the pool's blocks and the engine's table rows are mapped at enqueue,
//! so a second step is admitted against the position the first leaves its seat at.

use std::collections::VecDeque;
use std::time::Instant;

use super::flight::{device_time, from_io, into_io, poll_fault};
use super::{
    HELD_BACK_REASONS, ServedModel, StepEngine, admit_chained_window, engine_failed, index,
};
use crate::emitter::kernels::elementwise::CHAIN_SOURCE_NONE;
use crate::engine::{CardStepFlight, ChainPlan, StepRow};
use crate::plugin::async_step::{NVIDIA_TICKET_LIMITS, NvidiaTickets};
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::seats::RoomRun;
use std::io;
use std::time::Duration;
use tenta_device::plugin::repr::{
    CHAINED_TOKEN_PREVIOUS_PICK, ChainedStepRepr, GreedyPickRepr, SampledPickRepr,
    SamplingParamsRepr,
};
use tenta_pool_runtime::tickets::{ChainedAsk, ChainedPick, ChainedRounds, StepPoll, TicketKey};
use tenta_pool_runtime::{ChainedWord, RunKind};

/// **What the card holds of a chained round**: its pass, the pick slot its pick kernel writes, and when its enqueue
/// began (the occupancy where the card answers no device time).
pub(crate) struct ChainedPass {
    flight: CardStepFlight,
    pick_slot: usize,
    /// The rows whose pick is drawn (ABI 70), ascending.
    drawn: Vec<u32>,
    started: Instant,
}

/// The model's chained rounds (the shared book), the slot the next one writes, and each live round's pick slot.
pub(crate) struct ChainedBook {
    rounds: ChainedRounds<ChainedPass, NvidiaTickets>,
    next_slot: usize,
    /// `(ticket, pick slot)` of every live round, oldest first: the newest one's slot is what a round behind it reads,
    /// whether that round is still on the card or completed into staging (its picks stay in its slot).
    pick_slots: VecDeque<(TicketKey, usize)>,
}

impl Default for ChainedBook {
    fn default() -> Self {
        Self {
            rounds: ChainedRounds::new(NVIDIA_TICKET_LIMITS.chained),
            next_slot: 0,
            pick_slots: VecDeque::new(),
        }
    }
}

impl ChainedBook {
    /// Whether any chained ticket is live.
    pub(crate) fn is_live(&self) -> bool {
        self.rounds.is_live()
    }

    /// Whether a chained ticket's pass is still on the card (not completed into the model's staging).
    pub(crate) fn on_card(&self) -> bool {
        self.rounds.on_device() != 0
    }

    /// The chained tickets live now.
    pub(crate) fn live(&self) -> usize {
        self.rounds.live()
    }

    /// **A round held live without a card** (the host tests: the fake engine runs no chained step): `key`'s round as one
    /// whose pass failed at its submission, answered as that failure at its collect.
    #[cfg(test)]
    pub(crate) fn hold_a_failed_round(&mut self, key: TicketKey) {
        self.rounds.start(
            key,
            ChainedWord::Greedy,
            Vec::new(),
            Err(NvidiaRefusal::InvalidCall("a round the test held")),
        );
    }

    /// Forgets the pick slot of `key`, once the book no longer holds its round.
    fn forget_slot(&mut self, key: TicketKey) {
        if !self.rounds.holds(key) {
            self.pick_slots.retain(|(live, _)| *live != key);
        }
    }
}

/// A pass's records as the shared book reads them, the rows of `drawn` sampled ones.
fn picks(records: Vec<[u32; 4]>, drawn: &[u32]) -> Vec<ChainedPick> {
    records
        .into_iter()
        .zip(0_u32..)
        .map(|([token, candidates, third, reserved], row)| {
            if drawn.contains(&row) {
                ChainedPick::Sampled(SampledPickRepr {
                    token,
                    candidates,
                    draws: third,
                    reserved,
                })
            } else {
                ChainedPick::Greedy(GreedyPickRepr {
                    token,
                    candidates,
                    value: third,
                    reserved,
                })
            }
        })
        .collect()
}

/// **Completes a chained pass** and reads its records, the card's device time with them (zero where it answers none, as
/// NVIDIA's staging always kept it).
fn settle_round<E: StepEngine>(
    engine: &E,
    pass: &ChainedPass,
) -> io::Result<(Vec<ChainedPick>, Duration)> {
    let records = engine
        .collect_picks(&pass.flight, pass.pick_slot)
        .map_err(into_io)?;
    Ok((
        picks(records, &pass.drawn),
        device_time(pass.flight.device_nanos().unwrap_or(0)),
    ))
}

/// **What a chained enqueue answers for a refusal of its pool's admissions** (`admit_blocks`, `admit_state_pages`, `admit_rings`):
/// a malformed or invalid call, a poisoned seat and a fault of the card stand as they are; a held-back
/// compaction's wait stands too, its record one of the acquire contract's whole sentences ([`HELD_BACK_REASONS`]); every other
/// refusal is the pool that cannot take another position now, which the host answers by collecting its chained steps and
/// asking again unchained.
fn chained_pool_refusal(refusal: NvidiaRefusal) -> NvidiaRefusal {
    match refusal {
        NvidiaRefusal::MalformedStruct(_)
        | NvidiaRefusal::InvalidCall(_)
        | NvidiaRefusal::SeatPoisoned
        | NvidiaRefusal::Driver { .. }
        | NvidiaRefusal::NotComputed(_) => refusal,
        NvidiaRefusal::StepInFlight(why) if HELD_BACK_REASONS.contains(&why) => refusal,
        _ => NvidiaRefusal::StepInFlight("the pool cannot take another position now"),
    }
}

impl<E: StepEngine> ServedModel<E> {
    /// Whether a live chained ticket holds a step of `seat`.
    pub(super) fn holds_chained(&self, seat: usize) -> bool {
        self.chained.rounds.holds_seat(seat)
    }

    /// Whether this model's own live chained ticket is `key`.
    pub(crate) fn is_chained(&self, key: TicketKey) -> bool {
        self.chained.rounds.holds(key)
    }

    /// **`enqueue_step_greedy`**: the steps admitted as a decode batch is, a `PREVIOUS_PICK` step against the position the
    /// previous ticket leaves its seat at, the pool's blocks mapped, and the pass left on the card behind the previous one.
    /// Every refusal has no effect.
    ///
    /// # Errors
    /// `BUSY` for an engine that cannot chain, a plain step or two chained tickets in flight, a seat that a live chained
    /// ticket holds and is named `GIVEN`, a step past the window, a pool or state page that cannot take it, and a step
    /// that would make the host wait for the card (a graph to record or to retarget); `INVALID` for a `PREVIOUS_PICK`
    /// step behind no chained step of its seat in the newest ticket, not at the position its seat stands at or with a
    /// token; what a decode step refuses.
    pub(crate) fn enqueue_chained(
        &mut self,
        key: TicketKey,
        word: ChainedWord,
        steps: &[ChainedStepRepr],
        draws: &[Option<SamplingParamsRepr>],
    ) -> NvidiaResult<()> {
        let draws: Vec<(u32, SamplingParamsRepr)> = (0_u32..)
            .zip(draws)
            .filter_map(|(row, params)| params.map(|params| (row, params)))
            .collect();
        // told before any wait: the host asks this model for no drawn round again
        if !draws.is_empty() && !self.engine.draws_chained() {
            return Err(NvidiaRefusal::ChainedPicksAbsent);
        }
        // a model that never chains is told so in its own words: only a live step is a wait the contract names
        // (every engine that chains defers a step but the Stream engine, whose plain passes stay synchronous)
        if !self.images_run_as_text() || !self.engine.chain_supported() {
            return Err(NvidiaRefusal::StepInFlight(
                "this model cannot take a chained step",
            ));
        }
        if self.flight.is_live() {
            return Err(NvidiaRefusal::StepInFlight(
                tenta_pool_runtime::tickets::STEP_IN_FLIGHT,
            ));
        }
        if self.chained.rounds.live() >= NVIDIA_TICKET_LIMITS.chained {
            return Err(NvidiaRefusal::StepInFlight(
                tenta_pool_runtime::tickets::CHAINED_ROUND_IN_FLIGHT,
            ));
        }
        if steps.is_empty() {
            return Err(NvidiaRefusal::Empty);
        }
        // **a fill commits only at rest** (the shared rule, no chained pass in flight): beside a live chain the host
        // collects it first, and the enqueue after it commits the fill at its settle, so the decoding seats read their
        // blocks on the card (Qwen4-35B-A3B's 32K on one 3090: 1,536 blocks landed in tens of ms and were committed
        // 1.27 s later, after the whole 128-token decode had read them in place)
        if self.chained.rounds.is_live()
            && self
                .seats
                .shared()
                .spill_jobs
                .iter()
                .any(|job| !job.fills().is_empty())
        {
            return Err(NvidiaRefusal::StepInFlight(
                "a fill commits once the chain is collected",
            ));
        }
        // the book's rules first (by seat against the live rounds), then the seat's and the window's own
        let asks: Vec<ChainedAsk> = steps
            .iter()
            .zip(0_u32..)
            .map(|(step, row)| ChainedAsk {
                slot: step.slot,
                token: step.token,
                position: step.position,
                previous: step.token_source == CHAINED_TOKEN_PREVIOUS_PICK,
                sampled: draws.iter().any(|(drawn, _)| *drawn == row),
            })
            .collect();
        // the staged seat's step reads the tier layer by layer and is waited: it is never chained (decision 8)
        if let Some(staged) = self.seats.staged_seat()
            && asks
                .iter()
                .any(|ask| index(ask.slot).is_ok_and(|seat| seat == staged))
        {
            return Err(NvidiaRefusal::StepInFlight(
                "a staged seat's step reads the disk tier layer by layer",
            ));
        }
        let mut planned = self.chained.rounds.plan(&asks, index)?;
        let mut rows = Vec::with_capacity(steps.len());
        let mut reaches: Vec<(usize, usize)> = Vec::with_capacity(steps.len());
        let mut sources = Vec::with_capacity(steps.len());
        for (step, ask) in planned.iter_mut().zip(&asks) {
            let seat = step.seat;
            let (token, at) = if step.source.is_some() {
                self.seats.admit(seat)?;
                self.not_verifying(seat)?;
                // the book held the position to where the step before it leaves its seat
                (
                    0,
                    usize::try_from(ask.position).map_err(|_| NvidiaRefusal::TooLarge)?,
                )
            } else {
                admit_chained_window(&self.seats, ask.position)?;
                (ask.token, self.admit_run(seat, ask.position, &[ask.token])?)
            };
            admit_chained_window(&self.seats, at as u64)?;
            // a ring pool's fault, its dropped windows and its word refuse a step that reads the previous pick as they
            // refuse every other
            self.seats.admit_ring_step(seat, at, 1)?;
            self.admit_pass_room(at, 1)?;
            step.position = at as u64;
            step.reach = at as u64 + 1;
            reaches.push((seat, at + 1));
            sources.push(step.source.map_or(CHAIN_SOURCE_NONE, |row| row as u32));
            rows.push(StepRow {
                slot: step.slot,
                token,
                position: u32::try_from(at).map_err(|_| NvidiaRefusal::TooLarge)?,
            });
        }
        // a seat whose prompt has not read every image row takes no step
        self.precheck_images(&[&rows], &[], true)?;
        // **a seat that drafts takes no chained step** (the shared chain rule of Gemma 4's drafter, ADR-0016 amendment of
        // 2026-12-07): the host's gate would find its step prepared and draft nothing after it
        if let Some(reason) = rows.iter().find_map(|row| {
            self.engine
                .dflash_chain_refusal(row.slot as usize, row.position as usize)
        }) {
            return Err(NvidiaRefusal::StepInFlight(reason));
        }
        // a seat with a ring runs at most `RING_CHAIN` chained passes before its chain drains and its rings drop
        // (ADR-0069 amendment of 2026-12-05, decision 4): a wait on the chain, refused before any effect
        if self
            .seats
            .chain_refused(reaches.iter().map(|&(seat, _)| seat))
        {
            return Err(NvidiaRefusal::StepInFlight(
                "a seat with a ring drains its chain once a block",
            ));
        }
        // **a side-reading round that reads the previous picks takes its side rows behind it** (ABI 79): every step reads
        // one, on an engine that waits for them and whose round is a fixed few calls behind that wait; any other such round
        // is given its tokens (a declined enqueue runs that road on the host)
        let behind = asks.iter().any(|ask| ask.previous) && self.engine.chains_behind(&rows);
        if asks.iter().any(|ask| ask.previous)
            && self.engine.reads_side_rows()
            && (!behind || !asks.iter().all(|ask| ask.previous))
        {
            return Err(NvidiaRefusal::StepInFlight(
                "a side-reading round is given its tokens",
            ));
        }
        // admitted: the settle before the first effect (the pool's blocks mapped)
        self.settle_before_enqueue();
        let pool = chained_pool_refusal;
        // a trim's unmap drains the card, which a chained step never waits for: with steps in flight the pool is asked as it
        // stands, and the host collects them and asks again unchained
        if self.chained.rounds.is_live() {
            // (a chained row is a decode run: its seat's rings at the decode bound once their heads dropped there)
            let runs: Vec<RoomRun> = self
                .seats
                .decode_runs(&reaches)
                .into_iter()
                .map(|(seat, first, reach)| (seat, first, reach, RunKind::Decode))
                .collect();
            self.seats.word_runs(&runs).map_err(pool)?;
            self.seats.admit_batch(&reaches).map_err(pool)?;
        } else {
            self.admit_blocks(&reaches).map_err(pool)?;
        }
        self.admit_state_pages(&reaches).map_err(pool)?;
        let runs: Vec<(usize, usize, usize)> = reaches
            .iter()
            .map(|&(seat, reach)| (seat, reach - 1, reach))
            .collect();
        self.admit_rings(&runs).map_err(pool)?;
        if self.chained.rounds.is_live() && self.engine.chain_would_drain(&rows) {
            return Err(NvidiaRefusal::StepInFlight(
                "this step would wait for the card (a graph to record or to retarget)",
            ));
        }
        let previous_slot = self.chained.pick_slots.back().map(|&(_, slot)| slot);
        let plan = previous_slot
            .filter(|_| sources.iter().any(|source| *source != CHAIN_SOURCE_NONE))
            .map(|previous_slot| ChainPlan {
                previous_slot,
                sources,
            });
        let pick_slot = self.chained.next_slot & 1;
        let seats: Vec<usize> = reaches.iter().map(|&(seat, _)| seat).collect();
        let started = Instant::now();
        let submitted = self.run(&seats, |served| {
            for &(seat, reach) in &reaches {
                served.prepare(seat, reach, reach == 1)?;
            }
            // each row's mark stands at its own row: a round settled into staging may be given up and stepped again
            let marks = served
                .seats
                .take_marks(reaches.iter().map(|&(seat, reach)| {
                    (
                        seat,
                        tenta_pool_runtime::next_pass_first(reach - 1, 1, false),
                    )
                }));
            served
                .engine
                .submit_picks(&rows, plan, &draws, pick_slot)
                .map(|flight| (flight, marks))
                .map_err(engine_failed("engine-step"))
        });
        self.chained.next_slot += 1;
        // the round's marks wait beside it until the chain drains (none for a round whose submission failed, which its
        // collect answers as failed)
        let (submitted, marks) = match submitted {
            Ok((flight, marks)) => (Ok(flight), marks),
            Err(refusal) => (Err(refusal), Vec::new()),
        };
        self.seats.chain_submitted(marks, seats.iter().copied());
        self.chained.rounds.start(
            key,
            word,
            planned,
            submitted.map(|flight| ChainedPass {
                flight,
                pick_slot,
                drawn: draws.iter().map(|(row, _)| *row).collect(),
                started,
            }),
        );
        if behind {
            // a settle leaves it on the card until its side rows are staged behind it
            self.chained.rounds.await_side_rows(key);
        }
        self.chained.pick_slots.push_back((key, pick_slot));
        Ok(())
    }

    /// **`stage_side_rows_behind`** (ABI 79, group 50): the side rows of the oldest live chained round, which waits on
    /// the card for them, keyed by the picks the host collected (the shared book's keys,
    /// [`ChainedRounds::side_rows_behind`]); admitted whole before any effect, the round then released.
    ///
    /// # Errors
    /// A ticket that is not the oldest live round waiting for its rows, rows that are not its keys (`INVALID`), or the
    /// engine's refusal.
    pub(crate) fn stage_side_rows_behind(
        &mut self,
        ticket: u64,
        rows: &tenta_device::plugin::repr::StepSideRows,
    ) -> NvidiaResult<()> {
        let keys = self.chained.rounds.side_rows_behind(ticket)?;
        if !tenta_pool_runtime::side_rows::rows_are_the_keys(&keys, rows) {
            return Err(NvidiaRefusal::MalformedStruct(
                "side rows behind a chained round that are not its rows",
            ));
        }
        self.engine
            .stage_side_rows_behind(&keys, Some(rows))
            .map_err(engine_failed("engine-stage-side-rows-behind"))?;
        self.chained.rounds.mark_staged_behind(ticket);
        Ok(())
    }

    /// **Completes the chained passes left on the card** into the model's staging, oldest first, so the engine is free for
    /// the word that needs it. The seats do not move (that is the collect's); a pass that fails is the ticket's failure,
    /// and every round behind it fails with it.
    pub(crate) fn settle_chained(&mut self) {
        let engine = &self.engine;
        self.chained.rounds.settle(
            |pass| settle_round(engine, &pass),
            |error| engine_failed("engine-pick")(from_io(error)),
        );
    }

    /// What `poll_step` answers of a chained ticket, without waiting; `None` when it is not this model's.
    pub(crate) fn poll_chained(&self, key: TicketKey) -> Option<StepPoll> {
        let (engine, rounds) = (&self.engine, &self.chained.rounds);
        rounds.poll(
            key,
            |_| {
                rounds.device_pass(key).map_or(Ok(true), |pass| {
                    engine.step_done(&pass.flight).map_err(into_io)
                })
            },
            poll_fault,
        )
    }

    /// **`collect_step_greedy` and `collect_step_picks`**: waits for the oldest ticket of `word`, writes one pick a step into
    /// the records of its kind and moves its seats. A row that read a
    /// pick that was no token answers the no-token record, and every other row its own pick: the answer is `OK`.
    ///
    /// # Errors
    /// A ticket that is not this model's oldest chained one or a destination that is not one record a step (`INVALID`,
    /// the ticket live); the refusal of a pass that failed, with the seats recorded as holding nothing.
    pub(crate) fn collect_chained(
        &mut self,
        key: TicketKey,
        word: ChainedWord,
        answers: &mut [GreedyPickRepr],
        drawn: &mut [SampledPickRepr],
    ) -> NvidiaResult<u64> {
        let seats = self.chained.rounds.seats_of(key);
        // **a round none of whose steps takes a side row** (ABI 79, the review of `9edf74d9b`: every source pick no
        // token): no stage crosses for it, so it is landed here on token zero's rows and zeros, as a no-token row of a
        // mixed stage is, and completes, its records answered no token by the shared book; a landing the engine refuses
        // leaves it unstaged, failed at its collect as a round whose rows never came
        if self.chained.rounds.behind_takes_no_row(key)
            && let Ok(keys) = self.chained.rounds.side_rows_behind(key.1)
            && self.engine.stage_side_rows_behind(&keys, None).is_ok()
        {
            self.chained.rounds.mark_staged_behind(key.1);
        }
        let engine = &self.engine;
        let collected = self.chained.rounds.collect(
            key,
            word,
            answers,
            drawn,
            |pass| {
                let records = engine
                    .collect_picks(&pass.flight, pass.pick_slot)
                    .map_err(into_io)?;
                let elapsed = pass
                    .flight
                    .device_nanos()
                    .map_or_else(|| pass.started.elapsed(), device_time);
                Ok((picks(records, &pass.drawn), elapsed))
            },
            |error| engine_failed("engine-pick")(from_io(error)),
        );
        self.chained.forget_slot(key);
        match collected {
            Ok(collected) => {
                let steps = collected.steps.len();
                let share = collected.elapsed.as_nanos() / steps as u128;
                let (mut answers, mut drawn) = (answers.iter(), drawn.iter());
                for step in &collected.steps {
                    let chosen = if step.sampled {
                        let token = drawn.next().map(|pick| pick.token);
                        token.filter(|&token| token != SampledPickRepr::NONE_TOKEN)
                    } else {
                        answers.next().and_then(GreedyPickRepr::chosen)
                    };
                    let reach = usize::try_from(step.reach).unwrap_or(usize::MAX);
                    self.seats.set_held(step.seat, reach);
                    self.seats.set_occupancy(step.seat, share);
                    // a row's pick names its seat's next draft, past it (a pick that is no token, or has no
                    // candidate above negative infinity, names none)
                    if let Some(token) = chosen
                        && (token as usize) < self.vocabulary
                    {
                        self.engine
                            .dflash_expect_after(step.seat, reach.saturating_sub(1), token);
                    }
                }
                // the rings drop once no chained pass is left to read a row a drop moves
                let marks = self
                    .seats
                    .chain_completed(true, !self.chained.rounds.is_live());
                self.commit_ring_marks(marks);
                Ok(steps as u64)
            }
            Err(refusal) => {
                // a refusal that retired the ticket is the pass's: its seats are left holding nothing, and its marks go
                if !self.chained.rounds.holds(key) {
                    let _none = self
                        .seats
                        .chain_completed(false, !self.chained.rounds.is_live());
                    if let Some(seats) = seats {
                        for seat in seats {
                            self.seats.set_held(seat, 0);
                            self.reset_images(seat);
                        }
                    }
                }
                Err(refusal)
            }
        }
    }

    /// **Drops `key`'s chained ticket** (its executable was unloaded): the passes are waited for and the answers
    /// forgotten. A pass that was never collected leaves its seats unknown, so their next step starts at zero.
    pub(crate) fn abandon_chained(&mut self, key: TicketKey) {
        if !self.is_chained(key) {
            return;
        }
        // a round still waiting for its side rows is let run first, or the settle below would wait on it for ever
        self.engine.release_rows_behind();
        let engine = &self.engine;
        let dropped = self
            .chained
            .rounds
            .abandon(key, |pass| settle_round(engine, &pass));
        self.chained.forget_slot(key);
        // the oldest round's marks go, whichever round was abandoned: a mark lost only keeps a ring longer, and every
        // seat of the abandoned round starts again at zero, so its marks committed in the oldest's place drop nothing such
        // a seat reads
        let _none = self
            .seats
            .chain_completed(false, !self.chained.rounds.is_live());
        for seat in dropped {
            self.seats.set_held(seat, 0);
            self.reset_images(seat);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A held-back compaction on the chained road records the acquire contract's whole sentence, never the pool's**: each
    /// of the three held-back reasons passed through the chained enqueue's pool mapping, crossed as the plugin boundary
    /// crosses a refusal, leaves the group 39 record `a step is in flight: <reason>`; a pool that cannot take another
    /// position still records the pool's sentence. (The host fake runs no chained steps, so the mapping the enqueue applies is
    /// driven directly.)
    /// **Mutation run:** the held-back arm dropped (the pool's sentence for every wait): the first record is
    /// `a step is in flight: the pool cannot take another position now` and this fails.
    #[test]
    fn a_held_back_compaction_on_the_chained_road_records_the_contracts_sentence() {
        use crate::plugin::reason;
        struct Recording(u64);
        impl Drop for Recording {
            fn drop(&mut self) {
                reason::clear(self.0);
                reason::forget_current();
            }
        }
        let device = Recording(0x7106);
        reason::set_current(device.0);
        for why in HELD_BACK_REASONS {
            reason::clear(device.0);
            let _ = chained_pool_refusal(NvidiaRefusal::StepInFlight(why)).cross();
            assert_eq!(
                reason::last(device.0).text(),
                Some(format!("a step is in flight: {why}").as_str())
            );
        }
        reason::clear(device.0);
        let _ = chained_pool_refusal(NvidiaRefusal::RecordsShort {
            bytes: 1,
            need: "ring",
        })
        .cross();
        assert_eq!(
            reason::last(device.0).text(),
            Some("a step is in flight: the pool cannot take another position now")
        );
    }
}
