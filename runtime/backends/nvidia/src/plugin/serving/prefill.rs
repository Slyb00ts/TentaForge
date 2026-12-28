// =============================================================================
// File: prefill.rs
// Description: ABI 30 group 31 on NVIDIA (ADR-0058): one prompt chunk on each of several seats in one call. Chunks
//              of one length ride in one engine pass, so a layer's weights are read once for all of them.
// Example: let written = served.prefill_rows(&chunks, &mut rows)?;
// =============================================================================

//! **Why packing pays here.** A 27B layer's weights are 220 MB, which the card's memory delivers in 0.94 ms; a pass
//! of 256 rows computes in 0.43 ms, so a lone chunk is bound by streaming the weights. Rows of several seats in one
//! pass share that read. **Every chunk is its own ordinary prefill, bit for bit:** every per-row kernel here (the
//! products, the quantiser, the norms, the gates, the head) computes a row from that row alone at every pass width
//! (the batch-invariance tests, `scripts/mma/run_batch_invariance.c`), and the per-seat stages (convolution, delta
//! rule, attention, cache append) each run over their own seat's rows with the seat's own state and table.
//!
//! The engine's pass carries `per_seat` consecutive rows for each seat, so chunks of one length share a pass; a
//! chunk of another length goes in a pass of its own length, or beside the others where the engine folds runs of any
//! length ([`StepEngine::mixed_pass`]). Chunks beyond the pass's rows fill further passes. An engine that packs prompts
//! ([`StepEngine::packs_prompts`]) takes the prompt chunks of a call whole and cuts the passes itself.
//!
//! **A chunk's class is the word's, never its width** (ABI 65): a chunk marked `PREFILL_CHUNK_DECODE_ROW` (a mixed
//! round's decode row) is a decode step of its seat, its recurrence the per-token rule; every other chunk, a one-token
//! prompt tail included, is prompt rows, its recurrence the prompt rule in 16-token groups. So a pass never carries
//! both classes as one: the mixed pass takes each run's class, and the passes by length are cut by class too. A prompt
//! chunk of a recurrent model starts on a group origin, refused by name before anything moves otherwise.

use std::time::{Duration, Instant};

use super::{ServedModel, StepEngine, engine_failed, index};
use crate::engine::{MixedRun, PromptReturn, StepRow};
use crate::plugin::error::{AfterEffect, NvidiaRefusal, NvidiaResult};
use crate::plugin::seats::RoomRun;
use tenta_device::plugin::repr::GreedyPickRepr;
use tenta_pool_runtime::RunKind;

/// Where a deciding chunk's answer goes: its row into destination `n` of `rows`, or its greedy pick into record `n`
/// of `answers`.
#[derive(Clone, Copy, Debug)]
enum Answer {
    Row(usize),
    Pick(usize),
}

/// What a pass answered a deciding chunk: its row read back, or its greedy pick made on the card.
enum Got {
    Row(Vec<f32>),
    Picked(GreedyPickRepr),
}

/// A card pick's four words as the record `GreedyPickRepr` (token, candidates, value bits, zero).
const fn record_of([token, candidates, value, reserved]: [u32; 4]) -> GreedyPickRepr {
    GreedyPickRepr {
        token,
        candidates,
        value,
        reserved,
    }
}

/// Writes a deciding chunk's read `row` where its answer goes: copied into its destination, or scanned into its record.
fn answer_with(
    answer: Option<Answer>,
    row: &[f32],
    rows: &mut [&mut [f32]],
    answers: &mut [GreedyPickRepr],
) {
    match answer {
        Some(Answer::Row(at)) => rows[at].copy_from_slice(row),
        Some(Answer::Pick(at)) => answers[at] = GreedyPickRepr::of_row(row),
        None => {}
    }
}

/// One chunk of a batched prefill call.
pub(crate) struct PrefillChunkIn {
    pub(crate) slot: u32,
    pub(crate) decides: bool,
    /// The chunk is a decode step of its seat (ABI 65's mark; only beside `decides` on one token).
    pub(crate) decode_row: bool,
    pub(crate) first: u64,
    pub(crate) tokens: Vec<u32>,
    /// The absolute position one past the chunk's prompt (ABI 48).
    pub(crate) prompt_end: u64,
}

/// How the chunks of a call run side by side.
#[derive(Clone, Copy)]
enum Together {
    /// One pass over runs of any length and class ([`StepEngine::step_runs`]).
    Mixed,
    /// Prompt chunks in passes that the engine cuts, under the call's cut budget ([`StepEngine::step_prompts`]).
    Prompts(Option<Duration>),
}

/// Chunks of one length and one class, by index into the call, that fit one pass.
struct Group {
    len: usize,
    decode: bool,
    members: Vec<usize>,
}

/// **The passes of a call whose rows are past one pass**: each group a pass of its own, or, where the engine folds runs of
/// any length (`folds`), beside the first groups that leave it room within `pass_rows`. A pass reads every weight once
/// whatever it carries: four prompts of four lengths around 158 tokens took four passes of 130 ms on a GB10, and take two.
fn shared_passes(groups: Vec<Group>, folds: bool, pass_rows: usize) -> Vec<Vec<Group>> {
    let rows_of = |group: &Group| group.len * group.members.len();
    let mut passes: Vec<Vec<Group>> = Vec::new();
    for group in groups {
        let room = passes.iter_mut().find(|pass| {
            folds && rows_of(&group) + pass.iter().map(rows_of).sum::<usize>() <= pass_rows
        });
        match room {
            Some(pass) => pass.push(group),
            None => passes.push(vec![group]),
        }
    }
    passes
}

impl<E: StepEngine> ServedModel<E> {
    /// **A recurrent model's prompt chunks start on a group origin** (the engine's `admit_group_origin`): `firsts` the
    /// prompt chunks' first positions, refused `INVALID` by name, before anything moves, where one is not a multiple of
    /// `tenta_schedule::DELTA_GROUP_TOKENS` (the engine's sentence goes to standard error).
    pub(crate) fn admit_group_origin(
        &self,
        firsts: impl IntoIterator<Item = u32>,
    ) -> NvidiaResult<()> {
        let firsts: Vec<u32> = firsts.into_iter().collect();
        self.engine.admit_group_origin(&firsts).map_err(|error| {
            eprintln!("tenta-backend-nvidia {}", error.0);
            NvidiaRefusal::InvalidCall(
                "group-origin: a prompt chunk of a recurrent model starts off a multiple of 16 positions",
            )
        })
    }

    /// Tell the engine where the prompts of `chunks` end ([`StepEngine::prompt_ends_at`]), where snapshots are published.
    pub(super) fn tell_prompt_ends(&mut self, chunks: &[PrefillChunkIn]) {
        if self.shares.is_on() {
            for chunk in chunks.iter().filter(|chunk| !chunk.decode_row) {
                self.engine
                    .prompt_ends_at(chunk.slot as usize, chunk.prompt_end);
            }
        }
    }

    /// **`prefill_rows` under the call's cut budget** (ABI 80, ADR-0013 amendment of 2026-12-10): `cut_ms` milliseconds
    /// (zero: none, the pass runs whole). A lone prompt chunk of one pass on an engine that cuts may stop at a layer's
    /// end: the word then answers the ordinary `BUSY` recorded `a step is in flight: a-prompt-pass-cut`, nothing
    /// committed, and the same call goes on from the layer it left.
    ///
    /// # Errors
    /// As [`Self::prefill_rows`], and [`NvidiaRefusal::StepInFlight`] for a pass that stopped.
    pub(crate) fn prefill_rows_cut(
        &mut self,
        chunks: &[PrefillChunkIn],
        rows: &mut [&mut [f32]],
        cut_ms: u16,
    ) -> NvidiaResult<u64> {
        self.prompt_cut = (cut_ms > 0).then(|| Duration::from_millis(u64::from(cut_ms)));
        let answered = self.prefill_rows(chunks, rows);
        self.prompt_cut = None;
        answered
    }

    /// **`prefill_rows`**: [`Self::prefill_greedy_rows`] with no chunk flagged, every deciding chunk's last-position
    /// logits written into the next destination.
    pub(crate) fn prefill_rows(
        &mut self,
        chunks: &[PrefillChunkIn],
        rows: &mut [&mut [f32]],
    ) -> NvidiaResult<u64> {
        self.prefill_greedy_rows(chunks, &vec![0; chunks.len()], rows, &mut [])
    }

    /// **`prefill_greedy`** (ABI 32 group 33): every chunk admitted before any runs (a refusal then has no effect), then
    /// the chunks in passes of up to `max_rows` rows. A deciding chunk flagged `1` answers the greedy pick of its
    /// last-position row into the next record of `answers`, every other deciding chunk its row into the next destination
    /// of `rows`. A mixed pass, and a decode pass by length (one row a seat), pick on the card and read back only the
    /// unflagged rows; a prompt pass, or an engine with no pick on its card, reads a flagged row and scans it here, the
    /// same record (`GreedyPickRepr::of_row`, which the card's pick kernel answers bit for bit). A failure after a
    /// dispatch began is [`NvidiaRefusal::PrefillRowsPartial`].
    pub(crate) fn prefill_greedy_rows(
        &mut self,
        chunks: &[PrefillChunkIn],
        flags: &[u8],
        rows: &mut [&mut [f32]],
        answers: &mut [GreedyPickRepr],
    ) -> NvidiaResult<u64> {
        let deciding = chunks.iter().filter(|chunk| chunk.decides).count();
        if chunks.is_empty() || rows.iter().any(|row| row.len() != self.vocabulary) {
            return Err(super::malformed(
                "a batched prefill answers one vocabulary-wide row per deciding chunk",
            ));
        }
        let flagged = chunks
            .iter()
            .zip(flags)
            .filter(|(chunk, flag)| chunk.decides && **flag == 1)
            .count();
        if flags.len() != chunks.len()
            || flags.iter().any(|flag| *flag > 1)
            || answers.len() != flagged
            || rows.len() + flagged != deciding
        {
            return Err(super::malformed(
                "a flag a chunk, a row an unflagged deciding chunk, a record a flagged one",
            ));
        }
        let mut seats = Vec::with_capacity(chunks.len());
        let mut reaches = Vec::with_capacity(chunks.len());
        let mut runs = Vec::with_capacity(chunks.len());
        let mut kinds = Vec::with_capacity(chunks.len());
        // a prompt chunk of a recurrent model starts on a group origin (refused by name before anything moves)
        let mut origins = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            if !chunk.decode_row {
                origins.push(u32::try_from(chunk.first).map_err(|_| NvidiaRefusal::TooLarge)?);
            }
        }
        self.admit_group_origin(origins)?;
        for chunk in chunks {
            let seat = index(chunk.slot)?;
            if seats.contains(&seat) {
                return Err(super::malformed("a batched prefill names one seat twice"));
            }
            let first = self.admit_run(seat, chunk.first, &chunk.tokens)?;
            seats.push(seat);
            reaches.push((seat, first + chunk.tokens.len()));
            runs.push((seat, first, first + chunk.tokens.len()));
            kinds.push(if chunk.decode_row {
                RunKind::Decode
            } else {
                RunKind::Prompt
            });
        }
        if self.images.is_some() {
            for chunk in chunks {
                let seat = index(chunk.slot)?;
                let rows: Vec<StepRow> = chunk
                    .tokens
                    .iter()
                    .zip(chunk.first..)
                    .map(|(&token, position)| StepRow {
                        slot: chunk.slot,
                        token,
                        position: position as u32,
                    })
                    .collect();
                let restarted: &[usize] = if chunk.first == 0 { &[seat] } else { &[] };
                self.precheck_images(&[&rows], restarted, false)?;
            }
        }
        // the pool must hold every chunk before any runs
        let kinded: Vec<RoomRun> = runs
            .iter()
            .zip(kinds)
            .map(|(&(seat, first, reach), kind)| (seat, first, reach, kind))
            .collect();
        self.admit_blocks_from(&kinded)?;
        self.admit_state_pages(&reaches)?;
        self.admit_rings(&runs)?;

        let mut destination = vec![None; chunks.len()];
        let (mut next_row, mut next_pick) = (0, 0);
        for (at, chunk) in chunks.iter().enumerate() {
            if chunk.decides && flags[at] == 1 {
                destination[at] = Some(Answer::Pick(next_pick));
                next_pick += 1;
            } else if chunk.decides {
                destination[at] = Some(Answer::Row(next_row));
                next_row += 1;
            }
        }
        // Chunks of different lengths (decode rows beside a prompt chunk, a tail chunk beside a full one) on an engine
        // that folds runs of any length in place run as ONE pass: every row is the row its own word answers.
        let total_rows: usize = chunks.iter().map(|chunk| chunk.tokens.len()).sum();
        let lengths_differ = chunks
            .iter()
            .any(|chunk| chunk.tokens.len() != chunks[0].tokens.len());
        let images_involved = self.touches_images(
            seats.iter().copied(),
            chunks.iter().flat_map(|chunk| chunk.tokens.iter()),
        );
        let mixed = lengths_differ
            && total_rows <= self.prompt_pass_rows()
            && self.engine.mixed_pass()
            && !images_involved;
        // an engine that takes a call's prompt rows together runs them under the call's cut budget
        let packs = self
            .engine
            .packs_prompts(total_rows, self.prompt_cut.is_some())
            && (!images_involved || self.images_run_as_text())
            && chunks.iter().all(|chunk| !chunk.decode_row);
        let together = if packs {
            // a chunk from zero over a seat that holds positions resets it, an effect: such a call runs whole
            let resets = |(chunk, seat): (&PrefillChunkIn, &usize)| {
                chunk.first == 0 && self.seats.held(*seat) > 0
            };
            let budget = self.prompt_cut;
            Some(Together::Prompts(
                budget.filter(|_| !chunks.iter().zip(&seats).any(resets)),
            ))
        } else {
            mixed.then_some(Together::Mixed)
        };
        if together.is_some() {
            // refused before any effect: a seat with a verify run pending takes no other word
            for &seat in &seats {
                self.not_pending(seat)?;
            }
        }
        // a staged prompt whose reservation found no room for its windows takes them before its pass, where it can now:
        // once every admission holds, so a refused word moved nothing (each prompt seat's blocks from where its chunk
        // writes stay on the card)
        let prompts: Vec<(usize, usize)> = chunks
            .iter()
            .filter(|chunk| !chunk.decode_row)
            .filter_map(|chunk| Some((index(chunk.slot).ok()?, usize::try_from(chunk.first).ok()?)))
            .collect();
        let reaches: Vec<(usize, usize)> =
            runs.iter().map(|&(seat, _, reach)| (seat, reach)).collect();
        let through = reaches.iter().map(|&(_, reach)| reach).max().unwrap_or(0);
        self.retake_staging_windows(&prompts, &reaches, through)?;
        self.tell_prompt_ends(chunks);
        if let Some(road) = together {
            if matches!(road, Together::Prompts(Some(_))) {
                self.make_cut_room(&seats)?;
            }
            let every: Vec<&PrefillChunkIn> = chunks.iter().collect();
            return self.prefill_together(&every, &seats, &destination, road, rows, answers);
        }
        // **a lone prompt chunk under a cut budget** (ABI 80): one chunk of prompt rows, no image, on an engine that cuts
        // over this pool's lanes; every other call runs its passes whole
        let cut = self.prompt_cut.filter(|_| {
            // a chunk from zero over a seat that holds positions resets it, an effect: such a chunk runs whole
            matches!(chunks, [chunk] if !chunk.decode_row
                && (chunk.first != 0 || self.seats.held(chunk.slot as usize) == 0))
                && !images_involved
                && self.engine.cuts_prompt_passes(self.seats.lanes() > 1)
        });
        if let Some(budget) = cut {
            self.make_cut_room(&seats)?;
            self.prefill_cut(&chunks[0], destination[0], budget, rows, answers)?;
            return Ok(deciding as u64);
        }
        let mut groups: Vec<Group> = Vec::new();
        for (at, chunk) in chunks.iter().enumerate() {
            let len = chunk.tokens.len();
            let room = (self.prompt_pass_rows() / len).max(1);
            let decode = chunk.decode_row;
            match groups.iter_mut().find(|group| {
                group.len == len && group.decode == decode && group.members.len() < room
            }) {
                Some(group) => group.members.push(at),
                None => groups.push(Group {
                    len,
                    decode,
                    members: vec![at],
                }),
            }
        }
        // a refusal once a pass ran is PARTIAL; before any ran, a retryable one (BUSY: the word's every admission refuses
        // before anything moves) is the call's own, with no effect; a shortage met inside a pass keeps the room road's
        // record (`rows_partial`)
        let mut ran = false;
        let partial = |refusal: NvidiaRefusal, ran: bool| {
            if !ran && refusal.status() == tenta_device::plugin::status::Status::BUSY {
                refusal
            } else {
                rows_partial(refusal)
            }
        };
        let folds = self.engine.mixed_pass() && !images_involved;
        if folds {
            // refused before any effect, as above
            for &seat in &seats {
                self.not_pending(seat)?;
            }
        }
        for pass in shared_passes(groups, folds, self.prompt_pass_rows()) {
            let [group] = pass.as_slice() else {
                let members = pass.iter().flat_map(|group| &group.members);
                let (own, (own_seats, own_answers)): (Vec<_>, (Vec<_>, Vec<_>)) = members
                    .map(|&at| (&chunks[at], (seats[at], destination[at])))
                    .unzip();
                let road = Together::Mixed;
                self.prefill_together(&own, &own_seats, &own_answers, road, rows, answers)?;
                ran = true;
                continue;
            };
            let started = Instant::now();
            let members: Vec<usize> = group.members.iter().map(|at| seats[*at]).collect();
            if group.len > self.prompt_pass_rows() {
                // a chunk wider than a pass runs as one wide pass where the pool lends its scratch, else the ordinary way, in
                // passes of its own
                let at = group.members[0];
                let chunk = &chunks[at];
                let one = self
                    .chunk_as_one_pass(chunk)
                    .map_err(|refusal| partial(refusal, ran))?;
                let row = match one {
                    Some(row) => row,
                    None => self
                        .prefill(chunk.slot, chunk.first, &chunk.tokens, self.row_bytes())
                        .map_err(|refusal| partial(refusal, ran))?,
                };
                ran = true;
                answer_with(destination[at], &row, rows, answers);
                continue;
            }
            let answered = self
                .run(&members, |served| {
                    let mut step = Vec::with_capacity(group.len * members.len());
                    let mut marks = Vec::new();
                    for &at in &group.members {
                        let chunk = &chunks[at];
                        let seat = index(chunk.slot)?;
                        let first =
                            usize::try_from(chunk.first).map_err(|_| NvidiaRefusal::TooLarge)?;
                        served.prepare(seat, first + group.len, first == 0)?;
                        marks.extend(served.seats.take_marks(std::iter::once((
                            seat,
                            tenta_pool_runtime::next_pass_first(first, group.len, false),
                        ))));
                        for (token, position) in chunk.tokens.iter().zip(first..) {
                            step.push(StepRow {
                                slot: chunk.slot,
                                token: *token,
                                position: u32::try_from(position)
                                    .map_err(|_| NvidiaRefusal::TooLarge)?,
                            });
                        }
                    }
                    // the vocabulary head runs only if some chunk of the pass decides
                    let headless = !group.members.iter().any(|at| destination[*at].is_some());
                    // a pass every run of which ends a ring before its prompt's end is passed over by the drafter (the
                    // shared rule, `tenta_pool_runtime::draft_contexts::ring_passes_over`)
                    let over = group.members.iter().all(|at| {
                        let chunk = &chunks[*at];
                        match (
                            usize::try_from(chunk.first),
                            usize::try_from(chunk.prompt_end),
                        ) {
                            (Ok(first), Ok(end)) => {
                                tenta_pool_runtime::draft_contexts::ring_passes_over(
                                    first,
                                    group.len,
                                    end,
                                    crate::engine::DFLASH_RING_POSITIONS,
                                )
                            }
                            _ => false,
                        }
                    });
                    served.engine.pass_over_drafter(over);
                    // decode rows step as the decode word does; every other chunk is prompt rows
                    // the image plan reads the word's class too: a decode row's pad is no image substitution
                    // a decode group (one row a seat) with a flagged member picks on the card in the step's own wait
                    let picking = group.decode
                        && group
                            .members
                            .iter()
                            .any(|at| matches!(destination[*at], Some(Answer::Pick(_))));
                    let stepped = if picking {
                        served.stepped(&step, true, |engine| engine.step_picks(&step))
                    } else if group.decode {
                        served
                            .stepped(&step, true, |engine| engine.step(&step, 1))
                            .map(|()| None)
                    } else {
                        served
                            .stepped(&step, false, |engine| {
                                engine.step_prompt(&step, group.len, headless)
                            })
                            .map(|()| None)
                    };
                    served.engine.pass_over_drafter(false);
                    let picks = stepped?;
                    let mut read = Vec::new();
                    for (place, &at) in group.members.iter().enumerate() {
                        let chunk = &chunks[at];
                        let seat = index(chunk.slot)?;
                        served
                            .seats
                            .set_held(seat, chunk.first as usize + group.len);
                        match (destination[at], &picks) {
                            (Some(Answer::Pick(_)), Some(records)) => {
                                read.push((at, Got::Picked(record_of(records[place]))));
                            }
                            (Some(_), _) => read.push((
                                at,
                                Got::Row(served.read_row(place * group.len + group.len - 1)?),
                            )),
                            (None, _) => {}
                        }
                    }
                    Ok((read, marks))
                })
                .map_err(|refusal| partial(refusal, true))?;
            ran = true;
            let (answered, marks) = answered;
            self.commit_ring_marks(marks);
            for (at, got) in answered {
                match (got, destination[at]) {
                    (Got::Picked(record), Some(Answer::Pick(record_at))) => {
                        answers[record_at] = record;
                    }
                    (Got::Row(row), answer) => answer_with(answer, &row, rows, answers),
                    (Got::Picked(_), _) => {}
                }
            }
            let elapsed = started.elapsed().as_nanos();
            for &seat in &members {
                self.seats.set_occupancy(seat, elapsed);
            }
        }
        Ok(deciding as u64)
    }

    /// **A call's lone prompt chunk under its cut budget** (ABI 80): admitted with the call, its passes run by the engine's
    /// cut ([`StepEngine::step_prompt_cut`]), each bit for bit the uncut road's: wide ones where the pool lends their scratch
    /// for this call ([`Self::lent_pass_rows`]) and the cut keeps them, else the pass rows'. A cut left in wide passes whose
    /// scratch is lent no more starts again in the pass rows', nothing of it committed, and ends in them. A chunk that
    /// stopped at a layer's end committed nothing (its seat stands where it stood) and answers
    /// [`NvidiaRefusal::StepInFlight`] `a-prompt-pass-cut`; one that ran to its end stands past its rows, its deciding row
    /// (where it decides) answered from its last pass.
    ///
    /// # Errors
    /// The cut's `BUSY`, or a refusal met in its pass ([`Self::run`]'s).
    fn prefill_cut(
        &mut self,
        chunk: &PrefillChunkIn,
        destination: Option<Answer>,
        budget: Duration,
        rows: &mut [&mut [f32]],
        answers: &mut [GreedyPickRepr],
    ) -> NvidiaResult<()> {
        let started = Instant::now();
        let seat = index(chunk.slot)?;
        let first = usize::try_from(chunk.first).map_err(|_| NvidiaRefusal::TooLarge)?;
        let reach = first + chunk.tokens.len();
        let widest = self.engine.cut_pass_rows(seat);
        let pass_rows = match widest {
            Some(widest) => self
                .lent_pass_rows(chunk.tokens.len().min(widest))?
                .min(widest),
            None => self.prompt_pass_rows(),
        };
        // a chunk whose cut goes on is not prepared again: its seat stands where its last committed chunk left it
        let goes_on = self.engine.walks_a_cut(seat);
        let answered = self.run(&[seat], |served| {
            if !goes_on {
                served.prepare(seat, reach, first == 0)?;
            }
            let marks = served.seats.take_marks(std::iter::once((
                seat,
                tenta_pool_runtime::next_pass_first(first, chunk.tokens.len(), false),
            )));
            let step = chunk
                .tokens
                .iter()
                .zip(first..)
                .map(|(&token, position)| {
                    Ok(StepRow {
                        slot: chunk.slot,
                        token,
                        position: u32::try_from(position).map_err(|_| NvidiaRefusal::TooLarge)?,
                    })
                })
                .collect::<NvidiaResult<Vec<_>>>()?;
            let headless = destination.is_none();
            let stopped = served.stepped(&step, false, |engine| {
                engine.step_prompt_cut(&step, pass_rows, headless, budget)
            })?;
            // a chunk stopped at a layer's end commits nothing: the seat stands where it stood
            if stopped {
                return Ok(None);
            }
            served.seats.set_held(seat, reach);
            let last = (chunk.tokens.len() - 1) % pass_rows;
            let row = if headless {
                None
            } else {
                Some(served.read_row(last)?)
            };
            Ok(Some((row, marks)))
        });
        let given = match widest {
            Some(_) => self.give_run_scratch(),
            None => Ok(()),
        };
        let answered = answered?;
        // an unmap refused after a pass that ran: the seat stands, the card is unsure
        given.map_err(rows_partial)?;
        let Some((row, marks)) = answered else {
            // the name after the step refusal's prefix: the record is the shared sentence the host matches whole
            return Err(NvidiaRefusal::StepInFlight(crate::dense::PROMPT_PASS_CUT));
        };
        self.commit_ring_marks(marks);
        if let Some(row) = row {
            answer_with(destination, &row, rows, answers);
        }
        self.seats.set_occupancy(seat, started.elapsed().as_nanos());
        Ok(())
    }

    /// **The chunks of one call in passes that they share** ([`Together`]): `seats[i]` is chunk `i`'s seat, every chunk
    /// already admitted, `destination[i]` where its answer goes. The head is read for the deciding chunks' last rows only,
    /// so a decode row (a deciding chunk of one token) is answered exactly as `decode_batched` answers it. Where a chunk is
    /// flagged for its pick the engine picks every head row on the card ([`StepEngine::greedy_picks`]) and only the
    /// unflagged rows cross; an engine that picks nothing on its card has the flagged rows read and scanned here.
    ///
    /// # Errors
    /// [`NvidiaRefusal::StepInFlight`] `a-prompt-pass-cut` for a call that stopped at a layer's end with nothing
    /// committed, or a refusal met in its passes ([`rows_partial`]).
    fn prefill_together(
        &mut self,
        chunks: &[&PrefillChunkIn],
        seats: &[usize],
        destination: &[Option<Answer>],
        road: Together,
        rows: &mut [&mut [f32]],
        answers: &mut [GreedyPickRepr],
    ) -> NvidiaResult<u64> {
        let partial = rows_partial;
        let mut heads = Vec::new();
        let mut deciding = Vec::new();
        // each head's answer, in head order
        let mut answer_of = Vec::new();
        let mut end = 0usize;
        for (at, (chunk, answer)) in chunks.iter().zip(destination).enumerate() {
            end += chunk.tokens.len();
            if let Some(answer) = answer {
                heads.push(u32::try_from(end - 1).map_err(|_| NvidiaRefusal::TooLarge)?);
                deciding.push(at);
                answer_of.push(*answer);
            }
        }
        let picking = answer_of
            .iter()
            .any(|answer| matches!(answer, Answer::Pick(_)));
        let started = Instant::now();
        let answered = self
            .run(seats, |served| {
                let runs = chunks
                    .iter()
                    .map(|chunk| {
                        Ok(MixedRun {
                            slot: chunk.slot,
                            first: u32::try_from(chunk.first)
                                .map_err(|_| NvidiaRefusal::TooLarge)?,
                            tokens: &chunk.tokens,
                            decode: chunk.decode_row,
                        })
                    })
                    .collect::<NvidiaResult<Vec<_>>>()?;
                let images = match road {
                    Together::Prompts(_) => served.place_images(&runs)?,
                    Together::Mixed => Vec::new(),
                };
                // a call that goes on is not prepared again: its seats stand where their last committed chunks left them
                let goes_on = matches!(road, Together::Prompts(_))
                    && served.engine.resumes_prompts(&runs, &deciding);
                let mut marks = Vec::new();
                for (&seat, run) in seats.iter().zip(&runs) {
                    let first = run.first as usize;
                    if !goes_on {
                        served.prepare(seat, first + run.tokens.len(), first == 0)?;
                    }
                    marks.extend(served.seats.take_marks(std::iter::once((
                        seat,
                        tenta_pool_runtime::next_pass_first(first, run.tokens.len(), false),
                    ))));
                }
                served.make_ring_room(seats.iter().copied())?;
                let call = match road {
                    Together::Mixed => served
                        .engine
                        .step_runs(&runs, &heads)
                        .map(|()| PromptReturn::Ended),
                    Together::Prompts(budget) => {
                        // as on the road of passes by length: a call every chunk of which ends a ring before its
                        // prompt's end is passed over by the drafter
                        let over = chunks.iter().all(|chunk| {
                            tenta_pool_runtime::draft_contexts::ring_passes_over(
                                chunk.first as usize,
                                chunk.tokens.len(),
                                chunk.prompt_end as usize,
                                crate::engine::DFLASH_RING_POSITIONS,
                            )
                        });
                        served.engine.pass_over_drafter(over);
                        let stepped = served.engine.step_prompts(&runs, &deciding, budget);
                        served.engine.pass_over_drafter(false);
                        // no seat moves behind a stop that nobody allowed
                        stepped.and_then(|call| {
                            if budget.is_none() {
                                call.whole()?;
                            }
                            Ok(call)
                        })
                    }
                }
                .map_err(engine_failed("engine-step"))?;
                if call.stopped() {
                    served.hold_image_rows(&images);
                    return Ok(None);
                }
                served.commit_images(images);
                for chunk in chunks {
                    served.seats.set_held(
                        index(chunk.slot)?,
                        chunk.first as usize + chunk.tokens.len(),
                    );
                }
                let picks = if picking {
                    served
                        .engine
                        .greedy_picks(heads.len())
                        .map_err(engine_failed("engine-greedy-picks"))?
                } else {
                    None
                };
                // a head crosses unless the card picked it
                let mut read = Vec::with_capacity(heads.len());
                for (head, answer) in answer_of.iter().enumerate() {
                    if !(matches!(answer, Answer::Pick(_)) && picks.is_some()) {
                        read.push(served.read_row(head)?);
                    }
                }
                Ok(Some((picks, read, marks)))
            })
            .map_err(partial)?;
        let Some((picks, read, marks)) = answered else {
            return Err(NvidiaRefusal::StepInFlight(crate::dense::PROMPT_PASS_CUT));
        };
        self.commit_ring_marks(marks);
        let mut read = read.into_iter();
        for (head, answer) in answer_of.into_iter().enumerate() {
            match (answer, &picks) {
                (Answer::Pick(at), Some(records)) => answers[at] = record_of(records[head]),
                _ => {
                    let row = read.next().ok_or(NvidiaRefusal::Driver {
                        call: "engine-logits",
                        code: -1,
                    })?;
                    answer_with(Some(answer), &row, rows, answers);
                }
            }
        }
        let share = started.elapsed().as_nanos() / seats.len() as u128;
        for &seat in seats {
            self.seats.set_occupancy(seat, share);
        }
        Ok(heads.len() as u64)
    }
}

/// **A group 31 refusal after a pass began, as the word answers it** (`PARTIAL`): a refusal met inside a pass that names
/// its own road's record ([`NvidiaRefusal::BusyAfterEffect`], `ServedModel::run`'s: a room or records shortage, the
/// wait on a state page slot, or the wait on the staged request) crosses as it is, so its group 39 record is that road's and not buried in a sentence;
/// every other refusal (another `BUSY` among them) is [`NvidiaRefusal::PrefillRowsPartial`] naming it.
pub(crate) fn rows_partial(refusal: NvidiaRefusal) -> NvidiaRefusal {
    match refusal {
        refusal @ NvidiaRefusal::BusyAfterEffect(
            AfterEffect::Room { .. }
            | AfterEffect::Records { .. }
            | AfterEffect::StatePages
            | AfterEffect::StagedRequest,
        ) => refusal,
        refusal => NvidiaRefusal::PrefillRowsPartial(refusal.to_string()),
    }
}
