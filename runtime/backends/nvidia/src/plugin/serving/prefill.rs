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
//! chunk of another length goes in a pass of its own length. Chunks beyond the pass's rows fill further passes.
//!
//! **A chunk's class is the word's, never its width** (ABI 65): a chunk marked `PREFILL_CHUNK_DECODE_ROW` (a mixed
//! round's decode row) is a decode step of its seat, its recurrence the per-token rule; every other chunk, a one-token
//! prompt tail included, is prompt rows, its recurrence the prompt rule in 16-token groups. So a pass never carries
//! both classes as one: the mixed pass takes each run's class, and the passes by length are cut by class too. A prompt
//! chunk of a recurrent model starts on a group origin, refused by name before anything moves otherwise.

use std::time::Instant;

use super::{ServedModel, StepEngine, engine_failed, index};
use crate::engine::{MixedRun, StepRow};
use crate::plugin::error::{AfterEffect, NvidiaRefusal, NvidiaResult};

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

/// The chunks that share one pass, by index into the call: one length and one class.
struct Group {
    len: usize,
    decode: bool,
    members: Vec<usize>,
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

    /// **`prefill_greedy`** (ABI 32 group 33): [`Self::prefill_rows`] with a flag a chunk. A deciding chunk flagged `1`
    /// answers the pick of its last-position row into the next record of `answers`; every other deciding chunk's row
    /// goes to the next destination of `rows`. The deciding rows are read and the flagged ones scanned here: they are
    /// one row a request, at its first token.
    pub(crate) fn prefill_greedy_rows(
        &mut self,
        chunks: &[PrefillChunkIn],
        flags: &[u8],
        rows: &mut [&mut [f32]],
        answers: &mut [tenta_device::plugin::repr::GreedyPickRepr],
    ) -> NvidiaResult<u64> {
        let deciding: Vec<usize> = (0..chunks.len()).filter(|at| chunks[*at].decides).collect();
        let flagged: Vec<usize> = deciding
            .iter()
            .copied()
            .filter(|at| flags[*at] == 1)
            .collect();
        if flags.len() != chunks.len()
            || flags.iter().any(|flag| *flag > 1)
            || answers.len() != flagged.len()
            || rows.len() + flagged.len() != deciding.len()
        {
            return Err(super::malformed(
                "a flag a chunk, a row an unflagged deciding chunk, a record a flagged one",
            ));
        }
        let mut scratch: Vec<Vec<f32>> =
            flagged.iter().map(|_| vec![0.0; self.vocabulary]).collect();
        let written = {
            let mut slots: Vec<&mut [f32]> = Vec::with_capacity(deciding.len());
            let mut destinations = rows.iter_mut();
            let mut spare = scratch.iter_mut();
            for at in &deciding {
                if flags[*at] == 1 {
                    slots.extend(spare.next().map(Vec::as_mut_slice));
                } else {
                    slots.extend(destinations.next().map(|row| &mut **row));
                }
            }
            self.prefill_rows(chunks, &mut slots)?
        };
        for (answer, row) in answers.iter_mut().zip(&scratch) {
            *answer = tenta_device::plugin::repr::GreedyPickRepr::of_row(row);
        }
        Ok(written)
    }

    /// **`prefill_rows`**: every chunk admitted before any runs (a refusal then has no effect), then the chunks in
    /// passes of up to `max_rows` rows, each deciding chunk's last-position logits written into the next destination.
    /// A failure after a dispatch began is [`NvidiaRefusal::PrefillRowsPartial`].
    pub(crate) fn prefill_rows(
        &mut self,
        chunks: &[PrefillChunkIn],
        rows: &mut [&mut [f32]],
    ) -> NvidiaResult<u64> {
        let deciding = chunks.iter().filter(|chunk| chunk.decides).count();
        if chunks.is_empty()
            || rows.len() != deciding
            || rows.iter().any(|row| row.len() != self.vocabulary)
        {
            return Err(super::malformed(
                "a batched prefill answers one vocabulary-wide row per deciding chunk",
            ));
        }
        let mut seats = Vec::with_capacity(chunks.len());
        let mut reaches = Vec::with_capacity(chunks.len());
        let mut runs = Vec::with_capacity(chunks.len());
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
        self.admit_blocks_from(&runs)?;
        self.admit_state_pages(&reaches)?;
        self.admit_rings(&runs)?;

        let mut destination = vec![None; chunks.len()];
        let mut next = 0;
        for (at, chunk) in chunks.iter().enumerate() {
            if chunk.decides {
                destination[at] = Some(next);
                next += 1;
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
        if lengths_differ
            && total_rows <= self.max_rows
            && self.engine.mixed_pass()
            && !images_involved
        {
            // refused before any effect: a seat with a verify run pending takes no other word
            for &seat in &seats {
                self.not_pending(seat)?;
            }
            return self.prefill_mixed(chunks, &seats, rows);
        }
        let mut groups: Vec<Group> = Vec::new();
        for (at, chunk) in chunks.iter().enumerate() {
            let len = chunk.tokens.len();
            let room = (self.max_rows / len).max(1);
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
        for group in &groups {
            let started = Instant::now();
            let members: Vec<usize> = group.members.iter().map(|at| seats[*at]).collect();
            if group.len > self.max_rows {
                // a chunk wider than a pass runs the ordinary way, in passes of its own
                let at = group.members[0];
                let chunk = &chunks[at];
                let row = self
                    .prefill(chunk.slot, chunk.first, &chunk.tokens, self.row_bytes())
                    .map_err(|refusal| partial(refusal, ran))?;
                ran = true;
                if let Some(target) = destination[at] {
                    rows[target].copy_from_slice(&row);
                }
                continue;
            }
            let answered = self
                .run(&members, |served| {
                    let mut step = Vec::with_capacity(group.len * members.len());
                    for &at in &group.members {
                        let chunk = &chunks[at];
                        let seat = index(chunk.slot)?;
                        let first =
                            usize::try_from(chunk.first).map_err(|_| NvidiaRefusal::TooLarge)?;
                        served.prepare(seat, first + group.len, first == 0)?;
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
                    // a pass every run of which ends a ring before its prompt's end is passed over by the drafter
                    let over = group.members.iter().all(|at| {
                        let chunk = &chunks[*at];
                        chunk.first + group.len as u64 + crate::engine::DFLASH_RING_POSITIONS as u64
                            <= chunk.prompt_end
                    });
                    served.engine.pass_over_drafter(over);
                    // decode rows step as the decode word does; every other chunk is prompt rows
                    // the image plan reads the word's class too: a decode row's pad is no image substitution
                    let stepped = if group.decode {
                        served.stepped(&step, true, |engine| engine.step(&step, 1))
                    } else {
                        served.stepped(&step, false, |engine| {
                            engine.step_prompt(&step, group.len, headless)
                        })
                    };
                    served.engine.pass_over_drafter(false);
                    stepped?;
                    let mut read = Vec::new();
                    for (place, &at) in group.members.iter().enumerate() {
                        let chunk = &chunks[at];
                        let seat = index(chunk.slot)?;
                        served
                            .seats
                            .set_held(seat, chunk.first as usize + group.len);
                        if destination[at].is_some() {
                            read.push((at, served.read_row(place * group.len + group.len - 1)?));
                        }
                    }
                    Ok(read)
                })
                .map_err(|refusal| partial(refusal, true))?;
            ran = true;
            for (at, row) in answered {
                if let Some(target) = destination[at] {
                    rows[target].copy_from_slice(&row);
                }
            }
            let elapsed = started.elapsed().as_nanos();
            for &seat in &members {
                self.seats.set_occupancy(seat, elapsed);
            }
        }
        Ok(deciding as u64)
    }

    /// **The chunks of one call as one engine pass** ([`crate::engine::Engine::step_runs`]): `seats[i]` is chunk `i`'s
    /// seat, every chunk already admitted. The head is read for the deciding chunks' last rows only, so a decode row
    /// (a deciding chunk of one token) is answered exactly as `decode_batched` answers it.
    fn prefill_mixed(
        &mut self,
        chunks: &[PrefillChunkIn],
        seats: &[usize],
        rows: &mut [&mut [f32]],
    ) -> NvidiaResult<u64> {
        let partial = rows_partial;
        let mut heads = Vec::new();
        let mut end = 0usize;
        for chunk in chunks {
            end += chunk.tokens.len();
            if chunk.decides {
                heads.push(u32::try_from(end - 1).map_err(|_| NvidiaRefusal::TooLarge)?);
            }
        }
        let started = Instant::now();
        let answered = self
            .run(seats, |served| {
                let mut runs = Vec::with_capacity(chunks.len());
                for chunk in chunks {
                    let seat = index(chunk.slot)?;
                    let first =
                        usize::try_from(chunk.first).map_err(|_| NvidiaRefusal::TooLarge)?;
                    served.prepare(seat, first + chunk.tokens.len(), first == 0)?;
                    runs.push(MixedRun {
                        slot: chunk.slot,
                        first: u32::try_from(first).map_err(|_| NvidiaRefusal::TooLarge)?,
                        tokens: &chunk.tokens,
                        decode: chunk.decode_row,
                    });
                }
                served.make_ring_room(runs.iter().map(|run| run.slot as usize))?;
                served
                    .engine
                    .step_runs(&runs, &heads)
                    .map_err(engine_failed("engine-step"))?;
                for chunk in chunks {
                    served.seats.set_held(
                        index(chunk.slot)?,
                        chunk.first as usize + chunk.tokens.len(),
                    );
                }
                let mut read = Vec::with_capacity(heads.len());
                for head in 0..heads.len() {
                    read.push(served.read_row(head)?);
                }
                Ok(read)
            })
            .map_err(partial)?;
        for (target, row) in answered.into_iter().enumerate() {
            rows[target].copy_from_slice(&row);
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
