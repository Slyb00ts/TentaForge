// =============================================================================
// File: chunk_run.rs
// Description: ABI 72 group 48 on NVIDIA (the ADR-0013 amendments of 2026-12-04 and 2026-12-08): one seat's consecutive
//              prompt chunks in one word. The Stream engine joins them into wide passes of up to 2,048 rows on the pass
//              scratch record of P, every chunk's rows the bits of its own passes; every other engine, and a run the
//              scratch finds no room for, runs the chunks one `prefill_rows` call each.
// Example: let (completed, stopped) = served.prefill_chunk_run(&chunks, &mut rows);
// =============================================================================

//! **The bits.** A chunk's `prefill_rows` call runs its tokens in passes of the floor's rows from the chunk's own first
//! position ([`ServedModel::prefill`]). The joined road cuts every chunk on that same grid into pieces and lays
//! consecutive pieces side by side in a wide pass ([`StepEngine::step_wide`]), each piece the launches of its own pass
//! where a launch depends on the pass's other rows (the convolutions, the delta rule, the attention's write, indexer and
//! attention) and the whole pass where every row is its own (the products, the norms, the router and the grouped experts,
//! each held a row's own bits at a wide pass's rows by its card tests). So the run's passes and the chunk words' passes
//! leave the seat the same bits, and the deciding row is the last piece's last row
//! (`plugin::stream_chunk_run_card_tests`).
//!
//! **The answer** (the parent amendment's §3). Admitted whole before any effect, a refusal there has no effect and counts
//! nothing. A joined run's passes cross chunk ends, so a failure after its first pass began leaves the seat where nothing
//! can say: `PARTIAL`, the count a lower bound. The chunk road counts the chunks its calls wrote whole and answers the
//! first failing call's own refusal.

use std::time::Instant;

use super::prefill::{PrefillChunkIn, rows_partial};
use super::{ServedModel, StepEngine, index};
use crate::engine::StepRow;
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use tenta_pool_runtime::RunKind;

/// **The most a wide pass waits inside its run for the spills that make its room to land**: a pass's spill is at most
/// its own blocks past the keep tail (128 blocks of 327,680 bytes for Qwen4-35B-A3B's 2,048-row word, under 2 ms at
/// PCIe 4.0's rate), so a wait this long is a lost copy, answered as the room's refusal.
const LANDING_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// The wide passes joined runs have run (the card test's proof that its run took the joined road).
#[cfg(test)]
pub(crate) static JOINED_PASSES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// **A chunk run's answer**: the chunks written whole, and the refusal that stopped the run (none on `OK`).
pub(crate) type RunWritten = (u64, Option<NvidiaRefusal>);

/// **The pieces of a run's chunks**: each chunk cut in passes of `floor` rows from its own first position, as its own
/// `prefill_rows` call cuts it; each piece's length, and the chunk it ends (`Some(index)` for a chunk's last piece).
fn pieces_of(chunks: &[PrefillChunkIn], floor: usize) -> Vec<(usize, Option<usize>)> {
    let mut pieces = Vec::new();
    for (at, chunk) in chunks.iter().enumerate() {
        let len = chunk.tokens.len();
        let mut done = 0;
        while done < len {
            let piece = floor.min(len - done);
            done += piece;
            pieces.push((piece, (done == len).then_some(at)));
        }
    }
    pieces
}

/// **The wide passes of a run's pieces**: consecutive pieces joined while their rows stay within `widest`, each pass the
/// range of pieces it carries.
fn passes_of(pieces: &[(usize, Option<usize>)], widest: usize) -> Vec<std::ops::Range<usize>> {
    let mut passes = Vec::new();
    let (mut from, mut rows) = (0, 0);
    for (at, (len, _)) in pieces.iter().enumerate() {
        if rows > 0 && rows + len > widest {
            passes.push(from..at);
            (from, rows) = (at, 0);
        }
        rows += len;
    }
    if rows > 0 {
        passes.push(from..pieces.len());
    }
    passes
}

impl<E: StepEngine> ServedModel<E> {
    /// **`prefill_chunk_run`** (ABI 72 group 48): `chunks` one seat's consecutive prompt chunks, admitted by the word's
    /// boundary (`repr::admit_prefill_chunk_run`), the last alone deciding into `rows`. Joined into wide passes where the
    /// engine runs them and the pass scratch is taken for them, else the chunks' own `prefill_rows` calls. Answers the
    /// chunks written whole and the refusal that stopped the run.
    pub(crate) fn prefill_chunk_run(
        &mut self,
        chunks: &[PrefillChunkIn],
        rows: &mut [&mut [f32]],
    ) -> RunWritten {
        let floor = self.prompt_pass_rows();
        let total: usize = chunks.iter().map(|chunk| chunk.tokens.len()).sum();
        let joins = chunks.len() > 1
            && self.images_run_as_text()
            && total > floor
            && self.engine.wide_pass_rows().is_some()
            && chunks.iter().all(|chunk| !chunk.decode_row);
        if joins {
            // the run is admitted whole before the scratch is taken: a refusal has no effect and counts nothing
            if let Err(refusal) = self.admit_chunk_run(chunks, rows) {
                return (0, Some(refusal));
            }
            // a staged prompt whose reservation found no room for its windows takes them now, once the run is admitted
            // (its chunks' own calls retake them after their own admissions); its blocks from the run's first stay, and
            // the blocks the admission backed (`Self::room_reach`) stay below any cut
            let writes: Vec<(usize, usize)> = index(chunks[0].slot)
                .ok()
                .zip(usize::try_from(chunks[0].first).ok())
                .into_iter()
                .collect();
            let reaches: Vec<(usize, usize)> = writes
                .iter()
                .map(|&(seat, first)| (seat, first + self.room_reach(chunks, total)))
                .collect();
            let through = writes.first().map_or(0, |&(_, first)| first + total);
            if let Err(refusal) = self.retake_staging_windows(&writes, &reaches, through) {
                return (0, Some(refusal));
            }
            let growth = match self.seats.batch_growth(&reaches) {
                Ok(growth) => growth,
                Err(refusal) => return (0, Some(refusal)),
            };
            // a span by layers holds its wide rows for good and runs the run's passes in one call, its stages overlapped
            if self.engine.runs_wide_runs() {
                let widest = self.engine.wide_pass_rows().unwrap_or(floor);
                if widest > floor {
                    return self.joined_run(chunks, rows, floor, widest);
                }
            }
            match self.take_run_scratch(total, &writes, growth) {
                Ok(true) => {
                    let widest = self.engine.wide_pass_rows().unwrap_or(floor);
                    let answered = if widest > floor {
                        Some(self.joined_run(chunks, rows, floor, widest))
                    } else {
                        None
                    };
                    // a run that ends its prompt leaves no run to take the spare again: where a seat's row maps a store
                    // slot its bytes go back to `P` now, so the first decode word's fill ahead backs the extents the
                    // stored blocks come back to
                    let ends_its_prompt = chunks.last().is_some_and(|chunk| chunk.decides);
                    let given = self.give_run_scratch().and_then(|()| {
                        if ends_its_prompt && self.seats.rows_in_the_store() {
                            self.give_back_pass_scratch(false).map(drop)
                        } else {
                            Ok(())
                        }
                    });
                    match (answered, given) {
                        (Some(answer), Ok(())) => return answer,
                        // the scratch's unmap refused after a run that answered: the seat stands, the card is unsure
                        (Some((completed, _)), Err(refusal)) => {
                            return (completed, Some(rows_partial(refusal)));
                        }
                        (None, Ok(())) => {}
                        (None, Err(refusal)) => return (0, Some(refusal)),
                    }
                }
                Ok(false) => {}
                Err(refusal) => return (0, Some(refusal)),
            }
        }
        self.chunk_by_chunk(chunks, rows)
    }

    /// **[`Self::prefill_chunk_run`] under the run's cut budget** (ABI 93), `cut_ms` milliseconds, zero for none. An engine
    /// that takes a call's prompt rows together ([`StepEngine::packs_prompts`]) has the chunks as the one chunk they join
    /// to, which may stop as a call of `prefill_rows` may ([`Self::prefill_rows_cut`]): nothing committed, no chunk counted,
    /// and the same run goes on. The other engines, and a pool whose passes make their own room, write the run whole.
    pub(crate) fn prefill_chunk_run_cut(
        &mut self,
        chunks: &[PrefillChunkIn],
        rows: &mut [&mut [f32]],
        cut_ms: u16,
    ) -> RunWritten {
        let total = chunks.iter().map(|chunk| chunk.tokens.len()).sum();
        let (Some(first), Some(last)) = (chunks.first(), chunks.last()) else {
            return self.prefill_chunk_run(chunks, rows);
        };
        if cut_ms == 0 || self.seats.card_spills() || !self.engine.packs_prompts(total, true) {
            return self.prefill_chunk_run(chunks, rows);
        }
        let joined = PrefillChunkIn {
            slot: first.slot,
            decides: last.decides,
            decode_row: false,
            first: first.first,
            tokens: chunks
                .iter()
                .flat_map(|chunk| chunk.tokens.iter().copied())
                .collect(),
            prompt_end: last.prompt_end,
        };
        let starts: Result<Vec<u32>, _> = chunks
            .iter()
            .map(|chunk| u32::try_from(chunk.first))
            .collect();
        let answered = starts
            .map_err(|_| NvidiaRefusal::TooLarge)
            .and_then(|starts| self.admit_group_origin(starts))
            .and_then(|()| self.prefill_rows_cut(&[joined], rows, cut_ms));
        match answered {
            Ok(_) => (chunks.len() as u64, None),
            Err(refusal) => (0, Some(refusal)),
        }
    }

    /// **One prompt chunk past the floor's rows as one wide pass** (the call and the chunk admitted): its pieces the floor's
    /// passes, bit for bit ([`Self::joined_run`]), over the scratch the pool lends ([`Self::lent_pass_rows`]). Answers the
    /// chunk's deciding row (empty where it decides nothing); `None`, nothing written, where no scratch is lent: the chunk
    /// then runs in the floor's passes. The chunk's blocks were made before the scratch was lent, which takes only what is
    /// free beside them. Two passes of 128 rows of Qwen4-35B-A3B took
    /// 91 ms on a 3090 where one of 256 takes a third less, and every call beside writers carries one such chunk.
    ///
    /// # Errors
    /// A refusal met in the pass, or a driver refusal of the scratch.
    pub(super) fn chunk_as_one_pass(
        &mut self,
        chunk: &PrefillChunkIn,
    ) -> NvidiaResult<Option<Vec<f32>>> {
        let floor = self.prompt_pass_rows();
        let widest = self.lent_pass_rows(chunk.tokens.len())?;
        if widest <= floor {
            return Ok(None);
        }
        let mut row = vec![0.0; if chunk.decides { self.vocabulary } else { 0 }];
        let one = std::slice::from_ref(chunk);
        let (_, stopped) = if chunk.decides {
            self.joined_run(one, &mut [row.as_mut_slice()], floor, widest)
        } else {
            self.joined_run(one, &mut [], floor, widest)
        };
        let given = self.give_run_scratch();
        if let Some(refusal) = stopped {
            return Err(refusal);
        }
        // an unmap refused after a pass that ran: the seat stands, the card is unsure
        given.map_err(rows_partial)?;
        Ok(Some(row))
    }

    /// **The run as its chunks' own `prefill_rows` calls**, stopped at the first that does not answer `OK`, its refusal
    /// kept with the count of the chunks before it.
    fn chunk_by_chunk(&mut self, chunks: &[PrefillChunkIn], rows: &mut [&mut [f32]]) -> RunWritten {
        let last = chunks.len() - 1;
        for (at, chunk) in chunks.iter().enumerate() {
            let one = std::slice::from_ref(chunk);
            let called = if at == last {
                self.prefill_rows(one, rows)
            } else {
                self.prefill_rows(one, &mut [])
            };
            if let Err(refusal) = called {
                return (at as u64, Some(refusal));
            }
        }
        (chunks.len() as u64, None)
    }

    /// **The joined run's admission**, every check of its chunks' `prefill_rows` calls over the whole run before any
    /// effect: the seat, the run's first position and every chunk's group origin, the tokens, the pool's blocks, the
    /// state page and the rings through the run's end, and one destination owed by a deciding last chunk.
    fn admit_chunk_run(
        &mut self,
        chunks: &[PrefillChunkIn],
        rows: &[&mut [f32]],
    ) -> NvidiaResult<()> {
        let deciding = chunks.last().is_some_and(|chunk| chunk.decides);
        if rows.len() != usize::from(deciding)
            || rows.iter().any(|row| row.len() != self.vocabulary)
        {
            return Err(super::malformed(
                "a chunk run answers one vocabulary-wide row for its deciding last chunk",
            ));
        }
        let seat = index(chunks[0].slot)?;
        let origins = chunks
            .iter()
            .map(|chunk| u32::try_from(chunk.first).map_err(|_| NvidiaRefusal::TooLarge))
            .collect::<NvidiaResult<Vec<u32>>>()?;
        self.admit_group_origin(origins)?;
        let tokens: Vec<u32> = chunks
            .iter()
            .flat_map(|chunk| chunk.tokens.iter().copied())
            .collect();
        let first = self.admit_run(seat, chunks[0].first, &tokens)?;
        let reach = first + tokens.len();
        if self.images.is_some() {
            let row = |(&token, position): (&u32, usize)| StepRow {
                slot: chunks[0].slot,
                token,
                position: position as u32,
            };
            let rows: Vec<StepRow> = tokens.iter().zip(first..).map(row).collect();
            let restarted: &[usize] = if first == 0 { &[seat] } else { &[] };
            self.precheck_images(&[&rows], restarted, false)?;
        }
        self.admit_blocks_from(&[(
            seat,
            first,
            first + self.room_reach(chunks, tokens.len()),
            RunKind::Prompt,
        )])?;
        self.admit_state_pages(&[(seat, reach)])?;
        self.admit_rings(&[(seat, first, reach)])
    }

    /// **The positions past the run's first whose card room its admission makes**: every one of its `total` where the pool
    /// has no host store; beside a store, its first chunk's alone (as that chunk's own call admits it), each wide pass
    /// making its own room before it runs ([`Self::prepare_pass`]): the seat's promise counts the store, and the run's
    /// every block beside the widest word's pass scratch passes the card (Qwen4-35B-A3B's 32K prompt on a 3090: 2,100
    /// blocks of 327,680 bytes and 726 MB of scratch in about 1.0 GB of `P`).
    fn room_reach(&self, chunks: &[PrefillChunkIn], total: usize) -> usize {
        if self.seats.card_spills() {
            chunks.first().map_or(total, |chunk| chunk.tokens.len())
        } else {
            total
        }
    }

    /// **A wide pass's seat made ready through `reach`** ([`Self::prepare`]): its room made on the shared room road, the
    /// seat's own oldest blocks spilled below its keep tail where the card lacks it. A spill still landing holds the room
    /// (`pool_room_short` with `landing`): the run waits for its landing inside the word, at most [`LANDING_WAIT`], and
    /// asks once more, so a run never answers `BUSY` after its first pass (its seat stands mid-run).
    ///
    /// # Errors
    /// As [`Self::prepare`].
    fn prepare_pass(&mut self, seat: usize, reach: usize, from_zero: bool) -> NvidiaResult<()> {
        let prepared = self.prepare(seat, reach, from_zero);
        if prepared.is_ok() || self.seats.shared().landing_blocks() == 0 {
            return prepared;
        }
        tenta_pool_runtime::SeatPool::land_spill_jobs(self, Instant::now() + LANDING_WAIT)?;
        self.rename_spilled_blocks();
        self.prepare(seat, reach, from_zero)
    }

    /// **The card's room for a lone prompt's next run, made at the end of a run beside a host store**: the room road
    /// (`card_room`) asked for the blocks of `[from, reach)`, the seat's own oldest blocks spilled below its keep tail where
    /// `P` cannot back them, and the spills landed, so the card's free blocks hold the next run. The host cuts a run to the
    /// blocks the card holds free (`chunk_run_room`): each pass made only its own room, so at a promise past the card
    /// every run after the free blocks ran out was cut there and its next chunks crossed alone (Qwen4-35B-A3B's 64K prompt
    /// on one 3090: 28 chunks of 256 rows alone at 110 ms where a wide pass runs one in 56). The spills are those the next
    /// run's first pass would make; nothing is mapped. An ordinary `BUSY` (the room short) leaves the run as it is.
    ///
    /// # Errors
    /// A room road that failed after the table moved, or a landing lost.
    fn room_for_the_next_run(
        &mut self,
        seat: usize,
        from: usize,
        reach: usize,
    ) -> NvidiaResult<()> {
        if reach <= from {
            return Ok(());
        }
        match self.card_room(seat, from, reach, &[]) {
            Err(refusal) if crate::engine::pool_device::ordinary_busy(&refusal) => {}
            made => made?,
        }
        if self.seats.shared().landing_blocks() > 0 {
            tenta_pool_runtime::SeatPool::land_spill_jobs(self, Instant::now() + LANDING_WAIT)?;
            self.rename_spilled_blocks();
        }
        Ok(())
    }

    /// **The joined run's passes** (admitted, the pass scratch mapped to `widest` rows): the pieces of the floor's grid
    /// joined into wide passes, the seat standing at each pass's end; the deciding row read from the last pass's last row.
    fn joined_run(
        &mut self,
        chunks: &[PrefillChunkIn],
        rows: &mut [&mut [f32]],
        floor: usize,
        widest: usize,
    ) -> RunWritten {
        let seat = match index(chunks[0].slot) {
            Ok(seat) => seat,
            Err(refusal) => return (0, Some(refusal)),
        };
        let slot = chunks[0].slot;
        let first = chunks[0].first as usize;
        let tokens: Vec<u32> = chunks
            .iter()
            .flat_map(|chunk| chunk.tokens.iter().copied())
            .collect();
        let reach = first + tokens.len();
        let deciding = chunks.last().is_some_and(|chunk| chunk.decides);
        let pieces = pieces_of(chunks, floor);
        let passes = passes_of(&pieces, widest);
        let completed = std::cell::Cell::new(0_u64);
        let ran = std::cell::Cell::new(false);
        let started = Instant::now();
        self.tell_prompt_ends(chunks);
        // beside a host store each pass makes its own room, the seat's own oldest blocks spilled as the run grows
        let per_pass = self.seats.card_spills();
        let width_of = |pass: &std::ops::Range<usize>| -> usize {
            pieces[pass.clone()].iter().map(|(len, _)| *len).sum()
        };
        let first_reach = if per_pass {
            first + passes.first().map_or(0, width_of)
        } else {
            reach
        };
        let answered = self.run(&[seat], |served| {
            served.prepare_pass(seat, first_reach, first == 0)?;
            // a prompt piece's mark stands at its end: no road gives a written piece back
            let marks = served.seats.take_marks(std::iter::once((
                seat,
                tenta_pool_runtime::next_pass_first(first, tokens.len(), false),
            )));
            let mut at = 0;
            let mut row = Vec::new();
            // **a span by layers runs the whole run in one call**, its stages overlapping the passes (no pass makes its
            // own room: a span holds no host store)
            if served.engine.runs_wide_runs() && !per_pass {
                let mut steps = Vec::with_capacity(passes.len());
                for pass in &passes {
                    let lens: Vec<usize> =
                        pieces[pass.clone()].iter().map(|(len, _)| *len).collect();
                    let width: usize = lens.iter().sum();
                    let step = tokens[at..at + width]
                        .iter()
                        .zip(first + at..)
                        .map(|(&token, position)| {
                            Ok(StepRow {
                                slot,
                                token,
                                position: u32::try_from(position)
                                    .map_err(|_| NvidiaRefusal::TooLarge)?,
                            })
                        })
                        .collect::<NvidiaResult<Vec<_>>>()?;
                    at += width;
                    steps.push((step, lens));
                }
                let all: Vec<StepRow> = steps
                    .iter()
                    .flat_map(|(step, _)| step.iter().copied())
                    .collect();
                let wide: Vec<crate::plugin::WidePass<'_>> = steps
                    .iter()
                    .enumerate()
                    .map(|(number, (step, lens))| crate::plugin::WidePass {
                        rows: step,
                        pieces: lens,
                        headless: !(deciding && number + 1 == steps.len()),
                    })
                    .collect();
                served.stepped(&all, false, |engine| engine.step_wide_run(&wide))?;
                ran.set(true);
                #[cfg(test)]
                JOINED_PASSES.fetch_add(wide.len(), std::sync::atomic::Ordering::Relaxed);
                served.seats.set_held(seat, first + at);
                if let Some(chunk) = passes.last().and_then(|pass| pieces[pass.end - 1].1) {
                    completed.set(chunk as u64 + 1);
                }
                if deciding {
                    let width = steps.last().map_or(0, |(step, _)| step.len());
                    row = served.read_row(width - 1)?;
                }
                return Ok((row, marks));
            }
            for (number, pass) in passes.iter().enumerate() {
                let lens: Vec<usize> = pieces[pass.clone()].iter().map(|(len, _)| *len).collect();
                let width: usize = lens.iter().sum();
                if per_pass && number > 0 {
                    served.prepare_pass(seat, first + at + width, false)?;
                }
                let step = tokens[at..at + width]
                    .iter()
                    .zip(first + at..)
                    .map(|(&token, position)| {
                        Ok(StepRow {
                            slot,
                            token,
                            position: u32::try_from(position)
                                .map_err(|_| NvidiaRefusal::TooLarge)?,
                        })
                    })
                    .collect::<NvidiaResult<Vec<_>>>()?;
                let head = deciding && number + 1 == passes.len();
                served.stepped(&step, false, |engine| engine.step_wide(&step, &lens, !head))?;
                ran.set(true);
                #[cfg(test)]
                JOINED_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                at += width;
                served.seats.set_held(seat, first + at);
                if let Some(chunk) = pieces[pass.end - 1].1 {
                    completed.set(chunk as u64 + 1);
                }
                if head {
                    row = served.read_row(width - 1)?;
                }
            }
            Ok((row, marks))
        });
        match answered {
            Ok((row, marks)) => {
                self.commit_ring_marks(marks);
                self.seats.set_occupancy(seat, started.elapsed().as_nanos());
                // the prompt goes on: the card's room for its next run is made now, so the host's room check
                // (`chunk_run_room`) finds a whole run where the card held only this one's blocks (a chunk crossing alone
                // makes room for nothing: others write beside it); the run committed whole, so a refusal here is no part of its answer (the next call meets its cause itself)
                let prompt_end = chunks.last().map_or(reach, |chunk| {
                    usize::try_from(chunk.prompt_end).unwrap_or(reach)
                });
                if per_pass
                    && !deciding
                    && chunks.len() > 1
                    && let Err(refusal) =
                        self.room_for_the_next_run(seat, reach, (reach + widest).min(prompt_end))
                {
                    eprintln!(
                        "tenta-backend-nvidia next_run_room_refused seat={seat} at={reach} cause=\"{refusal}\""
                    );
                }
                if let Some(destination) = rows.first_mut() {
                    destination.copy_from_slice(&row);
                }
                (chunks.len() as u64, None)
            }
            // before any pass ran, a retryable refusal (BUSY: the room's admissions refuse before anything moves) is the
            // call's own, with no effect, as `prefill_rows` answers it; once one ran, a joined run cut short leaves its
            // seat where nothing can say (its passes cross chunk ends)
            Err(refusal)
                if !ran.get() && refusal.status() == tenta_device::plugin::status::Status::BUSY =>
            {
                (0, Some(refusal))
            }
            Err(refusal) => (completed.get(), Some(rows_partial(refusal))),
        }
    }
}

#[cfg(test)]
impl ServedModel<crate::plugin::span::NvidiaResidentEngine> {
    /// **What a seat of the hybrid engine holds after `positions` prompt positions**, whole blocks: every attention layer's
    /// keys and values, then the seat's recurrent page, each one entry.
    pub(crate) fn hybrid_seat_state(&self, seat: usize, positions: usize) -> Vec<Vec<u8>> {
        use crate::engine::pool_device::PoolEngine as _;
        let crate::plugin::span::NvidiaResidentEngine::Card(engine) = &self.engine else {
            panic!("a hybrid model on one card");
        };
        let count = positions / crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize;
        let blocks = self
            .seats
            .blocks_of(seat, count)
            .expect("the seat's blocks");
        // it waits for the stream, so the blocks read behind it are written
        let page = StepEngine::snapshot_slot(&**engine, seat).expect("the page");
        let size = engine.pool_block_size();
        let block = |(buffer, at): (&crate::driver::DeviceBuffer, usize)| {
            let mut bytes = vec![0_u8; size];
            let view = buffer.view(at * size, size);
            view.and_then(|view| view.read(&mut bytes))
                .expect("a block read");
            bytes
        };
        let arenas = engine.arena_buffers().into_iter();
        let places = arenas.flat_map(|buffer| blocks.iter().map(move |&at| (buffer, at as usize)));
        places.map(block).chain([page]).collect()
    }

    /// **What a Stream seat holds after `positions` prompt positions** (the card test's comparison): every arena's bytes
    /// of the blocks covering them from the one holding position `from` (each QSA layer's keys, values, then its indexer
    /// lane; a block of the card's: a stored block is not read), then the seat's page (its GDN states, convolution
    /// windows, n-gram history and the indexer's ring), each one entry.
    pub(crate) fn stream_seat_state(
        &self,
        seat: usize,
        from: usize,
        positions: usize,
    ) -> Vec<Vec<u8>> {
        use crate::engine::pool_device::PoolEngine as _;
        let crate::plugin::span::NvidiaResidentEngine::Stream(engine) = &self.engine else {
            panic!("a Stream model");
        };
        let count = positions.div_ceil(crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize);
        let first = from / crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize;
        let blocks = self
            .seats
            .blocks_of(seat, count)
            .expect("the seat's blocks")
            .split_off(first.min(count));
        engine.stream.synchronize().expect("the card waits");
        let mut held = Vec::new();
        for (arena, buffer) in engine.arena_buffers().into_iter().enumerate() {
            let size = engine.arena_block_size(arena);
            for &block in &blocks {
                let mut bytes = vec![0_u8; size];
                buffer
                    .view(block as usize * size, size)
                    .and_then(|view| view.read(&mut bytes))
                    .expect("a block read");
                held.push(bytes);
            }
        }
        held.push(StepEngine::snapshot_slot(&**engine, seat).expect("the page"));
        held
    }

    /// **Seat `seat`'s recurrent state read with the card at rest** (the snapshot card test's reference).
    pub(crate) fn snapshot_state(&self, seat: usize) -> Vec<u8> {
        StepEngine::snapshot_slot(&self.engine, seat).expect("the state")
    }

    /// The first `bytes` bytes of a published handle's page, `None` where the store holds no such handle.
    pub(crate) fn snapshot_page(&self, handle: u64, bytes: usize) -> Option<Vec<u8>> {
        let mut page = vec![0_u8; bytes];
        self.shares.read_page(handle, 0, &mut page).then_some(page)
    }

    /// What the store's fill made of its budget's pages.
    pub(crate) fn snapshot_fill(&self) -> Option<crate::plugin::pinned_pool::Filled> {
        self.shares.filled().cloned()
    }

    /// **A Stream group's rank engines** (the group's decode graph card test's switch and figures).
    pub(crate) fn stream_group_ranks(&mut self) -> &mut [crate::stream::NvidiaStreamEngine] {
        let crate::plugin::span::NvidiaResidentEngine::StreamGroup(group) = &mut self.engine else {
            panic!("a Stream group");
        };
        group.stream_ranks_mut()
    }

    /// **The Stream engine itself** (the decode graph card test's switch and figures).
    pub(crate) fn stream_engine(&mut self) -> &mut crate::stream::NvidiaStreamEngine {
        let crate::plugin::span::NvidiaResidentEngine::Stream(engine) = &mut self.engine else {
            panic!("a Stream model");
        };
        engine
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(first: u64, len: usize) -> PrefillChunkIn {
        PrefillChunkIn {
            slot: 0,
            decides: false,
            decode_row: false,
            first,
            tokens: vec![1; len],
            prompt_end: 1 << 20,
        }
    }

    /// **A run's pieces are its chunks' own passes, joined while they fit a wide pass**: a chunk past the floor is cut
    /// from its own first position, a tail chunk is one piece, and no wide pass is wider than its rows or splits a
    /// piece.
    ///
    /// **Mutation caught:** pieces cut on the run's grid rather than each chunk's (a 200-row chunk's second piece of 72
    /// would start a 128-row piece across the next chunk), or a pass that takes a piece past its rows.
    #[test]
    fn a_runs_pieces_are_its_chunks_own_passes_joined_to_the_widest() {
        let chunks = [
            chunk(0, 128),
            chunk(128, 200),
            chunk(328, 128),
            chunk(456, 40),
        ];
        let pieces = pieces_of(&chunks, 128);
        assert_eq!(
            pieces,
            vec![
                (128, Some(0)),
                (128, None),
                (72, Some(1)),
                (128, Some(2)),
                (40, Some(3)),
            ]
        );
        assert_eq!(passes_of(&pieces, 256), vec![0..2, 2..5]);
        assert_eq!(passes_of(&pieces, 2048), vec![0..5]);
        assert_eq!(passes_of(&pieces, 128), vec![0..1, 1..2, 2..3, 3..4, 4..5]);
        let sixteen: Vec<PrefillChunkIn> = (0..20).map(|i| chunk(128 * i, 128)).collect();
        let passes = passes_of(&pieces_of(&sixteen, 128), 2048);
        assert_eq!(passes, vec![0..16, 16..20]);
    }

    /// **A run of NemoChonk Nano reaches its engine as the rows that read the experts together**, through the enum that every
    /// served word crosses: eight chunks of a block each, as many as the widest word holds, are one pass. The engine stands on no
    /// card, and only its own words refuse a run whose first pass asks for its scores.
    ///
    /// **Mutation caught:** an arm that leaves the engine out of one of the four words, or a widest pass of one block, after
    /// which every chunk runs alone and answers the same bits, or out of the question for its room, after which a pass
    /// refuses in the middle of its work.
    #[test]
    fn a_run_of_nano_reaches_its_engine_as_one_pass() {
        use crate::plugin::nano::CudaNanoEngine;
        use crate::plugin::span::NvidiaResidentEngine;
        let mut engine = NvidiaResidentEngine::Nano(Box::new(CudaNanoEngine::on_no_card()));
        let widest = StepEngine::wide_pass_rows(&engine).unwrap();
        assert_eq!(widest, crate::plugin::NANO_RUN_WORDS[0]);
        assert!(StepEngine::runs_wide_runs(&engine));
        // the question of a word's admission, which an arm left out would answer with a yes: no card has no room
        assert!(!StepEngine::has_room_for(&engine, 0, 1));
        let block = crate::plugin::NANO_BLOCK_ROWS;
        let chunks: Vec<_> = (0..16).map(|i| chunk((block * i) as u64, block)).collect();
        let pieces = pieces_of(&chunks, block);
        assert_eq!(passes_of(&pieces, widest), vec![0..8, 8..16]);
        let pass = |headless| crate::plugin::WidePass {
            rows: &[],
            pieces: &[],
            headless,
        };
        let refused = StepEngine::step_wide_run(&mut engine, &[pass(false), pass(true)]);
        assert!(refused.unwrap_err().0.contains("before its end"));
    }
}
