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
            && self.images.is_none()
            && total > floor
            && self.engine.wide_pass_rows().is_some()
            && chunks.iter().all(|chunk| !chunk.decode_row);
        if joins {
            // the run is admitted whole before the scratch is taken: a refusal has no effect and counts nothing
            if let Err(refusal) = self.admit_chunk_run(chunks, rows) {
                return (0, Some(refusal));
            }
            // a staged prompt whose reservation found no room for its windows takes them now, once the run is admitted
            // (its chunks' own calls retake them after their own admissions); its blocks from the run's first stay
            let writes: Vec<(usize, usize)> = index(chunks[0].slot)
                .ok()
                .zip(usize::try_from(chunks[0].first).ok())
                .into_iter()
                .collect();
            let reaches: Vec<(usize, usize)> = writes
                .iter()
                .map(|&(seat, first)| (seat, first + total))
                .collect();
            if let Err(refusal) = self.retake_staging_windows(&writes, &reaches) {
                return (0, Some(refusal));
            }
            match self.take_run_scratch(total) {
                Ok(true) => {
                    let widest = self.engine.wide_pass_rows().unwrap_or(floor);
                    let answered = if widest > floor {
                        Some(self.joined_run(chunks, rows, floor, widest))
                    } else {
                        None
                    };
                    let given = self.give_run_scratch();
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
        self.admit_blocks_from(&[(seat, first, reach)])?;
        self.admit_state_pages(&[(seat, reach)])?;
        self.admit_rings(&[(seat, first, reach)])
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
        let answered = self.run(&[seat], |served| {
            served.prepare(seat, reach, first == 0)?;
            // a prompt piece's mark stands at its end: no road gives a written piece back
            let marks = served.seats.take_marks(std::iter::once((
                seat,
                tenta_pool_runtime::next_pass_first(first, tokens.len(), false),
            )));
            let mut at = 0;
            let mut row = Vec::new();
            for (number, pass) in passes.iter().enumerate() {
                let lens: Vec<usize> = pieces[pass.clone()].iter().map(|(len, _)| *len).collect();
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
    /// **What a Stream seat holds after `positions` prompt positions** (the card test's comparison): every arena's bytes
    /// of the blocks covering them (each QSA layer's keys, values, then its indexer lane), then the seat's page (its GDN
    /// states, convolution windows, n-gram history and the indexer's ring), each one entry.
    pub(crate) fn stream_seat_state(&self, seat: usize, positions: usize) -> Vec<Vec<u8>> {
        use crate::engine::pool_device::PoolEngine as _;
        let crate::plugin::span::NvidiaResidentEngine::Stream(engine) = &self.engine else {
            panic!("a Stream model");
        };
        let count = positions.div_ceil(crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize);
        let blocks = self
            .seats
            .blocks_of(seat, count)
            .expect("the seat's blocks");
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
}
