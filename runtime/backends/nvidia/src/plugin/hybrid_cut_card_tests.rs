// =============================================================================
// File: hybrid_cut_card_tests.rs
// Description: The permanent card test of the hybrid engine's prompt calls stopped at a layer's end (ABI 80, ABI 82): lone
//              and packed calls of equal and of mixed lengths under a cut budget, another seat's decode step between
//              every two segments, and a cut given up and run again, each held bit for bit to the same chunks run whole:
//              the deciding rows, the seats' blocks and recurrent pages, the next decode steps, and the decode rows
//              between the segments; and prompts written in pieces beside decode rows (`MixedRounds::piece`) held to
//              their whole chunks. Hardware, run by hand.
// Example: cargo test -p tenta-backend-nvidia --lib --features nvidia hybrid_cut_card_tests -- --ignored --nocapture
// =============================================================================

use super::stream_chunk_run_card_tests::{chunks_of, differing, tokens};
use super::stream_cut_card_tests::Served;
use crate::plugin::error::NvidiaRefusal;
use crate::plugin::serving::PrefillChunkIn;
use tenta_device::plugin::repr::BatchedStepRepr;

/// The served window, the host's prompt chunk here and the pool: the seven seats alive at once, each with a record of
/// 159 MB in the 27B, and the four copies that a cut walks. A call whose copies find no room runs whole.
const WINDOW: (u64, u64, u64) = (4_096, 256, 5 << 30);
/// The positions a seat is promised.
const PROMISED: u64 = 1_280;
/// The seats that decode: the reference, and the one stepped between the segments.
const DECODERS: [u32; 2] = [0, 1];
const DECODER_PROMPT: usize = 256;
/// The budget of a cut call: a millisecond, so each segment past the first runs a layer or a few.
const BUDGET_MS: u16 = 1;

/// The calls held: each seat's positions before the call and its chunk's length, a sum within the pass. A lone full
/// chunk, a prompt from zero, two and four chunks of one length, and lengths that differ, off the kernels' widths too.
const CALLS: [&[(usize, usize)]; 6] = [
    &[(512, 256)],
    &[(0, 256)],
    &[(256, 128), (512, 128)],
    &[(0, 64), (64, 64), (256, 64), (512, 64)],
    &[(0, 97), (256, 40), (512, 16), (768, 7)],
    &[(256, 150), (0, 33)],
];

/// The bytes of a row.
fn bytes(row: &[f32]) -> Vec<u8> {
    row.iter().flat_map(|value| value.to_le_bytes()).collect()
}

/// One prompt call under `cut_ms` (zero: none), its deciding rows into `rows`: whether it ran to its end.
fn write(
    model: &mut Served,
    chunks: &[PrefillChunkIn],
    rows: &mut [Vec<f32>],
    cut_ms: u16,
) -> Result<bool, NvidiaRefusal> {
    let mut rows: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
    match model.prefill_rows_cut(chunks, &mut rows, cut_ms) {
        Ok(_) => Ok(true),
        Err(NvidiaRefusal::StepInFlight(why)) if why == crate::dense::PROMPT_PASS_CUT => Ok(false),
        Err(refusal) => Err(refusal),
    }
}

/// One decode step of `slot`: its row.
fn step(
    model: &mut Served,
    vocabulary: usize,
    slot: u32,
    text: &[u32],
    position: usize,
) -> Result<Vec<u8>, NvidiaRefusal> {
    let steps = [BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot,
        token: text[position],
        position: position as u64,
    }];
    let mut row = vec![0.0_f32; vocabulary];
    let mut presence = [0_u8; 1];
    model.decode_rows(&steps, &mut presence, &mut [row.as_mut_slice()])?;
    assert_eq!(presence, [1], "the row answered");
    Ok(bytes(&row))
}

/// A seat promised its positions, holding none.
fn empty(model: &mut Served) -> Result<u32, NvidiaRefusal> {
    let acquired = model.acquire_seat()?;
    assert_eq!(acquired.exhausted, 0, "a seat id is free");
    model.reserve_seat(acquired.seat, PROMISED)?;
    Ok(acquired.seat)
}

/// Gives a seat back with its record: released alone it keeps its page, and the pages of seats that are done would fill the
/// card, where a cut finds no page to walk in and its call runs whole.
fn leave(model: &mut Served, slot: u32) -> Result<(), NvidiaRefusal> {
    model.release_seat(slot)?;
    model.retire_seat(slot)
}

/// A seat whose prompt's first `held` positions of `text` are written in whole passes.
fn seated(model: &mut Served, text: &[u32], held: usize) -> Result<u32, NvidiaRefusal> {
    let slot = empty(model)?;
    let lengths = vec![WINDOW.1 as usize; held / WINDOW.1 as usize];
    let left = held % WINDOW.1 as usize;
    let lengths: Vec<usize> = lengths
        .into_iter()
        .chain((left > 0).then_some(left))
        .collect();
    for chunk in chunks_of(slot, text, 0, &lengths, false, text.len()) {
        assert!(write(model, &[chunk], &mut [], 0)?, "a whole pass");
    }
    Ok(slot)
}

/// **A prompt call cut at its layers' ends answers the bits of its chunks run whole**, for each call of [`CALLS`]: every
/// chunk runs whole and alone on a seat of its own (the reference), then the same chunks run as one call under a budget
/// of a millisecond with a decode step of another seat between every two segments, then once more behind a cut that the
/// call of another seat gave up. The cut is proven taken: every call stops at least twice.
fn a_cut_prompt_answers_the_whole_ones_bits(file: &str) {
    super::memory_parts_tests::with_served(file, WINDOW, |served, vocabulary| {
        let decoder = tokens(31_007, WINDOW.0 as usize, vocabulary as u64);
        let texts: Vec<Vec<u32>> = (0..4)
            .map(|at| tokens(80_211 + at, WINDOW.0 as usize, vocabulary as u64))
            .collect();
        served
            .with(|model| {
                for slot in DECODERS {
                    assert_eq!(seated(model, &decoder, DECODER_PROMPT)?, slot);
                }
                let mut stepped = DECODER_PROMPT;
                for call in CALLS {
                    let chunk = |slot: u32, at: usize| {
                        let (first, len) = call[at];
                        let mut chunks =
                            chunks_of(slot, &texts[at], first, &[len], true, first + len);
                        chunks.pop().expect("the chunk")
                    };
                    let mut whole = Vec::new();
                    for (at, &(first, len)) in call.iter().enumerate() {
                        let slot = seated(model, &texts[at], first)?;
                        let mut row = vec![vec![0.0_f32; vocabulary]];
                        assert!(
                            write(model, &[chunk(slot, at)], &mut row, 0)?,
                            "a whole pass"
                        );
                        let state = model.hybrid_seat_state(slot as usize, first + len);
                        let next = step(model, vocabulary, slot, &texts[at], first + len)?;
                        whole.push((bytes(&row[0]), state, next));
                        leave(model, slot)?;
                    }
                    for given_up in [false, true] {
                        let cut: Vec<u32> = (0..call.len())
                            .map(|at| seated(model, &texts[at], call[at].0))
                            .collect::<Result<_, _>>()?;
                        let chunks: Vec<PrefillChunkIn> = cut
                            .iter()
                            .enumerate()
                            .map(|(at, &slot)| chunk(slot, at))
                            .collect();
                        let mut rows = vec![vec![0.0_f32; vocabulary]; call.len()];
                        if given_up {
                            assert!(
                                !write(model, &chunks, &mut rows, BUDGET_MS)?,
                                "{call:?} stops"
                            );
                            // another seat's prompt runs whole, and the stopped call starts again
                            let another = seated(model, &decoder, DECODER_PROMPT)?;
                            leave(model, another)?;
                        }
                        let mut segments = 1;
                        while !write(model, &chunks, &mut rows, BUDGET_MS)? {
                            segments += 1;
                            let [one, other] = DECODERS;
                            let row = step(model, vocabulary, one, &decoder, stepped)?;
                            let between = step(model, vocabulary, other, &decoder, stepped)?;
                            assert_eq!(
                                differing(&between, &row),
                                0,
                                "the decode step at {stepped}"
                            );
                            stepped += 1;
                        }
                        println!("{call:?} given_up={given_up}: {segments} segments");
                        assert!(segments > 2, "{call:?} was cut");
                        for (at, &slot) in cut.iter().enumerate() {
                            let end = call[at].0 + call[at].1;
                            let state = model.hybrid_seat_state(slot as usize, end);
                            let next = step(model, vocabulary, slot, &texts[at], end)?;
                            let (row, held, step) = &whole[at];
                            let name = format!("{call:?} given_up={given_up} chunk {at}");
                            assert_eq!(differing(&bytes(&rows[at]), row), 0, "{name}: the row");
                            assert_eq!(state.len(), held.len(), "{name}: the state's parts");
                            for (part, (got, want)) in state.iter().zip(held).enumerate() {
                                assert_eq!(
                                    differing(got, want),
                                    0,
                                    "{name}: part {part} of the state"
                                );
                            }
                            assert_eq!(differing(&next, step), 0, "{name}: the next step");
                        }
                        for slot in cut {
                            leave(model, slot)?;
                        }
                    }
                }
                Ok(())
            })
            .expect("the passes run");
    });
}

/// The served window, the host's prompt chunk and the pool of the pieces' test: a chunk of a server's own width.
const PIECE_WINDOW: (u64, u64, u64) = (4_096, 1_024, 3 << 30);
/// The prompts written in pieces: each its length, two chunks whose last piece of 64 rows leaves one row, and one short of a
/// chunk that ends off a group.
const PIECED: [usize; 2] = [1_217, 713];
/// The rows of the passes' pieces, in turn: up to what a pass of 512 rows holds beside 32 decode rows, in whole tiles, and
/// last a width that changes from pass to pass, as it does where decode rows join.
const PIECES: [&[usize]; 5] = [&[64], &[128], &[256], &[448], &[448, 64, 256, 128]];
/// The decode rows beside every piece.
const RIDERS: usize = 2;

/// **A prompt written in pieces beside decode rows answers the bits of its whole chunks** (`MixedRounds::piece`):
/// for every width of [`PIECES`], the two prompts of [`PIECED`] run in passes of a piece's rows (the last rows of one
/// beside the first of the other, as the planner packs them) with the decode rows of [`RIDERS`] seats in every pass. Held
/// against whole chunks run alone: each prompt's deciding row, its blocks and recurrent pages at every pinned chunk's end
/// (what a snapshot there copies) and at its own, its next decode step, and every decode row against a lone step.
fn a_prompt_in_pieces_answers_the_whole_ones_bits(file: &str) {
    super::memory_parts_tests::with_served(file, PIECE_WINDOW, |served, vocabulary| {
        let grid = PIECE_WINDOW.1 as usize;
        let decoder = tokens(31_007, PIECE_WINDOW.0 as usize, vocabulary as u64);
        let texts: Vec<Vec<u32>> = (0..PIECED.len() as u64)
            .map(|at| tokens(80_211 + at, PIECE_WINDOW.0 as usize, vocabulary as u64))
            .collect();
        served
            .with(|model| {
                // whole chunks, each alone: the state at every chunk's end, the deciding row, the next step
                let mut whole = Vec::new();
                for (text, total) in texts.iter().zip(PIECED) {
                    let slot = empty(model)?;
                    let (mut at, mut states) = (0, Vec::new());
                    let mut row = vec![vec![0.0_f32; vocabulary]];
                    while at < total {
                        let len = grid.min(total - at);
                        let ends = at + len == total;
                        let chunk = chunks_of(slot, text, at, &[len], ends, total);
                        write(model, &chunk, if ends { &mut row } else { &mut [] }, 0)?;
                        at += len;
                        states.push((at, model.hybrid_seat_state(slot as usize, at)));
                    }
                    let next = step(model, vocabulary, slot, text, total)?;
                    whole.push((states, bytes(&row[0]), next));
                    leave(model, slot)?;
                }
                // the decode rows' reference: one seat stepped alone
                let mut alone = Vec::new();
                let reference = seated(model, &decoder, DECODER_PROMPT)?;
                for at in 0..64 {
                    let row = step(model, vocabulary, reference, &decoder, DECODER_PROMPT + at)?;
                    alone.push(row);
                }
                leave(model, reference)?;
                for widths in PIECES {
                    let riders: Vec<u32> = (0..RIDERS)
                        .map(|_| seated(model, &decoder, DECODER_PROMPT))
                        .collect::<Result<_, _>>()?;
                    let slots: Vec<u32> = PIECED
                        .iter()
                        .map(|_| empty(model))
                        .collect::<Result<_, _>>()?;
                    let mut written = [0; PIECED.len()];
                    let mut passes = 0;
                    while written != PIECED {
                        let piece = widths[passes % widths.len()];
                        let (mut left, mut call, mut ended) = (piece, Vec::new(), Vec::new());
                        for (at, &slot) in slots.iter().enumerate() {
                            let (from, total) = (written[at], PIECED[at]);
                            let pinned = (from - from % grid + grid).min(total) - from;
                            let len = if pinned > left {
                                left - left % 16
                            } else {
                                pinned
                            };
                            if len == 0 {
                                continue;
                            }
                            let ends = from + len == total;
                            call.extend(chunks_of(slot, &texts[at], from, &[len], ends, total));
                            ended.extend(ends.then_some(at));
                            written[at] += len;
                            left -= len;
                        }
                        let stands = DECODER_PROMPT + passes;
                        call.extend(riders.iter().map(|&slot| PrefillChunkIn {
                            slot,
                            decides: true,
                            decode_row: true,
                            first: stands as u64,
                            tokens: vec![decoder[stands]],
                            prompt_end: stands as u64 + 1,
                        }));
                        let mut rows = vec![vec![0.0_f32; vocabulary]; ended.len() + RIDERS];
                        write(model, &call, &mut rows, 0)?;
                        let name = format!("pieces of {widths:?}, pass {passes}");
                        for (rider, row) in rows[ended.len()..].iter().enumerate() {
                            let same = differing(&bytes(row), &alone[passes]);
                            assert_eq!(same, 0, "{name}: the decode row of rider {rider}");
                        }
                        for (&at, row) in ended.iter().zip(&rows) {
                            let same = differing(&bytes(row), &whole[at].1);
                            assert_eq!(same, 0, "{name}: the deciding row of prompt {at}");
                        }
                        for (at, &slot) in slots.iter().enumerate() {
                            let Some((_, want)) =
                                whole[at].0.iter().find(|(end, _)| *end == written[at])
                            else {
                                continue;
                            };
                            let got = model.hybrid_seat_state(slot as usize, written[at]);
                            assert_eq!(got.len(), want.len(), "{name}: the state's parts");
                            for (part, (got, want)) in got.iter().zip(want).enumerate() {
                                let same = differing(got, want);
                                assert_eq!(same, 0, "{name}: part {part} of prompt {at}'s state");
                            }
                        }
                        passes += 1;
                    }
                    for (at, &slot) in slots.iter().enumerate() {
                        let next = step(model, vocabulary, slot, &texts[at], PIECED[at])?;
                        let same = differing(&next, &whole[at].2);
                        assert_eq!(
                            same, 0,
                            "pieces of {widths:?}: the next step of prompt {at}"
                        );
                    }
                    println!("pieces of {widths:?}: {passes} passes");
                    for slot in riders.into_iter().chain(slots) {
                        leave(model, slot)?;
                    }
                }
                Ok(())
            })
            .expect("the passes run");
    });
}

#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.5 0.8B Q4_K_M file"]
fn a_small_hybrids_prompt_in_pieces_answers_the_whole_ones_bits() {
    a_prompt_in_pieces_answers_the_whole_ones_bits("bench/Qwen3.5-0.8B-Q4_K_M.gguf");
}

#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B Q4_K_M file"]
fn the_27bs_prompt_in_pieces_answers_the_whole_ones_bits() {
    a_prompt_in_pieces_answers_the_whole_ones_bits("bench/Qwen3.8-27B-Q4_K_M.gguf");
}

/// The release's own matrices (NVFP4), as a GB10 serves them.
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B NVFP4 file"]
fn the_27b_releases_prompt_in_pieces_answers_the_whole_ones_bits() {
    a_prompt_in_pieces_answers_the_whole_ones_bits("bench/qwen38-27b-nvfp4.gguf");
}

#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.5 0.8B Q4_K_M file"]
fn a_small_hybrids_cut_prompt_answers_the_whole_ones_bits() {
    a_cut_prompt_answers_the_whole_ones_bits("bench/Qwen3.5-0.8B-Q4_K_M.gguf");
}

#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B Q4_K_M file"]
fn the_27bs_cut_prompt_answers_the_whole_ones_bits() {
    a_cut_prompt_answers_the_whole_ones_bits("bench/Qwen3.8-27B-Q4_K_M.gguf");
}

/// The release's own matrices (NVFP4), as a GB10 serves them.
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B NVFP4 file"]
fn the_27b_releases_cut_prompt_answers_the_whole_ones_bits() {
    a_cut_prompt_answers_the_whole_ones_bits("bench/qwen38-27b-nvfp4.gguf");
}
