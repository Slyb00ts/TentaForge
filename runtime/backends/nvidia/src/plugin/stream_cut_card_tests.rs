// =============================================================================
// File: stream_cut_card_tests.rs
// Description: The permanent card test of the Stream engine's prompt pass cut at its layers' ends (ABI 80): a lone
//              prompt chunk run under a cut budget, with another seat's decode step between every two segments, and a
//              cut given up and run again, each held bit for bit to the uncut pass: the chunk's row, the seat's page
//              and blocks, the next decode step, and the decode rows stepped between the segments. Hardware, run by hand.
// Example: cargo test -p tenta-backend-nvidia --lib --features nvidia stream_cut_card_tests -- --ignored --nocapture
// =============================================================================

use super::stream_chunk_run_card_tests::{
    chunks_of, differing, keys_of, tokens, with_sealed_qwen4,
};
use crate::plugin::error::NvidiaRefusal;
use crate::plugin::serving::PrefillChunkIn;
use tenta_device::plugin::repr::{BatchedStepRepr, SideRowKey};
use tenta_pool_runtime::side_rows::NgramSideRows;

/// The served window and the seats: the reference, the cut seat, the two seats of the given-up cut, two decoders.
const POSITIONS: u64 = 4_096;
const SEATS: u64 = 6;
/// The prefix every prompt seat writes before the chunk that is cut, on the delta rule's 16-position grid.
const PREFIX: usize = 1_024;
/// The prompt words before the cut chunk: the floor's 128 rows each.
const CHUNK: usize = 128;
/// The chunk that is cut: the host's 256 rows, one wide pass of two pieces, or two passes of 128 with no scratch lent.
const CUT_CHUNK: usize = 256;
/// The decoders' prompt and the most decode steps they take.
const DECODER_PROMPT: usize = 256;
const DECODE_STEPS: usize = 192;
/// The budget every cut call carries: a millisecond, so each segment past the first runs about one layer.
const BUDGET_MS: u16 = 1;

/// The served model of the test.
pub(super) type Served =
    crate::plugin::serving::ServedModel<crate::plugin::span::NvidiaResidentEngine>;

/// **One `prefill_rows` word of `chunk` under `cut_ms`** (zero: none), its side rows staged as the host stages them:
/// `true` where the pass ran to its end (its side rows committed), `false` where it stopped at a layer's end.
pub(super) fn write(
    model: &mut Served,
    side: &mut NgramSideRows,
    chunk: &PrefillChunkIn,
    row: Option<&mut [f32]>,
    cut_ms: u16,
) -> Result<bool, NvidiaRefusal> {
    let staged = side.stage(&keys_of(chunk)).expect("the word's side rows");
    model.stage_side_rows(0, staged.rows)?;
    let answered = match row {
        Some(row) => model.prefill_rows_cut(std::slice::from_ref(chunk), &mut [row], cut_ms),
        None => model.prefill_rows_cut(std::slice::from_ref(chunk), &mut [], cut_ms),
    };
    match answered {
        Ok(_) => {
            side.commit(staged.histories);
            Ok(true)
        }
        Err(NvidiaRefusal::StepInFlight(why)) if why == crate::dense::PROMPT_PASS_CUT => Ok(false),
        Err(refusal) => Err(refusal),
    }
}

/// **One decode step of `slot`** (`token` at `position`), its side rows staged as the host stages them: its row.
pub(super) fn step(
    model: &mut Served,
    side: &mut NgramSideRows,
    vocabulary: usize,
    slot: u32,
    token: u32,
    position: usize,
) -> Result<Vec<f32>, NvidiaRefusal> {
    let steps = [BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot,
        token,
        position: position as u64,
    }];
    let keys = [SideRowKey {
        slot,
        token,
        position: position as u64,
    }];
    let staged = side.stage(&keys).expect("the step's side rows");
    model.stage_side_rows(0, staged.rows)?;
    let mut row = vec![0.0_f32; vocabulary];
    let mut presence = [0_u8; 1];
    model.decode_rows(&steps, &mut presence, &mut [row.as_mut_slice()])?;
    assert_eq!(presence, [1], "the row answered");
    side.commit(staged.histories);
    Ok(row)
}

/// Floats as their bytes.
fn bytes(row: &[f32]) -> Vec<u8> {
    row.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// **A prompt chunk cut at its layers' ends answers the uncut passes' bits** (ABI 80 on the Stream engine, `stream::cut`).
///
/// Qwen4-35B-A3B is loaded as the host loads it, no drafter. Seats 0, 1, 4 and 5 write one prefix of 1,024 tokens, one
/// `prefill_rows` word a 128-row chunk; seats 2 and 3 a decoder's prompt of 256 tokens. Seat 0 then writes the next
/// chunk of 256 rows whole with no pass scratch (two passes of 128, the uncut narrow road) and steps one decode token; seat 2
/// decodes up to 192 tokens plainly (the decoders' reference). Seat 1 writes the same chunk under a budget of one millisecond as
/// one wide pass, answered `BUSY` recorded `a-prompt-pass-cut` after each segment, with one decode step of seat 3 (seat 2's
/// tokens) between every two segments until the chunk ends; then one decode token. Seat 4 is cut once, seat 5's cut gives it up
/// (its first segment), and seat 4's chunk offered again runs from its first layer; then seat 5's, given up in turn, runs again
/// with no scratch lent, across both passes of 128, to its end. Last, seat 5 writes a third chunk whose cut starts in a wide pass
/// and goes on with no scratch lent for one call: it starts again in passes of 128 and ends in them, held to seat 4's.
///
/// **Held bit for bit:** the chunk's deciding row of seats 1, 4 and 5 against seat 0's; seat 1's blocks and page after
/// the chunk against seat 0's (every QSA layer's keys, values and indexer lane; every GDN state, window, n-gram history
/// and indexer ring: the walked copy at its exact bytes, adopted); the decode token after it; each of seat 3's decode
/// rows stepped between segments against seat 2's. The cut is proven taken (more segments than calls answered whole), and
/// no shadow page is held once every pass ended (a cut given up by another key's call gives its page back).
#[test]
#[ignore = "a GPU process: opens card 0 and loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB)"]
fn a_stream_prompt_pass_cut_at_its_layers_answers_the_uncut_bits() {
    let Some(()) = with_sealed_qwen4((POSITIONS, SEATS, 0), |served, model, vocabulary| {
        let mut side = tenta_serving::side_rows::side_rows_of(model, None)
            .expect("the side rows")
            .expect("a qwen4exp model reads side rows");
        let text = tokens(80_211, PREFIX + 2 * CUT_CHUNK + 1, vocabulary as u64);
        let decoder = tokens(31_007, DECODER_PROMPT + DECODE_STEPS, vocabulary as u64);
        served
            .with(|model| {
                for _ in 0..SEATS {
                    let acquired = model.acquire_seat()?;
                    assert_eq!(acquired.exhausted, 0, "a seat id is free");
                    model.reserve_seat(acquired.seat, POSITIONS)?;
                }
                // the prompts before the chunk, one word a chunk
                for slot in [0_u32, 1, 4, 5] {
                    for chunk in chunks_of(slot, &text, 0, &[CHUNK; PREFIX / CHUNK], false, PREFIX + CUT_CHUNK) {
                        assert!(write(model, &mut side, &chunk, None, 0)?, "a whole pass");
                    }
                }
                for slot in [2_u32, 3] {
                    for chunk in chunks_of(slot, &decoder, 0, &[CHUNK; DECODER_PROMPT / CHUNK], false, DECODER_PROMPT) {
                        assert!(write(model, &mut side, &chunk, None, 0)?, "a whole pass");
                    }
                }
                let chunk_at = |slot: u32, first: usize| {
                    let mut chunk = chunks_of(slot, &text, first, &[CUT_CHUNK], true, first + CUT_CHUNK);
                    chunk.pop().expect("the chunk")
                };
                let chunk_of = |slot: u32| chunk_at(slot, PREFIX);
                // the reference: seat 0's chunk whole, its next token; seat 2's decode rows
                let mut reference = vec![0.0_f32; vocabulary];
                let narrow = |model: &mut Served, side: &mut NgramSideRows, chunk: &PrefillChunkIn, row: &mut [f32], cut_ms| {
                    model.with_no_scratch(|model| write(model, side, chunk, Some(row), cut_ms))
                };
                assert!(narrow(model, &mut side, &chunk_of(0), &mut reference, 0)?, "whole");
                let reference_state = model.stream_seat_state(0, 0, PREFIX + CUT_CHUNK);
                let reference_next = step(model, &mut side, vocabulary, 0, text[PREFIX + CUT_CHUNK], PREFIX + CUT_CHUNK)?;
                let mut decoded = Vec::new();
                for at in 0..DECODE_STEPS {
                    decoded.push(step(model, &mut side, vocabulary, 2, decoder[DECODER_PROMPT + at], DECODER_PROMPT + at)?);
                }
                // seat 1: cut, seat 3 stepping between its segments
                let segments_before = model.stream_engine().cut_segments;
                let mut row = vec![0.0_f32; vocabulary];
                let mut between = Vec::new();
                while !write(model, &mut side, &chunk_of(1), Some(row.as_mut_slice()), BUDGET_MS)? {
                    let at = between.len();
                    assert!(at < DECODE_STEPS, "the pass ends within {DECODE_STEPS} segments");
                    between.push(step(model, &mut side, vocabulary, 3, decoder[DECODER_PROMPT + at], DECODER_PROMPT + at)?);
                }
                let segments = model.stream_engine().cut_segments - segments_before;
                assert!(!model.stream_engine().holds_a_cut(), "the ended pass holds no cut");
                let cut_state = model.stream_seat_state(1, 0, PREFIX + CUT_CHUNK);
                let cut_next = step(model, &mut side, vocabulary, 1, text[PREFIX + CUT_CHUNK], PREFIX + CUT_CHUNK)?;
                // seats 4 and 5: each cut once, the other's first segment giving it up, then each run to its end
                let mut given_up = [vec![0.0_f32; vocabulary], vec![0.0_f32; vocabulary]];
                assert!(!write(model, &mut side, &chunk_of(4), Some(given_up[0].as_mut_slice()), BUDGET_MS)?, "seat 4 cut");
                assert!(!write(model, &mut side, &chunk_of(5), Some(given_up[1].as_mut_slice()), BUDGET_MS)?, "seat 5 cut");
                for (slot, row) in [(4_u32, 0_usize), (5, 1)] {
                    let mut calls = 0;
                    let before = model.stream_engine().cut_segments;
                    loop {
                        let ended = if slot == 4 {
                            write(model, &mut side, &chunk_of(slot), Some(given_up[row].as_mut_slice()), BUDGET_MS)?
                        } else {
                            narrow(model, &mut side, &chunk_of(slot), &mut given_up[row], BUDGET_MS)?
                        };
                        if ended {
                            break;
                        }
                        calls += 1;
                        assert!(calls < 4 * DECODE_STEPS, "the pass ends");
                    }
                    println!("seat {slot}: {} segments", model.stream_engine().cut_segments - before);
                }
                // the third chunk of seats 4 (whole, narrow) and 5 (a wide cut that loses its scratch for one call)
                let third = PREFIX + CUT_CHUNK;
                let mut lost = [vec![0.0_f32; vocabulary], vec![0.0_f32; vocabulary]];
                assert!(narrow(model, &mut side, &chunk_at(4, third), &mut lost[0], 0)?, "whole");
                assert!(!write(model, &mut side, &chunk_at(5, third), Some(lost[1].as_mut_slice()), BUDGET_MS)?, "seat 5 cut");
                let mut calls = 0;
                loop {
                    let chunk = chunk_at(5, third);
                    // the scratch is lent again behind the first call without it
                    let ended = if calls == 0 {
                        narrow(model, &mut side, &chunk, &mut lost[1], BUDGET_MS)?
                    } else {
                        write(model, &mut side, &chunk, Some(lost[1].as_mut_slice()), BUDGET_MS)?
                    };
                    if ended {
                        break;
                    }
                    assert_eq!(model.stream_engine().cut_rows_of(5), CHUNK, "the cut ends in the passes it goes on in");
                    calls += 1;
                    assert!(calls < 4 * DECODE_STEPS, "the pass ends");
                }
                let lost_states = [4, 5].map(|seat| model.stream_seat_state(seat, 0, third + CUT_CHUNK));
                assert_eq!(
                    model.stream_engine().shadows_held(),
                    0,
                    "every cut's shadow page went back or became its seat's page"
                );
                println!(
                    "cut: {segments} segments, {} decode steps between them; given up and run again: seats 4 and 5",
                    between.len()
                );
                assert!(segments > 2 && between.len() + 1 == segments, "the pass was cut");
                assert_eq!(differing(&bytes(&row), &bytes(&reference)), 0, "the cut chunk's row");
                for (at, (got, want)) in cut_state.iter().zip(&reference_state).enumerate() {
                    assert_eq!(differing(got, want), 0, "the cut seat's state, part {at}");
                }
                assert_eq!(cut_state.len(), reference_state.len());
                assert_eq!(differing(&bytes(&cut_next), &bytes(&reference_next)), 0, "the step after the cut pass");
                for (at, got) in between.iter().enumerate() {
                    assert_eq!(differing(&bytes(got), &bytes(&decoded[at])), 0, "decode row {at} between segments");
                }
                for (slot, got) in [4, 5].iter().zip(&given_up) {
                    assert_eq!(differing(&bytes(got), &bytes(&reference)), 0, "seat {slot}'s chunk after a give-up");
                }
                assert_eq!(differing(&bytes(&lost[1]), &bytes(&lost[0])), 0, "the chunk whose wide cut lost its scratch");
                for (at, (got, want)) in lost_states[1].iter().zip(&lost_states[0]).enumerate() {
                    assert_eq!(differing(got, want), 0, "the state after a lost scratch, part {at}");
                }
                Ok(())
            })
            .expect("the passes run");
    }) else {
        return;
    };
}
