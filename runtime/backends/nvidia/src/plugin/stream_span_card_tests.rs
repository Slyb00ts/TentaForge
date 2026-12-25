// =============================================================================
// File: stream_span_card_tests.rs
// Description: The permanent card test of the Stream engine spanned by layers (group 23, `stream::span`): Qwen4-35B-A3B
//              admitted, produced, uploaded and sealed over two cards as the host loads a span; one prompt run as a
//              wavefront of three wide passes (both hand-off slots taken twice over) against the same prompt one word a
//              chunk, and one seat decoding alone against two decoding in one batch, every row compared bit for bit.
//              Hardware, run by hand on two cards.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 cargo test -p tenta-backend-nvidia --lib --features nvidia
//          stream_span_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::stream_chunk_run_card_tests::{
    Spread, chunks_of, keys_of, tokens, with_sealed_qwen4_on,
};
use crate::plugin::serving::chunk_run::JOINED_PASSES;
use std::sync::atomic::Ordering;
use tenta_device::plugin::repr::{BatchedStepRepr, SideRowKey};

/// The span's layer ends: twenty layers a card.
const SPAN: [u32; 2] = [20, 40];
/// The served window and the seats.
const POSITIONS: u64 = 8_192;
const SEATS: u64 = 3;
/// The decode steps after the prompt.
const STEPS: usize = 4;

/// The prompt's chunks: forty of the host's 128 rows and a deciding tail of 64, 5,184 tokens, so one chunk run joins them
/// into three wide passes (2,048, 2,048 and 1,088 rows): the third takes the first hand-off slot again.
fn lengths() -> Vec<usize> {
    let mut lengths = vec![128; 40];
    lengths.push(64);
    lengths
}

/// The same prompt in the host's chunks of 256 rows and the tail: each of the twenty one wide pass of two pieces.
fn host_words() -> Vec<usize> {
    let mut lengths = vec![256; 20];
    lengths.push(64);
    lengths
}

/// **A span's wavefront answers its chunks' own words, and a decode row alone answers its batch's bits** (the review of
/// 7ff69473f, its Medium c; `stream::span::NvidiaStreamSpan::wavefront`).
///
/// Qwen4-35B-A3B (`qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf` under the test-models directory) is spanned over cards 0 and
/// 1 (layers 0..20 and 20..40). One prompt of 5,184 tokens is written three times: seat 0 by one chunk run, three wide
/// passes crossing the stages as the wavefront (each stage on a thread of its own, both hand-off slots written and taken,
/// the first slot again for the third pass), seat 1 by one `prefill_rows` word a chunk of 128 rows (the reference), seat 2 by
/// one a chunk of 256, each one wide pass. Then four decode steps of the same tokens: seat 0 alone, seats 1 and 2 in one batch.
///
/// **Held bit for bit:** the deciding row of seat 0's run against seat 1's and seat 2's words; each decode step's row of seat
/// 0 alone against seats 1 and 2 batched. The wavefront is proven taken (three wide passes counted).
///
/// **The mutation it is written to catch** (reasoned, not run): a stage that writes a hand-off slot before the next stage
/// took the pass before from it (`slot_free`'s wait dropped): the third pass overwrites the first's rows in the inbox while
/// stage 1 may still copy them, so the deciding row differs.
#[test]
#[ignore = "a GPU process on two cards: loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB) over cards 0 and 1"]
fn a_spans_wavefront_and_its_batches_answer_the_words_bits() {
    let lengths = lengths();
    let prompt: usize = lengths.iter().sum();
    let Some((deciding, decoded, joined)) = with_sealed_qwen4_on(
        (POSITIONS, SEATS, 0),
        Spread::Layers(&SPAN),
        |served, model, vocabulary| {
            let mut side = tenta_serving::side_rows::side_rows_of(model, None)
                .expect("the side rows")
                .expect("a qwen4exp model reads side rows");
            let text = tokens(20_261_216, prompt + STEPS, vocabulary as u64);
            let window = (prompt + STEPS) as u64;
            JOINED_PASSES.store(0, Ordering::Relaxed);
            served
                .with(|model| {
                    for _ in 0..SEATS {
                        let acquired = model.acquire_seat()?;
                        assert_eq!(acquired.exhausted, 0, "a seat id is free");
                        model.reserve_seat(acquired.seat, window)?;
                    }
                    let mut deciding = vec![vec![0.0_f32; vocabulary]; SEATS as usize];
                    // seat 0: one chunk run, its side rows one payload
                    let chunks = chunks_of(0, &text, 0, &lengths, true, prompt);
                    let keys: Vec<Vec<SideRowKey>> = chunks.iter().map(keys_of).collect();
                    let staged = side
                        .stage_run(&keys.iter().map(Vec::as_slice).collect::<Vec<_>>())
                        .expect("the run's side rows");
                    model.stage_side_rows(0, staged.rows.clone())?;
                    let (completed, stopped) =
                        model.prefill_chunk_run(&chunks, &mut [deciding[0].as_mut_slice()]);
                    assert!(stopped.is_none(), "the run answers OK: {stopped:?}");
                    assert_eq!(completed as usize, chunks.len(), "every chunk written");
                    side.commit(staged.through(chunks.len()));
                    let joined = JOINED_PASSES.load(Ordering::Relaxed);
                    // seat 1: one word a chunk of the floor's rows, the reference; seat 2: one a chunk of the host's
                    for slot in 1..SEATS as u32 {
                        let words = if slot == 2 {
                            host_words()
                        } else {
                            lengths.clone()
                        };
                        for chunk in &chunks_of(slot, &text, 0, &words, true, prompt) {
                            let staged = side.stage(&keys_of(chunk)).expect("the word's side rows");
                            model.stage_side_rows(0, staged.rows)?;
                            if chunk.decides {
                                model.prefill_rows(
                                    std::slice::from_ref(chunk),
                                    &mut [deciding[slot as usize].as_mut_slice()],
                                )?;
                            } else {
                                model.prefill_rows(std::slice::from_ref(chunk), &mut [])?;
                            }
                            side.commit(staged.histories);
                        }
                    }
                    assert_eq!(
                        JOINED_PASSES.load(Ordering::Relaxed) - joined,
                        host_words().len() - 1,
                        "each of seat 2's chunks past the floor's rows one wide pass"
                    );
                    // decode: seat 0 alone, then seats 1 and 2 in one batch, the same token a step
                    let mut decoded = vec![vec![vec![0.0_f32; vocabulary]; SEATS as usize]; STEPS];
                    for (at, rows) in decoded.iter_mut().enumerate() {
                        let (alone, batch) = rows.split_at_mut(1);
                        for (slots, into) in [(&[0_u32][..], alone), (&[1_u32, 2][..], batch)] {
                            let steps: Vec<BatchedStepRepr> = slots
                                .iter()
                                .map(|&slot| BatchedStepRepr {
                                    struct_size: std::mem::size_of::<BatchedStepRepr>(),
                                    slot,
                                    token: text[prompt + at],
                                    position: (prompt + at) as u64,
                                })
                                .collect();
                            let keys: Vec<SideRowKey> = steps
                                .iter()
                                .map(|step| SideRowKey {
                                    slot: step.slot,
                                    token: step.token,
                                    position: step.position,
                                })
                                .collect();
                            let staged = side.stage(&keys).expect("the step's side rows");
                            model.stage_side_rows(0, staged.rows)?;
                            let mut presence = vec![0_u8; steps.len()];
                            let mut out: Vec<&mut [f32]> =
                                into.iter_mut().map(Vec::as_mut_slice).collect();
                            model.decode_rows(&steps, &mut presence, &mut out)?;
                            assert!(presence.iter().all(|mark| *mark == 1), "every row answered");
                            side.commit(staged.histories);
                        }
                    }
                    Ok((deciding, decoded, joined))
                })
                .expect("the span serves")
        },
    ) else {
        return;
    };
    assert_eq!(joined, 3, "one run of three wide passes over the span");
    let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
    assert!(
        deciding[0].iter().all(|v| v.is_finite()),
        "a finite deciding row"
    );
    for seat in 1..deciding.len() {
        assert_eq!(
            bits(&deciding[0]),
            bits(&deciding[seat]),
            "the wavefront's deciding row against seat {seat}'s words"
        );
    }
    for (at, rows) in decoded.iter().enumerate() {
        assert!(rows[0].iter().all(|v| v.is_finite()), "a finite row");
        assert_eq!(
            bits(&rows[0]),
            bits(&rows[1]),
            "step {at}: alone against batched"
        );
        assert_eq!(
            bits(&rows[0]),
            bits(&rows[2]),
            "step {at}: alone against batched"
        );
    }
    eprintln!(
        "stream span: three wide passes over two stages, {STEPS} decode steps, every row equal"
    );
}
