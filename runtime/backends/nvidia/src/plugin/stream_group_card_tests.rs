// =============================================================================
// File: stream_group_card_tests.rs
// Description: The permanent card test of the Stream engine as a tensor group (group 25, design A, `tp::stream_group`):
//              Qwen4-35B-A3B admitted, produced, uploaded and sealed over two cards as the host loads a group; one prompt
//              run as three wide passes against the same prompt one word a chunk, and one seat decoding alone against two
//              decoding in one batch, every row compared bit for bit; and the ranks' decode passes replayed as recorded
//              graphs against their kernels launched directly. Hardware, run by hand on two cards.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 cargo test -p tenta-backend-nvidia --lib --features nvidia
//          stream_group_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::stream_chunk_run_card_tests::{
    Spread, chunks_of, keys_of, tokens, with_sealed_qwen4_on,
};
use crate::plugin::serving::chunk_run::JOINED_PASSES;
use std::sync::atomic::Ordering;
use tenta_device::plugin::repr::{BatchedStepRepr, SideRowKey};

/// The group's ranks.
const RANKS: usize = 2;
/// The served window and the seats.
const POSITIONS: u64 = 8_192;
const SEATS: u64 = 3;
/// The decode steps after the prompt.
const STEPS: usize = 4;

/// The prompt's chunks: forty of the host's 128 rows and a deciding tail of 64, 5,184 tokens, so one chunk run joins them
/// into three wide passes (2,048, 2,048 and 1,088 rows).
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

/// **A routed stream group's wide passes answer its chunks' own words, and a decode row alone answers its batch's bits**
/// (design A, ADR-0049 amendment of 2026-12-16; `tp::stream_group`).
///
/// Qwen4-35B-A3B (`qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf` under the test-models directory) is sealed as a tensor group
/// over cards 0 and 1: 128 whole experts, one key head, 16 of 32 value heads and half the shared expert a rank, two
/// all-reduces a layer. One prompt of 5,184 tokens is written three times: seat 0 by one chunk run (three wide passes on
/// every rank together), seat 1 by one `prefill_rows` word a chunk of 128 rows (the reference), seat 2 by one a chunk of 256,
/// each one wide pass. Then four decode steps of the same tokens: seat
/// 0 alone, seats 1 and 2 in one batch.
///
/// **Held bit for bit:** the deciding row of seat 0's run against seat 1's and seat 2's words; each decode step's row of seat
/// 0 alone against seats 1 and 2 batched. The wide passes are proven taken (three counted).
///
/// **The mutation it is written to catch** (reasoned, not run): a rank that orders its experts from zero (the group
/// kernel's `first` dropped): rank 1's slots read rank 0's experts' ids past its own planes, so its partial and the
/// reduced row differ from the batch's, or no row is finite.
#[test]
#[ignore = "a GPU process on two cards: loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB) over cards 0 and 1"]
fn a_stream_groups_wide_passes_and_its_batches_answer_the_words_bits() {
    let lengths = lengths();
    let prompt: usize = lengths.iter().sum();
    let Some((deciding, decoded, joined)) = with_sealed_qwen4_on(
        (POSITIONS, SEATS, 0),
        Spread::Tensor(RANKS),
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
                .expect("the group serves")
        },
    ) else {
        return;
    };
    assert_eq!(joined, 3, "one run of three wide passes over the group");
    let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
    assert!(
        deciding[0].iter().all(|v| v.is_finite()),
        "a finite deciding row"
    );
    for seat in 1..deciding.len() {
        assert_eq!(
            bits(&deciding[0]),
            bits(&deciding[seat]),
            "the run's deciding row against seat {seat}'s words"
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
        "stream group: three wide passes over two ranks, {STEPS} decode steps, every row equal"
    );
}

/// The graph test's prompt: seven chunks of the host's 128 rows and a deciding tail of 104, 1,000 tokens.
const GRAPH_PROMPT: [usize; 8] = [128, 128, 128, 128, 128, 128, 128, 104];
/// The graph test's steps: from position 1,000 past 1,024, where a row's reach doubles (64 to 128 pool blocks).
const GRAPH_STEPS: usize = 40;
/// The graph test's seats, a group a decode pass: one seat replayed and one plain, two seats replayed and two plain.
const GRAPH_GROUPS: [(&[u32], bool); 4] = [
    (&[0], true),
    (&[1], false),
    (&[2, 3], true),
    (&[4, 5], false),
];

/// **A routed stream group's replayed decode step answers its plain step's bits on both ranks** (`stream::graph`, a
/// group's rank recording its pass with its exchange in it; TF-P02-104).
///
/// Qwen4-35B-A3B sealed as a tensor group over cards 0 and 1 as the host loads it (the seal records every rank's decode
/// graphs of one and two rows at the least reach). One prompt of 1,000 tokens is written on six seats, one `prefill_rows`
/// word a chunk. Then four groups decode the same 40 tokens (fed, not picked), a decode pass of the group's seats a step:
/// seat 0 alone through the ranks' replayed graphs of one row, seat 1 alone with every rank's graphs off (each step its
/// kernels and its exchanges launched directly), seats 2 and 3 through the graphs of two rows, seats 4 and 5 with the
/// graphs off. The steps cross position 1,024, where a row's reach doubles, so each rank retargets each graph once.
///
/// **Held:** every logits row of a replayed group equals its plain group's bit for bit at every step; no rank launched a
/// replayed group's step directly and every rank's graphs stand at the reach of 128 blocks; a rank's captured graph has
/// no more nodes than its working set priced (`decode_graph_nodes` with the exchange's launches).
///
/// **The mutation it is written to catch** (reasoned, not run): an all-reduce whose epoch the host passed as an argument
/// (a word the capture freezes): the replayed exchange waits for an epoch the other rank's kernels already passed, or
/// reads an inbox half another epoch wrote, so a replayed row differs from the plain row or the group fences by its stop
/// record.
#[test]
#[ignore = "a GPU process on two cards: loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB) over cards 0 and 1"]
fn a_stream_groups_replayed_decode_step_answers_the_plain_steps_bits() {
    let prompt: usize = GRAPH_PROMPT.iter().sum();
    let seats = GRAPH_GROUPS
        .iter()
        .map(|(group, _)| group.len())
        .sum::<usize>();
    let Some((rows, figures, eager)) = with_sealed_qwen4_on(
        (4_096, seats as u64, 0),
        Spread::Tensor(RANKS),
        |served, model, vocabulary| {
            let mut side = tenta_serving::side_rows::side_rows_of(model, None)
                .expect("the side rows")
                .expect("a qwen4exp model reads side rows");
            let text = tokens(20_261_219, prompt + GRAPH_STEPS, vocabulary as u64);
            served
                .with(|model| {
                    for (rank, engine) in model.stream_group_ranks().iter().enumerate() {
                        let ahead = engine.decode_graph_figures(2);
                        eprintln!("rank {rank} decode graphs after the seal: {ahead:?}");
                        assert!(
                            ahead.0 >= 2,
                            "rank {rank}: the seal recorded the graphs of one and two rows"
                        );
                    }
                    for slot in 0..seats as u32 {
                        let acquired = model.acquire_seat()?;
                        assert_eq!(acquired.exhausted, 0, "a seat id is free");
                        model.reserve_seat(acquired.seat, (prompt + GRAPH_STEPS) as u64)?;
                        let mut deciding = vec![0.0_f32; vocabulary];
                        for chunk in &chunks_of(slot, &text, 0, &GRAPH_PROMPT, true, prompt) {
                            let staged = side.stage(&keys_of(chunk)).expect("the word's side rows");
                            model.stage_side_rows(0, staged.rows)?;
                            if chunk.decides {
                                model.prefill_rows(
                                    std::slice::from_ref(chunk),
                                    &mut [deciding.as_mut_slice()],
                                )?;
                            } else {
                                model.prefill_rows(std::slice::from_ref(chunk), &mut [])?;
                            }
                            side.commit(staged.histories);
                        }
                    }
                    // rows[group][step][row of the group]; figures[group][rank]; eager[group][rank]
                    let mut rows = Vec::new();
                    let (mut figures, mut eager) = (Vec::new(), Vec::new());
                    for (group, replayed) in GRAPH_GROUPS {
                        let m = group.len() as u32;
                        let before: Vec<u64> = model
                            .stream_group_ranks()
                            .iter_mut()
                            .map(|engine| {
                                engine.set_decode_graphs(replayed);
                                engine.decode_graph_figures(m).1
                            })
                            .collect();
                        let mut steps_rows =
                            vec![vec![vec![0.0_f32; vocabulary]; group.len()]; GRAPH_STEPS];
                        for (at, step_rows) in steps_rows.iter_mut().enumerate() {
                            let steps: Vec<BatchedStepRepr> = group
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
                            let mut presence = vec![0_u8; group.len()];
                            let mut into: Vec<&mut [f32]> =
                                step_rows.iter_mut().map(Vec::as_mut_slice).collect();
                            model.decode_rows(&steps, &mut presence, &mut into)?;
                            assert!(presence.iter().all(|mark| *mark == 1), "every row answered");
                            side.commit(staged.histories);
                        }
                        let after: Vec<_> = model
                            .stream_group_ranks()
                            .iter()
                            .map(|engine| engine.decode_graph_figures(m))
                            .collect();
                        eager.push(
                            after
                                .iter()
                                .zip(&before)
                                .map(|(figures, before)| figures.1 - before)
                                .collect::<Vec<u64>>(),
                        );
                        figures.push(after);
                        rows.push(steps_rows);
                    }
                    for engine in model.stream_group_ranks() {
                        engine.set_decode_graphs(true);
                    }
                    Ok((rows, figures, eager))
                })
                .expect("the group decodes")
        },
    ) else {
        return;
    };
    eprintln!("stream group decode graph: steps launched directly by group and rank {eager:?}");
    let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
    for (replayed, plain) in [(0, 1), (2, 3)] {
        for (rank, &(recorded, _, reach, nodes, priced, card_bytes)) in
            figures[replayed].iter().enumerate()
        {
            eprintln!(
                "group {replayed} rank {rank}: {recorded} graphs recorded, its graph at reach {reach:?}, {nodes} nodes \
                 captured against {priced} priced, the last graph instantiated took {card_bytes} card bytes"
            );
            assert_eq!(
                eager[replayed][rank], 0,
                "every step of group {replayed} replayed rank {rank}'s graph"
            );
            assert_eq!(
                reach,
                Some(128),
                "rank {rank}'s graph was retargeted where the reach doubled"
            );
            assert!(
                nodes > 0 && nodes as u64 <= priced,
                "rank {rank}: {nodes} nodes captured, {priced} priced"
            );
            assert!(
                card_bytes <= crate::stream::SM86_GROUP_RANK_GRAPH_BYTES,
                "rank {rank}: its last graph took {card_bytes} card bytes, past the group rank's row"
            );
        }
        for (at, (a, b)) in rows[replayed].iter().zip(&rows[plain]).enumerate() {
            for (row, (x, y)) in a.iter().zip(b).enumerate() {
                assert!(x.iter().all(|v| v.is_finite()), "a finite row at step {at}");
                let differ = bits(x)
                    .iter()
                    .zip(bits(y))
                    .filter(|(p, q)| **p != *q)
                    .count();
                assert_eq!(
                    differ,
                    0,
                    "group {replayed} step {at} (position {}) row {row} differs in {differ} values",
                    prompt + at
                );
            }
        }
    }
    eprintln!("stream group decode graph: every replayed row equals its plain row on both ranks");
}
