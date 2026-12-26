// =============================================================================
// File: stream_dflash_card_tests.rs
// Description: The permanent card tests of the Stream engine's DFlash 2 drafter (`stream::dflash`, TF-P02-140): RadixArk's
//              drafter of Qwen4-35B-A3B attached to the sealed program; a seat's draft the same bits alone and in a batch,
//              after a joined chunk run as after its chunks' own words and after replayed decode graphs as after plain
//              steps; and the drafter's acceptance over the reference's greedy dumps against the f32 reference's.
//              Hardware, run by hand.
// Example: cargo test -p tenta-backend-nvidia --lib --features nvidia stream_dflash_card_tests -- --ignored --nocapture
// =============================================================================

use super::stream_chunk_run_card_tests::{
    chunk_lengths, chunks_of, keys_of, tokens, with_sealed_qwen4,
};
use crate::plugin::serving::{RunIn, ServedModel};
use crate::plugin::span::NvidiaResidentEngine;
use tenta_device::plugin::repr::{BatchedStepRepr, SideRowKey};
use tenta_pool_runtime::side_rows::NgramSideRows;

/// RadixArk's drafter, read through the catalogue's pins from the test models' drafter cache.
pub(super) fn qwen4_drafter() -> Option<tenta_serving::dflash::DFlashImage> {
    use tenta_serving::dflash::{CATALOGUE, SERVING_QWEN4_DFLASH, drafter_by_id, load_pinned};
    let entry = drafter_by_id(CATALOGUE, SERVING_QWEN4_DFLASH).expect("the entry");
    let directory = tenta_test_models::path(&format!("drafter-cache/{}", entry.id));
    if !std::path::Path::new(directory).exists() {
        skipped!("{directory} is not here");
        return None;
    }
    Some(load_pinned(entry, std::path::Path::new(directory), 16).expect("the drafter converts"))
}

/// A prompt written on `slot` one `prefill_rows` word a chunk (`lengths`), its side rows staged as the host stages them.
fn prefill_words(
    model: &mut ServedModel<NvidiaResidentEngine>,
    side: &mut NgramSideRows,
    slot: u32,
    text: &[u32],
    lengths: &[usize],
) {
    let prompt: usize = lengths.iter().sum();
    for chunk in &chunks_of(slot, text, 0, lengths, false, prompt) {
        let staged = side.stage(&keys_of(chunk)).expect("the word's side rows");
        model.stage_side_rows(0, staged.rows).expect("staged");
        model
            .prefill_rows(std::slice::from_ref(chunk), &mut [])
            .expect("a chunk");
        side.commit(staged.histories);
    }
}

/// One decode step of `slot` at `at` (token `at` of `text`).
fn decode_step(
    model: &mut ServedModel<NvidiaResidentEngine>,
    side: &mut NgramSideRows,
    (slot, at): (u32, usize),
    text: &[u32],
    vocabulary: usize,
) {
    let step = BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot,
        token: text[at],
        position: at as u64,
    };
    let staged = side
        .stage(&[SideRowKey {
            slot,
            token: step.token,
            position: step.position,
        }])
        .expect("the step's side rows");
    model.stage_side_rows(0, staged.rows).expect("staged");
    let mut row = vec![0.0_f32; vocabulary];
    let mut presence = [0_u8];
    model
        .decode_rows(&[step], &mut presence, &mut [row.as_mut_slice()])
        .expect("a decode step");
    side.commit(staged.histories);
}

/// **One chained round of `slot` at `at`** (token `at` of `text`), given its token, enqueued and collected as the host's
/// side-reading chain does it: its side rows staged before the enqueue.
fn chained_step(
    model: &mut ServedModel<NvidiaResidentEngine>,
    side: &mut NgramSideRows,
    (slot, at, ticket): (u32, usize, u64),
    text: &[u32],
) {
    use tenta_device::plugin::repr::{CHAINED_TOKEN_GIVEN, ChainedStepRepr, GreedyPickRepr};
    let staged = side
        .stage(&[SideRowKey {
            slot,
            token: text[at],
            position: at as u64,
        }])
        .expect("the round's side rows");
    model.stage_side_rows(0, staged.rows).expect("staged");
    let step = ChainedStepRepr {
        struct_size: std::mem::size_of::<ChainedStepRepr>(),
        slot,
        token: text[at],
        position: at as u64,
        token_source: CHAINED_TOKEN_GIVEN,
        reserved: 0,
    };
    model
        .enqueue_chained(
            (1, ticket),
            tenta_pool_runtime::ChainedWord::Greedy,
            &[step],
            &[],
        )
        .expect("a chained round");
    side.commit(staged.histories);
    let mut answers = [GreedyPickRepr::default()];
    model
        .collect_chained(
            (1, ticket),
            tenta_pool_runtime::ChainedWord::Greedy,
            &mut answers,
            &mut [],
        )
        .expect("its pick");
}

/// **A draft pass's paths and its proposal rows' logits** (`requests`, `(seat, position, anchor)`), read back.
fn draft_pass(
    model: &mut ServedModel<NvidiaResidentEngine>,
    requests: &[(usize, usize, u32)],
    vocabulary: usize,
) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let engine = model.stream_engine();
    let paths = engine.stream_draft_pass(requests, 7).expect("a draft pass");
    let logits = engine
        .shared_drafter()
        .expect("the drafter")
        .logits()
        .expect("the head's logits");
    let mut bytes = vec![0_u8; requests.len() * 7 * vocabulary * 4];
    logits
        .view(0, bytes.len())
        .and_then(|view| view.read(&mut bytes))
        .expect("the logits read");
    let rows = bytes
        .chunks(7 * vocabulary * 4)
        .map(|request| {
            request
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect()
        })
        .collect();
    (paths, rows)
}

/// **A seat's draft is its own: the same bits alone and in a batch, after a joined chunk run as after its chunks' words,
/// after replayed decode graphs as after plain steps and chained rounds** (`stream::dflash`'s bit rule).
///
/// Qwen4-35B-A3B is loaded as the host loads it and RadixArk's drafter attached to the sealed program. One prompt of 3,400
/// tokens is written twice: seat 0 by two chunk runs (joined wide passes of 1,024, 2,048 and 328 rows, each captured whole
/// into a prompt slot), seat 1 by one `prefill_rows` word a chunk. Then three decode steps of the same tokens on each, seat
/// 0 alone through the replayed graph of one row, seat 1 alone with the graphs off (its captures launched directly), seat 2
/// (written as seat 1) alone as chained rounds given their tokens (group 41: its rows staged, its append behind the round);
/// no seat asked a draft, so their appends wait packed until the draft's plan queues them. Then each seat drafts after the
/// next token alone, and seats 0 and 1 in one pass.
///
/// **Held bit for bit:** every proposal row's logits and the selector's path of seat 0 alone, seat 1 alone and each in the
/// pass of two, and of seat 2 alone against seat 1 alone; the paths are seven tokens, the rows finite.
#[test]
#[ignore = "a GPU process: opens card 0, loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB) and the drafter"]
fn a_stream_draft_is_its_seats_own_alone_batched_after_a_chunk_run_and_a_graph() {
    let Some(image) = qwen4_drafter() else {
        return;
    };
    let (a, b) = chunk_lengths();
    let prompt: usize = a.iter().sum::<usize>() + b.iter().sum::<usize>();
    let split: usize = a.iter().sum();
    const DECODED: usize = 3;
    let Some((alone, batched, chained)) =
        with_sealed_qwen4((4_096, 3, 0), |served, model, vocabulary| {
            let mut side = tenta_serving::side_rows::side_rows_of(model, None)
                .expect("the side rows")
                .expect("a qwen4exp model reads side rows");
            let text = tokens(41_003, prompt + DECODED + 1, vocabulary as u64);
            let window = (prompt + DECODED + 16) as u64;
            served
                .with(|model| {
                    model
                        .stream_engine()
                        .attach_shared_drafter(&image.shape, &image.bytes)
                        .expect("the drafter attaches");
                    for _ in 0..3 {
                        let acquired = model.acquire_seat()?;
                        model.reserve_seat(acquired.seat, window)?;
                    }
                    // seat 0: two chunk runs, each staged as one payload
                    for (first, lengths) in [(0, &a), (split, &b)] {
                        let chunks = chunks_of(0, &text, first, lengths, false, prompt);
                        let keys: Vec<Vec<SideRowKey>> = chunks.iter().map(keys_of).collect();
                        let staged = side
                            .stage_run(&keys.iter().map(Vec::as_slice).collect::<Vec<_>>())
                            .expect("the run's side rows");
                        model.stage_side_rows(0, staged.rows.clone())?;
                        let (completed, stopped) = model.prefill_chunk_run(&chunks, &mut []);
                        assert!(stopped.is_none(), "the run answers OK: {stopped:?}");
                        assert_eq!(completed as usize, chunks.len());
                        side.commit(staged.through(chunks.len()));
                    }
                    // seat 1: one word a chunk
                    let mut lengths = a.clone();
                    lengths.extend(&b);
                    prefill_words(model, &mut side, 1, &text, &lengths);
                    prefill_words(model, &mut side, 2, &text, &lengths);
                    // three decode steps each: seat 0 replayed, seat 1 plain
                    for at in prompt..prompt + DECODED {
                        model.stream_engine().set_decode_graphs(true);
                        decode_step(model, &mut side, (0, at), &text, vocabulary);
                        model.stream_engine().set_decode_graphs(false);
                        decode_step(model, &mut side, (1, at), &text, vocabulary);
                    }
                    // a lone seat that asked a draft keeps its context through its chained steps (the shared let-go rule)
                    model
                        .stream_engine()
                        .shared_drafter_mut()
                        .expect("the drafter")
                        .asked_once_for_test(2);
                    for (ticket, at) in (prompt..prompt + DECODED).enumerate() {
                        chained_step(model, &mut side, (2, at, ticket as u64 + 1), &text);
                    }
                    model.stream_engine().set_decode_graphs(true);
                    let at = prompt + DECODED;
                    let anchor = text[at];
                    let requests = [(0, at, anchor), (1, at, anchor)];
                    {
                        use crate::plugin::StepEngine as _;
                        let engine = model.stream_engine();
                        for seat in 0..3 {
                            assert!(
                                engine.dflash_can_draft(seat, at),
                                "seat {seat} drafts at {at}"
                            );
                        }
                        // the plan queues the appends that wait (the decode steps' seats asked no draft) and backs the
                        // blocks the drafts take
                        let _ = engine
                            .stream_draft_plan(&[requests[0], requests[1], (2, at, anchor)], 7)
                            .expect("the plan");
                    }
                    let alone = [
                        draft_pass(model, &requests[..1], vocabulary),
                        draft_pass(model, &requests[1..], vocabulary),
                    ];
                    let batched = draft_pass(model, &requests, vocabulary);
                    let chained = draft_pass(model, &[(2, at, anchor)], vocabulary);
                    Ok((alone, batched, chained))
                })
                .expect("the drafts")
        })
    else {
        return;
    };
    for (seat, (paths, rows)) in alone.iter().enumerate() {
        eprintln!("stream draft: seat {seat} alone drafts {:?}", paths[0]);
        assert_eq!(paths[0].len(), 7, "seven proposals");
        assert!(
            rows[0].iter().all(|bits| f32::from_bits(*bits).is_finite()),
            "finite logits"
        );
        assert_eq!(
            paths[0], batched.0[seat],
            "seat {seat}: its path in the batch"
        );
        let differ = rows[0]
            .iter()
            .zip(&batched.1[seat])
            .filter(|(x, y)| x != y)
            .count();
        assert_eq!(
            differ, 0,
            "seat {seat}: {differ} logits differ in the batch"
        );
    }
    let differ = alone[0].1[0]
        .iter()
        .zip(&alone[1].1[0])
        .filter(|(x, y)| x != y)
        .count();
    assert_eq!(
        differ, 0,
        "the chunk run's seat and the words' seat draft {differ} different logits"
    );
    assert_eq!(alone[0].0, alone[1].0);
    let differ = chained.1[0]
        .iter()
        .zip(&alone[1].1[0])
        .filter(|(x, y)| x != y)
        .count();
    assert_eq!(
        differ, 0,
        "the chained seat and the plain seat draft {differ} different logits"
    );
    assert_eq!(chained.0, alone[1].0);
}

/// One greedy run's dump of the reference's acceptance test (`tenta-reference`'s `qwen4_dflash2_acceptance`): its tokens
/// (the last never fed) and its prompt length.
fn dump(name: &str) -> Option<(Vec<u32>, usize)> {
    let path = tenta_test_models::path(&format!("qwen4-35b-a3b/dflash2-taps-{name}.bin"));
    let bytes = std::fs::read(path).ok()?;
    let word =
        |at: usize| u32::from_le_bytes(bytes[at * 4..at * 4 + 4].try_into().expect("a word"));
    assert_eq!(word(0), 0x5041_5444, "a taps dump");
    let (n, prompt) = (word(1) as usize, word(2) as usize);
    Some(((0..n).map(|i| word(4 + i)).collect(), prompt))
}

/// The reference's accepted length a step over each dump (the f32 drafter over llama.cpp's reads, the commit of
/// 2026-12-09): an explanation, a story, a GSM8K problem, a function.
const REFERENCE_ACCEPTANCE: [(&str, f64); 4] = [("a", 2.57), ("b", 2.87), ("c", 6.17), ("d", 5.59)];

/// **The drafter on the card accepts the greedy dumps as the f32 reference does** (TF-P02-140).
///
/// Each of the reference's four dumps (a greedy run of the target, its prompt then 320 tokens) is served on its own seat:
/// the prompt written a word a chunk, then a speculative run over the dump's tokens as the host runs one at T=0: at each
/// step the seat drafts seven tokens after the dump's token, a verify pass of the dump's eight tokens there is committed to
/// the proposals that match the dump plus the one past them, and the seat stands there. The drafter reads the program's own
/// taps (the card's target, not llama.cpp's CPU run), so its acceptance is the reference's within the targets' difference.
///
/// **Held:** the pooled accepted length within 15 % of the reference's 3.50, each dump's printed beside its reference.
#[test]
#[ignore = "a GPU process: opens card 0, loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB), the drafter and the dumps"]
fn the_stream_drafter_accepts_the_greedy_dumps_as_the_reference_does() {
    let Some(image) = qwen4_drafter() else {
        return;
    };
    let dumps: Vec<(&str, f64, Vec<u32>, usize)> = REFERENCE_ACCEPTANCE
        .iter()
        .filter_map(|&(name, reference)| {
            dump(name).map(|(tokens, prompt)| (name, reference, tokens, prompt))
        })
        .collect();
    if dumps.len() != REFERENCE_ACCEPTANCE.len() {
        skipped!("the reference's dumps are not here");
        return;
    }
    let Some(results) = with_sealed_qwen4((4_096, dumps.len() as u64, 0), |served, model, _| {
        let mut side = tenta_serving::side_rows::side_rows_of(model, None)
            .expect("the side rows")
            .expect("a qwen4exp model reads side rows");
        served
            .with(|model| {
                model
                    .stream_engine()
                    .attach_shared_drafter(&image.shape, &image.bytes)
                    .expect("the drafter attaches");
                let mut results = Vec::new();
                for (seat, (name, reference, text, prompt)) in dumps.iter().enumerate() {
                    let slot = seat as u32;
                    let acquired = model.acquire_seat()?;
                    model.reserve_seat(acquired.seat, (text.len() + 16) as u64)?;
                    let mut lengths = vec![128; prompt / 128];
                    if prompt % 128 > 0 {
                        lengths.push(prompt % 128);
                    }
                    prefill_words(model, &mut side, slot, text, &lengths);
                    let (mut at, mut steps, mut accepted) = (*prompt, 0_usize, 0_usize);
                    while at + 8 < text.len() {
                        let proposals = model
                            .stream_engine()
                            .stream_draft(seat, at, text[at], 7)
                            .expect("a draft");
                        let matched = proposals
                            .iter()
                            .zip(&text[at + 1..])
                            .take_while(|(proposed, token)| proposed == token)
                            .count();
                        let run = RunIn {
                            slot,
                            first: at as u64,
                            tokens: text[at..at + 8].to_vec(),
                        };
                        let keys: Vec<SideRowKey> = run
                            .tokens
                            .iter()
                            .zip(run.first..)
                            .map(|(&token, position)| SideRowKey {
                                slot,
                                token,
                                position,
                            })
                            .collect();
                        let rows = side.stage_verify(&keys).expect("the verify's side rows");
                        model.stage_side_rows(0, rows)?;
                        let vocabulary = image.shape.vocabulary as usize;
                        model.verify_rows(std::slice::from_ref(&run), 8 * vocabulary * 4)?;
                        let kept = matched + 1;
                        model.commit_verified(&[(slot, kept as u64)])?;
                        side.commit_kept(slot, kept);
                        at += kept;
                        steps += 1;
                        accepted += kept;
                    }
                    let mean = accepted as f64 / steps.max(1) as f64;
                    eprintln!(
                        "stream drafter: dump {name}: {steps} steps, {mean:.2} accepted a step (reference {reference:.2})"
                    );
                    results.push((accepted, steps));
                }
                Ok(results)
            })
            .expect("the runs")
    }) else {
        return;
    };
    let (accepted, steps) = results.iter().fold((0, 0), |(a, s), (accepted, steps)| {
        (a + accepted, s + steps)
    });
    let pooled = accepted as f64 / steps as f64;
    eprintln!("stream drafter: pooled {pooled:.2} accepted a step (reference 3.50)");
    assert!(
        (pooled - 3.50).abs() <= 0.15 * 3.50,
        "pooled acceptance {pooled:.2} against the reference's 3.50"
    );
}
