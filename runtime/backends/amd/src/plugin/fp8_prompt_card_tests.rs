// =============================================================================
// File: fp8_prompt_card_tests.rs
// Description: The FP8 prompt mode's rows on the card (ADR-0063 amendment of 2026-11-08, points 7 and 8): the served pool check's prompts of more than 256 tokens, in the server's call shapes and seats, through the 27B MXFP4 W4A4 file under the plan `tenta serve` sends (`auto`: E4M3 prompt activations, attention and cache), every deciding row a number.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::fp8_prompt_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::async_card_tests::try_load_qwen_spanning;
use super::executor;
use super::greedy_card_tests::corpus_prompts;
use super::vision_card_tests::Host;
use tenta_core_types::encoding_code::{PLAN_FP8_E4M3, PLAN_FP16};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{PrecisionRoleRepr, PrefillChunkInput, precision_role as role};

/// The served window and prompt pass of the pool check (`--positions 8192`, the FP8 prompt pass).
const WINDOW: u64 = 8192;
const CHUNK: u64 = crate::kernels::precision::FP8_PROMPT_PASS as u64;

/// **The plan `tenta serve` sends for the 27B MXFP4 file at `auto`** (its start line in window
/// a32-bis2): E4M3 prompt activations, prompt attention and cache, the exchange left to the backend
/// (BF16 on the pair) unless `exchange_f32`.
fn served_plan(cache: u32, exchange_f32: bool) -> Vec<PrecisionRoleRepr> {
    let preferred =
        |id, code| PrecisionRoleRepr::request(id, PrecisionRoleRepr::PREFERRED, code, [0; 4]);
    let mut plan = vec![
        preferred(role::PROMPT_ACTIVATION, PLAN_FP8_E4M3),
        preferred(role::ATTENTION_QK, PLAN_FP8_E4M3),
        preferred(role::ATTENTION_PV, PLAN_FP8_E4M3),
        preferred(role::KV_CACHE_KEY, cache),
        preferred(role::KV_CACHE_VALUE, cache),
    ];
    if exchange_f32 {
        plan.push(preferred(role::TENSOR_PARALLEL_EXCHANGE, 0));
    }
    plan
}

/// **The server's calls** (window a32-bis2's `tenta no-number-row` lines): each entry the prompt's
/// token count and the seat the server gave it.
const CALLS: [&[(usize, u32)]; 3] = [
    &[
        (75, 7),
        (76, 9),
        (77, 6),
        (78, 5),
        (79, 3),
        (79, 8),
        (83, 4),
        (387, 15),
        (407, 11),
    ],
    &[(417, 13), (459, 10), (482, 14)],
    &[(665, 12)],
];

/// One configuration: the calls, then for the first prompt whose row is not all numbers, alone,
/// the passes cut after each layer in turn until the residual of its last row holds a value that
/// is not a number, with the scratch census of every card at that layer and the one before it.
/// Answers the prompts whose rows were not all numbers.
fn served_calls(name: &str, tensor: bool, plan: Vec<PrecisionRoleRepr>) -> Vec<usize> {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let corpus: Vec<Vec<u32>> = corpus_prompts(&qwen).into_iter().take(16).collect();
    let lengths: Vec<usize> = corpus.iter().map(Vec::len).collect();
    let mut used = vec![false; corpus.len()];
    let mut by_length = |length: usize| -> usize {
        let index = (0..corpus.len())
            .find(|index| !used[*index] && corpus[*index].len() == length)
            .unwrap_or_else(|| panic!("no unused prompt of {length} tokens: {lengths:?}"));
        used[index] = true;
        index
    };
    let calls: Vec<Vec<(usize, u32)>> = CALLS
        .iter()
        .map(|call| {
            call.iter()
                .map(|(length, seat)| (by_length(*length), *seat))
                .collect()
        })
        .collect();
    let mut host = if tensor {
        Host::open_pair()
    } else {
        Host::open()
    };
    host.plan = Some(plan);
    let (text, vocabulary, _) = try_load_qwen_spanning(&mut host, &qwen, 16, WINDOW, tensor, CHUNK)
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let raw = text.model.0.raw;
    let prefill = |host: &mut Host, entries: &[(usize, u32)]| -> Vec<Vec<f32>> {
        for (prompt, seat) in entries {
            host.fresh_seat(&text, *seat, corpus[*prompt].len() as u64 + 16);
        }
        let chunks: Vec<PrefillChunkInput<'_>> = entries
            .iter()
            .map(|(prompt, seat)| PrefillChunkInput {
                slot: *seat,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: &corpus[*prompt],
                prompt_end: corpus[*prompt].len() as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
        let context = host.seat(&text, entries[0].1);
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .prefill_rows(text.executable, &context, &chunks, &mut views)
                .expect("the prompts");
        }
        rows
    };
    let not_numbers = |row: &[f32]| row.iter().filter(|value| !value.is_finite()).count();
    let mut broken: Vec<(usize, u32)> = Vec::new();
    for call in &calls {
        let rows = prefill(&mut host, call);
        for ((prompt, seat), row) in call.iter().zip(&rows) {
            println!(
                "fp8-prompt config={name} call={:?} seat={seat} tokens={} not_numbers={}",
                call.iter()
                    .map(|(index, _)| corpus[*index].len())
                    .collect::<Vec<_>>(),
                corpus[*prompt].len(),
                not_numbers(row)
            );
            if not_numbers(row) > 0 && !broken.iter().any(|(held, _)| held == prompt) {
                broken.push((*prompt, *seat));
            }
        }
    }
    if let Some(&(prompt, seat)) = broken.first() {
        let alone = prefill(&mut host, &[(prompt, seat)]);
        println!(
            "fp8-prompt config={name} alone tokens={} not_numbers={}",
            corpus[prompt].len(),
            not_numbers(&alone[0])
        );
        let last = corpus[prompt].len() - 1;
        let layers = executor::readback_for_a_test(raw, last, false)
            .expect("the layers")
            .1;
        let mut previous_census = None;
        for cut in 0..layers.len() {
            executor::set_layer_cut_for_a_test(raw, Some(cut)).expect("the cut");
            executor::fill_scratch_for_a_test(raw, None, 0).expect("the scratch cleared");
            let _ = prefill(&mut host, &[(prompt, seat)]);
            let (cards, kinds) =
                executor::readback_for_a_test(raw, last, true).expect("the readback");
            let mut bad_any = false;
            for (card, read) in cards.iter().enumerate() {
                let largest = read.hidden.iter().fold(0.0_f32, |m, v| {
                    if v.is_finite() { m.max(v.abs()) } else { m }
                });
                let bad = not_numbers(&read.hidden);
                bad_any |= bad > 0;
                println!(
                    "fp8-prompt config={name} probe layer={cut} kind={} card={card} residual_largest={largest:e} \
                     residual_not_numbers={bad} w4a8_scales={:?}",
                    if kinds[cut] { "full" } else { "linear" },
                    read.scales
                );
            }
            let census: Vec<Vec<crate::kernels::schedule::BufferCensus>> =
                cards.into_iter().map(|read| read.census).collect();
            let dirty = census
                .iter()
                .flatten()
                .any(|(_, _, f32s, f16s, _)| *f32s > 0 || *f16s > 0);
            if bad_any || dirty {
                for (label, held) in [("before", previous_census.as_ref()), ("at", Some(&census))] {
                    let Some(held) = held else { continue };
                    for (card, entries) in held.iter().enumerate() {
                        for (buffer, bytes, f32s, f16s, _) in entries {
                            if *f32s > 0 || *f16s > 0 {
                                println!(
                                    "fp8-prompt config={name} census {label} layer={cut} card={card} \
                                     buffer={buffer} bytes={bytes} f32_not_finite={f32s} f16_not_finite={f16s}"
                                );
                            }
                        }
                    }
                }
                break;
            }
            previous_census = Some(census);
        }
        executor::set_layer_cut_for_a_test(raw, None).expect("the cut cleared");
    }
    executor::reset();
    broken
        .iter()
        .map(|(prompt, _)| corpus[*prompt].len())
        .collect()
}

/// **The served FP8 prompt mode's long prompts are numbers**, in four configurations: the pair
/// under the served plan, the pair with a half-precision cache, the pair with the `f32` exchange,
/// and one card under the served plan.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf and <test models>/a32/fp8dec-corpus.txt"]
fn the_fp8_prompt_modes_served_long_prompts_are_numbers() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut broken = Vec::new();
    for (name, tensor, plan) in [
        ("pair-served", true, served_plan(PLAN_FP8_E4M3, false)),
        ("pair-fp16-cache", true, served_plan(PLAN_FP16, false)),
        ("pair-f32-exchange", true, served_plan(PLAN_FP8_E4M3, true)),
        ("one-card-served", false, served_plan(PLAN_FP8_E4M3, false)),
    ] {
        let rows = served_calls(name, tensor, plan);
        println!("fp8-prompt config={name} broken={rows:?}");
        if !rows.is_empty() {
            broken.push((name, rows));
        }
    }
    assert!(
        broken.is_empty(),
        "rows that are not all numbers: {broken:?}"
    );
}

/// **No dispatch of the FP8 prompt mode's first layer writes a value that is not a number**, on one
/// card: the 387-token prompt alone, the pass cut after layer zero and then after each of its
/// dispatches in turn (the head's last three kept), the scratch census after each against the
/// embedding's alone. Before the fix `RmsFp8`, the second dispatch, wrote NaN scales for tokens
/// 128 and up (window a49-nan2): its lanes holding no group of the 5,120-wide row read weight
/// registers they never loaded.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf and <test models>/a32/fp8dec-corpus.txt"]
fn the_first_dispatch_writing_a_nan_in_the_fp8_prompt_mode() {
    use crate::kernels::schedule::{DISPATCH_CUT, SEEN_PLANS};
    use std::sync::atomic::Ordering;
    let _lock = executor::plugin_lock();
    executor::reset();
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let corpus: Vec<Vec<u32>> = corpus_prompts(&qwen).into_iter().take(16).collect();
    let prompt = corpus
        .iter()
        .position(|tokens| tokens.len() == 387)
        .expect("the 387-token prompt");
    let mut host = Host::open();
    host.plan = Some(served_plan(PLAN_FP8_E4M3, false));
    let (text, vocabulary, _) = try_load_qwen_spanning(&mut host, &qwen, 16, WINDOW, false, CHUNK)
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let raw = text.model.0.raw;
    let seat = 15;
    let prefill = |host: &mut Host| -> Vec<f32> {
        host.fresh_seat(&text, seat, corpus[prompt].len() as u64 + 16);
        let chunks = [PrefillChunkInput {
            slot: seat,
            decides: true,
            decode_row: false,
            first_position: 0,
            tokens: &corpus[prompt],
            prompt_end: corpus[prompt].len() as u64,
        }];
        let mut row = vec![0.0_f32; vocabulary];
        let context = host.seat(&text, seat);
        host.adapter
            .prefill_rows(
                text.executable,
                &context,
                &chunks,
                &mut [row.as_mut_slice()],
            )
            .expect("the prompt");
        row
    };
    let whole = prefill(&mut host);
    println!(
        "fp8-dispatch whole not_numbers={}",
        whole.iter().filter(|value| !value.is_finite()).count()
    );
    executor::set_layer_cut_for_a_test(raw, Some(0)).expect("the cut");
    // the plan of layer zero, whole
    SEEN_PLANS.lock().expect("the plans").clear();
    DISPATCH_CUT.store(usize::MAX - 1, Ordering::Relaxed);
    executor::fill_scratch_for_a_test(raw, None, 0).expect("cleared");
    let _ = prefill(&mut host);
    let plans = SEEN_PLANS.lock().expect("the plans").clone();
    for (segment, plan) in plans.iter().enumerate() {
        for (index, name) in plan.iter().enumerate() {
            println!("fp8-dispatch plan segment={segment} index={index} {name}");
        }
    }
    let length = plans.last().map_or(0, Vec::len);
    // a buffer is dirty when it holds more values that are not numbers than after the embedding
    // alone: read as f32, and the half-precision tiles also as halves (the E4M3 tiles' bytes and the
    // f32 rows read as halves are no numbers' patterns by chance)
    let mut baseline: Vec<(usize, usize)> = Vec::new();
    let mut writers: Vec<String> = Vec::new();
    for cut in 1..length.saturating_sub(3) {
        DISPATCH_CUT.store(cut, Ordering::Relaxed);
        executor::fill_scratch_for_a_test(raw, None, 0).expect("cleared");
        let _ = prefill(&mut host);
        let (cards, _) = executor::readback_for_a_test(raw, 386, true).expect("the readback");
        let census = &cards[0].census;
        if baseline.is_empty() {
            baseline = census
                .iter()
                .map(|(_, _, f32s, f16s, _)| (*f32s, *f16s))
                .collect();
        }
        let dirty: Vec<String> = census
            .iter()
            .zip(&baseline)
            .filter(|((name, _, f32s, f16s, _), (b32, b16))| {
                f32s > b32 || (name.starts_with("half_") && f16s > b16)
            })
            .map(|((name, bytes, f32s, f16s, first), _)| {
                format!("{name}(bytes={bytes} f32={f32s} f16={f16s} first={first:?})")
            })
            .collect();
        let last = plans
            .last()
            .and_then(|plan| plan.get(cut - 1))
            .map_or("", String::as_str);
        println!("fp8-dispatch cut={cut} last={last} dirty={dirty:?}");
        if !dirty.is_empty() {
            writers.push(format!("{cut}:{}", last.split(' ').next().unwrap_or("")));
        }
    }
    DISPATCH_CUT.store(usize::MAX, Ordering::Relaxed);
    executor::set_layer_cut_for_a_test(raw, None).expect("the cut cleared");
    let whole = prefill(&mut host);
    let not_numbers = whole.iter().filter(|value| !value.is_finite()).count();
    executor::reset();
    assert!(
        writers.is_empty() && not_numbers == 0,
        "dispatches of layer zero writing a value that is not a number: {writers:?}; the row's \
         values that are not numbers: {not_numbers}"
    );
}
