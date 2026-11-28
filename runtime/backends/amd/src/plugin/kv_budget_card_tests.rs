// =============================================================================
// File: kv_budget_card_tests.rs
// Description: The hybrid engine's key/value pool under the one byte budget on the card: extents backed as promises want them, single-holder blocks relocated out of the top extent and the extent given back with the same rows, and the latency of an acquire and of a relocation (p50, p99), on one card and on the tensor pair; and a record backed from a pool full of extents taking back only one.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::kv_budget_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **The cycle**: seat 1 writes a prompt long enough to fill the first extent, seat 2 a short prompt
//! whose blocks land in the second, seat 1 is released (its blocks free below the boundary), and the
//! blocks of seat 2 are moved down and the second extent given back. Seat 2 then steps; its row must
//! be the row of the first cycle, bit for bit, whichever blocks it sits in. Every cycle times the
//! relocation and the give-back. Then a seat is acquired and retired many times over a reused record
//! and over a record mapped fresh, each acquire timed.

use super::async_card_tests::try_load_qwen_spanning;
use super::executor;
use super::vision_card_tests::{Host, Resident, argmax, path};
use std::time::{Duration, Instant};
use tenta_device::plugin::hosting::TrustedModelTransport;

fn backing(text: &Resident) -> Vec<(usize, usize, u64)> {
    executor::kv_backing_for_a_test(text.model.0.raw)
        .expect("the cards' pools")
        .into_iter()
        .map(|backing| backing.expect("a pool backed on demand"))
        .collect()
}

fn percentile(times: &mut [Duration], at: f64) -> Duration {
    times.sort_unstable();
    let index = ((times.len() as f64 - 1.0) * at).round() as usize;
    times[index.min(times.len() - 1)]
}

fn cycles(pair: bool) {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    let loaded = try_load_qwen_spanning(&mut host, &qwen, 4, 40_960, pair, 2_048);
    super::resident::one_budget_for_tests::set(false);
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    assert!(
        backing(&text)
            .iter()
            .all(|(backed, limit, _)| *backed == 0 && *limit == 0),
        "nothing is backed before a promise: {:?}",
        backing(&text)
    );
    for slot in 0..3 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    // a prompt that fills the first extent: the three prompts over and over
    let long: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(36_000)
        .collect();
    let short = prompts[2].clone();
    let mut reference: Option<Vec<f32>> = None;
    let (mut relocations, mut steps) = (Vec::new(), Vec::new());
    for cycle in 0..12 {
        host.fresh_seat(&text, 1, long.len() as u64 + 16);
        host.prompt(&text, 1, &long, 2_048, vocabulary)
            .expect("the long prompt");
        host.fresh_seat(&text, 2, short.len() as u64 + 16);
        let row = host
            .prompt(&text, 2, &short, 2_048, vocabulary)
            .expect("the short prompt");
        let backed: Vec<usize> = backing(&text)
            .iter()
            .map(|(backed, _, _)| *backed)
            .collect();
        assert!(
            backed.iter().all(|backed| *backed >= 2),
            "cycle {cycle}: the long prompt took the first extent: {backed:?}"
        );
        host.adapter
            .release_seat(&host.seat(&text, 1))
            .expect("the long request ends");
        let (answers, took) =
            executor::relocate_kv_for_a_test(text.model.0.raw).expect("a relocation");
        assert!(
            answers
                .iter()
                .all(|(moved, given)| *moved > 0 && *given > 0),
            "cycle {cycle}: seat 2's blocks moved down and the top extent given back: {answers:?}"
        );
        relocations.push(took);
        let started = Instant::now();
        let step = host
            .step(&text, 2, argmax(&row), short.len() as u64, vocabulary)
            .expect("the step after the move");
        steps.push(started.elapsed());
        match &reference {
            None => reference = Some(step),
            Some(first) => assert!(
                first
                    .iter()
                    .zip(&step)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "cycle {cycle}: seat 2's row after its blocks moved is not the first cycle's"
            ),
        }
        host.adapter
            .release_seat(&host.seat(&text, 2))
            .expect("the short request ends");
    }
    // ---- acquire latency over a reused record and over a record mapped fresh ---------------------
    host.adapter
        .retire_seat(&host.seat(&text, 2))
        .expect("retired");
    let (mut reused, mut fresh) = (Vec::new(), Vec::new());
    for round in 0..64 {
        if round % 2 == 1 {
            executor::give_back_spare_records_for_a_test(text.model.0.raw).expect("given back");
        }
        let started = Instant::now();
        let answer = host.adapter.acquire_seat(&workspace).expect("an answer");
        let took = started.elapsed();
        assert_eq!(answer.seat, 2);
        if round % 2 == 1 {
            &mut fresh
        } else {
            &mut reused
        }
        .push(took);
        host.adapter
            .retire_seat(&host.seat(&text, 2))
            .expect("retired");
    }
    eprintln!(
        "kv budget ({}): relocation p50 {:?} p99 {:?}; next step p50 {:?} p99 {:?}; acquire reused p50 {:?} p99 {:?}, fresh p50 {:?} p99 {:?}",
        if pair { "pair" } else { "one card" },
        percentile(&mut relocations, 0.5),
        percentile(&mut relocations, 0.99),
        percentile(&mut steps, 0.5),
        percentile(&mut steps, 0.99),
        percentile(&mut reused, 0.5),
        percentile(&mut reused, 0.99),
        percentile(&mut fresh, 0.5),
        percentile(&mut fresh, 0.99),
    );
    drop(host);
    executor::reset();
}

/// **One card**: the served 27B MXFP4 file.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn blocks_moved_out_of_a_given_back_extent_answer_the_same_rows() {
    cycles(false);
}

/// **The tensor pair**: every card moves the same blocks of its own arenas.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn blocks_moved_out_of_a_given_back_extent_answer_the_same_rows_on_the_pair() {
    cycles(true);
}

/// **A record backed from a pool full of key/value extents takes back only the extents it needs**
/// (`ScheduleEngine::give_back_kv_for`): seat 0 is promised its window (several extents backed),
/// the promise is dropped (the extents stay mapped, nothing held in them), every free byte of the
/// budget is held as another holder's, and seat 1 is acquired. Its state record (about 150 MiB,
/// under one extent of about 1 GiB) must come from exactly one top extent on every card: a whole
/// give-back unmapped every extent no block is held in, and the next prompt mapped them again.
fn a_record_takes_back_one_extent(pair: bool) {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    // a window of three extents at least on every card (a pair rank's blocks are half one card's)
    let window = if pair { 81_920 } else { 40_960 };
    let loaded = try_load_qwen_spanning(&mut host, &qwen, 4, window, pair, 2_048);
    super::resident::one_budget_for_tests::set(false);
    let (text, _vocabulary, _prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    let acquired = host.adapter.acquire_seat(&workspace).expect("an answer");
    assert_eq!(acquired.seat, 0);
    host.fresh_seat(&text, 0, window);
    let before: Vec<usize> = backing(&text)
        .iter()
        .map(|(backed, _, _)| *backed)
        .collect();
    assert!(
        before.iter().all(|backed| *backed >= 3),
        "the window's promise backs several extents: {before:?}"
    );
    host.adapter
        .reserve_seat(&host.seat(&text, 0), 0)
        .expect("the promise given back");
    let held =
        executor::hold_budget_for_a_test(text.model.0.raw, Some(0), &[]).expect("the budget held");
    let acquired = host.adapter.acquire_seat(&workspace).expect("an answer");
    assert_eq!(
        acquired.seat, 1,
        "a record from the pool's extents: {acquired:?}"
    );
    let after: Vec<usize> = backing(&text)
        .iter()
        .map(|(backed, _, _)| *backed)
        .collect();
    assert_eq!(
        after,
        before.iter().map(|backed| backed - 1).collect::<Vec<_>>(),
        "one extent a card gives the record its bytes (before {before:?}, after {after:?})"
    );
    executor::hold_budget_for_a_test(text.model.0.raw, None, &held).expect("given back");
    for slot in [1, 0] {
        host.adapter
            .retire_seat(&host.seat(&text, slot))
            .expect("retired");
    }
    drop(host);
    executor::reset();
}

/// **One card**: the served 27B MXFP4 file.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_record_backed_from_a_full_pool_takes_back_one_extent() {
    a_record_takes_back_one_extent(false);
}

/// **The tensor pair**: every card gives one extent of its own arenas.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_record_backed_from_a_full_pool_takes_back_one_extent_on_the_pair() {
    a_record_takes_back_one_extent(true);
}

/// **A map one rank refuses leaves every card as it was, on the pair** (ADR-0069 slice 2b-6,
/// decided change b): card 1's backing of seat 0's promise refused by the device after card 0 backed
/// (`map_refusal_for_tests`), the group's word answers the promise refused (the ordinary `BUSY` of a
/// promise), and every card's `kv_backing` stands as before the word; disarmed, the same promise is
/// granted and seat 0's prompt row answers the roomy group's row bit for bit.
///
/// **Not run per commit** (the owner's order of 2026-11-22: the full card sets run once at the
/// series' end).
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_map_one_rank_refuses_leaves_every_card_as_it_was_on_the_pair() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    let mut host = Host::open_pair();
    let loaded = try_load_qwen_spanning(&mut host, &qwen, 4, 40_960, true, 2_048);
    super::resident::one_budget_for_tests::set(false);
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    for slot in 0..2 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    let seat = host.seat(&text, 0);
    let before = backing(&text);
    assert_eq!(before.len(), 2, "a pair");
    {
        let _armed = crate::kernels::schedule::map_refusal_for_tests::arm(&lock, 1, 0);
        let refused = host.adapter.reserve_seat(&seat, 36_000).expect("an answer");
        assert_eq!(
            refused.granted, 0,
            "card 1 refused its map: the promise is refused"
        );
    }
    let after: Vec<(usize, usize)> = backing(&text)
        .into_iter()
        .map(|(backed, limit, _)| (backed, limit))
        .collect();
    let stood: Vec<(usize, usize)> = before
        .iter()
        .map(|(backed, limit, _)| (*backed, *limit))
        .collect();
    assert_eq!(after, stood, "every card as it was");
    // the retry, roomy, answers the group's row
    let granted = host.adapter.reserve_seat(&seat, 36_000).expect("an answer");
    assert_eq!(granted.granted, 1);
    let backed: Vec<usize> = backing(&text)
        .into_iter()
        .map(|(backed, ..)| backed)
        .collect();
    assert_eq!(backed[0], backed[1], "the ranks back one map");
    let prompt = prompts[0].clone();
    let row = host
        .prompt(&text, 0, &prompt, 2_048, vocabulary)
        .expect("the retried seat's prompt");
    host.fresh_seat(&text, 1, prompt.len() as u64 + 16);
    let reference = host
        .prompt(&text, 1, &prompt, 2_048, vocabulary)
        .expect("the roomy seat's prompt");
    assert!(
        row.iter()
            .zip(&reference)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the retried seat answers the group's row"
    );
    drop(host);
    executor::reset();
}
