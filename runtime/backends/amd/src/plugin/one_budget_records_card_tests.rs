// =============================================================================
// File: one_budget_records_card_tests.rs
// Description: The hybrid engine's state records under the one byte budget (OneBudget(P), the memory plan's section 3.4) on the card (and a record parked behind another model's committed queue, credited at that model's placement read): a seat's record mapped at acquire, a verify shadow held for its round, both kept mapped after their holders are done and reused, and every row bit for bit the rows of the same words over records backed at the cut, on one card and on the tensor pair.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::one_budget_records_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **One script of words, run twice**: once over records backed at the cut (`PoolMode::Seats`, every
//! pool kind on the wire today) and once over records mapped from the one byte budget
//! (`PoolMode::OneBudget`, reached through `resident::one_budget_for_tests` until S2's pool kind).
//! The script acquires three seats, writes their prompts, steps them together, verifies runs on two
//! of them and commits, retires one, acquires it again and writes its prompt again, and steps once
//! more; every row it reads is kept. The two runs' rows must be equal bit for bit, and under the
//! budget the records mapped are counted at each point of the script.

use super::async_card_tests::try_load_qwen_spanning;
use super::executor;
use super::vision_card_tests::{Host, Resident, argmax, path};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{BatchedStepRepr, CommitVerifiedRepr, VerifyRunInput};

/// Records mapped on every card, when the records are mapped from the one byte budget.
fn mapped(text: &Resident) -> Option<Vec<usize>> {
    let budgets =
        executor::record_budgets_for_a_test(text.model.0.raw).expect("the cards' records");
    budgets
        .iter()
        .map(|budget| budget.map(|(mapped, _, _)| mapped))
        .collect()
}

/// Free bytes of every card's one byte budget.
fn free(text: &Resident) -> Vec<u64> {
    executor::record_budgets_for_a_test(text.model.0.raw)
        .expect("the cards' records")
        .iter()
        .map(|budget| budget.map_or(0, |(_, _, free)| free))
        .collect()
}

fn steps(
    host: &mut Host,
    text: &Resident,
    at: &[(u32, u32, u64)],
    vocabulary: usize,
) -> Vec<Vec<f32>> {
    let seat = host.seat(text, 0);
    let entries: Vec<BatchedStepRepr> = at
        .iter()
        .map(|&(slot, token, position)| BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot,
            token,
            position,
        })
        .collect();
    let mut rows = vec![vec![0.0_f32; vocabulary]; at.len()];
    let mut presence = vec![0_u8; at.len()];
    {
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .step_rows(text.executable, &seat, &entries, &mut views, &mut presence)
            .expect("a batched step");
    }
    rows
}

/// **The script**, answering every row it read. `budget` checks the records mapped at each point.
fn script(pair: bool, budget: bool, qwen: &std::path::Path) -> Vec<Vec<f32>> {
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(budget);
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    let loaded = try_load_qwen_spanning(
        &mut host,
        qwen,
        6,
        1_024,
        pair,
        crate::kernels::working::CHUNK_TOKENS as u64,
    );
    super::resident::one_budget_for_tests::set(false);
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let cards = if pair { 2 } else { 1 };
    let expect = |text: &Resident, records: usize, what: &str| {
        let held = mapped(text);
        if budget {
            assert_eq!(held, Some(vec![records; cards]), "{what}");
        } else {
            assert_eq!(held, None, "records backed at the cut: {what}");
        }
    };
    expect(&text, 0, "no record is mapped before a seat is acquired");
    let workspace = host.seat(&text, 0);
    let mut rows = Vec::new();
    // ---- three seats acquired: a record each ------------------------------------------------------
    for slot in 0..3 {
        let answer = host.adapter.acquire_seat(&workspace).expect("an answer");
        assert_eq!(answer.seat, slot, "the lowest free id");
    }
    expect(&text, 3, "a record a seat acquired");
    let mut next = [0_u32; 3];
    let mut at = [0_u64; 3];
    for slot in 0..3_u32 {
        let prompt = &prompts[slot as usize];
        host.fresh_seat(&text, slot, prompt.len() as u64 + 64);
        let row = host
            .prompt(&text, slot, prompt, 64, vocabulary)
            .expect("a prompt");
        next[slot as usize] = argmax(&row);
        at[slot as usize] = prompt.len() as u64;
        rows.push(row);
    }
    // ---- three seats stepped together -------------------------------------------------------------
    for _ in 0..4 {
        let entries: Vec<(u32, u32, u64)> = (0..3)
            .map(|slot| (slot as u32, next[slot], at[slot]))
            .collect();
        for (slot, row) in steps(&mut host, &text, &entries, vocabulary)
            .into_iter()
            .enumerate()
        {
            next[slot] = argmax(&row);
            at[slot] += 1;
            rows.push(row);
        }
    }
    // ---- a verify round on seats 0 and 1: a shadow each, held for the round ------------------------
    let runs: Vec<Vec<u32>> = (0..2).map(|slot| vec![next[slot], 220, 330, 440]).collect();
    let inputs: Vec<VerifyRunInput<'_>> = (0..2)
        .map(|slot| VerifyRunInput {
            slot: slot as u32,
            first_position: at[slot],
            tokens: &runs[slot],
        })
        .collect();
    let mut verified = vec![vec![0.0_f32; vocabulary]; 8];
    {
        let mut views: Vec<&mut [f32]> = verified.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .verify_rows(text.executable, &workspace, &inputs, &mut views)
            .expect("verify_rows");
    }
    expect(
        &text,
        5,
        "a shadow a verifying seat, beside the three seats' records",
    );
    // seat 0 keeps two of its run (a replay), seat 1 its whole run (the shadow adopted)
    let commits: Vec<CommitVerifiedRepr> = [(0_u32, 2_u64), (1, 4)]
        .iter()
        .map(|&(slot, kept)| CommitVerifiedRepr {
            struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
            slot,
            reserved: 0,
            kept,
        })
        .collect();
    host.adapter
        .commit_verified(&workspace, &commits)
        .expect("the commit");
    next[0] = argmax(&verified[1]);
    at[0] += 2;
    next[1] = argmax(&verified[7]);
    at[1] += 4;
    rows.extend(verified);
    expect(
        &text,
        5,
        "the shadows given back at the commit stay mapped until their bytes are wanted",
    );
    // ---- seat 2 retired and acquired again: its record is reused, nothing is mapped ----------------
    host.adapter
        .release_seat(&host.seat(&text, 2))
        .expect("the request ends");
    host.adapter
        .retire_seat(&host.seat(&text, 2))
        .expect("retired");
    expect(&text, 5, "a retired seat's record stays mapped");
    let again = host.adapter.acquire_seat(&workspace).expect("an answer");
    assert_eq!(again.seat, 2);
    expect(&text, 5, "the next seat reuses a mapped record");
    let prompt = &prompts[2];
    host.fresh_seat(&text, 2, prompt.len() as u64 + 64);
    let row = host
        .prompt(&text, 2, prompt, 64, vocabulary)
        .expect("the prompt again");
    assert_eq!(
        row, rows[2],
        "a seat acquired again over a reused record answers its prompt as a fresh seat"
    );
    next[2] = argmax(&row);
    at[2] = prompt.len() as u64;
    rows.push(row);
    for _ in 0..2 {
        let entries: Vec<(u32, u32, u64)> = (0..3)
            .map(|slot| (slot as u32, next[slot], at[slot]))
            .collect();
        for (slot, row) in steps(&mut host, &text, &entries, vocabulary)
            .into_iter()
            .enumerate()
        {
            next[slot] = argmax(&row);
            at[slot] += 1;
            rows.push(row);
        }
    }
    // ---- the spare records given back: their bytes return to the budget ----------------------------
    if budget {
        let before = free(&text);
        executor::give_back_spare_records_for_a_test(text.model.0.raw).expect("given back");
        expect(&text, 3, "only the three seats' records stay mapped");
        let after = free(&text);
        for (card, (before, after)) in before.iter().zip(&after).enumerate() {
            assert!(
                after > before,
                "card {card}: the two spare records' bytes are back in the budget ({before} -> {after})"
            );
        }
    }
    drop(host);
    executor::reset();
    rows
}

fn equal_rows(pair: bool, qwen: &std::path::Path) {
    let whole = script(pair, false, qwen);
    let budget = script(pair, true, qwen);
    assert_eq!(whole.len(), budget.len());
    for (index, (whole, budget)) in whole.iter().zip(&budget).enumerate() {
        let first = whole
            .iter()
            .zip(budget)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(
            first, None,
            "row {index}: the row over records mapped from the budget differs from the row over \
             records backed at the cut"
        );
    }
    eprintln!(
        "one budget records ({}): {} rows bit for bit",
        if pair { "pair" } else { "one card" },
        whole.len()
    );
}

/// **One card**: the served 27B MXFP4 file.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn state_records_from_the_one_budget_answer_the_rows_of_records_backed_at_the_cut() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    equal_rows(false, &qwen);
}

/// **The tensor pair**: every card holds its own share of a seat's record.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn state_records_from_the_one_budget_answer_the_rows_of_records_backed_at_the_cut_on_the_pair() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    equal_rows(true, &qwen);
}

/// **A verify round the budget holds no shadow for is `BUSY` and takes nothing** (the memory plan's
/// section 3.7, S4a): with every spare record given back and the budget's free bytes held by
/// another, a round with a run of four tokens is refused retryable, maps no record and leaves the
/// seat as it was; once the bytes are free the same round runs and answers the rows a round that
/// never waited answers.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_round_with_no_room_for_its_shadow_is_busy_and_takes_nothing() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let round = |budget: bool| -> Vec<Vec<f32>> {
        let _lock = executor::plugin_lock();
        executor::reset();
        super::resident::one_budget_for_tests::set(budget);
        let mut host = Host::open();
        let loaded = try_load_qwen_spanning(
            &mut host,
            &qwen,
            2,
            1_024,
            false,
            crate::kernels::working::CHUNK_TOKENS as u64,
        );
        super::resident::one_budget_for_tests::set(false);
        let (text, vocabulary, prompts) =
            loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
        let workspace = host.seat(&text, 0);
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            0
        );
        let prompt = &prompts[0];
        host.fresh_seat(&text, 0, prompt.len() as u64 + 16);
        let row = host
            .prompt(&text, 0, prompt, 64, vocabulary)
            .expect("a prompt");
        let run = vec![argmax(&row), 220, 330, 440];
        let inputs = [VerifyRunInput {
            slot: 0,
            first_position: prompt.len() as u64,
            tokens: &run,
        }];
        let mut rows = vec![vec![0.0_f32; vocabulary]; run.len()];
        if budget {
            executor::give_back_spare_records_for_a_test(text.model.0.raw).expect("given back");
            let held =
                executor::hold_budget_for_a_test(text.model.0.raw, Some(0), &[]).expect("held");
            let before = mapped(&text);
            let refused = {
                let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
                host.adapter
                    .verify_rows(text.executable, &workspace, &inputs, &mut views)
                    .expect_err("no room for the shadow")
            };
            assert_eq!(
                refused.status(),
                tenta_device::plugin::status::Status::BUSY,
                "{refused:?}"
            );
            assert_eq!(mapped(&text), before, "the refused round mapped nothing");
            executor::hold_budget_for_a_test(text.model.0.raw, None, &held).expect("released");
        }
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .verify_rows(text.executable, &workspace, &inputs, &mut views)
                .expect("the round once the bytes are free");
        }
        drop(host);
        executor::reset();
        rows
    };
    let plain = round(false);
    let waited = round(true);
    for (index, (plain, waited)) in plain.iter().zip(&waited).enumerate() {
        assert!(
            plain
                .iter()
                .zip(waited)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "row {index} of the round that waited differs"
        );
    }
}

/// **An acquire the one byte budget holds no state record for names the record's bytes** (group
/// 39): with every spare record given back and the budget's free bytes held by another, the second
/// seat's `acquire_seat` answers `EXHAUSTED_STATE_PAGES` with nothing taken and leaves the device's
/// record `records-short bytes=<N> need=state` (code `MEMORY`, `N` one record's charge); once the
/// bytes are free the same acquire takes the seat.
///
/// **Mutation.** Leave the record unwritten for a dry record (the road before): the record
/// assertions fail.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn an_acquire_with_no_room_for_its_record_names_the_records_bytes() {
    use tenta_device::plugin::hosting::BackendAdapter;
    use tenta_device::plugin::repr::{RefusalReasonRepr, SeatAcquireRepr};
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    let mut host = Host::open();
    let loaded = try_load_qwen_spanning(
        &mut host,
        &qwen,
        2,
        1_024,
        false,
        crate::kernels::working::CHUNK_TOKENS as u64,
    );
    super::resident::one_budget_for_tests::set(false);
    let (text, _, _) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    let first = host.adapter.acquire_seat(&workspace).expect("an answer");
    assert_eq!(first.exhausted, SeatAcquireRepr::EXHAUSTED_NONE);
    executor::give_back_spare_records_for_a_test(text.model.0.raw).expect("given back");
    let held = executor::hold_budget_for_a_test(text.model.0.raw, Some(0), &[]).expect("held");
    let before = mapped(&text);
    let dry = host.adapter.acquire_seat(&workspace).expect("an answer");
    assert_eq!(dry.exhausted, SeatAcquireRepr::EXHAUSTED_STATE_PAGES);
    assert_eq!(dry.seat, SeatAcquireRepr::NO_SEAT);
    assert_eq!(mapped(&text), before, "the refused acquire mapped nothing");
    let reason = host
        .adapter
        .refusal_reason(host.device)
        .expect("the device's reason");
    let detail = reason.text().unwrap_or("").to_owned();
    println!("dry acquire: {detail}");
    assert_eq!(reason.code, RefusalReasonRepr::MEMORY, "{detail}");
    let bytes: u64 = detail
        .strip_prefix("records-short bytes=")
        .and_then(|rest| rest.strip_suffix(" need=state"))
        .and_then(|figure| figure.parse().ok())
        .unwrap_or_else(|| panic!("not a records-short record: {detail}"));
    assert!(bytes > 0, "{detail}");
    executor::hold_budget_for_a_test(text.model.0.raw, None, &held).expect("released");
    let again = host.adapter.acquire_seat(&workspace).expect("an answer");
    assert_eq!(again.exhausted, SeatAcquireRepr::EXHAUSTED_NONE);
    assert_eq!(again.seat, 1);
    drop(host);
    executor::reset();
}

/// **Under the one byte budget the placement report reads the card and the pool now** (the memory
/// plan's S3, `measured-pool-warmup-design-20261114.md`): right after the load the pool maps nothing,
/// and through a seat's acquire, its prompt, its release and retirement and the spare records given
/// back, `cache_bytes` is the bytes the pool maps at that moment (a seat given back still counted
/// while its memory stays mapped), the model's placement ledger names the same cache (the host's
/// start check), and `card_free` is a fresh read that moves with it: at each step what the card
/// gave or took beyond the pool's own bytes stays within one granule a card (KFD's counter moves in
/// whole granules), so the host's `held_nonpool = (start_free - free1) - mapped1` holds no pool byte.
///
/// **Mutation caught:** a `card_free` read at the fit and kept, `cache_bytes` the pool's span or its
/// fitted size, a ledger's cache that is not the report's, or a given-back record no longer counted
/// while it is still mapped.
fn report_reads_the_card_now(pair: bool, qwen: &std::path::Path) {
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    let loaded = try_load_qwen_spanning(
        &mut host,
        qwen,
        6,
        1_024,
        pair,
        crate::kernels::working::CHUNK_TOKENS as u64,
    );
    super::resident::one_budget_for_tests::set(false);
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let cards = if pair { 2 } else { 1 };
    let report = |host: &mut Host| {
        host.adapter
            .get_seat_capacity(&host.seat(&text, 0))
            .expect("the report")
            .1
    };
    // what the card's free memory moved by beyond the pool's own bytes, against the earlier reading
    let beyond = |before: (u64, u64), now: (u64, u64)| -> i64 {
        (before.0 as i64 - now.0 as i64) - (now.1 as i64 - before.1 as i64)
    };
    let granule = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES as i64;
    let at = |r: tenta_device::plugin::repr::PlacementReportRepr| (r.card_free, r.cache_bytes);
    let loaded_report = report(&mut host);
    assert_eq!(loaded_report.card_free_present, 1);
    assert_eq!(
        loaded_report.cache_bytes, 0,
        "nothing is mapped after the load"
    );
    let mut last = at(loaded_report);
    let mut step = |host: &mut Host, what: &str, grew: Option<bool>| {
        let mut read = report(host);
        let mut now = at(read);
        let mut moved = beyond(last, now);
        // **Memory given back reaches the card's counters a little later** (the driver frees a
        // retired object behind the call): the reading is taken again until it settles, at most 5 s,
        // and how long that took is printed
        let started = std::time::Instant::now();
        while moved.abs() > granule * cards && started.elapsed().as_secs() < 5 {
            std::thread::sleep(std::time::Duration::from_millis(50));
            read = report(host);
            now = at(read);
            moved = beyond(last, now);
        }
        println!(
            "report {} {what}: card_free={} kfd_available={} cache_bytes={} beyond_the_pool={moved} \
             settled_after_ms={}",
            if pair { "pair" } else { "card" },
            now.0,
            read.kfd_available,
            now.1,
            started.elapsed().as_millis()
        );
        match grew {
            Some(true) => assert!(now.1 > last.1, "{what}: the pool maps more"),
            Some(false) => assert!(now.1 < last.1, "{what}: the pool maps less"),
            None => assert_eq!(now.1, last.1, "{what}: the pool maps the same"),
        }
        // the safe side always: the card never shows more free memory than the pool's own bytes
        // explain (a pool byte hidden in `held_nonpool` would make the host's `P` too large)
        assert!(
            moved >= -granule * cards,
            "{what}: the card freed {} B more than the pool gave back",
            -moved
        );
        assert!(
            moved <= granule * cards,
            "{what}: the card moved {moved} B beyond the pool's own bytes, not settled after 5 s"
        );
        let ledger = host
            .adapter
            .get_placement_ledger(&host.seat(&text, 0))
            .expect("the ledger");
        assert_eq!(
            ledger.cache, now.1,
            "{what}: the ledger's cache is the report's pool"
        );
        last = now;
    };
    let workspace = host.seat(&text, 0);
    assert_eq!(
        host.adapter
            .acquire_seat(&workspace)
            .expect("an answer")
            .seat,
        0
    );
    step(&mut host, "a seat acquired", Some(true));
    let prompt = &prompts[0];
    host.fresh_seat(&text, 0, prompt.len() as u64 + 64);
    let _ = host
        .prompt(&text, 0, prompt, 64, vocabulary)
        .expect("a prompt");
    step(&mut host, "its prompt written", Some(true));
    host.adapter
        .release_seat(&host.seat(&text, 0))
        .expect("the request ends");
    host.adapter
        .retire_seat(&host.seat(&text, 0))
        .expect("retired");
    step(&mut host, "released and retired", None);
    executor::give_back_spare_records_for_a_test(text.model.0.raw).expect("given back");
    step(&mut host, "the spare records given back", Some(false));
    drop(host);
    executor::reset();
}

#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn the_placement_report_reads_the_card_and_the_mapped_pool_now() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    report_reads_the_card_now(false, &qwen);
}

#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn the_placement_report_reads_the_cards_and_the_mapped_pool_now_on_the_pair() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    report_reads_the_card_now(true, &qwen);
}

/// **A drafting seat's ring rides its promise and never refuses it** (the ring rule of 2026-11-19,
/// `evidence/TF-P02-104/adr0069-step2b-plan-20261119.md` §8), the 27B alone on one card under the
/// one byte budget with the DSpine drafter attached (its rings records of the budget): seat 0's
/// promise holds its ring ahead (it rides, the promised seats' records count one ring record more,
/// the account's promised bytes hold them), its first prompt chunk takes it (no take refused) and it
/// rides no more; seat 1's promise made while another holder takes every free byte of the budget is
/// still granted, its ring left optional, and once the bytes are free its first chunk takes a ring.
/// Every row both seats read, prompts and four steps together, is the same bit for bit as the same
/// words with seat 1's ring riding.
///
/// **Mutation.** Leave the ring optional in `records_still_wanted` (the road before): the records
/// wanted lack the ring. Refuse the promise the ring cannot ride: `fresh_seat` panics on the
/// refused promise.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf and the published DSpine drafter"]
fn a_drafting_seats_ring_rides_its_promise_and_never_refuses_it() {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let riding = ring_round(false, &qwen);
    let held = ring_round(true, &qwen);
    assert_eq!(riding.len(), held.len());
    for (index, (riding, held)) in riding.iter().zip(&held).enumerate() {
        assert!(
            riding
                .iter()
                .zip(held)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "row {index} differs where seat 1's ring could not ride"
        );
    }
}

/// [`a_drafting_seats_ring_rides_its_promise_and_never_refuses_it`]'s words, seat 1's promise made
/// with the budget held by another where `hold`; answers every row read.
fn ring_round(hold: bool, qwen: &std::path::Path) -> Vec<Vec<f32>> {
    const CHUNK: usize = 2_048;
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::one_budget_for_tests::set(true);
    let mut host = Host::open();
    let loaded = try_load_qwen_spanning(&mut host, qwen, 4, 4_096, false, CHUNK as u64);
    super::resident::one_budget_for_tests::set(false);
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let raw = text.model.0.raw;
    executor::attach_dspine_for_a_test(
        raw,
        std::path::Path::new(tenta_test_models::path(
            "drafter-cache/tencent-qwen3.8-27b-dspine-b16",
        )),
        4,
    )
    .expect("the DSpine drafter attached");
    let read = || {
        executor::ring_ride_for_a_test(raw, 2)
            .expect("the drafting card")
            .expect("a drafter")
    };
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
    let before = read();
    assert_eq!(before.riding, [false, false], "no promise, no ring rides");
    assert_eq!(before.riding_bytes, 0);
    let mut rows = Vec::new();
    let mut next = [0_u32; 2];
    let mut at = [0_u64; 2];
    // ---- seat 0: its ring rides its promise until its first chunk takes it ------------------------
    let prompt = &prompts[0];
    host.fresh_seat(&text, 0, prompt.len() as u64 + 64);
    let promised = read();
    eprintln!("ring ride hold={hold}: seat 0 promised {promised:?}");
    assert_eq!(
        promised.riding,
        [true, false],
        "seat 0's ring rides its promise"
    );
    assert!(
        promised.ring_charge > 0,
        "the rings are records of the budget"
    );
    assert_eq!(
        promised.riding_bytes, promised.ring_charge,
        "one ring record rides"
    );
    assert!(
        promised.wanted >= before.wanted + promised.ring_charge,
        "the records the promised seats still want count the ring: {before:?} -> {promised:?}"
    );
    assert!(
        promised.promised >= promised.wanted,
        "the account holds the records ahead, the ring among them: {promised:?}"
    );
    let row = host
        .prompt(&text, 0, prompt, CHUNK, vocabulary)
        .expect("seat 0's prompt");
    next[0] = argmax(&row);
    at[0] = prompt.len() as u64;
    rows.push(row);
    let taken = read();
    assert!(taken.ringed[0], "seat 0's first chunk took its ring");
    assert!(!taken.riding[0], "a ring taken rides no more");
    assert_eq!(taken.no_room, 0, "no ring take was refused");
    // ---- seat 1: a promise the ring cannot ride is still granted ----------------------------------
    let held = if hold {
        executor::give_back_spare_records_for_a_test(raw).expect("given back");
        Some(executor::hold_budget_for_a_test(raw, Some(0), &[]).expect("held"))
    } else {
        None
    };
    let prompt = &prompts[1];
    // `fresh_seat` asserts the promise is granted
    host.fresh_seat(&text, 1, prompt.len() as u64 + 64);
    let second = read();
    eprintln!("ring ride hold={hold}: seat 1 promised {second:?}");
    assert_eq!(
        second.riding[1], !hold,
        "seat 1's ring rides where the budget holds it, else stays optional"
    );
    if let Some(held) = held {
        executor::hold_budget_for_a_test(raw, None, &held).expect("released");
    }
    let row = host
        .prompt(&text, 1, prompt, CHUNK, vocabulary)
        .expect("seat 1's prompt");
    next[1] = argmax(&row);
    at[1] = prompt.len() as u64;
    rows.push(row);
    let last = read();
    assert_eq!(
        last.ringed,
        [true, true],
        "both seats took a ring: {last:?}"
    );
    // ---- both seats stepped together --------------------------------------------------------------
    for _ in 0..4 {
        let entries: Vec<(u32, u32, u64)> = (0..2)
            .map(|slot| (slot as u32, next[slot], at[slot]))
            .collect();
        for (slot, row) in steps(&mut host, &text, &entries, vocabulary)
            .into_iter()
            .enumerate()
        {
            next[slot] = argmax(&row);
            at[slot] += 1;
            rows.push(row);
        }
    }
    drop(host);
    executor::reset();
    rows
}

// ---- the committed queue of 2026-11-20: another model's copy queue -------------------------------

/// The card's one byte budget, both models'.
const BESIDE_P: u64 = 4 << 30;
/// The ids each workspace holds.
const BESIDE_IDS: u32 = 4;
/// The prompt pass both models are cut for, and the exported prefix's length (one snapshot point).
const BESIDE_CHUNK: u64 = 2_048;

/// **One model's words read another model's finished copies, so its given-back records wait for
/// nothing** (the card-wide advance, ADR-0069 step 3 slice 3a-3b; before it this was the committed
/// queue of 2026-11-20, whose records parked until a supply swept them): two Qwen 3.5 0.8B models on
/// one card under one `P`. Y publishes a prefix of 2,048 positions and enqueues its group 44 export
/// into registered regions, then no word of Y runs; X acquires three seats, prompts them, releases
/// and retires them. X's own words read Y's copy queue's completions, so Y's queue is idle for the
/// card with no word of Y, X's own credit leaves no record waiting, and its `get_seat_supply` finds
/// nothing to wait. Y's export is then polled and collected as if nothing had touched it: done,
/// every byte moved, landed.
///
/// **Mutation.** Remove `advance_beside` from `observed_model` (the card-wide advance): Y's queue
/// stands committed after X's words, X's records wait behind it, and this fails.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_models_words_read_anothers_finished_copies_so_its_records_never_wait() {
    use super::host_tier_card_tests::{regions_for, share, transfer, unregister};
    use tenta_device::plugin::repr::{
        PrecisionRoleRepr, TRANSFER_DONE, TRANSFER_PENDING, WorkspacePolicyRepr,
        precision_role as role,
    };
    let qwen = path(
        "TENTA_QWEN35_08B",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    host.plan = Some(vec![
        PrecisionRoleRepr::request(
            role::PROMPT_PASS,
            PrecisionRoleRepr::PREFERRED,
            PrecisionRoleRepr::NATIVE,
            [BESIDE_CHUNK, 0, 0, 0],
        ),
        PrecisionRoleRepr::request(
            role::POOL_ACCOUNTING,
            PrecisionRoleRepr::REQUIRED,
            PrecisionRoleRepr::NATIVE,
            [1, 0, 0, 0],
        ),
    ]);
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, BESIDE_P));
    let load = |host: &mut Host| {
        try_load_qwen_spanning(host, &qwen, BESIDE_IDS, 8_192, false, BESIDE_CHUNK)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"))
    };
    let (x, vocabulary, prompts) = load(&mut host);
    let (y, _, _) = load(&mut host);
    // ---- Y: a published prefix, exported asynchronously, and then no word of Y -------------------
    let y_workspace = host.seat(&y, 0);
    assert_eq!(
        host.adapter
            .acquire_seat(&y_workspace)
            .expect("an answer")
            .seat,
        0
    );
    host.adapter
        .set_snapshot_budget(&y_workspace, 1 << 30)
        .expect("the snapshot budget");
    let long: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(BESIDE_CHUNK as usize)
        .collect();
    host.fresh_seat(&y, 0, BESIDE_CHUNK + 64);
    host.prompt(&y, 0, &long, BESIDE_CHUNK as usize, vocabulary)
        .expect("Y's prompt");
    let published = host
        .adapter
        .publish_prefix(&share(&host, &y, 0, 1, BESIDE_CHUNK))
        .expect("publish_prefix");
    assert_eq!(published, 1, "Y's prefix publishes");
    host.adapter
        .release_seat(&host.seat(&y, 0))
        .expect("Y's request ends");
    let exported = share(&host, &y, 0, 1, BESIDE_CHUNK);
    let size = host
        .adapter
        .export_prefix(&transfer(exported, 0, 0), &mut [])
        .expect("the size query");
    assert!(size > 0, "the prefix exports");
    let (ids, segments) = regions_for(&mut host, &y, size);
    host.adapter
        .enqueue_export_prefix(&transfer(exported, 0, size), &segments, 31)
        .expect("the export enqueued");
    // ---- X: three seats prompted and retired while Y's copy queue is committed --------------------
    let x_workspace = host.seat(&x, 0);
    for slot in 0..3_u32 {
        let answer = host.adapter.acquire_seat(&x_workspace).expect("an answer");
        assert_eq!(answer.seat, slot, "the lowest free id");
        let prompt = &prompts[slot as usize];
        host.fresh_seat(&x, slot, prompt.len() as u64 + 16);
        host.prompt(&x, slot, prompt, BESIDE_CHUNK as usize, vocabulary)
            .expect("X's prompt");
    }
    for slot in 0..3_u32 {
        host.adapter
            .release_seat(&host.seat(&x, slot))
            .expect("the request ends");
        host.adapter
            .retire_seat(&host.seat(&x, slot))
            .expect("retired");
    }
    // the export's copies have long finished on the card; nothing of Y has read their completion
    std::thread::sleep(std::time::Duration::from_millis(500));
    let committed = executor::copy_queue_committed_for_a_test(y.model.0.raw).expect("Y's card");
    eprintln!("committed queue: Y's copy queue {committed:?}");
    assert_eq!(
        committed.map(|(_, committed)| committed),
        Some(false),
        "X's words read Y's completions: Y's copy queue is idle for the card with no word of Y"
    );
    let waiting = executor::own_credit_for_a_test(x.model.0.raw).expect("X's credit");
    eprintln!("committed queue: X's own credit leaves {waiting} records waiting");
    assert!(
        waiting == 0,
        "none of X's retired records waits behind Y's finished export"
    );
    // ---- X's supply: nothing is left to credit or to wait ------------------------------------------
    let before = mapped(&x).expect("X's records under the budget");
    let supply = host
        .adapter
        .get_seat_supply(&x_workspace)
        .expect("X's supply");
    let after = mapped(&x).expect("X's records under the budget");
    eprintln!("committed queue: X's supply {supply:?}, records mapped {before:?} -> {after:?}");
    assert!(
        !executor::records_waiting_for_a_test(x.model.0.raw).expect("X"),
        "X's supply credited every record it gave back in one word"
    );
    assert_eq!(
        executor::copy_queue_committed_for_a_test(y.model.0.raw)
            .expect("Y's card")
            .map(|(_, committed)| committed),
        Some(false),
        "Y's copy queue is idle for the card once its completions are read"
    );
    // ---- Y's export answers as if nothing had touched it ------------------------------------------
    let started = std::time::Instant::now();
    let state = loop {
        let state = host
            .adapter
            .poll_transfer(&y_workspace, 31)
            .expect("a poll");
        if state.state != TRANSFER_PENDING {
            break state;
        }
        assert!(
            started.elapsed() < std::time::Duration::from_secs(60),
            "Y's export still pending"
        );
        std::thread::yield_now();
    };
    assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
    assert_eq!(state.bytes_moved, size);
    let answer = host
        .adapter
        .collect_transfer(&y_workspace, 31)
        .expect("Y's export collected");
    assert_eq!((answer.landed, answer.image_bytes), (1, size));
    unregister(&mut host, &y, &ids);
    drop(host);
    executor::reset();
}
