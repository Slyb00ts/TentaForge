// =============================================================================
// File: seat_lifecycle_card_tests.rs
// Description: ABI 41 group 38 (ADR-0067 step 3) on the card: ids, the exhausted state pool named, retire BUSY/INVALID, implicit acquire by the first step word, the shared conformance rules, in-process hosting.
// Example: TENTA_QWEN38=<test models>/bench/Qwen3.5-0.8B-Q4_K_M.gguf cargo test --release -p tenta-backend-amd --lib plugin::seat_lifecycle_card_tests -- --ignored --nocapture
// =============================================================================

//! **The model is a hybrid** (`TENTA_QWEN38`, by default the Qwen 3.5 0.8B Q4_K_M) loaded over a
//! **1,024-id range**: the id range is a few bytes of table an id and the recurrent-state pool is
//! the memory (`state_pool_for`), so the pool is smaller than the range and runs dry first. The
//! whole pool of 1,024 seats of 256 positions is cut at the seal, so the 27B is no stand-in: its
//! 17 GiB key/value pool does not fit beside its weights and the seal is refused.

use super::async_card_tests::{load_qwen_file, step, try_load_qwen_file};
use super::executor;
use super::vision_card_tests::{Host, path};
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::SeatAcquireRepr;
use tenta_device::plugin::status::Status;

fn ids() -> u32 {
    std::env::var("TENTA_SEAT_IDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1_024)
}

fn refused(result: Result<(), tenta_device::plugin::PluginRefusal>) -> Status {
    result.expect_err("a refusal").status()
}

/// **Ids, exhaustion, retire and implicit acquire on the card.**
///
/// **Mutation.** Let `retire_seat` skip the held-blocks check: the `BUSY` row fails; let
/// `ensure_seat` skip `make_seat`: the step on an unacquired seat is refused for want of a slot.
#[test]
#[ignore = "opens /dev/kfd and needs a small hybrid Qwen 3.5 file: TENTA_QWEN38, default <test models>/bench/Qwen3.5-0.8B-Q4_K_M.gguf (the 27B cannot hold the pool of 1,024 seats x 256 positions beside its weights); root runs it alone"]
fn seats_are_taken_and_given_back_on_the_card() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    let qwen = path(
        "TENTA_QWEN38",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    let (text, vocabulary, prompts) = load_qwen_file(&mut host, &qwen, ids(), 256);
    let workspace = host.seat(&text, 0);

    // ---- the supply: the id range is the bound, the pool is smaller and costs bytes ----------
    let supply = host.adapter.get_seat_supply(&workspace).expect("a supply");
    println!("supply at the start: {supply:?}");
    assert_eq!(supply.id_bound, u64::from(ids()));
    assert!(
        supply.seat_acquire_bytes > 0,
        "a hybrid seat costs a state page"
    );
    let pages = supply.free_seats;
    assert!(
        pages > 0 && pages < u64::from(ids()),
        "the state pool ({pages} pages) is a figure of memory, not of the id range"
    );

    // ---- the lowest free id, and a retire gives it back -------------------------------------
    let take = |host: &mut Host| host.adapter.acquire_seat(&workspace).expect("an answer");
    let (first, second, third) = (take(&mut host), take(&mut host), take(&mut host));
    assert_eq!((first.seat, second.seat, third.seat), (0, 1, 2));
    assert_eq!(first.exhausted, SeatAcquireRepr::EXHAUSTED_NONE);
    host.adapter
        .retire_seat(&host.seat(&text, 1))
        .expect("an idle seat is given back");
    assert_eq!(
        take(&mut host).seat,
        1,
        "the id given back is the lowest free"
    );

    // ---- a seat nobody acquired, and one given back twice, are INVALID ------------------------
    assert_eq!(
        refused(host.adapter.retire_seat(&host.seat(&text, 900))),
        Status::INVALID
    );
    host.adapter
        .retire_seat(&host.seat(&text, 2))
        .expect("retired");
    assert_eq!(
        refused(host.adapter.retire_seat(&host.seat(&text, 2))),
        Status::INVALID
    );
    assert_eq!(take(&mut host).seat, 2);

    // ---- the first step word acquires implicitly; a retire of a seat that holds positions is BUSY
    let prompt = &prompts[0];
    host.fresh_seat(&text, 5, prompt.len() as u64 + 8);
    let held_before = host
        .adapter
        .get_seat_supply(&workspace)
        .expect("a supply")
        .free_seats;
    host.prompt(&text, 5, prompt, 64, vocabulary)
        .expect("a prompt on a seat nobody acquired");
    let held_after = host
        .adapter
        .get_seat_supply(&workspace)
        .expect("a supply")
        .free_seats;
    assert_eq!(
        held_before - held_after,
        1,
        "the first word took the seat's page"
    );
    assert_eq!(
        refused(host.adapter.retire_seat(&host.seat(&text, 5))),
        Status::BUSY,
        "a seat that holds positions is not given back"
    );
    // the id is acquired: the lowest free id skips it
    assert_eq!(take(&mut host).seat, 3);
    assert_eq!(take(&mut host).seat, 4);
    assert_eq!(take(&mut host).seat, 6);
    host.adapter
        .release_seat(&host.seat(&text, 5))
        .expect("the request ends");
    host.adapter
        .retire_seat(&host.seat(&text, 5))
        .expect("now idle");
    let _ = step; // the step helper is shared with the neighbours' tests

    // ---- exhaustion names the pool and takes nothing ---------------------------------------------
    let mut held: Vec<u32> = vec![0, 1, 2, 3, 4, 6];
    let dry = loop {
        let answer = take(&mut host);
        if answer.exhausted != SeatAcquireRepr::EXHAUSTED_NONE {
            break answer;
        }
        held.push(answer.seat);
        assert!(
            held.len() as u64 <= pages,
            "more seats than pages were given"
        );
    };
    assert_eq!(dry.exhausted, SeatAcquireRepr::EXHAUSTED_STATE_PAGES);
    assert_eq!(dry.seat, SeatAcquireRepr::NO_SEAT);
    // a pool with no free slot leaves no `records-short` record: the slot count is the bound, and
    // no memory the host gives back frees a slot (only a dry record names its bytes)
    let reason = host
        .adapter
        .refusal_reason(host.device)
        .expect("the device's reason");
    assert!(
        !reason.text().unwrap_or("").starts_with("records-short"),
        "a slot-count shortfall wrote {:?}",
        reason.text()
    );
    assert_eq!(held.len() as u64, pages, "every page was handed out once");
    assert_eq!(
        host.adapter
            .get_seat_supply(&workspace)
            .expect("a supply")
            .free_seats,
        0
    );
    // a word on a seat that holds no page is refused BUSY, by name, with nothing taken
    host.fresh_seat(&text, 1_000, prompt.len() as u64 + 8);
    let refusal = host
        .prompt(&text, 1_000, prompt, 64, vocabulary)
        .expect_err("a dry pool refuses the implicit acquire");
    assert_eq!(
        refusal,
        Status::BUSY,
        "BUSY with the pool named, nothing taken"
    );
    // a retire gives one back and the next acquire is that id
    host.adapter
        .retire_seat(&host.seat(&text, 3))
        .expect("retired");
    assert_eq!(take(&mut host).seat, 3);
    for slot in held {
        host.adapter
            .retire_seat(&host.seat(&text, slot))
            .expect("every seat given back");
    }

    // ---- the shared rules of the group, on a workspace nobody holds ---------------------------------
    let predicates = super::capability::declared_predicates().bits();
    let outcome = tenta_device::plugin::conformance::seat_lifecycle_check(
        &mut host.adapter,
        &workspace,
        predicates,
    );
    println!("seat_lifecycle_check: {outcome:?}");
    assert_eq!(
        format!("{outcome:?}"),
        format!(
            "{:?}",
            tenta_device::plugin::conformance::CheckOutcome::Held
        )
    );
    executor::reset();
}

/// **A whole pool the card cannot hold is refused by name and fences nothing** (2026-11-05):
/// Qwen 3.8 27B over a whole pool of 1,024 seats of 256 positions (17 GiB of keys and values beside
/// its weights) is refused `INVALID` at the seal with its reason `MEMORY` and a sentence naming the
/// cache — it answered `DEVICE_LOST`, which fences the device and every model on it — and the small
/// model resident beside it answers its prompt's row bit for bit as before the refusal.
///
/// **Mutation.** Drop the `ENOMEM` arm of `load_refusal`: the seal answers `DEVICE_LOST` and the
/// first assertion fails.
#[test]
#[ignore = "opens /dev/kfd and needs the Qwen 3.5 0.8B (TENTA_QWEN38, default <test models>/bench/Qwen3.5-0.8B-Q4_K_M.gguf) and the 19 GB Qwen 3.8 27B Q4_K_M (TENTA_QWEN38_27B, default <test models>/bench/qwen38-27b-Q4_K_M.gguf) files; card 0 under its lock"]
fn a_whole_pool_the_card_cannot_hold_is_refused_by_name_and_fences_nothing() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    let small = path(
        "TENTA_QWEN38",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    let large = path(
        "TENTA_QWEN38_27B",
        tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf"),
    );
    let (text, vocabulary, prompts) = load_qwen_file(&mut host, &small, 4, 256);
    let row = |host: &mut Host| -> Vec<u32> {
        host.fresh_seat(&text, 0, prompts[0].len() as u64 + 8);
        host.prompt(&text, 0, &prompts[0], 64, vocabulary)
            .expect("the small model's prompt")
            .iter()
            .map(|value| value.to_bits())
            .collect()
    };
    let before = row(&mut host);
    let Err((refusal, detail)) = try_load_qwen_file(&mut host, &large, 1_024, 256) else {
        panic!("a whole pool of 1,024 seats of 256 positions sealed beside the 27B's weights");
    };
    println!("refused: {refusal:?}: {detail}");
    assert_eq!(refusal.status(), Status::INVALID, "{detail}");
    assert!(
        detail.contains("does not fit") && detail.contains("cache"),
        "the reason names the cache that did not fit: {detail}"
    );
    let reason = host
        .adapter
        .refusal_reason(host.device)
        .expect("the device's reason");
    assert_eq!(
        reason.code,
        tenta_device::plugin::repr::RefusalReasonRepr::MEMORY
    );
    assert_eq!(
        row(&mut host),
        before,
        "the resident model answers as before"
    );
    executor::reset();
}
