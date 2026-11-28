// =============================================================================
// File: split_drafter_card_tests.rs
// Description: A DSpine drafter split over the pair's tensor group, detached and attached again through group 22's `attach_drafter`, drafts the tokens of a drafter that never left; the detach keeps every rank in the target's cards and allocates nothing, the drafter's release frees them, and a target released first takes them with it.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib plugin::split_drafter_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **In-process hosting**, through the adapter's admission of every word. The target is the 27B MXFP4
//! file on both cards as an in-process tensor group (`span_tensor`), the drafter the published DSpine
//! drafter converted as the host converts it and lent as the drafter load leaves it
//! ([`super::executor::lend_dspine_for_a_test`]); the split over the group is the attach's own
//! (`LoadedModel::split_dspine_drafter`), as `tenta serve` reaches it. The drafter's words (`attach_drafter`
//! and the drafter's `release_model`) are the executor's own: the adapter admits only models it saw sealed,
//! and this drafter was lent past it; the target's words go through the adapter.

use super::async_card_tests::try_load_qwen_spanning;
use super::error::AmdPluginRefusal;
use super::executor;
use super::vision_card_tests::{Host, Resident, argmax, path};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{
    ModelHandle, RefusalReasonRepr, SeatContextRepr, WorkspaceHandle,
};
use tenta_device::plugin::status::Status;

/// The published DSpine drafter, as the drafter cache holds it.
fn drafter_dir() -> std::path::PathBuf {
    path(
        "TENTA_DSPINE_DIR",
        tenta_test_models::path("drafter-cache/tencent-qwen3.8-27b-dspine-b16"),
    )
}

/// `target`'s context naming no drafter: the detach.
fn nobody(target: &SeatContextRepr) -> SeatContextRepr {
    SeatContextRepr {
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        ..*target
    }
}

/// **The prompt on seat 0 from position zero, then one draft after its greedy token**, the seat released
/// after it so a drafter may attach again: answers the drafted tokens.
fn draft_after_prompt(
    host: &mut Host,
    text: &Resident,
    prompt: &[u32],
    vocabulary: usize,
) -> Vec<u32> {
    let row = host
        .prompt(text, 0, prompt, 2_048, vocabulary)
        .expect("the prompt");
    let last = argmax(&row);
    let seat = host.seat(text, 0);
    let mut proposals = [0_u32; 15];
    let written = host
        .adapter
        .draft(text.executable, &seat, last, &mut proposals)
        .expect("a draft") as usize;
    assert!(written > 0, "the draft proposed nothing");
    host.adapter.release_seat(&seat).expect("the seat released");
    proposals[..written].to_vec()
}

/// **`attach_drafter` of `drafter` (null: the detach) to `target`**, the executor's word.
fn attach(target: &SeatContextRepr, drafter: &SeatContextRepr) -> Result<(), AmdPluginRefusal> {
    executor::backend().attach_drafter(target, drafter)
}

/// **The attach word refuses `drafter` on `target` with `refusal`**, noted on the target's device as the
/// table's word notes it (ABI 42 group 39): the record is the refusal's own, code `OTHER`, its sentence
/// opening with `prefix`.
fn refused_with_its_record(
    host: &Host,
    target: &SeatContextRepr,
    drafter: &SeatContextRepr,
    refusal: &AmdPluginRefusal,
    prefix: &str,
) {
    let mut backend = executor::backend();
    let device = backend.device_of_model(target.model.0.raw);
    let answered = backend.attach_drafter(target, drafter);
    let answered = backend.noted(device, answered);
    assert_eq!(answered.as_ref(), Err(refusal));
    assert_eq!(refusal.status(), Status::INVALID);
    let record = backend.last_refusal_for_a_test(host.device);
    assert_eq!(record.code, RefusalReasonRepr::OTHER);
    let detail = String::from_utf8_lossy(&record.detail[..record.detail_len as usize]);
    assert!(detail.starts_with(prefix), "{detail}");
}

/// The drafter's `release_model`, the executor's word: answered `OK`.
fn release_drafter(host: &mut Host, model: ModelHandle) {
    let context = host.context();
    executor::backend()
        .release_model(model, &context)
        .expect("the drafter released");
}

/// Every card's free bytes now.
fn free(cards: &[(bool, bool, u64)]) -> Vec<u64> {
    cards.iter().map(|(_, _, free)| *free).collect()
}

/// **A split drafter detached and attached again drafts the tokens of one that never left**
/// (TF-P02-104, 2026-11-20): the attach splits the DSpine drafter over the pair (every card drafts with
/// a rank); a draft after a prompt answers some tokens; the detach keeps both ranks on their cards
/// (nothing drafts, and no card's free bytes fall: nothing was allocated, the whole drafter was not
/// made again), a draft is refused; the attach again puts both ranks back where they are, and the same
/// prompt drafts the same tokens. Then, the split detached again, it is refused by name on another target
/// (the 0.8B on the first card), with a group 39 record of its own; a second drafter attached in its place
/// drops it, and the first is then refused as given back; the second's detach and release free both its
/// ranks (every card's free bytes rise past where they stood kept); a third, split and detached, goes with
/// its target released first, and a later attach of it is refused as given back. Every refusal is
/// `INVALID`, code `OTHER`.
///
/// **Mutation caught:** a re-attach that rebuilt the walk tables over another head or dropped the
/// rank's exchange (other tokens or a refused draft), a detach that remade the whole drafter (a card's
/// free bytes fall at the detach), a release that left the ranks kept (no card's bytes rise), a kept split
/// attached to another target, or a drafter whose image went with its target (or with a drafter attached in
/// its place) attached again.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf and the published DSpine drafter"]
fn a_split_drafter_detached_and_attached_again_drafts_what_one_that_never_left_drafts() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_pair();
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let (text, vocabulary, prompts) =
        try_load_qwen_spanning(&mut host, &qwen, 2, 4_096, true, 2_048)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let raw = text.model.0.raw;
    let target = host.seat(&text, 0);
    let drafter = executor::lend_dspine_for_a_test(&target, &drafter_dir(), 2).expect("lent");
    attach(&target, &drafter).expect("the drafter attached");
    let attached = executor::split_drafter_for_a_test(raw).expect("the cards");
    assert!(
        attached.iter().all(|(split, kept, _)| *split && !kept),
        "split over the pair: {attached:?}"
    );
    let never_left: Vec<Vec<u32>> = prompts
        .iter()
        .map(|prompt| draft_after_prompt(&mut host, &text, prompt, vocabulary))
        .collect();
    println!("drafted, never detached: {never_left:?}");
    let attached = executor::split_drafter_for_a_test(raw).expect("the cards");

    attach(&target, &nobody(&target)).expect("the detach");
    let kept = executor::split_drafter_for_a_test(raw).expect("the cards");
    assert!(
        kept.iter().all(|(split, kept, _)| !split && *kept),
        "every rank kept detached: {kept:?}"
    );
    for (card, (before, after)) in free(&attached).iter().zip(free(&kept)).enumerate() {
        assert!(
            after >= *before,
            "card {card}: the detach allocated {} bytes",
            before - after
        );
        println!("card {card}: free attached {before} kept {after}");
    }
    host.prompt(&text, 0, &prompts[0], 2_048, vocabulary)
        .expect("the prompt without a drafter");
    let mut proposals = [0_u32; 15];
    assert!(
        host.adapter
            .draft(text.executable, &target, 0, &mut proposals)
            .is_err(),
        "a target that keeps a detached split drafts nothing"
    );
    host.adapter.release_seat(&target).expect("released");
    // the same detach again changes nothing
    attach(&target, &nobody(&target)).expect("a second detach");
    assert_eq!(
        executor::split_drafter_for_a_test(raw)
            .expect("the cards")
            .iter()
            .map(|(split, kept, _)| (*split, *kept))
            .collect::<Vec<_>>(),
        vec![(false, true); 2]
    );

    attach(&target, &drafter).expect("the drafter attached again");
    let again_cards = executor::split_drafter_for_a_test(raw).expect("the cards");
    assert!(
        again_cards.iter().all(|(split, kept, _)| *split && !kept),
        "attached again where it was: {again_cards:?}"
    );
    let again: Vec<Vec<u32>> = prompts
        .iter()
        .map(|prompt| draft_after_prompt(&mut host, &text, prompt, vocabulary))
        .collect();
    println!("drafted, detached and attached again: {again:?}");
    assert_eq!(again, never_left, "the re-attached split drafts as it did");

    // **another target is refused by name**: the 0.8B on the first card, which the refusal meets before
    // any check of the drafter against that target
    attach(&target, &nobody(&target)).expect("the detach");
    let small = path(
        "TENTA_QWEN_SMALL",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    let (other_text, _, _) = try_load_qwen_spanning(&mut host, &small, 2, 4_096, false, 2_048)
        .unwrap_or_else(|(refusal, detail)| panic!("the 0.8B sealed: {refusal:?}: {detail}"));
    let other = host.seat(&other_text, 0);
    refused_with_its_record(
        &host,
        &other,
        &drafter,
        &AmdPluginRefusal::DrafterSplitStaysWithItsGroup,
        "drafter-split-stays-with-its-group: ",
    );

    // **another drafter attached in its place drops the kept split**, whose image is then given back
    let second = executor::lend_dspine_for_a_test(&target, &drafter_dir(), 2).expect("lent");
    attach(&target, &second).expect("the second drafter attached");
    let replaced = executor::split_drafter_for_a_test(raw).expect("the cards");
    assert!(
        replaced.iter().all(|(split, kept, _)| *split && !kept),
        "the second drafter split, the first's ranks dropped: {replaced:?}"
    );
    refused_with_its_record(
        &host,
        &target,
        &drafter,
        &AmdPluginRefusal::DrafterImageGivenBack,
        "drafter-image-given-back: ",
    );
    release_drafter(&mut host, drafter.model);

    // **the drafter's release frees its kept split**
    attach(&target, &nobody(&target)).expect("the second's detach");
    let kept = executor::split_drafter_for_a_test(raw).expect("the cards");
    release_drafter(&mut host, second.model);
    let released = executor::split_drafter_for_a_test(raw).expect("the cards");
    assert!(
        released.iter().all(|(split, kept, _)| !split && !kept),
        "nothing kept after the drafter's release: {released:?}"
    );
    for (card, (before, after)) in free(&kept).iter().zip(free(&released)).enumerate() {
        println!("card {card}: free kept {before} released {after}");
        assert!(
            after > *before,
            "card {card}: the drafter's release freed nothing"
        );
    }

    // **a target released first takes its kept split with it**: a later attach of the drafter is refused by
    // name, and the drafter's release then answers as a release does
    let third = executor::lend_dspine_for_a_test(&target, &drafter_dir(), 2).expect("lent");
    attach(&target, &third).expect("the third drafter attached");
    attach(&target, &nobody(&target)).expect("its detach");
    assert!(
        executor::split_drafter_for_a_test(raw)
            .expect("the cards")
            .iter()
            .all(|(_, kept, _)| *kept)
    );
    let context = host.context();
    executor::backend()
        .release_model(text.model, &context)
        .expect("the target released");
    refused_with_its_record(
        &host,
        &other,
        &third,
        &AmdPluginRefusal::DrafterImageGivenBack,
        "drafter-image-given-back: ",
    );
    release_drafter(&mut host, third.model);
    let context = host.context();
    executor::backend()
        .release_model(other_text.model, &context)
        .expect("the 0.8B released");
    executor::reset();
}
