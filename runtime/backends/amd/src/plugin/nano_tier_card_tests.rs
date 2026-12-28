// =============================================================================
// File: nano_tier_card_tests.rs
// Description: NemoChonk Nano's cached prefixes in host memory on two R9700s: a prefix that went down and came back answers the cold prompt's bits, whole and in windows, beside a seat that decodes, and an image that is cut, foreign or too large for the pool leaves its seat empty.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::nano_tier_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::executor;
use super::host_tier_card_tests::{
    Beside, Imported, collect_window, enqueue_window, import_windows, read_segments, regions_for,
    share, transfer, unregister, wait_move, write_segments,
};
use super::nano::tests::plan_with;
use super::nano_card_tests::{DRAFTED_FILE, drafted, free_again, load_head, load_with, settled};
use super::vision_card_tests::{Host, Resident, argmax};
use crate::kernels::nemochonk::device_tests::{digest, story};
use std::time::Instant;
use tenta_core_types::encoding_code::{PLAN_INT16, PLAN_Q8_BLOCKS};
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::{
    ModelHandle, ModelLoadContextRepr, PrecisionRoleRepr as Role, SeatContextRepr, TRANSFER_DONE,
    TRANSFER_FAILED, WorkspaceHandle, WorkspacePolicyRepr, precision_role,
};
use tenta_serving::ManifestProducer;
use tenta_serving::producer::{OriginalModelProduction, WeightBridges};

/// The window of a seat.
const WINDOW: u64 = 32_768;
/// The byte budget each card is given: two whole windows with the copies' records, and no third one.
const BUDGET: u64 = 420 << 20;
/// The host's prompt word.
const WORD: usize = 2048;
/// Tokens behind the prefix, and steps behind the prompt.
const REST: usize = 57;
const STEPS: usize = 6;
/// A window of an image that comes in pieces: no block's, plane's or card's edge falls on it.
const PIECE: u64 = (5 << 20) + 3 * 4096;

/// The digest of every row behind a prefix, and what the head drafts behind the first of them.
type Behind = (Vec<String>, Vec<u32>);

/// The rest of the prompt behind `kept` positions a seat holds, then the greedy steps.
fn go_on(host: &mut Host, pair: &Resident, slot: u32, ids: &[u32], kept: usize) -> Behind {
    let vocabulary = tenta_core_types::ModelShape::nemochonk_nano().vocabulary;
    let mut row = host
        .prefill(pair, slot, kept as u64, &ids[kept..], true, vocabulary)
        .expect("the rest of the prompt")
        .expect("its row");
    // what the head reads of the prefix
    let drafts = drafted(host, pair, slot, argmax(&row), 3);
    let mut rows = vec![digest(&row)];
    for at in 0..STEPS {
        let position = (ids.len() + at) as u64;
        row = host
            .step(pair, slot, argmax(&row), position, vocabulary)
            .expect("a step");
        rows.push(digest(&row));
    }
    (rows, drafts)
}

/// Writes the first `kept` tokens of `ids` into an emptied `slot`.
fn write(host: &mut Host, pair: &Resident, slot: u32, ids: &[u32], kept: usize) {
    let vocabulary = tenta_core_types::ModelShape::nemochonk_nano().vocabulary;
    host.fresh_seat(pair, slot, (ids.len() + STEPS) as u64);
    host.prompt(pair, slot, &ids[..kept], WORD, vocabulary)
        .expect("the prefix");
}

/// The image of `handle`, moved into registered regions beside whatever else runs.
fn export(host: &mut Host, pair: &Resident, handle: u64, kept: u64) -> Vec<u8> {
    let given = share(host, pair, 0, handle, kept);
    let size = host
        .adapter
        .export_prefix(&transfer(given, 0, 0), &mut [])
        .expect("the image's length");
    assert!(size > 0, "{kept} positions have no image");
    let (ids, segments) = regions_for(host, pair, size);
    let clock = Instant::now();
    host.adapter
        .enqueue_export_prefix(&transfer(given, 0, size), &segments, 1)
        .unwrap_or_else(|refusal| panic!("{refusal:?}: {}", host.refusal_detail()));
    let dropped = host.adapter.drop_prefix(&share(host, pair, 0, handle, 0));
    assert!(dropped.is_err(), "a handle being copied went");
    let (state, ..) = wait_move(host, pair, 1, size, None);
    assert_eq!(state.state, TRANSFER_DONE, "{state:?}");
    let answer = host
        .adapter
        .collect_transfer(&host.seat(pair, 0), 1)
        .expect("the export");
    assert_eq!((answer.landed, answer.image_bytes), (1, size));
    eprintln!(
        "diagnostic: {kept} positions out, {size} bytes in {:.1} ms",
        clock.elapsed().as_secs_f64() * 1e3
    );
    let image = read_segments(host, pair, &segments);
    unregister(host, pair, &ids);
    image
}

/// `image` into the emptied seat `slot` as one move, cancelled right behind its ask where `cut`: the positions it landed
/// with, zero for none.
fn import(
    host: &mut Host,
    pair: &Resident,
    (slot, positions): (u32, u64),
    image: &[u8],
    cut: bool,
    beside: Option<(&mut Beside, usize)>,
) -> u64 {
    let seat = host.seat(pair, slot);
    host.adapter.truncate_seat(&seat, 0).expect("an empty seat");
    let into = share(host, pair, slot, 77, positions);
    let size = image.len() as u64;
    let (ids, segments) = regions_for(host, pair, size);
    write_segments(host, pair, &segments, image);
    let clock = Instant::now();
    let asked = host
        .adapter
        .enqueue_import_prefix(&transfer(into, 0, size), &segments, 2);
    if let Err(refusal) = asked {
        eprintln!(
            "diagnostic: an import refused: {refusal:?}: {}",
            host.refusal_detail()
        );
        unregister(host, pair, &ids);
        return 0;
    }
    if cut {
        host.adapter
            .cancel_transfer(&host.seat(pair, 0), 2)
            .expect("a cancel");
    }
    let (state, ..) = wait_move(host, pair, 2, size, beside);
    let answer = host
        .adapter
        .collect_transfer(&host.seat(pair, 0), 2)
        .expect("the import");
    if answer.landed == 1 {
        assert_eq!(state.state, TRANSFER_DONE);
        eprintln!(
            "diagnostic: {positions} positions in, {size} bytes in {:.1} ms",
            clock.elapsed().as_secs_f64() * 1e3
        );
    } else {
        assert_eq!((state.state, answer.positions), (TRANSFER_FAILED, 0));
        if !cut {
            eprintln!("diagnostic: an import missed: {}", host.refusal_detail());
        }
    }
    unregister(host, pair, &ids);
    answer.positions
}

/// **A prefix that went to host memory and came back answers as the cold prompt does, bit for bit**: one block of positions,
/// a length behind a wide pass, 8K and 30K; attached on the cards, brought back whole beside a seat that decodes, and brought
/// back in windows. The seat it came back into gives the same image again. An image cut on its way, one of another length, one
/// of another number of cards and one the pool has no room for leave the seat empty, and the seat then takes the cold prompt.
///
/// **Mutations.** Leave the page of the recurrence, the heads' split or the last block out of `rank_pieces`: a row's digest
/// differs. Lay the image over all the blocks its seat was promised before: the page lands beside its record. Land the
/// positions of a cut image: the seat is not empty.
#[test]
#[ignore = "opens /dev/kfd on both R9700s and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_prefix_back_from_host_memory_answers_as_the_cold_prompt() {
    let path = std::path::Path::new(tenta_test_models::path(DRAFTED_FILE));
    assert!(path.exists(), "{} is not on this machine", path.display());
    let _lock = executor::plugin_lock();
    executor::reset();
    let schema = ManifestProducer::decoder_binding_schema().expect("the schema");
    let mut original = OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Declared,
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::AMD_REALIZATION_ID,
            WeightBridges::NONE,
        ),
    );
    assert!(
        ManifestProducer::admit_and_produce(&mut original, path, &schema),
        "{:?}",
        original.refusal().map(|cause| cause.to_string())
    );
    let before = settled();
    let mut host = Host::open_pair();
    let required = |id: u32, encoding: u32, first: u64| {
        Role::request(id, Role::REQUIRED, encoding, [first, 0, 0, 0])
    };
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, BUDGET));
    let mut plan = plan_with(&[
        required(precision_role::POOL_ACCOUNTING, Role::NATIVE, 1),
        required(precision_role::PROMPT_ACTIVATION, PLAN_Q8_BLOCKS, 0),
        required(precision_role::DECODE_ACTIVATION, PLAN_INT16, 0),
        required(precision_role::VERIFY_LANES, Role::NATIVE, 8),
        required(precision_role::MOVE_POOL, Role::NATIVE, 1 << 30),
    ]);
    plan.sort_by_key(|entry| entry.role);
    host.plan = Some(plan);
    let pair = load_with(&mut host, &original, (true, false), WINDOW)
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let vocabulary = tenta_core_types::ModelShape::nemochonk_nano().vocabulary;
    let workspace = host.seat(&pair, 0);
    host.adapter
        .set_snapshot_budget(&workspace, 1 << 30)
        .expect("a budget for the pages");
    let head = load_head(&mut host, WINDOW);
    host.adapter
        .attach_drafter(&workspace, &head)
        .unwrap_or_else(|refusal| panic!("{refusal:?}: {}", host.refusal_detail()));

    let nobody = SeatContextRepr {
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        ..workspace
    };

    let writer = story(300);
    let alone = Beside::new(2, writer.clone(), 40).alone(&mut host, &pair, vocabulary);
    let mut longest = (Vec::new(), 0_usize, Vec::new(), Behind::default());
    for (at, kept) in [32_usize, 4_128, 8_192, 29_984].into_iter().enumerate() {
        let ids = story(kept + REST);
        let handle = 100 + at as u64;
        write(&mut host, &pair, 0, &ids, kept);
        let (cold, _) = go_on(&mut host, &pair, 0, &ids, kept);
        write(&mut host, &pair, 0, &ids, kept);
        let given = share(&host, &pair, 0, handle, kept as u64);
        assert_eq!(host.adapter.publish_prefix(&given).expect("a handle"), 1);
        host.fresh_seat(&pair, 1, (ids.len() + STEPS) as u64);
        let taken = share(&host, &pair, 1, handle, kept as u64);
        let attached = host.adapter.attach_prefix(&taken).expect("the handle");
        assert_eq!(attached, kept as u64);
        // (the head stores the first row behind a prefix beside zeros, so a cold prompt may be drafted for otherwise)
        let on_cards = go_on(&mut host, &pair, 1, &ids, kept);
        assert_eq!(on_cards.0, cold, "on the cards");
        assert!(!on_cards.1.is_empty(), "no draft to compare");

        let image = export(&mut host, &pair, handle, kept as u64);
        host.adapter
            .drop_prefix(&share(&host, &pair, 0, handle, 0))
            .expect("the handle goes");
        for slot in [0, 1] {
            let seat = host.seat(&pair, slot);
            host.adapter.truncate_seat(&seat, 0).expect("emptied");
        }

        // cut right behind its ask, then of another length and of another number of cards: the seat stays empty
        let place = (1, kept as u64);
        assert_eq!(import(&mut host, &pair, place, &image, true, None), 0);
        let other = (1, kept as u64 + 32);
        assert_eq!(import(&mut host, &pair, other, &image, false, None), 0);
        let short = &image[..image.len() - 4096];
        assert_eq!(import(&mut host, &pair, place, short, false, None), 0);
        write(&mut host, &pair, 1, &ids, kept);
        assert_eq!(
            go_on(&mut host, &pair, 1, &ids, kept).0,
            cold,
            "the cold prompt behind the images that did not land"
        );

        // whole, beside a seat that writes and decodes
        let mut beside = Beside::new(2, writer.clone(), 40);
        let landed = import(
            &mut host,
            &pair,
            place,
            &image,
            false,
            Some((&mut beside, vocabulary)),
        );
        assert_eq!(landed, kept as u64);
        assert!(beside.rows == alone, "the seat beside the move");
        let seat = host.seat(&pair, 1);
        let promise = host.adapter.reserve_seat(&seat, (ids.len() + STEPS) as u64);
        assert_eq!(promise.expect("a promise").granted, 1);
        // the seat it came back into publishes the same image
        let again = share(&host, &pair, 1, handle, kept as u64);
        assert_eq!(host.adapter.publish_prefix(&again).expect("a handle"), 1);
        let second = export(&mut host, &pair, handle, kept as u64);
        host.adapter
            .drop_prefix(&share(&host, &pair, 0, handle, 0))
            .expect("the handle goes");
        let apart = image.iter().zip(&second).enumerate();
        let apart: Vec<usize> = apart
            .filter(|(_, (first, second))| first != second)
            .map(|(at, _)| at)
            .collect();
        assert!(
            apart.is_empty() && image.len() == second.len(),
            "another image of the same prefix: {} of {} bytes differ, from {:?} to {:?}",
            apart.len(),
            image.len(),
            apart.first(),
            apart.last()
        );
        assert_eq!(
            go_on(&mut host, &pair, 1, &ids, kept),
            on_cards,
            "brought back"
        );

        // in windows
        host.adapter.truncate_seat(&seat, 0).expect("emptied");
        let into = Imported::Prefix(share(&host, &pair, 1, handle, kept as u64));
        if kept == 4_128 {
            // between two windows no move is in flight, and still nothing may change what the image is laid out over
            let size = image.len() as u64;
            let mut regions = Vec::new();
            let first = enqueue_window(&mut host, &pair, into, &image, (0, PIECE), 300)
                .expect("the first window");
            assert_eq!(
                collect_window(&mut host, &pair, first, &mut regions).landed,
                1
            );
            assert!(
                host.adapter.reserve_seat(&seat, 0).is_err(),
                "a promise ended under an open image"
            );
            for drafter in [&head, &nobody] {
                assert!(
                    host.adapter.attach_drafter(&workspace, drafter).is_err(),
                    "the draft head changed under an open image"
                );
            }
            let rest = enqueue_window(&mut host, &pair, into, &image, (PIECE, size - PIECE), 301)
                .expect("the rest of the image");
            let landed = collect_window(&mut host, &pair, rest, &mut regions);
            assert_eq!((landed.landed, landed.positions), (1, kept as u64));
            unregister(&mut host, &pair, &regions);
            let promise = host.adapter.reserve_seat(&seat, (ids.len() + STEPS) as u64);
            assert_eq!(promise.expect("a promise").granted, 1);
            let behind = go_on(&mut host, &pair, 1, &ids, kept);
            assert_eq!(behind, on_cards, "brought back across the refused words");
            host.adapter.truncate_seat(&seat, 0).expect("emptied");

            // its client leaves between two windows: the cut ends the chain, then the promise ends, and the seat takes a prompt
            let first = enqueue_window(&mut host, &pair, into, &image, (0, PIECE), 302)
                .expect("the first window");
            let mut regions = Vec::new();
            assert_eq!(
                collect_window(&mut host, &pair, first, &mut regions).landed,
                1
            );
            host.adapter
                .truncate_seat(&seat, 0)
                .expect("the chain ends");
            unregister(&mut host, &pair, &regions);
            host.adapter
                .reserve_seat(&seat, 0)
                .expect("the promise ends behind the chain");
            write(&mut host, &pair, 1, &ids, kept);
            assert_eq!(
                go_on(&mut host, &pair, 1, &ids, kept).0,
                cold,
                "the cold prompt behind a chain that ended"
            );
            host.adapter.truncate_seat(&seat, 0).expect("emptied");
        }
        let (last, windows) = import_windows(&mut host, &pair, into, &image, (0, PIECE), 200);
        assert_eq!((last.landed, last.positions), (1, kept as u64));
        let promise = host.adapter.reserve_seat(&seat, (ids.len() + STEPS) as u64);
        assert_eq!(promise.expect("a promise").granted, 1);
        assert_eq!(
            go_on(&mut host, &pair, 1, &ids, kept),
            on_cards,
            "brought back in {windows} windows"
        );
        longest = (ids, kept, image, on_cards);
    }

    // No room: two seats are promised their windows, and a prefix of nearly a window finds none.
    let (ids, kept, image, on_cards) = longest;
    let back = host.seat(&pair, 1);
    host.adapter.release_seat(&back).expect("a seat goes");
    for slot in [0, 2] {
        host.fresh_seat(&pair, slot, WINDOW);
    }
    let place = (1, kept as u64);
    assert_eq!(
        import(&mut host, &pair, place, &image, false, None),
        0,
        "the pool had room for them all: the budget shows nothing"
    );
    for slot in [0, 2] {
        let seat = host.seat(&pair, slot);
        host.adapter.release_seat(&seat).expect("a seat goes");
    }
    assert_eq!(
        import(&mut host, &pair, place, &image, false, None),
        kept as u64
    );
    let seat = host.seat(&pair, 1);
    let promise = host.adapter.reserve_seat(&seat, (ids.len() + STEPS) as u64);
    assert_eq!(promise.expect("a promise").granted, 1);
    assert_eq!(
        go_on(&mut host, &pair, 1, &ids, kept),
        on_cards,
        "once there was room"
    );

    host.adapter
        .attach_drafter(&workspace, &nobody)
        .expect("the head is taken away");
    let context = ModelLoadContextRepr {
        device_incarnation: head.device_incarnation,
        ..host.context()
    };
    host.adapter
        .release_workspace(head.workspace, &context)
        .and_then(|()| host.adapter.release_model(head.model, &context))
        .expect("the head goes");
    let context = host.context();
    host.adapter
        .unload_region(pair.executable)
        .expect("the executable goes");
    host.adapter
        .release_workspace(pair.workspace, &context)
        .and_then(|()| host.adapter.release_model(pair.model, &context))
        .expect("the workspace and the model go");
    for (now, before) in free_again(&before).into_iter().zip(before) {
        assert!(
            now + (64 << 20) >= before,
            "{now} of {before} bytes are back"
        );
    }
}
