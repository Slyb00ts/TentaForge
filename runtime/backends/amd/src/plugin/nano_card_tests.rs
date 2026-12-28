// =============================================================================
// File: nano_card_tests.rs
// Description: NemoChonk Nano on two R9700s through the plugin's own words: refused starts that take nothing, one load, prompts and steps held to the engine's answers, drafts of its prediction head held to plain steps, and the cards given back.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::nano_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::executor;
use super::host_tier_card_tests::share;
use super::nano::tests::plan_with;
use super::vision_card_tests::{Host, Resident, argmax};
use crate::kernels::nemochonk::device_tests::{ANSWERS, SEAT, digest, story};
use std::time::Instant;
use tenta_core_types::encoding_code::{PLAN_INT16, PLAN_Q8_BLOCKS};
use tenta_device::plugin::conformance::a_count_changes_no_promise;
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::{
    ArtifactRepr, BatchedStepRepr, CommitVerifiedRepr, ContentHashRepr, KvBlockBytesRepr,
    ModelHandle, ModelLoadContextRepr, ModelShapeRepr, MutSliceRepr, PrecisionRoleRepr as Role,
    PrefixContextRepr, SeatContextRepr, SliceRepr, SnapshotStoreRepr, StreamingWindowRepr,
    TensorCompositionRepr, TensorPlacementQueryRepr, TensorPlacementRepr, VerifyRunInput,
    WorkingSetRepr, WorkspaceHandle, WorkspacePolicyRepr, admit_tensor_placement, precision_role,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::COMPONENT_WEIGHTS;
use tenta_serving::dflash::{CATALOGUE, SERVING_NEMOCHONK_MTP, drafter_by_id};
use tenta_serving::mtp::NanoMtpImage;
use tenta_serving::producer::{OriginalModelProduction, WeightBridges};
use tenta_serving::{ManifestProducer, ServingRefusal};

const FILE: &str = "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf";
/// The file whose published prediction head the drafts are of, and the directory of both.
pub(super) const DRAFTED_FILE: &str = "whole/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf";
const DRAFTED_DIRECTORY: &str = "whole";
/// The host's prompt word, which is no multiple of the engine's own block.
const WORD: usize = 192;
/// The byte budget each card is given for the seats.
const BUDGET: u64 = 1 << 30;
/// The seats of the workspace.
const SEATS: usize = 3;

type SealRefused = super::async_card_tests::SealRefused;

/// Loads the file as the host does, over the pair or on one card. `first_only` stops behind the first weights chunk,
/// where a refused start has already been refused.
fn load(
    host: &mut Host,
    original: &OriginalModelProduction,
    pair: bool,
    first_only: bool,
) -> Result<Resident, SealRefused> {
    load_with(host, original, (pair, first_only), SEAT as u64)
}

/// [`load`] for seats of a window of `window` positions.
pub(super) fn load_with(
    host: &mut Host,
    original: &OriginalModelProduction,
    (pair, first_only): (bool, bool),
    window: u64,
) -> Result<Resident, SealRefused> {
    let model = original.model().expect("the admitted model");
    let produced = original.produced().expect("its manifest");
    let snapshot = super::tests::snapshot_repr(&model.nano_target_snapshot().expect("a snapshot"));
    host.try_load_spanning(
        produced.manifest(),
        &snapshot,
        window,
        snapshot.shape.vocabulary * 4,
        SEATS as u32,
        WORD as u64,
        pair,
        |write| {
            let mut past = false;
            let sent = produced.upload(model, |part| {
                if past {
                    return Err(ServingRefusal::ModelAdmissionRefused {
                        subject: "the test",
                        reason: "one weights chunk is enough".to_owned(),
                    });
                }
                past = first_only && part.component == COMPONENT_WEIGHTS;
                write(part.component, part.offset, part.bytes, part.hash)
            });
            if first_only { Ok(()) } else { sent.map(drop) }
        },
    )
}

/// What a host is told of the pair before a load: each card's own working set, and what every rank holds. It is asked
/// through the tables, since the adapter still refuses the shape before it reaches a backend.
fn placements(
    host: &Host,
    original: &OriginalModelProduction,
    plan: &[Role],
) -> (
    KvBlockBytesRepr,
    [WorkingSetRepr; 2],
    Vec<TensorPlacementRepr>,
) {
    let produced = original.produced().expect("its manifest");
    let shape = ModelShapeRepr::nemochonk_nano();
    let address = |hash: &tenta_core_types::ContentHash| ContentHashRepr::of(hash).expect("a hash");
    let encoded = produced.manifest().encode().expect("encoded");
    let content = produced.manifest().content_address().expect("an address");
    let manifest = ArtifactRepr::of(address(&content), &encoded);
    let named = produced.metadata_address().expect("the metadata's address");
    let metadata = ArtifactRepr::of(address(&named), produced.metadata());
    let window = SEAT as u64;
    let plan = SliceRepr {
        ptr: plan.as_ptr(),
        len: plan.len(),
    };

    let fp8 = KvBlockBytesRepr::ENCODING_FP8_E4M3;
    let blocks = super::tables::placement_capabilities_table().get_kv_block_bytes;
    let working = super::tables::compute_precision_table().plan_working_set_bytes;
    let streaming = super::tables::weight_streaming_table().streaming_window_bytes;
    let ranks = super::tables::tensor_span_table().get_tensor_placement;
    let mut block = KvBlockBytesRepr::UNWRITTEN;
    let cards = [host.device, host.peer.expect("a pair")].map(|device| {
        let status = blocks.expect("a word")(device, &shape, fp8, fp8, &mut block);
        assert_eq!(status, Status::OK);
        let mut answer = WorkingSetRepr::UNWRITTEN;
        let status = working.expect("a word")(
            device,
            &shape,
            &manifest,
            &metadata,
            SEATS as u64,
            window,
            plan,
            &mut answer,
        );
        assert_eq!(status, Status::OK);
        answer.admit().expect("a working set");
        // The status a host reads as no disk tier.
        let mut none = StreamingWindowRepr::UNWRITTEN;
        let status = streaming.expect("a word")(device, &shape, &manifest, 2, &mut none);
        assert_eq!(status, Status::INVALID);
        answer
    });
    block.admit(fp8, fp8, shape.layers).expect("a block");
    let ask = |ranks_asked: u32| {
        let query = TensorPlacementQueryRepr::new(ranks_asked, (fp8, fp8), SEATS as u64, window, 0);
        let mut answer = vec![TensorPlacementRepr::UNWRITTEN; ranks_asked as usize];
        let mut written = 0;
        let out = MutSliceRepr {
            ptr: answer.as_mut_ptr(),
            len: answer.len(),
        };
        let status = ranks.expect("a word")(
            host.device,
            &shape,
            &manifest,
            &metadata,
            &query,
            plan,
            out,
            &mut written,
        );
        (status, query, answer)
    };
    assert_eq!(ask(3).0, Status::INVALID);
    let (status, query, answer) = ask(2);
    assert_eq!(status, Status::OK);
    admit_tensor_placement(&query, shape.kv_heads, &answer).expect("the pair's placement");
    (block, cards, answer)
}

/// One step of several seats, as `(slot, token, position)`.
fn round(
    host: &mut Host,
    pair: &Resident,
    rows: &[(u32, u32, u64)],
    vocabulary: usize,
) -> Result<Vec<Vec<f32>>, Status> {
    let seat = host.seat(pair, 0);
    let steps = rows.iter().map(|&(slot, token, position)| BatchedStepRepr {
        struct_size: size_of::<BatchedStepRepr>(),
        slot,
        token,
        position,
    });
    let steps = steps.collect::<Vec<_>>();
    let mut answers = vec![vec![0.0_f32; vocabulary]; rows.len()];
    let mut into = answers
        .iter_mut()
        .map(Vec::as_mut_slice)
        .collect::<Vec<_>>();
    let mut presence = vec![0_u8; rows.len()];
    host.adapter
        .step_rows(pair.executable, &seat, &steps, &mut into, &mut presence)
        .map_err(|refusal| refusal.status())?;
    Ok(answers)
}

/// Waits until KFD counts as many free bytes on both cards as `before`, five seconds at most, and answers its last count.
/// The kernel takes a released buffer off the count at once and its pin, where the other card reached it, only when the
/// buffer is gone.
pub(super) fn free_again(before: &[u64]) -> Vec<u64> {
    let clock = Instant::now();
    loop {
        let now = free();
        if now == before || clock.elapsed().as_secs() >= 5 {
            eprintln!("diagnostic: free again after {:?}", clock.elapsed());
            return now;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

/// What KFD counts as free once an earlier process has given back all it held: two counts a second apart that agree, or the
/// last one of ten.
pub(super) fn settled() -> Vec<u64> {
    let mut before = free();
    for _ in 0..10 {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let now = free();
        if now == before {
            break;
        }
        before = now;
    }
    before
}

/// The bytes of both cards that KFD counts as free.
fn free() -> Vec<u64> {
    crate::discovery::Device::present()
        .into_iter()
        .map(|device| {
            let card = crate::submit::NativeContext::open(device).expect("a card");
            let drained = card.retention().retire_parked();
            let memory = card.device_memory().expect("its memory");
            eprintln!(
                "diagnostic: card {}: {drained:?}, {memory:?}",
                card.gpu_id()
            );
            memory.kfd_available
        })
        .collect()
}

/// A start the pair does not serve is refused by name and takes nothing of either card. A served one answers prompts and
/// steps with the engine's own bits, refuses what its seat cannot take with the seat as it was, and gives the cards back.
#[test]
#[ignore = "opens /dev/kfd on both R9700s and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn the_pair_answers_through_the_plugins_words() {
    let path = std::path::Path::new(tenta_test_models::path(FILE));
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
    let mut host = Host::open_pair();
    let budget = Role::request(
        precision_role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    );
    let before = settled();

    // A host that asks what the pair would hold takes nothing for it.
    let (block, cards, ranks) = placements(&host, &original, &plan_with(&[budget]));
    eprintln!("diagnostic: {block:?}\ndiagnostic: {cards:?}\ndiagnostic: {ranks:?}");

    // Starts that are refused.
    host.plan = Some(plan_with(&[]));
    let refused = |answer: Result<Resident, SealRefused>, named: &str| {
        let Err((_, detail)) = answer else {
            panic!("a start that has to be refused: {named}");
        };
        assert!(detail.contains(named), "{named}: {detail}");
        assert_eq!(
            free_again(&before),
            before,
            "{named}: a refused start holds memory"
        );
    };
    refused(load(&mut host, &original, false, true), "one card");
    host.plan = None;
    refused(load(&mut host, &original, true, true), "FP8 E4M3");
    host.plan = Some(plan_with(&[budget]));
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, 4 << 20));
    refused(load(&mut host, &original, true, true), "byte budget");
    // A start that ends before its last weights gives back what it took. The adapter opens no other load on a device
    // whose seal was refused, so the served start has a host of its own.
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, BUDGET));
    refused(load(&mut host, &original, true, true), "never written");
    drop(host);
    executor::reset();

    // The served start.
    let mut host = Host::open_pair();
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, BUDGET));
    host.plan = Some(plan_with(&[budget]));
    let clock = Instant::now();
    let pair = load(&mut host, &original, true, false)
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    eprintln!(
        "diagnostic: loaded in {:.1} s",
        clock.elapsed().as_secs_f64()
    );
    let seat = host.seat(&pair, 0);
    let ledger = host.adapter.get_placement_ledger(&seat).expect("a ledger");
    eprintln!("diagnostic: {ledger:?}");
    assert_eq!(ledger.weights_on_card, ledger.weights);
    assert_eq!((ledger.weights_in_host, ledger.cache_in_host), (0, 0));
    assert!(ledger.cache > 0 && ledger.cache_on_card == ledger.cache);
    // The sealed pair holds what it was priced at. The host is told the busier card's working set for both. That is the
    // first one, which has the streams of a block.
    let weights = ranks.iter().map(|rank| rank.weight_bytes).sum::<u64>();
    assert_eq!(ledger.weights, weights);
    for (stage, rank) in ranks.iter().enumerate() {
        let local = host
            .adapter
            .get_stage_ledger(&seat, stage as u32)
            .expect("a rank ledger");
        assert_eq!(local.weights, rank.weight_bytes);
        assert_eq!(local.weights_on_card, local.weights);
        let (priced, slack) = (cards[stage].bytes, [16 << 20, 32 << 20][stage]);
        eprintln!("diagnostic: card {stage}: {} of {priced}", local.working);
        assert!(
            (local.working..local.working + slack).contains(&priced),
            "{priced} for {} on card {stage}",
            local.working
        );
    }
    assert!(host.adapter.get_stage_ledger(&seat, 2).is_err());
    // What stands with no promise is the copies' records and the one of zeros. A promise adds a seat's own, and blocks.
    let standing = ledger.cache;
    assert!(standing <= 2 * BUDGET, "{standing} over the budget");
    // The adapter admitted the composition, and a host holds its grid to the one the placement answered.
    let composition = host.adapter.get_tensor_composition(&seat);
    let composition = composition.expect("a composition");
    assert_eq!(composition, TensorCompositionRepr::NANO_HOST_PAIR);
    for rank in &ranks {
        assert_eq!(
            (
                composition.layout,
                composition.key_groups,
                composition.slices
            ),
            (rank.layout, rank.key_groups, rank.slices)
        );
    }

    let vocabulary = tenta_core_types::ModelShape::nemochonk_nano().vocabulary;
    let window = SEAT as u64;
    // Check 76 on the loaded pair: the window beside the workspace's other seats, and beside a whole crowd.
    for waiting in [SEATS as u32 - 1, SeatContextRepr::MOST_WAITING] {
        let judged = a_count_changes_no_promise(&mut host.adapter, &seat, window, waiting);
        eprintln!("diagnostic: a promise beside {waiting} requests: {judged:?}");
        assert!(judged.is_ok(), "{judged:?}");
    }
    // A host promises the window and a prompt's padding beside it when it warms the pool.
    let promise = host.adapter.reserve_seat(&seat, window + 256);
    assert_eq!(promise.expect("the window is promised").granted, 1);
    let ledger = host.adapter.get_placement_ledger(&seat).expect("a ledger");
    let blocks = SEAT as u64 / block.block_positions * block.cache_layers;
    let cache = ranks.iter().map(|rank| rank.cache_bytes_per_block * blocks);
    let least = cache.sum::<u64>();
    assert!(
        (standing + least..=2 * BUDGET).contains(&ledger.cache),
        "{} behind a promise, {standing} before it",
        ledger.cache
    );
    for (length, known) in ANSWERS {
        let ids = story(length);
        for word in [WORD, SEAT] {
            host.fresh_seat(&pair, 0, window);
            let clock = Instant::now();
            let row = host.prompt(&pair, 0, &ids, word, vocabulary);
            let rate = length as f64 / clock.elapsed().as_secs_f64();
            let row = row.unwrap_or_else(|status| {
                panic!("{length} in {word}: {status:?}: {}", host.refusal_detail())
            });
            assert_eq!(digest(&row), known, "{length} in {word}");
            eprintln!("diagnostic: {length} tokens in words of {word}: {rate:.1} tokens a second");
        }
    }

    // Steps behind a prompt give the bits of the longer prompt, and a refused word leaves the seat where it stood.
    let ids = story(256);
    let prompted = |host: &mut Host, length: usize| {
        host.fresh_seat(&pair, 0, window);
        host.prompt(&pair, 0, &ids[..length], WORD, vocabulary)
            .expect("a prompt")
    };
    let whole = prompted(&mut host, ids.len());
    prompted(&mut host, ids.len() - 24);
    let clock = Instant::now();
    let mut row = Vec::new();
    for (at, &id) in ids.iter().enumerate().skip(ids.len() - 24) {
        let here = at as u64;
        for (token, position) in [(id, here + 1), (vocabulary as u32, here)] {
            let refused = host.step(&pair, 0, token, position, vocabulary);
            assert_eq!(refused.unwrap_err(), Status::INVALID);
        }
        row = host.step(&pair, 0, id, here, vocabulary).expect("a step");
    }
    let rate = 24. / clock.elapsed().as_secs_f64();
    eprintln!("diagnostic: 24 steps through the adapter: {rate:.1} tokens a second");
    assert_eq!(digest(&row), digest(&whole));
    assert!(host.adapter.truncate_seat(&seat, 7).is_err());
    let next = ids.len() as u64;
    host.step(&pair, 0, ids[0], next, vocabulary)
        .expect("the seat goes on");

    // A round of the first and the last seat gives each the bits it gets alone. A round with one row that no seat can take
    // is refused with no seat moved.
    let last = SEATS as u32 - 1;
    let lengths = [250, 131];
    let write = |host: &mut Host| {
        for (slot, length) in [0, last].into_iter().zip(lengths) {
            host.fresh_seat(&pair, slot, window);
            host.prompt(&pair, slot, &ids[..length], WORD, vocabulary)
                .expect("a prompt");
        }
    };
    let rows = |at: usize| {
        let row = |slot: u32, length: usize| (slot, ids[length + at], (length + at) as u64);
        [row(last, lengths[1]), row(0, lengths[0])]
    };
    write(&mut host);
    let alone = (0..4)
        .map(|at| {
            rows(at).map(|(slot, token, position)| {
                let row = host.step(&pair, slot, token, position, vocabulary);
                digest(&row.expect("a step alone"))
            })
        })
        .collect::<Vec<_>>();
    write(&mut host);
    for (at, alone) in alone.iter().enumerate() {
        let [one, mut other] = rows(at);
        other.2 += 1;
        let refused = round(&mut host, &pair, &[one, other], vocabulary);
        assert_eq!(refused.unwrap_err(), Status::INVALID);
        let answer = round(&mut host, &pair, &rows(at), vocabulary).expect("a round");
        assert_eq!(
            answer.iter().map(|row| digest(row)).collect::<Vec<_>>(),
            alone
        );
    }

    // A handle holds what a seat has read, and another seat goes on from it with the bits of the whole prompt. With no
    // budget for its page a publication is a miss.
    let kept = 192;
    host.fresh_seat(&pair, 0, window);
    host.prompt(&pair, 0, &ids[..kept], WORD, vocabulary)
        .expect("the prefix");
    let handle = |host: &Host, slot: u32| share(host, &pair, slot, 11, kept as u64);
    let given = handle(&host, 0);
    assert_eq!(host.adapter.publish_prefix(&given).expect("a miss"), 0);
    host.adapter
        .set_snapshot_budget(&seat, 1 << 30)
        .expect("a budget for the pages");
    let store = host.adapter.get_snapshot_store(&seat).expect("a store");
    eprintln!("diagnostic: {store:?}");
    let flags =
        SnapshotStoreRepr::FLAG_STANDING_CUT_EXACT | SnapshotStoreRepr::FLAG_IN_PASS_SNAPSHOTS;
    assert_eq!(
        (store.grid_positions, store.flags, store.held),
        (32, flags, 0)
    );
    // the exact products keep no state inside a pass
    let inside = share(&host, &pair, 0, 12, kept as u64 - 32);
    assert_eq!(host.adapter.publish_prefix(&inside).expect("a miss"), 0);
    assert_eq!(host.adapter.publish_prefix(&given).expect("a handle"), 1);
    for slot in [last, 0] {
        host.fresh_seat(&pair, slot, window);
        let taken = handle(&host, slot);
        let attached = host.adapter.attach_prefix(&taken).expect("the handle");
        assert_eq!(attached, kept as u64);
        let mut answers = Vec::new();
        for (at, &id) in ids.iter().enumerate().skip(kept) {
            answers = host
                .step(&pair, slot, id, at as u64, vocabulary)
                .expect("a step behind the handle");
        }
        assert_eq!(digest(&answers), digest(&whole), "slot {slot}");
    }
    let dropped = tenta_device::plugin::repr::PrefixShareRepr {
        positions: 0,
        ..given
    };
    assert_eq!(host.adapter.drop_prefix(&dropped).expect("a drop"), 1);
    assert_eq!(
        host.adapter
            .get_snapshot_store(&seat)
            .expect("a store")
            .held,
        0
    );

    host.adapter
        .unload_region(pair.executable)
        .expect("the executable goes");
    let context = host.context();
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

/// Loads the published prediction head on the pair's last card, as the host does behind its target.
pub(super) fn load_head(host: &mut Host, window: u64) -> SeatContextRepr {
    let entry = drafter_by_id(CATALOGUE, SERVING_NEMOCHONK_MTP).expect("the catalogue's entry");
    let directory = std::path::Path::new(tenta_test_models::path(DRAFTED_DIRECTORY));
    let image = NanoMtpImage::load_pinned(entry, directory).expect("the published head");
    let own = image.load(window).expect("its load");
    let device = host.peer.expect("a pair");
    let context = ModelLoadContextRepr {
        device_incarnation: device.generation(),
        ..host.context()
    };
    let policy = WorkspacePolicyRepr {
        struct_size: size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_ONE_BUDGET,
        pool_reserved: 0,
        pool_value: BUDGET,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_WHOLE,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: SEATS as u32,
        seats_reserved: 0,
        selected_context: window,
        prefill_chunk_tokens: 16,
    };
    let mut reply = None;
    let begun = host.adapter.begin_model_load(
        device,
        &context,
        &own.manifest,
        own.hash,
        &own.snapshot,
        &policy,
        &mut reply,
    );
    let begun = begun.expect("the head's load begins");
    for part in own.chunks(&image.bytes).expect("its writes") {
        host.adapter
            .write_model_chunk(
                begun.load,
                &context,
                part.component,
                part.offset,
                part.bytes,
                part.hash,
            )
            .expect("a write of the head");
    }
    let sealed = host
        .adapter
        .seal_model(begun.load, begun.workspace, &context);
    let model = sealed.unwrap_or_else(|refusal| panic!("{refusal:?}: {}", host.refusal_detail()));
    SeatContextRepr {
        struct_size: size_of::<SeatContextRepr>(),
        security: context.security,
        device_incarnation: device.generation(),
        model,
        workspace: begun.workspace,
        slot: 0,
        waiting: 0,
    }
}

/// Up to `depth` tokens the head proposes for a seat behind `token`.
pub(super) fn drafted(
    host: &mut Host,
    pair: &Resident,
    slot: u32,
    token: u32,
    depth: usize,
) -> Vec<u32> {
    let seat = host.seat(pair, slot);
    let mut proposals = vec![0_u32; depth];
    let written = host
        .adapter
        .draft(pair.executable, &seat, token, &mut proposals)
        .expect("a draft");
    proposals.truncate(written as usize);
    proposals
}

/// Verifies a run of tokens a seat, each with its first position, and answers a row a token.
fn verified(
    host: &mut Host,
    pair: &Resident,
    runs: &[(u64, Vec<u32>)],
    vocabulary: usize,
) -> Result<Vec<Vec<f32>>, Status> {
    let seat = host.seat(pair, 0);
    let inputs = runs
        .iter()
        .enumerate()
        .map(|(slot, (first, tokens))| VerifyRunInput {
            slot: slot as u32,
            first_position: *first,
            tokens,
        })
        .collect::<Vec<_>>();
    let count = runs.iter().map(|(_, tokens)| tokens.len()).sum();
    let mut rows = vec![vec![0.0_f32; vocabulary]; count];
    let mut into = rows.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>();
    host.adapter
        .verify_rows(pair.executable, &seat, &inputs, &mut into)
        .map_err(|refusal| refusal.status())?;
    Ok(rows)
}

/// Drafts of the prediction head, verified and committed by a host's words, end in the texts of plain steps: seats of
/// mixed lengths that draft to uneven depths, one of them across position 2,048, where a draft may be wrong and a commit
/// keep a part of its run. A seat that was let go drafts nothing until its next request, a verify that does not start where
/// its seat stands or that finds the seat's last rows waiting moves nothing, a round reads no more than one ring of new prompts for the
/// head, a seat that goes on from a prefix handle drafts
/// behind its first new rows, and a pair whose head was taken away steps on without one.
#[test]
#[ignore = "opens /dev/kfd on both R9700s and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn the_pair_drafts_through_the_plugins_words() {
    const WINDOW: u64 = 4096;
    // The pool has no more blocks than the seats' windows need, so three seats leave some for the handle.
    const PROMISED: u64 = 3072;
    const COUNT: usize = 48;
    const DEPTH: usize = 3;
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
    ]);
    // The adapter takes the roles of a plan in their order.
    plan.sort_by_key(|entry| entry.role);
    host.plan = Some(plan);
    let pair = load_with(&mut host, &original, (true, false), WINDOW)
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let vocabulary = tenta_core_types::ModelShape::nemochonk_nano().vocabulary;
    let prompts = [story(2030), story(701), story(60)];
    let prompted = |host: &mut Host, slot: usize| {
        host.fresh_seat(&pair, slot as u32, PROMISED);
        let row = host.prompt(&pair, slot as u32, &prompts[slot], WORD, vocabulary);
        argmax(&row.expect("a prompt"))
    };

    // Plain steps, without a head.
    let mut plain = (0..SEATS)
        .map(|slot| vec![prompted(&mut host, slot)])
        .collect::<Vec<_>>();
    for at in 0..COUNT {
        let rows = plain.iter().zip(&prompts).enumerate();
        let rows = rows
            .map(|(slot, (text, prompt))| (slot as u32, text[at], (prompt.len() + at) as u64))
            .collect::<Vec<_>>();
        let answers = round(&mut host, &pair, &rows, vocabulary).expect("a round");
        for (text, row) in plain.iter_mut().zip(&answers) {
            text.push(argmax(row));
        }
    }

    // The state inside the last pass, at the one point the prompt's end names, is a handle, and no other point is one.
    let target = host.seat(&pair, 0);
    host.adapter
        .set_snapshot_budget(&target, 1 << 30)
        .expect("a budget for the pages");
    let store = host.adapter.get_snapshot_store(&target).expect("a store");
    let flags = SnapshotStoreRepr::FLAG_STANDING_CUT_EXACT;
    let flags = flags | SnapshotStoreRepr::FLAG_IN_PASS_SNAPSHOTS;
    assert_eq!((store.grid_positions, store.flags), (32, flags));
    let whole = &prompts[0];
    let inside = tenta_schedule::nemochonk::kept_snapshot(whole.len() as u64);
    let inside = inside.expect("a long prompt");
    prompted(&mut host, 0);
    let elsewhere = share(&host, &pair, 0, 13, inside - 32);
    assert_eq!(host.adapter.publish_prefix(&elsewhere).expect("a miss"), 0);
    let given = share(&host, &pair, 0, 14, inside);
    assert_eq!(host.adapter.publish_prefix(&given).expect("a handle"), 1);
    host.fresh_seat(&pair, 2, PROMISED);
    let taken = share(&host, &pair, 2, 14, inside);
    let attached = host.adapter.attach_prefix(&taken).expect("the handle");
    assert_eq!(attached, inside);
    let rest = &whole[inside as usize..];
    let row = host.prefill(&pair, 2, inside, rest, true, vocabulary);
    let row = row.expect("the rest of the prompt").expect("its row");
    host.fresh_seat(&pair, 0, PROMISED);
    let cold = host.prompt(&pair, 0, whole, WORD, vocabulary);
    assert_eq!(digest(&row), digest(&cold.expect("the prompt")));

    // The head beside it.
    assert!(
        host.adapter
            .draft(pair.executable, &target, 0, &mut [0; DEPTH])
            .is_err(),
        "a draft without a head"
    );
    let head = load_head(&mut host, WINDOW);
    host.adapter
        .attach_drafter(&target, &head)
        .unwrap_or_else(|refusal| panic!("{refusal:?}: {}", host.refusal_detail()));
    let mut texts = (0..SEATS)
        .map(|slot| vec![prompted(&mut host, slot)])
        .collect::<Vec<_>>();
    let (mut rounds, mut kept_in_part) = (0_usize, 0_usize);
    while let Some(least) = texts
        .iter()
        .map(Vec::len)
        .min()
        .filter(|least| *least <= COUNT)
    {
        assert!(rounds <= COUNT, "{least} tokens in {rounds} rounds");
        let mut runs = Vec::with_capacity(SEATS);
        for (slot, text) in texts.iter().enumerate() {
            let anchor = text[text.len() - 1];
            let mut run = vec![anchor];
            let depth = (slot + rounds) % (DEPTH + 1);
            if depth > 0 {
                run.extend(drafted(&mut host, &pair, slot as u32, anchor, depth));
            }
            runs.push(((prompts[slot].len() + text.len() - 1) as u64, run));
        }
        if rounds == 0 {
            let past = runs.iter().map(|(first, run)| (first + 1, run.clone()));
            let past = verified(&mut host, &pair, &past.collect::<Vec<_>>(), vocabulary);
            assert_eq!(past.unwrap_err(), Status::INVALID);
        }
        let rows = verified(&mut host, &pair, &runs, vocabulary).expect("a verify");
        if rounds == 0 {
            // Its rows wait for their commit, so the seat takes nothing else.
            let (first, run) = &runs[0];
            let step = host.step(&pair, 0, run[0], *first, vocabulary);
            assert!(step.is_err(), "a step in front of the commit");
            let again = verified(&mut host, &pair, &runs[..1], vocabulary);
            assert_eq!(again.unwrap_err(), Status::BUSY);
        }
        let mut rows = rows.iter().map(|row| argmax(row));
        let commits = runs
            .iter()
            .zip(&mut texts)
            .enumerate()
            .map(|(slot, ((_, run), text))| {
                let picks = rows.by_ref().take(run.len()).collect::<Vec<_>>();
                let agreed = run[1..].iter().zip(&picks).take_while(|(a, b)| a == b);
                let kept = 1 + agreed.count();
                kept_in_part += usize::from(kept < run.len());
                text.extend(&picks[..kept]);
                CommitVerifiedRepr {
                    struct_size: size_of::<CommitVerifiedRepr>(),
                    slot: slot as u32,
                    reserved: 0,
                    kept: kept as u64,
                }
            })
            .collect::<Vec<_>>();
        host.adapter
            .commit_verified(&target, &commits)
            .expect("a commit");
        rounds += 1;
    }
    eprintln!(
        "diagnostic: {COUNT} tokens a seat in {rounds} rounds, {kept_in_part} runs kept in part"
    );
    for (slot, (text, plain)) in texts.iter().zip(&plain).enumerate() {
        assert_eq!(text[..=COUNT], plain[..=COUNT], "seat {slot}");
    }
    assert!(rounds < COUNT, "no draft was kept");

    // A seat that was let go, and its next request.
    let last = |texts: &[Vec<u32>], slot: usize| texts[slot][texts[slot].len() - 1];
    host.adapter.let_go_drafting(&target).expect("let go");
    assert!(drafted(&mut host, &pair, 0, last(&texts, 0), DEPTH).is_empty());
    assert!(!drafted(&mut host, &pair, 1, last(&texts, 1), DEPTH).is_empty());
    // the request ends: its promise is given back, which takes the seat in again
    let ended = host.seat(&pair, 0);
    host.adapter.truncate_seat(&ended, 0).expect("cut");
    host.adapter.reserve_seat(&ended, 0).expect("released");
    let new = [0, 1].map(|slot| prompted(&mut host, slot));
    assert_eq!(new, [plain[0][0], plain[1][0]]);
    for (slot, first) in new.into_iter().enumerate() {
        assert!(!drafted(&mut host, &pair, slot as u32, first, DEPTH).is_empty());
    }

    // A seat that goes on from the handle drafts behind its few new rows, and its last request does not matter.
    for let_go in [false, true] {
        let seat = host.seat(&pair, 2);
        if let_go {
            host.adapter.let_go_drafting(&seat).expect("let go");
        }
        host.fresh_seat(&pair, 2, PROMISED);
        assert_eq!(host.adapter.attach_prefix(&taken).expect("it"), inside);
        let row = host.prefill(&pair, 2, inside, rest, true, vocabulary);
        let first = argmax(&row.expect("the rest of the prompt").expect("its row"));
        assert_eq!(first, plain[0][0]);
        let drafts = drafted(&mut host, &pair, 2, first, DEPTH);
        assert!(!drafts.is_empty(), "let go before: {let_go}");
    }

    // Nobody has a place for the head's inputs: every word answers as it does without a head, and a draft holds nothing.
    // The seats' last requests hold some, which a new one gives back: they go first.
    for slot in 0..SEATS as u32 {
        host.fresh_seat(&pair, slot, PROMISED);
    }
    let places = executor::backend().every_readout_for_a_test(&target);
    let count = places.iter().map(|run| run.rows()).sum::<usize>();
    assert!(count > SEATS * 256, "{count} places");
    assert_eq!(prompted(&mut host, 0), plain[0][0]);
    assert!(drafted(&mut host, &pair, 0, plain[0][0], DEPTH).is_empty());
    let end = prompts[0].len() as u64;
    let row = host.step(&pair, 0, plain[0][0], end, vocabulary);
    assert_eq!(argmax(&row.expect("a step")), plain[0][1]);
    assert!(drafted(&mut host, &pair, 0, plain[0][1], DEPTH).is_empty());
    let wrong = (plain[0][3] + 1) % vocabulary as u32;
    let run = (end + 1, vec![plain[0][1], plain[0][2], wrong]);
    let rows = verified(&mut host, &pair, &[run], vocabulary).expect("a verify");
    assert_eq!([0, 1].map(|row| argmax(&rows[row])), plain[0][2..4]);
    let kept = CommitVerifiedRepr {
        struct_size: size_of::<CommitVerifiedRepr>(),
        slot: 0,
        reserved: 0,
        kept: 2,
    };
    host.adapter
        .commit_verified(&target, &[kept])
        .expect("a commit");
    assert!(drafted(&mut host, &pair, 0, plain[0][3], DEPTH).is_empty());
    // The seat waits in host memory and comes back.
    host.adapter
        .set_prefix_store_budget(&target, 1 << 30)
        .expect("room for a seat that waits");
    let waiting = PrefixContextRepr {
        struct_size: size_of::<PrefixContextRepr>(),
        security: target.security,
        device_incarnation: target.device_incarnation,
        model: target.model,
        workspace: target.workspace,
        slot: 0,
        reserved: 0,
        handle: 15,
        positions: end + 3,
        was_at: 0,
        at: 0,
    };
    assert_eq!(host.adapter.park_prefix(&waiting).expect("it leaves"), 1);
    host.fresh_seat(&pair, 0, PROMISED);
    let stands = host.adapter.unpark_prefix(&waiting).expect("it comes back");
    assert_eq!(stands, end + 3);
    let dropped = host.adapter.drop_parked_prefix(&waiting);
    assert_eq!(dropped.expect("a drop"), 1);
    assert!(drafted(&mut host, &pair, 0, plain[0][3], DEPTH).is_empty());
    let row = host.step(&pair, 0, plain[0][3], end + 3, vocabulary);
    assert_eq!(argmax(&row.expect("a step")), plain[0][4]);
    // A seat behind the handle.
    host.fresh_seat(&pair, 2, PROMISED);
    assert_eq!(host.adapter.attach_prefix(&taken).expect("it"), inside);
    let row = host.prefill(&pair, 2, inside, rest, true, vocabulary);
    let first = argmax(&row.expect("the rest of the prompt").expect("its row"));
    assert_eq!(first, plain[0][0]);
    assert!(drafted(&mut host, &pair, 2, first, DEPTH).is_empty());
    // The places are back, and the next request drafts.
    drop(places);
    assert_eq!(prompted(&mut host, 0), plain[0][0]);
    assert!(!drafted(&mut host, &pair, 0, plain[0][0], DEPTH).is_empty());
    let dropped = tenta_device::plugin::repr::PrefixShareRepr {
        positions: 0,
        ..given
    };
    assert_eq!(host.adapter.drop_prefix(&dropped).expect("a drop"), 1);
    host.adapter
        .set_snapshot_budget(&target, 0)
        .expect("no handle is left");

    // The head taken away. The seats step on.
    let nobody = SeatContextRepr {
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        ..target
    };
    host.adapter
        .attach_drafter(&target, &nobody)
        .expect("the head goes");
    let row = host.step(&pair, 0, new[0], prompts[0].len() as u64, vocabulary);
    assert_eq!(argmax(&row.expect("a step")), plain[0][1]);
    let context = ModelLoadContextRepr {
        device_incarnation: head.device_incarnation,
        ..host.context()
    };
    host.adapter
        .release_workspace(head.workspace, &context)
        .and_then(|()| host.adapter.release_model(head.model, &context))
        .expect("the head is released");
    host.adapter
        .unload_region(pair.executable)
        .expect("the executable goes");
    let context = host.context();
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
