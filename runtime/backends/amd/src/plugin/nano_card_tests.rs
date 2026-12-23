// =============================================================================
// File: nano_card_tests.rs
// Description: NemoChonk Nano on two R9700s through the plugin's own words: refused starts that take nothing, one load, prompts and steps held to the engine's answers, and the cards given back.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::nano_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::executor;
use super::nano::tests::plan_with;
use super::vision_card_tests::{Host, Resident};
use crate::kernels::nemochonk::SEAT_POSITIONS;
use crate::kernels::nemochonk::device_tests::{ANSWERS, digest, story};
use std::time::Instant;
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::{
    ArtifactRepr, ContentHashRepr, KvBlockBytesRepr, ModelShapeRepr, MutSliceRepr,
    PrecisionRoleRepr as Role, SliceRepr, StreamingWindowRepr, TensorCompositionRepr,
    TensorPlacementQueryRepr, TensorPlacementRepr, WorkingSetRepr, WorkspacePolicyRepr,
    admit_tensor_placement, precision_role,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::COMPONENT_WEIGHTS;
use tenta_serving::producer::{OriginalModelProduction, WeightBridges};
use tenta_serving::{ManifestProducer, ServingRefusal};

const FILE: &str = "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf";
/// The host's prompt word, which is no multiple of the engine's own block.
const WORD: usize = 192;
/// The byte budget each card is given for the seat.
const BUDGET: u64 = 1 << 30;

type SealRefused = super::async_card_tests::SealRefused;

/// Loads the file as the host does, over the pair or on one card. `first_only` stops behind the first weights chunk,
/// where a refused start has already been refused.
fn load(
    host: &mut Host,
    original: &OriginalModelProduction,
    pair: bool,
    first_only: bool,
) -> Result<Resident, SealRefused> {
    let model = original.model().expect("the admitted model");
    let produced = original.produced().expect("its manifest");
    let snapshot = super::tests::snapshot_repr(&model.nano_target_snapshot().expect("a snapshot"));
    host.try_load_spanning(
        produced.manifest(),
        &snapshot,
        SEAT_POSITIONS as u64,
        snapshot.shape.vocabulary * 4,
        1,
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
    let window = SEAT_POSITIONS as u64;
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
            1,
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
        let query = TensorPlacementQueryRepr::new(ranks_asked, (fp8, fp8), 1, window, 0);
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

/// The bytes of both cards that KFD counts as free. Its count falls with each release, and the card's own counter up to
/// two seconds later.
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
    let before = free();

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
        assert_eq!(free(), before, "{named}: a refused start holds memory");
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
    // The sealed pair holds what it was priced at. The second card has a little less than the busier one's working set.
    let weights = ranks.iter().map(|rank| rank.weight_bytes).sum::<u64>();
    assert_eq!(ledger.weights, weights);
    for (stage, rank) in ranks.iter().enumerate() {
        let local = host
            .adapter
            .get_stage_ledger(&seat, stage as u32)
            .expect("a rank ledger");
        assert_eq!(local.weights, rank.weight_bytes);
        assert_eq!(local.weights_on_card, local.weights);
    }
    assert!(host.adapter.get_stage_ledger(&seat, 2).is_err());
    let working = cards.iter().map(|card| card.bytes).sum::<u64>();
    assert!(
        (ledger.working..ledger.working + (16 << 20)).contains(&working),
        "{working} for {}",
        ledger.working
    );
    let blocks = SEAT_POSITIONS as u64 / block.block_positions * block.cache_layers;
    let cache = ranks.iter().map(|rank| rank.cache_bytes_per_block * blocks);
    let state = tenta_tensor_parallel::nemochonk::NanoGdpLayout::for_ranks(2).expect("two shares");
    let state = state.iter().flat_map(|share| share.lengths());
    let state = state.map(|bytes| (bytes as u64).next_multiple_of(4096));
    assert_eq!(ledger.cache, cache.chain(state).sum::<u64>());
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
    let window = SEAT_POSITIONS as u64;
    // A host promises the window and a prompt's padding beside it when it warms the pool.
    let promise = host.adapter.reserve_seat(&seat, window + 256);
    assert_eq!(promise.expect("the window is promised").granted, 1);
    for (length, known) in ANSWERS {
        let ids = story(length);
        for word in [WORD, SEAT_POSITIONS] {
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

    host.adapter
        .unload_region(pair.executable)
        .expect("the executable goes");
    let context = host.context();
    host.adapter
        .release_workspace(pair.workspace, &context)
        .and_then(|()| host.adapter.release_model(pair.model, &context))
        .expect("the workspace and the model go");
    for (now, before) in free().into_iter().zip(before) {
        assert!(
            now + (64 << 20) >= before,
            "{now} of {before} bytes are back"
        );
    }
}
