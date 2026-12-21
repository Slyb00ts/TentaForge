// =============================================================================
// File: tiers_tests.rs
// Description: Platform-independent tests of the disk tier on the Metal backend (ADR-0040 and its
//              amendment of 2026-10-06): the group-19 window off a manifest, the decision of which
//              layers stream, and a load whose streamed layers are written to the spill file and
//              read back leaf-checked, over host arenas.
// Example: cargo test -p tenta-backend-apple-gpu tiers
// =============================================================================

use crate::model_load::ModelLoad;
use crate::model_load_tests::{
    DENSE, LEAF, a_hash, a_snapshot, admitted, descriptor, leaf_bytes, tensor, write_hash,
};
use crate::refusal::AppleRefusal;
use crate::tiers;
use tenta_device::plugin::repr::{SecurityEnvelope, WeightTiersRepr, WorkingSetRepr};
use tenta_execution_artifact::{COMPONENT_WEIGHTS, ExecutionManifest, SpanDescriptor};
use tenta_pool_runtime::weights::StreamArena;
use tenta_spill::{AlignedBytes, SPILL_PAGE, SpillFile, stage_in_place};

/// The page the window is charged in: the M4's.
const PAGE: u64 = 16_384;

/// The layers of [`layered`]: eight, one tensor each, a unit of one leaf apiece.
const LAYERS: u64 = 8;

/// Eight layers of one tensor each, every one a little short of its one-leaf unit, then the head
/// and the embedding (the tail), and one constants tensor. Answers the manifest and every weights
/// tensor's bytes, in arena order.
fn layered() -> (ExecutionManifest, Vec<(String, u64, Vec<u8>)>) {
    let leaf = LEAF as u64;
    let mut records: Vec<(String, u64, Vec<u8>)> = (0..LAYERS)
        .map(|layer| {
            (
                format!("blk.{layer}.ffn_down.weight"),
                layer * leaf,
                leaf_bytes(LEAF - 10 * layer as usize, layer as u8),
            )
        })
        .collect();
    records.push((
        "output.weight".to_owned(),
        LAYERS * leaf,
        leaf_bytes(LEAF / 2, 20),
    ));
    records.push((
        "token_embd.weight".to_owned(),
        LAYERS * leaf + leaf / 2,
        leaf_bytes(300, 21),
    ));
    let weights_span = LAYERS * leaf + leaf / 2 + 300;
    let constants = leaf_bytes(64, 9);
    let constants_at = weights_span.div_ceil(256) * 256;
    let span = |ordinal: u32, kind: u32, arena_offset: u64, length: u64| SpanDescriptor {
        ordinal,
        kind,
        arena_offset,
        length,
        alignment: 256,
        hash: a_hash("tentaforge-model-span", 2, 0),
    };
    let mut tensors: Vec<_> = records
        .iter()
        .map(|(name, offset, bytes)| tensor(name, 3, 0, *offset, bytes))
        .collect();
    tensors.push(tensor("output_norm.weight", 0, 1, 0, &constants));
    // The codec orders the tensors by name.
    tensors.sort_by(|left, right| left.name.cmp(&right.name));
    let manifest = ExecutionManifest {
        profile: descriptor(DENSE),
        model_snapshot_hash: a_hash("tentaforge-model-snapshot", 1, 8),
        binding_schema_id: "decode-v1".to_owned(),
        binding_schema_version: 1,
        binding_schema_hash: a_hash("tentaforge-binding-schema", 1, 5),
        schedule_class: 0,
        schedule_hash: a_hash("tentaforge-execution-schedule", 1, 0),
        spans: vec![
            span(0, 0, 0, weights_span),
            span(1, 1, constants_at, constants.len() as u64),
        ],
        tensors,
        sections: Vec::new(),
        regions: Vec::new(),
    }
    .with_derived_hashes()
    .expect("derived hashes");
    (manifest, records)
}

/// The weights span of [`layered`].
const fn weights_span() -> (u64, u64) {
    let leaf = LEAF as u64;
    (0, LAYERS * leaf + leaf / 2 + 300)
}

/// **The window is read off the manifest**: two slots of the widest layer (a layer is read straight
/// into its slot), each a whole page, the layers as units, and the head and the embedding as the bytes
/// that never stream. Any other slot count is refused.
///
/// **Mutation.** Charge three buffers instead of two, take the first layer as the widest, or count
/// the tail as a unit: a row fails.
#[test]
fn the_window_is_read_off_the_manifest() {
    let (manifest, _) = layered();
    let window = tiers::streaming_window(&manifest, 2, PAGE).expect("a window");
    // Every unit is one leaf, alignment gap included.
    assert_eq!(window.unit_bytes, LEAF as u64);
    assert_eq!(window.window_bytes, 2 * LEAF as u64);
    assert_eq!(window.units, LAYERS);
    assert_eq!(window.resident_bytes, LEAF as u64 / 2 + 300);
    window.admit(2, LAYERS).expect("a report the host admits");
    assert!(matches!(
        tiers::streaming_window(&manifest, 3, PAGE),
        Err(AppleRefusal::NotComputed(_))
    ));
}

/// **The dense and the mixed schedule have a streaming window; a schedule whose engine holds every
/// layer in memory has none, refused by name** (TF-P02-077 review M-5, the hybrid engine streaming
/// since TF-P02-104): group 19's question for a speech model's class is refused `INVALID` before any
/// load, which the host reads as no disk tier, instead of a window answered and the load refused at
/// the seal without a name.
///
/// **Mutation.** Drop the schedule check from `streaming_window`, or refuse the mixed schedule:
/// this fails.
#[test]
fn a_schedule_whose_engine_streams_nothing_has_no_streaming_window() {
    let (dense, _) = layered();
    let dense_window = tiers::streaming_window(&dense, 2, PAGE).expect("a dense window");
    let (mut mixed, _) = layered();
    mixed.schedule_class = tenta_schedule::mixed::SCHEDULE_MIXED;
    let mixed = mixed.with_derived_hashes().expect("hashes");
    let mixed_window = tiers::streaming_window(&mixed, 2, PAGE).expect("a mixed window");
    assert_eq!(
        (
            mixed_window.unit_bytes,
            mixed_window.window_bytes,
            mixed_window.units,
            mixed_window.resident_bytes
        ),
        (
            dense_window.unit_bytes,
            dense_window.window_bytes,
            dense_window.units,
            dense_window.resident_bytes
        ),
        "the units are the layers whatever their kind"
    );
    let (mut speech, _) = layered();
    speech.schedule_class = crate::model_load::SPEECH_SCHEDULE_CLASS;
    let speech = speech.with_derived_hashes().expect("hashes");
    match tiers::streaming_window(&speech, 2, PAGE) {
        Err(refusal @ AppleRefusal::NotComputed(_)) => {
            assert_eq!(
                refusal.status(),
                tenta_device::plugin::status::Status::INVALID
            );
            assert!(refusal.to_string().contains("streams none"), "{refusal}");
        }
        other => panic!("a window for a speech schedule: {other:?}"),
    }
}

/// The host's tiers for `manifest`: exactly the window and the tail, as the one-memory rule hands
/// them, and a disk of `disk` bytes in the temporary directory.
fn host_tiers(manifest: &ExecutionManifest, disk: u64) -> WeightTiersRepr {
    let window = tiers::streaming_window(manifest, 2, PAGE).expect("a window");
    WeightTiersRepr::with_disk(
        window.window_bytes + window.resident_bytes,
        disk,
        std::env::temp_dir().to_str().expect("a UTF-8 directory"),
    )
    .expect("tiers")
}

/// **The top layers stream, the shortest run that fits**: with room for three layers in memory,
/// layers 3 to 7 stream, the resident buffer ends where layer 3 begins, the tail buffer starts
/// where the head does, and each streamed unit starts on a page of the spill file. A disk too small
/// for the run, and a host ceiling below the window and the tail, are refused as the disk tier's.
///
/// **Mutation.** Stream from the bottom, lay the units out unpaged, or ignore the disk ceiling: a
/// row fails.
#[test]
fn the_top_layers_stream_and_the_arena_is_cut_around_them() {
    let (manifest, _) = layered();
    let leaf = LEAF as u64;
    let weights = weights_span();
    let arena = weights.1.div_ceil(256) * 256 + 64;
    let tiers = host_tiers(&manifest, 1 << 30);
    let plan = tiers::plan(&manifest, weights, arena, &tiers, 3 * leaf, PAGE).expect("a plan");
    assert!(plan.streams());
    assert_eq!(plan.first_layer, 3);
    assert_eq!(plan.resident_end(), 3 * leaf);
    assert_eq!(plan.tail_start(), LAYERS * leaf);
    assert_eq!(plan.streamed_bytes(), 5 * leaf);
    assert_eq!(
        plan.units
            .iter()
            .map(|unit| (unit.start, unit.end, unit.file_offset))
            .collect::<Vec<_>>(),
        (3..LAYERS)
            .map(|layer| (layer * leaf, (layer + 1) * leaf, (layer - 3) * leaf))
            .collect::<Vec<_>>()
    );
    assert!(
        plan.units
            .iter()
            .all(|unit| unit.file_offset % SPILL_PAGE == 0)
    );
    // Everything fits: nothing streams.
    let whole = tiers::plan(&manifest, weights, arena, &tiers, arena, PAGE).expect("a plan");
    assert!(!whole.streams());
    // A disk of one page cannot hold the run.
    let small = host_tiers(&manifest, SPILL_PAGE);
    assert!(matches!(
        tiers::plan(&manifest, weights, arena, &small, 3 * leaf, PAGE),
        Err(AppleRefusal::WeightTiers(_))
    ));
    // A host ceiling a byte below the window and the tail.
    let tight = WeightTiersRepr::with_disk(
        tiers.host_bytes - 1,
        1 << 30,
        std::env::temp_dir().to_str().expect("a UTF-8 directory"),
    )
    .expect("tiers");
    assert!(matches!(
        tiers::plan(&manifest, weights, arena, &tight, 3 * leaf, PAGE),
        Err(AppleRefusal::WeightTiers(_))
    ));
}

/// **A tiered load writes its streamed layers to the spill file and the rest to memory, and every
/// streamed byte reads back leaf-checked**: the resident and tail tensors are where their offsets
/// say, each streamed unit read from the spill file passes `stage_in_place` and equals what was
/// written, and a flipped byte in the file is refused by tensor and leaf. A write before the tiers
/// on a model past memory is refused and poisons the load; tiers after a write are refused.
///
/// **Mutation.** Write a streamed tensor into the resident buffer, lay it at the wrong file offset,
/// or let a write precede the tiers: a row fails.
#[test]
fn a_tiered_load_places_its_bytes_and_reads_its_run_back_checked() {
    let (manifest, records) = layered();
    let admitted = admitted(&manifest, DENSE);
    let arena_bytes = admitted.arena_bytes;
    let security = SecurityEnvelope {
        security_context: 1,
        tenant: 1,
    };
    let snapshot = a_snapshot(&manifest, DENSE);
    let mut load: ModelLoad<Vec<u8>> =
        ModelLoad::begin(1, security, 1, 2, &snapshot, admitted, None);
    let tiers = host_tiers(&manifest, 1 << 30);
    let plan = tiers::plan(
        &manifest,
        weights_span(),
        arena_bytes,
        &tiers,
        3 * LEAF as u64,
        PAGE,
    )
    .expect("a plan");
    let directory = std::env::temp_dir();
    let spill = SpillFile::create(&directory, plan.decision.disk()).expect("a spill file");
    let resident = vec![0_u8; usize::try_from(plan.resident_end()).expect("small")];
    let tail = vec![0_u8; usize::try_from(arena_bytes - plan.tail_start()).expect("small")];
    load.set_tiers(StreamArena::streamed(resident, tail, spill, plan.clone()))
        .expect("tiers before the first write");
    for (_, offset, bytes) in &records {
        load.write_chunk(COMPONENT_WEIGHTS, *offset, bytes, write_hash(bytes))
            .expect("a verified write");
    }
    assert!(matches!(
        load.set_tiers_pending(),
        Err(AppleRefusal::WeightTiers(_))
    ));
    let placed = load.placed().expect("placed");
    for (name, offset, bytes) in &records[..3] {
        assert_eq!(
            placed.bytes(*offset, bytes.len() as u64),
            Some(bytes.as_slice()),
            "{name} is resident"
        );
    }
    for (name, offset, bytes) in &records[8..] {
        assert_eq!(
            placed.bytes(*offset, bytes.len() as u64),
            Some(bytes.as_slice()),
            "{name} is in the tail"
        );
    }
    assert_eq!(
        placed.bytes(records[3].1, 16),
        None,
        "a streamed byte is not in memory"
    );
    assert_eq!(placed.weights_on_disk(), 5 * LEAF as u64);
    let stream = placed.stream().expect("a run");
    for (unit, (_, offset, bytes)) in stream.plan.units.iter().zip(&records[3..8]) {
        let length = usize::try_from(unit.length()).expect("small");
        let read_length =
            usize::try_from(unit.length().div_ceil(SPILL_PAGE) * SPILL_PAGE).expect("small");
        let mut read = AlignedBytes::zeroed(read_length).expect("a buffer");
        stream
            .spill
            .read_at(unit.file_offset, read.bytes_mut(), 2)
            .expect("read back");
        // as the engine stages: the unit checked where it was read
        let slot = &mut read.bytes_mut()[..length];
        stage_in_place(unit, slot).expect("every leaf matches");
        let at = usize::try_from(offset - unit.start).expect("small");
        assert_eq!(&slot[at..at + bytes.len()], bytes.as_slice());
    }
    // A write before the tiers, on a model past memory: refused, and the load is poisoned.
    let mut early: ModelLoad<Vec<u8>> = ModelLoad::begin(
        1,
        security,
        1,
        2,
        &snapshot,
        crate::model_load_tests::admitted(&manifest, DENSE),
        None,
    );
    let (_, offset, bytes) = &records[0];
    assert!(matches!(
        early.write_chunk(COMPONENT_WEIGHTS, *offset, bytes, write_hash(bytes)),
        Err(AppleRefusal::WeightTiers(_))
    ));
    assert!(early.poisoned());
}

/// **A byte flipped in the spill file is caught before a pass can read it**: staging the unit where
/// it was read names the tensor and the leaf and leaves the slot zeroed, so no device reads what
/// landed in the file.
#[test]
fn a_flipped_spill_byte_is_refused_by_tensor_and_leaf() {
    let (manifest, records) = layered();
    let admitted = admitted(&manifest, DENSE);
    let arena_bytes = admitted.arena_bytes;
    let tiers = host_tiers(&manifest, 1 << 30);
    let plan = tiers::plan(
        &manifest,
        weights_span(),
        arena_bytes,
        &tiers,
        3 * LEAF as u64,
        PAGE,
    )
    .expect("a plan");
    let mut spill =
        SpillFile::create(&std::env::temp_dir(), plan.decision.disk()).expect("a spill file");
    let unit = &plan.units[0];
    let (_, offset, bytes) = &records[3];
    let mut flipped = bytes.clone();
    let last = flipped.len() - 1;
    flipped[last] ^= 0x01;
    spill
        .write_at(unit.file_offset + (offset - unit.start), &flipped)
        .expect("written");
    let length = usize::try_from(unit.length()).expect("small");
    let mut read = AlignedBytes::zeroed(
        usize::try_from(unit.length().div_ceil(SPILL_PAGE) * SPILL_PAGE).expect("small"),
    )
    .expect("a buffer");
    spill
        .read_at(unit.file_offset, read.bytes_mut(), 1)
        .expect("read back");
    let slot = &mut read.bytes_mut()[..length];
    let error = stage_in_place(unit, slot).expect_err("refused");
    assert!(
        slot.iter().all(|byte| *byte == 0),
        "a refused slot keeps no byte of the layer"
    );
    let mismatch = error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<tenta_spill::StagedLeafMismatch>())
        .expect("typed");
    assert_eq!(mismatch.tensor, "blk.3.ffn_down.weight");
    assert_eq!(mismatch.leaf, 0);
}

/// A Bielik-7B-like dense shape: 32 layers, width 4096, a feed-forward of 14 336, a key-value row of
/// 1 024 elements (8 heads of 128), 32 000 tokens.
fn a_dense_shape() -> tenta_device::plugin::repr::ModelShapeRepr {
    tenta_device::plugin::repr::ModelShapeRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::ModelShapeRepr>(),
        layers: 32,
        hidden: 4096,
        feed_forward: 14_336,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        kv_elements: 1024,
        rotary_dim: 128,
        rope_base_bits: 10_000.0_f32.to_bits(),
        epsilon_bits: 1e-5_f32.to_bits(),
        context: 32_768,
        vocabulary: 32_000,
        recurrence_present: 0,
        recurrence_reserved: 0,
        gdp: [0; 4],
        recurrence_state: 0,
        recurrence_key_heads: 0,
        recurrence_value_heads: 0,
        recurrence_conv_kernel: 0,
        recurrence_full_attention_interval: 0,
        moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
        stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
        kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
        suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
    }
}

/// **A whole-input encoder has no streaming window whatever its schedule class**: its shape names it
/// (an encoder's manifest is of the mixed or the dense class, which stream), and the question is
/// refused `INVALID` by name before any load; a decoder's shape is not refused.
///
/// **Mutation.** Decide by the schedule class alone: an encoder past memory is given a window, its
/// layers are written to a spill file and the load fails at the seal.
#[test]
fn an_encoders_shape_is_refused_a_streaming_window() {
    assert!(tiers::refuse_streaming_an_encoder(&a_dense_shape()).is_ok());
    let nemotron = tenta_device::plugin::repr::ModelShapeRepr {
        layers: 16,
        hidden: 2048,
        feed_forward: 8192,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 64,
        rotary_dim: 64,
        kv_elements: 512,
        vocabulary: 128_256,
        context: 131_072,
        rope_base_bits: 500_000.0_f32.to_bits(),
        epsilon_bits: 1.0e-5_f32.to_bits(),
        ..a_dense_shape()
    };
    assert!(
        crate::encoder_layout::EncoderFamily::of(&nemotron).is_some(),
        "the fixture is an encoder's shape"
    );
    let refusal = tiers::refuse_streaming_an_encoder(&nemotron).expect_err("an encoder");
    assert_eq!(
        refusal.status(),
        tenta_device::plugin::status::Status::INVALID
    );
    assert!(refusal.to_string().contains("streams none"), "{refusal}");
}

/// **The host and this backend carve the one memory alike** (TF-P02-077 Q9 review M-1): for the
/// same reports — this backend's own placement report, block cost and working set — the resident
/// weights the host's one-memory rule predicts (`weights_split_of_reports`, then
/// `disk_tier_of_reports`' carve of the window and the tail) are the resident ceiling the backend
/// places under, for an operator's `--weights-on-card` and for the default fit. Under the ceiling
/// the window and the tail are inside it; under the fit the smallest cache the host reserved is
/// left free.
///
/// **Mutation.** Let the backend take the whole ceiling (no carve), or drop the cache or the
/// working set from its fit: a row differs.
#[test]
fn the_host_and_the_backend_carve_the_one_memory_alike() {
    use crate::placement::{self, MetalPlacementFigures};
    use tenta_device::plugin::repr::{KvBlockBytesRepr, WorkspacePolicyRepr};
    let shape = a_dense_shape();
    let page = PAGE;
    let gib = 1_u64 << 30;
    let arena = 4_368_000_000_u64;
    let window = tenta_device::plugin::repr::StreamingWindowRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::StreamingWindowRepr>(),
        slots: 2,
        unit_bytes: 137_000_000,
        window_bytes: 2 * 137_003_008,
        units: 32,
        resident_bytes: 268_000_000,
    };
    let blocks = placement::kv_block_bytes(
        &shape,
        KvBlockBytesRepr::ENCODING_FP16,
        KvBlockBytesRepr::ENCODING_FP16,
    )
    .expect("a block");
    let working = placement::working_set(
        crate::placement::PoolMode::Seats,
        &shape,
        1,
        1024,
        512,
        page,
    )
    .expect("a working set");
    let policy = |kind, value| WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: kind,
        weights_on_card_value: value,
        kv_in_host: 0,
        seats: 1,
        seats_reserved: 0,
        selected_context: 1024,
        prefill_chunk_tokens: 512,
    };
    // The device with 3.5 GiB free: a 4.4 GB arena streams under the fit.
    let figures = MetalPlacementFigures {
        working_set: Some(12 * gib),
        allocated: 12 * gib - 7 * gib / 2,
        page: Some(page),
        kernel_reserve: Some(4_000 * page),
    };
    let report = placement::report(&figures).expect("a report");
    let window_shape = tenta_serving::placement::WindowShape::new(
        std::num::NonZeroUsize::new(16).expect("nonzero"),
        std::num::NonZeroUsize::new(512).expect("nonzero"),
    );
    for (name, ask, kind, value) in [
        (
            "at most 2 GiB",
            tenta_serving::placement::WeightsOnCard::AtMost(2 * gib),
            WorkspacePolicyRepr::WEIGHTS_AT_MOST,
            2 * gib,
        ),
        (
            "fit",
            tenta_serving::placement::WeightsOnCard::Fit,
            WorkspacePolicyRepr::WEIGHTS_FIT,
            0,
        ),
    ] {
        let split = tenta_serving::placement::weights_split_of_reports(
            &report,
            &blocks,
            &working,
            1,
            window_shape,
            arena,
            ask,
            tenta_serving::placement::KvPoolSize::Whole,
            0,
        )
        .expect("the host's split");
        let directory = std::env::temp_dir();
        let (tier, _) = tenta_serving::placement::disk_tier_of_reports(
            "m",
            &report,
            &tenta_serving::placement::SystemMemory::read(),
            split,
            Some(&window),
            None,
            0,
            0,
            None,
            || tenta_serving::placement::SpillDirectory::resolve(Some(&directory)),
        )
        .expect("a disk tier")
        .expect("streams");
        assert_eq!(
            tier.host_ceiling(),
            window.window_bytes + window.resident_bytes
        );
        let host_resident = split
            .carved(tier.host_ceiling())
            .expect("room beside the window and the tail")
            .on_device();
        let backend = tiers::resident_ceiling(
            &policy(kind, value),
            &report,
            &blocks,
            &working,
            arena,
            tier.host_ceiling(),
        )
        .expect("a ceiling");
        assert_eq!(backend, host_resident, "{name}");
        if kind == WorkspacePolicyRepr::WEIGHTS_AT_MOST {
            assert_eq!(
                backend + tier.host_ceiling(),
                2 * gib,
                "{name}: the window and the tail are inside the ceiling"
            );
        } else {
            assert!(
                backend + tier.host_ceiling() + working.budgeted + report.driver_headroom
                    < report.device_free,
                "{name}: the cache the host reserved is left free"
            );
        }
    }
}

/// **A disk tier that could not be placed fails the load** (Q9 review L-4): once the arena placed
/// whole is given back for the tiered parts, a failure to place them leaves no arena, and the load
/// is poisoned rather than left waiting — every later write is refused as poisoned.
///
/// **Mutation.** Leave the load pending after the failure: the write is refused for another reason.
#[test]
fn a_tier_placement_that_failed_poisons_the_load() {
    let (manifest, records) = layered();
    let snapshot = a_snapshot(&manifest, DENSE);
    let admitted = admitted(&manifest, DENSE);
    let arena = vec![0_u8; usize::try_from(admitted.arena_bytes).expect("small")];
    let mut load: ModelLoad<Vec<u8>> = ModelLoad::begin(
        1,
        SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        1,
        2,
        &snapshot,
        admitted,
        Some(arena),
    );
    load.set_tiers_pending()
        .expect("the whole arena is given back");
    load.fail();
    assert!(load.poisoned());
    let (_, offset, bytes) = &records[0];
    assert!(matches!(
        load.write_chunk(COMPONENT_WEIGHTS, *offset, bytes, write_hash(bytes)),
        Err(AppleRefusal::ModelLoadPoisoned)
    ));
}

/// **A one-budget workspace's resident ceiling is a budget's of `P`** (ABI 50): `POOL_ONE_BUDGET`
/// over `P` leaves the weights what `POOL_FIT_BUDGET` over `P` leaves them, the host's one-memory
/// rule's `KvPoolSize::FitBudget(P)`, at every `P`.
///
/// **Mutation.** Map the new kind to the whole pool or to no pool: a ceiling moves and this fails.
#[test]
fn a_one_budget_workspace_leaves_the_weights_what_a_budget_does() {
    use crate::placement::{self, MetalPlacementFigures};
    use tenta_device::plugin::repr::{KvBlockBytesRepr, WorkspacePolicyRepr};
    let shape = a_dense_shape();
    let gib = 1_u64 << 30;
    let blocks = placement::kv_block_bytes(
        &shape,
        KvBlockBytesRepr::ENCODING_FP16,
        KvBlockBytesRepr::ENCODING_FP16,
    )
    .expect("a block");
    let working = placement::working_set(
        crate::placement::PoolMode::OneBudget,
        &shape,
        1024,
        1024,
        512,
        PAGE,
    )
    .expect("a working set");
    let figures = MetalPlacementFigures {
        working_set: Some(12 * gib),
        allocated: 12 * gib - 7 * gib / 2,
        page: Some(PAGE),
        kernel_reserve: Some(4_000 * PAGE),
    };
    let report = placement::report(&figures).expect("a report");
    let ceiling = |kind, p| {
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: kind,
            pool_reserved: 0,
            pool_value: p,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 1024,
            seats_reserved: 0,
            selected_context: 1024,
            prefill_chunk_tokens: 512,
        };
        tiers::resident_ceiling(&policy, &report, &blocks, &working, 4_368_000_000, 0)
            .expect("a ceiling")
    };
    for p in [gib / 2, gib, 2 * gib] {
        assert_eq!(
            ceiling(WorkspacePolicyRepr::POOL_ONE_BUDGET, p),
            ceiling(WorkspacePolicyRepr::POOL_FIT_BUDGET, p),
            "a budget of {p}"
        );
    }
    assert_ne!(
        ceiling(WorkspacePolicyRepr::POOL_ONE_BUDGET, gib / 2),
        ceiling(WorkspacePolicyRepr::POOL_ONE_BUDGET, 2 * gib),
        "the budget is read"
    );
}

/// **The backend charges a working set as the host does** (`tiers::charged_as_the_host_charges` against
/// `tenta_serving::placement::charged_working_set`): a budget figure past the bytes, one at the bytes and one under them.
///
/// **Mutation.** Add a granule an allocation to a budget figure past the bytes, or charge the budget figure where it is
/// under the bytes: the two differ and this fails.
#[test]
fn the_backend_charges_a_working_set_as_the_host_does() {
    for (bytes, budgeted) in [(1_000, 16_384), (16_384, 16_384), (20_000, 16_384)] {
        let working = WorkingSetRepr {
            struct_size: std::mem::size_of::<WorkingSetRepr>(),
            allocations: 3,
            bytes,
            budgeted,
            ..WorkingSetRepr::UNWRITTEN
        };
        assert_eq!(
            tiers::charged_as_the_host_charges(&working, 16_384),
            tenta_serving::placement::charged_working_set(&working, 16_384),
            "{bytes} bytes, {budgeted} budgeted"
        );
    }
}

/// **A profile whose engine reads its planes in place has no streaming window** (`tiers::refuse_streaming_a_resident_profile`):
/// the post-norm encoder and Gemma 4's program of the dense engine are refused `INVALID` by name before any load, every
/// other profile is not.
///
/// **Mutation.** Leave Gemma 4's profile out: its layers are given a window, written to a spill file, and the engine's cut
/// refuses the streamed run only after the arena was placed.
#[test]
fn a_resident_profiles_weights_are_refused_a_streaming_window() {
    assert!(tiers::refuse_streaming_a_resident_profile("amd-dense-native").is_ok());
    for (profile, words) in [
        (
            tenta_execution_artifact::POST_NORM_PROFILE_NAME,
            "streams none",
        ),
        (
            tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME,
            crate::refusal::STREAMED_GEMMA4,
        ),
    ] {
        let refusal = tiers::refuse_streaming_a_resident_profile(profile).expect_err(profile);
        assert_eq!(
            refusal.status(),
            tenta_device::plugin::status::Status::INVALID
        );
        assert!(refusal.to_string().contains(words), "{refusal}");
    }
}
