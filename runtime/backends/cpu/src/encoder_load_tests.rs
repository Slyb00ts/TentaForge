// =============================================================================
// File: encoder_load_tests.rs
// Description: Native CPU load lifecycle, exact duplicate uploads, original bindings and charged owner release controls using small real private allocations.
// Example: cargo test -p tenta-backend-cpu encoder_load::tests
// =============================================================================

use super::*;
use crate::{encoder_runtime, executor, host, matrix::CpuWorld};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::api::BindInfoRepr;
use tenta_device::plugin::repr::SeatContextRepr;
use tenta_device::plugin::repr::{ExecutionBufferRepr, ModelShapeRepr, SliceRepr};
use tenta_execution_artifact::{
    ManifestTensorDescriptor, RegionDescriptor, SectionDescriptor, SpanDescriptor, write_tree_hash,
};

pub(crate) struct CpuResidentFixture {
    pub device: DeviceHandle,
    pub context: ModelLoadContextRepr,
    pub snapshot: ModelSnapshotRepr,
    pub policy: WorkspacePolicyRepr,
    pub manifest: ExecutionManifest,
    pub bytes: Vec<u8>,
    pub weights: Vec<u8>,
    pub constants: Vec<u8>,
}

fn hash(name: &str) -> ContentHash {
    ContentHash::new(SchemaId::of_source(name).expect("schema"), [7; 32])
}

pub(crate) fn fixture(backend: &mut CpuBackend) -> CpuResidentFixture {
    let world = CpuWorld::fixed();
    let owner = backend
        .create(&world.create_info(1))
        .expect("create")
        .expect("owner");
    let device = backend
        .open_device(owner, world.physical_device, world.security)
        .expect("open");
    let source = SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 7,
        parent_incarnation: 1,
        row_id: 0,
        row_incarnation: 0,
        transport_incarnation: 1,
        operation_nonce: 0,
    };
    backend
        .residents_mut()
        .installations
        .insert(device.0.raw, source);
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: world.security,
        device_incarnation: device.generation(),
        source_operation: SourceOperationContext {
            row_id: 3,
            row_incarnation: 1,
            operation_nonce: 5,
            ..source
        },
    };
    let profile = resident_profiles()
        .expect("profiles")
        .iter()
        .find(|p| {
            p.decode_body()
                .is_ok_and(|b| b.profile_kind == ResidentProfileKind::LlamaBidirectional)
        })
        .expect("kind4");
    let (metadata, weights, mut constants) = crate::encoder::tests::literal();
    constants.resize(4096, 0);
    let shape = &metadata.shape;
    let shape = ModelShapeRepr {
        struct_size: std::mem::size_of::<ModelShapeRepr>(),
        layers: shape.layers as u64,
        hidden: shape.hidden as u64,
        feed_forward: shape.feed_forward as u64,
        query_heads: shape.query_heads as u64,
        kv_heads: shape.kv_heads as u64,
        head_dim: shape.head_dim as u64,
        kv_elements: shape.kv_elements as u64,
        rotary_dim: shape.rotary_dim as u64,
        rope_base_bits: shape.rope_base.to_bits(),
        epsilon_bits: shape.epsilon.to_bits(),
        context: shape.context as u64,
        vocabulary: shape.vocabulary as u64,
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
    };
    let h = ContentHashRepr::of(&hash("cpu-native-load-fixture")).expect("hash");
    let snapshot = ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: h,
        source_artifact_length: weights.len() as u64,
        profile: ProfileRefRepr::new(
            profile.name,
            profile.version,
            ContentHashRepr::of(&profile.body_hash).expect("body"),
            ContentHashRepr::of(&profile.schema_ref).expect("schema"),
        )
        .expect("profile"),
        shape_hash: h,
        shape,
        pinned_model_hash: h,
        pinned_processors_hash: h,
        pinned_configuration_hash: h,
        snapshot_hash: h,
    };
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 1,
        seats_reserved: 0,
        selected_context: 2,
        prefill_chunk_tokens: 2,
    };
    let mut tensors = metadata
        .sources
        .iter()
        .map(|s| {
            let component = if s.destination_span == 0 {
                &weights
            } else {
                &constants
            };
            let bytes = &component[s.destination_offset as usize
                ..(s.destination_offset + s.destination_length) as usize];
            ManifestTensorDescriptor {
                role: s.destination_span,
                name: s.name.clone(),
                dimensions: s.source_dimensions.clone(),
                encoding: s.destination_encoding,
                span: s.destination_span,
                offset: s.destination_offset,
                length: s.destination_length,
                alignment: s.destination_alignment,
                chunks: chunk_leaves(bytes),
                hash: hash("tentaforge-model-tensor"),
                provenance: "small lifecycle control; no frozen-profile numerical admission claim"
                    .to_owned(),
            }
        })
        .collect::<Vec<_>>();
    tensors.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    let manifest = ExecutionManifest {
        profile: profile.descriptor(),
        model_snapshot_hash: snapshot.snapshot_hash.to_hash().expect("hash"),
        binding_schema_id: decoder_binding().expect("binding").id,
        binding_schema_version: decoder_binding().expect("binding").version,
        binding_schema_hash: decoder_binding().expect("binding").hash,
        schedule_class: 1,
        schedule_hash: hash("tentaforge-execution-schedule"),
        spans: vec![
            SpanDescriptor {
                ordinal: 0,
                kind: 0,
                arena_offset: 0,
                length: weights.len() as u64,
                alignment: 256,
                hash: hash("tentaforge-model-span"),
            },
            SpanDescriptor {
                ordinal: 1,
                kind: 1,
                arena_offset: weights.len() as u64,
                length: constants.len() as u64,
                alignment: 256,
                hash: hash("tentaforge-model-span"),
            },
        ],
        tensors,
        sections: vec![SectionDescriptor {
            kind: 1,
            span: 1,
            offset: 3072,
            length: 1,
            alignment: 8,
            hash: hash("tentaforge-model-section"),
        }],
        regions: vec![
            RegionDescriptor {
                ordinal: 0,
                kind: 0,
                section_start: 0,
                section_count: 1,
                state_role: 1,
                hash: hash("tentaforge-execution-region"),
            },
            RegionDescriptor {
                ordinal: 1,
                kind: 1,
                section_start: 0,
                section_count: 1,
                state_role: 1,
                hash: hash("tentaforge-execution-region"),
            },
        ],
    }
    .with_derived_hashes()
    .expect("manifest");
    let bytes = manifest.encode().expect("encoded");
    CpuResidentFixture {
        device,
        context,
        snapshot,
        policy,
        manifest,
        bytes,
        weights,
        constants,
    }
}

pub(crate) fn admitted(
    backend: &mut CpuBackend,
    f: &CpuResidentFixture,
) -> ModelLoadWorkspacePairRepr {
    begin(
        backend,
        f.device,
        &f.context,
        &f.snapshot,
        &f.policy,
        &ContentHashRepr::of(&f.manifest.content_address().expect("address")).expect("hash"),
        &f.bytes,
    )
    .expect("begin small real arenas")
}

/// Tests: **the placement report's free on a machine whose `MemAvailable` falls by exactly what the device's ledger
/// backs** (64 GiB less the backed bytes, ADR-0016 amendment of 2026-11-17: the report is `MemAvailable` less the unbacked
/// promises), so the figure moves by the ledger alone and every reservation, backed or promised, takes it down once.
pub(crate) fn free(backend: &mut CpuBackend, device: DeviceHandle) -> u64 {
    let machine = 64_u64 << 30;
    let (_, backed) = backend.resident_memory_observation();
    let figures = crate::placement::PlacementFigures {
        total: Some(machine),
        available: Some(machine - backed),
        page: Some(crate::placement::page_bytes()),
        kernel_reserve: Some(64 << 20),
    };
    backend
        .placement_report(device, &figures)
        .expect("measured placement")
        .device_free
}

/// **A Piper voice's profile is computed** (ADR-0016 amendment of 2026-11-01): a `piper-vits` capability query answers the F32 constants (code 0)
/// alone, on the voice schedule (class 3), with no registry encoding.
#[test]
fn the_piper_voice_profile_is_computed() {
    let profile = resident_profiles()
        .expect("registered profiles")
        .iter()
        .find(|profile| profile.name == "piper-vits")
        .expect("the Piper profile");
    let reference = ProfileRefRepr::new(
        profile.name,
        profile.version,
        ContentHashRepr::of(&profile.body_hash).expect("profile body"),
        ContentHashRepr::of(&profile.schema_ref).expect("profile schema"),
    )
    .expect("registered profile reference");
    let row = capability(&reference).expect("a voice is computed");
    row.validate(&reference).expect("valid ABI capability row");
    assert_eq!(row.supported_encodings, 1 << 0);
    assert_eq!(row.supported_registry_encodings, [0_u64; 8]);
    assert_eq!(row.supported_schedule_classes, 1 << 3);
}

/// **The vision tower's profile is computed** (ADR-0016 amendment of 2026-11-01, ADR-0065): a
/// `qwen3vl-vision-tower` capability query answers the `BF16` row-major planes (code 1) and the F32
/// constants (code 0) on the Whisper encoder's schedule class, and nothing else: the `Q8_0` and
/// `F16` matrices of the other mmproj files are no destination of this profile version.
#[test]
fn the_vision_tower_profile_is_computed_from_bf16_planes() {
    let profile = resident_profiles()
        .expect("registered profiles")
        .iter()
        .find(|profile| profile.name == "qwen3vl-vision-tower")
        .expect("the vision tower profile");
    let reference = ProfileRefRepr::new(
        profile.name,
        profile.version,
        ContentHashRepr::of(&profile.body_hash).expect("profile body"),
        ContentHashRepr::of(&profile.schema_ref).expect("profile schema"),
    )
    .expect("registered profile reference");
    let row = capability(&reference).expect("the tower is computed");
    row.validate(&reference).expect("a valid capability row");
    assert_eq!(row.supported_encodings, (1 << 0) | (1 << 1));
    assert_eq!(row.supported_registry_encodings, [0_u64; 8]);
    assert_eq!(row.supported_schedule_classes, 1 << 2);
    for code in 0..576 {
        assert_eq!(
            row.advertises(code),
            matches!(code, 0 | 1),
            "destination {code}"
        );
    }
}

#[test]
fn model_loading_capabilities_advertise_only_the_profile_computed_destinations() {
    for profile in resident_profiles().expect("registered profiles") {
        let reference = ProfileRefRepr::new(
            profile.name,
            profile.version,
            ContentHashRepr::of(&profile.body_hash).expect("profile body"),
            ContentHashRepr::of(&profile.schema_ref).expect("profile schema"),
        )
        .expect("registered profile reference");
        let kind = profile.decode_body().expect("profile kind").profile_kind;
        if !matches!(
            kind,
            ResidentProfileKind::Qwen3Dense
                | ResidentProfileKind::LlamaBidirectional
                | ResidentProfileKind::GemmaEmbedding2
                | ResidentProfileKind::WhisperEncoderDecoder
                | ResidentProfileKind::QwenVisionTower
                | ResidentProfileKind::Qwen35Hybrid
                | ResidentProfileKind::DenseNative
                | ResidentProfileKind::PiperVits
                | ResidentProfileKind::PostNormEncoder
                | ResidentProfileKind::Gemma4Text
        ) {
            assert_eq!(
                capability(&reference)
                    .expect_err("uncomputed profile")
                    .status(),
                Status::UNSUPPORTED
            );
            continue;
        }
        let row = capability(&reference).expect("computed profile capability");
        row.validate(&reference).expect("valid ABI capability row");
        // Whisper (TF-P02-118): fp16 row-major planes and F32 constants on the speech schedule.
        if kind == ResidentProfileKind::WhisperEncoderDecoder {
            assert_eq!(row.supported_encodings, (1 << 0) | (1 << 2));
            assert_eq!(row.supported_registry_encodings, [0_u64; 8]);
            assert_eq!(row.supported_schedule_classes, 1 << 2);
            continue;
        }
        // A Piper voice: F32 constants alone, on the voice schedule (class 3).
        if kind == ResidentProfileKind::PiperVits {
            assert_eq!(row.supported_encodings, 1 << 0);
            assert_eq!(row.supported_registry_encodings, [0_u64; 8]);
            assert_eq!(row.supported_schedule_classes, 1 << 3);
            continue;
        }
        // The dense decoder (TF-P02-104 D1): row-major `Q4_K` (3) and `Q6_K` (4) planes and F32 constants, on the dense schedule (class 0).
        if kind == ResidentProfileKind::DenseNative {
            assert_eq!(row.supported_encodings, (1 << 0) | (1 << 3) | (1 << 4));
            assert_eq!(row.supported_registry_encodings, [0_u64; 8]);
            assert_eq!(row.supported_schedule_classes, 1 << 0);
            continue;
        }
        // Gemma 4's text decoder (ADR-0016 amendment of 2026-12-02): its file's `F32`, `F16`, `Q6_K` and, in the registry's
        // words, `Q4_0` (108), on the mixed schedule (class 1).
        if kind == ResidentProfileKind::Gemma4Text {
            assert_eq!(row.supported_encodings, (1 << 0) | (1 << 2) | (1 << 4));
            assert_eq!(row.supported_schedule_classes, 1 << 1);
            for code in 0..576 {
                assert_eq!(
                    row.advertises(code),
                    matches!(code, 0 | 2 | 4 | 108),
                    "destination {code}"
                );
            }
            continue;
        }
        // The vision tower (ADR-0065): BF16 row-major planes and F32 constants, same schedule.
        if kind == ResidentProfileKind::QwenVisionTower {
            assert_eq!(row.supported_encodings, (1 << 0) | (1 << 1));
            assert_eq!(row.supported_registry_encodings, [0_u64; 8]);
            assert_eq!(row.supported_schedule_classes, 1 << 2);
            continue;
        }
        assert_eq!(row.supported_schedule_classes, 1 << 1);
        // The post-norm cross-encoder (ADR-0043 amendment of 2026-12-01): every tensor F32 as released, nothing else.
        if kind == ResidentProfileKind::PostNormEncoder {
            assert_eq!(row.supported_encodings, 1 << 0);
            assert_eq!(row.supported_registry_encodings, [0_u64; 8]);
            continue;
        }
        // The Qwen3.5 hybrid (TF-P02-104 slice 1): its interleaved `Q8_0`, `Q4_K`, `Q6_K` and
        // `Q5_K` blocks and its F32 constants, nothing else (no row-major `Q4_K` table, no affine).
        if kind == ResidentProfileKind::Qwen35Hybrid {
            assert_eq!(
                row.supported_encodings,
                (1 << 0) | (1 << 6) | (1 << 7) | (1 << 8)
            );
            assert_eq!(
                row.supported_registry_encodings,
                [1_u64 << 57, 0, 0, 0, 0, 0, 0, 0]
            );
            for code in 0..576 {
                assert_eq!(
                    row.advertises(code),
                    matches!(code, 0 | 6 | 7 | 8 | 121),
                    "destination {code}"
                );
            }
            continue;
        }
        let gemma = kind == ResidentProfileKind::GemmaEmbedding2;
        let qwen3 = kind == ResidentProfileKind::Qwen3Dense;
        // The registry words: `Q5_K` (121) and MLX affine for the dense `qwen3` profile and the
        // Gemma text encoder, whose K-quant and MLX files the CPU reads (TF-P02-089, TF-P02-137).
        let mut expected = [0_u64; 8];
        if qwen3 || gemma {
            for code in [
                tenta_core_types::encoding_code::Q5_K_RESIDENT,
                tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT,
            ] {
                let (word, bit) = tenta_core_types::encoding_code::registry_capability_bit(code)
                    .expect("a registry bit");
                expected[word] |= 1 << bit;
            }
        }
        assert_eq!(row.supported_registry_encodings, expected);
        assert_eq!(
            row.supported_encodings,
            if gemma {
                (1 << 0) | (1 << 3) | (1 << 6) | (1 << 7) | (1 << 8)
            } else if qwen3 {
                (1 << 0) | (1 << 6) | (1 << 8)
            } else {
                (1 << 0) | (1 << 6)
            }
        );
        for code in 0..576 {
            assert_eq!(
                row.advertises(code),
                matches!(code, 0 | 6)
                    || (gemma && matches!(code, 3 | 7 | 8 | 121 | 185))
                    || (qwen3 && matches!(code, 8 | 121 | 185)),
                "profile={} destination={code}",
                profile.name
            );
        }
        let mut foreign = reference;
        foreign.body_hash.digest[0] ^= 1;
        assert_eq!(
            capability(&foreign)
                .expect_err("unknown profile body")
                .status(),
            Status::INVALID
        );
    }
}

pub(crate) fn upload_history_lower_bound(
    backend: &CpuBackend,
    pair: &ModelLoadWorkspacePairRepr,
) -> usize {
    backend.residents().loads[&pair.load.0.raw].committed.len()
        * std::mem::size_of::<((u32, u64), (usize, ContentHashRepr))>()
}

#[test]
fn exact_duplicate_uploads_are_stable_but_conflicts_drop_staging_before_idempotent_abort() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut backend = executor::backend();
    let f = fixture(&mut backend);
    let before = free(&mut backend, f.device);
    let pair = admitted(&mut backend, &f);
    let held = free(&mut backend, f.device);
    assert!(held < before);
    let tensor = f
        .manifest
        .tensors
        .iter()
        .find(|t| t.span == 0)
        .expect("weight tensor");
    let bytes = &f.weights[tensor.offset as usize..(tensor.offset + tensor.length) as usize];
    let hash = ContentHashRepr::of(
        &write_tree_hash(bytes.len() as u64, &chunk_leaves(bytes)).expect("tree"),
    )
    .expect("hash");
    write(
        &mut backend,
        pair.load,
        &f.context,
        COMPONENT_WEIGHTS,
        tensor.offset,
        bytes,
        &hash,
    )
    .expect("first");
    write(
        &mut backend,
        pair.load,
        &f.context,
        COMPONENT_WEIGHTS,
        tensor.offset,
        bytes,
        &hash,
    )
    .expect("exact duplicate");
    assert_eq!(free(&mut backend, f.device), held);
    for component in [COMPONENT_CONSTANTS, COMPONENT_METADATA] {
        let bytes = if component == COMPONENT_CONSTANTS {
            &f.constants[..1024]
        } else {
            &[0][..]
        };
        let hash = ContentHashRepr::of(&chunk_hash(bytes).expect("flat")).expect("hash");
        write(
            &mut backend,
            pair.load,
            &f.context,
            component,
            0,
            bytes,
            &hash,
        )
        .expect("first flat");
        write(
            &mut backend,
            pair.load,
            &f.context,
            component,
            0,
            bytes,
            &hash,
        )
        .expect("duplicate flat");
    }
    let error = write(
        &mut backend,
        pair.load,
        &f.context,
        COMPONENT_WEIGHTS,
        tensor.offset,
        &[1],
        &hash,
    )
    .expect_err("conflict");
    assert_eq!(error.status(), Status::INVALID);
    let row = &backend.residents().loads[&pair.load.0.raw];
    assert!(
        row.poisoned
            && row.weights.is_empty()
            && row.constants.capacity() == 0
            && row.metadata.capacity() == 0
            && row.constant_written.capacity() == 0
    );
    assert!(free(&mut backend, f.device) > held);
    abort(&mut backend, pair.load, pair.workspace, &f.context).expect("abort");
    let returned = free(&mut backend, f.device);
    assert_eq!(
        before - returned,
        crate::placement::page_bytes(),
        "only bounded acknowledgment remains charged"
    );
    abort(&mut backend, pair.load, pair.workspace, &f.context).expect("repeat abort");
    assert_eq!(free(&mut backend, f.device), returned);
    drop(backend);
    host::reset();
}

#[test]
fn incomplete_seal_poison_and_preseal_workspace_release_preserve_distinct_frontiers() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut backend = executor::backend();
    let f = fixture(&mut backend);
    let pair = admitted(&mut backend, &f);
    let held = free(&mut backend, f.device);
    let error = release(
        &mut backend,
        pair.workspace.0.raw,
        &f.context,
        true,
        pair.workspace.generation(),
    )
    .expect_err("loading workspace cannot release");
    assert_eq!(error.status(), Status::INVALID);
    assert_eq!(free(&mut backend, f.device), held);
    assert!(!backend.residents().loads[&pair.load.0.raw].workspace_released);
    let error = seal(&mut backend, pair.load, pair.workspace, &f.context).expect_err("incomplete");
    assert_eq!(error.status(), Status::INVALID);
    assert!(backend.residents().loads[&pair.load.0.raw].poisoned);
    assert!(
        backend.residents().loads[&pair.load.0.raw]
            .weights
            .is_empty()
    );
    abort(&mut backend, pair.load, pair.workspace, &f.context).expect("abort poisoned");
    drop(backend);
    host::reset();
}

pub(crate) fn sealed(
    backend: &mut CpuBackend,
    f: &CpuResidentFixture,
) -> (ModelLoadWorkspacePairRepr, ModelHandle) {
    let pair = admitted(backend, f);
    let model = seal_installed(backend, f, &pair).expect("installed and settled as the seal does");
    (pair, model)
}

/// **The fixture's weights written and its program installed as the seal installs one** (the literal's shape is no admitted
/// architecture, so its metadata cannot reach the encoder seal): the program in the load plan's compute mode, an
/// integer-only model's decoded plane cut to the head's row, and the reservation re-cut and settled by the seal's own
/// `program_need`, `recut` and `settle_workspace`; a settlement the ledger refuses is answered and nothing installed.
pub(crate) fn seal_installed(
    backend: &mut CpuBackend,
    f: &CpuResidentFixture,
    pair: &ModelLoadWorkspacePairRepr,
) -> Result<ModelHandle, CpuResidentError> {
    for tensor in f.manifest.tensors.iter().filter(|t| t.span == 0) {
        let bytes = &f.weights[tensor.offset as usize..(tensor.offset + tensor.length) as usize];
        let hash = ContentHashRepr::of(
            &write_tree_hash(bytes.len() as u64, &chunk_leaves(bytes)).expect("tree"),
        )
        .expect("hash");
        write(
            backend,
            pair.load,
            &f.context,
            COMPONENT_WEIGHTS,
            tensor.offset,
            bytes,
            &hash,
        )
        .expect("authenticated literal Q8 upload");
    }
    let (metadata, _, constants) = crate::encoder::tests::literal();
    let mut program = CpuEncoderProgram::new(
        ResidentProfileKind::LlamaBidirectional,
        metadata,
        &constants,
    )
    .expect("private literal plan");
    program.compute = crate::encoder_int::Compute::of_load(
        backend.residents().loads[&pair.load.0.raw]
            .precision
            .as_ref()
            .and_then(|chosen| chosen.compute),
    );
    // an integer-only model's decoded-plane scratch is the head's row (the real seal's rule)
    program.cut_decoded_scratch().expect("planes");
    // the seal's prepared tiles: the begin's promise, backed whole
    let prepared_charge = backend.residents().loads[&pair.load.0.raw].prepared_charge;
    if prepared_charge > 0 {
        program.prepared = Some(Arc::new(crate::encoder_int::PreparedWeights::new(
            prepared_charge,
        )));
    }
    // one request scratch for each request the load runs at once (the real seal's rule)
    let scratches: Vec<CpuEncoderScratch> = (0..crate::encoder_sizing::request_scratches(
        crate::placement::pool_mode(&f.policy),
        f.policy.seats,
    ))
        .map(|_| CpuEncoderScratch::new(&program, 2, 2).expect("actual buffers"))
        .collect();
    let backed = scratches
        .iter()
        .map(|scratch| {
            scratch
                .charged_bytes(crate::placement::page_bytes())
                .expect("charge")
        })
        .sum::<u64>();
    let vector_charge = charge(
        (program.plan.vector_values.capacity() * 4) as u64,
        crate::placement::page_bytes(),
    )
    .expect("vector charge");
    // the seal's own re-cut of the reservation to the program's allocations, and its settlement
    let row = &backend.residents().loads[&pair.load.0.raw];
    let (_, need) =
        program_need(&program, row, crate::placement::page_bytes()).expect("the program's need");
    let cut = recut(
        row.workspace_reserved,
        need,
        row.prepared_wanted.saturating_sub(row.prepared_charge),
    );
    settle_workspace(
        backend,
        pair.load.0.raw,
        need,
        cut,
        (backed, vector_charge + prepared_charge + cut.moved),
    )?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&pair.load.0.raw)
        .expect("load");
    row.program = Some(Arc::new(program));
    row.scratches = scratches;
    // the seal's own release of the constants span once the program holds its vectors
    release_constants(backend, pair.load.0.raw)?;
    let (model, generation) = backend.raw_for_graph();
    backend
        .residents_mut()
        .loads
        .get_mut(&pair.load.0.raw)
        .expect("load")
        .model = Some(model);
    backend
        .residents_mut()
        .models
        .insert(model, pair.load.0.raw);
    assert_eq!(
        seal(backend, pair.load, pair.workspace, &f.context).expect("seal replay"),
        ModelHandle::new(model, generation)
    );
    Ok(ModelHandle::new(model, generation))
}

/// **A sealed load holds its constants once** (the memory contract's C1.1 and C5,
/// `evidence/TF-P02-104/cpu-working-set-parts-20261116.md`, "The constants held once" and "The encoders, the tower and the
/// voice hold their constants once"): the constants span and its coverage map are given back; the arena's charge is the
/// weights span's; the model's backing is that, what the seal copied out of the span (`copied`, page charged) and its prepared
/// weights; its reservation is the weights, the begin's bookkeeping promise less the coverage map's share, and the prepared
/// weights. Answers what the span gave back: its charge (reserved and backed) and the map's share (reserved).
pub(crate) fn assert_constants_held_once(
    row: &CpuResidentLoad,
    copied: u64,
    what: &str,
) -> (u64, u64) {
    let page = crate::placement::page_bytes();
    let span = |ordinal| {
        row.manifest
            .spans
            .iter()
            .find(|span| span.ordinal == ordinal)
            .map_or(0, |span| span.length)
    };
    let (weights, constants) = (span(0), span(1));
    assert_eq!(
        (row.constants.capacity(), row.constant_written.capacity()),
        (0, 0),
        "{what}: the constants span and its coverage map are given back at the seal"
    );
    let arena = charge(weights, page).expect("a charge");
    assert_eq!(
        row.arena_charge, arena,
        "{what}: the arena's charge is the weights span's"
    );
    assert_eq!(
        row.model_backed,
        arena + copied + row.prepared_charge,
        "{what}: the model holds its weights arena, what its seal copied and its prepared weights"
    );
    let encoded = row.manifest.encode().expect("encoded").len() as u64;
    let promise = charge(
        bookkeeping_bytes(encoded, row.metadata.len() as u64, constants).expect("bookkeeping"),
        page,
    )
    .expect("a charge");
    let share = coverage_share(constants, page);
    assert_eq!(
        row.model_reserved,
        arena + promise - share + row.prepared_charge,
        "{what}: the model reserves its weights, its bookkeeping promise less the coverage map's share, and its prepared \
         weights"
    );
    (charge(constants, page).expect("a charge"), share)
}

/// **A sealed text encoder holds its constants once** (model-free, the fixture through the seal's own settlement and
/// release): the program's vector arena is held at its length, the constants span and its coverage map are given back with
/// the span's charge and the map's share of the promise, and the CPU's ledger holds the record's figures, nothing of them.
/// Every other fixture test seals through the same helper and then encodes, binds or replays the seal, so nothing reads the
/// span after the seal.
///
/// **Mutation caught:** the span or its coverage map kept, its charge not given back to the ledger or given back twice, the
/// vector arena held past its length.
#[test]
fn a_sealed_text_encoder_holds_its_constants_once() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut backend = executor::backend();
    let f = fixture(&mut backend);
    let pair = admitted(&mut backend, &f);
    let raw = pair.load.0.raw;
    // the same program the helper installs, so the copied figure is the seal's
    let (metadata, _, constants) = crate::encoder::tests::literal();
    let program = CpuEncoderProgram::new(
        ResidentProfileKind::LlamaBidirectional,
        metadata,
        &constants,
    )
    .expect("private literal plan");
    assert_eq!(
        program.plan.vector_values.capacity(),
        program.plan.vector_values.len(),
        "the vector arena is held at its length"
    );
    let copied = charge(
        (program.plan.vector_values.len() * 4) as u64,
        crate::placement::page_bytes(),
    )
    .expect("a charge");
    let model = seal_installed(&mut backend, &f, &pair).expect("sealed");
    let row = &backend.residents().loads[&raw];
    let (span, share) = assert_constants_held_once(row, copied, "text-encoder fixture");
    // the fixture's constants are 4,096 bytes: where the machine's page is larger (16 KiB on Apple silicon) the
    // coverage map has no whole page to give back
    assert!(
        span > 0 && (share > 0 || crate::placement::page_bytes() > 4096),
        "the fixture carries a page of constants and more, or less than one page of this machine's"
    );
    // the ledger holds the model's and the workspace's figures, nothing of the span or its map
    assert_eq!(
        backend.resident_memory_observation(),
        (
            row.model_reserved + row.workspace_reserved,
            row.model_backed + row.workspace_backed
        ),
        "the ledger is the record's"
    );
    release_both(&mut backend, &f, &pair, &model);
    drop(backend);
    host::reset();
}

#[test]
fn sealed_replay_and_bound_executable_pin_parameters_workspace_and_ordinary_buffers() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut backend = executor::backend();
    let f = fixture(&mut backend);
    let (pair, model_handle) = sealed(&mut backend, &f);
    let model = model_handle.0.raw;
    let generation = model_handle.generation();
    let exe = encoder_runtime::compile(&mut backend, f.device).expect("compile native");
    let a = backend.alloc(f.device, 16).expect("input");
    let b = backend.alloc(f.device, 512).expect("output");
    let rows = [
        ExecutionBufferRepr {
            allocation: a,
            offset: 0,
            length: 16,
            slot: 0,
            access: ExecutionBufferRepr::ACCESS_READ,
        },
        ExecutionBufferRepr {
            allocation: b,
            offset: 0,
            length: 512,
            slot: 1,
            access: ExecutionBufferRepr::ACCESS_WRITE,
        },
    ];
    let info = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: ProfileRefRepr::new(
            "decoder",
            1,
            ContentHashRepr::ZERO,
            ContentHashRepr::ZERO,
        )
        .expect("binding sentinel"),
        carries_exact_requirement: 0,
        security: f.context.security,
        allocations: SliceRepr::empty(),
    };
    let mut wrong = info;
    wrong.security.tenant += 1;
    assert_eq!(
        encoder_runtime::bind(&mut backend, exe, &wrong, &rows)
            .expect_err("foreign security")
            .status(),
        Status::INVALID
    );
    wrong = info;
    wrong.constraint_profile.version += 1;
    assert_eq!(
        encoder_runtime::bind(&mut backend, exe, &wrong, &rows)
            .expect_err("foreign profile")
            .status(),
        Status::INVALID
    );
    let mut invalid = rows;
    invalid[1].offset = 512;
    assert_eq!(
        encoder_runtime::bind(&mut backend, exe, &info, &invalid)
            .expect_err("range")
            .status(),
        Status::INVALID
    );
    encoder_runtime::bind(&mut backend, exe, &info, &rows).expect("real legal two-row binding");
    assert!(
        backend.free(f.device, a).is_err(),
        "live binding pins ordinary allocation"
    );
    backend
        .residents_mut()
        .executables
        .get_mut(&exe.0.raw)
        .expect("exe")
        .model = Some((model, pair.workspace.0.raw));
    let held = free(&mut backend, f.device);
    release(&mut backend, model, &f.context, false, generation).expect("release host model");
    release(
        &mut backend,
        pair.workspace.0.raw,
        &f.context,
        true,
        generation,
    )
    .expect("release host workspace");
    assert_eq!(
        free(&mut backend, f.device),
        held,
        "internal references pin both arenas"
    );
    assert!(
        !backend.residents().loads[&pair.load.0.raw]
            .weights
            .is_empty()
    );
    backend.residents_mut().executables.remove(&exe.0.raw);
    collect_released(&mut backend).expect("internal reference retired");
    assert!(!backend.residents().loads.contains_key(&pair.load.0.raw));
    assert_eq!(
        release(&mut backend, model, &f.context, false, generation)
            .expect_err("terminal release")
            .status(),
        Status::ALREADY_RELEASED
    );
    assert_eq!(
        seal(&mut backend, pair.load, pair.workspace, &f.context)
            .expect_err("terminal replay")
            .status(),
        Status::ALREADY_RELEASED
    );
    backend.free(f.device, a).expect("unpinned input");
    backend.free(f.device, b).expect("unpinned output");
    drop(backend);
    host::reset();
}

#[test]
fn retained_parameter_vectors_are_backed_and_refunded_at_each_actual_owner_frontier() {
    let _lock = host::plugin_lock();
    for workspace_first in [false, true] {
        host::reset();
        let mut backend = executor::backend();
        let f = fixture(&mut backend);
        let (pair, model) = sealed(&mut backend, &f);
        let row = &backend.residents().loads[&pair.load.0.raw];
        let program = row.program.as_ref().expect("program");
        let page = crate::placement::page_bytes();
        // the constants span went back at the seal: the model holds its weights and the copied vectors
        let raw_parameters = charge(f.weights.len() as u64, page).expect("weights");
        let vector_bytes = (program.plan.vector_values.capacity() * 4) as u64;
        let vectors = vector_bytes.div_ceil(page) * page + row.prepared_charge;
        assert!(vectors > 0);
        assert_eq!(row.model_backed, raw_parameters + vectors);
        let workspace = row.workspace_backed;
        let observed = backend.resident_memory_observation();
        assert_eq!(observed.1, raw_parameters + vectors + workspace);
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: f.context.security,
            device_incarnation: f.context.device_incarnation,
            model,
            workspace: pair.workspace,
            slot: 0,
            reserved: 0,
        };
        let ledger = encoder_runtime::ledger(&backend, &seat).expect("actual ledger");
        assert_eq!(ledger.weights, raw_parameters + vectors);
        assert_eq!(ledger.weights_on_card, raw_parameters + vectors);
        assert_eq!(ledger.live_card, observed.1);
        if workspace_first {
            release(
                &mut backend,
                pair.workspace.0.raw,
                &f.context,
                true,
                pair.workspace.generation(),
            )
            .expect("workspace first");
            let row = &backend.residents().loads[&pair.load.0.raw];
            assert!(row.scratches.is_empty());
            assert!(row.program.is_some());
            assert_eq!(row.model_backed, raw_parameters + vectors);
            assert_eq!(
                backend.resident_memory_observation().1,
                raw_parameters + vectors
            );
            release(
                &mut backend,
                model.0.raw,
                &f.context,
                false,
                model.generation(),
            )
            .expect("model second");
        } else {
            release(
                &mut backend,
                model.0.raw,
                &f.context,
                false,
                model.generation(),
            )
            .expect("model first");
            let row = &backend.residents().loads[&pair.load.0.raw];
            assert!(row.program.is_none());
            assert!(row.weights.is_empty());
            assert!(row.constants.is_empty());
            assert_eq!(row.model_backed, 0);
            assert_eq!(
                backend.resident_memory_observation(),
                (observed.0 - raw_parameters - vectors, workspace)
            );
            release(
                &mut backend,
                pair.workspace.0.raw,
                &f.context,
                true,
                pair.workspace.generation(),
            )
            .expect("workspace second");
        }
        assert!(!backend.residents().loads.contains_key(&pair.load.0.raw));
        let ack = backend.residents().retired[&pair.load.0.raw].charge;
        assert_eq!(backend.resident_memory_observation(), (ack, 0));
        drop(backend);
    }
    host::reset();
}

#[test]
fn affine_codes_on_a_kind_whose_product_reads_none_are_refused_at_begin_without_resource_effects() {
    // Registry code 185 names the MLX affine family, which the CPU computes for the qwen3 and
    // EmbeddingGemma encoders only (ADR-0070: the product table's row, never a pinned release). The
    // fixture is the bidirectional Llama, whose product reads no affine code.
    let _lock = host::plugin_lock();
    host::reset();
    let mut backend = executor::backend();
    let f = fixture(&mut backend);
    let mut manifest = f.manifest.clone();
    manifest
        .tensors
        .iter_mut()
        .find(|t| t.span == 0)
        .expect("weight tensor")
        .encoding = 185;
    let manifest = manifest.with_derived_hashes().expect("manifest");
    let bytes = manifest.encode().expect("encoded");
    let address = ContentHashRepr::of(&manifest.content_address().expect("address")).expect("hash");
    let before = free(&mut backend, f.device);
    let refusal = begin(
        &mut backend,
        f.device,
        &f.context,
        &f.snapshot,
        &f.policy,
        &address,
        &bytes,
    )
    .expect_err("affine codes on the Llama encoder");
    assert_eq!(refusal.status(), Status::INVALID);
    assert!(
        refusal
            .reason
            .contains("qwen3 and EmbeddingGemma encoders only"),
        "{}",
        refusal.reason
    );
    assert_eq!(free(&mut backend, f.device), before);
    assert!(backend.residents().loads.is_empty());
}

/// **The routed-stream profile is refused by name** (ADR-0068 section 13.4): a capability query
/// for `qwen4-exp` and a begin whose snapshot carries a residual-stream block each answer
/// `UNSUPPORTED` with a reason naming the profile, its kind and its schedule class, before any
/// resource is touched.
///
/// **Mutation caught:** the name test dropped (the query falls to "not registered", `INVALID`),
/// or the stream block let through to an engine that reads no stream.
#[test]
fn the_routed_stream_profile_is_refused_by_name() {
    let _lock = host::plugin_lock();
    host::reset();
    let named = |refusal: &CpuResidentError| {
        refusal.status() == Status::UNSUPPORTED
            && refusal.reason.contains("qwen4-exp")
            && refusal.reason.contains("kind 14")
            && refusal.reason.contains("schedule class 5")
    };
    let reference = ProfileRefRepr::new(
        tenta_device::plugin::repr::stream_profile::NAME,
        1,
        ContentHashRepr::of(&hash("profile-body")).expect("body"),
        ContentHashRepr::of(&hash("profile-schema")).expect("schema"),
    )
    .expect("a reference");
    let refusal = capability(&reference).expect_err("no engine computes it");
    assert!(named(&refusal), "{}", refusal.reason);

    let mut backend = executor::backend();
    let f = fixture(&mut backend);
    let mut snapshot = f.snapshot;
    snapshot.shape.layers = 48;
    snapshot.shape.stream = tenta_device::plugin::repr::StreamShapeRepr {
        stream_present: 1,
        branches: 4,
        branch_rank: 320,
        index_heads: 4,
        index_kv_heads: 1,
        index_head_dim: 128,
        index_budget: 2048,
        index_block: 4,
        table_layer: 1,
        table_rows: 320_001_536,
        table_width: 160,
        table_heads: 16,
        table_conv_kernel: 4,
        table_conv_dilation: 3,
        draft_layers: 1,
        reserved: 0,
    };
    let before = free(&mut backend, f.device);
    let refusal = begin(
        &mut backend,
        f.device,
        &f.context,
        &snapshot,
        &f.policy,
        &ContentHashRepr::of(&f.manifest.content_address().expect("address")).expect("hash"),
        &f.bytes,
    )
    .expect_err("a stream shape has no engine here");
    assert!(named(&refusal), "{}", refusal.reason);
    assert_eq!(free(&mut backend, f.device), before);
    assert!(backend.residents().loads.is_empty());
}

/// **Gemma 4's text decoder is admitted on the CPU, in its file's encodings** (ADR-0016 amendment of 2026-12-02, the
/// oracle of slice 3): its registered `gemma4-text` profile (kind 16) answers a load capability of `F32`, `F16` and
/// `Q6_K` codes and the registry's `Q4_0`, on the mixed schedule (class 1); nothing turned into another quantization.
///
/// **Mutation caught:** the kind left out of `computes` (the generic refusal), the `Q4_0` registry bit or the `F16` code
/// dropped, the dense decoder's schedule class answered for it.
#[test]
fn the_gemma4_text_profile_is_admitted_in_its_files_encodings() {
    let profile = tenta_execution_artifact::resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME)
        .expect("the gemma4-text profile");
    let reference = ProfileRefRepr::new(
        profile.name,
        profile.version,
        ContentHashRepr::of(&profile.body_hash).expect("body"),
        ContentHashRepr::of(&profile.schema_ref).expect("schema"),
    )
    .expect("a reference");
    let answer = capability(&reference).expect("the CPU oracle computes it");
    assert_eq!(answer.supported_encodings, (1 << 0) | (1 << 2) | (1 << 4));
    assert_eq!(answer.supported_schedule_classes, 1 << 1);
    let (word, bit) = tenta_core_types::encoding_code::registry_capability_bit(
        tenta_core_types::encoding_code::Q4_0_SOURCE,
    )
    .expect("a registry source");
    assert_ne!(answer.supported_registry_encodings[word] & (1 << bit), 0);
}

/// Cycles per control: more than the 64-slot table, bounded.
const CYCLES: usize = 150;

fn begin_again(
    backend: &mut CpuBackend,
    f: &CpuResidentFixture,
) -> Result<ModelLoadWorkspacePairRepr, CpuResidentError> {
    begin(
        backend,
        f.device,
        &f.context,
        &f.snapshot,
        &f.policy,
        &ContentHashRepr::of(&f.manifest.content_address().expect("address")).expect("hash"),
        &f.bytes,
    )
}

fn release_both(
    backend: &mut CpuBackend,
    f: &CpuResidentFixture,
    pair: &ModelLoadWorkspacePairRepr,
    model: &ModelHandle,
) {
    release(backend, model.0.raw, &f.context, false, model.generation()).expect("model");
    release(
        backend,
        pair.workspace.0.raw,
        &f.context,
        true,
        pair.workspace.generation(),
    )
    .expect("workspace");
}

#[test]
fn aborted_slots_recycle_past_the_table_bound_and_stale_handles_never_reach_a_new_owner() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut backend = executor::backend();
    let f = fixture(&mut backend);
    let first = admitted(&mut backend, &f);
    abort(&mut backend, first.load, first.workspace, &f.context).expect("first abort");
    let mut last = first;
    for _ in 0..CYCLES {
        last = begin_again(&mut backend, &f).expect("a full table recycles its oldest slot");
        abort(&mut backend, last.load, last.workspace, &f.context).expect("abort");
        assert!(
            backend.residents().loads.len() + backend.residents().retired.len() <= RESIDENT_SLOTS
        );
        assert!(backend.residents().workspaces.len() <= RESIDENT_SLOTS);
    }
    assert!(last.load.0.raw > first.load.0.raw);
    // The oldest handle was recycled: it names nothing, and the newest keeps its exact answer.
    let stale = abort(&mut backend, first.load, first.workspace, &f.context)
        .expect_err("stale handle after reclamation");
    assert_eq!(stale.status(), Status::INVALID);
    abort(&mut backend, last.load, last.workspace, &f.context).expect("stable newest abort");
    let live = begin_again(&mut backend, &f).expect("begin after replay");
    assert!(live.load.0.raw > last.load.0.raw);
    assert!(
        abort(&mut backend, first.load, first.workspace, &f.context).is_err(),
        "a stale handle never reaches the new owner"
    );
    assert!(backend.residents().loads.contains_key(&live.load.0.raw));
    abort(&mut backend, live.load, live.workspace, &f.context).expect("abort live");
    drop(backend);
    host::reset();
}

#[test]
fn refused_seals_and_released_models_recycle_and_live_rows_are_never_reclaimed() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut backend = executor::backend();
    let f = fixture(&mut backend);
    // One live sealed model and one loading load stay held for the whole run.
    let (pinned_pair, pinned_model) = sealed(&mut backend, &f);
    let loading = admitted(&mut backend, &f);
    for round in 0..CYCLES {
        if round % 2 == 0 {
            let pair = admitted(&mut backend, &f);
            let refusal = seal(&mut backend, pair.load, pair.workspace, &f.context)
                .expect_err("incomplete seal is refused");
            assert_eq!(refusal.status(), Status::INVALID);
            abort(&mut backend, pair.load, pair.workspace, &f.context).expect("abort poisoned");
        } else {
            let (pair, model) = sealed(&mut backend, &f);
            release_both(&mut backend, &f, &pair, &model);
            assert!(backend.residents().retired.contains_key(&pair.load.0.raw));
        }
    }
    let residents = backend.residents();
    assert!(residents.loads.contains_key(&pinned_pair.load.0.raw));
    assert!(residents.loads.contains_key(&loading.load.0.raw));
    assert_eq!(
        residents.models.get(&pinned_model.0.raw),
        Some(&pinned_pair.load.0.raw)
    );
    assert!(
        residents
            .workspaces
            .contains_key(&pinned_pair.workspace.0.raw)
    );
    assert!(residents.loads.len() + residents.retired.len() <= RESIDENT_SLOTS);
    abort(&mut backend, loading.load, loading.workspace, &f.context).expect("loading abort");
    release_both(&mut backend, &f, &pinned_pair, &pinned_model);
    drop(backend);
    host::reset();
}

/// **A text encoder's room follows the device's one measured ledger** (owner decision of 2026-11-17, ADR-0016 amendment
/// of that date), on figures this test states (a 64 GiB machine with 50 available and a kernel reserve of 64 MiB, so a
/// resident reserve of 4 GiB): its begin is held to `MemAvailable − max(vm.min_free_kbytes, MemTotal / 16, 2 GiB)` less the
/// ledger's unbacked promises, as a decoder's is, with no 4 GiB policy beside it. Promises past 4 GiB that leave it half a
/// gibibyte admit it; promises that leave it one page short of what it reserves refuse it `BUSY` by name, nothing taken,
/// though the kernel's own reserve would leave it gibibytes.
///
/// **Mutation caught:** a 4 GiB bound on the ledger again (the first promise is refused), or an encoder room taken off
/// `vm.min_free_kbytes` alone instead of the resident reserve (the second begin is admitted).
#[test]
fn an_encoders_room_follows_the_measured_ledger() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut backend = executor::backend();
    backend.reset_in_place();
    let page = crate::placement::page_bytes();
    backend.set_figures_for_test(Some(crate::placement::PlacementFigures {
        total: Some(64 << 30),
        available: Some(50 << 30),
        page: Some(page),
        kernel_reserve: Some(64 << 20),
    }));
    let f = fixture(&mut backend);
    // what the fixture's begin must reserve: its model and workspace, without the prepared Q8 tiles (x86-64 only), which the
    // begin promises only where the room holds them beside the pool and drops otherwise, so a room short of the whole
    // figure but holding this one is admitted without them
    let pair = admitted(&mut backend, &f);
    let row = &backend.residents().loads[&pair.load.0.raw];
    let need = row.model_reserved - row.prepared_charge + row.workspace_reserved;
    abort(&mut backend, pair.load, pair.workspace, &f.context).expect("abort");
    let room = |backend: &CpuBackend| {
        backend
            .resident_fit_room(&backend.figures(), 0)
            .expect("measured")
            .1
    };
    assert_eq!(room(&backend), (46 << 30) - backend.promised_memory());
    // promises past 4 GiB still admit the begin where the measured room holds it
    let fill = room(&backend) - (512 << 20);
    let filler = backend
        .reserve_memory(crate::memory_budget::ChargeClass::Fixed, fill)
        .expect("the ledger has no bound of its own");
    assert!(filler > 4 << 30, "promises past 4 GiB beside an encoder");
    let pair = admitted(&mut backend, &f);
    abort(&mut backend, pair.load, pair.workspace, &f.context).expect("abort");
    // promises that leave the room a page short of the begin's reservation: refused by name, nothing taken
    let leave = room(&backend) - need + page;
    let short = backend
        .reserve_memory(crate::memory_budget::ChargeClass::Fixed, leave)
        .expect("within the resident budget");
    let before = backend.resident_memory_observation();
    let refusal = begin(
        &mut backend,
        f.device,
        &f.context,
        &f.snapshot,
        &f.policy,
        &ContentHashRepr::of(&f.manifest.content_address().expect("address")).expect("hash"),
        &f.bytes,
    )
    .expect_err("no room under the resident budget");
    assert_eq!(refusal.status(), Status::BUSY, "{}", refusal.reason);
    assert!(
        refusal.reason.contains("bytes against"),
        "{}",
        refusal.reason
    );
    assert_eq!(
        backend.resident_memory_observation(),
        before,
        "nothing taken"
    );
    backend
        .refund_memory(crate::memory_budget::ChargeClass::Fixed, short, 0)
        .expect("refunded");
    backend
        .refund_memory(crate::memory_budget::ChargeClass::Fixed, filler, 0)
        .expect("refunded");
    drop(backend);
    host::reset();
}

#[test]
fn a_refused_begin_on_a_full_table_changes_no_row_and_no_ledger_figure() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut backend = executor::backend();
    let f = fixture(&mut backend);
    // The same begin+abort cycle on a table with room: the new acknowledgement stays charged.
    let room_before = backend.resident_memory_observation();
    let pair = admitted(&mut backend, &f);
    abort(&mut backend, pair.load, pair.workspace, &f.context).expect("abort");
    let room_after = backend.resident_memory_observation();
    let ack_charge = backend.residents().retired[&pair.load.0.raw].charge;
    assert!(ack_charge > 0);
    assert_eq!(room_after.0 - room_before.0, ack_charge);
    while backend.residents().retired.len() < RESIDENT_SLOTS {
        let pair = admitted(&mut backend, &f);
        abort(&mut backend, pair.load, pair.workspace, &f.context).expect("abort");
    }
    let oldest = *backend.residents().retired.keys().next().expect("oldest");
    let snapshot = |backend: &CpuBackend| {
        (
            backend
                .residents()
                .retired
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            backend.residents().workspaces.len(),
            backend.residents().models.len(),
            backend.resident_memory_observation(),
        )
    };
    let before = snapshot(&backend);
    // 1: refused in the early bound block, before the victim is chosen.
    let mut policy = f.policy;
    policy.seats = 33;
    let address =
        ContentHashRepr::of(&f.manifest.content_address().expect("address")).expect("hash");
    begin(
        &mut backend,
        f.device,
        &f.context,
        &f.snapshot,
        &policy,
        &address,
        &f.bytes,
    )
    .expect_err("bound refusal");
    assert_eq!(snapshot(&backend), before);
    // 2: refused after the victim is chosen (the content address names another manifest).
    let wrong = ContentHashRepr::of(&hash("foreign-address")).expect("hash");
    let refusal = begin(
        &mut backend,
        f.device,
        &f.context,
        &f.snapshot,
        &f.policy,
        &wrong,
        &f.bytes,
    )
    .expect_err("post-hash refusal on a full table");
    assert_eq!(refusal.status(), Status::INVALID);
    assert!(
        refusal.reason.contains("address/profile/snapshot"),
        "{}",
        refusal.reason
    );
    assert_eq!(snapshot(&backend), before);
    assert!(backend.residents().retired.contains_key(&oldest));
    // An accepted reclaiming cycle drops exactly the oldest slot and refunds exactly its charge.
    let pair = admitted(&mut backend, &f);
    assert!(!backend.residents().retired.contains_key(&oldest));
    assert_eq!(backend.residents().retired.len(), RESIDENT_SLOTS - 1);
    abort(&mut backend, pair.load, pair.workspace, &f.context).expect("abort");
    assert_eq!(backend.residents().retired.len(), RESIDENT_SLOTS);
    let after = backend.resident_memory_observation();
    assert_eq!(
        after, before.3,
        "the refunded charge equals the new acknowledgement's"
    );
    drop(backend);
    host::reset();
}

#[test]
#[cfg(target_arch = "x86_64")]
fn the_prepared_tiles_are_promised_at_begin_backed_at_seal_and_refunded_with_the_model() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut backend = executor::backend();
    let f = fixture(&mut backend);
    let (pair, model) = sealed(&mut backend, &f);
    let page = crate::placement::page_bytes();
    let row = &backend.residents().loads[&pair.load.0.raw];
    let wanted = crate::encoder_sizing::prepared_tiles(&f.manifest, page).expect("tiles");
    assert!(wanted > 0, "the fixture holds Q8 planes");
    assert_eq!(row.prepared_charge, wanted, "the begin promised the tiles");
    let program = row.program.as_ref().expect("program");
    assert!(program.prepared.is_some());
    // the constants span went back at the seal: the model holds its weights, the copied vectors and the tiles
    let raw_parameters = charge(f.weights.len() as u64, page).expect("weights");
    let vectors = ((program.plan.vector_values.capacity() * 4) as u64).div_ceil(page) * page;
    assert_eq!(row.model_backed, raw_parameters + vectors + wanted);
    let observed = backend.resident_memory_observation();
    release_both(&mut backend, &f, &pair, &model);
    let ack = backend.residents().retired[&pair.load.0.raw].charge;
    assert_eq!(
        backend.resident_memory_observation(),
        (ack, 0),
        "every page, the tiles' included, went back (held {observed:?})"
    );
    drop(backend);
    host::reset();
}

#[test]
#[cfg(target_arch = "x86_64")]
fn a_pool_that_does_not_hold_the_tiles_loads_the_model_without_them_and_refunds_every_page() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut backend = executor::backend();
    let mut f = fixture(&mut backend);
    let page = crate::placement::page_bytes();
    let wanted = crate::encoder_sizing::prepared_tiles(&f.manifest, page).expect("tiles");
    assert!(wanted > 0);
    f.policy.pool_kind = WorkspacePolicyRepr::POOL_FIT_BUDGET;
    let (mut without, mut partial, mut with) = (None, None, None);
    let mut budget = page;
    while budget <= (1 << 30) && with.is_none() {
        f.policy.pool_value = budget;
        let before = backend.resident_memory_observation();
        if let Ok(pair) = begin(
            &mut backend,
            f.device,
            &f.context,
            &f.snapshot,
            &f.policy,
            &ContentHashRepr::of(&f.manifest.content_address().expect("address")).expect("hash"),
            &f.bytes,
        ) {
            let charged = backend.residents().loads[&pair.load.0.raw].prepared_charge;
            if charged == 0 {
                without.get_or_insert(budget);
            } else if charged < wanted {
                // a part of the tiles: the pool is the same, the tiles take what it leaves
                partial.get_or_insert(budget);
            } else {
                assert_eq!(charged, wanted);
                with = Some(budget);
            }
            abort(&mut backend, pair.load, pair.workspace, &f.context).expect("abort");
            let ack = backend.residents().retired[&pair.load.0.raw].charge;
            let after = backend.resident_memory_observation();
            assert_eq!(after.1, before.1, "an aborted begin backs nothing");
            assert!(
                after.0 <= before.0 + ack,
                "an aborted begin keeps only its acknowledgement's charge"
            );
        }
        budget += 1 << 20;
    }
    let (without, with) = (
        without.expect("a pool without the tiles"),
        with.expect("a pool with them"),
    );
    assert!(
        without < with,
        "the tiles are promised only in the larger pool"
    );
    drop(backend);
    host::reset();
}

/// **A text encoder's working set grows with its window, and a refusal for want of room names the limit** (Nemotron-embed 1B, `Q8_0`, about 1.3 GB of weights, a
/// machine whose measured resident budget leaves it 4 GiB):
/// one seat of 8,192 positions fits; the eight seats a server may open do not, and the refusal says the window eight seats fit. The figures printed here are the per-position
/// cost of the shape, for the evidence.
///
/// **Mutation caught:** a refusal that does not name the seats, the window or the largest window that fits, or a limit that is not the one `fit_pool` enforces.
#[test]
fn a_window_that_does_not_fit_names_its_limit() {
    let page = 4096;
    let profile = resident_profiles()
        .expect("profiles")
        .iter()
        .find(|p| {
            p.decode_body()
                .is_ok_and(|b| b.profile_kind == ResidentProfileKind::LlamaBidirectional)
        })
        .expect("kind4")
        .clone();
    let hash = ContentHashRepr::ZERO;
    let shape = ModelShapeRepr {
        struct_size: std::mem::size_of::<ModelShapeRepr>(),
        layers: 16,
        hidden: 2048,
        feed_forward: 8192,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 64,
        kv_elements: 512,
        rotary_dim: 64,
        rope_base_bits: 500_000.0_f32.to_bits(),
        epsilon_bits: 1.0e-5_f32.to_bits(),
        context: 131_072,
        vocabulary: 128_256,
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
    };
    let snapshot = ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: hash,
        source_artifact_length: 0,
        profile: ProfileRefRepr::new(
            profile.name,
            profile.version,
            ContentHashRepr::of(&profile.body_hash).expect("body"),
            ContentHashRepr::of(&profile.schema_ref).expect("schema"),
        )
        .expect("profile"),
        shape_hash: hash,
        shape,
        pinned_model_hash: hash,
        pinned_processors_hash: hash,
        pinned_configuration_hash: hash,
        snapshot_hash: hash,
    };
    let policy = |seats: u32, positions: u64| WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats,
        seats_reserved: 0,
        selected_context: positions,
        prefill_chunk_tokens: 256,
    };
    let (model, room) = (1_400_000_000_u64, 4_u64 << 30);
    let per_seat = |positions: u64| {
        working_bound(
            &snapshot,
            crate::encoder_sizing::ProductFormats::of(Some(crate::encoder_int::IntFormat::Q8)),
            positions,
            page,
        )
        .expect("a working bound")
            + crate::encoder_sizing::cache_charge(&snapshot.shape, positions, page)
                .expect("a cache")
    };
    println!(
        "nemotron-embed 1B working set a seat: 1,024 positions {} MiB, 8,192 positions {} MiB ({} bytes a position at 8,192)",
        per_seat(1024) >> 20,
        per_seat(8192) >> 20,
        per_seat(8192) / 8192
    );
    // with the scratch charged for the two running requests (ADR-0016 amendment of 2026-11-05), the full window fits the policy for eight seats and for thirty-two
    assert!(
        model + 2 * per_seat(8192) <= room,
        "two request scratches of 8,192 positions"
    );
    // a model of 3 GB leaves less: the refusal then names the window those requests fit
    let model = 3_000_000_000_u64;
    assert!(model + 2 * per_seat(8192) > room);
    let busy = CpuResidentError::busy("CPU complete resident exceeds available budget");
    let named = name_the_window_limit(
        busy,
        (
            &snapshot,
            crate::encoder_sizing::ProductFormats::of(Some(crate::encoder_int::IntFormat::Q8)),
        ),
        &policy(8, 8192),
        model,
        room,
        page,
    );
    assert_eq!(named.status(), Status::BUSY);
    for text in [
        "8 seat(s) of a 8192-position window",
        "the scratch of 2 running request(s)",
        "working set each",
        "the window fits",
    ] {
        assert!(named.reason.contains(text), "{text}: {}", named.reason);
    }
    let largest: u64 = named
        .reason
        .rsplit("the window fits ")
        .next()
        .and_then(|rest| rest.split(' ').next())
        .and_then(|number| number.parse().ok())
        .expect("a number of positions");
    assert!(largest > 0 && largest < 8192);
    assert!(
        model + 2 * per_seat(largest) <= room,
        "the named window fits"
    );
    assert!(
        model + 2 * per_seat((largest + 16).min(8192)) > room,
        "and the next block of positions does not"
    );
    println!("{}", named.reason);
    // under one budget (ABI 50) `P` bounds the running requests' caches beside the room: the refusal
    // names `P`, and the window it names is the largest whose two caches `P` holds
    let model = 1_400_000_000_u64;
    let cache = |positions: u64| {
        crate::encoder_sizing::cache_charge(&snapshot.shape, positions, page).expect("a cache")
    };
    let p = 2 * cache(4096);
    let budgeted = WorkspacePolicyRepr {
        pool_kind: WorkspacePolicyRepr::POOL_ONE_BUDGET,
        pool_value: p,
        ..policy(8, 8192)
    };
    let busy = CpuResidentError::busy("CPU complete resident exceeds available budget");
    let named = name_the_window_limit(
        busy,
        (
            &snapshot,
            crate::encoder_sizing::ProductFormats::of(Some(crate::encoder_int::IntFormat::Q8)),
        ),
        &budgeted,
        model,
        room,
        page,
    );
    assert!(
        named
            .reason
            .contains(&format!("against the one budget P = {p} bytes")),
        "{}",
        named.reason
    );
    let largest: u64 = named
        .reason
        .rsplit("the window fits ")
        .next()
        .and_then(|rest| rest.split(' ').next())
        .and_then(|number| number.parse().ok())
        .expect("a number of positions");
    assert_eq!(largest, 4096, "{}", named.reason);
    let plain = name_the_window_limit(
        CpuResidentError::busy("CPU complete resident exceeds available budget"),
        (
            &snapshot,
            crate::encoder_sizing::ProductFormats::of(Some(crate::encoder_int::IntFormat::Q8)),
        ),
        &policy(8, 8192),
        3_000_000_000,
        room,
        page,
    );
    assert!(!plain.reason.contains("one budget"), "{}", plain.reason);
    // both of `fit_pool`'s room refusals record `memory` under every pool kind, the kinds whose sentence
    // carries no one-budget clause included (their own words name the code)
    for sentence in [
        crate::encoder_sizing::FITS_NO_BLOCK,
        crate::encoder_sizing::RESIDENT_EXCEEDS,
    ] {
        for (pool_kind, pool_value) in [
            (WorkspacePolicyRepr::POOL_WHOLE, 0),
            (WorkspacePolicyRepr::POOL_FIT_DEVICE, 0),
            (WorkspacePolicyRepr::POOL_FIT_BUDGET, 1),
            (WorkspacePolicyRepr::POOL_ONE_BUDGET, p),
        ] {
            let named = name_the_window_limit(
                CpuResidentError::busy(sentence),
                (
                    &snapshot,
                    crate::encoder_sizing::ProductFormats::of(Some(
                        crate::encoder_int::IntFormat::Q8,
                    )),
                ),
                &WorkspacePolicyRepr {
                    pool_kind,
                    pool_value,
                    ..policy(8, 8192)
                },
                3_000_000_000,
                room,
                page,
            );
            assert!(named.reason.starts_with(sentence), "{}", named.reason);
            let mut record = tenta_device::plugin::refusal::DeviceRefusalRecord::new();
            assert!(named.note_on(&mut record));
            assert_eq!(
                record.last().code,
                tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
                "pool kind {pool_kind}: {}",
                named.reason
            );
        }
    }
}

/// **Under one budget a text encoder's running requests' caches are records of the CPU device's one
/// `P`** (ABI 50, the memory plan's A12): a begin joins the device's budget with its caches granted at
/// once (the two requests' caches `fit_pool` cut the window for; pending until its seal maps them, ADR-0069 step 2a), a second encoder's begin beside it
/// draws from the same `P`, a third that the device's budget no longer holds is refused `BUSY` by name
/// with nothing taken, another `P` is refused `INVALID` by name, and an aborted begin gives its
/// records back, where the next begin takes them.
///
/// **Mutation caught:** a `P` per workspace (the third begin fits), the caches left out of the
/// account, or an aborted workspace that keeps its records.
#[test]
fn under_one_budget_an_encoders_caches_are_records_of_the_device_budget() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut backend = executor::backend();
    let mut f = fixture(&mut backend);
    let page = crate::placement::page_bytes();
    // the window `fit_pool` cuts under a `P` that holds it whole: the fixture's selected window
    let positions = f.policy.selected_context;
    let caches = 2 * crate::encoder_sizing::cache_charge(&f.snapshot.shape, positions, page)
        .expect("a cache");
    // `P` holds two workspaces' caches and half of a third's
    let p = 2 * caches + caches / 2;
    f.policy.pool_kind = WorkspacePolicyRepr::POOL_ONE_BUDGET;
    f.policy.pool_value = p;
    // the records a workspace holds of `P`: mapped, or granted at its begin and mapped at its seal (ADR-0069 step 2a)
    let mapped = |backend: &CpuBackend, pair: &ModelLoadWorkspacePairRepr| {
        let granted = |row: &CpuResidentLoad| {
            row.loading_records
                .as_ref()
                .map_or(0, crate::seat_lifecycle::HeldGrant::bytes)
        };
        let row = &backend.residents().loads[&pair.load.0.raw];
        let account = row
            .budget_account
            .as_ref()
            .expect("an account of the device's budget");
        let pending: u64 = backend.residents().loads.values().map(granted).sum();
        (
            account.own_mapped() + granted(row),
            account.device_mapped() + pending,
        )
    };
    let first = begin_again(&mut backend, &f).expect("the first encoder");
    assert_eq!(
        backend.residents().loads[&first.load.0.raw].positions as u64,
        positions,
        "the window whole"
    );
    assert_eq!(mapped(&backend, &first), (caches, caches));
    let second = begin_again(&mut backend, &f).expect("a second encoder beside it");
    assert_eq!(mapped(&backend, &second), (caches, 2 * caches));
    let loads = backend.residents().loads.len();
    let observed = backend.resident_memory_observation();
    let refused = begin_again(&mut backend, &f).expect_err("the device holds half its caches");
    assert_eq!(refused.status(), Status::BUSY);
    assert!(
        refused.reason.contains("one byte budget"),
        "{}",
        refused.reason
    );
    assert_eq!(backend.residents().loads.len(), loads, "nothing taken");
    assert_eq!(backend.resident_memory_observation(), observed);
    assert_eq!(mapped(&backend, &first).1, 2 * caches);
    let other = WorkspacePolicyRepr {
        pool_value: p / 2,
        ..f.policy
    };
    let mismatch = begin(
        &mut backend,
        f.device,
        &f.context,
        &f.snapshot,
        &other,
        &ContentHashRepr::of(&f.manifest.content_address().expect("address")).expect("hash"),
        &f.bytes,
    )
    .expect_err("another P on the device");
    assert_eq!(mismatch.status(), Status::INVALID);
    assert!(
        mismatch.reason.contains("one P a device"),
        "{}",
        mismatch.reason
    );
    // an aborted begin gives its records back to the device, and the next begin takes them
    abort(&mut backend, second.load, second.workspace, &f.context).expect("aborted");
    assert_eq!(mapped(&backend, &first), (caches, caches));
    let third = begin_again(&mut backend, &f).expect("the records came back");
    assert_eq!(mapped(&backend, &third), (caches, 2 * caches));
    drop(backend);
    host::reset();
}

/// **The memory contract's C6 on the CPU's text encoders** (ABI 51, C1; owner decision of 2026-11-16, a reservation is its
/// allocations): the planning word under one budget answers what the begin reserves for its two running requests, their
/// scratches and their passes' allocations (`encoder_sizing::request_demand`, held to a real pass by
/// `encoder::tests::a_requests_reservation_is_its_allocations`), all of it `pass_scratch`, nothing unattributed and no
/// prepared tiles (they are sized at the begin from the room the pool leaves); `bytes` is the same reservation, as the
/// CPU's ledger counts it. A one-budget begin with `P` at the running requests' caches (the smallest that holds the window)
/// then holds the model's charge, the prepared tiles it granted, the parts and the caches (records of `P`, never a fixed
/// part), with nothing past the planning word once the seal has re-cut its reservation to the program's allocations (the begin
/// holds the larger of the integer and the exact path until then, since the plan may still choose the exact one).
///
/// **Mutation caught:** a part dropped, inflated or moved, a fixed reservation the begin adds that the planning word does
/// not price, the seal's re-cut not applied, or the caches counted as fixed.
#[test]
fn the_encoders_working_set_parts_are_what_its_one_budget_begin_holds() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut backend = executor::backend();
    let mut f = fixture(&mut backend);
    let page = crate::placement::page_bytes();
    let positions = f.policy.selected_context;
    let caches = 2 * crate::encoder_sizing::cache_charge(&f.snapshot.shape, positions, page)
        .expect("a cache");
    f.policy.pool_kind = WorkspacePolicyRepr::POOL_ONE_BUDGET;
    f.policy.pool_value = caches;
    let pair = begin_again(&mut backend, &f).expect("a one-budget encoder at the smallest P");
    seal_installed(&mut backend, &f, &pair).expect("sealed");
    let row = &backend.residents().loads[&pair.load.0.raw];
    assert_eq!(row.positions as u64, positions, "the window whole");
    // the model's charge is its weights arena and the copied vectors: the seal gave the constants span back
    let vectors = row
        .program
        .as_ref()
        .expect("a program")
        .plan
        .vector_values
        .len() as u64
        * 4;
    let (span, share) = assert_constants_held_once(
        row,
        charge(vectors, page).expect("a charge"),
        "text-encoder fixture (C6)",
    );
    let planned = crate::encoder_sizing::working(
        crate::placement::PoolMode::OneBudget,
        crate::encoder_int::Compute::of_load(None),
        &f.snapshot.shape,
        u64::from(f.policy.seats),
        positions,
        tenta_device::plugin::repr::BATCHED_PREFILL_MAX_CHUNK_TOKENS.min(positions),
        page,
    )
    .expect("a planned working set");
    assert_eq!(
        planned.weights_prepared_bytes, 0,
        "sized at the begin, not priced"
    );
    assert_eq!(
        (planned.allocations, planned.bytes),
        (24, planned.budgeted),
        "two requests' twelve buffers each, and what the begin reserves for them"
    );
    crate::working_set_parts_tests::hold_the_parts_to_the_ledger(
        "text-encoder fixture",
        row.model_reserved,
        &planned,
        crate::working_set_parts_tests::Named {
            pass_scratch: planned.budgeted,
            ..crate::working_set_parts_tests::Named::default()
        },
        row.model_reserved + row.workspace_reserved - caches,
    );
    println!(
        "tenta-cpu encoder fixture model={} prepared={} workspace={} caches={caches} priced={} constants_given_back={}",
        row.model_reserved,
        row.prepared_charge,
        row.workspace_reserved,
        planned.budgeted,
        span + share
    );
    drop(backend);
    host::reset();
}

/// **The working-set word beside the resident metadata answers what a text encoder's seal reserves, to the byte** (ABI 57
/// and 58): the literal encoder begun and sealed under a pool of seats and under one budget; the word's working set
/// (`plugin::planned_working_set` beside the manifest and the metadata) is the sealed workspace reservation less the
/// running requests' caches (the pool's), every byte `pass_scratch`, and its `device_weight_bytes` the model charge the
/// sealed load holds (`model_reserved` less the prepared tiles, a second layout of the weights the word never prices).
///
/// **Mutation caught:** a buffer of the request scratch or a pass allocation priced by the word and not reserved by the
/// seal (or the reverse), the requests counted by the ids, the caches priced as working set, the constants span or its
/// coverage map's share left in the weights, or the prepared tiles counted as weights.
#[test]
fn the_working_set_word_beside_the_metadata_is_what_the_encoders_seal_reserves() {
    let _lock = host::plugin_lock();
    let page = crate::placement::page_bytes();
    let (metadata, _, _) = crate::encoder::tests::literal();
    for one_budget in [false, true] {
        host::reset();
        let mut backend = executor::backend();
        let mut f = fixture(&mut backend);
        let positions = f.policy.selected_context;
        let mode = if one_budget {
            crate::placement::PoolMode::OneBudget
        } else {
            crate::placement::PoolMode::Seats
        };
        let requests = u64::from(crate::encoder_sizing::request_scratches(
            mode,
            f.policy.seats,
        ));
        let caches = requests
            * crate::encoder_sizing::cache_charge(&f.snapshot.shape, positions, page)
                .expect("a cache");
        if one_budget {
            f.policy.pool_kind = WorkspacePolicyRepr::POOL_ONE_BUDGET;
            f.policy.pool_value = caches;
        }
        let pair = begin_again(&mut backend, &f).expect("begun");
        seal_installed(&mut backend, &f, &pair).expect("sealed");
        let row = &backend.residents().loads[&pair.load.0.raw];
        assert_eq!(row.positions as u64, positions, "the window whole");
        let priced = crate::plugin::planned_working_set(
            (mode, crate::encoder_int::Compute::of_load(None)),
            &f.snapshot.shape,
            Some(crate::plugin::Manifested {
                manifest: &f.manifest,
                encoded: f.bytes.len() as u64,
                metadata: Some(&metadata),
            }),
            (u64::from(f.policy.seats), positions),
            page,
        )
        .expect("the word's answer");
        assert_eq!(
            (priced.bytes, priced.budgeted, priced.pass_scratch_bytes),
            (
                row.workspace_reserved - caches,
                row.workspace_reserved - caches,
                row.workspace_reserved - caches
            ),
            "one budget {one_budget}: the seal's reservation less the caches"
        );
        assert_eq!(
            priced.device_weight_bytes,
            row.model_reserved - row.prepared_charge,
            "one budget {one_budget}: the model charge the sealed load holds"
        );
        // the prepared tiles the model wants, what its begin sized (ABI 51's second layout; the host places them before `P`,
        // the coordinator's ruling of 2026-11-22)
        assert_eq!(priced.weights_prepared_bytes, row.prepared_wanted);
        drop(backend);
    }
    host::reset();
}

/// **The seal re-cuts a text encoder's reservation to its program's allocations** (owner decision of 2026-11-16): a
/// reservation past the need gives the prepared tiles their unheld room first and the rest back; one short of it is
/// topped up by exactly the shortfall; one equal to it moves nothing.
///
/// **Mutation caught:** the surplus kept, given to the tiles past their room, or the shortfall not reserved.
#[test]
fn the_seal_recuts_the_reservation_to_the_programs_allocations() {
    assert_eq!(
        recut(1_000, 1_000, 500),
        Recut {
            given_back: 0,
            moved: 0,
            short: 0
        }
    );
    assert_eq!(
        recut(1_000, 600, 100),
        Recut {
            given_back: 300,
            moved: 100,
            short: 0
        }
    );
    assert_eq!(
        recut(1_000, 600, 900),
        Recut {
            given_back: 0,
            moved: 400,
            short: 0
        }
    );
    assert_eq!(
        recut(600, 1_000, 900),
        Recut {
            given_back: 0,
            moved: 0,
            short: 400
        }
    );
}

#[test]
fn experiment_sealable_fixture() {
    let profile = resident_profiles()
        .expect("profiles")
        .iter()
        .find(|p| {
            p.decode_body()
                .is_ok_and(|b| b.profile_kind == ResidentProfileKind::LlamaBidirectional)
        })
        .expect("kind4");
    let (mut metadata, _weights, _constants) = crate::encoder::tests::literal();
    let source_hash = ContentHash::new(
        SchemaId::of_source("gguf-artifact").expect("schema"),
        [7; 32],
    );
    let snapshot_hash =
        ContentHash::new(SchemaId::new("model-snapshot", 1).expect("schema"), [7; 32]);
    metadata.model_snapshot_hash = snapshot_hash.clone();
    let mut at = 0;
    for source in &mut metadata.sources {
        source.source_artifact_hash = source_hash.clone();
        source.source_byte_offset = at;
        at += source.source_byte_length;
    }
    let binding = decoder_binding().expect("binding");
    let expectation = BindingSchemaExpectation {
        id: binding.id.clone(),
        version: binding.version,
        hash: binding.hash.clone(),
    };
    let admitted = AdmittedSourceDescriptor {
        identity: source_hash,
        length: at + 1,
    };
    let encoded = metadata.encode(&ResidentMetadataContext {
        profile,
        manifest: None,
        admitted_source: &admitted,
        expected_model_snapshot: &snapshot_hash,
        expected_binding_schema: &expectation,
    });
    println!("experiment encode: {:?}", encoded.as_ref().map(Vec::len));
}

/// The fixture's planning word under `compute`, the begin's two running requests, at the fixture's window.
fn fixture_planned(f: &CpuResidentFixture, compute: crate::encoder_int::Compute) -> u64 {
    crate::encoder_sizing::working(
        crate::placement::PoolMode::Seats,
        compute,
        &f.snapshot.shape,
        u64::from(f.policy.seats),
        f.policy.selected_context,
        f.policy.selected_context,
        crate::placement::page_bytes(),
    )
    .expect("a planned working set")
    .budgeted
}

/// **The seal settles a text encoder's reservation at its program's allocations** (owner decision of 2026-11-16): under the
/// default plan (integers) and under an exact activation plan, the sealed workspace reserves the program's scratches,
/// passes and caches, which is the planning word's figure in that mode beside the caches; the begin held the larger of the
/// two paths, so the seal only gives back (nothing raised, nothing moved off x86-64), and the ledger falls by exactly what
/// it gave back (the surplus, the constants span and its coverage map's share of the promise); releasing the model and the workspace returns the ledger to where it stood before the begin, the
/// acknowledgement's page alone kept.
///
/// **Mutation caught:** the seal keeping the begin's reservation, the surplus not given back to the ledger or given back
/// twice, or the plan's compute mode not followed.
#[test]
fn the_seal_settles_the_reservation_at_the_programs_allocations() {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let _lock = host::plugin_lock();
    for compute in [
        crate::encoder_int::Compute::Int,
        crate::encoder_int::Compute::Exact,
    ] {
        host::reset();
        let mut backend = executor::backend();
        let f = fixture(&mut backend);
        let start = backend.resident_memory_observation();
        let pair = admitted(&mut backend, &f);
        if compute == crate::encoder_int::Compute::Exact {
            let plan = [Role::request(
                role::PROMPT_ACTIVATION,
                Role::PREFERRED,
                crate::precision::F32_ROW_MAJOR,
                [0; 4],
            )];
            set_precision_plan(&mut backend, pair.load, &f.context, &plan).expect("the exact plan");
        }
        let page = crate::placement::page_bytes();
        let row = &backend.residents().loads[&pair.load.0.raw];
        let begun = row.workspace_reserved;
        let caches =
            crate::encoder_sizing::cache_charge(&f.snapshot.shape, row.positions as u64, page)
                .expect("a cache");
        let need = fixture_planned(&f, compute) + caches;
        assert!(
            begun >= need,
            "{compute:?}: the begin holds the larger path"
        );
        let before_seal = backend.resident_memory_observation().0;
        let model = seal_installed(&mut backend, &f, &pair).expect("sealed");
        let row = &backend.residents().loads[&pair.load.0.raw];
        assert_eq!(
            row.workspace_reserved, need,
            "{compute:?}: the program's allocations"
        );
        let vectors = row
            .program
            .as_ref()
            .expect("a program")
            .plan
            .vector_values
            .len() as u64
            * 4;
        let (span, share) =
            assert_constants_held_once(row, charge(vectors, page).expect("a charge"), "fixture");
        assert_eq!(
            backend.resident_memory_observation().0,
            before_seal - (begun - need) - span - share,
            "{compute:?}: the ledger gave back exactly the surplus, the constants span and its coverage map's share"
        );
        release_both(&mut backend, &f, &pair, &model);
        let ack = backend.residents().retired[&pair.load.0.raw].charge;
        assert_eq!(
            backend.resident_memory_observation(),
            (start.0 + ack, start.1),
            "{compute:?}: the release gives every byte back"
        );
        drop(backend);
    }
    host::reset();
}

/// **A settlement the ledger cannot hold is refused `BUSY` with nothing changed**: a load whose begin reserved less than
/// its program allocates (here made so by giving part of its reservation back before the seal) beside a ledger filled to
/// below the shortfall is refused `BUSY`; the load is not poisoned, its reservation and the ledger are as they were, and its
/// abort gives every byte back but the retired load's acknowledgement.
///
/// **Mutation caught:** the shortfall not reserved (the seal then answers what it never reserved), a refused shortfall
/// leaving its backing or its reservation behind, or a refusal that poisons the load.
#[test]
fn a_shortfall_the_ledger_cannot_hold_is_refused_busy_with_nothing_changed() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut backend = executor::backend();
    let f = fixture(&mut backend);
    let start = backend.resident_memory_observation();
    let pair = admitted(&mut backend, &f);
    // the default plan's need, and a begin that reserved three pages less than it
    let positions = backend.residents().loads[&pair.load.0.raw].positions as u64;
    let need = fixture_planned(&f, crate::encoder_int::Compute::Int)
        + crate::encoder_sizing::cache_charge(
            &f.snapshot.shape,
            positions,
            crate::placement::page_bytes(),
        )
        .expect("a cache");
    let short = 3 * crate::placement::page_bytes();
    let begun = backend.residents().loads[&pair.load.0.raw].workspace_reserved;
    let lowered = need - short;
    backend
        .refund_memory(crate::memory_budget::ChargeClass::Fixed, begun - lowered, 0)
        .expect("part of the reservation back");
    backend
        .residents_mut()
        .loads
        .get_mut(&pair.load.0.raw)
        .expect("load")
        .workspace_reserved = lowered;
    // the device's room stated to leave less than the shortfall (a machine whose memory is that short: the ledger has no
    // bound of its own)
    let filled = backend.promised_memory() + 2 * crate::placement::page_bytes();
    backend.set_physical_room_for_test(Some(Some(filled)));
    let before = backend.resident_memory_observation();
    let reserved = backend.residents().loads[&pair.load.0.raw].workspace_reserved;
    let refusal = seal_installed(&mut backend, &f, &pair).expect_err("the shortfall does not fit");
    assert_eq!(refusal.status(), Status::BUSY, "{}", refusal.reason);
    let row = &backend.residents().loads[&pair.load.0.raw];
    assert!(!row.poisoned && row.program.is_none());
    assert_eq!(row.workspace_reserved, reserved);
    assert_eq!(backend.resident_memory_observation(), before);
    abort(&mut backend, pair.load, pair.workspace, &f.context).expect("abort");
    backend.set_physical_room_for_test(None);
    // every byte back but the retired load's acknowledgement
    let ack = backend
        .residents()
        .retired
        .get(&pair.load.0.raw)
        .map_or(0, |retired| retired.charge);
    assert_eq!(
        backend.resident_memory_observation(),
        (start.0 + ack, start.1)
    );
    drop(backend);
    host::reset();
}
