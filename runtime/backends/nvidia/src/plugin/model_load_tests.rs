// =============================================================================
// File: model_load_tests.rs
// Description: Host tests of the NVIDIA model artifact load (ABI group 13): the capability row
//              and the one profile it admits, manifest admission, and one load's leaf verification,
//              poisoning and seal refusals over a `Vec<u8>` arena, read back by `ResidentWeights`.
// Example: cargo test -p tenta-backend-nvidia model_load
// =============================================================================

use super::{
    COMPUTED_DESTINATIONS, NvidiaAdmittedManifest, NvidiaModelLoad, Q8_RESIDENT, activations_of,
    admit_manifest, capability_row, computed_profile, span_of,
};
use crate::engine::WeightSource;
use crate::loader::split_mxfp4;
use crate::plugin::error::NvidiaRefusal;
use crate::plugin::resident_weights::ResidentWeights;
use crate::plugin::resident_weights::tests::{
    Bytes, f32_record, interleaved_record, mxfp4_blocks, resident,
};
use tenta_core_types::encoding_code::{
    BF16_RESIDENT, MXFP4_RESIDENT, MXFP4_SOURCE, REGISTRY_ENCODING_BASE,
};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::repr::{
    ContentHashRepr, ModelArtifactLoadCapabilityRepr, ModelShapeRepr, ModelSnapshotRepr,
    ProfileRefRepr, SecurityEnvelope,
};
use tenta_execution_artifact::{
    BF16_STEP_BYTES, COMPONENT_CONSTANTS, COMPONENT_METADATA, COMPONENT_WEIGHTS, ExecutionManifest,
    MXFP4_STEP_BYTES, ManifestTensorDescriptor, ResidentMetadataSource, SpanDescriptor,
    TREE_CHUNK_BYTES, chunk_hash, chunk_leaves, resident_profiles, write_tree_hash,
};

const LEAF: usize = TREE_CHUNK_BYTES as usize;
const MXFP4: &str = "amd-qwen38-mxfp4";

fn a_hash(schema: &str, version: u32, value: u8) -> ContentHash {
    ContentHash::new(
        SchemaId::new(schema, version).expect("a schema"),
        [value; 32],
    )
}

fn repr(hash: &ContentHash) -> ContentHashRepr {
    ContentHashRepr::of(hash).expect("a wire hash")
}

/// The wire reference of the registered profile named `name`.
fn reference(name: &str) -> ProfileRefRepr {
    let profile = resident_profiles()
        .expect("the registry")
        .iter()
        .find(|profile| profile.name == name)
        .expect("a registered profile");
    ProfileRefRepr::new(
        profile.name,
        profile.version,
        repr(&profile.body_hash),
        repr(&profile.schema_ref),
    )
    .expect("a reference")
}

fn write_hash(bytes: &[u8]) -> ContentHashRepr {
    repr(&write_tree_hash(bytes.len() as u64, &chunk_leaves(bytes)).expect("a node"))
}

fn flat_hash(bytes: &[u8]) -> ContentHashRepr {
    repr(&chunk_hash(bytes).expect("a flat hash"))
}

/// The manifest descriptor of one resident tensor.
fn tensor(record: &ResidentMetadataSource, bytes: &[u8]) -> ManifestTensorDescriptor {
    ManifestTensorDescriptor {
        role: 0,
        name: record.name.clone(),
        dimensions: record.source_dimensions.clone(),
        encoding: record.destination_encoding,
        span: record.destination_span,
        offset: record.destination_offset,
        length: bytes.len() as u64,
        alignment: record.destination_alignment,
        chunks: chunk_leaves(bytes),
        hash: a_hash("tentaforge-model-tensor", 2, 0),
        provenance: "fixture".to_owned(),
    }
}

/// A synthetic MXFP4-profile artifact: an MXFP4 matrix of more than one leaf (500 rows padded to
/// 512, 4,096 columns) and a BF16 matrix (37 rows) in the weights span, one F32 norm in the
/// constants span — every resident byte laid by the host's own producer.
struct Artifact {
    manifest: ExecutionManifest,
    records: Vec<ResidentMetadataSource>,
    originals: Vec<Vec<u8>>,
    resident: Vec<Vec<u8>>,
}

fn an_artifact() -> Artifact {
    let mxfp4 = interleaved_record(
        "blk.0.ffn_down.weight",
        MXFP4_SOURCE,
        MXFP4_RESIDENT,
        MXFP4_STEP_BYTES,
        (4096, 500),
        (0, 0),
    );
    let bf16 = interleaved_record(
        "output.weight",
        1,
        BF16_RESIDENT,
        BF16_STEP_BYTES,
        (256, 37),
        (0, mxfp4.destination_length.div_ceil(256) * 256),
    );
    let norm = f32_record("blk.0.attn_norm.weight", 64, 0);
    let originals = vec![
        mxfp4_blocks(500, 4096, 21),
        Bytes::new(23).fill(bf16.source_byte_length as usize),
        Bytes::new(25).fill(norm.source_byte_length as usize),
    ];
    let records = vec![mxfp4, bf16, norm];
    let resident: Vec<Vec<u8>> = records
        .iter()
        .zip(&originals)
        .map(|(record, original)| resident(record, original))
        .collect();
    let weights_length = records[1].destination_offset + records[1].destination_length;
    let span = |ordinal: u32, arena_offset: u64, length: u64| SpanDescriptor {
        ordinal,
        kind: ordinal,
        arena_offset,
        length,
        alignment: 256,
        hash: a_hash("tentaforge-model-span", 2, 0),
    };
    let profile = resident_profiles()
        .expect("the registry")
        .iter()
        .find(|profile| profile.name == MXFP4)
        .expect("the MXFP4 profile")
        .descriptor();
    // The manifest lists its tensors by name.
    let mut tensors: Vec<ManifestTensorDescriptor> = records
        .iter()
        .zip(&resident)
        .map(|(record, bytes)| tensor(record, bytes))
        .collect();
    tensors.sort_by(|left, right| left.name.cmp(&right.name));
    let manifest = ExecutionManifest {
        profile,
        model_snapshot_hash: a_hash("model-snapshot", 1, 8),
        binding_schema_id: "decode-v1".to_owned(),
        binding_schema_version: 1,
        binding_schema_hash: a_hash("tentaforge-binding-schema", 1, 5),
        schedule_class: 1,
        schedule_hash: a_hash("tentaforge-execution-schedule", 1, 0),
        spans: vec![
            span(0, 0, weights_length),
            span(
                1,
                weights_length.div_ceil(256) * 256,
                records[2].destination_length,
            ),
        ],
        tensors,
        sections: Vec::new(),
        regions: Vec::new(),
    }
    .with_derived_hashes()
    .expect("derived hashes");
    Artifact {
        manifest,
        records,
        originals,
        resident,
    }
}

/// The Qwen 3.8 27B shape, as the engine reads it.
fn the_mixed_shape() -> ModelShapeRepr {
    ModelShapeRepr {
        struct_size: std::mem::size_of::<ModelShapeRepr>(),
        layers: 64,
        hidden: 5120,
        feed_forward: 17408,
        query_heads: 24,
        kv_heads: 4,
        head_dim: 256,
        kv_elements: 1024,
        rotary_dim: 64,
        rope_base_bits: 10_000_000.0_f32.to_bits(),
        epsilon_bits: 1.0e-6_f32.to_bits(),
        context: 262_144,
        vocabulary: 248_320,
        recurrence_present: 1,
        recurrence_reserved: 0,
        gdp: [0; 4],
        recurrence_state: 128,
        recurrence_key_heads: 16,
        recurrence_value_heads: 48,
        recurrence_conv_kernel: 4,
        recurrence_full_attention_interval: 4,
        moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
        stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
        kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
        suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
    }
}

fn a_snapshot(manifest: &ExecutionManifest, profile: &str) -> ModelSnapshotRepr {
    let hash = |value: u8| repr(&a_hash("gguf-artifact", 1, value));
    ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: hash(1),
        source_artifact_length: 1 << 30,
        profile: reference(profile),
        shape_hash: hash(4),
        shape: the_mixed_shape(),
        pinned_model_hash: hash(5),
        pinned_processors_hash: hash(6),
        pinned_configuration_hash: hash(7),
        snapshot_hash: repr(&manifest.model_snapshot_hash),
    }
}

fn admitted(manifest: &ExecutionManifest) -> NvidiaAdmittedManifest {
    let bytes = manifest.encode().expect("encoded");
    let address = repr(&manifest.content_address().expect("an address"));
    admit_manifest(&bytes, address, &a_snapshot(manifest, MXFP4)).expect("admitted")
}

fn a_load(manifest: &ExecutionManifest) -> NvidiaModelLoad<Vec<u8>> {
    let admitted = admitted(manifest);
    let arena = vec![0_u8; admitted.arena_bytes as usize];
    NvidiaModelLoad::begin(
        1,
        SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        1,
        2,
        &a_snapshot(manifest, MXFP4),
        admitted,
        arena,
    )
    .expect("a load")
}

/// Writes every tensor of `artifact` through `load`: weights a leaf at a time, constants whole.
fn write_all(load: &mut NvidiaModelLoad<Vec<u8>>, artifact: &Artifact) {
    for (record, bytes) in artifact.records.iter().zip(&artifact.resident) {
        if record.destination_span == 0 {
            for (index, leaf) in bytes.chunks(LEAF).enumerate() {
                load.write_chunk(
                    COMPONENT_WEIGHTS,
                    record.destination_offset + (index * LEAF) as u64,
                    leaf,
                    write_hash(leaf),
                )
                .expect("a leaf the manifest declares");
            }
        } else {
            load.write_chunk(
                COMPONENT_CONSTANTS,
                record.destination_offset,
                bytes,
                flat_hash(bytes),
            )
            .expect("a constant the manifest declares");
        }
    }
}

/// **The capability row is the MXFP4 profile's own body**: F32 constants among the fixed codes,
/// resident BF16 (71) and MXFP4 (95) among the registry codes, the mixed schedule class, ADR-0035's
/// manifest and the 16 MiB chunk — a row the host admits.
///
/// **Mutation.** Add a destination to `COMPUTED_DESTINATIONS` or drop a bit of `profile_bits`:
/// the row changes and this fails.
#[test]
fn the_capability_row_is_the_mxfp4_profile() {
    let mxfp4 = reference(MXFP4);
    let row = capability_row(&mxfp4).expect("the MXFP4 profile is computed");
    row.validate(&mxfp4).expect("a row the host admits");
    assert_eq!(row.supported_encodings, 1 << 0);
    let ordinal = |code: u32| code - REGISTRY_ENCODING_BASE;
    assert_eq!(
        row.supported_registry_encodings,
        [
            (1 << ordinal(BF16_RESIDENT)) | (1 << ordinal(MXFP4_RESIDENT)),
            0,
            0,
            0,
            0,
            0,
            0,
            0
        ]
    );
    assert_eq!(row.supported_schedule_classes, 1 << 1);
    assert_eq!(row.manifest_version, 2);
    assert_eq!(row.max_chunk_bytes, 16 << 20);
    assert_eq!(
        row.max_chunk_bytes,
        ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES
    );
    for code in [0, BF16_RESIDENT, MXFP4_RESIDENT] {
        assert!(row.advertises(code), "{code}");
    }
    for code in [1, 3, 5, 6, MXFP4_SOURCE] {
        assert!(!row.advertises(code), "{code}");
    }
    assert_eq!(
        COMPUTED_DESTINATIONS.map(|(code, _)| code),
        [
            0,
            BF16_RESIDENT,
            MXFP4_RESIDENT,
            5,
            3,
            4,
            7,
            8,
            6,
            1,
            2,
            199,
            185
        ]
    );
}

/// **The dense profile is run as schedule class 0**: the capability row says so, stores the row-major Q4_K and Q6_K
/// planes (codes 3 and 4) beside the F32 constants, and the mixed profiles keep class 1.
#[test]
fn the_dense_profile_runs_schedule_class_zero() {
    let row =
        capability_row(&reference("amd-dense-native")).expect("the dense profile is computed");
    assert_eq!(row.supported_schedule_classes, 1 << 0);
    for code in [0, 3, 4] {
        assert!(row.advertises(code), "{code}");
    }
    let mixed = capability_row(&reference("amd-qwen38-mixed")).expect("the mixed profile");
    assert_eq!(mixed.supported_schedule_classes, 1 << 1);
}

/// **The Qwen3 dense encoder profile is run as schedule class 1** and its row is one the host admits.
#[test]
fn the_qwen3_dense_profile_is_an_encoder_the_host_admits() {
    let encoder = reference("amd-qwen3-dense");
    let row = capability_row(&encoder).expect("the Qwen3 encoder profile is computed");
    row.validate(&encoder).expect("a row the host admits");
    assert_eq!(row.supported_schedule_classes, 1 << 1);
    assert!(row.advertises(0));
    // the K-quant files of the family (Q6_K 8, Q5_K 121, and the embedding rows as stored, 3 and 4) are read by the encoder
    // (`encoder_kquant`), beside Q8_0 (6)
    for code in [3, 4, 6, 8, tenta_core_types::encoding_code::Q5_K_RESIDENT] {
        assert!(row.advertises(code), "{code}");
    }
    // EmbeddingGemma's recipe also holds Q4_K resident (7)
    let gemma = capability_row(&reference("amd-gemma-embedding2")).expect("the Gemma profile");
    for code in [
        3,
        4,
        6,
        7,
        8,
        tenta_core_types::encoding_code::Q5_K_RESIDENT,
    ] {
        assert!(gemma.advertises(code), "{code}");
    }
    // a decoder profile still does not claim Q5_K: its engines load no Q5_K product
    let mixed = capability_row(&reference("amd-qwen38-mixed")).expect("the mixed profile");
    assert!(!mixed.advertises(tenta_core_types::encoding_code::Q5_K_RESIDENT));
}

/// **What an encoder load's plan can choose follows the manifest's tensors**: the integer path is open only where every
/// weights tensor is an `f32` constant or a Q8_0 matrix; a K-quant or affine one keeps the model on half precision, and a
/// decoder's profile has no choice.
#[test]
fn the_activations_a_plan_can_choose_follow_the_manifests_tensors() {
    use crate::plugin::precision::ActivationChoice;
    let artifact = an_artifact();
    let profile = |name: &str| {
        resident_profiles()
            .expect("the registry")
            .iter()
            .find(|profile| profile.name == name)
            .expect("a registered profile")
    };
    let with_encodings = |encodings: &[u32], span: u32| {
        let mut manifest = artifact.manifest.clone();
        manifest.tensors = encodings
            .iter()
            .map(|&encoding| ManifestTensorDescriptor {
                encoding,
                span,
                ..artifact.manifest.tensors[0].clone()
            })
            .collect();
        manifest
    };
    let q8 = [0, Q8_RESIDENT, Q8_RESIDENT];
    let encoder = profile("amd-qwen3-dense");
    assert_eq!(
        activations_of(&with_encodings(&q8, 0), encoder),
        ActivationChoice::Encoder { integer: true }
    );
    for other in [
        tenta_core_types::encoding_code::Q5_K_RESIDENT,
        8,
        3,
        MXFP4_RESIDENT,
    ] {
        assert_eq!(
            activations_of(&with_encodings(&[0, Q8_RESIDENT, other], 0), encoder),
            ActivationChoice::Encoder { integer: false },
            "{other}"
        );
    }
    // a Q8_0 matrix whose width is not a whole number of 64-element stages keeps the model on half precision
    let mut ragged = with_encodings(&q8, 0);
    ragged.tensors[1].dimensions = vec![96, 16];
    assert_eq!(
        activations_of(&ragged, encoder),
        ActivationChoice::Encoder { integer: false }
    );
    // a tensor outside the weights span does not count
    assert_eq!(
        activations_of(
            &with_encodings(&[tenta_core_types::encoding_code::Q5_K_RESIDENT], 1),
            encoder
        ),
        ActivationChoice::Encoder { integer: true }
    );
    for name in ["amd-llama-bidirectional", "amd-gemma-embedding2"] {
        assert_eq!(
            activations_of(&with_encodings(&q8, 0), profile(name)),
            ActivationChoice::Encoder { integer: true },
            "{name}"
        );
    }
    assert_eq!(
        activations_of(&with_encodings(&q8, 0), profile("amd-qwen38-mxfp4")),
        ActivationChoice::Fixed
    );
    // Gemma 4 NVFP4 with BF16_RESIDENT word table and attention chooses Gemma4Nvfp4; Q4_0 Gemma 4 stays Fixed
    let gemma4 = profile(crate::plugin::model_load::NVIDIA_GEMMA4_PROFILE);
    let mut g4_nvfp4 = with_encodings(&[crate::plugin::model_load::NVFP4_RESIDENT], 0);
    g4_nvfp4.tensors.push(ManifestTensorDescriptor {
        name: "token_embd.weight".to_owned(),
        encoding: tenta_core_types::encoding_code::BF16_RESIDENT,
        span: 0,
        ..artifact.manifest.tensors[0].clone()
    });
    g4_nvfp4.tensors.push(ManifestTensorDescriptor {
        name: "blk.0.attn_q.weight".to_owned(),
        encoding: tenta_core_types::encoding_code::BF16_RESIDENT,
        span: 0,
        ..artifact.manifest.tensors[0].clone()
    });
    assert_eq!(
        activations_of(&g4_nvfp4, gemma4),
        ActivationChoice::Gemma4Nvfp4
    );
    assert_eq!(
        activations_of(&with_encodings(&q8, 0), gemma4),
        ActivationChoice::Fixed
    );
    // Muse Glimmer's program reads the per-token INT8 road alone, whatever its tensors
    let muse = profile(crate::plugin::model_load::NVIDIA_MUSE_GLIMMER_PROFILE);
    assert_eq!(
        activations_of(&with_encodings(&q8, 0), muse),
        ActivationChoice::MuseGlimmerToken
    );
}

/// **Gemma 4's text decoder is computed** (ADR-0016 amendment of 2026-12-02, slice 6): `computed_profile`, which both the
/// capability row and a load's begin ask, admits profile `gemma4-text`, its row advertises `Q4_0` as stored (108), which
/// only that profile computes here, on the mixed schedule's class 1, and the host admits the row.
///
/// **Mutation caught:** the profile left out of `PROFILE_NAMES` (refused as not run by the engine), or `Q4_0` admitted for
/// every profile (the last check fails).
#[test]
fn the_gemma4_text_profile_is_computed() {
    let reference = reference(tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME);
    computed_profile(&reference).expect("the Gemma 4 text profile is computed");
    let row = capability_row(&reference).expect("its row");
    row.validate(&reference).expect("a row the host admits");
    assert!(row.advertises(tenta_core_types::encoding_code::Q4_0_SOURCE));
    assert_eq!(
        row.supported_schedule_classes,
        1 << tenta_execution_artifact::GEMMA4_SCHEDULE_CLASS
    );
    assert!(!super::computes_in(
        super::NVIDIA_DENSE_PROFILE_NAME,
        tenta_core_types::encoding_code::Q4_0_SOURCE
    ));
}

/// **Every other registered profile is refused by name**, and so is a reference to no profile.
#[test]
fn every_other_profile_is_refused() {
    for profile in resident_profiles().expect("the registry") {
        let outcome = computed_profile(&reference(profile.name));
        if [
            MXFP4,
            "amd-qwen36-nvfp4",
            "amd-qwen38-mixed",
            "qwen35-hybrid",
            "amd-dense-native",
            "amd-qwen3-dense",
            "amd-llama-bidirectional",
            "amd-gemma-embedding2",
            "whisper-encoder-decoder",
            "qwen3vl-vision-tower",
            "piper-vits",
            "post-norm-encoder",
            "gemma4-text",
            "voxcpm2",
            "muse-glimmer-text",
            "nemochonk-nano",
            "nemochonk-vision-tower",
        ]
        .contains(&profile.name)
        {
            assert!(outcome.is_ok());
        } else {
            assert!(
                matches!(outcome, Err(NvidiaRefusal::NotComputed(_))),
                "{}",
                profile.name
            );
        }
    }
    // Nano's image tower is computed over its Q8_0 matrices and the F32 tensors beside them.
    let tower = reference(tenta_execution_artifact::NEMOCHONK_VISION_PROFILE_NAME);
    let row = capability_row(&tower).expect("the tower's profile is computed");
    row.validate(&tower).expect("a row the host admits");
    assert!(row.advertises(super::super::resident_weights::NANO_Q8_0));
    // The Piper voice (ADR-0016 amendment of 2026-11-01) is computed since TF-P02-082 runs it through group 34: F32
    // constants (code 0) on the voice schedule (class 3), and nothing else.
    let voice = reference("piper-vits");
    let row = capability_row(&voice).expect("the voice profile is computed");
    row.validate(&voice).expect("a row the host admits");
    assert_eq!(row.supported_encodings, 1);
    assert_eq!(
        row.supported_schedule_classes,
        1 << tenta_execution_artifact::VOICE_SCHEDULE_CLASS
    );
    // The vision tower (ADR-0016 amendment of 2026-11-01, ADR-0065) is computed: BF16 planes (code 1) on the speech schedule.
    let tower = reference("qwen3vl-vision-tower");
    let row = capability_row(&tower).expect("the vision tower profile is computed");
    row.validate(&tower).expect("a row the host admits");
    assert!(row.advertises(0) && row.advertises(1));
    assert_eq!(row.supported_schedule_classes, 1 << 2);
    let mut unknown = reference(MXFP4);
    unknown.name = ProfileRefRepr::new(
        "amd-qwen38-future",
        unknown.version,
        unknown.body_hash,
        unknown.schema_ref,
    )
    .expect("a reference")
    .name;
    assert!(matches!(
        capability_row(&unknown),
        Err(NvidiaRefusal::NotComputed(_))
    ));
}

/// **A manifest is admitted only as the load declares it and as the engine computes it**: its
/// content address, its snapshot, its schedule class, its tensors' encodings and the load's shape.
///
/// **Mutation.** Drop any one comparison of `admit_manifest`: its refusal below disappears.
#[test]
fn a_manifest_is_admitted_only_as_declared_and_computed() {
    let artifact = an_artifact();
    let manifest = &artifact.manifest;
    let bytes = manifest.encode().expect("encoded");
    let address = repr(&manifest.content_address().expect("an address"));
    let snapshot = a_snapshot(manifest, MXFP4);
    let admitted = admit_manifest(&bytes, address, &snapshot).expect("admitted");
    let (constants, length) = span_of(manifest, 1).expect("the constants span");
    assert_eq!(admitted.arena_bytes, constants + length);

    let other = repr(&a_hash("tentaforge-model-artifact", 2, 9));
    assert_eq!(
        admit_manifest(&bytes, other, &snapshot).err(),
        Some(NvidiaRefusal::ArtifactHashMismatch)
    );
    let mut elsewhere = snapshot;
    elsewhere.snapshot_hash = repr(&a_hash("model-snapshot", 1, 3));
    assert!(matches!(
        admit_manifest(&bytes, address, &elsewhere),
        Err(NvidiaRefusal::ModelManifest(_))
    ));
    let mut dense = snapshot;
    dense.shape.recurrence_present = 0;
    assert!(matches!(
        admit_manifest(&bytes, address, &dense),
        Err(NvidiaRefusal::NotComputed(_))
    ));
    let mut mixed = snapshot;
    mixed.profile = reference("amd-qwen38-mixed");
    assert!(matches!(
        admit_manifest(&bytes, address, &mixed),
        Err(NvidiaRefusal::ModelManifest(_))
    ));
    type Change = (fn(&mut ExecutionManifest), &'static str);
    let changes: [Change; 3] = [
        (|manifest| manifest.schedule_class = 0, "schedule class 0"),
        (
            |manifest| manifest.tensors[0].encoding = 72,
            "destination encoding 72",
        ),
        (
            |manifest| {
                manifest.spans.truncate(1);
                manifest.tensors.retain(|tensor| tensor.span == 0);
            },
            "no span 1",
        ),
    ];
    for (change, reason) in changes {
        let mut changed = artifact.manifest.clone();
        change(&mut changed);
        let changed = changed.with_derived_hashes().expect("derived hashes");
        let bytes = changed.encode().expect("encoded");
        let address = repr(&changed.content_address().expect("an address"));
        let refusal = admit_manifest(&bytes, address, &a_snapshot(&changed, MXFP4))
            .err()
            .unwrap_or_else(|| panic!("not refused: {reason}"));
        assert!(refusal.to_string().contains(reason), "{refusal}");
    }
}

/// **End to end through the load**: every tensor written a leaf at a time against the manifest's
/// leaf tree lands where `ResidentWeights` reads it, and reads back as the GGUF form — the MXFP4
/// matrix as `split_mxfp4` of its ggml blocks, the BF16 matrix and the F32 norm as their bytes.
/// The seal then refuses for want of the metadata, which a synthetic 27B-shaped model cannot carry.
#[test]
fn a_written_load_reads_back_as_its_sources() {
    let artifact = an_artifact();
    let mut load = a_load(&artifact.manifest);
    assert!(
        artifact.resident[0].len() > LEAF,
        "the matrix spans two leaves"
    );
    write_all(&mut load, &artifact);
    let weights_span = span_of(load.manifest(), 0).expect("weights");
    let constants_span = span_of(load.manifest(), 1).expect("constants");
    let mut sorted = artifact.records.clone();
    sorted.sort_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));
    let arena = load.arena().expect("an arena");
    let mut weights = ResidentWeights::over(arena, &sorted, weights_span, constants_span);
    let matrix = weights.mxfp4("blk.0.ffn_down.weight").expect("the matrix");
    assert_eq!(
        (matrix.data, matrix.scale),
        split_mxfp4(&artifact.originals[0])
    );
    assert_eq!((matrix.k, matrix.n), (4096, 500));
    assert_eq!(
        weights.bf16("output.weight").expect("the head"),
        artifact.originals[1]
    );
    assert_eq!(
        weights.f32s("blk.0.attn_norm.weight").expect("the norm"),
        artifact.originals[2]
    );
    match load.seal().err().expect("no metadata") {
        NvidiaRefusal::ModelManifest(why) => assert!(why.contains("not complete"), "{why}"),
        other => panic!("{other:?}"),
    }
}

/// **The seal names the first leaf no write verified**, before it looks at the metadata.
#[test]
fn a_missing_leaf_refuses_the_seal() {
    let artifact = an_artifact();
    let mut load = a_load(&artifact.manifest);
    let head = &artifact.resident[0][..LEAF];
    load.write_chunk(COMPONENT_WEIGHTS, 0, head, write_hash(head))
        .expect("leaf 0");
    match load.seal().err().expect("leaf 1 was never written") {
        NvidiaRefusal::ModelManifest(why) => assert!(
            why.contains("weights leaf 1 of tensor blk.0.ffn_down.weight was never written"),
            "{why}"
        ),
        other => panic!("{other:?}"),
    }
}

/// **One changed byte is refused by the call that carried it, naming its leaf, and nothing of it
/// is placed: the load is poisoned, its arena released, and every later word refused.**
#[test]
fn a_changed_leaf_is_refused_and_poisons_the_load() {
    let artifact = an_artifact();
    let mut load = a_load(&artifact.manifest);
    let mut changed = artifact.resident[0][LEAF..].to_vec();
    changed[17] ^= 0x40;
    assert_eq!(
        load.write_chunk(
            COMPONENT_WEIGHTS,
            LEAF as u64,
            &changed,
            write_hash(&changed)
        ),
        Err(NvidiaRefusal::ModelChunkMismatch {
            tensor: "blk.0.ffn_down.weight".to_owned(),
            leaf: 1,
        })
    );
    assert!(load.poisoned());
    assert!(load.arena().is_none(), "the arena goes with the poison");
    let head = &artifact.resident[0][..LEAF];
    assert_eq!(
        load.write_chunk(COMPONENT_WEIGHTS, 0, head, write_hash(head)),
        Err(NvidiaRefusal::ModelLoadPoisoned)
    );
    assert!(matches!(load.seal(), Err(NvidiaRefusal::ModelLoadPoisoned)));
}

/// **A write off the leaf grid, short of a leaf boundary, outside every tensor, or carrying a node
/// that is not its own is refused; so are flat writes with a wrong digest, past their span or
/// ceiling, of an unknown component, or empty.**
#[test]
fn malformed_writes_are_refused() {
    let artifact = an_artifact();
    let weights = &artifact.resident[0];
    let constants = &artifact.resident[2];
    let refused = |component: u32, offset: u64, bytes: &[u8], hash: ContentHashRepr| {
        let mut load = a_load(&artifact.manifest);
        let outcome = load.write_chunk(component, offset, bytes, hash);
        assert!(load.poisoned());
        outcome.expect_err("refused")
    };
    let late = &weights[1..=LEAF];
    assert!(matches!(
        refused(COMPONENT_WEIGHTS, 1, late, write_hash(late)),
        NvidiaRefusal::ModelChunkMismatch { leaf: 0, .. }
    ));
    let short = &weights[..LEAF - 1];
    assert!(matches!(
        refused(COMPONENT_WEIGHTS, 0, short, write_hash(short)),
        NvidiaRefusal::ModelChunkMismatch { .. }
    ));
    let head = &weights[..LEAF];
    assert_eq!(
        refused(COMPONENT_WEIGHTS, 0, head, write_hash(&weights[LEAF..])),
        NvidiaRefusal::ArtifactHashMismatch
    );
    assert!(matches!(
        refused(COMPONENT_WEIGHTS, 1 << 40, head, write_hash(head)),
        NvidiaRefusal::ModelManifest(_)
    ));
    assert_eq!(
        refused(COMPONENT_CONSTANTS, 0, constants, flat_hash(head)),
        NvidiaRefusal::ArtifactHashMismatch
    );
    assert!(matches!(
        refused(COMPONENT_CONSTANTS, 4, constants, flat_hash(constants)),
        NvidiaRefusal::ModelManifest(_)
    ));
    assert!(matches!(
        refused(COMPONENT_METADATA, 4 << 20, constants, flat_hash(constants)),
        NvidiaRefusal::ModelManifest(_)
    ));
    assert!(matches!(
        refused(3, 0, constants, flat_hash(constants)),
        NvidiaRefusal::ModelManifest(_)
    ));
    assert!(matches!(
        refused(COMPONENT_CONSTANTS, 0, &[], flat_hash(constants)),
        NvidiaRefusal::ModelManifest(_)
    ));
}

/// **Holed metadata refuses the seal**, after every weights leaf and constant is in.
#[test]
fn the_seal_refuses_holed_metadata() {
    let artifact = an_artifact();
    let mut load = a_load(&artifact.manifest);
    write_all(&mut load, &artifact);
    let piece = Bytes::new(31).fill(16);
    load.write_chunk(COMPONENT_METADATA, 64, &piece, flat_hash(&piece))
        .expect("a metadata piece past a hole");
    match load.seal().err().expect("a hole") {
        NvidiaRefusal::ModelManifest(why) => assert!(why.contains("not complete"), "{why}"),
        other => panic!("{other:?}"),
    }
}

/// **An arena shorter than the manifest's is refused at begin**, before any write.
#[test]
fn a_short_arena_is_refused_at_begin() {
    let artifact = an_artifact();
    let admitted = admitted(&artifact.manifest);
    let short = vec![0_u8; admitted.arena_bytes as usize - 1];
    assert!(matches!(
        NvidiaModelLoad::begin(
            1,
            SecurityEnvelope {
                security_context: 1,
                tenant: 1,
            },
            1,
            2,
            &a_snapshot(&artifact.manifest, MXFP4),
            admitted,
            short,
        ),
        Err(NvidiaRefusal::OutOfRange)
    ));
}

/// **The vision tower's version 2 is computed as well** (ADR-0016 amendment of 2026-11-02): the same profile name with the
/// `F16` (code 2) row and the raw `Q8_0` source (code 9) the host widens to it. The capability row advertises the destinations the
/// tower reads (0, 1, 2) on the speech schedule and never code 9, a source encoding only.
///
/// **Mutation.** Leave code 2 out of the vision profile's rows: the row does not advertise it; list code 9 as a destination: the
/// host refuses the row.
#[test]
fn the_vision_tower_version_2_is_computed_with_f16_and_raw_q8_planes() {
    let profile = resident_profiles()
        .expect("the registry")
        .iter()
        .find(|profile| profile.name == "qwen3vl-vision-tower" && profile.version == 2)
        .expect("version 2");
    let tower = ProfileRefRepr::new(
        profile.name,
        profile.version,
        repr(&profile.body_hash),
        repr(&profile.schema_ref),
    )
    .expect("a reference");
    let row = capability_row(&tower).expect("version 2 is computed");
    row.validate(&tower).expect("a row the host admits");
    assert!(row.advertises(0) && row.advertises(1) && row.advertises(2) && !row.advertises(9));
    assert_eq!(row.supported_schedule_classes, 1 << 2);
    let v1 = capability_row(&reference("qwen3vl-vision-tower")).expect("version 1");
    assert!(!v1.advertises(9));
}

/// **The `qwen4-exp` version 3 profile's row is answered and admitted** (TF-P02-140): the stream engine's load asks it
/// first, and a row the host cannot admit fences the load before anything is read.
#[test]
fn the_qwen4_exp_gguf_profile_row_is_admitted() {
    let profile = resident_profiles()
        .expect("the registry")
        .iter()
        .find(|profile| {
            profile.name == super::NVIDIA_STREAM_PROFILE
                && profile.version == super::NVIDIA_STREAM_PROFILE_VERSION
        })
        .expect("the GGUF member's profile");
    let reference = ProfileRefRepr::new(
        profile.name,
        profile.version,
        repr(&profile.body_hash),
        repr(&profile.schema_ref),
    )
    .expect("a reference");
    let row = capability_row(&reference).expect("its row");
    row.validate(&reference).expect("a row the host admits");
}

/// **VoxCPM2's profile lists an MLX release's affine planes that this backend does not compute** (ADR-0071 amendment
/// of 2026-12-18): its row advertises the kept `Q8_0` and `Q4_0` codes and neither affine code (184 the codes, 185 the
/// resident form), and a VoxCPM2 manifest that stores a 185 plane is refused at admission by tensor and code, before
/// anything is allocated, where the same manifest with that plane in `Q8_0` passes the encoding check.
///
/// **Mutation caught:** VoxCPM2 left out of `lists_more_than_computed` (the row advertises 185), or 185 admitted by
/// `computes_in` for VoxCPM2 (the manifest is admitted).
#[test]
fn voxcpm2_s_affine_planes_are_refused() {
    use tenta_execution_artifact::{
        VOX_AFFINE, VOX_AFFINE_CODES, VOX_Q4_0, VOX_Q8_0, VOX_SCHEDULE_CLASS, VOXCPM2_PROFILE_NAME,
    };
    let voxcpm2 = reference(VOXCPM2_PROFILE_NAME);
    let row = capability_row(&voxcpm2).expect("its row");
    row.validate(&voxcpm2).expect("a row the host admits");
    assert!(row.advertises(VOX_Q8_0) && row.advertises(VOX_Q4_0));
    assert!(!row.advertises(VOX_AFFINE) && !row.advertises(VOX_AFFINE_CODES));
    assert!(!super::computes_in(VOXCPM2_PROFILE_NAME, VOX_AFFINE));

    let stored = |encoding: u32| {
        let mut manifest = an_artifact().manifest;
        manifest.profile = resident_profiles()
            .expect("the registry")
            .iter()
            .find(|profile| profile.name == VOXCPM2_PROFILE_NAME)
            .expect("the VoxCPM2 profile")
            .descriptor();
        manifest.schedule_class = VOX_SCHEDULE_CLASS;
        for tensor in &mut manifest.tensors {
            tensor.encoding = 0;
        }
        manifest.tensors[0].encoding = encoding;
        let manifest = manifest.with_derived_hashes().expect("derived hashes");
        let bytes = manifest.encode().expect("encoded");
        let address = repr(&manifest.content_address().expect("an address"));
        let mut snapshot = a_snapshot(&manifest, VOXCPM2_PROFILE_NAME);
        snapshot.shape.recurrence_present = 0;
        (
            manifest.tensors[0].name.clone(),
            admit_manifest(&bytes, address, &snapshot),
        )
    };
    let (_, kept) = stored(VOX_Q8_0);
    assert!(
        !matches!(&kept, Err(NvidiaRefusal::NotComputed(message)) if message.contains("destination encoding")),
        "{:?}",
        kept.err()
    );
    let (name, affine) = stored(VOX_AFFINE);
    assert!(
        matches!(&affine, Err(NvidiaRefusal::NotComputed(message))
            if *message == format!("tensor {name} names destination encoding {VOX_AFFINE}, which no kernel of this backend reads")),
        "{:?}",
        affine.err()
    );
}
