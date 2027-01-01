// =============================================================================
// File: model_load_tests.rs
// Description: Platform-independent tests of the model artifact load protocol (ABI group 13): the
//              capability row and the profiles it admits, manifest and policy admission, and one
//              load's leaf verification, poisoning and seal refusals over a host arena.
// Example: cargo test -p tenta-backend-apple-gpu model_load
// =============================================================================

use crate::model_load::{
    self, AdmittedManifest, COMPUTED_DESTINATIONS, ModelLoad, admit_manifest, capability_row,
    computed_profile,
};
use crate::nano_price::NanoSource;
use crate::refusal::AppleRefusal;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::repr::{
    ContentHashRepr, ModelArtifactLoadCapabilityRepr, ModelShapeRepr, ModelSnapshotRepr,
    ProfileRefRepr, SecurityEnvelope, WorkspacePolicyRepr,
};
use tenta_execution_artifact::{
    COMPONENT_CONSTANTS, COMPONENT_METADATA, COMPONENT_WEIGHTS, ExecutionManifest,
    ManifestTensorDescriptor, ProfileDescriptor, SpanDescriptor, TREE_CHUNK_BYTES, chunk_hash,
    chunk_leaves, resident_profiles, write_tree_hash,
};

pub(crate) const LEAF: usize = TREE_CHUNK_BYTES as usize;

pub(crate) fn a_hash(schema: &str, version: u32, value: u8) -> ContentHash {
    ContentHash::new(
        SchemaId::new(schema, version).expect("a schema"),
        [value; 32],
    )
}

pub(crate) fn repr(hash: &ContentHash) -> ContentHashRepr {
    ContentHashRepr::of(hash).expect("a wire hash")
}

/// The wire reference of the registered profile named `name`.
pub(crate) fn reference(name: &str) -> ProfileRefRepr {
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

pub(crate) fn descriptor(name: &str) -> ProfileDescriptor {
    resident_profiles()
        .expect("the registry")
        .iter()
        .find(|profile| profile.name == name)
        .expect("a registered profile")
        .descriptor()
}

pub(crate) fn leaf_bytes(length: usize, salt: u8) -> Vec<u8> {
    (0..length)
        .map(|index| (index % 251) as u8 ^ salt)
        .collect()
}

pub(crate) fn tensor(
    name: &str,
    encoding: u32,
    span: u32,
    offset: u64,
    bytes: &[u8],
) -> ManifestTensorDescriptor {
    ManifestTensorDescriptor {
        role: 0,
        name: name.to_owned(),
        dimensions: vec![bytes.len() as u64],
        encoding,
        span,
        offset,
        length: bytes.len() as u64,
        alignment: 4,
        chunks: chunk_leaves(bytes),
        hash: a_hash("tentaforge-model-tensor", 2, 0),
        provenance: "fixture".to_owned(),
    }
}

/// A dense-profile manifest: one weights tensor of `weights` at offset 0 of span 0, one constants
/// tensor of `constants` at offset 0 of span 1, the constants span right after the weights.
pub(crate) fn a_manifest(profile: &str, weights: &[u8], constants: &[u8]) -> ExecutionManifest {
    a_manifest_spanning(profile, weights, constants, weights.len() as u64)
}

/// [`a_manifest`] with a weights span of `weights_span` bytes, which may be longer than its tensor.
pub(crate) fn a_manifest_spanning(
    profile: &str,
    weights: &[u8],
    constants: &[u8],
    weights_span: u64,
) -> ExecutionManifest {
    let span = |ordinal: u32, kind: u32, arena_offset: u64, length: u64| SpanDescriptor {
        ordinal,
        kind,
        arena_offset,
        length,
        alignment: 256,
        hash: a_hash("tentaforge-model-span", 2, 0),
    };
    let constants_at = weights_span.div_ceil(256) * 256;
    ExecutionManifest {
        profile: descriptor(profile),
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
        tensors: vec![
            tensor("blk.0.attn_q.weight", 3, 0, 0, weights),
            tensor("output_norm.weight", 0, 1, 0, constants),
        ],
        sections: Vec::new(),
        regions: Vec::new(),
    }
    .with_derived_hashes()
    .expect("derived hashes")
}

pub(crate) fn a_snapshot(manifest: &ExecutionManifest, profile: &str) -> ModelSnapshotRepr {
    let hash = |value: u8| repr(&a_hash("tentaforge-model-source", 1, value));
    ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: hash(1),
        source_artifact_length: 1 << 20,
        profile: reference(profile),
        shape_hash: hash(4),
        shape: ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: 1,
            hidden: 256,
            feed_forward: 512,
            query_heads: 4,
            kv_heads: 2,
            head_dim: 64,
            kv_elements: 128,
            rotary_dim: 64,
            rope_base_bits: 10_000.0_f32.to_bits(),
            epsilon_bits: 1e-5_f32.to_bits(),
            context: 512,
            vocabulary: 8,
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
        },
        pinned_model_hash: hash(5),
        pinned_processors_hash: hash(6),
        pinned_configuration_hash: hash(7),
        snapshot_hash: repr(&manifest.model_snapshot_hash),
    }
}

pub(crate) fn admitted(manifest: &ExecutionManifest, profile: &str) -> AdmittedManifest {
    let bytes = manifest.encode().expect("encoded");
    let address = repr(&manifest.content_address().expect("an address"));
    admit_manifest(&bytes, address, &a_snapshot(manifest, profile)).expect("admitted")
}

pub(crate) const DENSE: &str = "amd-dense-native";

/// A load over a host arena as long as the manifest's.
fn a_load(weights: &[u8], constants: &[u8]) -> ModelLoad<Vec<u8>> {
    let manifest = a_manifest(DENSE, weights, constants);
    let admitted = admitted(&manifest, DENSE);
    let arena = vec![0_u8; usize::try_from(admitted.arena_bytes).expect("a small arena")];
    ModelLoad::begin(
        1,
        SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        1,
        2,
        &a_snapshot(&manifest, DENSE),
        admitted,
        Some(arena),
    )
}

pub(crate) fn write_hash(bytes: &[u8]) -> ContentHashRepr {
    repr(&write_tree_hash(bytes.len() as u64, &chunk_leaves(bytes)).expect("a node"))
}

pub(crate) fn flat_hash(bytes: &[u8]) -> ContentHashRepr {
    repr(&chunk_hash(bytes).expect("a flat hash"))
}

/// **The capability row is the kernels' table**: F32, row-major `Q4_K`/`Q6_K`, the interleaved
/// `Q8_0` step, `Q4_K` and `Q6_K` (6, 7, 8), resident `Q5_K` (registry 121), the dense and mixed
/// schedule classes — and it is a row the host admits for the dense profile and the hybrid one.
///
/// **Mutation.** Add code 5 (resident NVFP4) or drop the `Q5_K` registry bit: the row changes and
/// this fails.
#[test]
fn the_capability_row_is_what_the_metal_kernels_read() {
    let dense = reference(DENSE);
    let row = capability_row(&dense).expect("the dense profile is computed");
    row.validate(&dense).expect("a row the host admits");
    assert_eq!(row.supported_encodings, 0b1_1101_1001);
    assert_eq!(
        row.supported_registry_encodings,
        [1 << (121 - 64), 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(row.supported_schedule_classes, 0b11);
    assert_eq!(
        row.max_chunk_bytes,
        ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES
    );
    for code in [0, 3, 4, 6, 7, 8, 121] {
        assert!(row.advertises(code), "{code}");
    }
    for code in [1, 2, 5, 9, 120] {
        assert!(!row.advertises(code), "{code}");
    }
    assert_eq!(
        COMPUTED_DESTINATIONS.map(|(code, _)| code),
        [0, 3, 4, 6, 7, 8],
        "the table the row is derived from"
    );
    let hybrid = reference("qwen35-hybrid");
    capability_row(&hybrid)
        .expect("the hybrid profile is computed")
        .validate(&hybrid)
        .expect("a row the host admits");
}

/// **Gemma 4's text decoder is computed** (ADR-0016 amendment of 2026-12-02, slice 7): `computed_profile`, which both the
/// capability row and a load's begin ask, admits profile `gemma4-text`; its row advertises the F16 (2) and `Q4_0` (108)
/// codes the file stores, on the mixed schedule's class 1, and the host admits the row; no other profile may name those
/// two codes.
///
/// **Mutation caught:** the profile left out of `RUN_PROFILES` (refused as not run), `Q4_0` or F16 admitted for every
/// profile (`computes` answers them), or the row cut on the dense class.
#[test]
fn the_gemma4_text_profile_is_computed() {
    let reference = reference(tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME);
    model_load::computed_profile(&reference).expect("the Gemma 4 text profile is computed");
    let row = capability_row(&reference).expect("its row");
    row.validate(&reference).expect("a row the host admits");
    assert!(row.advertises(tenta_core_types::encoding_code::Q4_0_SOURCE));
    assert!(row.advertises(tenta_execution_artifact::GEMMA4_F16));
    assert_eq!(
        row.supported_schedule_classes,
        1 << tenta_execution_artifact::GEMMA4_SCHEDULE_CLASS
    );
    assert!(
        !model_load::computes(tenta_core_types::encoding_code::Q4_0_SOURCE)
            && !model_load::computes(tenta_execution_artifact::GEMMA4_F16)
    );
}

/// **Muse Glimmer's text decoder is computed** (ADR-0016 amendment of 2026-12-19): `computed_profile` admits profile
/// `muse-glimmer-text`, run by Gemma 4's program; its row advertises exactly the F32 (0) and row-major `Q4_K` (3) codes
/// its file stores, on the mixed schedule's class 1, and the host admits the row.
///
/// **Mutation caught:** the profile left out of `RUN_PROFILES` (refused as not run), the row cut on the dense class or
/// on every computed class, or a code the file does not store advertised (the computed codes' row).
#[test]
fn the_muse_glimmer_text_profile_is_computed() {
    let reference = reference(tenta_execution_artifact::MUSE_GLIMMER_TEXT_PROFILE_NAME);
    model_load::computed_profile(&reference).expect("the Muse Glimmer text profile is computed");
    let row = capability_row(&reference).expect("its row");
    row.validate(&reference).expect("a row the host admits");
    assert_eq!(
        row.supported_encodings,
        (1 << tenta_execution_artifact::MUSE_GLIMMER_F32)
            | (1 << tenta_execution_artifact::MUSE_GLIMMER_Q4_K)
    );
    assert_eq!(
        row.supported_registry_encodings,
        [0; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS]
    );
    assert_eq!(
        row.supported_schedule_classes,
        1 << tenta_execution_artifact::MUSE_GLIMMER_SCHEDULE_CLASS
    );
}

/// **A profile this backend has no run of is refused**: every registered profile has a run
/// recorded in `RUN_PROFILES` (the 27B's `amd-qwen38-mixed` since its frozen sequence ran on Metal),
/// so the refusal is shown on a reference that names no registered profile, and the list is shown
/// to cover the registry.
///
/// **Mutation.** Let `computed_profile` skip the run list or the registry lookup: the unregistered
/// reference is admitted; leave a profile out of `RUN_PROFILES`: the coverage check fails.
#[test]
fn the_profiles_this_backend_does_not_run_are_refused_by_name() {
    // A registered profile Metal has no engine for yet is listed here and refused by name.
    const NOT_YET_ON_METAL: [(&str, &str); 2] = [
        (
            "routed-experts",
            "no Metal engine for the routed-experts schedule class",
        ),
        ("qwen3-asr", "no Metal engine for the Qwen3-ASR audio tower"),
    ];
    for profile in resident_profiles().expect("the registry") {
        let run = model_load::RUN_PROFILES
            .iter()
            .any(|(name, _)| *name == profile.name);
        let pending = NOT_YET_ON_METAL
            .iter()
            .any(|(name, _)| *name == profile.name);
        assert!(
            run != pending,
            "{} has no recorded Metal run and is not listed as pending",
            profile.name
        );
        if pending {
            assert!(
                capability_row(&reference(profile.name)).is_err(),
                "{} is refused until it runs on Metal",
                profile.name
            );
        }
    }
    // the routed-stream profile is computed on the Stream program's class, its row listing the profile's own codes
    let stream = capability_row(&reference(
        tenta_execution_artifact::ROUTED_STREAM_PROFILE_NAME,
    ))
    .expect("the routed-stream row");
    assert_eq!(
        stream.supported_schedule_classes,
        1 << tenta_execution_artifact::STREAM_SCHEDULE_CLASS
    );
    let mut unknown = reference("amd-qwen38-mixed");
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
        Err(AppleRefusal::NotComputed(_))
    ));
    // Q5_K's source code is never a destination; its resident code is.
    assert!(!model_load::computes(120) && model_load::computes(121));
    // The FP4 and BF16 residents have kernels (codes 5, 71 and 95); only the profiles that store
    // them may name them.
    assert!(
        model_load::has_kernel_for(5)
            && model_load::has_kernel_for(71)
            && model_load::has_kernel_for(95)
            && !model_load::computes(5),
        "a tensor of an admitted profile still cannot carry them"
    );
    for name in [
        DENSE,
        "qwen35-hybrid",
        "amd-llama-bidirectional",
        "amd-gemma-embedding2",
        "amd-qwen3-dense",
        "amd-qwen36-nvfp4",
        "amd-qwen38-mxfp4",
        "amd-qwen38-mixed",
        tenta_execution_artifact::VOXCPM2_PROFILE_NAME,
    ] {
        assert!(computed_profile(&reference(name)).is_ok(), "{name}");
    }
    // Their rows name what their own bodies store: NVFP4 and the `Q8_0` step beside the F32
    // constants; BF16 and MXFP4 in the registry.
    let nvfp4 = capability_row(&reference("amd-qwen36-nvfp4")).expect("the NVFP4 row");
    assert_eq!(nvfp4.supported_encodings, (1 << 0) | (1 << 5) | (1 << 6));
    let mxfp4 = capability_row(&reference("amd-qwen38-mxfp4")).expect("the MXFP4 row");
    assert_eq!(mxfp4.supported_encodings, 1 << 0);
    let ordinal = |code: u32| code - tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE;
    let bits = (1_u64 << ordinal(tenta_core_types::encoding_code::BF16_RESIDENT))
        | (1_u64 << ordinal(tenta_core_types::encoding_code::MXFP4_RESIDENT));
    assert_eq!(mxfp4.supported_registry_encodings[0], bits);
}

/// **A manifest is admitted only as the load declares it and as this backend computes it.**
///
/// **Mutation.** Drop the content-address comparison, the snapshot comparison or the
/// per-tensor encoding check: one of the refusals below disappears.
#[test]
fn a_manifest_is_admitted_only_as_declared_and_computed() {
    let weights = leaf_bytes(LEAF + 512, 1);
    let constants = leaf_bytes(64, 2);
    let manifest = a_manifest(DENSE, &weights, &constants);
    let bytes = manifest.encode().expect("encoded");
    let address = repr(&manifest.content_address().expect("an address"));
    let snapshot = a_snapshot(&manifest, DENSE);
    let admitted = admit_manifest(&bytes, address, &snapshot).expect("admitted");
    assert_eq!(
        admitted.arena_bytes,
        (weights.len() as u64).div_ceil(256) * 256 + constants.len() as u64,
        "the arena reaches the end of the furthest span"
    );

    let mut wrong_address = address;
    wrong_address.digest[0] ^= 1;
    assert!(matches!(
        admit_manifest(&bytes, wrong_address, &snapshot),
        Err(AppleRefusal::ArtifactHashMismatch)
    ));

    let mut other_snapshot = snapshot;
    other_snapshot.snapshot_hash.digest[0] ^= 1;
    assert!(matches!(
        admit_manifest(&bytes, address, &other_snapshot),
        Err(AppleRefusal::ModelManifest(_))
    ));

    // A destination this backend has no kernel for, inside a profile it does admit.
    let mut interleaved = manifest.clone();
    interleaved.tensors[0].encoding = 5;
    let interleaved = interleaved.with_derived_hashes().expect("hashes");
    let interleaved_bytes = interleaved.encode().expect("encoded");
    let interleaved_address = repr(&interleaved.content_address().expect("an address"));
    match admit_manifest(
        &interleaved_bytes,
        interleaved_address,
        &a_snapshot(&interleaved, DENSE),
    ) {
        Err(AppleRefusal::NotComputed(why)) => assert!(why.contains("encoding 5"), "{why}"),
        Err(other) => panic!("code 5 is refused as not computed: {other:?}"),
        Ok(_) => panic!("code 5 is not computed"),
    }

    // The mixed schedule class under the dense profile: the hybrid engine would read a dense arena.
    let mut mixed = manifest.clone();
    mixed.schedule_class = 1;
    let mixed = mixed.with_derived_hashes().expect("hashes");
    match admit_manifest(
        &mixed.encode().expect("encoded"),
        repr(&mixed.content_address().expect("an address")),
        &a_snapshot(&mixed, DENSE),
    ) {
        Err(AppleRefusal::NotComputed(why)) => assert!(why.contains("class 1"), "{why}"),
        Err(other) => panic!("class 1 under the dense profile is refused: {other:?}"),
        Ok(_) => panic!("class 1 under the dense profile is admitted"),
    }

    // The dense class under the mixed profile, the same refusal the other way.
    let qwen = a_manifest("qwen35-hybrid", &weights, &constants);
    assert!(matches!(
        admit_manifest(
            &qwen.encode().expect("encoded"),
            repr(&qwen.content_address().expect("an address")),
            &a_snapshot(&qwen, "qwen35-hybrid"),
        ),
        Err(AppleRefusal::NotComputed(_))
    ));
    // And the same manifest at its profile's class is admitted.
    let mut hybrid = qwen.clone();
    hybrid.schedule_class = 1;
    let hybrid = hybrid.with_derived_hashes().expect("hashes");
    admit_manifest(
        &hybrid.encode().expect("encoded"),
        repr(&hybrid.content_address().expect("an address")),
        &a_snapshot(&hybrid, "qwen35-hybrid"),
    )
    .expect("the hybrid class under the hybrid profile");
}

/// **NemoChonk Nano's FP16 prompt is honoured by what the file stores**: every matrix of a prompt in a type the units read
/// where it lies. Any other declines a preferred entry and refuses a required one by name; the head's type is the exact
/// product's and decides nothing.
#[test]
fn a_nano_prompt_runs_on_the_units_only_over_the_types_they_read() {
    use crate::precision::resolve_plan;
    use tenta_device::plugin::repr::{
        ModelShapeRepr, PrecisionRoleRepr as Role, precision_role as role,
    };
    // the registry's encodings
    const Q8_0: u32 = 9;
    const MXFP4: u32 = 180;
    const Q6_K: u32 = 4;
    const Q5_K: u32 = 120;
    const IQ3_XXS: u32 = 154;
    const F32: u32 = 0;
    const BF16: u32 = 1;
    let of = |name: &str, encoding: u32| {
        let stride = match encoding {
            Q8_0 => 272,
            MXFP4 => 136,
            Q6_K => 210,
            IQ3_XXS => 98,
            F32 => 1024,
            BF16 => 512,
            _ => 176,
        };
        let mut own = tensor(name, encoding, 0, 0, &vec![0; 2 * stride]);
        own.dimensions = vec![256, 2];
        own
    };
    let read = [
        ("blk.0.attn_k.weight", Q8_0),
        ("blk.0.ffn_up.weight", Q8_0),
        ("blk.4.ffn_latent_down.weight", Q8_0),
        ("blk.4.ffn_up_exps.weight", MXFP4),
        ("blk.4.ffn_down_exps.weight", MXFP4),
        ("blk.4.ffn_gate_inp.weight", F32),
        ("blk.0.ssm_alpha.weight", BF16),
        ("blk.2.indexer.proj.weight", F32),
        ("output.weight", Q5_K),
    ];
    let shape = ModelShapeRepr::nemochonk_nano();
    let decided = |requirement: u32, swapped: Option<(usize, u32)>| {
        let mut manifest = a_manifest("nemochonk-nano", &[], &[]);
        let tensors = read.iter().enumerate().map(|(at, &(name, encoding))| {
            of(
                name,
                swapped
                    .filter(|own| own.0 == at)
                    .map_or(encoding, |own| own.1),
            )
        });
        manifest.tensors = tensors.collect();
        let blocks = tenta_core_types::encoding_code::PLAN_Q8_BLOCKS;
        let entry = Role::request(role::PROMPT_ACTIVATION, requirement, blocks, [0; 4]);
        let mut plan = resolve_plan(&[entry], Some(&shape)).expect("an entry the kernels have");
        plan.decide_nano(&manifest, Some(NanoSource::Gguf))
            .map(|()| (plan.nano_asked().units, plan.answers[0]))
    };
    // the wide word a seat is offered goes with the units, and an entry that offered none keeps its answer
    let offered = |swapped: (usize, u32), word: u64| {
        let mut manifest = a_manifest("nemochonk-nano", &[], &[]);
        let tensors = read.iter().enumerate().map(|(at, &(name, encoding))| {
            of(name, if swapped.0 == at { swapped.1 } else { encoding })
        });
        manifest.tensors = tensors.collect();
        let blocks = tenta_core_types::encoding_code::PLAN_Q8_BLOCKS;
        let asked = [
            Role::request(
                role::PROMPT_PASS,
                Role::PREFERRED,
                Role::NATIVE,
                [256, 0, word, 0],
            ),
            Role::request(role::PROMPT_ACTIVATION, Role::PREFERRED, blocks, [0; 4]),
        ];
        let mut plan = resolve_plan(&asked, Some(&shape)).expect("an entry the kernels have");
        plan.decide_nano(&manifest, Some(NanoSource::Gguf))
            .expect("a preferred entry");
        let class = crate::model_load::NANO_SCHEDULE_CLASS;
        let pass = plan.answers[0];
        (
            plan.offered,
            plan.runs_offered(class),
            pass.parameters,
            pass.reason,
        )
    };
    let (units, exact) = ((1, BF16), (0, F32));
    let word = crate::nano_price::PROMPT_ROWS as u64;
    let kept = Role::REASON_HONOURED;
    assert_eq!(
        offered(units, word),
        (Some(word), true, [256, 0, word, 0], kept)
    );
    assert_eq!(
        offered(units, 2 * word),
        (Some(2 * word), false, [256, 0, 2 * word, 0], kept)
    );
    assert_eq!(
        offered(exact, word),
        (None, true, [256, 0, 0, 0], Role::REASON_NOT_COMPUTED)
    );
    for own in [units, exact] {
        assert_eq!(offered(own, 0), (None, true, [256, 0, 0, 0], kept));
    }
    let read_too = [(0, Q6_K), (1, BF16), (3, IQ3_XXS), (4, Q5_K), (6, Q8_0)];
    for swapped in read_too.map(Some).into_iter().chain([None]) {
        for (requirement, required) in [(Role::PREFERRED, false), (Role::REQUIRED, true)] {
            let (units, answer) = decided(requirement, swapped).expect("types the units read");
            assert_eq!(units, Some(required));
            assert!(answer.honoured());
        }
    }
    // a dense matrix in `f32` or in the experts' type, an expert bank in BF16, and rates too few to decode
    for swapped in [(0, F32), (1, MXFP4), (4, BF16), (6, Q6_K), (7, Q8_0)] {
        let (units, answer) = decided(Role::PREFERRED, Some(swapped)).expect("a declined entry");
        assert_eq!(units, None);
        assert_eq!((answer.encoding, answer.parameters), (Role::NATIVE, [0; 4]));
        assert_eq!(answer.reason, Role::REASON_NOT_COMPUTED);
        let refused = decided(Role::REQUIRED, Some(swapped)).expect_err("a required entry");
        assert!(refused.contains("prompt-activation"), "{refused}");
    }
}

/// **FP16 prompt rows are the word of NemoChonk Nano's original release and of nothing else**: `fp16` of the release with one
/// term an operand is honoured, the wide word with it, and the effective plan says it. `q8` of the release, `fp16` of a GGUF,
/// even one of the release's types, of a release with a matrix packed again, of another model and of any other parameters are
/// declined where they are preferred and refused by name where they are required. Codes of decode rows are not the release's.
///
/// **Mutation:** decide by the types alone: a GGUF of BF16 and MXFP4 runs under the release's word.
#[test]
fn fp16_prompt_rows_are_the_word_of_the_nano_release_alone() {
    use crate::precision::{PromptProduct, resolve_plan};
    use tenta_core_types::encoding_code::{PLAN_FP16, PLAN_INT16, PLAN_Q8_BLOCKS};
    use tenta_device::plugin::repr::{
        ModelShapeRepr, PrecisionRoleRepr as Role, precision_role as role,
    };
    // the registry's encodings, and the bytes of 256 columns
    const F32: (u32, usize) = (0, 1024);
    const BF16: (u32, usize) = (1, 512);
    const MXFP4: (u32, usize) = (180, 136);
    const Q8_0: (u32, usize) = (9, 272);
    let read = [
        ("blk.0.attn_k.weight", BF16),
        ("blk.4.ffn_latent_down.weight", BF16),
        ("blk.4.ffn_up_exps.weight", MXFP4),
        ("blk.4.ffn_down_exps.weight", MXFP4),
        ("blk.4.ffn_gate_inp.weight", F32),
        ("blk.0.ssm_alpha.weight", BF16),
        ("output.weight", BF16),
    ];
    let nano = ModelShapeRepr::nemochonk_nano();
    let word = crate::nano_price::PROMPT_ROWS as u64;
    let half = (PLAN_FP16, [1, 0, 0, 0]);
    let (release, gguf) = (Some(NanoSource::Release), Some(NanoSource::Gguf));
    // what is asked and required, whether of the release, and the tensor stored as Q8_0 instead
    let decided = |(encoding, parameters): (u32, [u64; 4]),
                   requirement: u32,
                   source: Option<NanoSource>,
                   packed: Option<usize>| {
        let mut manifest = a_manifest("nemochonk-nano", &[], &[]);
        let tensors = read.iter().enumerate().map(|(at, &(name, own))| {
            let (encoding, stride) = if packed == Some(at) { Q8_0 } else { own };
            let mut own = tensor(name, encoding, 0, 0, &vec![0; 2 * stride]);
            own.dimensions = vec![256, 2];
            own
        });
        manifest.tensors = tensors.collect();
        let asked = [
            Role::request(
                role::PROMPT_PASS,
                Role::PREFERRED,
                Role::NATIVE,
                [256, 0, word, 0],
            ),
            Role::request(role::PROMPT_ACTIVATION, requirement, encoding, parameters),
            Role::request(role::DECODE_ACTIVATION, Role::PREFERRED, PLAN_INT16, [0; 4]),
        ];
        let mut plan = resolve_plan(&asked, Some(&nano))?;
        plan.decide_nano(&manifest, source)?;
        Ok::<_, String>(plan)
    };
    for (requirement, required) in [(Role::PREFERRED, false), (Role::REQUIRED, true)] {
        let plan = decided(half, requirement, release, None).expect("the release's word");
        let asked = plan.nano_asked();
        assert_eq!((asked.units, asked.codes), (Some(required), None));
        assert_eq!(plan.offered, Some(word));
        assert!(plan.runs_offered(crate::model_load::NANO_SCHEDULE_CLASS));
        let own = plan.answers[1];
        assert!(own.honoured());
        assert_eq!((own.encoding, own.parameters), half);
        assert_eq!(plan.answers[2].reason, Role::REASON_NOT_COMPUTED);
        let effective = |prompt| {
            let entries = plan.effective(256, prompt, None);
            [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION].map(|id| {
                let own = entries.iter().find(|entry| entry.role == id);
                own.map(|own| (own.encoding, own.parameters, own.reason))
                    .expect("the entry")
            })
        };
        let native = (Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED);
        assert_eq!(
            effective(PromptProduct::Units { codes: false }),
            [(half.0, half.1, Role::REASON_HONOURED), native]
        );
        assert_eq!(effective(PromptProduct::Native), [native; 2]);
    }
    let others = [
        ((PLAN_Q8_BLOCKS, [0; 4]), release, None),
        (half, gguf, None),
        (half, release, Some(0)),
        ((PLAN_FP16, [0; 4]), release, None),
        ((PLAN_FP16, [2, 0, 0, 0]), release, None),
        ((PLAN_FP16, [1, 1, 0, 0]), release, None),
    ];
    for (asked, source, packed) in others {
        let plan = decided(asked, Role::PREFERRED, source, packed).expect("a declined entry");
        let own = plan.answers[1];
        assert_eq!(plan.nano_asked().units, None, "{asked:?}");
        assert_eq!((own.encoding, own.parameters), (Role::NATIVE, [0; 4]));
        assert_eq!(own.reason, Role::REASON_NOT_COMPUTED);
        let refused = decided(asked, Role::REQUIRED, source, packed);
        let refused = refused.map(|_| ()).expect_err("a required entry");
        assert!(refused.contains("prompt-activation"), "{refused}");
    }
    // a source nothing names is refused before a word is chosen for it, preferred or not
    for asked in [half, (PLAN_Q8_BLOCKS, [0; 4])] {
        for requirement in [Role::PREFERRED, Role::REQUIRED] {
            let refused = decided(asked, requirement, None, None).map(|_| ());
            let refused = refused.expect_err("a file of no source");
            assert!(refused.contains("source of its weights"), "{refused}");
        }
    }
    let manifest = a_manifest("nemochonk-nano", &[], &[]);
    for bytes in [&[][..], &[0; 64]] {
        assert_eq!(NanoSource::of_metadata(bytes, &manifest), None);
    }
    let mut snapshot = a_snapshot(&manifest, "nemochonk-nano");
    let mut named = |domain: &str| {
        let domain = tenta_core_types::SchemaId::new(domain, 1).expect("a domain");
        snapshot.source_artifact_hash = repr(&ContentHash::new(domain, [7; 32]));
        NanoSource::of_snapshot(&snapshot)
    };
    assert_eq!(named("nemochonk-release"), release);
    assert_eq!([named("gguf-set"), named("gguf-artifact")], [gguf; 2]);
    assert_eq!(named("model-snapshot"), None);
    // no other model computes it, whoever asks
    let hybrid = crate::plugin_tests::qwen35_shape(24, 1_024, 3_584, 8, 2, 16);
    let muse = crate::dspine::muse_glimmer_30b_shape();
    for shape in [None, Some(hybrid), Some(muse)] {
        let ask = |requirement| {
            let entry = Role::request(role::PROMPT_ACTIVATION, requirement, half.0, half.1);
            resolve_plan(&[entry], shape.as_ref())
        };
        let plan = ask(Role::PREFERRED).expect("a declined entry");
        assert_eq!(plan.answers[0].reason, Role::REASON_NOT_COMPUTED);
        assert!(plan.prompt_units.is_none());
        let refused = ask(Role::REQUIRED)
            .map(|_| ())
            .expect_err("a required entry");
        assert!(refused.contains("prompt-activation"), "{refused}");
    }
}

/// **NemoChonk Nano's decode rows are 16-bit codes beside a prompt on the units, over the matrices of the types they are
/// faster in**: a file without one, or any other plan, declines a preferred entry, which the effective plan says too, and
/// refuses a required one by name.
///
/// **Mutation:** let the codes run beside an exact prompt, or a file of `Q6_K` alone be coded: a load says a product it has not.
#[test]
fn a_nano_decode_row_is_coded_over_the_types_its_kernels_are_faster_in() {
    use crate::precision::{PromptProduct, resolve_plan};
    use tenta_core_types::encoding_code::{PLAN_INT16, PLAN_Q8_BLOCKS};
    use tenta_device::plugin::repr::{
        ModelShapeRepr, PrecisionRoleRepr as Role, precision_role as role,
    };
    // the registry's encodings, and the bytes of 256 columns
    const Q8_0: (u32, usize) = (9, 272);
    const MXFP4: (u32, usize) = (180, 136);
    const Q6_K: (u32, usize) = (4, 210);
    let read = [
        ("blk.0.attn_k.weight", Q8_0),
        ("blk.4.ffn_latent_down.weight", Q8_0),
        ("blk.4.ffn_up_exps.weight", MXFP4),
        ("blk.4.ffn_down_exps.weight", MXFP4),
        ("blk.2.indexer.attn_k.weight", Q8_0),
        ("output.weight", Q8_0),
    ];
    let shape = ModelShapeRepr::nemochonk_nano();
    let decided = |requirement: u32, prompt: bool, swapped: &[usize]| {
        let mut manifest = a_manifest("nemochonk-nano", &[], &[]);
        let tensors = read.iter().enumerate().map(|(at, &(name, own))| {
            let (encoding, stride) = if swapped.contains(&at) { Q6_K } else { own };
            let mut own = tensor(name, encoding, 0, 0, &vec![0; 2 * stride]);
            own.dimensions = vec![256, 2];
            own
        });
        manifest.tensors = tensors.collect();
        let units = Role::request(
            role::PROMPT_ACTIVATION,
            Role::PREFERRED,
            PLAN_Q8_BLOCKS,
            [0; 4],
        );
        let codes = Role::request(role::DECODE_ACTIVATION, requirement, PLAN_INT16, [0; 4]);
        let asked = [units, codes];
        let mut plan = resolve_plan(&asked[usize::from(!prompt)..], Some(&shape))?;
        plan.decide_nano(&manifest, Some(NanoSource::Gguf))?;
        let ran = |codes: bool| {
            let effective = plan.effective(256, PromptProduct::Units { codes }, None);
            let own = effective
                .iter()
                .find(|entry| entry.role == role::DECODE_ACTIVATION);
            own.map(|own| (own.encoding, own.reason))
                .expect("the decode entry")
        };
        Ok::<_, String>((plan.nano_asked().codes, [ran(true), ran(false)]))
    };
    let (kept, declined) = (Role::REASON_HONOURED, Role::REASON_NOT_COMPUTED);
    // one coded matrix is enough, and the index's are the exact products'
    for swapped in [&[][..], &[0, 1, 4, 5], &[0, 1, 2, 3, 4]] {
        for (requirement, required) in [(Role::PREFERRED, false), (Role::REQUIRED, true)] {
            let own = decided(requirement, true, swapped).expect("types the kernels read");
            let ran = [(PLAN_INT16, kept), (Role::NATIVE, declined)];
            assert_eq!(own, (Some(required), ran));
        }
    }
    let others = [(true, &[0, 1, 2, 3, 5][..]), (false, &[])];
    for (prompt, swapped) in others {
        let own = decided(Role::PREFERRED, prompt, swapped).expect("a declined entry");
        assert_eq!(own, (None, [(Role::NATIVE, declined); 2]), "{swapped:?}");
        let refused = decided(Role::REQUIRED, prompt, swapped).expect_err("a required entry");
        assert!(refused.contains("decode-activation"), "{refused}");
    }
}

/// Exercise all target formats and reject invalid metadata after a valid prefix.
#[test]
fn nano_products_cover_the_manifest_and_price_every_lookup_table() {
    let of = |name: &str, encoding: u32, stride: usize| {
        let mut own = tensor(name, encoding, 0, 0, &vec![0; 2 * stride]);
        own.dimensions = vec![256, 2];
        own
    };
    // (GGUF type, its encoding in the registry, the bytes of 256 columns)
    let decoded = [
        (0, 0, 1024),
        (30, 1, 512),
        (8, 9, 272),
        (39, 180, 136),
        (12, 3, 144),
        (13, 120, 176),
        (14, 4, 210),
        (18, 154, 98),
        (21, 156, 110),
        (16, 148, 66),
        (17, 150, 74),
        (22, 152, 82),
        (19, 158, 50),
        (23, 132, 136),
    ];
    let mut tensors = decoded
        .iter()
        .map(|&(code, encoding, stride)| of(&format!("type.{code}"), encoding, stride))
        .collect::<Vec<_>>();
    assert_eq!(model_load::admit_nano_types(&tensors), Ok(()));
    tensors.push(of("invalid.weight", u32::MAX, 66));
    assert!(model_load::admit_nano_types(&tensors).is_err());
    let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
    for (code, size) in crate::nano_price::BOOKED {
        let words = tenta_quant::packed_lanes::compile(&registry, code).unwrap();
        assert_eq!(words.len(), size, "type {code}");
        if matches!(code, 18 | 21) {
            continue;
        }
        // The shader shares one multiplier, literal and sign source across four columns.
        for group in words[..4096].as_chunks::<64>().0 {
            let field = |i: usize, f: usize| {
                let start = 16 * i + 4 * f;
                u32::from_le_bytes(group[start..start + 4].try_into().unwrap())
            };
            for i in 0..4 {
                assert_eq!(field(i, 1), field(0, 1));
                if code == 23 {
                    continue;
                }
                assert_eq!(field(i, 0), field(0, 0));
                assert_eq!(field(i, 3) & 255, (field(0, 3) & 255) + i as u32);
                assert!(field(i, 3) & 255 < 8);
                if code == 22 {
                    assert_eq!(field(i, 2), field(0, 2) + i as u32);
                    assert_eq!(field(i, 2) >> 3, field(0, 2) >> 3);
                } else {
                    assert_eq!(field(i, 2), field(0, 2));
                    if matches!(code, 16 | 17) {
                        assert_eq!(field(i, 3) >> 8, (field(0, 3) >> 8) + i as u32);
                        assert!(field(i, 3) >> 8 < 8);
                    }
                }
            }
        }
    }
}

#[test]
fn closed_encoder_loads_refuse_other_geometry_and_storage_before_arena_admission() {
    for (name, layers, hidden, ff, heads, kv, width, vocabulary, context, rope, epsilon) in [
        (
            "amd-llama-bidirectional",
            16,
            2048,
            8192,
            32,
            8,
            64,
            128256,
            131072,
            500000.0_f32,
            1.0e-5_f32,
        ),
        (
            "amd-gemma-embedding2",
            24,
            512,
            2048,
            4,
            1,
            512,
            262144,
            262144,
            1000000.0_f32,
            1.0e-6_f32,
        ),
        (
            "amd-qwen3-dense",
            28,
            1024,
            3072,
            16,
            8,
            128,
            151669,
            40960,
            1e6_f32,
            1e-6_f32,
        ),
        (
            "amd-qwen3-dense",
            36,
            2560,
            9728,
            32,
            8,
            128,
            151669,
            40960,
            1e6_f32,
            1e-6_f32,
        ),
        (
            "amd-qwen3-dense",
            28,
            1024,
            3072,
            16,
            8,
            128,
            151936,
            40960,
            3.5e6_f32,
            1e-6_f32,
        ),
        (
            "amd-qwen3-dense",
            28,
            1024,
            3072,
            16,
            8,
            128,
            151936,
            32768,
            3.5e6_f32,
            1e-6_f32,
        ),
        (
            "amd-qwen3-dense",
            28,
            1024,
            3072,
            16,
            8,
            128,
            151936,
            131072,
            1e6_f32,
            1e-6_f32,
        ),
    ] {
        let mut manifest = a_manifest(name, &leaf_bytes(512, 1), &leaf_bytes(64, 2));
        manifest.schedule_class = 1;
        manifest.tensors[0].encoding = 6;
        let manifest = manifest.with_derived_hashes().expect("derived");
        let mut snapshot = a_snapshot(&manifest, name);
        snapshot.shape = ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers,
            hidden,
            feed_forward: ff,
            query_heads: heads,
            kv_heads: kv,
            head_dim: width,
            kv_elements: kv * width,
            rotary_dim: width,
            rope_base_bits: rope.to_bits(),
            epsilon_bits: epsilon.to_bits(),
            context,
            vocabulary,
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
        let row = capability_row(&snapshot.profile).expect("closed row");
        assert_eq!(
            row.supported_encodings,
            match name {
                "amd-qwen3-dense" => (1 << 0) | (1 << 6) | (1 << 8),
                "amd-gemma-embedding2" => {
                    (1 << 0) | (1 << 3) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 8)
                }
                _ => (1 << 0) | (1 << 6),
            }
        );
        assert_eq!(row.supported_schedule_classes, 1 << 1);
        if name == "amd-qwen3-dense" {
            // the computed registry codes and the BF16 resident the encoder reads as released (71)
            let bf16 = tenta_core_types::encoding_code::BF16_RESIDENT
                - tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE;
            assert_eq!(
                row.supported_registry_encodings,
                [(1 << 57) | (1 << bf16), 1 << 57, 0, 0, 0, 0, 0, 0]
            );
            assert!(row.advertises(185) && !row.advertises(184));
            assert!(row.advertises(tenta_core_types::encoding_code::BF16_RESIDENT));
        } else if name == "amd-gemma-embedding2" {
            assert!(row.advertises(121) && !row.advertises(185));
        } else {
            assert!(
                row.supported_registry_encodings
                    .iter()
                    .all(|word| *word == 0)
            );
        }
        let policy = WorkspacePolicyRepr {
            selected_context: 8192,
            seats: 1,
            prefill_chunk_tokens: 512,
            pool_kind: WorkspacePolicyRepr::POOL_FIT_BUDGET,
            pool_value: 64 << 20,
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_reserved: 0,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats_reserved: 0,
        };
        assert!(matches!(
            crate::placement::seat_plan(
                &policy,
                &snapshot.shape,
                Some(1 << 30),
                0,
                16384,
                crate::placement::CacheKind::Half,
            ),
            Err(AppleRefusal::PlacementUnanswered(
                "the workspace's pool holds no block: the device has no room for one"
            ))
        ));
        let bytes = manifest.encode().expect("encoded");
        let address = repr(&manifest.content_address().expect("address"));
        admit_manifest(&bytes, address, &snapshot)
            .expect("the closed geometry and Q8 storage are admitted");
        let mut other = snapshot;
        other.shape.rotary_dim /= 2;
        assert!(
            matches!(admit_manifest(&bytes,address,&other),Err(AppleRefusal::NotComputed(text)) if text.contains("verified Metal shape"))
        );
        let mut other = snapshot;
        other.shape.rope_base_bits = 10000.0_f32.to_bits();
        assert!(
            matches!(admit_manifest(&bytes,address,&other),Err(AppleRefusal::NotComputed(text)) if text.contains("verified Metal shape"))
        );
        let mut other = manifest.clone();
        other.tensors[0].encoding = 5;
        let other = other.with_derived_hashes().expect("derived");
        assert!(
            matches!(admit_manifest(&other.encode().expect("encoded"),repr(&other.content_address().expect("address")),&snapshot),
            Err(AppleRefusal::NotComputed(text)) if text.contains("encoding 5"))
        );
    }
}

/// **A weight ceiling below the arena is the disk tier's to honour** (ADR-0040 amendment of
/// 2026-10-06): the policy keeps the arena whole unless `--weights-on-card` is below it, and then the
/// arena is placed only when the host sets its tiers.
///
/// **Mutation.** Treat a ceiling equal to the arena as below it, or a fit as a ceiling: a row fails.
#[test]
fn a_weight_ceiling_below_the_arena_waits_for_the_disk_tier() {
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
        selected_context: 512,
        prefill_chunk_tokens: 64,
    };
    assert!(model_load::whole_on_device(
        &policy(WorkspacePolicyRepr::WEIGHTS_FIT, 0),
        4096
    ));
    assert!(model_load::whole_on_device(
        &policy(WorkspacePolicyRepr::WEIGHTS_WHOLE, 0),
        4096
    ));
    assert!(model_load::whole_on_device(
        &policy(WorkspacePolicyRepr::WEIGHTS_AT_MOST, 4096),
        4096
    ));
    assert!(!model_load::whole_on_device(
        &policy(WorkspacePolicyRepr::WEIGHTS_AT_MOST, 4095),
        4096
    ));
}

/// **A write whose bytes are the manifest's is placed where its span says; the seal still refuses
/// the leaf that never arrived, by name.**
///
/// **Mutation.** The `fill(true)` after a verified write dropped (the seal then names leaf 0), or
/// the seal's leaf check dropped (it then fails later, on the metadata, not on the leaf).
#[test]
fn a_matching_weights_write_is_placed_and_the_missing_leaf_refuses_the_seal() {
    let weights = leaf_bytes(2 * LEAF + 100, 3);
    let mut load = a_load(&weights, &leaf_bytes(64, 4));
    let head = &weights[..LEAF];
    load.write_chunk(COMPONENT_WEIGHTS, 0, head, write_hash(head))
        .expect("one leaf the manifest declares");
    match load.seal().err().expect("leaf 1 was never written") {
        AppleRefusal::ModelManifest(why) => assert!(
            why.contains("weights leaf 1 of tensor blk.0.attn_q.weight was never written"),
            "{why}"
        ),
        other => panic!("the refusal is the leaf ledger's: {other:?}"),
    }
}

/// **One changed byte is refused by the call that carried it, naming its leaf, and the load is
/// poisoned: its arena is released at once and nothing more is taken or sealed.**
///
/// **Mutation.** The leaf comparison removed; the poison not releasing the arena.
#[test]
fn a_changed_leaf_is_refused_by_name_and_poisons_the_load() {
    let weights = leaf_bytes(3 * LEAF, 5);
    let mut load = a_load(&weights, &leaf_bytes(64, 6));
    let mut changed = weights[LEAF..].to_vec();
    changed[LEAF + 17] ^= 0x40;
    assert_eq!(
        load.write_chunk(
            COMPONENT_WEIGHTS,
            LEAF as u64,
            &changed,
            write_hash(&changed)
        ),
        Err(AppleRefusal::ModelChunkMismatch {
            tensor: "blk.0.attn_q.weight".to_owned(),
            leaf: 2,
        })
    );
    assert!(load.poisoned());
    assert!(load.arena_released(), "the arena goes with the poison");
    assert_eq!(
        load.write_chunk(COMPONENT_WEIGHTS, 0, &weights, write_hash(&weights)),
        Err(AppleRefusal::ModelLoadPoisoned)
    );
    assert!(matches!(load.seal(), Err(AppleRefusal::ModelLoadPoisoned)));
}

/// **A write off the leaf grid, past its tensor, or carrying a node that is not its own is refused
/// before it can count.**
///
/// **Mutation.** The grid check dropped; the node comparison dropped.
#[test]
fn writes_off_the_grid_or_with_a_wrong_node_are_refused() {
    let weights = leaf_bytes(2 * LEAF, 7);
    let constants = leaf_bytes(64, 8);
    let off_grid = &weights[1..LEAF + 1];
    let mut load = a_load(&weights, &constants);
    assert!(matches!(
        load.write_chunk(COMPONENT_WEIGHTS, 1, off_grid, write_hash(off_grid)),
        Err(AppleRefusal::ModelChunkMismatch { leaf: 0, .. })
    ));
    let mut load = a_load(&weights, &constants);
    let short = &weights[..LEAF - 1];
    assert!(matches!(
        load.write_chunk(COMPONENT_WEIGHTS, 0, short, write_hash(short)),
        Err(AppleRefusal::ModelChunkMismatch { .. })
    ));
    let mut load = a_load(&weights, &constants);
    let head = &weights[..LEAF];
    assert_eq!(
        load.write_chunk(COMPONENT_WEIGHTS, 0, head, write_hash(&weights[LEAF..])),
        Err(AppleRefusal::ArtifactHashMismatch)
    );
    let mut load = a_load(&weights, &constants);
    assert!(matches!(
        load.write_chunk(COMPONENT_WEIGHTS, 4 * LEAF as u64, head, write_hash(head)),
        Err(AppleRefusal::ModelManifest(_))
    ));
}

/// **A write that starts off the leaf grid is refused even when its bytes happen to equal the
/// leaf it starts in**: over a tensor of one repeated byte, a write of one leaf's length at offset
/// 1 has exactly the bytes and the digest of leaf 0. Without the grid condition it would be placed
/// one byte late and leaf 0 marked verified while arena byte 0 was never written.
///
/// **Mutation.** The whole grid condition in `locate` dropped: this write is accepted.
#[test]
fn an_off_grid_write_of_periodic_bytes_is_refused() {
    let weights = vec![0x11_u8; 2 * LEAF];
    let mut load = a_load(&weights, &leaf_bytes(64, 14));
    let late = &weights[..LEAF];
    assert!(matches!(
        load.write_chunk(COMPONENT_WEIGHTS, 1, late, write_hash(late)),
        Err(AppleRefusal::ModelChunkMismatch { leaf: 0, .. })
    ));
}

/// **A metadata or constants write carries the digest of its own bytes, stays inside its span or
/// ceiling, and names one of the three components.**
///
/// **Mutation.** The flat digest comparison dropped; the span bound dropped.
#[test]
fn flat_writes_are_checked_before_they_are_placed() {
    let weights = leaf_bytes(LEAF, 9);
    let constants = leaf_bytes(64, 10);
    let mut load = a_load(&weights, &constants);
    assert_eq!(
        load.write_chunk(
            COMPONENT_CONSTANTS,
            0,
            &constants,
            flat_hash(&weights[..64])
        ),
        Err(AppleRefusal::ArtifactHashMismatch)
    );
    let mut load = a_load(&weights, &constants);
    assert!(matches!(
        load.write_chunk(COMPONENT_CONSTANTS, 32, &constants, flat_hash(&constants)),
        Err(AppleRefusal::ModelManifest(_))
    ));
    let mut load = a_load(&weights, &constants);
    assert!(matches!(
        load.write_chunk(
            COMPONENT_METADATA,
            4 << 20,
            &constants,
            flat_hash(&constants)
        ),
        Err(AppleRefusal::ModelManifest(_))
    ));
    let mut load = a_load(&weights, &constants);
    assert!(matches!(
        load.write_chunk(3, 0, &constants, flat_hash(&constants)),
        Err(AppleRefusal::ModelManifest(_))
    ));
    let mut load = a_load(&weights, &constants);
    assert!(matches!(
        load.write_chunk(COMPONENT_CONSTANTS, 0, &[], flat_hash(&constants)),
        Err(AppleRefusal::ModelManifest(_))
    ));
    assert!(load.poisoned(), "an empty chunk poisons too");
}

/// **The seal refuses a load whose metadata is missing or has a hole**, after every weights leaf is
/// in: the arena is never sealed against metadata nobody sent.
///
/// **Mutation.** The metadata coverage check dropped: the seal reaches the decoder with zeros.
#[test]
fn the_seal_refuses_missing_or_holed_metadata() {
    let weights = leaf_bytes(LEAF, 11);
    let constants = leaf_bytes(64, 12);
    let mut load = a_load(&weights, &constants);
    load.write_chunk(COMPONENT_WEIGHTS, 0, &weights, write_hash(&weights))
        .expect("the whole tensor");
    match load.seal().err().expect("no metadata") {
        AppleRefusal::ModelManifest(why) => assert!(why.contains("not complete"), "{why}"),
        other => panic!("{other:?}"),
    }
    let mut load = a_load(&weights, &constants);
    load.write_chunk(COMPONENT_WEIGHTS, 0, &weights, write_hash(&weights))
        .expect("the whole tensor");
    let piece = leaf_bytes(16, 13);
    load.write_chunk(COMPONENT_METADATA, 64, &piece, flat_hash(&piece))
        .expect("a metadata piece past a hole");
    match load.seal().err().expect("a hole") {
        AppleRefusal::ModelManifest(why) => assert!(why.contains("not complete"), "{why}"),
        other => panic!("{other:?}"),
    }
}

/// A small DSpine shape the layout admits (TF-P02-104 Apple port slice A2).
fn a_dspine_shape() -> tenta_execution_artifact::DSpineShape {
    tenta_execution_artifact::DSpineShape {
        model_dim: 512,
        hidden_dim: 1024,
        block_size: 16,
        mask_token: 1,
        target_layers: vec![0, 1],
        layers: 2,
        heads: 8,
        kv_heads: 4,
        head_dim: 128,
        rope_base: 1.0e7,
        epsilon: 1e-6,
        window: 64,
        code: 256,
        rank: 256,
        bridge_epsilon: 1e-6,
        top_k: 16,
        vocabulary: 64,
        mlp: tenta_execution_artifact::DSpineEncoding::Mxfp4,
    }
}

/// **Preflight of the embedded Nano head**, with a synthetic source and leaf hashes.
/// Build the wire snapshot independently of the loader. No model or device allocation is
/// needed to reject a validly formed declaration bound to the wrong head, shape or recipe.
#[test]
fn the_embedded_head_checks_its_snapshot_before_reserving_the_image() {
    use sha2::{Digest, Sha256};
    use tenta_device::plugin::repr::{
        KvLayoutRepr, MoeShapeRepr, StreamShapeRepr, SuppressedTokensRepr,
    };
    use tenta_execution_artifact::{MtpBinding, NanoMtpHead, chunk_count, nano_mtp_artifact};

    let source = a_hash("tentaforge-model-source", 2, 3);
    let hash = |domain: &str, body: &[u8]| {
        ContentHash::new(
            SchemaId::new(domain, 1).unwrap(),
            Sha256::digest(body).into(),
        )
    };
    let config = b"safetensors-nemochonk-embedded/1";
    let head = NanoMtpHead::for_release(*source.digest()).unwrap();
    let metadata = head.encode();
    let identity = [
        source.digest().as_slice(),
        config.as_slice(),
        metadata.as_slice(),
    ]
    .concat();
    let snapshot_hash = hash("tentaforge-model-snapshot", &identity);
    let binding = MtpBinding {
        id: "draft-v1".to_owned(),
        version: 1,
        hash: hash("tentaforge-binding-schema", b"draft-v1"),
    };
    let length = 1_872_623_616;
    assert_eq!(head.image_bytes(), length);
    assert_eq!(metadata.len(), 152);
    let leaves = vec![[5; 32]; chunk_count(length).unwrap()];
    let manifest = nano_mtp_artifact(&head, leaves, snapshot_hash.clone(), &binding)
        .unwrap()
        .manifest;
    let manifest_bytes = manifest.encode().unwrap();
    let address = repr(&manifest.content_address().unwrap());
    let profile = &manifest.profile;
    let snapshot = ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: repr(&source),
        source_artifact_length: length,
        profile: ProfileRefRepr::new(
            "nemochonk-mtp-drafter",
            2,
            repr(&profile.body_hash),
            repr(&profile.schema_ref),
        )
        .unwrap(),
        pinned_model_hash: repr(&source),
        pinned_processors_hash: repr(&source),
        pinned_configuration_hash: repr(&hash("tentaforge-configuration", config)),
        snapshot_hash: repr(&snapshot_hash),
        shape_hash: repr(&hash("tentaforge-model-shape", &metadata)),
        shape: ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: 1,
            hidden: 3072,
            feed_forward: 4096,
            query_heads: 16,
            kv_heads: 1,
            head_dim: 256,
            kv_elements: 256,
            rotary_dim: 0,
            rope_base_bits: 0,
            epsilon_bits: 1e-5_f32.to_bits(),
            context: 8192,
            vocabulary: 262_144,
            recurrence_present: 0,
            recurrence_reserved: 0,
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            gdp: [0; 4],
            moe: MoeShapeRepr::NONE,
            stream: StreamShapeRepr::NONE,
            kv_layout: KvLayoutRepr::NONE,
            suppressed: SuppressedTokensRepr::NONE,
        },
    };
    let check = |entry: &ModelSnapshotRepr| {
        entry.admit().expect("well-formed wire snapshot");
        model_load::admit_drafter_manifest(&manifest_bytes, address, entry)
    };
    for context in [1, 8192, 1_048_576] {
        let mut valid = snapshot;
        valid.shape.context = context;
        let admitted = check(&valid).expect("a bound head");
        assert!(admitted.profile.is_none());
        // The constants span follows the image with a full alignment unit.
        assert_eq!(admitted.arena_bytes, length + 256);
    }
    let reject = |edit: fn(&mut ModelSnapshotRepr)| {
        let mut changed = snapshot;
        edit(&mut changed);
        assert!(check(&changed).is_err());
    };
    reject(|s| s.shape.context = 1_048_577);
    reject(|s| s.shape.hidden += 1);
    reject(|s| s.shape.feed_forward += 1);
    reject(|s| s.shape.epsilon_bits += 1);
    reject(|s| s.shape.query_heads += 1);
    reject(|s| s.shape.vocabulary -= 1);
    reject(|s| s.source_artifact_length -= 1);
    reject(|s| s.profile.version = 1);
    reject(|s| s.shape_hash = repr(&a_hash("tentaforge-model-shape", 1, 14)));
    reject(|s| s.snapshot_hash = repr(&a_hash("tentaforge-model-snapshot", 1, 15)));
    reject(|s| s.pinned_configuration_hash = repr(&a_hash("tentaforge-configuration", 1, 16)));
    reject(|s| s.pinned_processors_hash = repr(&a_hash("tentaforge-model-source", 2, 7)));
    reject(|s| s.pinned_model_hash = repr(&a_hash("tentaforge-model-source", 2, 7)));
    for source in [
        a_hash("gguf-artifact", 2, 3),
        a_hash("tentaforge-model-source", 2, 11),
    ] {
        let mut altered = snapshot;
        altered.source_artifact_hash = repr(&source);
        altered.pinned_model_hash = repr(&source);
        altered.pinned_processors_hash = repr(&source);
        assert!(check(&altered).is_err());
    }
}

/// The pinned image uses the BF16 destination only for its own profile.
#[test]
#[ignore = "reads the original tlwu BF16 draft"]
fn the_nano_mixer_checks_its_snapshot_before_reserving_the_image() {
    use sha2::{Digest, Sha256};
    use tenta_device::plugin::repr::{
        KvLayoutRepr, MoeShapeRepr, StreamShapeRepr, SuppressedTokensRepr,
    };
    use tenta_execution_artifact::{DFlashBinding, NanoMixer, chunk_leaves_parallel};
    let root = std::path::Path::new(tenta_test_models::path(
        "drafters/tlwu-NemoChonk-Nano-95B-A7B-DFlash2",
    ));
    let image = tenta_serving::dflash::NanoMixerImage::read(root).unwrap();
    let source = ContentHash::new(
        SchemaId::of_source("tentaforge-model-source").unwrap(),
        NanoMixer::SOURCE,
    );
    let hash = |domain: &str, body: &[u8]| {
        ContentHash::new(
            SchemaId::new(domain, 1).unwrap(),
            Sha256::digest(body).into(),
        )
    };
    let config = NanoMixer::TRANSFORMATION.as_bytes();
    let leaves = chunk_leaves_parallel(image.bytes(), 4);
    for (mixer, version) in [
        (NanoMixer::new([11; 32]), 1),
        (NanoMixer::for_gguf([11; 32]), 2),
    ] {
        let metadata = mixer.encode();
        let identity = [source.digest().as_slice(), config, &metadata].concat();
        let snapshot_hash = hash("tentaforge-model-snapshot", &identity);
        let binding = DFlashBinding {
            id: "draft-v1".to_owned(),
            version: 1,
            hash: hash("tentaforge-binding-schema", b"draft-v1"),
        };
        let length = NanoMixer::BYTES;
        let manifest = mixer
            .artifact(length, leaves.clone(), snapshot_hash.clone(), &binding)
            .unwrap()
            .manifest;
        let manifest_bytes = manifest.encode().unwrap();
        let address = repr(&manifest.content_address().unwrap());
        let profile = &manifest.profile;
        let snapshot = ModelSnapshotRepr {
            struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
            source_artifact_hash: repr(&source),
            source_artifact_length: length,
            profile: ProfileRefRepr::new(
                NanoMixer::NAME,
                version,
                repr(&profile.body_hash),
                repr(&profile.schema_ref),
            )
            .unwrap(),
            pinned_model_hash: repr(&source),
            pinned_processors_hash: repr(&source),
            pinned_configuration_hash: repr(&hash("tentaforge-configuration", config)),
            snapshot_hash: repr(&snapshot_hash),
            shape_hash: repr(&hash("tentaforge-model-shape", &metadata)),
            shape: ModelShapeRepr {
                struct_size: std::mem::size_of::<ModelShapeRepr>(),
                layers: 5,
                hidden: 3072,
                feed_forward: 6144,
                query_heads: 16,
                kv_heads: 2,
                head_dim: 128,
                kv_elements: 256,
                rotary_dim: 128,
                rope_base_bits: 10_000_f32.to_bits(),
                epsilon_bits: 1e-6_f32.to_bits(),
                context: 8192,
                vocabulary: 262_144,
                recurrence_present: 0,
                recurrence_reserved: 0,
                recurrence_state: 0,
                recurrence_key_heads: 0,
                recurrence_value_heads: 0,
                recurrence_conv_kernel: 0,
                recurrence_full_attention_interval: 0,
                gdp: [0; 4],
                moe: MoeShapeRepr::NONE,
                stream: StreamShapeRepr::NONE,
                kv_layout: KvLayoutRepr::NONE,
                suppressed: SuppressedTokensRepr::NONE,
            },
        };
        let check = |entry: &ModelSnapshotRepr| {
            entry.admit().expect("well-formed wire snapshot");
            model_load::admit_drafter_manifest(&manifest_bytes, address, entry)
        };
        assert_eq!(check(&snapshot).unwrap().arena_bytes, length + 256);
        let reject = |edit: fn(&mut ModelSnapshotRepr)| {
            let mut changed = snapshot;
            edit(&mut changed);
            assert!(check(&changed).is_err());
        };
        reject(|s| s.shape.context = 1_048_577);
        reject(|s| s.shape.layers += 1);
        reject(|s| s.shape.feed_forward *= 2);
        reject(|s| s.shape.rope_base_bits += 1);
        reject(|s| s.profile.version = 3 - s.profile.version);
        reject(|s| s.profile.version = 3);
        reject(|s| s.source_artifact_length += 256);
        reject(|s| s.shape_hash = repr(&a_hash("tentaforge-model-shape", 1, 14)));
        reject(|s| s.pinned_configuration_hash = repr(&a_hash("tentaforge-configuration", 1, 16)));
        reject(|s| s.pinned_processors_hash = repr(&a_hash("tentaforge-model-source", 2, 7)));
        reject(|s| s.pinned_model_hash = repr(&a_hash("tentaforge-model-source", 2, 7)));
    }
}

/// **A DSpine drafter image loads as a drafter and seals to its shape** (TF-P02-104 Apple port slice
/// A2): the manifest the shared converter's load writes is admitted under the DSpine profile, every
/// write of the load verifies, and the seal decodes the metadata into `DrafterShape::DSpine`, the
/// image lying in the arena as written for the engine to read in place. A load declaring the MTP
/// profile over the same manifest is refused before anything is allocated.
///
/// **Mutation.** Drop the DSpine arm of `admit_drafter_manifest`: the load is refused; drop the
/// seal's arm: the metadata is decoded as an MTP head's and the seal is refused.
#[test]
fn a_dspine_drafter_image_loads_and_seals_to_its_shape() {
    let shape = a_dspine_shape();
    let layout = tenta_execution_artifact::DSpineLayout::of(&shape).expect("a layout");
    let bytes: Vec<u8> = (0..layout.total_bytes())
        .map(|index| (index * 7 % 251) as u8)
        .collect();
    let image = tenta_serving::dspine::DSpineImage {
        shape: shape.clone(),
        layout,
        bytes,
        source_digest: [3; 32],
        transformation: tenta_serving::dspine::DSPINE_MXFP4_MLP_TRANSFORMATION,
        largest_reencode_error: 0.0,
    };
    let load = image.load(8192).expect("a load");
    let admitted = model_load::admit_drafter_manifest(&load.manifest, load.hash, &load.snapshot)
        .expect("the DSpine profile is admitted");
    assert!(
        admitted.profile.is_none(),
        "a drafter image is no resident profile"
    );
    let mut mtp = load.snapshot;
    mtp.profile = ProfileRefRepr::new(
        tenta_execution_artifact::MTP_PROFILE_NAME,
        mtp.profile.version,
        mtp.profile.body_hash,
        mtp.profile.schema_ref,
    )
    .expect("a profile reference");
    assert!(matches!(
        model_load::admit_drafter_manifest(&load.manifest, load.hash, &mtp),
        Err(AppleRefusal::ModelManifest(_))
    ));
    let arena = vec![0_u8; usize::try_from(admitted.arena_bytes).expect("a small arena")];
    let mut writing = ModelLoad::begin(
        1,
        SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        1,
        2,
        &load.snapshot,
        admitted,
        Some(arena),
    );
    for chunk in load.chunks(&image.bytes).expect("the writes") {
        writing
            .write_chunk(chunk.component, chunk.offset, chunk.bytes, chunk.hash)
            .expect("a verified write");
    }
    match writing.seal_any().expect("sealed") {
        model_load::Sealed::Drafter(sealed) => {
            match &sealed.shape {
                model_load::DrafterShape::DSpine(sealed_shape) => {
                    assert_eq!(*sealed_shape, shape);
                }
                other => panic!("sealed as {other:?}"),
            }
            assert_eq!(sealed.image.1, image.bytes.len() as u64);
            assert_eq!(
                sealed.arena.bytes(sealed.image.0, sealed.image.1),
                Some(image.bytes.as_slice()),
                "the image lies in the arena as written"
            );
        }
        model_load::Sealed::Model(_) => panic!("a drafter image sealed as a model"),
    }
}

/// **A load's disk directory follows group 19's rule** (group 46, ADR-0013 amendment of 2026-11-22): set once before
/// the first write, refused a second time and after a write, by name; and a directory where no unnamed file can be made
/// is refused by name at the probe, which leaves nothing in a directory that takes one.
///
/// **Mutation.** Drop either half of `admits_disk_directory`, or let the probe answer `Ok` without making the file: this
/// fails.
#[test]
fn a_disk_directory_is_set_once_before_the_first_write_where_a_file_can_be_made() {
    // a directory of its own under the build directory (`runtime/target`), never the source tree
    let writable = &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/apple-gpu-disk-directory-test");
    std::fs::create_dir_all(writable).expect("the test's directory");
    let before: Vec<_> = std::fs::read_dir(writable)
        .expect("the test's directory")
        .map(|entry| entry.expect("an entry").file_name())
        .collect();
    model_load::probe_disk_directory(writable).expect("a directory that takes an unnamed file");
    let after: Vec<_> = std::fs::read_dir(writable)
        .expect("the test's directory")
        .map(|entry| entry.expect("an entry").file_name())
        .collect();
    assert_eq!(before, after, "the probe leaves nothing behind");
    let missing = writable.join("no-such-directory");
    match model_load::probe_disk_directory(&missing).expect_err("no such directory") {
        AppleRefusal::DiskDirectory(why) => assert!(
            why.contains(&missing.display().to_string()),
            "the refusal names the directory: {why}"
        ),
        other => panic!("the disk directory's refusal: {other:?}"),
    }

    let weights = leaf_bytes(2 * LEAF, 5);
    let mut load = a_load(&weights, &leaf_bytes(64, 6));
    assert_eq!(load.disk_directory(), None);
    load.set_disk_directory(writable.to_path_buf())
        .expect("once, before the first write");
    assert_eq!(load.disk_directory(), Some(writable.as_path()));
    assert!(matches!(
        load.set_disk_directory(writable.to_path_buf()),
        Err(AppleRefusal::DiskDirectory(why)) if why.contains("already set")
    ));

    let mut written = a_load(&weights, &leaf_bytes(64, 6));
    let head = &weights[..LEAF];
    written
        .write_chunk(COMPONENT_WEIGHTS, 0, head, write_hash(head))
        .expect("leaf 0");
    assert!(matches!(
        written.admits_disk_directory(),
        Err(AppleRefusal::DiskDirectory(why)) if why.contains("before the first write")
    ));
    assert_eq!(written.disk_directory(), None);
}

/// A write placed on several threads is the same bytes in the same places, at every length around the split.
#[test]
fn a_write_placed_on_several_threads_is_the_bytes_it_was_given() {
    let part = 1 << 20;
    for length in [
        0,
        1,
        part,
        part + 1,
        4 * part - 1,
        4 * part + 3,
        9 * part + 7,
    ] {
        let from: Vec<u8> = (0..length).map(|at| (at * 31 + at / 251) as u8).collect();
        let mut to = vec![0xa5; length + 2];
        model_load::place_bytes(&mut to[1..=length], &from);
        assert!(to[1..=length] == from[..], "{length} bytes");
        assert_eq!((to[0], to[length + 1]), (0xa5, 0xa5), "{length} bytes");
    }
}

/// A load whose leaves a crew checks in `room`, as long as the manifest's arena.
fn a_checked_load(
    weights: &[u8],
    shut: bool,
) -> (
    ModelLoad<Vec<u8>>,
    std::sync::Arc<crate::load_check_tests::Room>,
) {
    let load = a_load(weights, &leaf_bytes(64, 6));
    let length = load.arena_bytes() as usize;
    let room = crate::load_check_tests::Room::new(vec![0; length], shut);
    let crew = crate::load_check::LeafCrew::over(room.clone());
    assert!(crew.is_some());
    (load.checked_by(crew), room)
}

/// **A write is taken before its leaves are checked, and a wrong one refuses the seal or a later write by the name it always had**: the
/// first in the file's order, whichever write brought it and whatever came between.
///
/// **Mutation caught:** the seal that does not wait, the first leaf found told, the crew's word dropped.
#[test]
fn a_leaf_checked_behind_its_write_refuses_the_seal_by_name() {
    let weights = leaf_bytes(5 * LEAF + 100, 5);
    let pieces = || weights.chunks(LEAF).enumerate();
    for wrong in [vec![], vec![0], vec![5], vec![3, 1], vec![0, 5]] {
        let (mut load, room) = a_checked_load(&weights, true);
        // the last piece first: the order of the writes is not the file's
        for (leaf, own) in pieces().rev() {
            let mut bytes = own.to_vec();
            if wrong.contains(&leaf) {
                bytes[17] ^= 0x40;
            }
            let at = (leaf * LEAF) as u64;
            load.write_chunk(COMPONENT_WEIGHTS, at, &bytes, write_hash(own))
                .expect("a write is taken before its check");
        }
        room.open();
        match (
            load.seal().err().expect("no metadata came"),
            wrong.iter().min(),
        ) {
            (AppleRefusal::ModelChunkMismatch { tensor, leaf }, Some(first)) => {
                assert_eq!(
                    (tensor.as_str(), leaf),
                    ("blk.0.attn_q.weight", *first as u64)
                );
            }
            (AppleRefusal::ModelManifest(why), None) => {
                assert!(!why.contains("weights"), "{why}");
                assert!(room.bytes()[..weights.len()] == weights[..]);
            }
            (other, wrong) => panic!("{wrong:?}: {other:?}"),
        }
        assert_eq!(std::sync::Arc::strong_count(&room), 1);
    }
}

/// **A wrong leaf refuses a write that comes behind it, and the load lets its arena go behind its threads.**
#[test]
fn a_wrong_leaf_refuses_a_later_write_and_poisons_the_load() {
    let weights = leaf_bytes(3 * LEAF, 5);
    let (mut load, room) = a_checked_load(&weights, false);
    let mut changed = weights[..LEAF].to_vec();
    changed[LEAF - 1] ^= 1;
    load.write_chunk(COMPONENT_WEIGHTS, 0, &changed, write_hash(&weights[..LEAF]))
        .expect("taken");
    let (own, until) = (&weights[LEAF..2 * LEAF], std::time::Instant::now());
    let refusal = loop {
        if let Err(refusal) = load.crew_word() {
            break refusal;
        }
        assert!(until.elapsed().as_secs() < 20, "the leaf was never told");
        std::thread::yield_now();
    };
    let wrong = AppleRefusal::ModelChunkMismatch {
        tensor: "blk.0.attn_q.weight".to_owned(),
        leaf: 0,
    };
    assert_eq!(refusal, wrong);
    assert_eq!(
        load.write_chunk(COMPONENT_WEIGHTS, LEAF as u64, own, write_hash(own)),
        Err(wrong)
    );
    assert!(load.poisoned() && load.arena_released());
    assert_eq!(std::sync::Arc::strong_count(&room), 1);
}

/// **A leaf written twice is refused, a missing one refuses the seal, and the host's word over a write is compared before a byte is
/// placed.**
#[test]
fn a_checked_load_takes_every_leaf_once() {
    let weights = leaf_bytes(3 * LEAF, 5);
    let own = &weights[..LEAF];
    let (mut load, _) = a_checked_load(&weights, false);
    load.write_chunk(COMPONENT_WEIGHTS, 0, own, write_hash(own))
        .expect("leaf 0");
    assert!(matches!(
        load.write_chunk(COMPONENT_WEIGHTS, 0, own, write_hash(own)),
        Err(AppleRefusal::ModelManifest(why)) if why.contains("weights leaf 0 of tensor blk.0.attn_q.weight was written twice")
    ));
    let (mut load, _) = a_checked_load(&weights, false);
    load.write_chunk(COMPONENT_WEIGHTS, 0, own, write_hash(own))
        .expect("leaf 0");
    assert!(matches!(
        load.seal().err(),
        Some(AppleRefusal::ModelManifest(why)) if why.contains("weights leaf 1 of tensor blk.0.attn_q.weight was never written")
    ));
    // the host's word is over other bytes than the manifest's: the bytes themselves say whose is wrong
    let mut changed = own.to_vec();
    changed[3] ^= 1;
    for (hash, wanted) in [
        (
            write_hash(&weights[LEAF..2 * LEAF]),
            AppleRefusal::ArtifactHashMismatch,
        ),
        (
            write_hash(&changed),
            AppleRefusal::ModelChunkMismatch {
                tensor: "blk.0.attn_q.weight".to_owned(),
                leaf: 0,
            },
        ),
    ] {
        let (mut load, room) = a_checked_load(&weights, false);
        assert_eq!(
            load.write_chunk(COMPONENT_WEIGHTS, 0, &changed, hash),
            Err(wanted)
        );
        assert!(room.bytes().iter().all(|byte| *byte == 0));
    }
}
