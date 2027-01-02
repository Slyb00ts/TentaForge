// =============================================================================
// File: model_load.rs
// Description: The model artifact load protocol (ABI group 13) on Metal: which resident profiles
//              and destination encodings this backend computes, the manifest and policy it admits,
//              and one load from its first chunk to a sealed arena, written as values.
// Example: let admitted = model_load::admit_manifest(&bytes, hash, &snapshot)?;
// =============================================================================

//! **One arena, one buffer, charged before the first byte** (ADR-0016). A manifest declares every
//! span with its absolute arena offset, so the arena is one Metal shared-storage buffer as long as
//! the furthest span reaches. The executor charges it against the device's working set and
//! allocates it at `begin_model_load`, before any chunk is accepted; weights and constants are
//! written straight into it at `span offset + chunk offset`. No staging copy of the model exists:
//! the host's chunk is the only other copy, and it is the caller's.
//!
//! **Verified before it can be read** (ADR-0035). A weights write must start on a leaf of one
//! tensor and end on a leaf boundary or at the tensor's end; its leaves are hashed while it is
//! placed, compared with the write's own `tentaforge-model-chunk`/2 node and with the manifest's
//! leaves for its range before the call answers. A metadata or constants write carries the flat
//! `tentaforge-model-chunk`/1 digest of its own bytes, checked before it is placed; the constants
//! tensors are compared with the manifest leaf by leaf at seal, read back out of the arena. The seal
//! refuses while any weights leaf is unverified, any byte of a constants tensor is unwritten or the
//! metadata does not decode against the manifest. Bytes of a span that no tensor covers — alignment
//! padding, the metadata section's place in the constants span — are not verified and must never be
//! read by an engine: everything it reads is a manifest tensor. Any refusal of a write **poisons** the load and releases
//! the arena at once, so the bytes a refused write placed are never reachable.
//!
//! **What this backend computes, and therefore admits** (ADR-0012 amendment of 2026-10-04: "a bit
//! is a claim that the backend has a kernel for that destination"). The destinations are read off
//! [`COMPUTED_DESTINATIONS`] and [`COMPUTED_REGISTRY_DESTINATIONS`]: F32 constants, row-major
//! `Q4_K`/`Q6_K` (the dense engine, `crate::engine`), ADR-0016's interleaved `Q8_0` step, `Q4_K`
//! and `Q6_K` (codes 6, 7, 8) and resident `Q5_K` (registry code 121) — the layouts the hybrid
//! engine (`crate::hybrid`) reads. A resident profile is admitted only when every destination of
//! its fixed body is one of them, its schedule class is one this backend cuts an engine for — the
//! dense decoder (class 0) or the mixed recurrence-and-attention one (class 1) — and a real model of
//! it has been run on Metal ([`RUN_PROFILES`]). Resident NVFP4
//! (5) has no Metal kernel, so the NVFP4 profile is refused by name and its bit is not set.
//! `Q8_0` has a Metal product over raw 34-byte blocks, but no destination code names that layout
//! (code 9 is source-only and its registry spelling is refused as a fixed overlap), so it is not
//! advertised either.

use crate::load_check::{Leaf, LeafCrew, MOST_BEHIND, Wrong};
use crate::nano_price::NanoSource;
use crate::refusal::{AppleRefusal, AppleResult};
use std::collections::BTreeMap;
use tenta_device::plugin::repr::{
    ContentHashRepr, ModelArtifactLoadCapabilityRepr, ModelSnapshotRepr, ProfileRefRepr,
    SecurityEnvelope, WorkspacePolicyRepr,
};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, COMPONENT_CONSTANTS, COMPONENT_METADATA,
    COMPONENT_WEIGHTS, ChunkDigest, ExecutionManifest, MAX_RESIDENT_PROFILE_METADATA_BYTES,
    ResidentMetadata, ResidentMetadataContext, ResidentProfile, TREE_CHUNK_BYTES, chunk_hash,
    chunk_leaves, chunk_leaves_parallel, resident_profiles, write_tree_hash,
};
use tenta_pool_runtime::weights::StreamArena;

/// **The destination encodings a Metal kernel of this backend reads**, each with the kernels that
/// make the claim true. The capability row and every admission below are derived from this table.
pub(crate) const COMPUTED_DESTINATIONS: [(u32, &str); 6] = [
    (0, "F32 constants: the norm weight rows rms_norm_f32 reads"),
    (
        3,
        "Q4_K row-major: the matrix-unit products and the q4_k_rows_f32 gather",
    ),
    (
        4,
        "Q6_K row-major: the matrix-unit products and the q6_k_rows_f32 gather",
    ),
    (
        6,
        "ADR-0016's Q8_0 step, interleaved by 32: the matrix-unit products",
    ),
    (
        7,
        "Q4_K interleaved by 32: the matrix-unit products at group shift 5",
    ),
    (
        8,
        "Q6_K interleaved by 32: the matrix-unit products and the q6_k_rows_f32 gather at \
         group shift 5",
    ),
];

/// Whether a kernel of this backend reads `code` for a profile that stores it: [`computes`] and the
/// FP4 and BF16 residents of [`FP_DESTINATIONS`], which no tensor of an admitted profile carries
/// yet.
#[must_use]
pub(crate) fn has_kernel_for(code: u32) -> bool {
    computes(code) || FP_DESTINATIONS.iter().any(|(known, _)| *known == code)
}

/// **The registry destinations a Metal kernel of this backend reads** (ABI 18): resident `Q5_K`,
/// the 176-byte blocks interleaved by 32, which the matrix-unit products read.
pub(crate) const COMPUTED_REGISTRY_DESTINATIONS: [(u32, &str); 2] = [
    (
        tenta_core_types::encoding_code::Q5_K_RESIDENT,
        "Q5_K interleaved by 32: the matrix-unit products at group shift 5",
    ),
    (
        tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT,
        "Exact affine resident steps: the matrix-unit products and affine_rows_f32",
    ),
];

/// **The destinations of the FP4 and BF16 profiles that have Metal kernels** (the matrix-unit
/// products and `fp_rows_f32`): resident NVFP4 (fixed code 5), and the
/// registry codes of resident BF16 (71) and MXFP4 (95). They are not yet in any capability row: a profile that
/// stores them is admitted only once a real model of it has run on Metal ([`RUN_PROFILES`]), and
/// its row is written with that run.
pub(crate) const FP_DESTINATIONS: [(u32, &str); 3] = [
    (
        5,
        "NVFP4 resident: the matrix-unit products and the nvfp4_rows_f32 gather",
    ),
    (
        tenta_core_types::encoding_code::BF16_RESIDENT,
        "BF16 resident: the matrix-unit products and the bf16_rows_f32 gather",
    ),
    (
        tenta_core_types::encoding_code::MXFP4_RESIDENT,
        "MXFP4 resident: the matrix-unit products and the mxfp4_rows_f32 gather",
    ),
];

/// **The dense `qwen3` profile**, whose encoder reads BF16 resident planes (the release kept as released,
/// `Qwen3Reranker4BBf16`) with the decoders' BF16 products and gather.
pub(crate) const QWEN3_DENSE_PROFILE: &str = "amd-qwen3-dense";

/// The Whisper profile (ADR-0016 amendment of 2026-10-27): half-precision planes (destination
/// code 2, read by `ws_gemm_f16`, `ws_conv1d` and `ws_embed`) and F32 constants, run by the
/// encoder-decoder speech schedule (class 2).
pub(crate) const SPEECH_PROFILE: &str = "whisper-encoder-decoder";

/// The Piper voice profile (ADR-0016 amendment of 2026-11-01), schedule class 3.
pub(crate) const VOICE_PROFILE: &str = "piper-vits";

/// The Qwen3-VL vision tower profile (ADR-0016 amendment of 2026-11-01), kind 10, on the speech
/// schedule class: BF16 row-major planes (destination code 1) and F32 constants.
pub(crate) const TOWER_PROFILE: &str = "qwen3vl-vision-tower";

/// NemoChonk Nano's vision tower (ADR-0016 amendment of 2026-12-23), kind 20, on the speech schedule class: every
/// matrix in its file's encoding and F32 constants.
use tenta_execution_artifact::NEMOCHONK_VISION_PROFILE_NAME as NANO_TOWER_PROFILE;

/// Whether a profile is a vision tower's.
pub(crate) fn is_tower(profile: &str) -> bool {
    profile == TOWER_PROFILE || profile == NANO_TOWER_PROFILE
}

/// Whether `code` is an encoding NemoChonk Nano's tower keeps a tensor in whose GGUF type its products read.
fn nano_tower_reads(code: u32) -> bool {
    crate::nano_price::unit_types()
        .any(|own| tenta_execution_artifact::nemochonk_vision_encoding(own.0) == Some(code))
}

/// The destination code of a half-precision row-major plane.
const HALF_DESTINATION: u32 = 2;

/// The schedule class of the encoder-decoder speech schedule.
pub(crate) const SPEECH_SCHEDULE_CLASS: u32 = 2;

/// The most ids one request may carry on this engine: the figure its working set is bounded at.
pub(crate) const VOICE_MAX_IDS: u32 = 512;

/// What a resident voice is, as the engine states it (the facts `get_voice` answers).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VoiceFacts {
    pub(crate) sample_rate: u32,
    pub(crate) id_count: u32,
    pub(crate) max_frames_per_id: u32,
    pub(crate) hop: u32,
    pub(crate) noise_scale: f32,
    pub(crate) length_scale: f32,
    pub(crate) noise_w: f32,
    /// An upper bound of the device bytes one request needs at [`VOICE_MAX_IDS`] and the voice's frame bound.
    pub(crate) working_set_bytes: u64,
}

pub(crate) use tenta_execution_artifact::VOICE_SCHEDULE_CLASS;

/// The profiles whose matrices are resident NVFP4 or MXFP4 with a BF16 or `Q8_0` head.
pub(crate) const FP_PROFILES: [&str; 2] = ["amd-qwen36-nvfp4", "amd-qwen38-mxfp4"];

/// Whether a tensor of `profile` may name destination `code`: the codes [`computes`] reads, and for
/// a profile of [`FP_PROFILES`] the FP4 and BF16 residents too.
fn kernel_for_profile(profile: &str, code: u32) -> bool {
    (profile == SPEECH_PROFILE && code == HALF_DESTINATION)
        || (profile == tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME
            && GEMMA4_DESTINATIONS.contains(&code))
        || (profile == QWEN3_DENSE_PROFILE
            && code == tenta_core_types::encoding_code::BF16_RESIDENT)
        || (profile == TOWER_PROFILE && code == tenta_execution_artifact::VISION_PLANE_ENCODING)
        || (profile == NANO_TOWER_PROFILE && nano_tower_reads(code))
        || (profile == tenta_execution_artifact::VOXCPM2_PROFILE_NAME
            && VOX_DESTINATIONS.contains(&code))
        || computes(code)
        || (FP_PROFILES.contains(&profile) && has_kernel_for(code))
}

/// **The destination bits a profile of [`FP_PROFILES`] stores**, read off its own fixed body: the
/// F32 constants (code 0) and every destination of its rows, as fixed-code bits and registry bits.
fn fp_profile_bits(
    profile: &ResidentProfile,
) -> AppleResult<(
    u64,
    [u64; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS],
)> {
    let body = profile
        .decode_body()
        .map_err(|error| AppleRefusal::NotComputed(error.to_string()))?;
    let mut fixed = 1_u64;
    let mut registry = [0; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS];
    for recipe in &body.recipes {
        for format in &recipe.formats {
            let code = format.destination_encoding;
            if code < tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE {
                fixed |= 1_u64 << code;
            } else {
                let ordinal = code - tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE;
                registry[ordinal as usize / 64] |= 1 << (ordinal % 64);
            }
        }
    }
    Ok((fixed, registry))
}

/// **The profiles a Metal engine has been run on**, each with the test that runs a real model of it
/// through group 4 or group 20 (TF-P02-077 review L-4). A profile whose layouts the kernels read and whose
/// schedule class an engine is cut for, but which no Metal run has checked — the 27B's
/// a profile of that kind is refused by name until a run of it is recorded here.
pub(crate) const RUN_PROFILES: [(&str, &str); 18] = [
    (
        tenta_execution_artifact::ROUTED_STREAM_PROFILE_NAME,
        "device_tests::stream_engine::qwen4_35b_a3b_answers_the_oracles_tokens_on_the_stream_program",
    ),
    (
        "amd-dense-native",
        "real_model_tests::bielik_7b_gives_its_frozen_tokens_through_group_4",
    ),
    (
        "qwen35-hybrid",
        "real_model_tests::qwen35_hybrids_give_their_frozen_tokens_through_group_4",
    ),
    (
        "amd-qwen36-nvfp4",
        "real_model_tests::qwen36_27b_nvfp4_gives_its_frozen_tokens_through_group_4",
    ),
    (
        "amd-qwen38-mxfp4",
        "real_model_tests::qwen38_27b_mxfp4_gives_its_frozen_tokens_through_group_4",
    ),
    (
        "amd-qwen38-mixed",
        "real_model_tests::qwen38_27b_q4_k_m_gives_its_frozen_tokens_through_group_4",
    ),
    (
        "amd-llama-bidirectional",
        "real_model_tests::resident_encoders_run_group_20_and_preserve_refused_seats",
    ),
    (
        "amd-gemma-embedding2",
        "real_model_tests::resident_encoders_run_group_20_and_preserve_refused_seats",
    ),
    (
        QWEN3_DENSE_PROFILE,
        "real_model_tests::qwen3_encoders_run_group_20_and_preserve_refused_seats",
    ),
    (
        SPEECH_PROFILE,
        "real_model_tests::whisper_base_transcribes_the_jfk_clip_through_group_32",
    ),
    (
        VOICE_PROFILE,
        "real_model_tests::a_sealed_voice_speaks_through_group_34_what_the_onnx_voice_speaks",
    ),
    (
        TOWER_PROFILE,
        "real_model_tests::a_sealed_vision_tower_leaves_the_rows_of_the_reference_through_group_32",
    ),
    (
        NANO_TOWER_PROFILE,
        "real_model_tests::vision_group32::nemochonk_nanos_tower_leaves_the_oracles_rows_through_group_32",
    ),
    (
        tenta_execution_artifact::POST_NORM_PROFILE_NAME,
        "post_norm_tests::the_reranker_answers_the_reference_logits_through_group_20",
    ),
    (
        tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME,
        "gemma4_engine::gemma4_e2b_answers_the_oracle_within_twice_its_drift",
    ),
    (
        tenta_execution_artifact::VOXCPM2_PROFILE_NAME,
        "voxcpm2_tests::voxcpm2_follows_the_oracle_on_the_station_sentence",
    ),
    (
        tenta_execution_artifact::MUSE_GLIMMER_TEXT_PROFILE_NAME,
        "gemma4_engine::muse_glimmer_answers_the_oracles_goldens",
    ),
    (
        tenta_execution_artifact::NEMOCHONK_PROFILE_NAME,
        "real_model_tests::nemochonk_nano_answers_the_oracles_tokens_through_group_31",
    ),
];

/// **The destinations Gemma 4's text profile stores** (ADR-0016 amendment of 2026-12-02, slice 7), each as its file
/// stores it and read by the dense engine's Gemma 4 program (`crate::engine`'s `gemma4`): the F32 vectors, the row-major
/// F16 per-layer projection (`f16_product`), the row-major `Q6_K` tables (`q6_k_rows_f32` and the tied head) and the
/// row-major `Q4_0` matrices (`q4_0_product`). Only that profile may name the F16 and `Q4_0` codes.
pub(crate) const GEMMA4_DESTINATIONS: [u32; 6] = [
    tenta_execution_artifact::GEMMA4_F32,
    // a release's `BF16` vectors, widened at upload, and its MLX affine matrices (profile version 2)
    tenta_execution_artifact::GEMMA4_BF16,
    tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT,
    tenta_execution_artifact::GEMMA4_F16,
    tenta_execution_artifact::GEMMA4_Q6_K,
    tenta_execution_artifact::GEMMA4_Q4_0,
];

/// **The destinations VoxCPM2's profile stores** (ADR-0016 amendment of 2026-12-18), read by its engine
/// (`crate::voxcpm2`): the F32 vectors and convolutions, the F16 planes, the Q8 step products and the release's own
/// `Q8_0` and `Q4_0` blocks and an MLX release's kept affine code words, which the load dequantises on the host
/// (`tenta_voxcpm2::served`); the resident affine layout is [`computes`]'s registry row. Only that profile may name the
/// F16, `Q8_0`, `Q4_0` and kept affine codes. The profile's `Q4_K` step is computed by [`computes`]'s row, and a file whose
/// products this engine lacks is refused by tensor and type at the cut, not here.
pub(crate) const VOX_DESTINATIONS: [u32; 6] = [
    tenta_execution_artifact::VOX_F32,
    tenta_execution_artifact::VOX_F16,
    tenta_execution_artifact::VOX_Q8_STEP,
    tenta_execution_artifact::VOX_Q8_0,
    tenta_execution_artifact::VOX_Q4_0,
    tenta_execution_artifact::VOX_AFFINE_CODES,
];

/// The schedule classes whose arena this backend cuts an engine for: the dense decoder (class 0)
/// and the mixed recurrence-and-attention model (class 1).
pub(crate) const COMPUTED_SCHEDULE_CLASSES: u64 = 0b11;

/// **NemoChonk Nano's schedule class**: its own profile's alone, whose engine (`crate::nano`) admits every plane by name
/// and type at the cut.
pub(crate) const NANO_SCHEDULE_CLASS: u32 = 7;

/// Stream and Nano validate each stored encoding at the program cut.
/// Use the same rule for manifest admission and decoded metadata.
const fn validates_its_own_planes(schedule: u32) -> bool {
    matches!(
        schedule,
        tenta_execution_artifact::STREAM_SCHEDULE_CLASS | NANO_SCHEDULE_CLASS
    )
}

/// **A Nano tensor of a GGUF type no product decodes is refused by its name**, before a byte of the file is asked for.
pub(crate) fn admit_nano_types(
    tensors: &[tenta_execution_artifact::ManifestTensorDescriptor],
) -> AppleResult<()> {
    for tensor in tensors {
        let code = tensor
            .nano_row_geometry()
            .map_err(|error| AppleRefusal::ModelManifest(format!("{}: {error}", tensor.name)))?
            .ggml_type;
        if !crate::nano_price::DECODED
            .iter()
            .any(|&(own, ..)| own == code)
        {
            return Err(AppleRefusal::NotComputed(format!(
                "tensor {} is of GGUF type {code}, which no Metal product of NemoChonk Nano decodes",
                tensor.name
            )));
        }
    }
    Ok(())
}

impl NanoSource {
    /// The source a snapshot's domain names (ADR-0016 amendment of 2026-12-31), none where it is neither's. A load is held to it
    /// by its metadata before it is sealed.
    pub(crate) fn of_snapshot(snapshot: &ModelSnapshotRepr) -> Option<Self> {
        let source = snapshot.source_artifact_hash.to_hash().ok()?;
        match source.domain().name() {
            tenta_execution_artifact::NEMOCHONK_RELEASE_SOURCE => Some(Self::Release),
            "gguf-set" | "gguf-artifact" => Some(Self::Gguf),
            _ => None,
        }
    }

    /// The same of resident metadata, for a price asked before a load: none where they do not decode beside `manifest` or
    /// are another model's.
    pub(crate) fn of_metadata(metadata: &[u8], manifest: &ExecutionManifest) -> Option<Self> {
        match ResidentMetadata::decode_named(metadata, manifest)
            .ok()?
            .nemochonk?
        {
            tenta_execution_artifact::NemoChonkMetadata::Release(_) => Some(Self::Release),
            tenta_execution_artifact::NemoChonkMetadata::Gguf(_) => Some(Self::Gguf),
        }
    }
}

/// The weights and constants span ordinals of ADR-0016's arena.
const WEIGHTS_SPAN: u32 = 0;
const CONSTANTS_SPAN: u32 = 1;

/// The most threads one weights write is hashed on: a 16 MiB write is 16 leaves.
const LEAF_HASH_THREADS: usize = 16;

/// The threads one weights write is placed on, and the least bytes a thread is started for. The arena's pages are new
/// at a load, so one thread's copy waits for the system to clear every page behind it.
const PLACE_THREADS: usize = 4;
const PLACE_BYTES: usize = 1 << 20;

/// Copies `from` over `to`, of one length, on up to [`PLACE_THREADS`] threads.
pub(crate) fn place_bytes(to: &mut [u8], from: &[u8]) {
    let part = from.len().div_ceil(PLACE_THREADS).max(PLACE_BYTES);
    if from.len() <= part {
        to.copy_from_slice(from);
        return;
    }
    std::thread::scope(|scope| {
        for (to, from) in to.chunks_mut(part).zip(from.chunks(part)) {
            scope.spawn(move || to.copy_from_slice(from));
        }
    });
}

/// Whether a Metal kernel reads `code` as a destination.
#[must_use]
pub(crate) fn computes(code: u32) -> bool {
    COMPUTED_DESTINATIONS
        .iter()
        .chain(&COMPUTED_REGISTRY_DESTINATIONS)
        .any(|(known, _)| *known == code)
}

/// The registry-code bits of [`COMPUTED_REGISTRY_DESTINATIONS`]: bit `b` of word `w` is code
/// `REGISTRY_ENCODING_BASE + 64w + b`.
#[must_use]
pub(crate) fn computed_registry_bits()
-> [u64; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS] {
    let mut words = [0; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS];
    for (code, _) in COMPUTED_REGISTRY_DESTINATIONS {
        let ordinal = code - tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE;
        if let Some(word) = words.get_mut(ordinal as usize / 64) {
            *word |= 1 << (ordinal % 64);
        }
    }
    words
}

/// The fixed-code bits of [`COMPUTED_DESTINATIONS`].
#[must_use]
pub(crate) fn computed_encoding_bits() -> u64 {
    COMPUTED_DESTINATIONS
        .iter()
        .fold(0, |bits, (code, _)| bits | (1_u64 << code))
}

/// The wire reference of one registered profile.
fn reference_of(profile: &ResidentProfile) -> AppleResult<ProfileRefRepr> {
    let hash = |value| {
        ContentHashRepr::of(value).map_err(|_| AppleRefusal::MalformedStruct("profile hash"))
    };
    ProfileRefRepr::new(
        profile.name,
        profile.version,
        hash(&profile.body_hash)?,
        hash(&profile.schema_ref)?,
    )
    .map_err(|_| AppleRefusal::MalformedStruct("profile reference"))
}

/// **The registered profile `reference` names, if this backend computes every destination of
/// it.** Refused when the reference names no registered profile, when its schedule class is not
/// the dense decoder's, or when its fixed body names a destination no Metal kernel reads — the
/// last refusal names the code.
pub(crate) fn computed_profile(
    reference: &ProfileRefRepr,
) -> AppleResult<&'static ResidentProfile> {
    let profiles =
        resident_profiles().map_err(|error| AppleRefusal::NotComputed(error.to_string()))?;
    let profile = profiles
        .iter()
        .find(|candidate| reference_of(candidate).is_ok_and(|known| known == *reference))
        .ok_or_else(|| {
            AppleRefusal::NotComputed(
                "the profile reference names no registered profile".to_owned(),
            )
        })?;
    // **the routed-stream profile lays its file out by the Stream program's own recipes** (`crate::stream_program`),
    // not by its body's kept rows: each image's planes are admitted, or refused by tensor and format, by the program's
    // plan at the cut (`stream_program_plan`), and the profile is computed where its run is recorded
    if profile.name == tenta_execution_artifact::ROUTED_STREAM_PROFILE_NAME
        && RUN_PROFILES.iter().any(|(name, _)| *name == profile.name)
    {
        return Ok(profile);
    }
    let body = profile
        .decode_body()
        .map_err(|error| AppleRefusal::NotComputed(error.to_string()))?;
    // NemoChonk Nano's planes lie as its file stores them, and its engine admits each, or refuses it by tensor and type
    let nano = profile.name == tenta_execution_artifact::NEMOCHONK_PROFILE_NAME;
    for recipe in body.recipes.iter().filter(|_| !nano) {
        for format in &recipe.formats {
            if !has_kernel_for(format.destination_encoding)
                && !(profile.name == tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME
                    && GEMMA4_DESTINATIONS.contains(&format.destination_encoding))
                && !(profile.name == SPEECH_PROFILE
                    && format.destination_encoding == HALF_DESTINATION)
                && !(profile.name == TOWER_PROFILE
                    && format.destination_encoding
                        == tenta_execution_artifact::VISION_PLANE_ENCODING)
                && !(profile.name == NANO_TOWER_PROFILE
                    && nano_tower_reads(format.destination_encoding))
                && !(profile.name == tenta_execution_artifact::VOXCPM2_PROFILE_NAME
                    && VOX_DESTINATIONS.contains(&format.destination_encoding))
            {
                return Err(AppleRefusal::NotComputed(format!(
                    "profile {} stores destination encoding {}, which no Metal kernel of this \
                     backend reads",
                    profile.name, format.destination_encoding
                )));
            }
        }
    }
    let speech = profile.name == SPEECH_PROFILE;
    let voice = profile.name == VOICE_PROFILE;
    let vision = matches!(profile.name, TOWER_PROFILE | NANO_TOWER_PROFILE);
    let patches = profile.name == tenta_execution_artifact::VOXCPM2_PROFILE_NAME;
    if !speech
        && !voice
        && !vision
        && !patches
        && !nano
        && (1_u64 << body.profile_kind.schedule_class()) & COMPUTED_SCHEDULE_CLASSES == 0
    {
        return Err(AppleRefusal::NotComputed(format!(
            "profile {} runs schedule class {}, and this backend admits the dense decoder (class \
             0) and the mixed model (class 1)",
            profile.name,
            body.profile_kind.schedule_class()
        )));
    }
    if !RUN_PROFILES.iter().any(|(name, _)| *name == profile.name) {
        return Err(AppleRefusal::NotComputed(format!(
            "profile {} has no Metal run yet: its layouts are read by the kernels, but no real \
             model of it has been run on this backend",
            profile.name
        )));
    }
    Ok(profile)
}

/// **The capability row for one profile**: the fixed codes of [`COMPUTED_DESTINATIONS`], the
/// registry codes of [`COMPUTED_REGISTRY_DESTINATIONS`], the schedule classes this backend cuts an
/// engine for — or the refusal of [`computed_profile`].
pub(crate) fn capability_row(
    reference: &ProfileRefRepr,
) -> AppleResult<ModelArtifactLoadCapabilityRepr> {
    let profile = computed_profile(reference)?;
    let encoder = matches!(
        profile.name,
        "amd-llama-bidirectional" | "amd-gemma-embedding2"
    );
    let gemma = profile.name == "amd-gemma-embedding2";
    let qwen3 = profile.name == QWEN3_DENSE_PROFILE;
    let fp4_profile = FP_PROFILES.contains(&profile.name);
    let vision = profile.name == TOWER_PROFILE;
    // NemoChonk Nano's tower keeps each matrix in its file's encoding: its row names every one its files store
    let nano_tower = profile.name == NANO_TOWER_PROFILE;
    let speech = profile.name == SPEECH_PROFILE || vision || nano_tower;
    let voice = profile.name == VOICE_PROFILE;
    // the post-norm cross-encoder (kind 15) stores every value F32 and runs the mixed class
    let post_norm = profile.name == tenta_execution_artifact::POST_NORM_PROFILE_NAME;
    // Gemma 4's text decoder (kind 16, class 1) stores each tensor in its file's encoding: its row names exactly those
    let gemma4 = profile.name == tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME;
    // Muse Glimmer's text decoder (kind 18, class 1) is Gemma 4's program over F32 vectors and row-major `Q4_K`: its row
    // names exactly the codes its file stores
    let glimmer = profile.name == tenta_execution_artifact::MUSE_GLIMMER_TEXT_PROFILE_NAME;
    // the routed stream (kind 14, class 5) lists every code its releases store; the Stream program's plan refuses by
    // tensor what it does not read
    let stream = profile.name == tenta_execution_artifact::ROUTED_STREAM_PROFILE_NAME;
    // VoxCPM2 (kind 17, class 6) stores each plane in a row of its own four: the row names exactly those
    let patches = profile.name == tenta_execution_artifact::VOXCPM2_PROFILE_NAME;
    // NemoChonk Nano (kind 19, class 7) lists every code its files store; its engine refuses by tensor what it does not
    // read
    let nano = profile.name == tenta_execution_artifact::NEMOCHONK_PROFILE_NAME;
    Ok(ModelArtifactLoadCapabilityRepr {
        struct_size: std::mem::size_of::<ModelArtifactLoadCapabilityRepr>(),
        profile: *reference,
        manifest_version: ModelArtifactLoadCapabilityRepr::MANIFEST_VERSION,
        supported_encodings: if voice || post_norm {
            1 << 0
        } else if vision {
            (1 << 0) | (1 << tenta_execution_artifact::VISION_PLANE_ENCODING)
        } else if nano_tower {
            fp_profile_bits(profile)?.0
        } else if speech {
            (1 << 0) | (1 << HALF_DESTINATION)
        } else if encoder {
            if gemma {
                (1 << 0) | (1 << 3) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 8)
            } else {
                (1 << 0) | (1 << 6)
            }
        } else if fp4_profile || gemma4 || glimmer || stream || patches || nano {
            fp_profile_bits(profile)?.0
        } else if qwen3 {
            (1 << 0) | (1 << 6) | (1 << 8)
        } else {
            computed_encoding_bits()
        },
        supported_schedule_classes: if voice {
            1 << VOICE_SCHEDULE_CLASS
        } else if speech {
            1 << SPEECH_SCHEDULE_CLASS
        } else if encoder || qwen3 || post_norm {
            1 << tenta_schedule::mixed::SCHEDULE_MIXED
        } else if gemma4 {
            1 << tenta_execution_artifact::GEMMA4_SCHEDULE_CLASS
        } else if glimmer {
            1 << tenta_execution_artifact::MUSE_GLIMMER_SCHEDULE_CLASS
        } else if stream {
            1 << tenta_execution_artifact::STREAM_SCHEDULE_CLASS
        } else if patches {
            1 << tenta_execution_artifact::VOX_SCHEDULE_CLASS
        } else if nano {
            1 << NANO_SCHEDULE_CLASS
        } else {
            COMPUTED_SCHEDULE_CLASSES
        },
        max_chunk_bytes: ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES,
        supported_registry_encodings: if encoder && gemma {
            let mut words = [0; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS];
            let code = tenta_core_types::encoding_code::Q5_K_RESIDENT
                - tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE;
            words[code as usize / 64] |= 1 << (code % 64);
            words
        } else if nano_tower {
            fp_profile_bits(profile)?.1
        } else if encoder || speech || voice || post_norm {
            [0; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS]
        } else if fp4_profile || gemma4 || glimmer || stream || patches || nano {
            fp_profile_bits(profile)?.1
        } else if qwen3 {
            // the dense `qwen3` encoder reads a release kept as released: BF16 resident planes
            // ([`QWEN3_DENSE_PROFILE`])
            let mut words = computed_registry_bits();
            let code = tenta_core_types::encoding_code::BF16_RESIDENT
                - tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE;
            words[code as usize / 64] |= 1 << (code % 64);
            words
        } else {
            let mut words = computed_registry_bits();
            let code = tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT
                - tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE;
            words[code as usize / 64] &= !(1 << (code % 64));
            words
        },

        // Gemma 4's dense engine holds two chained greedy rounds (ABI 44 group 41); every other model one step
        max_in_flight: if gemma4 { 2 } else { 1 },
        max_in_flight_per_seat: if gemma4 { 2 } else { 1 },
    })
}

/// A manifest this backend admits, and the arena it needs.
pub(crate) struct AdmittedManifest {
    pub(crate) manifest: ExecutionManifest,
    /// The resident profile, or `None` for a drafter image (the MTP head), which has none.
    pub(crate) profile: Option<&'static ResidentProfile>,
    /// The bytes from arena offset zero to the furthest span end.
    pub(crate) arena_bytes: u64,
}

/// **A manifest and the content address it is named by**, decoded and compared — what group 19's
/// window question reads before any load exists.
pub(crate) fn addressed_manifest(
    bytes: &[u8],
    hash: ContentHashRepr,
) -> AppleResult<ExecutionManifest> {
    let manifest = ExecutionManifest::decode(bytes)
        .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
    let address = manifest
        .content_address()
        .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
    if hash_repr(&address)? != hash {
        return Err(AppleRefusal::ArtifactHashMismatch);
    }
    Ok(manifest)
}

fn hash_repr(hash: &tenta_core_types::ContentHash) -> AppleResult<ContentHashRepr> {
    ContentHashRepr::of(hash).map_err(|_| AppleRefusal::ArtifactHashMismatch)
}

/// **Admits a manifest before anything is allocated**: decoded by the one codec, its content
/// address equal to `artifact_hash`, its profile and model snapshot the ones the load declares, its
/// profile one this backend computes ([`computed_profile`]), its schedule class one this backend
/// cuts an engine for, every tensor's encoding computed, and a weights span present.
pub(crate) fn admit_manifest(
    manifest_bytes: &[u8],
    artifact_hash: ContentHashRepr,
    snapshot: &ModelSnapshotRepr,
) -> AppleResult<AdmittedManifest> {
    let manifest = ExecutionManifest::decode(manifest_bytes)
        .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
    let address = manifest
        .content_address()
        .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
    if hash_repr(&address)? != artifact_hash {
        return Err(AppleRefusal::ArtifactHashMismatch);
    }
    let declared = snapshot.profile.name().map_err(|_| {
        AppleRefusal::ModelManifest("the load's profile name is unreadable".to_owned())
    })?;
    if manifest.profile.name != declared
        || manifest.profile.version != snapshot.profile.version
        || hash_repr(&manifest.profile.body_hash)? != snapshot.profile.body_hash
        || hash_repr(&manifest.profile.schema_ref)? != snapshot.profile.schema_ref
    {
        return Err(AppleRefusal::ModelManifest(
            "the manifest and the load declare different resident profiles".to_owned(),
        ));
    }
    let snapshot_hash = snapshot
        .snapshot_hash
        .to_hash()
        .map_err(|_| AppleRefusal::ArtifactHashMismatch)?;
    if manifest.model_snapshot_hash != snapshot_hash {
        return Err(AppleRefusal::ModelManifest(
            "the manifest names a different model snapshot than the one the load declares"
                .to_owned(),
        ));
    }
    let profile = computed_profile(&snapshot.profile)?;
    let body = profile
        .decode_body()
        .map_err(|error| AppleRefusal::NotComputed(error.to_string()))?;
    let encoder = match body.profile_kind {
        tenta_execution_artifact::ResidentProfileKind::LlamaBidirectional => {
            Some(crate::encoder_layout::EncoderFamily::Nemotron)
        }
        tenta_execution_artifact::ResidentProfileKind::GemmaEmbedding2 => {
            Some(crate::encoder_layout::EncoderFamily::Gemma)
        }
        tenta_execution_artifact::ResidentProfileKind::Qwen3Dense => Some(
            crate::encoder_layout::EncoderFamily::of(&snapshot.shape)
                .filter(|family| family.is_qwen3())
                .ok_or_else(|| {
                    AppleRefusal::NotComputed(
                        "the Qwen3 resident profile requires its verified Metal shape".to_owned(),
                    )
                })?,
        ),
        _ => None,
    };
    if encoder.is_some() && crate::encoder_layout::EncoderFamily::of(&snapshot.shape) != encoder {
        return Err(AppleRefusal::NotComputed(
            "the resident encoder profile requires its verified Metal shape".to_owned(),
        ));
    }
    // **The manifest runs its profile's schedule class**, so the engine cut for it is the one that
    // profile's layouts were written for: a dense profile's arena is never read by the hybrid
    // engine, nor the reverse.
    if manifest.schedule_class != body.profile_kind.schedule_class() {
        return Err(AppleRefusal::NotComputed(format!(
            "the manifest declares schedule class {} and its profile {} runs class {}",
            manifest.schedule_class,
            profile.name,
            body.profile_kind.schedule_class()
        )));
    }
    // **Every tensor is in a layout a Metal kernel reads.** Whether it is the layout its profile
    // stores for that tensor is the metadata's to say, checked against the manifest at seal.
    // (a routed-stream manifest's tensors are the file's as stored: the Metal Stream program holds the planes it lays
    // out to a product at its first weights write, `crate::stream_program`)
    // (and a Nano manifest's too: its types are held here, its planes' shapes by `crate::nano` at the cut)
    let program = validates_its_own_planes(manifest.schedule_class);
    if manifest.schedule_class == NANO_SCHEDULE_CLASS {
        admit_nano_types(&manifest.tensors)?;
    }
    if let Some(tensor) = manifest.tensors.iter().filter(|_| !program).find(|tensor| {
        !kernel_for_profile(profile.name, tensor.encoding)
            || (encoder.is_some_and(|family| !family.is_qwen3())
                && !matches!(tensor.encoding, 0 | 3 | 4 | 6 | 7 | 8 | 121))
            || (encoder.is_some_and(|family| family.is_qwen3())
                && !matches!(
                    tensor.encoding,
                    0 | 6 | 8 | 121 | 185 | tenta_core_types::encoding_code::BF16_RESIDENT
                ))
    }) {
        return Err(AppleRefusal::NotComputed(format!(
            "tensor {} names destination encoding {}, which this Metal profile does not admit",
            tensor.name, tensor.encoding
        )));
    }
    if !manifest
        .spans
        .iter()
        .any(|span| span.ordinal == WEIGHTS_SPAN)
    {
        return Err(AppleRefusal::ModelManifest(
            "the manifest declares no weights span".to_owned(),
        ));
    }
    let arena_bytes = manifest
        .spans
        .iter()
        .try_fold(0_u64, |end, span| {
            span.arena_offset
                .checked_add(span.length)
                .map(|span_end| end.max(span_end))
        })
        .ok_or_else(|| AppleRefusal::ModelManifest("a span ends past u64".to_owned()))?;
    if arena_bytes == 0 {
        return Err(AppleRefusal::ModelManifest(
            "the manifest's arena is empty".to_owned(),
        ));
    }
    Ok(AdmittedManifest {
        manifest,
        profile: Some(profile),
        arena_bytes,
    })
}

/// A prediction head belongs to one source. The transport's shape names one
/// attention layer and its shared expert, without the target's recurrence.
fn check_release_head_snapshot(
    snapshot: &ModelSnapshotRepr,
    head: &tenta_execution_artifact::NanoMtpHead,
) -> AppleResult<()> {
    use sha2::{Digest, Sha256};
    use tenta_core_types::{ContentHash, SchemaId};
    use tenta_device::plugin::repr::{ModelShapeRepr, MoeShapeRepr};
    let digest = |schema: &str, body: &[u8]| {
        let domain = SchemaId::of_source(schema).map_err(|_| AppleRefusal::ArtifactHashMismatch)?;
        hash_repr(&ContentHash::new(domain, Sha256::digest(body).into()))
    };
    let config = tenta_execution_artifact::NANO_RELEASE_MTP_TRANSFORMATION.as_bytes();
    if snapshot.source_artifact_length != head.image_bytes()
        || snapshot.pinned_model_hash != snapshot.source_artifact_hash
        || snapshot.pinned_processors_hash != snapshot.source_artifact_hash
        || snapshot.pinned_configuration_hash != digest("tentaforge-configuration", config)?
        || snapshot.shape_hash != digest("tentaforge-model-shape", &head.encode())?
    {
        return Err(AppleRefusal::ArtifactHashMismatch);
    }
    let target = ModelShapeRepr::nemochonk_nano();
    let context = snapshot.shape.context;
    let feed_forward = head
        .tensor("ffn_up_shexp.weight")
        .ok_or(AppleRefusal::OutOfRange)?
        .1
        .rows;
    let expected = ModelShapeRepr {
        layers: 1,
        feed_forward,
        context,
        gdp: [0; 4],
        recurrence_present: 0,
        recurrence_state: 0,
        recurrence_key_heads: 0,
        recurrence_value_heads: 0,
        recurrence_conv_kernel: 0,
        recurrence_full_attention_interval: 0,
        moe: MoeShapeRepr::NONE,
        ..target
    };
    if !(1..=target.context).contains(&context) || snapshot.shape != expected {
        return Err(AppleRefusal::ModelManifest(
            "the declared Nano prediction dimensions differ from its release".into(),
        ));
    }
    Ok(())
}

/// Authenticate the two pinned files, their declared shape and the digest
/// of the target-bound metadata before allocating the weights arena.
fn check_mixer_snapshot(
    snapshot: &ModelSnapshotRepr,
    manifest: &ExecutionManifest,
) -> AppleResult<()> {
    use sha2::{Digest, Sha256};
    use tenta_core_types::{ContentHash, SchemaId};
    use tenta_device::plugin::repr::{
        KvLayoutRepr, ModelShapeRepr, MoeShapeRepr, StreamShapeRepr, SuppressedTokensRepr,
    };
    use tenta_execution_artifact::NanoMixer;

    let source = snapshot
        .source_artifact_hash
        .to_hash()
        .map_err(|_| AppleRefusal::ArtifactHashMismatch)?;
    NanoMixer::admit(&source, manifest)
        .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
    let [metadata] = manifest.sections.as_slice() else {
        return Err(AppleRefusal::ArtifactHashMismatch);
    };
    let digest = |schema: &str, hash| {
        let domain = SchemaId::of_source(schema).map_err(|_| AppleRefusal::ArtifactHashMismatch)?;
        hash_repr(&ContentHash::new(domain, hash))
    };
    let (transformation, bytes) = if manifest.profile.version == NanoMixer::AFFINE_VERSION {
        (NanoMixer::AFFINE_TRANSFORMATION, NanoMixer::AFFINE_BYTES)
    } else {
        (NanoMixer::TRANSFORMATION, NanoMixer::BYTES)
    };
    let config = Sha256::digest(transformation.as_bytes()).into();
    if snapshot.source_artifact_length != bytes
        || snapshot.pinned_model_hash != snapshot.source_artifact_hash
        || snapshot.pinned_processors_hash != snapshot.source_artifact_hash
        || snapshot.pinned_configuration_hash != digest("tentaforge-configuration", config)?
        || snapshot.shape_hash != digest("tentaforge-model-shape", *metadata.hash.digest())?
    {
        return Err(AppleRefusal::ArtifactHashMismatch);
    }
    let context = snapshot.shape.context;
    let expected = ModelShapeRepr {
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
        context,
        vocabulary: 262_144,
        recurrence_present: 0,
        recurrence_reserved: 0,
        gdp: [0; 4],
        recurrence_state: 0,
        recurrence_key_heads: 0,
        recurrence_value_heads: 0,
        recurrence_conv_kernel: 0,
        recurrence_full_attention_interval: 0,
        moe: MoeShapeRepr::NONE,
        stream: StreamShapeRepr::NONE,
        kv_layout: KvLayoutRepr::NONE,
        suppressed: SuppressedTokensRepr::NONE,
    };
    if !(1..=1_048_576).contains(&context) || snapshot.shape != expected {
        return Err(AppleRefusal::ModelManifest(
            "the declared shape differs from the Nano mixer draft".to_owned(),
        ));
    }
    Ok(())
}

/// **Admits the manifest of a drafter image** (the model's own MTP head): decoded by the one codec,
/// its content address equal to `artifact_hash`, its profile the drafter profile the snapshot
/// declares (by name, version and both hashes) and its model snapshot the one the load declares, a
/// weights span present. Nothing here is a resident profile: the image is read by `crate::hybrid`'s
/// head, not cut into an engine.
pub(crate) fn admit_drafter_manifest(
    manifest_bytes: &[u8],
    artifact_hash: ContentHashRepr,
    snapshot: &ModelSnapshotRepr,
) -> AppleResult<AdmittedManifest> {
    let manifest = ExecutionManifest::decode(manifest_bytes)
        .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
    let address = manifest
        .content_address()
        .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
    if hash_repr(&address)? != artifact_hash {
        return Err(AppleRefusal::ArtifactHashMismatch);
    }
    let declared = snapshot.profile.name().map_err(|_| {
        AppleRefusal::ModelManifest("the load's profile name is unreadable".to_owned())
    })?;
    // The profile the load declares picks the drafter kind: an MTP head (NemoChonk Nano's is its own), a DFlash drafter
    // (with or without a DFlash 2 candidate selector) or a DSpine drafter.
    let expected = if declared == tenta_execution_artifact::DFLASH_PROFILE_NAME {
        tenta_execution_artifact::dflash_profile_version(snapshot.profile.version)
            .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?
    } else if declared == tenta_execution_artifact::DSPINE_PROFILE_NAME {
        tenta_execution_artifact::dspine_profile()
            .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?
    } else if declared == tenta_execution_artifact::NanoMixer::NAME {
        tenta_execution_artifact::NanoMixer::profile(snapshot.profile.version)
            .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?
    } else if declared == tenta_execution_artifact::NANO_MTP_PROFILE_NAME {
        tenta_execution_artifact::nano_mtp_profile_version(snapshot.profile.version)
            .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?
    } else {
        tenta_execution_artifact::mtp_profile_ref()
            .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?
    };
    if declared != expected.name
        || snapshot.profile.version != expected.version
        || hash_repr(&expected.body_hash)? != snapshot.profile.body_hash
        || hash_repr(&expected.schema_ref)? != snapshot.profile.schema_ref
        || manifest.profile.name != expected.name
        || manifest.profile.version != expected.version
        || hash_repr(&manifest.profile.body_hash)? != snapshot.profile.body_hash
        || hash_repr(&manifest.profile.schema_ref)? != snapshot.profile.schema_ref
    {
        return Err(AppleRefusal::ModelManifest(
            "the manifest and the load do not declare the drafter profile".to_owned(),
        ));
    }
    let snapshot_hash = snapshot
        .snapshot_hash
        .to_hash()
        .map_err(|_| AppleRefusal::ArtifactHashMismatch)?;
    if manifest.model_snapshot_hash != snapshot_hash {
        return Err(AppleRefusal::ModelManifest(
            "the manifest names a different model snapshot than the one the load declares"
                .to_owned(),
        ));
    }
    // NemoChonk Nano's head keeps the blocks of its file, as its target does; the attach reads each tensor's own type and
    // refuses one that no product decodes by name
    let mixer = declared == tenta_execution_artifact::NanoMixer::NAME;
    if mixer {
        check_mixer_snapshot(snapshot, &manifest)?;
    }
    let own_blocks = declared == tenta_execution_artifact::NANO_MTP_PROFILE_NAME;
    if own_blocks
        && manifest.profile.version == tenta_execution_artifact::NANO_RELEASE_MTP_PROFILE_VERSION
    {
        let source = snapshot
            .source_artifact_hash
            .to_hash()
            .map_err(|_| AppleRefusal::ArtifactHashMismatch)?;
        let head = tenta_execution_artifact::admit_nano_release_head(&source, &manifest)
            .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
        check_release_head_snapshot(snapshot, &head)?;
    }
    let admitted = |encoding: u32| {
        computes(encoding)
            || (own_blocks && encoding == tenta_core_types::encoding_code::MXFP4_SOURCE)
            || (mixer
                && encoding
                    == if manifest.profile.version
                        == tenta_execution_artifact::NanoMixer::AFFINE_VERSION
                    {
                        tenta_execution_artifact::NanoMixer::AFFINE_ENCODING
                    } else {
                        tenta_execution_artifact::NanoMixer::ENCODING
                    })
    };
    if let Some(tensor) = manifest
        .tensors
        .iter()
        .find(|tensor| !admitted(tensor.encoding))
    {
        return Err(AppleRefusal::NotComputed(format!(
            "tensor {} names destination encoding {}, which this Metal profile does not admit",
            tensor.name, tensor.encoding
        )));
    }
    if !manifest
        .spans
        .iter()
        .any(|span| span.ordinal == WEIGHTS_SPAN)
    {
        return Err(AppleRefusal::ModelManifest(
            "the manifest declares no weights span".to_owned(),
        ));
    }
    let arena_bytes = manifest
        .spans
        .iter()
        .try_fold(0_u64, |end, span| {
            span.arena_offset
                .checked_add(span.length)
                .map(|span_end| end.max(span_end))
        })
        .ok_or_else(|| AppleRefusal::ModelManifest("a span ends past u64".to_owned()))?;
    if arena_bytes == 0 {
        return Err(AppleRefusal::ModelManifest(
            "the manifest's arena is empty".to_owned(),
        ));
    }
    Ok(AdmittedManifest {
        manifest,
        profile: None,
        arena_bytes,
    })
}

/// **Whether a workspace policy lets an arena of `arena_bytes` be placed whole on the device.** A
/// weight ceiling below the arena (`--weights-on-card`) is honoured by the disk tier (ADR-0040 and
/// its amendment of 2026-10-06): the arena is placed only when the host sets the tiers, and the
/// ceiling is what the resident layers may take.
#[must_use]
pub(crate) const fn whole_on_device(policy: &WorkspacePolicyRepr, arena_bytes: u64) -> bool {
    !(policy.weights_on_card_kind == WorkspacePolicyRepr::WEIGHTS_AT_MOST
        && policy.weights_on_card_value < arena_bytes)
}

/// **The memory an arena is written into** (`tenta_pool_runtime::weights::ArenaBuffer`): a Metal
/// buffer on the device, read and written in place; a plain vector in tests (the shared crate's).
impl tenta_pool_runtime::weights::ArenaBuffer for crate::platform::PlatformBuffer {
    fn length(&self) -> u64 {
        self.bytes().len() as u64
    }

    fn read(&self, at: usize, length: usize) -> Option<&[u8]> {
        self.bytes().get(at..at.checked_add(length)?)
    }

    fn write(&mut self, at: usize, bytes: &[u8]) -> std::io::Result<()> {
        let place = at
            .checked_add(bytes.len())
            .and_then(|end| self.bytes_mut().get_mut(at..end))
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "a write past the buffer")
            })?;
        place_bytes(place, bytes);
        Ok(())
    }
}

/// The half-open extents a component has been written over.
#[derive(Default)]
struct Written {
    spans: BTreeMap<u64, u64>,
}

impl Written {
    /// Records `[offset, end)`. A second write at a recorded offset replaces the first: losing
    /// coverage is the safe direction, refused at seal; a hole reported as covered is not possible.
    fn add(&mut self, offset: u64, end: u64) {
        self.spans.insert(offset, end);
    }

    /// Whether every byte of `[start, end)` has been written.
    fn covers(&self, start: u64, end: u64) -> bool {
        let mut reached = start;
        for (at, span_end) in &self.spans {
            if reached >= end {
                break;
            }
            if *at > reached {
                return false;
            }
            reached = reached.max(*span_end);
        }
        reached >= end
    }
}

/// One model load in progress, from `begin_model_load` to its seal or its abort.
pub(crate) struct ModelLoad<A: tenta_pool_runtime::weights::ArenaBuffer> {
    /// The raw device handle the load belongs to.
    pub(crate) device: u64,
    /// The envelope the load was begun under.
    pub(crate) security: SecurityEnvelope,
    /// The device incarnation the context named.
    pub(crate) incarnation: u64,
    /// The raw workspace handle begun beside it.
    pub(crate) workspace: u64,
    snapshot: ModelSnapshotRepr,
    manifest: ExecutionManifest,
    profile: Option<&'static ResidentProfile>,
    metadata: Vec<u8>,
    metadata_written: Written,
    constants_written: Written,
    /// The threads that check the leaves of an arena held whole behind the writes; before the arena, so they are joined before
    /// it is freed.
    crew: Option<LeafCrew>,
    /// The arena: not yet placed (a model past the device's memory, placed once its disk tier is
    /// set), placed, or released when the load is poisoned — dropping it zeroes and releases it.
    arena: ArenaState<A>,
    /// The arena's length, from the manifest.
    arena_bytes: u64,
    /// Whether any chunk has been written: the tiers are set before the first write or never.
    written: bool,
    /// The compute-precision plan (ADR-0050), set once before the first write; the native path
    /// until then.
    precision: Option<crate::precision::LoadPrecision>,
    /// **The directory the load's own unnamed disk files are made in** (group 46, ADR-0013 amendment of
    /// 2026-11-22), set once before the first write; `None` for a load the host set none on.
    disk_directory: Option<std::path::PathBuf>,
    /// `(offset, manifest tensor index)` of every weights tensor, ordered by offset.
    starts: Vec<(u64, usize)>,
    /// Per manifest tensor, one flag per leaf, set once it was compared or, with a crew, handed over to be; empty outside the
    /// weights span.
    verified: Vec<Vec<bool>>,
    /// **The tensors that take an order of their own as they are written** (NemoChonk Nano's, `crate::nano_order`), by manifest
    /// tensor, from their first write on.
    laying: BTreeMap<usize, crate::nano_order::Laying>,
    poisoned: bool,
}

/// **Whether an unnamed file can be made in `directory`** (group 46: the backend refuses a directory it cannot make one
/// in, and tries no other): the key/value disk tier's own file (`tenta_spill::CachedSpillFile`, the one
/// `tenta_pool_runtime::kv_disk::KvDisk::create` makes), made empty and dropped at once, so nothing is left there.
///
/// # Errors
///
/// [`AppleRefusal::DiskDirectory`] with the system's sentence, which names the directory and why.
pub(crate) fn probe_disk_directory(directory: &std::path::Path) -> AppleResult<()> {
    tenta_spill::CachedSpillFile::create(directory, 0)
        .map(drop)
        .map_err(|error| AppleRefusal::DiskDirectory(error.to_string()))
}

/// Where a load's arena is.
enum ArenaState<A: tenta_pool_runtime::weights::ArenaBuffer> {
    /// Not placed yet: the arena is past what the device's memory holds whole, and is placed when
    /// the host sets its disk tier (ADR-0040), before the first write.
    Pending,
    /// Placed, whole or tiered.
    Ready(StreamArena<A>),
    /// **A routed-stream load (schedule class 5) before its first weights write**: its arena is the Metal Stream
    /// program's own layout (`crate::stream_program`), which only the whole metadata sizes, so nothing is held yet.
    Unreserved,
    /// The routed-stream image planned at its first weights write ([`ModelLoad::program_due`]), its buffer not yet
    /// placed.
    Planned(Box<(crate::stream_program::StreamProgramPlan, ResidentMetadata)>),
    /// The routed-stream program's buffer, every verified weights write landing into it.
    Program(Box<crate::stream_program::StreamWeights<A>>),
    /// Released by a refusal that poisoned the load.
    Released,
}

/// A sealed model: its arena, every byte verified, and the metadata that describes it.
pub(crate) struct SealedModel<A: tenta_pool_runtime::weights::ArenaBuffer> {
    pub(crate) device: u64,
    /// The envelope the load was begun under: every later call on the model is held to it.
    pub(crate) security: SecurityEnvelope,
    /// The arena, whole or tiered: the engine reads it, and dropping it releases it.
    pub(crate) arena: StreamArena<A>,
    /// The decoded per-model metadata the arena was sealed against: shape, sources, layers. The
    /// Metal engine is cut from it.
    #[allow(dead_code)]
    pub(crate) nano_geometry: Vec<tenta_execution_artifact::NanoRowGeometry>,
    pub(crate) metadata: ResidentMetadata,
    /// `(arena offset, length)` of the weights span and of the constants span: where the planes'
    /// offsets start, and the norms the engine reads. A routed-stream model's are its program's buffer: the plan's
    /// arena and the vector arena after it (`ModelLoad::seal_program`).
    #[allow(dead_code)]
    pub(crate) weights_span: (u64, u64),
    #[allow(dead_code)]
    pub(crate) constants_span: (u64, u64),
    /// What the load's compute-precision plan chose: the cache the engine is cut in and the pass.
    pub(crate) precision: crate::precision::LoadPrecision,
    /// **The directory group 46 set** (the key/value disk tier's file is made there at pool set-up), `None` where the
    /// host set none.
    pub(crate) disk_directory: Option<std::path::PathBuf>,
    /// **The tokens no pick of the model's rows answers** (ABI 85), the load snapshot's: every engine cut from the model
    /// writes their logits out of each row its head answers before any pick or read.
    pub(crate) suppressed: Vec<u32>,
}

/// The first byte of a tensor of the weights span at `start`, `offset` bytes into it.
fn in_arena(start: u64, offset: u64) -> usize {
    let at = start.checked_add(offset);
    at.and_then(|at| usize::try_from(at).ok())
        .unwrap_or(usize::MAX)
}

impl SealedModel<crate::platform::PlatformBuffer> {
    /// **Narrows NemoChonk Nano's routers to the BF16 values they hold** (`crate::nano_order::narrow`), once, behind the seal's
    /// last check and before an engine is cut: its plan reads them as BF16 matrices from then on.
    pub(crate) fn narrow_routers(&mut self) {
        let start = self.weights_span.0;
        let sources = self.metadata.sources.iter().zip(&mut self.nano_geometry);
        let routers = sources.filter(|(source, own)| {
            own.ggml_type == 0 && crate::nano_order::is_router(&source.name)
        });
        let arena = self.arena.resident_mut().bytes_mut();
        for (source, own) in routers {
            let at = in_arena(start, source.destination_offset);
            let length = usize::try_from(source.destination_length).unwrap_or(usize::MAX);
            let matrix = at
                .checked_add(length)
                .and_then(|end| arena.get_mut(at..end));
            if matrix.is_some_and(crate::nano_order::narrow) {
                own.ggml_type = 30;
                own.stride /= 2;
            }
        }
    }

    /// How the passes of a NemoChonk Nano on the matrix units are priced: with a copy of the output matrix where decode rows pick out of
    /// one.
    pub(crate) fn nano_units(&self) -> crate::nano_price::PromptUnits {
        let mut sources = self.metadata.sources.iter().zip(&self.nano_geometry);
        let short = sources.any(|(source, own)| {
            source.name == "output.weight" && own.ggml_type == crate::nano_price::SHORT_CODE
        });
        if short && self.precision.nano_asked().codes.is_some() {
            crate::nano_price::PromptUnits::HalfAndShort
        } else {
            crate::nano_price::PromptUnits::Half
        }
    }
}

impl SealedDrafter<crate::platform::PlatformBuffer> {
    /// **Puts the matrices of NemoChonk Nano's prediction head in the order its products read them** (`crate::nano_order`),
    /// before anything is lent the image. The model's own take it as they are written ([`ModelLoad::write_behind`]).
    pub(crate) fn lay_matrices(&mut self) -> AppleResult<()> {
        let DrafterShape::NanoMtp(head) = &self.shape else {
            return Ok(());
        };
        let start = self.image.0;
        let tensors = head.tensors().into_iter();
        let tensors =
            tensors.map(|(name, offset, geometry)| (name, in_arena(start, offset), geometry));
        let arena = std::sync::Arc::get_mut(&mut self.arena).ok_or(AppleRefusal::OutOfRange)?;
        crate::nano_order::lay_matrices(arena.resident_mut().bytes_mut(), tensors)
    }
}

/// **The shape a drafter image declares**, by kind.
// read only by the Metal platform module, which a non-Apple build does not compile
#[cfg_attr(not(all(feature = "apple-gpu", target_os = "macos")), allow(dead_code))]
#[derive(Clone, Debug)]
pub(crate) enum DrafterShape {
    Mtp(tenta_execution_artifact::MtpShape),
    /// A DFlash drafter's shape and how its projections are resident (interleaved `Q8_0`, or a GGUF drafter's `Q4_K`).
    DFlash(
        tenta_execution_artifact::DFlashShape,
        tenta_execution_artifact::DFlashEncoding,
    ),
    DSpine(tenta_execution_artifact::DSpineShape),
    /// NemoChonk Nano's own head: the types its image stores its tensors in, which place every one.
    NanoMtp(tenta_execution_artifact::NanoMtpHead),
    /// The original BF16 Nano DFlash2 payload and the target it relies on.
    NanoMixer(tenta_execution_artifact::NanoMixer),
}

/// A sealed drafter image: its arena, every byte verified, and the head's shape.
pub(crate) struct SealedDrafter<A: tenta_pool_runtime::weights::ArenaBuffer> {
    pub(crate) security: SecurityEnvelope,
    /// Shared with an engine that reads the image in place, so the card holds it once; the arena
    /// is released when the last of the two lets go.
    pub(crate) arena: std::sync::Arc<StreamArena<A>>,
    pub(crate) shape: DrafterShape,
    /// `(arena offset, length)` of the weights span: where the image starts.
    pub(crate) image: (u64, u64),
}

/// What a seal made.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Sealed<A: tenta_pool_runtime::weights::ArenaBuffer> {
    Model(SealedModel<A>),
    Drafter(SealedDrafter<A>),
}

impl<A: tenta_pool_runtime::weights::ArenaBuffer> ModelLoad<A> {
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn report_host_backings(&self) {
        let owner = "loading-model-until-seal-poison-or-abort";
        crate::host_backings::manifest(owner, &self.manifest);
        crate::host_backings::vector(owner, "load.metadata", &self.metadata);
        crate::host_backings::vector(owner, "load.starts", &self.starts);
        crate::host_backings::vector(owner, "load.verified", &self.verified);
        for (index, flags) in self.verified.iter().enumerate() {
            crate::host_backings::vector(owner, &format!("load.verified[{index}]"), flags);
        }
        for (site, ranges) in [
            ("load.metadata_written", &self.metadata_written.spans),
            ("load.constants_written", &self.constants_written.spans),
        ] {
            eprintln!(
                "host_backing owner={owner} site={site} kind=BTreeMap len={} element_bytes={} value_header_bytes={} capacity=unexposed node_bytes=unexposed allocator_page_slack=unexposed",
                ranges.len(),
                std::mem::size_of::<(u64, u64)>(),
                std::mem::size_of_val(ranges),
            );
        }
        if let ArenaState::Ready(arena) = &self.arena
            && let Some(stream) = arena.stream()
        {
            crate::host_backings::tier_plan(owner, &stream.plan);
        }
    }

    /// Opens a load over an admitted manifest and the arena already charged and allocated for it —
    /// or, with `None`, over an arena placed later, when the host sets its disk tier.
    pub(crate) fn begin(
        device: u64,
        security: SecurityEnvelope,
        incarnation: u64,
        workspace: u64,
        snapshot: &ModelSnapshotRepr,
        admitted: AdmittedManifest,
        arena: Option<A>,
    ) -> Self {
        let AdmittedManifest {
            manifest,
            profile,
            arena_bytes,
        } = admitted;
        let mut starts: Vec<(u64, usize)> = manifest
            .tensors
            .iter()
            .enumerate()
            .filter(|(_, tensor)| tensor.span == WEIGHTS_SPAN)
            .map(|(index, tensor)| (tensor.offset, index))
            .collect();
        starts.sort_unstable();
        let verified = manifest
            .tensors
            .iter()
            .map(|tensor| {
                if tensor.span == WEIGHTS_SPAN {
                    vec![false; tensor.chunks.len()]
                } else {
                    Vec::new()
                }
            })
            .collect();
        // a routed-stream load reserves its program's own arena at its first weights write, never the manifest's
        let program = profile.is_some()
            && manifest.schedule_class == tenta_execution_artifact::STREAM_SCHEDULE_CLASS;
        Self {
            device,
            security,
            incarnation,
            workspace,
            snapshot: *snapshot,
            manifest,
            profile,
            metadata: Vec::new(),
            metadata_written: Written::default(),
            constants_written: Written::default(),
            arena: match arena {
                _ if program => ArenaState::Unreserved,
                Some(arena) => ArenaState::Ready(StreamArena::whole(arena)),
                None => ArenaState::Pending,
            },
            arena_bytes,
            written: false,
            precision: None,
            disk_directory: None,
            starts,
            verified,
            laying: BTreeMap::new(),
            crew: None,
            poisoned: false,
        }
    }

    /// What the crew has found so far, as a write asks it (tests only).
    #[cfg(test)]
    pub(crate) fn crew_word(&self) -> AppleResult<()> {
        let word = self
            .crew
            .as_ref()
            .map_or(Ok(()), |crew| crew.room(usize::MAX));
        word.map_err(|wrong| self.refused(wrong))
    }

    /// The load with a crew over the arena it was begun with.
    pub(crate) fn checked_by(mut self, crew: Option<LeafCrew>) -> Self {
        self.crew = crew;
        self
    }

    /// Whether a refusal has made this load unusable.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn poisoned(&self) -> bool {
        self.poisoned
    }

    /// Whether the arena was released (a poisoned load holds none).
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn arena_released(&self) -> bool {
        matches!(self.arena, ArenaState::Released)
    }

    /// **Poisons the load and releases its arena now**, not when the host aborts: the bytes a
    /// refused write placed go with it.
    fn poison(&mut self) {
        self.poisoned = true;
        self.crew = None;
        self.arena = ArenaState::Released;
    }

    /// The arena, once placed (tests only).
    #[cfg(test)]
    pub(crate) const fn placed(&self) -> Option<&StreamArena<A>> {
        match &self.arena {
            ArenaState::Ready(arena) => Some(arena),
            _ => None,
        }
    }

    /// The snapshot the load was begun with.
    pub(crate) const fn snapshot(&self) -> &ModelSnapshotRepr {
        &self.snapshot
    }

    /// The manifest the load was begun with.
    pub(crate) const fn manifest(&self) -> &ExecutionManifest {
        &self.manifest
    }

    /// The arena's length.
    pub(crate) const fn arena_bytes(&self) -> u64 {
        self.arena_bytes
    }

    /// The bytes the arena placed whole holds now: what setting its tiers gives back.
    pub(crate) fn placed_bytes(&self) -> u64 {
        match &self.arena {
            ArenaState::Ready(arena) if arena.stream().is_none() => self.arena_bytes,
            _ => 0,
        }
    }

    /// The weights span's arena offset and length.
    pub(crate) fn weights_span(&self) -> AppleResult<(u64, u64)> {
        self.span(WEIGHTS_SPAN)
    }

    /// Whether the load is a routed-stream one, whose arena is the Metal Stream program's own.
    pub(crate) const fn is_program(&self) -> bool {
        matches!(
            self.arena,
            ArenaState::Unreserved | ArenaState::Planned(_) | ArenaState::Program(_)
        )
    }

    /// **The bytes a routed-stream load reserves before this weights write**, `None` where nothing is due (any other
    /// load, or the buffer already placed). At the first weights write the metadata, written before any weights, is
    /// decoded and the image planned for the program (`crate::stream_program::stream_program_plan`); the caller
    /// reserves that many bytes and places them ([`Self::place_program`]) before the write. A refusal poisons the load.
    ///
    /// # Errors
    ///
    /// The metadata's or the plan's refusal, by name; [`AppleRefusal::ModelLoadPoisoned`] on a poisoned load.
    pub(crate) fn program_due(&mut self) -> AppleResult<Option<u64>> {
        if self.poisoned {
            return Err(AppleRefusal::ModelLoadPoisoned);
        }
        let planned = match &self.arena {
            ArenaState::Unreserved => self.decode_metadata().and_then(|metadata| {
                crate::stream_program::stream_program_plan(&metadata)
                    .map(|program| Box::new((program, metadata)))
            }),
            ArenaState::Planned(planned) => return planned.0.weights_bytes().map(Some),
            _ => return Ok(None),
        };
        let outcome = planned.and_then(|planned| {
            // **the bf16 road and the seats' `f32` recurrent state, decided once the metadata is read** (ADR-0050
            // amendment of 2026-12-13): before anything is cut or priced, by the one rule the engine's passes read; a
            // required road the metadata does not run is refused by name
            if let Some(precision) = self.precision.as_mut() {
                precision
                    .decide_stream_road(planned.0.bf16_road_serves())
                    .map_err(AppleRefusal::PrecisionRefused)?;
            }
            let bytes = planned.0.weights_bytes()?;
            self.arena = ArenaState::Planned(planned);
            Ok(bytes)
        });
        if outcome.is_err() {
            self.poison();
        }
        outcome.map(Some)
    }

    /// **Places the routed-stream program's buffer** the caller reserved for [`Self::program_due`]'s bytes: every later
    /// verified weights write lands into it. A refusal poisons the load (the buffer is dropped with it).
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::ModelManifest`] where no plan waits for a buffer or the buffer is shorter than it.
    pub(crate) fn place_program(&mut self, arena: A) -> AppleResult<()> {
        if self.poisoned {
            return Err(AppleRefusal::ModelLoadPoisoned);
        }
        let outcome = match std::mem::replace(&mut self.arena, ArenaState::Released) {
            ArenaState::Planned(planned) => {
                let (program, metadata) = *planned;
                crate::stream_program::StreamWeights::new(&program, &metadata, arena)
                    .map(|weights| ArenaState::Program(Box::new(weights)))
            }
            other => {
                self.arena = other;
                return Err(AppleRefusal::ModelManifest(
                    "no routed-stream plan waits for its arena".to_owned(),
                ));
            }
        };
        match outcome {
            Ok(state) => {
                self.arena = state;
                Ok(())
            }
            Err(refusal) => {
                self.poison();
                Err(refusal)
            }
        }
    }

    /// **Places the arena the host's disk tier decided** (ADR-0040): before the first write and only
    /// once — whatever was placed whole before is released with it. Refused after a write, on a
    /// poisoned load, or a second time.
    pub(crate) fn set_tiers(&mut self, arena: StreamArena<A>) -> AppleResult<()> {
        if self.poisoned {
            return Err(AppleRefusal::ModelLoadPoisoned);
        }
        if self.is_program() {
            return Err(AppleRefusal::StreamedEngine(
                crate::stream_program::STREAMED_STREAM_PROGRAM,
            ));
        }
        if self.written {
            return Err(AppleRefusal::WeightTiers(
                "the tiers are set before the first write, and a chunk was already written"
                    .to_owned(),
            ));
        }
        if matches!(&self.arena, ArenaState::Ready(placed) if placed.stream().is_some()) {
            return Err(AppleRefusal::WeightTiers(
                "the tiers of this load were already set".to_owned(),
            ));
        }
        self.arena = ArenaState::Ready(arena);
        Ok(())
    }

    /// **Sets the load's compute-precision plan** (ADR-0050): before the first write, once.
    pub(crate) fn set_precision(
        &mut self,
        precision: crate::precision::LoadPrecision,
    ) -> AppleResult<()> {
        if self.poisoned {
            return Err(AppleRefusal::ModelLoadPoisoned);
        }
        if self.written {
            return Err(AppleRefusal::PrecisionRefused(
                "the load's weights were already placed: a plan is set before the first write"
                    .to_owned(),
            ));
        }
        if self.precision.is_some() {
            return Err(AppleRefusal::PrecisionRefused(
                "the load's plan was already set".to_owned(),
            ));
        }
        self.precision = Some(precision);
        Ok(())
    }

    /// **Whether the load still takes a disk directory** (group 46): before the first write, once, group 19's rule.
    pub(crate) fn admits_disk_directory(&self) -> AppleResult<()> {
        if self.poisoned {
            return Err(AppleRefusal::ModelLoadPoisoned);
        }
        if self.written {
            return Err(AppleRefusal::DiskDirectory(
                "the directory is set before the first write, and a chunk was already written"
                    .to_owned(),
            ));
        }
        if self.disk_directory.is_some() {
            return Err(AppleRefusal::DiskDirectory(
                "the directory of this load was already set".to_owned(),
            ));
        }
        Ok(())
    }

    /// **Sets the directory the load's own unnamed disk files are made in** (group 46), under
    /// [`Self::admits_disk_directory`]'s rule. The caller has already made and dropped an unnamed file there.
    pub(crate) fn set_disk_directory(&mut self, directory: std::path::PathBuf) -> AppleResult<()> {
        self.admits_disk_directory()?;
        self.disk_directory = Some(directory);
        Ok(())
    }

    /// The directory the load's own unnamed disk files are made in, where the host set one.
    #[cfg(test)]
    pub(crate) fn disk_directory(&self) -> Option<&std::path::Path> {
        self.disk_directory.as_deref()
    }

    /// The plan the load chose, or the native one.
    pub(crate) fn precision(&self) -> crate::precision::LoadPrecision {
        self.precision.clone().unwrap_or_default()
    }

    /// **Gives back an arena placed whole**, before the first write, so the tiered parts can be
    /// placed in its memory; the load holds none until [`Self::set_tiers`].
    pub(crate) fn set_tiers_pending(&mut self) -> AppleResult<()> {
        if self.poisoned {
            return Err(AppleRefusal::ModelLoadPoisoned);
        }
        if self.is_program() {
            return Err(AppleRefusal::StreamedEngine(
                crate::stream_program::STREAMED_STREAM_PROGRAM,
            ));
        }
        if self.written {
            return Err(AppleRefusal::WeightTiers(
                "the tiers are set before the first write, and a chunk was already written"
                    .to_owned(),
            ));
        }
        if matches!(&self.arena, ArenaState::Ready(placed) if placed.stream().is_some()) {
            return Err(AppleRefusal::WeightTiers(
                "the tiers of this load were already set".to_owned(),
            ));
        }
        self.arena = ArenaState::Pending;
        Ok(())
    }

    /// **Marks the load failed**: a disk tier that could not be placed after the arena placed whole
    /// was given back leaves the load no arena, so it is poisoned rather than left waiting for one
    /// (TF-P02-077 Q9 review L-4).
    pub(crate) fn fail(&mut self) {
        self.poison();
    }

    /// The arena, once placed.
    fn placed_mut(&mut self) -> AppleResult<&mut StreamArena<A>> {
        match &mut self.arena {
            ArenaState::Ready(arena) => Ok(arena),
            ArenaState::Pending => Err(AppleRefusal::WeightTiers(
                "this model is past what the device's memory holds whole, and no disk tier was \
                 set before its first write"
                    .to_owned(),
            )),
            ArenaState::Unreserved | ArenaState::Planned(_) | ArenaState::Program(_) => {
                Err(AppleRefusal::ModelManifest(
                    "a routed-stream load's bytes land through the Metal Stream program, never at the \
                     manifest's arena offsets"
                        .to_owned(),
                ))
            }
            ArenaState::Released => Err(AppleRefusal::ModelLoadPoisoned),
        }
    }

    /// The absolute arena offset of a span, and its length.
    fn span(&self, ordinal: u32) -> AppleResult<(u64, u64)> {
        self.manifest
            .spans
            .iter()
            .find(|span| span.ordinal == ordinal)
            .map(|span| (span.arena_offset, span.length))
            .ok_or_else(|| {
                AppleRefusal::ModelManifest(format!("the manifest declares no span {ordinal}"))
            })
    }

    /// Places one chunk of one component. Every refusal poisons the load.
    pub(crate) fn write_chunk(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: ContentHashRepr,
    ) -> AppleResult<()> {
        if self.poisoned {
            return Err(AppleRefusal::ModelLoadPoisoned);
        }
        self.written = true;
        let outcome = if bytes.is_empty() {
            Err(AppleRefusal::ModelManifest(
                "an empty model chunk".to_owned(),
            ))
        } else if component == COMPONENT_WEIGHTS {
            self.write_weights(offset, bytes, hash)
        } else {
            self.write_flat(component, offset, bytes, hash)
        };
        if outcome.is_err() {
            self.poison();
        }
        outcome
    }

    /// A metadata or constants write: its flat digest checked, then staged or placed.
    fn write_flat(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: ContentHashRepr,
    ) -> AppleResult<()> {
        let digest =
            chunk_hash(bytes).map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
        if hash_repr(&digest)? != hash {
            return Err(AppleRefusal::ArtifactHashMismatch);
        }
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| AppleRefusal::ModelManifest("a chunk ends past u64".to_owned()))?;
        match component {
            COMPONENT_METADATA => {
                if end > MAX_RESIDENT_PROFILE_METADATA_BYTES as u64 {
                    return Err(AppleRefusal::ModelManifest(format!(
                        "metadata past its {MAX_RESIDENT_PROFILE_METADATA_BYTES}-byte ceiling"
                    )));
                }
                let (start, end_index) = (offset as usize, end as usize);
                if self.metadata.len() < end_index {
                    self.metadata.resize(end_index, 0);
                }
                self.metadata[start..end_index].copy_from_slice(bytes);
                self.metadata_written.add(offset, end);
                Ok(())
            }
            COMPONENT_CONSTANTS => {
                let (base, length) = self.span(CONSTANTS_SPAN)?;
                if end > length {
                    return Err(AppleRefusal::ModelManifest(format!(
                        "a constants write ends at {end}, past the span's {length} bytes"
                    )));
                }
                // a routed-stream manifest's constants span holds no tensor (`stream_manifest`): its bytes are checked
                // and counted, and never placed into the program's arena, whose layout is not the manifest's
                if !self.is_program() {
                    self.place(base + offset, bytes)?;
                }
                self.constants_written.add(offset, end);
                Ok(())
            }
            other => Err(AppleRefusal::ModelManifest(format!(
                "model chunk component {other} is not one of ADR-0012's three"
            ))),
        }
    }

    /// Copies `bytes` into the arena at the absolute `at`: a buffer, or the spill file for a write
    /// inside a streamed run (`crate::tiers`).
    fn place(&mut self, at: u64, bytes: &[u8]) -> AppleResult<()> {
        if at
            .checked_add(bytes.len() as u64)
            .is_none_or(|end| end > self.arena_bytes)
        {
            return Err(AppleRefusal::OutOfRange);
        }
        if let Some(crew) = &self.crew {
            let at = usize::try_from(at).map_err(|_| AppleRefusal::OutOfRange)?;
            let mut place = |to: &mut [u8]| place_bytes(to, bytes);
            return if crew.memory.fill(at, bytes.len(), &mut place) {
                Ok(())
            } else {
                Err(AppleRefusal::OutOfRange)
            };
        }
        self.placed_mut()?.write(at, bytes).map_err(|error| {
            // a write across two parts is the caller's range; a refusal of the spill file the disk
            // tier's, its text kept
            if error.kind() == std::io::ErrorKind::InvalidInput
                && error
                    .get_ref()
                    .is_none_or(|inner| !inner.is::<tenta_spill::StreamingRefused>())
            {
                AppleRefusal::OutOfRange
            } else {
                AppleRefusal::WeightTiers(error.to_string())
            }
        })
    }

    /// The weights tensor a write of `length` bytes at `offset` belongs to, and its first leaf. The
    /// write starts on a leaf of one tensor and ends on a leaf boundary or at the tensor's end.
    fn locate(&self, offset: u64, length: u64) -> AppleResult<(usize, usize)> {
        let position = self.starts.partition_point(|(start, _)| *start <= offset);
        let index = position
            .checked_sub(1)
            .and_then(|at| self.starts.get(at))
            .map(|(_, index)| *index)
            .filter(|index| {
                self.manifest.tensors.get(*index).is_some_and(|tensor| {
                    tensor
                        .offset
                        .checked_add(tensor.length)
                        .is_some_and(|end| offset < end)
                })
            })
            .ok_or_else(|| {
                AppleRefusal::ModelManifest(format!(
                    "a weights write at {offset} lies in no tensor of the manifest"
                ))
            })?;
        let tensor = &self.manifest.tensors[index];
        let relative = offset - tensor.offset;
        let first = usize::try_from(relative / TREE_CHUNK_BYTES).unwrap_or(usize::MAX);
        let off_grid = AppleRefusal::ModelChunkMismatch {
            tensor: tensor.name.clone(),
            leaf: first as u64,
        };
        let Some(end) = relative.checked_add(length) else {
            return Err(off_grid);
        };
        if !relative.is_multiple_of(TREE_CHUNK_BYTES)
            || end > tensor.length
            || (end % TREE_CHUNK_BYTES != 0 && end != tensor.length)
        {
            return Err(off_grid);
        }
        Ok((index, first))
    }

    /// One weights write: located on the leaf grid before a byte is placed, its leaves hashed
    /// while the calling thread places the bytes, and every leaf compared before the call answers.
    /// Placing before the comparison is safe because nothing reads the arena before the seal, the
    /// seal refuses an unverified leaf, and a refusal here poisons the load and drops the arena.
    fn write_weights(
        &mut self,
        offset: u64,
        bytes: &[u8],
        hash: ContentHashRepr,
    ) -> AppleResult<()> {
        let (index, first) = self.locate(offset, bytes.len() as u64)?;
        let (base, _) = self.span(WEIGHTS_SPAN)?;
        let threads = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .min(LEAF_HASH_THREADS);
        // **a routed-stream write lands only once verified**: its re-laid destinations go straight into the program's
        // arena, so it is hashed and compared first and landed after (below)
        let program = self.is_program();
        if program && !matches!(self.arena, ArenaState::Program(_)) {
            return Err(AppleRefusal::ModelManifest(
                "a routed-stream load's arena is reserved before its first weights write, and none was".to_owned(),
            ));
        }
        let ordered = self.takes_an_order(index, first)?;
        if self.crew.is_some() {
            return self.write_behind(index, first, offset, bytes, hash, ordered);
        }
        if ordered {
            return Err(AppleRefusal::NotComputed(format!(
                "NemoChonk Nano on the Apple GPU: {} takes its order in an arena on the device whose leaves are checked on threads \
                 of their own, and there is none",
                self.manifest.tensors[index].name
            )));
        }
        let (leaves, placed) = std::thread::scope(|scope| {
            let hashing = scope.spawn(|| chunk_leaves_parallel(bytes, threads));
            let placed = if program {
                Ok(())
            } else {
                self.place(base + offset, bytes)
            };
            (hashing.join(), placed)
        });
        let leaves = leaves.map_err(|_| {
            AppleRefusal::ModelManifest("a weights hash worker panicked".to_owned())
        })?;
        placed?;
        self.compare(index, first, bytes.len(), &leaves, hash)?;
        if let ArenaState::Program(weights) = &mut self.arena {
            weights.land(offset, bytes)?;
        }
        if let Some(flags) = self
            .verified
            .get_mut(index)
            .and_then(|flags| flags.get_mut(first..first + leaves.len()))
        {
            flags.fill(true);
        }
        Ok(())
    }

    /// Compares the leaves of a write of `length` bytes at leaf `first` of tensor `index` with the host's word over it and with the
    /// manifest's.
    fn compare(
        &self,
        index: usize,
        first: usize,
        length: usize,
        leaves: &[ChunkDigest],
        hash: ContentHashRepr,
    ) -> AppleResult<()> {
        let node = write_tree_hash(length as u64, leaves)
            .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
        if hash_repr(&node)? != hash {
            return Err(AppleRefusal::ArtifactHashMismatch);
        }
        let tensor = &self.manifest.tensors[index];
        match (0..leaves.len()).find(|at| tensor.chunks.get(first + at) != leaves.get(*at)) {
            Some(at) => Err(AppleRefusal::ModelChunkMismatch {
                tensor: tensor.name.clone(),
                leaf: (first + at) as u64,
            }),
            None => Ok(()),
        }
    }

    /// The refusal of a crew's word.
    fn refused(&self, wrong: Wrong) -> AppleRefusal {
        match wrong {
            Wrong::Leaf { tensor, leaf } => AppleRefusal::ModelChunkMismatch {
                tensor: self
                    .manifest
                    .tensors
                    .get(tensor)
                    .map_or_else(String::new, |tensor| tensor.name.clone()),
                leaf: leaf as u64,
            },
            Wrong::Broken => {
                AppleRefusal::ModelManifest("a weights hash worker panicked".to_owned())
            }
        }
    }

    /// **A weights write whose leaves are checked behind it** (`crate::load_check`): the host's word over it is compared with
    /// the manifest's leaves, a leaf that was written before refuses, and the bytes are placed, in the tensor's own order where
    /// it has one, and handed to the crew. It waits only while more than [`MOST_BEHIND`] bytes would lie unchecked.
    fn write_behind(
        &mut self,
        index: usize,
        first: usize,
        offset: u64,
        bytes: &[u8],
        hash: ContentHashRepr,
        ordered: bool,
    ) -> AppleResult<()> {
        let leaf_bytes = TREE_CHUNK_BYTES as usize;
        let count = bytes.len().div_ceil(leaf_bytes);
        let (base, _) = self.span(WEIGHTS_SPAN)?;
        if let Some(crew) = &self.crew {
            crew.room(MOST_BEHIND.saturating_sub(bytes.len()))
                .map_err(|wrong| self.refused(wrong))?;
        }
        let tensor = &self.manifest.tensors[index];
        let leaves = tensor
            .chunks
            .get(first..first + count)
            .ok_or(AppleRefusal::OutOfRange)?;
        let node = write_tree_hash(bytes.len() as u64, leaves)
            .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
        if hash_repr(&node)? != hash {
            // one of the two words is not the bytes': they say which
            self.compare(index, first, bytes.len(), &chunk_leaves(bytes), hash)?;
            return Err(AppleRefusal::ArtifactHashMismatch);
        }
        let written = self
            .verified
            .get_mut(index)
            .and_then(|flags| flags.get_mut(first..first + count))
            .ok_or(AppleRefusal::OutOfRange)?;
        if let Some(at) = written.iter().position(|written| *written) {
            return Err(AppleRefusal::ModelManifest(format!(
                "weights leaf {} of tensor {} was written twice",
                first + at,
                tensor.name
            )));
        }
        written.fill(true);
        if !ordered {
            self.place(base + offset, bytes)?;
        }
        let (Some(crew), start) = (&self.crew, in_arena(base, offset)) else {
            return Err(AppleRefusal::ModelLoadPoisoned);
        };
        let tensor = &self.manifest.tensors[index];
        let leaf_of = |leaf: usize, at: usize, length: usize, bands| {
            Some(Leaf {
                place: tensor.offset + leaf as u64 * TREE_CHUNK_BYTES,
                tensor: index,
                leaf,
                digest: *tensor.chunks.get(leaf)?,
                at,
                length,
                bands,
            })
        };
        let Some(laying) = self.laying.get_mut(&index).filter(|_| ordered) else {
            crew.check(bytes.chunks(leaf_bytes).enumerate().filter_map(|(i, own)| {
                leaf_of(first + i, start + i * leaf_bytes, own.len(), None)
            }));
            return Ok(());
        };
        let start = in_arena(base, tensor.offset);
        let laid = laying.take(bytes, |at, length, write| {
            crew.memory.fill(start + at, length, write)
        });
        if !laid {
            return Err(AppleRefusal::OutOfRange);
        }
        crew.check(
            std::iter::from_fn(|| laying.next_leaf(leaf_bytes)).filter_map(|own| {
                let bands = Some((own.bands, own.first, own.own));
                leaf_of(own.leaf, start + own.at, own.length, bands)
            }),
        );
        Ok(())
    }

    /// **Whether tensor `index` takes an order of its own while it is written** (`crate::nano_order`), asked before a write at
    /// its leaf `first`: such a tensor's writes come one behind another, as `write_model_chunk` says.
    fn takes_an_order(&mut self, index: usize, first: usize) -> AppleResult<bool> {
        if self.profile.is_none() || self.manifest.schedule_class != NANO_SCHEDULE_CLASS {
            return Ok(false);
        }
        let tensor = &self.manifest.tensors[index];
        let laying = match self.laying.entry(index) {
            std::collections::btree_map::Entry::Occupied(own) => own.into_mut(),
            std::collections::btree_map::Entry::Vacant(room) => {
                let geometry = tensor
                    .nano_row_geometry()
                    .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
                match crate::nano_order::Laying::of(&tensor.name, geometry)? {
                    Some(own) => room.insert(own),
                    None => return Ok(false),
                }
            }
        };
        let taken = laying.taken() as u64;
        if taken != first as u64 * TREE_CHUNK_BYTES {
            return Err(AppleRefusal::ModelManifest(format!(
                "a write at leaf {first} of tensor {}, whose writes stand at byte {taken}",
                tensor.name
            )));
        }
        Ok(true)
    }

    /// The metadata, decoded against the manifest and the load's own snapshot.
    fn decode_metadata(&self) -> AppleResult<ResidentMetadata> {
        if self.metadata.is_empty() || !self.metadata_written.covers(0, self.metadata.len() as u64)
        {
            return Err(AppleRefusal::ModelManifest(format!(
                "the resident metadata is not complete: {} bytes were staged and the written \
                 extents do not cover them",
                self.metadata.len()
            )));
        }
        let to_hash = |value: &ContentHashRepr| {
            value
                .to_hash()
                .map_err(|_| AppleRefusal::ArtifactHashMismatch)
        };
        let admitted_source = AdmittedSourceDescriptor {
            identity: to_hash(&self.snapshot.source_artifact_hash)?,
            length: self.snapshot.source_artifact_length,
        };
        let expected_snapshot = to_hash(&self.snapshot.snapshot_hash)?;
        let expected_binding_schema = BindingSchemaExpectation {
            id: self.manifest.binding_schema_id.clone(),
            version: self.manifest.binding_schema_version,
            hash: self.manifest.binding_schema_hash.clone(),
        };
        let metadata = ResidentMetadata::decode(
            &self.metadata,
            &ResidentMetadataContext {
                profile: self.profile.ok_or_else(|| {
                    AppleRefusal::NotComputed("a drafter image has no resident profile".to_owned())
                })?,
                manifest: Some(&self.manifest),
                admitted_source: &admitted_source,
                expected_model_snapshot: &expected_snapshot,
                expected_binding_schema: &expected_binding_schema,
            },
        )
        .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
        // the resident metadata states no suppressed tokens (ABI 85): they are the load snapshot's alone
        let mut decoded = crate::placement::shape_repr(&metadata.shape);
        decoded.suppressed = self.snapshot.shape.suppressed;
        if decoded != self.snapshot.shape {
            return Err(AppleRefusal::ModelManifest(
                "the decoded resident metadata shape differs from the load snapshot".to_owned(),
            ));
        }
        // a routed-stream image's sources are the file's tensors as stored: the Metal Stream program holds each plane it
        // lays out to a product at its plan (`crate::stream_program::stream_program_plan`), not the stored encodings here
        if !validates_its_own_planes(metadata.schedule_class)
            && let Some(source) = metadata.sources.iter().find(|source| {
                !kernel_for_profile(
                    self.profile.map_or("", |p| p.name),
                    source.destination_encoding,
                )
            })
        {
            return Err(AppleRefusal::NotComputed(format!(
                "source {} names destination encoding {}",
                source.name, source.destination_encoding
            )));
        }
        Ok(metadata)
    }

    /// Every constants tensor written and equal to the manifest's leaves, read back from the arena.
    fn check_constants(&self, arena: &StreamArena<A>) -> AppleResult<()> {
        let constants = self
            .manifest
            .tensors
            .iter()
            .filter(|tensor| tensor.span == CONSTANTS_SPAN);
        for tensor in constants {
            let end = tensor.offset.checked_add(tensor.length).ok_or_else(|| {
                AppleRefusal::ModelManifest(format!(
                    "constants tensor {} ends past u64",
                    tensor.name
                ))
            })?;
            if !self.constants_written.covers(tensor.offset, end) {
                return Err(AppleRefusal::ModelManifest(format!(
                    "constants tensor {} was never written over [{}, {end})",
                    tensor.name, tensor.offset
                )));
            }
            let (base, _) = self.span(CONSTANTS_SPAN)?;
            let bytes = arena
                .bytes(base + tensor.offset, tensor.length)
                .ok_or(AppleRefusal::OutOfRange)?;
            let leaves = chunk_leaves(bytes);
            if let Some(leaf) = (0..tensor.chunks.len().max(leaves.len()))
                .find(|leaf| leaves.get(*leaf) != tensor.chunks.get(*leaf))
            {
                return Err(AppleRefusal::ModelChunkMismatch {
                    tensor: tensor.name.clone(),
                    leaf: leaf as u64,
                });
            }
        }
        Ok(())
    }

    /// **Finishes the load**: every weights leaf verified, every constants tensor written and equal
    /// to its leaves, the metadata decoded against the manifest. The first point at which anything
    /// may read the arena.
    pub(crate) fn seal(mut self) -> AppleResult<SealedModel<A>> {
        if self.poisoned {
            return Err(AppleRefusal::ModelLoadPoisoned);
        }
        if let Some((tensor, leaf)) =
            self.verified
                .iter()
                .enumerate()
                .find_map(|(index, leaves)| {
                    let leaf = leaves.iter().position(|verified| !verified)?;
                    Some((self.manifest.tensors.get(index)?.name.clone(), leaf))
                })
        {
            return Err(AppleRefusal::ModelManifest(format!(
                "weights leaf {leaf} of tensor {tensor} was never written"
            )));
        }
        if let Some(crew) = self.crew.take() {
            let checked = crew.finish().map_err(|wrong| self.refused(wrong))?;
            let due = self.verified.iter().map(Vec::len).sum::<usize>();
            if checked != due {
                return Err(AppleRefusal::ModelManifest(format!(
                    "{checked} of {due} weights leaves were checked"
                )));
            }
        }
        let metadata = self.decode_metadata()?;
        if self.is_program() {
            return self.seal_program(metadata);
        }
        let weights_span = self.span(WEIGHTS_SPAN)?;
        let constants_span = self.span(CONSTANTS_SPAN)?;
        let ArenaState::Ready(arena) = &self.arena else {
            return Err(AppleRefusal::ModelLoadPoisoned);
        };
        self.check_constants(arena)?;
        if let Some(index) = self
            .laying
            .iter()
            .find_map(|(index, own)| (!own.is_whole()).then_some(*index))
        {
            return Err(AppleRefusal::ModelManifest(format!(
                "tensor {} was not written whole",
                self.manifest.tensors[index].name
            )));
        }
        // A Nano source occupies one manifest tensor in source order. Keep
        // only its checked storage geometry when the manifest is released.
        let mut nano_geometry = Vec::new();
        if metadata.schedule_class == NANO_SCHEDULE_CLASS {
            if metadata.sources.len() != self.manifest.tensors.len() {
                return Err(AppleRefusal::ModelManifest("Nano tensor count".into()));
            }
            for (source, tensor) in metadata.sources.iter().zip(&self.manifest.tensors) {
                if source.name != tensor.name
                    || source.source_dimensions != tensor.dimensions
                    || source.destination_span != tensor.span
                    || source.destination_offset != tensor.offset
                    || source.destination_length != tensor.length
                    || source.destination_encoding != tensor.encoding
                {
                    return Err(AppleRefusal::ModelManifest(format!(
                        "Nano tensor binding for {}",
                        source.name
                    )));
                }
                nano_geometry.push(
                    tensor
                        .nano_row_geometry()
                        .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?,
                );
            }
        }
        let Self {
            device,
            security,
            arena,
            precision,
            disk_directory,
            snapshot,
            ..
        } = self;
        let suppressed = snapshot.shape.suppressed.ids().to_vec();
        let ArenaState::Ready(arena) = arena else {
            return Err(AppleRefusal::ModelLoadPoisoned);
        };
        Ok(SealedModel {
            nano_geometry,
            device,
            security,
            arena,
            metadata,
            weights_span,
            constants_span,
            precision: precision.unwrap_or_default(),
            disk_directory,
            suppressed,
        })
    }
}

impl<A: tenta_pool_runtime::weights::ArenaBuffer> ModelLoad<A> {
    /// **Seals a routed-stream load** (every weights leaf verified, its metadata decoded): every destination landed, the
    /// manifest's constants span holding no tensor (its bytes were never placed). The sealed arena is the program's
    /// buffer: its **weights span** `(0, the plan's arena)` and its **constants span** the vector arena after it, the
    /// `f32` values the program's kernels read.
    fn seal_program(self, metadata: ResidentMetadata) -> AppleResult<SealedModel<A>> {
        if let Some(tensor) = self
            .manifest
            .tensors
            .iter()
            .find(|tensor| tensor.span == CONSTANTS_SPAN)
        {
            return Err(AppleRefusal::ModelManifest(format!(
                "a routed-stream manifest holds its tensors in its weights span, and {} lies in its constants span",
                tensor.name
            )));
        }
        let Self {
            device,
            security,
            arena,
            precision,
            disk_directory,
            snapshot,
            ..
        } = self;
        let suppressed = snapshot.shape.suppressed.ids().to_vec();
        let ArenaState::Program(weights) = arena else {
            return Err(AppleRefusal::ModelManifest(
                "a routed-stream load sealed before its arena was reserved".to_owned(),
            ));
        };
        let (weights_span, constants_span) = weights.spans();
        let arena = weights.into_arena()?;
        Ok(SealedModel {
            nano_geometry: Vec::new(),
            device,
            security,
            arena: StreamArena::whole(arena),
            metadata,
            weights_span,
            constants_span,
            precision: precision.unwrap_or_default(),
            disk_directory,
            suppressed,
        })
    }

    /// **Finishes the load whatever it is**: a resident model is sealed as [`Self::seal`] seals it;
    /// a drafter image has every weights leaf verified and its shape decoded from the metadata
    /// section, and its arena is kept as it is.
    pub(crate) fn seal_any(self) -> AppleResult<Sealed<A>> {
        if self.profile.is_some() {
            return self.seal().map(Sealed::Model);
        }
        if self.poisoned {
            return Err(AppleRefusal::ModelLoadPoisoned);
        }
        if let Some((tensor, leaf)) =
            self.verified
                .iter()
                .enumerate()
                .find_map(|(index, leaves)| {
                    let leaf = leaves.iter().position(|verified| !verified)?;
                    Some((self.manifest.tensors.get(index)?.name.clone(), leaf))
                })
        {
            return Err(AppleRefusal::ModelManifest(format!(
                "weights leaf {leaf} of tensor {tensor} was never written"
            )));
        }
        if self.metadata.is_empty() || !self.metadata_written.covers(0, self.metadata.len() as u64)
        {
            return Err(AppleRefusal::ModelManifest(
                "the drafter's shape metadata is not complete".to_owned(),
            ));
        }
        let shape = if self.manifest.profile.name == tenta_execution_artifact::DFLASH_PROFILE_NAME {
            let (shape, projections) =
                tenta_execution_artifact::decode_dflash_image_shape(&self.metadata)
                    .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
            if tenta_execution_artifact::dflash_image_profile_version(&shape, projections)
                != self.manifest.profile.version
            {
                return Err(AppleRefusal::ModelManifest(
                    "the drafter's profile version is not the one its shape loads under".to_owned(),
                ));
            }
            DrafterShape::DFlash(shape, projections)
        } else if tenta_execution_artifact::is_dspine_profile(
            &self.manifest.profile.name,
            self.manifest.profile.version,
        ) {
            DrafterShape::DSpine(
                tenta_execution_artifact::decode_dspine_shape(&self.metadata)
                    .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?,
            )
        } else if self.manifest.profile.name == tenta_execution_artifact::NanoMixer::NAME {
            let source = self
                .snapshot
                .source_artifact_hash
                .to_hash()
                .map_err(|_| AppleRefusal::ArtifactHashMismatch)?;
            DrafterShape::NanoMixer(
                tenta_execution_artifact::NanoMixer::seal(&source, &self.metadata, &self.manifest)
                    .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?,
            )
        } else if self.manifest.profile.name == tenta_execution_artifact::NANO_MTP_PROFILE_NAME
            && self.manifest.profile.version
                == tenta_execution_artifact::NANO_RELEASE_MTP_PROFILE_VERSION
        {
            let source = self
                .snapshot
                .source_artifact_hash
                .to_hash()
                .map_err(|_| AppleRefusal::ArtifactHashMismatch)?;
            DrafterShape::NanoMtp(
                tenta_execution_artifact::NanoMtpHead::decode_release(
                    &self.metadata,
                    *source.digest(),
                )
                .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?,
            )
        } else if tenta_execution_artifact::is_nano_mtp_profile(
            &self.manifest.profile.name,
            self.manifest.profile.version,
        ) {
            DrafterShape::NanoMtp(
                tenta_execution_artifact::NanoMtpHead::decode(&self.metadata)
                    .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?,
            )
        } else {
            DrafterShape::Mtp(
                tenta_execution_artifact::decode_mtp_shape(&self.metadata)
                    .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?,
            )
        };
        let image = self.span(WEIGHTS_SPAN)?;
        let Self {
            security, arena, ..
        } = self;
        let ArenaState::Ready(arena) = arena else {
            return Err(AppleRefusal::ModelLoadPoisoned);
        };
        Ok(Sealed::Drafter(SealedDrafter {
            security,
            arena: std::sync::Arc::new(arena),
            shape,
            image,
        }))
    }
}
