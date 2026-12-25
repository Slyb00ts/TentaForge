// =============================================================================
// File: model_load.rs
// Description: The model artifact load protocol (ABI group 13) on the NVIDIA engine: the one
//              resident profile it computes (`amd-qwen38-mxfp4`), the manifest it admits, and one
//              load from its first chunk to a sealed arena, written as values over any arena.
// Example: let admitted = model_load::admit_manifest(&bytes, hash, &snapshot)?;
// =============================================================================

//! **One profile.** The engine (`crate::engine`) is the Qwen 3.8 hybrid with MXFP4 W4A4 matrices
//! and a BF16 embedding and head, so the only resident profile this backend admits is
//! `amd-qwen38-mxfp4` (schedule class 1, the mixed recurrence-and-attention model): resident MXFP4
//! steps (registry code 95), resident BF16 steps (registry code 71) and F32 constants (fixed code
//! 0). The capability row is read off that profile's own fixed body, so a bit is set exactly where
//! a destination of the profile is stored — the same derivation as the Apple backend's.
//!
//! **One arena, charged before the first byte** (ADR-0016). A manifest declares every span with
//! its absolute arena offset, so the arena is one buffer as long as the furthest span reaches. The
//! caller allocates it before `begin` ([`NvidiaArena`]: a device buffer in production, a `Vec<u8>`
//! in tests); weights and constants are written straight into it at `span offset + chunk offset`.
//!
//! **Verified before it is placed** (ADR-0035). A weights write must start on a leaf of one tensor
//! and end on a leaf boundary or at the tensor's end; its leaves are hashed, compared with the
//! write's own `tentaforge-model-chunk`/2 node and with the manifest's leaves for its range, and
//! only then placed. A metadata or constants write carries the flat `tentaforge-model-chunk`/1
//! digest of its own bytes, checked before it is placed; the constants tensors are compared with
//! the manifest leaf by leaf at seal, read back out of the arena. Any refusal of a write
//! **poisons** the load and releases the arena at once.

// The executor's group 13 words call this module in the next slice; until then only the tests do,
// and some of what the executor will read (the load's handles, the sealed profile) none yet.
#![allow(dead_code)]

use crate::engine::EngineShape;
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::placement::engine_shape;
use std::collections::BTreeMap;
use tenta_core_types::ModelShape;
use tenta_core_types::encoding_code::{
    BF16_RESIDENT, MLX_AFFINE_RESIDENT, MXFP4_RESIDENT, REGISTRY_ENCODING_BASE,
    REGISTRY_ENCODING_WORDS,
};
use tenta_device::plugin::repr::{
    ContentHashRepr, ModelArtifactLoadCapabilityRepr, ModelShapeRepr, ModelSnapshotRepr,
    ProfileRefRepr, SecurityEnvelope,
};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, COMPONENT_CONSTANTS, COMPONENT_METADATA,
    COMPONENT_WEIGHTS, ExecutionManifest, MAX_RESIDENT_PROFILE_METADATA_BYTES, ResidentMetadata,
    ResidentMetadataContext, ResidentMetadataSource, ResidentProfile, TREE_CHUNK_BYTES, chunk_hash,
    chunk_leaves, chunk_leaves_parallel, leaf_threads, resident_profiles, write_tree_hash,
};

/// The resident profiles the engine runs: the Qwen 3.8 MXFP4 model and the Qwen 3.6 NVFP4 model, both the mixed
/// recurrence-and-attention schedule.
pub(crate) const PROFILE_NAMES: [&str; 18] = [
    "amd-qwen38-mxfp4",
    "amd-qwen36-nvfp4",
    "amd-qwen38-mixed",
    HYBRID_PROFILE_NAME,
    NVIDIA_DENSE_PROFILE_NAME,
    "amd-qwen3-dense",
    "amd-llama-bidirectional",
    "amd-gemma-embedding2",
    NVIDIA_WHISPER_PROFILE,
    NVIDIA_VISION_PROFILE,
    NVIDIA_VOICE_PROFILE,
    NVIDIA_POST_NORM_PROFILE,
    NVIDIA_GEMMA4_PROFILE,
    NVIDIA_STREAM_PROFILE,
    NVIDIA_VOXCPM2_PROFILE,
    NVIDIA_MUSE_GLIMMER_PROFILE,
    NVIDIA_NANO_PROFILE,
    NVIDIA_NANO_TOWER_PROFILE,
];

/// The resident profiles of the whole-input encoders (`crate::encoder`): they have no recurrence, like the dense
/// decoder's, and are answered by the `encode` word.
pub(crate) const ENCODER_PROFILE_NAMES: [&str; 3] = [
    "amd-qwen3-dense",
    "amd-llama-bidirectional",
    "amd-gemma-embedding2",
];

/// **The profiles that list more formats than this backend computes**: the encoders' (every format the family is
/// stored in), Gemma 4's (version 2 adds a safetensors release's `BF16` vectors and MLX affine rows; its program reads
/// the `BF16` vectors and the affine matrices of 4 and 8 bits in groups of 64, and refuses any other affine setting at its
/// cut by name), VoxCPM2's (version 3 adds an MLX int4 release's affine rows, which no product here reads) and Nano's
/// tower's (its products read `Q8_0` matrices alone, any other refused at its cut by tensor and encoding). Their row
/// advertises what this backend computes, and a manifest that stores another is refused at admission.
fn lists_more_than_computed(name: &str) -> bool {
    // (`qwen4-exp` version 3 lists an MLX release's affine codes too, which the Stream engine refuses by tensor)
    ENCODER_PROFILE_NAMES.contains(&name)
        || name == NVIDIA_GEMMA4_PROFILE
        || name == NVIDIA_STREAM_PROFILE
        || name == NVIDIA_VOXCPM2_PROFILE
        || name == NVIDIA_NANO_TOWER_PROFILE
}

/// The resident profile of the Whisper engine (ADR-0016 amendment of 2026-10-27): half-precision planes (destination code 2)
/// and F32 constants, run by the encoder-decoder speech schedule (class 2).
pub(crate) const NVIDIA_WHISPER_PROFILE: &str = "whisper-encoder-decoder";

/// The schedule class of the encoder-decoder speech schedule.
pub(crate) const WHISPER_SCHEDULE_CLASS: u32 = 2;

/// The resident profile of the Qwen3-VL vision tower (ADR-0016 amendment of 2026-11-01, ADR-0065): BF16 row-major matrices
/// (destination code 1) and F32 constants, on the encoder-decoder schedule's class.
pub(crate) const NVIDIA_VISION_PROFILE: &str = "qwen3vl-vision-tower";

/// **Whether `profile` is a vision tower's.** The profile decides, never the shape: a tower's feed-forward may be four
/// times its width, as Whisper's is (the 0.8B's 3,072 beside 768).
pub(crate) fn is_tower(profile: &str) -> bool {
    profile == NVIDIA_VISION_PROFILE || profile == NVIDIA_NANO_TOWER_PROFILE
}

/// The resident profile of NemoChonk Nano's vision tower (ADR-0016 amendment of 2026-12-23): every tensor as its file
/// stores it, on the encoder-decoder schedule's class.
pub(crate) const NVIDIA_NANO_TOWER_PROFILE: &str =
    tenta_execution_artifact::NEMOCHONK_VISION_PROFILE_NAME;

/// The resident profile of the post-norm cross-encoder (ADR-0043 amendment of 2026-12-01, the Polish reranker): `F32`
/// matrices and constants as released, on the text encoders' schedule (class 1), answered by the `encode` word.
pub(crate) const NVIDIA_POST_NORM_PROFILE: &str = tenta_execution_artifact::POST_NORM_PROFILE_NAME;

/// The resident profile of a Piper voice (ADR-0016 amendment of 2026-11-01): F32 constants only (no weights span), run
/// by the voice schedule (class 3) through group 34 (`crate::piper`, `plugin::voice`).
pub(crate) const NVIDIA_VOICE_PROFILE: &str = "piper-vits";

/// The resident profile of Gemma 4's text decoder (ADR-0016 amendment of 2026-12-02, kind 16): `Q4_0` matrices, the `Q6_K`
/// word and per-layer tables and the `F16` per-layer projection as stored, `F32` constants, run as a program of the dense
/// engine (`dense::DenseEngine::from_gemma4`) under the mixed schedule's class 1.
pub(crate) const NVIDIA_GEMMA4_PROFILE: &str = tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME;
/// **Muse Glimmer's text decoder's resident profile** (ADR-0016 amendment of 2026-12-19, kind 18): its `Q4_K` matrices and
/// `F32` vectors kept as stored, run as a program of the dense engine (`dense::DenseEngine::cut_muse_glimmer`, every
/// matrix a one-run plane read by the per-token INT8 product) under the mixed schedule's class 1.
pub(crate) const NVIDIA_MUSE_GLIMMER_PROFILE: &str =
    tenta_execution_artifact::MUSE_GLIMMER_TEXT_PROFILE_NAME;
/// The resident profile of the gated-residual routed family (ADR-0068, kind 14 `qwen4-exp`): version 3 alone in llama.cpp's form, a llama.cpp
/// `qwen4exp` GGUF kept in its file's encodings (`F32`, `BF16`, `F16`, `Q4_K`, `Q8_0`), run by `crate::stream`'s engine
/// under the routed stream's schedule class 5. Version 1 (the converted Flash-Next artifact) is refused by name.
pub(crate) const NVIDIA_STREAM_PROFILE: &str = tenta_execution_artifact::ROUTED_STREAM_PROFILE_NAME;

/// **VoxCPM2's resident profile** (ADR-0016 amendment of 2026-12-18, kind 17): its planes in the weights span at the one
/// placement rule's places (the `F32` vectors and convolutions, the `F16` planes, the Q8 step products and the release's own
/// `Q8_0` blocks), run by `crate::voxcpm2`'s engine under schedule class 6 and spoken through group 51.
pub(crate) const NVIDIA_VOXCPM2_PROFILE: &str = tenta_execution_artifact::VOXCPM2_PROFILE_NAME;

/// **NemoChonk Nano's resident profile**: its matrices as their file stores them, run by the engine of `plugin::nano` under
/// schedule class 7.
pub(crate) const NVIDIA_NANO_PROFILE: &str = tenta_execution_artifact::NEMOCHONK_PROFILE_NAME;

/// The destinations [`NVIDIA_NANO_PROFILE`] stores, each read by `emitter::kernels::nano_product`: `F32`, `BF16`, `Q8_0`,
/// `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ1_S`, `IQ3_S`, `IQ2_S`, `IQ4_XS` and MXFP4.
const NANO_DESTINATIONS: [u32; 14] = [0, 1, 9, 3, 120, 4, 148, 150, 154, 158, 156, 152, 132, 180];

/// The one version of [`NVIDIA_STREAM_PROFILE`] the stream engine runs.
pub(crate) const NVIDIA_STREAM_PROFILE_VERSION: u32 = 3;

/// The resident profile of the small hybrid Qwen 3.5 models (ADR-0016 amendment of 2026-10-06): the mixed profile's rows and Q5_K (121).
pub(crate) const HYBRID_PROFILE_NAME: &str = "qwen35-hybrid";

/// The resident profile of the dense llama engine (Bielik): row-major Q4_K and Q6_K planes, no recurrence.
pub(crate) const NVIDIA_DENSE_PROFILE_NAME: &str = "amd-dense-native";

/// Resident NVFP4 (fixed code 5, named by the shared table) and Q8_0 (fixed code 6).
pub(crate) use tenta_core_types::encoding_code::NVFP4_RESIDENT;
pub(crate) const Q8_RESIDENT: u32 = 6;

/// **The destination encodings a kernel of this backend reads**, each with the kernels that make
/// the claim true.
pub(crate) const COMPUTED_DESTINATIONS: [(u32, &str); 13] = [
    (
        0,
        "F32 constants: the norm rows, taps and recurrence scalars the engine reads",
    ),
    (
        BF16_RESIDENT,
        "BF16 resident: embedding_gather_bf16_f32 and bf16_gemm (the head)",
    ),
    (
        MXFP4_RESIDENT,
        "MXFP4 resident: mxfp4_w4a4_gemm over the code and scale arrays",
    ),
    (
        NVFP4_RESIDENT,
        "NVFP4 resident: nvfp4_w4a4_gemm over the code and E4M3 scale arrays under a tensor scale",
    ),
    (
        3,
        "Q4_K as ggml's rows: the embedding, read by kquant_q4k_gather_f32",
    ),
    (
        4,
        "Q6_K as ggml's rows: the head, repacked at load for kquant_q6k_gemm",
    ),
    (
        7,
        "Q4_K resident: kquant_q4k_gemm over the repacked super-blocks (and the Q4_K embedding gather); VoxCPM2's interleaved Q4_K step: q4k_step_gemm_f16 and vox_embed_q4k",
    ),
    (
        8,
        "Q6_K resident: kquant_q6k_gemm over the repacked super-blocks (the head)",
    ),
    (
        Q8_RESIDENT,
        "Q8_0 resident: q8_gemm_s8 (matrices, the head) and embedding_gather_q8_f32 (the embedding)",
    ),
    (
        1,
        "BF16 row-major as stored (the vision tower's matrices): widened to half precision at the seal for f16_gemm_tiled",
    ),
    (
        2,
        "Half precision row-major (the Whisper planes): f16_gemm_tiled over the planes repacked tile-major, embedding_gather_f16_f32",
    ),
    (
        tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT,
        "FP8 E4M3 channel resident (sm_89 and sm_121a): fp8_quantize_f32 and fp8_gemm_tiled_stages over the code rows under a scale a row",
    ),
    (
        MLX_AFFINE_RESIDENT,
        "MLX affine resident at 4 and 8 bits, group 64: affine_gemm_f16_tiled (the encoders' matrices) and embedding_gather_affine_f32",
    ),
];

/// The schedule class the mixed engine is cut for: the recurrence-and-attention model.
pub(crate) const MIXED_SCHEDULE_CLASS: u32 = 1;

/// The schedule class of NemoChonk Nano, which only its own profile carries.
pub(crate) const NANO_SCHEDULE_CLASS: u32 = 7;

/// The schedule class of the dense engine.
pub(crate) const NVIDIA_DENSE_SCHEDULE_CLASS: u32 = 0;

/// The schedule class `profile` runs.
pub(crate) fn schedule_class_of(profile: &ResidentProfile) -> u32 {
    if profile.name == NVIDIA_DENSE_PROFILE_NAME {
        NVIDIA_DENSE_SCHEDULE_CLASS
    } else if profile.name == NVIDIA_VOICE_PROFILE {
        tenta_execution_artifact::VOICE_SCHEDULE_CLASS
    } else if profile.name == NVIDIA_WHISPER_PROFILE || is_tower(profile.name) {
        WHISPER_SCHEDULE_CLASS
    } else if profile.name == NVIDIA_STREAM_PROFILE {
        tenta_execution_artifact::STREAM_SCHEDULE_CLASS
    } else if profile.name == NVIDIA_VOXCPM2_PROFILE {
        tenta_execution_artifact::VOX_SCHEDULE_CLASS
    } else if profile.name == NVIDIA_NANO_PROFILE {
        NANO_SCHEDULE_CLASS
    } else {
        MIXED_SCHEDULE_CLASS
    }
}

/// The weights and constants span ordinals of ADR-0016's arena.
pub(crate) const WEIGHTS_SPAN_ORDINAL: u32 = 0;
pub(crate) const CONSTANTS_SPAN_ORDINAL: u32 = 1;

/// Whether a kernel of this backend reads `code` as a destination.
#[must_use]
pub(crate) fn computes(code: u32) -> bool {
    COMPUTED_DESTINATIONS
        .iter()
        .any(|(known, _)| *known == code)
}

/// Whether a kernel of this backend reads `code` as a destination **of the profile named `name`**: the decoders' set, and for
/// a whole-input encoder profile also Q5_K resident (121), which the encoder unpacks at load (`crate::encoder_kquant`), and
/// for Gemma 4's text profile `Q4_0` as stored (108), split at load for `q4_0_gemm`, a release's `BF16` vectors (1),
/// widened at the upload, and its MLX affine matrices (Gemma 4's program alone reads these three); a Quark release's
/// MXFP4 matrices (95) and `BF16` table (71), and a ModelOpt release's NVFP4 matrices (5) and `BF16` attention (71), are
/// the decoders' own resident layouts. VoxCPM2's profile keeps its small `Q8_0` (9) and `Q4_0` (108) planes, read on the
/// host at the load, and computes no MLX affine plane (185), which its v3 profile lists for the Apple GPU.
#[must_use]
pub(crate) fn computes_in(name: &str, code: u32) -> bool {
    // VoxCPM2's products read no affine plane: the encoders' MLX affine kernels are not its
    (computes(code)
        && !(name == NVIDIA_VOXCPM2_PROFILE
            && code == tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT))
        || (code == tenta_core_types::encoding_code::Q5_K_RESIDENT
            && (ENCODER_PROFILE_NAMES.contains(&name) || name == HYBRID_PROFILE_NAME))
        || (name == NVIDIA_STREAM_PROFILE && code == tenta_execution_artifact::STREAM_GGUF_Q8_0)
        || (name == NVIDIA_NANO_PROFILE && NANO_DESTINATIONS.contains(&code))
        || (name == NVIDIA_NANO_TOWER_PROFILE && code == super::resident_weights::NANO_Q8_0)
        || (name == NVIDIA_VOXCPM2_PROFILE
            && (code == tenta_execution_artifact::VOX_Q8_0
                || code == tenta_execution_artifact::VOX_Q4_0))
        || (name == NVIDIA_GEMMA4_PROFILE
            && (code == tenta_core_types::encoding_code::Q4_0_SOURCE
                || code == tenta_execution_artifact::GEMMA4_BF16
                || code == tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT))
}

/// **The destination bits a profile stores**, read off its own fixed body: the F32 constants
/// (code 0) and every destination of its rows, as fixed-code bits and registry bits.
fn profile_bits(profile: &ResidentProfile) -> NvidiaResult<(u64, [u64; REGISTRY_ENCODING_WORDS])> {
    let body = profile
        .decode_body()
        .map_err(|error| NvidiaRefusal::NotComputed(error.to_string()))?;
    let mut fixed = 1_u64;
    let mut registry = [0; REGISTRY_ENCODING_WORDS];
    for recipe in &body.recipes {
        for format in &recipe.formats {
            let code = format.destination_encoding;
            if lists_more_than_computed(profile.name) && !computes_in(profile.name, code) {
                continue;
            }
            if code < REGISTRY_ENCODING_BASE {
                fixed |= 1_u64 << code;
            } else {
                let ordinal = code - REGISTRY_ENCODING_BASE;
                let word = registry.get_mut(ordinal as usize / 64).ok_or_else(|| {
                    NvidiaRefusal::NotComputed(format!("destination encoding {code}"))
                })?;
                *word |= 1 << (ordinal % 64);
            }
        }
    }
    // the NVFP4 release's FP8 channel matrices as released (code 199): the host crosses no bridge on an architecture
    // with the E4M3 matrix unit (`weight_bridges`), whose products read them
    if profile.name == "amd-qwen36-nvfp4" {
        // and its BF16 matrices (the embedding, the recurrence gates) as released, code 71
        for code in [
            tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT,
            BF16_RESIDENT,
        ] {
            let ordinal = code - REGISTRY_ENCODING_BASE;
            registry[ordinal as usize / 64] |= 1 << (ordinal % 64);
        }
    }
    // the stock Q4_K_M mix stores its embedding (Q4_K) and head (Q6_K) as ggml's rows, codes 3 and 4, beside the
    // interleaved matrices of its recipe rows
    // an encoder reads the same two rows for its K-quant embedding (`encoder_kquant` unpacks them like any other K-quant matrix)
    if profile.name == "amd-qwen38-mixed"
        || profile.name == NVIDIA_DENSE_PROFILE_NAME
        || ENCODER_PROFILE_NAMES.contains(&profile.name)
    {
        fixed |= (1_u64 << 3) | (1_u64 << 4);
    }
    Ok((fixed, registry))
}

/// The wire reference of one registered profile.
fn reference_of(profile: &ResidentProfile) -> NvidiaResult<ProfileRefRepr> {
    let hash = |value| {
        ContentHashRepr::of(value).map_err(|_| NvidiaRefusal::MalformedStruct("profile hash"))
    };
    ProfileRefRepr::new(
        profile.name,
        profile.version,
        hash(&profile.body_hash)?,
        hash(&profile.schema_ref)?,
    )
    .map_err(|_| NvidiaRefusal::MalformedStruct("profile reference"))
}

/// **The registered profile `reference` names, if this backend computes it.** Refused when the
/// reference names no registered profile, a profile other than [`PROFILE_NAMES`], a schedule class
/// other than the mixed one, or a destination no kernel of this backend reads (by code).
pub(crate) fn computed_profile(
    reference: &ProfileRefRepr,
) -> NvidiaResult<&'static ResidentProfile> {
    let profiles =
        resident_profiles().map_err(|error| NvidiaRefusal::NotComputed(error.to_string()))?;
    let profile = profiles
        .iter()
        .find(|candidate| reference_of(candidate).is_ok_and(|known| known == *reference))
        .ok_or_else(|| {
            NvidiaRefusal::NotComputed(
                "the profile reference names no registered profile".to_owned(),
            )
        })?;
    if !PROFILE_NAMES.contains(&profile.name) {
        return Err(NvidiaRefusal::NotComputed(format!(
            "profile {} is not run by the NVIDIA engine, which runs {} only",
            profile.name,
            PROFILE_NAMES.join(" and ")
        )));
    }
    if profile.name == NVIDIA_STREAM_PROFILE && profile.version != NVIDIA_STREAM_PROFILE_VERSION {
        return Err(NvidiaRefusal::NotComputed(format!(
            "profile {} version {} (the converted Flash-Next artifact) is not run by the NVIDIA engine, which runs version {NVIDIA_STREAM_PROFILE_VERSION} (a llama.cpp qwen4exp GGUF) only",
            profile.name, profile.version
        )));
    }
    let body = profile
        .decode_body()
        .map_err(|error| NvidiaRefusal::NotComputed(error.to_string()))?;
    // an encoder profile lists every format the family is stored in (Q8_0, the affine widths, ...): its row advertises
    // the ones this backend computes, and a manifest that stores another is refused at admission
    if !lists_more_than_computed(profile.name)
        && let Some(format) = body
            .recipes
            .iter()
            .flat_map(|recipe| &recipe.formats)
            .find(|format| !computes_in(profile.name, format.destination_encoding))
    {
        return Err(NvidiaRefusal::NotComputed(format!(
            "profile {} stores destination encoding {}, which no kernel of this backend reads",
            profile.name, format.destination_encoding
        )));
    }
    if body.profile_kind.schedule_class() != schedule_class_of(profile) {
        return Err(NvidiaRefusal::NotComputed(format!(
            "profile {} runs schedule class {}, and the engine cuts it for class {}",
            profile.name,
            body.profile_kind.schedule_class(),
            schedule_class_of(profile)
        )));
    }
    Ok(profile)
}

/// **The capability row for one profile**: the fixed and registry destinations of its own body,
/// the mixed schedule class, ADR-0035's manifest version and the 16 MiB chunk — or the refusal of
/// [`computed_profile`].
pub(crate) fn capability_row(
    reference: &ProfileRefRepr,
) -> NvidiaResult<ModelArtifactLoadCapabilityRepr> {
    let profile = computed_profile(reference)?;
    let (fixed, registry) = profile_bits(profile)?;
    // ABI 44 group 41: a text decoder (the dense and the mixed schedule, not an encoder) may hold two chained rounds; the
    // engine of a loaded model that cannot defer a step answers every chained enqueue `BUSY`
    let chained_tickets = if matches!(
        schedule_class_of(profile),
        NVIDIA_DENSE_SCHEDULE_CLASS | MIXED_SCHEDULE_CLASS
    ) && !ENCODER_PROFILE_NAMES.contains(&profile.name)
        && profile.name != NVIDIA_POST_NORM_PROFILE
    {
        2
    } else {
        1
    };
    Ok(ModelArtifactLoadCapabilityRepr {
        struct_size: std::mem::size_of::<ModelArtifactLoadCapabilityRepr>(),
        profile: *reference,
        manifest_version: ModelArtifactLoadCapabilityRepr::MANIFEST_VERSION,
        supported_encodings: fixed,
        supported_schedule_classes: 1 << schedule_class_of(profile),
        max_chunk_bytes: ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES,
        supported_registry_encodings: registry,

        max_in_flight: chained_tickets,
        max_in_flight_per_seat: chained_tickets,
    })
}

/// A manifest this backend admits, and the arena it needs.
pub(crate) struct NvidiaAdmittedManifest {
    pub(crate) manifest: ExecutionManifest,
    /// The resident profile, or `None` for a drafter image, which has none.
    pub(crate) profile: Option<&'static ResidentProfile>,
    /// The bytes from arena offset zero to the furthest span end.
    pub(crate) arena_bytes: u64,
}

fn hash_repr(hash: &tenta_core_types::ContentHash) -> NvidiaResult<ContentHashRepr> {
    ContentHashRepr::of(hash).map_err(|_| NvidiaRefusal::ArtifactHashMismatch)
}

/// **Admits a manifest before anything is allocated**: decoded by the one codec, its content
/// address equal to `artifact_hash`, its profile and model snapshot the ones the load declares, its
/// profile the one this backend computes ([`computed_profile`]), its schedule class the mixed one,
/// the load's shape one the engine runs, every tensor's encoding computed, both spans present.
pub(crate) fn admit_manifest(
    manifest_bytes: &[u8],
    artifact_hash: ContentHashRepr,
    snapshot: &ModelSnapshotRepr,
) -> NvidiaResult<NvidiaAdmittedManifest> {
    let manifest = ExecutionManifest::decode(manifest_bytes)
        .map_err(|error| NvidiaRefusal::ModelManifest(error.to_string()))?;
    let address = manifest
        .content_address()
        .map_err(|error| NvidiaRefusal::ModelManifest(error.to_string()))?;
    if hash_repr(&address)? != artifact_hash {
        return Err(NvidiaRefusal::ArtifactHashMismatch);
    }
    let declared = snapshot.profile.name().map_err(|_| {
        NvidiaRefusal::ModelManifest("the load's profile name is unreadable".to_owned())
    })?;
    if manifest.profile.name != declared
        || manifest.profile.version != snapshot.profile.version
        || hash_repr(&manifest.profile.body_hash)? != snapshot.profile.body_hash
        || hash_repr(&manifest.profile.schema_ref)? != snapshot.profile.schema_ref
    {
        return Err(NvidiaRefusal::ModelManifest(
            "the manifest and the load declare different resident profiles".to_owned(),
        ));
    }
    let snapshot_hash = snapshot
        .snapshot_hash
        .to_hash()
        .map_err(|_| NvidiaRefusal::ArtifactHashMismatch)?;
    if manifest.model_snapshot_hash != snapshot_hash {
        return Err(NvidiaRefusal::ModelManifest(
            "the manifest names a different model snapshot than the one the load declares"
                .to_owned(),
        ));
    }
    let profile = computed_profile(&snapshot.profile)?;
    if manifest.schedule_class != schedule_class_of(profile) {
        return Err(NvidiaRefusal::NotComputed(format!(
            "the manifest declares schedule class {} and its profile {} runs class {}",
            manifest.schedule_class,
            profile.name,
            schedule_class_of(profile)
        )));
    }
    // a plane no kernel reads is refused by tensor and code before the shape is read
    if let Some(tensor) = manifest.tensors.iter().find(|tensor| {
        !computes_in(profile.name, tensor.encoding)
            // code 1 is the vision plane, and under Gemma 4's profile a release's `BF16` vector
            || (tensor.encoding == tenta_execution_artifact::VISION_PLANE_ENCODING
                && profile.name != NVIDIA_VISION_PROFILE
                && profile.name != NVIDIA_GEMMA4_PROFILE
                && profile.name != NVIDIA_NANO_PROFILE
                && profile.name != NVIDIA_STREAM_PROFILE)
    }) {
        return Err(NvidiaRefusal::NotComputed(format!(
            "tensor {} names destination encoding {}, which no kernel of this backend reads",
            tensor.name, tensor.encoding
        )));
    }
    let voice = profile.name == NVIDIA_VOICE_PROFILE;
    if voice && snapshot.shape.recurrence_present != 0 {
        return Err(NvidiaRefusal::NotComputed(
            "a voice's nominal shape declares no recurrence".to_owned(),
        ));
    }
    let engine = if profile.name == NVIDIA_NANO_PROFILE {
        crate::plugin::nano::engine_shape(&snapshot.shape)
    } else {
        engine_shape(&snapshot.shape)
    }
    .map_err(|refusal| NvidiaRefusal::NotComputed(refusal.to_string()))?;
    let recurrence_free = voice
        || profile.name == NVIDIA_DENSE_PROFILE_NAME
        || profile.name == NVIDIA_GEMMA4_PROFILE
        || profile.name == NVIDIA_MUSE_GLIMMER_PROFILE
        || profile.name == NVIDIA_WHISPER_PROFILE
        || is_tower(profile.name)
        || profile.name == NVIDIA_POST_NORM_PROFILE
        || profile.name == NVIDIA_VOXCPM2_PROFILE
        || ENCODER_PROFILE_NAMES.contains(&profile.name);
    if engine.is_dense() != recurrence_free {
        return Err(NvidiaRefusal::NotComputed(format!(
            "profile {} and the load's shape disagree on whether the model has a recurrence",
            profile.name
        )));
    }
    // a voice is F32 constants alone: its weights span is empty and may be absent
    let spans: &[u32] = if voice {
        &[CONSTANTS_SPAN_ORDINAL]
    } else {
        &[WEIGHTS_SPAN_ORDINAL, CONSTANTS_SPAN_ORDINAL]
    };
    if voice
        && let Some(tensor) = manifest
            .tensors
            .iter()
            .find(|tensor| tensor.span != CONSTANTS_SPAN_ORDINAL || tensor.encoding != 0)
    {
        return Err(NvidiaRefusal::NotComputed(format!(
            "voice tensor {} is not an F32 constant",
            tensor.name
        )));
    }
    for &ordinal in spans {
        if !manifest.spans.iter().any(|span| span.ordinal == ordinal) {
            return Err(NvidiaRefusal::ModelManifest(format!(
                "the manifest declares no span {ordinal}"
            )));
        }
    }
    let arena_bytes = manifest
        .spans
        .iter()
        .try_fold(0_u64, |end, span| {
            span.arena_offset
                .checked_add(span.length)
                .map(|span_end| end.max(span_end))
        })
        .ok_or_else(|| NvidiaRefusal::ModelManifest("a span ends past u64".to_owned()))?;
    if arena_bytes == 0 {
        return Err(NvidiaRefusal::ModelManifest(
            "the manifest's arena is empty".to_owned(),
        ));
    }
    Ok(NvidiaAdmittedManifest {
        manifest,
        profile: Some(profile),
        arena_bytes,
    })
}

/// Whether a load of this profile brings a drafter, not a model that serves.
pub(crate) fn is_drafter(profile: &str) -> bool {
    profile == tenta_execution_artifact::DFLASH_PROFILE_NAME
        || profile == tenta_execution_artifact::NANO_MTP_PROFILE_NAME
}

/// **Admits the manifest of a drafter image**: decoded by the one codec, its content address equal to
/// `artifact_hash`, its profile the drafter profile the snapshot declares (by name, version and both hashes), its model
/// snapshot the one the load declares, the weights span present and the one tensor an image of the drafter's
/// destination encoding. Nothing here is a resident profile: the image is read by `crate::engine`'s drafter.
pub(crate) fn admit_drafter_manifest(
    manifest_bytes: &[u8],
    artifact_hash: ContentHashRepr,
    snapshot: &ModelSnapshotRepr,
) -> NvidiaResult<NvidiaAdmittedManifest> {
    let manifest = ExecutionManifest::decode(manifest_bytes)
        .map_err(|error| NvidiaRefusal::ModelManifest(error.to_string()))?;
    let address = manifest
        .content_address()
        .map_err(|error| NvidiaRefusal::ModelManifest(error.to_string()))?;
    if hash_repr(&address)? != artifact_hash {
        return Err(NvidiaRefusal::ArtifactHashMismatch);
    }
    let declared = snapshot.profile.name().map_err(|_| {
        NvidiaRefusal::ModelManifest("the load's profile name is unreadable".to_owned())
    })?;
    let nano = declared == tenta_execution_artifact::NANO_MTP_PROFILE_NAME;
    let expected = if nano {
        tenta_execution_artifact::nano_mtp_profile_ref()
    } else {
        tenta_execution_artifact::dflash_profile_version(snapshot.profile.version)
    };
    let expected = expected.map_err(|error| NvidiaRefusal::ModelManifest(error.to_string()))?;
    if declared != expected.name
        || hash_repr(&expected.body_hash)? != snapshot.profile.body_hash
        || hash_repr(&expected.schema_ref)? != snapshot.profile.schema_ref
        || manifest.profile.name != expected.name
        || manifest.profile.version != expected.version
        || hash_repr(&manifest.profile.body_hash)? != snapshot.profile.body_hash
        || hash_repr(&manifest.profile.schema_ref)? != snapshot.profile.schema_ref
    {
        return Err(NvidiaRefusal::ModelManifest(
            "the manifest and the load do not declare the drafter profile".to_owned(),
        ));
    }
    let snapshot_hash = snapshot
        .snapshot_hash
        .to_hash()
        .map_err(|_| NvidiaRefusal::ArtifactHashMismatch)?;
    if manifest.model_snapshot_hash != snapshot_hash {
        return Err(NvidiaRefusal::ModelManifest(
            "the manifest names a different model snapshot than the one the load declares"
                .to_owned(),
        ));
    }
    // the prediction head keeps the blocks of its file, and the attach refuses a type that no program reads by its name
    if let Some(tensor) = manifest.tensors.iter().find(|tensor| {
        !nano
            && tensor.span == WEIGHTS_SPAN_ORDINAL
            && tensor.encoding != tenta_execution_artifact::DFLASH_IMAGE_ENCODING
            && tensor.encoding != tenta_execution_artifact::DFLASH_Q4K_IMAGE_ENCODING
    }) {
        return Err(NvidiaRefusal::NotComputed(format!(
            "drafter tensor {} names destination encoding {}",
            tensor.name, tensor.encoding
        )));
    }
    if !manifest
        .spans
        .iter()
        .any(|span| span.ordinal == WEIGHTS_SPAN_ORDINAL)
    {
        return Err(NvidiaRefusal::ModelManifest(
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
        .ok_or_else(|| NvidiaRefusal::ModelManifest("a span ends past u64".to_owned()))?;
    if arena_bytes == 0 {
        return Err(NvidiaRefusal::ModelManifest(
            "the manifest's arena is empty".to_owned(),
        ));
    }
    Ok(NvidiaAdmittedManifest {
        manifest,
        profile: None,
        arena_bytes,
    })
}

/// **The memory an arena is written into**: a device buffer in production, a `Vec<u8>` in tests.
/// Offsets are absolute arena offsets; a range past [`NvidiaArena::arena_len`] is refused.
pub(crate) trait NvidiaArena {
    /// The bytes the arena holds.
    fn arena_len(&self) -> u64;
    /// Writes `bytes` at `offset`.
    ///
    /// # Errors
    /// A range past the arena, or a device refusal.
    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> NvidiaResult<()>;
    /// Reads `destination.len()` bytes at `offset`.
    ///
    /// # Errors
    /// A range past the arena, or a device refusal.
    fn read_at(&self, offset: u64, destination: &mut [u8]) -> NvidiaResult<()>;
}

/// The host range `[offset, offset + length)` of a host arena of `len` bytes.
fn host_range(len: usize, offset: u64, length: usize) -> NvidiaResult<std::ops::Range<usize>> {
    let start = usize::try_from(offset).map_err(|_| NvidiaRefusal::OutOfRange)?;
    let end = start
        .checked_add(length)
        .filter(|end| *end <= len)
        .ok_or(NvidiaRefusal::OutOfRange)?;
    Ok(start..end)
}

impl NvidiaArena for Vec<u8> {
    fn arena_len(&self) -> u64 {
        self.len() as u64
    }

    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> NvidiaResult<()> {
        let range = host_range(self.len(), offset, bytes.len())?;
        self[range].copy_from_slice(bytes);
        Ok(())
    }

    fn read_at(&self, offset: u64, destination: &mut [u8]) -> NvidiaResult<()> {
        let range = host_range(self.len(), offset, destination.len())?;
        destination.copy_from_slice(&self[range]);
        Ok(())
    }
}

/// **What takes a weights write's verified bytes** at their offset in the weights span, in place of the arena.
pub(crate) type WeightsSink<'a> = dyn FnMut(u64, &[u8]) -> NvidiaResult<()> + 'a;

/// **The bytes of one span of a load's arena, the rest not held**: a load that places its weights as they arrive keeps
/// only its constants span (`base` its arena offset); a write or a read outside it is refused.
pub(crate) struct SpanBytes {
    pub(crate) base: u64,
    pub(crate) bytes: Vec<u8>,
    /// The arena's length, as the manifest names it.
    pub(crate) arena_len: u64,
}

impl SpanBytes {
    fn range(&self, offset: u64, length: usize) -> NvidiaResult<std::ops::Range<usize>> {
        let start = offset
            .checked_sub(self.base)
            .ok_or_else(|| self.outside(offset))?;
        host_range(self.bytes.len(), start, length).map_err(|_| self.outside(offset))
    }

    fn outside(&self, offset: u64) -> NvidiaRefusal {
        NvidiaRefusal::NotComputed(format!(
            "arena byte {offset} lies past the constants span this load holds ({} bytes at {}): its weights are placed \
             as they arrive",
            self.bytes.len(),
            self.base
        ))
    }
}

impl NvidiaArena for SpanBytes {
    fn arena_len(&self) -> u64 {
        self.arena_len
    }

    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> NvidiaResult<()> {
        let range = self.range(offset, bytes.len())?;
        self.bytes[range].copy_from_slice(bytes);
        Ok(())
    }

    fn read_at(&self, offset: u64, destination: &mut [u8]) -> NvidiaResult<()> {
        let range = self.range(offset, destination.len())?;
        destination.copy_from_slice(&self.bytes[range]);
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
    /// coverage is the safe direction, refused at seal.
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
pub(crate) struct NvidiaModelLoad<A: NvidiaArena> {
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
    /// The arena, or `None` once a refusal poisoned the load and released it.
    arena: Option<A>,
    /// The arena's length, from the manifest.
    arena_bytes: u64,
    /// `(offset, manifest tensor index)` of every weights tensor, ordered by offset.
    starts: Vec<(u64, usize)>,
    /// Per manifest tensor, one flag per leaf; empty outside the weights span.
    verified: Vec<Vec<bool>>,
    poisoned: bool,
}

/// A sealed model: its arena, every byte verified, and the metadata that describes it.
pub(crate) struct NvidiaSealedModel<A: NvidiaArena> {
    pub(crate) device: u64,
    /// The envelope the load was begun under: every later call on the model is held to it.
    pub(crate) security: SecurityEnvelope,
    /// The arena the engine's weights are read from; dropping it releases it.
    pub(crate) arena: A,
    /// The decoded per-model metadata the arena was sealed against: shape, sources, layers.
    pub(crate) metadata: ResidentMetadata,
    /// The resident profile the model was admitted under.
    pub(crate) profile: &'static ResidentProfile,
    /// The engine shape of the metadata's model shape.
    pub(crate) shape: EngineShape,
    /// `(arena offset, length)` of the weights span and of the constants span: where the sources'
    /// destination offsets start.
    pub(crate) weights_span: (u64, u64),
    pub(crate) constants_span: (u64, u64),
    /// **The tokens no pick of the model's rows answers** (ABI 85), the load snapshot's: every engine sealed from the
    /// model masks them out of each row its head answers.
    pub(crate) suppressed: Vec<u32>,
}

impl<A: NvidiaArena> NvidiaSealedModel<A> {
    /// The metadata record of tensor `name` (sources are sorted by name).
    pub(crate) fn source(&self, name: &str) -> Option<&ResidentMetadataSource> {
        source_named(&self.metadata.sources, name)
    }
}

/// The record named `name` among sources sorted by name.
pub(crate) fn source_named<'s>(
    sources: &'s [ResidentMetadataSource],
    name: &str,
) -> Option<&'s ResidentMetadataSource> {
    sources
        .binary_search_by(|source| source.name.as_bytes().cmp(name.as_bytes()))
        .ok()
        .and_then(|index| sources.get(index))
}

/// The wire shape of a model shape.
pub(crate) fn shape_repr(shape: &ModelShape) -> ModelShapeRepr {
    let recurrence = shape.recurrence;
    ModelShapeRepr {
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
        recurrence_present: u32::from(recurrence.is_some()),
        recurrence_reserved: 0,
        gdp: recurrence.and_then(|r| r.gdp).map_or([0; 4], |g| g.words()),
        recurrence_state: recurrence.map_or(0, |it| it.state as u64),
        recurrence_key_heads: recurrence.map_or(0, |it| it.key_heads as u64),
        recurrence_value_heads: recurrence.map_or(0, |it| it.value_heads as u64),
        recurrence_conv_kernel: recurrence.map_or(0, |it| it.conv_kernel as u64),
        recurrence_full_attention_interval: recurrence
            .map_or(0, |it| it.full_attention_interval as u64),
        moe: ::tenta_device::plugin::repr::MoeShapeRepr::of(shape.moe.as_ref()),
        stream: ::tenta_device::plugin::repr::StreamShapeRepr::of(shape.stream.as_ref()),
        kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::of(shape.kv_layout.as_ref()),
        suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
    }
}

/// **What the plan can choose for a load's activations**: a whole-input encoder whose every weights tensor is an `f32`
/// constant or a Q8_0 matrix of whole 64-element stages is read by the integer product; any other tensor (an affine or K-quant matrix) keeps the model on
/// half-precision activations; Muse Glimmer's reads the per-token INT8 road alone; every other profile computes its own.
#[must_use]
pub(crate) fn activations_of(
    manifest: &ExecutionManifest,
    profile: &ResidentProfile,
) -> crate::plugin::precision::ActivationChoice {
    if profile.name == NVIDIA_GEMMA4_PROFILE {
        let bf16 = BF16_RESIDENT;
        let has_nvfp4 = manifest
            .tensors
            .iter()
            .any(|t| t.span == WEIGHTS_SPAN_ORDINAL && t.encoding == NVFP4_RESIDENT);
        let bf16_word_table = manifest
            .tensors
            .iter()
            .any(|t| t.name == "token_embd.weight" && t.encoding == bf16);
        let bf16_attention = manifest
            .tensors
            .iter()
            .filter(|t| {
                t.span == WEIGHTS_SPAN_ORDINAL
                    && (t.name.ends_with(".attn_q.weight")
                        || t.name.ends_with(".attn_k.weight")
                        || t.name.ends_with(".attn_v.weight")
                        || t.name.ends_with(".attn_output.weight"))
            })
            .all(|t| t.encoding == bf16);
        if has_nvfp4 && bf16_word_table && bf16_attention {
            return crate::plugin::precision::ActivationChoice::Gemma4Nvfp4;
        }
        return crate::plugin::precision::ActivationChoice::Fixed;
    }
    if profile.name == NVIDIA_MUSE_GLIMMER_PROFILE {
        return crate::plugin::precision::ActivationChoice::MuseGlimmerToken;
    }
    if !ENCODER_PROFILE_NAMES.contains(&profile.name) {
        return crate::plugin::precision::ActivationChoice::Fixed;
    }
    crate::plugin::precision::ActivationChoice::Encoder {
        integer: manifest
            .tensors
            .iter()
            .filter(|tensor| tensor.span == WEIGHTS_SPAN_ORDINAL)
            .all(|tensor| {
                tensor.encoding == 0
                    || (tensor.encoding == Q8_RESIDENT
                        && tensor
                            .dimensions
                            .first()
                            .is_some_and(|k| k.is_multiple_of(64)))
            }),
    }
}

impl<A: NvidiaArena> NvidiaModelLoad<A> {
    /// Whether the load's profile is Gemma 4's text decoder ([`NVIDIA_GEMMA4_PROFILE`]).
    pub(crate) fn runs_gemma4(&self) -> bool {
        self.profile
            .is_some_and(|profile| profile.name == NVIDIA_GEMMA4_PROFILE)
    }

    /// Whether the load's profile is Muse Glimmer's text decoder ([`NVIDIA_MUSE_GLIMMER_PROFILE`]).
    pub(crate) fn runs_muse_glimmer(&self) -> bool {
        self.profile
            .is_some_and(|profile| profile.name == NVIDIA_MUSE_GLIMMER_PROFILE)
    }

    /// Whether the load's profile is the vision tower of NemoChonk Nano ([`NVIDIA_NANO_TOWER_PROFILE`]).
    pub(crate) fn runs_nano_tower(&self) -> bool {
        self.profile
            .is_some_and(|profile| profile.name == NVIDIA_NANO_TOWER_PROFILE)
    }

    /// Whether the load's profile is VoxCPM2's ([`NVIDIA_VOXCPM2_PROFILE`]).
    pub(crate) fn runs_voxcpm2(&self) -> bool {
        self.profile
            .is_some_and(|profile| profile.name == NVIDIA_VOXCPM2_PROFILE)
    }

    /// Whether the load's profile is NemoChonk Nano's ([`NVIDIA_NANO_PROFILE`]).
    pub(crate) fn runs_nano(&self) -> bool {
        self.profile
            .is_some_and(|profile| profile.name == NVIDIA_NANO_PROFILE)
    }

    /// Whether the load's profile is the gated-residual routed family's ([`NVIDIA_STREAM_PROFILE`]), the `Stream` engine's.
    pub(crate) fn runs_stream(&self) -> bool {
        self.profile
            .is_some_and(|profile| profile.name == NVIDIA_STREAM_PROFILE)
    }

    /// Whether the load's profile runs on the dense decoder ([`NVIDIA_DENSE_PROFILE_NAME`]).
    pub(crate) fn runs_dense(&self) -> bool {
        self.profile
            .is_some_and(|profile| crate::plugin::dense_card_profile(profile.name))
    }

    /// **The residency rule's model of a dense load's manifest** (`ShardModel::of_manifest` over the snapshot's shape), what
    /// a dense tensor group's seal cuts the sealed arena by: the sealed model keeps no manifest.
    ///
    /// # Errors
    /// What the rule refuses of the manifest or the shape.
    pub(crate) fn dense_shard_model(
        &self,
    ) -> NvidiaResult<tenta_tensor_parallel::residency::ShardModel> {
        let refused = |error: tenta_tensor_parallel::error::TensorParallelError| {
            NvidiaRefusal::NotComputed(format!(
                "the dense engine's tensor group cannot read the manifest: {error}"
            ))
        };
        let facts = tenta_tensor_parallel::residency::ShapeFacts::of_abi(
            &self.snapshot.shape,
            tenta_tensor_parallel::residency::ShardEngine::Dense,
        )
        .map_err(refused)?;
        tenta_tensor_parallel::residency::ShardModel::of_manifest(&self.manifest, &facts)
            .map_err(refused)
    }

    /// Whether the manifest holds a tensor stored as a K-quant (Q4_K, Q5_K or Q6_K, resident or as ggml's rows).
    pub(crate) fn has_k_quant_weights(&self) -> bool {
        self.manifest.tensors.iter().any(|tensor| {
            matches!(
                tensor.encoding,
                3 | 4 | 7 | 8 | tenta_core_types::encoding_code::Q5_K_RESIDENT
            )
        })
    }

    /// **Opens a load** over an admitted manifest and the arena already charged and allocated for
    /// it. Refused when the arena is shorter than the manifest's.
    pub(crate) fn begin(
        device: u64,
        security: SecurityEnvelope,
        incarnation: u64,
        workspace: u64,
        snapshot: &ModelSnapshotRepr,
        admitted: NvidiaAdmittedManifest,
        arena: A,
    ) -> NvidiaResult<Self> {
        let NvidiaAdmittedManifest {
            manifest,
            profile,
            arena_bytes,
        } = admitted;
        if arena.arena_len() < arena_bytes {
            return Err(NvidiaRefusal::OutOfRange);
        }
        let mut starts: Vec<(u64, usize)> = manifest
            .tensors
            .iter()
            .enumerate()
            .filter(|(_, tensor)| tensor.span == WEIGHTS_SPAN_ORDINAL)
            .map(|(index, tensor)| (tensor.offset, index))
            .collect();
        starts.sort_unstable();
        let verified = manifest
            .tensors
            .iter()
            .map(|tensor| {
                if tensor.span == WEIGHTS_SPAN_ORDINAL {
                    vec![false; tensor.chunks.len()]
                } else {
                    Vec::new()
                }
            })
            .collect();
        Ok(Self {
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
            arena: Some(arena),
            arena_bytes,
            starts,
            verified,
            poisoned: false,
        })
    }

    /// Whether this load is a drafter's (it has no resident profile).
    #[must_use]
    pub(crate) const fn is_drafter(&self) -> bool {
        self.profile.is_none()
    }

    /// Whether a refusal has made this load unusable.
    #[must_use]
    pub(crate) const fn poisoned(&self) -> bool {
        self.poisoned
    }

    /// The arena while the load holds one (a poisoned load holds none).
    pub(crate) const fn arena(&self) -> Option<&A> {
        self.arena.as_ref()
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

    /// **Poisons the load and releases its arena now**, not when the host aborts.
    fn poison(&mut self) {
        self.poisoned = true;
        self.arena = None;
    }

    /// **Ends the load without a model**: the arena is released.
    pub(crate) fn abort(mut self) {
        self.poison();
    }

    /// The absolute arena offset of a span, and its length.
    fn span(&self, ordinal: u32) -> NvidiaResult<(u64, u64)> {
        span_of(&self.manifest, ordinal)
    }

    /// **Places one chunk of one component.** Every refusal poisons the load.
    pub(crate) fn write_chunk(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: ContentHashRepr,
    ) -> NvidiaResult<()> {
        self.write_chunk_into(component, offset, bytes, hash, None)
    }

    /// **[`Self::write_chunk`], a weights write's verified bytes handed to `weights`** (at their offset in the weights
    /// span) rather than placed in the arena, where a sink is given. Every refusal, the sink's too, poisons the load.
    pub(crate) fn write_chunk_into(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: ContentHashRepr,
        weights: Option<&mut WeightsSink<'_>>,
    ) -> NvidiaResult<()> {
        if self.poisoned {
            return Err(NvidiaRefusal::ModelLoadPoisoned);
        }
        let outcome = if bytes.is_empty() {
            Err(NvidiaRefusal::ModelManifest(
                "an empty model chunk".to_owned(),
            ))
        } else if bytes.len() as u64 > ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES {
            Err(NvidiaRefusal::ModelManifest(format!(
                "a chunk of {} bytes, past the {}-byte chunk",
                bytes.len(),
                ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES
            )))
        } else if component == COMPONENT_WEIGHTS {
            self.write_weights(offset, bytes, hash, weights)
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
    ) -> NvidiaResult<()> {
        let digest =
            chunk_hash(bytes).map_err(|error| NvidiaRefusal::ModelManifest(error.to_string()))?;
        if hash_repr(&digest)? != hash {
            return Err(NvidiaRefusal::ArtifactHashMismatch);
        }
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| NvidiaRefusal::ModelManifest("a chunk ends past u64".to_owned()))?;
        match component {
            COMPONENT_METADATA => {
                if end > MAX_RESIDENT_PROFILE_METADATA_BYTES as u64 {
                    return Err(NvidiaRefusal::ModelManifest(format!(
                        "metadata past its {MAX_RESIDENT_PROFILE_METADATA_BYTES}-byte ceiling"
                    )));
                }
                // Both fit: `end` is at most the 4 MiB ceiling.
                let (start, end_index) = (offset as usize, end as usize);
                if self.metadata.len() < end_index {
                    self.metadata.resize(end_index, 0);
                }
                self.metadata[start..end_index].copy_from_slice(bytes);
                self.metadata_written.add(offset, end);
                Ok(())
            }
            COMPONENT_CONSTANTS => {
                let (base, length) = self.span(CONSTANTS_SPAN_ORDINAL)?;
                if end > length {
                    return Err(NvidiaRefusal::ModelManifest(format!(
                        "a constants write ends at {end}, past the span's {length} bytes"
                    )));
                }
                self.place(base + offset, bytes)?;
                self.constants_written.add(offset, end);
                Ok(())
            }
            other => Err(NvidiaRefusal::ModelManifest(format!(
                "model chunk component {other} is not one of ADR-0012's three"
            ))),
        }
    }

    /// Copies `bytes` into the arena at the absolute `at`.
    fn place(&mut self, at: u64, bytes: &[u8]) -> NvidiaResult<()> {
        if at
            .checked_add(bytes.len() as u64)
            .is_none_or(|end| end > self.arena_bytes)
        {
            return Err(NvidiaRefusal::OutOfRange);
        }
        self.arena
            .as_mut()
            .ok_or(NvidiaRefusal::ModelLoadPoisoned)?
            .write_at(at, bytes)
    }

    /// The weights tensor a write of `length` bytes at `offset` belongs to, and its first leaf. The
    /// write starts on a leaf of one tensor and ends on a leaf boundary or at the tensor's end.
    fn locate(&self, offset: u64, length: u64) -> NvidiaResult<(usize, usize)> {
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
                NvidiaRefusal::ModelManifest(format!(
                    "a weights write at {offset} lies in no tensor of the manifest"
                ))
            })?;
        let tensor = &self.manifest.tensors[index];
        let relative = offset - tensor.offset;
        let first = usize::try_from(relative / TREE_CHUNK_BYTES).unwrap_or(usize::MAX);
        let off_grid = NvidiaRefusal::ModelChunkMismatch {
            tensor: tensor.name.clone(),
            leaf: first as u64,
        };
        let Some(end) = relative.checked_add(length) else {
            return Err(off_grid);
        };
        if !relative.is_multiple_of(TREE_CHUNK_BYTES)
            || end > tensor.length
            || (!end.is_multiple_of(TREE_CHUNK_BYTES) && end != tensor.length)
        {
            return Err(off_grid);
        }
        Ok((index, first))
    }

    /// One weights write: located on the leaf grid, its leaves hashed and compared with the write's
    /// node and the manifest's leaves, and only then placed.
    fn write_weights(
        &mut self,
        offset: u64,
        bytes: &[u8],
        hash: ContentHashRepr,
        sink: Option<&mut WeightsSink<'_>>,
    ) -> NvidiaResult<()> {
        let (index, first) = self.locate(offset, bytes.len() as u64)?;
        let (base, _) = self.span(WEIGHTS_SPAN_ORDINAL)?;
        let leaves = chunk_leaves_parallel(bytes, leaf_threads());
        let node = write_tree_hash(bytes.len() as u64, &leaves)
            .map_err(|error| NvidiaRefusal::ModelManifest(error.to_string()))?;
        if hash_repr(&node)? != hash {
            return Err(NvidiaRefusal::ArtifactHashMismatch);
        }
        let tensor = &self.manifest.tensors[index];
        if let Some(at) =
            (0..leaves.len()).find(|at| tensor.chunks.get(first + at) != leaves.get(*at))
        {
            return Err(NvidiaRefusal::ModelChunkMismatch {
                tensor: tensor.name.clone(),
                leaf: (first + at) as u64,
            });
        }
        match sink {
            Some(sink) => sink(offset, bytes)?,
            None => self.place(base + offset, bytes)?,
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

    /// **The written metadata and the context that authenticates it**: the load's profile, its manifest and the source and
    /// binding its snapshot and manifest name.
    ///
    /// # Errors
    /// Metadata that is not all written, or as `read`.
    pub(crate) fn with_metadata<T>(
        &self,
        read: impl FnOnce(&ResidentMetadataContext<'_>, &[u8]) -> NvidiaResult<T>,
    ) -> NvidiaResult<T> {
        if self.metadata.is_empty() || !self.metadata_written.covers(0, self.metadata.len() as u64)
        {
            return Err(NvidiaRefusal::ModelManifest(format!(
                "the resident metadata is not complete: {} bytes were staged and the written \
                 extents do not cover them",
                self.metadata.len()
            )));
        }
        let to_hash = |value: &ContentHashRepr| {
            value
                .to_hash()
                .map_err(|_| NvidiaRefusal::ArtifactHashMismatch)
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
        let context = ResidentMetadataContext {
            profile: self.profile.ok_or_else(|| {
                NvidiaRefusal::NotComputed("a drafter image has no resident profile".to_owned())
            })?,
            manifest: Some(&self.manifest),
            admitted_source: &admitted_source,
            expected_model_snapshot: &expected_snapshot,
            expected_binding_schema: &expected_binding_schema,
        };
        read(&context, &self.metadata)
    }

    /// The metadata, decoded against the manifest and the load's own snapshot.
    fn decode_metadata(&self) -> NvidiaResult<ResidentMetadata> {
        let metadata = self.with_metadata(|context, metadata| {
            ResidentMetadata::decode(metadata, context)
                .map_err(|error| NvidiaRefusal::ModelManifest(error.to_string()))
        })?;
        // the resident metadata states no suppressed tokens (ABI 85): they are the load snapshot's alone
        let mut decoded = shape_repr(&metadata.shape);
        decoded.suppressed = self.snapshot.shape.suppressed;
        if decoded != self.snapshot.shape {
            return Err(NvidiaRefusal::ModelManifest(
                "the decoded resident metadata shape differs from the load snapshot".to_owned(),
            ));
        }
        if let Some(source) = metadata.sources.iter().find(|source| {
            !computes_in(
                self.profile.map_or("", |profile| profile.name),
                source.destination_encoding,
            )
        }) {
            return Err(NvidiaRefusal::NotComputed(format!(
                "source {} names destination encoding {}",
                source.name, source.destination_encoding
            )));
        }
        Ok(metadata)
    }

    /// Every constants tensor written and equal to the manifest's leaves, read back from the arena.
    fn check_constants(&self, arena: &A) -> NvidiaResult<()> {
        let (base, _) = self.span(CONSTANTS_SPAN_ORDINAL)?;
        for tensor in self
            .manifest
            .tensors
            .iter()
            .filter(|tensor| tensor.span == CONSTANTS_SPAN_ORDINAL)
        {
            let end = tensor.offset.checked_add(tensor.length).ok_or_else(|| {
                NvidiaRefusal::ModelManifest(format!(
                    "constants tensor {} ends past u64",
                    tensor.name
                ))
            })?;
            if !self.constants_written.covers(tensor.offset, end) {
                return Err(NvidiaRefusal::ModelManifest(format!(
                    "constants tensor {} was never written over [{}, {end})",
                    tensor.name, tensor.offset
                )));
            }
            let mut bytes =
                vec![0_u8; usize::try_from(tensor.length).map_err(|_| NvidiaRefusal::OutOfRange)?];
            arena.read_at(base + tensor.offset, &mut bytes)?;
            let leaves = chunk_leaves(&bytes);
            if let Some(leaf) = (0..tensor.chunks.len().max(leaves.len()))
                .find(|leaf| leaves.get(*leaf) != tensor.chunks.get(*leaf))
            {
                return Err(NvidiaRefusal::ModelChunkMismatch {
                    tensor: tensor.name.clone(),
                    leaf: leaf as u64,
                });
            }
        }
        Ok(())
    }

    /// **The load as its first weights write finds it**: the metadata decoded and the constants checked, as the seal
    /// finds them, over a copy of the constants span; the weights span holds nothing yet. A load whose metadata or
    /// constants are not all written is refused (they come before the first weights write).
    pub(crate) fn view(&self) -> NvidiaResult<NvidiaSealedModel<SpanBytes>> {
        if self.poisoned {
            return Err(NvidiaRefusal::ModelLoadPoisoned);
        }
        let metadata = self.decode_metadata()?;
        let shape = engine_shape(&shape_repr(&metadata.shape))
            .map_err(|refusal| NvidiaRefusal::NotComputed(refusal.to_string()))?;
        let weights_span = self.span(WEIGHTS_SPAN_ORDINAL)?;
        let constants_span = self.span(CONSTANTS_SPAN_ORDINAL)?;
        let arena = self
            .arena
            .as_ref()
            .ok_or(NvidiaRefusal::ModelLoadPoisoned)?;
        self.check_constants(arena)?;
        let mut bytes =
            vec![0_u8; usize::try_from(constants_span.1).map_err(|_| NvidiaRefusal::TooLarge)?];
        arena.read_at(constants_span.0, &mut bytes)?;
        Ok(NvidiaSealedModel {
            device: self.device,
            security: self.security,
            arena: SpanBytes {
                base: constants_span.0,
                bytes,
                arena_len: self.arena_bytes,
            },
            metadata,
            profile: self.profile.ok_or_else(|| {
                NvidiaRefusal::NotComputed("a drafter image has no resident profile".to_owned())
            })?,
            suppressed: self.snapshot.shape.suppressed.ids().to_vec(),
            shape,
            weights_span,
            constants_span,
        })
    }

    /// **The arena replaced before anything is written** (a load that will read its weights whole after all: a tensor
    /// group declared on it).
    pub(crate) fn replace_arena(&mut self, arena: A) -> NvidiaResult<()> {
        if arena.arena_len() < self.arena_bytes
            || !self.metadata_written.spans.is_empty()
            || !self.constants_written.spans.is_empty()
            || self.verified.iter().flatten().any(|verified| *verified)
        {
            return Err(NvidiaRefusal::NotComputed(
                "a load's arena is replaced only before its first write".to_owned(),
            ));
        }
        self.arena = Some(arena);
        Ok(())
    }

    /// The first weights leaf no write verified, by tensor name.
    fn unverified_leaf(&self) -> Option<(String, usize)> {
        self.verified
            .iter()
            .enumerate()
            .find_map(|(index, leaves)| {
                let leaf = leaves.iter().position(|verified| !verified)?;
                Some((self.manifest.tensors.get(index)?.name.clone(), leaf))
            })
    }

    /// **Finishes the load**: every weights leaf verified, every constants tensor written and equal
    /// to its leaves, the metadata decoded against the manifest and its shape one the engine runs.
    /// The first point at which anything may read the arena.
    pub(crate) fn seal(self) -> NvidiaResult<NvidiaSealedModel<A>> {
        if self.poisoned {
            return Err(NvidiaRefusal::ModelLoadPoisoned);
        }
        if let Some((tensor, leaf)) = self.unverified_leaf() {
            return Err(NvidiaRefusal::ModelManifest(format!(
                "weights leaf {leaf} of tensor {tensor} was never written"
            )));
        }
        let metadata = self.decode_metadata()?;
        let shape = engine_shape(&shape_repr(&metadata.shape))
            .map_err(|refusal| NvidiaRefusal::NotComputed(refusal.to_string()))?;
        // a voice's manifest may declare no weights span: an empty one at the arena's start
        let voice = self
            .profile
            .is_some_and(|profile| profile.name == NVIDIA_VOICE_PROFILE);
        let weights_span = match self.span(WEIGHTS_SPAN_ORDINAL) {
            Err(_) if voice => (0, 0),
            other => other?,
        };
        let constants_span = self.span(CONSTANTS_SPAN_ORDINAL)?;
        let arena = self
            .arena
            .as_ref()
            .ok_or(NvidiaRefusal::ModelLoadPoisoned)?;
        self.check_constants(arena)?;
        let Self {
            device,
            security,
            arena,
            profile,
            snapshot,
            ..
        } = self;
        Ok(NvidiaSealedModel {
            device,
            security,
            arena: arena.ok_or(NvidiaRefusal::ModelLoadPoisoned)?,
            metadata,
            profile: profile.ok_or_else(|| {
                NvidiaRefusal::NotComputed("a drafter image has no resident profile".to_owned())
            })?,
            suppressed: snapshot.shape.suppressed.ids().to_vec(),
            shape,
            weights_span,
            constants_span,
        })
    }
}

/// A sealed drafter image: its arena, every byte verified, and the drafter's shape.
pub(crate) struct SealedDraftImage<A: NvidiaArena> {
    pub(crate) device: u64,
    pub(crate) security: SecurityEnvelope,
    pub(crate) arena: A,
    pub(crate) shape: DraftShape,
    /// `(arena offset, length)` of the image.
    pub(crate) image: (u64, u64),
}

/// What a drafter's image holds, as its metadata says.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum DraftShape {
    /// A DFlash drafter, and how it holds its projections (interleaved `Q8_0`, or a GGUF drafter's `Q4_K` blocks, ADR-0012
    /// amendment of 2026-12-19).
    DFlash(
        tenta_execution_artifact::DFlashShape,
        tenta_execution_artifact::DFlashEncoding,
    ),
    /// The prediction head of NemoChonk Nano, each tensor as its file stores it.
    NanoHead(tenta_execution_artifact::NanoMtpHead),
}

impl DraftShape {
    /// The shape that the metadata of a drafter of this profile declares.
    ///
    /// # Errors
    /// Metadata of no such drafter, or a profile version that its image does not load under.
    fn of(
        profile: &tenta_execution_artifact::ProfileDescriptor,
        metadata: &[u8],
    ) -> NvidiaResult<Self> {
        let malformed = |error: tenta_execution_artifact::ExecutionArtifactRefusal| {
            NvidiaRefusal::ModelManifest(error.to_string())
        };
        if tenta_execution_artifact::is_nano_mtp_profile(&profile.name, profile.version) {
            let head = tenta_execution_artifact::NanoMtpHead::decode(metadata);
            return head.map(Self::NanoHead).map_err(malformed);
        }
        let (shape, projections) =
            tenta_execution_artifact::decode_dflash_image_shape(metadata).map_err(malformed)?;
        if profile.version
            != tenta_execution_artifact::dflash_image_profile_version(&shape, projections)
        {
            return Err(NvidiaRefusal::ModelManifest(
                "the drafter's profile version is not the one its image loads under".to_owned(),
            ));
        }
        Ok(Self::DFlash(shape, projections))
    }

    /// The code that a tensor of the image has at its destination.
    fn encoding(&self) -> u32 {
        match self {
            Self::DFlash(_, projections) => projections.image_encoding(),
            Self::NanoHead(head) => head.encoding(),
        }
    }
}

impl<A: NvidiaArena> NvidiaModelLoad<A> {
    /// **Finishes a drafter's load**: every weights leaf verified, the shape decoded from the metadata ([`DraftShape::of`];
    /// `TFDFSH06` names a GGUF drafter's `Q4_K` blocks), and every weights tensor's destination code the image's own.
    pub(crate) fn seal_drafter(self) -> NvidiaResult<SealedDraftImage<A>> {
        if self.poisoned || self.profile.is_some() {
            return Err(NvidiaRefusal::ModelLoadPoisoned);
        }
        if let Some((tensor, leaf)) = self.unverified_leaf() {
            return Err(NvidiaRefusal::ModelManifest(format!(
                "weights leaf {leaf} of tensor {tensor} was never written"
            )));
        }
        if self.metadata.is_empty() || !self.metadata_written.covers(0, self.metadata.len() as u64)
        {
            return Err(NvidiaRefusal::ModelManifest(
                "the drafter's shape metadata is not complete".to_owned(),
            ));
        }
        let shape = DraftShape::of(&self.manifest.profile, &self.metadata)?;
        if let Some(tensor) = self.manifest.tensors.iter().find(|tensor| {
            tensor.span == WEIGHTS_SPAN_ORDINAL && tensor.encoding != shape.encoding()
        }) {
            return Err(NvidiaRefusal::ModelManifest(format!(
                "drafter tensor {} names destination encoding {}, not its image's {}",
                tensor.name,
                tensor.encoding,
                shape.encoding()
            )));
        }
        let image = self.span(WEIGHTS_SPAN_ORDINAL)?;
        let Self {
            device,
            security,
            arena,
            ..
        } = self;
        Ok(SealedDraftImage {
            device,
            security,
            arena: arena.ok_or(NvidiaRefusal::ModelLoadPoisoned)?,
            shape,
            image,
        })
    }
}

/// The absolute arena offset of span `ordinal` of `manifest`, and its length.
pub(crate) fn span_of(manifest: &ExecutionManifest, ordinal: u32) -> NvidiaResult<(u64, u64)> {
    manifest
        .spans
        .iter()
        .find(|span| span.ordinal == ordinal)
        .map(|span| (span.arena_offset, span.length))
        .ok_or_else(|| {
            NvidiaRefusal::ModelManifest(format!("the manifest declares no span {ordinal}"))
        })
}

#[cfg(test)]
#[path = "model_load_tests.rs"]
mod tests;
