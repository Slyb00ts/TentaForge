// =============================================================================
// File: encoder_load.rs
// Description: Verified resident CPU model loads and workspaces under the unified ledger, with direct immutable Q8 writes, original profile authority, fallible private buffers and exact owned release.
// Example: begin(&mut backend, device, &context, &snapshot, &policy, &artifact.hash, bytes)?;
// =============================================================================

use crate::capability::ENCODER_WINDOW;
use crate::encoder::{CpuEncoderProgram, CpuEncoderScratch};
use crate::error::CpuRefusal;
use crate::executor::CpuBackend;
use crate::memory_budget::{ChargeClass, charge};
use std::collections::BTreeMap;
use std::sync::Arc;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::refusal::{
    DeviceRefusalRecord, InputKinds, PartAnswer, ReasonRule, RefusalClass, room_word_class,
};
use tenta_device::plugin::repr::{
    ContentHashRepr, DeviceHandle, ModelArtifactLoadCapabilityRepr, ModelHandle,
    ModelLoadContextRepr, ModelLoadHandle, ModelLoadWorkspacePairRepr, ModelSnapshotRepr,
    ProfileRefRepr, RefusalReasonRepr as Reason, SecurityEnvelope, SourceOperationContext,
    WorkspaceCapacityRepr, WorkspaceHandle, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, COMPONENT_CONSTANTS, COMPONENT_METADATA,
    COMPONENT_WEIGHTS, ExecutionManifest, LeafLedger, MAX_RESIDENT_PROFILE_METADATA_BYTES,
    ResidentMetadata, ResidentMetadataContext, ResidentProfile, ResidentProfileKind, chunk_hash,
    chunk_leaves, resident_profiles,
};

use tenta_device::plugin::repr::ModelShapeRepr;

/// What the prepared tiles leave of the ledger beyond the unchanged pool: the ordinary buffers of the host's steps (a start that took the last megabyte failed its step payload).
const PREPARED_MARGIN_BYTES: u64 = 256 << 20;

/// **What a resident refusal crosses C as**: a class of the one refusal layer
/// (`tenta_device::plugin::refusal`, ADR-0069 step 1), or an engine that panicked inside a word the
/// backend caught after it put every seat the word named back where it stands (`PANIC`, which is no
/// refusal class: the word did not refuse, it broke).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResidentClass {
    Refusal(RefusalClass),
    Panic,
}

impl ResidentClass {
    /// The status the class crosses as.
    #[must_use]
    pub(crate) const fn status(self) -> Status {
        match self {
            Self::Refusal(class) => class.status(),
            Self::Panic => Status::PANIC,
        }
    }
}

/// The contract's whole sentence for a wait on a transfer in flight (group 39, `OTHER`).
pub(crate) const TRANSFER_IN_FLIGHT: &str = "a step is in flight: a-transfer-in-flight";

/// The contract's whole sentence for a wait on another step of the executable (group 39, `OTHER`).
pub(crate) const STEP_IN_FLIGHT: &str = "a step is in flight: a-step-in-flight";

/// **A refusal of a resident word**: what it crosses as, how its group 39 code is found and its
/// sentence, which is the record's detail and its `Display`.
#[derive(Debug)]
pub(crate) struct CpuResidentError {
    pub class: ResidentClass,
    pub rule: ReasonRule,
    pub reason: String,
}

impl std::fmt::Display for CpuResidentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason)
    }
}

impl CpuResidentError {
    /// A refusal of `class` whose code its sentence's words name, else `OTHER`.
    pub(crate) fn refused(class: RefusalClass, reason: impl Into<String>) -> Self {
        Self {
            class: ResidentClass::Refusal(class),
            rule: ReasonRule::Worded(Reason::OTHER),
            reason: reason.into(),
        }
    }
    pub(crate) fn invalid(reason: impl Into<String>) -> Self {
        Self::refused(RefusalClass::Invalid, reason)
    }
    pub(crate) fn busy(reason: impl Into<String>) -> Self {
        Self::refused(RefusalClass::Busy, reason)
    }
    /// **A wait on a transfer in flight** (a spill job of the key/value pool still landing): `BUSY`, its group 39
    /// record the contract's whole sentence under `OTHER` (`tenta-device`'s doc of `acquire_seat`), which the host
    /// matches whole and never by prefix. The job's own detail stays out of the record.
    pub(crate) fn transfer_in_flight() -> Self {
        Self {
            class: ResidentClass::Refusal(RefusalClass::Busy),
            rule: ReasonRule::Fixed(Reason::OTHER),
            reason: TRANSFER_IN_FLIGHT.to_owned(),
        }
    }
    /// **A wait on another step of the executable** (a second ticket while one is live, the declared
    /// `max_in_flight` 1): `BUSY`, its group 39 record the contract's whole sentence under `OTHER`, so no record
    /// that stood before (a `MEMORY` shortage) is read as this word's want for room.
    pub(crate) fn step_in_flight() -> Self {
        Self {
            class: ResidentClass::Refusal(RefusalClass::Busy),
            rule: ReasonRule::Fixed(Reason::OTHER),
            reason: STEP_IN_FLIGHT.to_owned(),
        }
    }
    /// **A caller's call the ticket book refuses** (`INVALID`): the record set to `NONE`, as every caller's error.
    pub(crate) fn invalid_unrecorded(reason: impl Into<String>) -> Self {
        Self {
            class: ResidentClass::Refusal(RefusalClass::Invalid),
            rule: ReasonRule::NoRecord,
            reason: reason.into(),
        }
    }
    /// `UNSUPPORTED`, only where a word may answer it: a load whose profile, plan or figures this
    /// backend does not serve.
    pub(crate) fn unsupported(reason: impl Into<String>) -> Self {
        Self::refused(RefusalClass::Unsupported, reason)
    }
    /// **A refusal of a later part of a word over several seats' parts** (a prefill's chunk after
    /// an earlier one ran): the shared rule ([`RefusalClass::of_a_word_over_parts`]), which makes
    /// the word `PARTIAL` (a panic too); its code is found as the refusal's was.
    #[must_use]
    pub(crate) fn after_a_part_ran(self) -> Self {
        let partial = match self.class {
            ResidentClass::Refusal(class) => {
                class.of_a_word_over_parts(true) == PartAnswer::Partial
            }
            ResidentClass::Panic => true,
        };
        if partial {
            Self {
                class: ResidentClass::Refusal(RefusalClass::Partial),
                ..self
            }
        } else {
            self
        }
    }
    /// An engine that panicked inside a word and was caught (`PANIC`), every seat it named put back.
    pub(crate) fn panicked(reason: &str) -> Self {
        Self {
            class: ResidentClass::Panic,
            rule: ReasonRule::Fixed(Reason::OTHER),
            reason: reason.to_owned(),
        }
    }
    /// The caller's security context or association: `DENIED`, the device's record left as it was.
    pub(crate) fn denied() -> Self {
        Self {
            class: ResidentClass::Refusal(RefusalClass::Denied),
            rule: ReasonRule::NoRecord,
            reason: "CPU resident association or security".to_owned(),
        }
    }
    /// The status this refusal crosses as.
    #[must_use]
    pub(crate) const fn status(&self) -> Status {
        self.class.status()
    }
    /// **Notes this refusal on the device's group 39 record** by the shared rule: its own record
    /// where it is a reason, `NONE` for a caller's error, the standing record left only by a
    /// refusal whose rule keeps it. Answers whether the record was written. Nothing is
    /// allocated: the sentence is written straight into the record's buffer.
    pub(crate) fn note_on(&self, record: &mut DeviceRefusalRecord) -> bool {
        match self.rule {
            // the shared rule: a refused word always sets the record, so a refusal with none of
            // its own sets NONE; only one that keeps the standing record leaves it
            ReasonRule::NoRecord => {
                record.clear();
                false
            }
            ReasonRule::KeepsStandingRecord => false,
            ReasonRule::Fixed(code) => {
                record.note_code(code, &self.reason);
                true
            }
            ReasonRule::Worded(fallback) => {
                record.note_text(fallback, &self.reason);
                true
            }
        }
    }
}

impl From<CpuRefusal> for CpuResidentError {
    fn from(refusal: CpuRefusal) -> Self {
        Self {
            class: ResidentClass::Refusal(refusal.refusal_class()),
            rule: refusal.reason_rule(),
            reason: refusal.to_string(),
        }
    }
}

fn artifact(reason: impl std::fmt::Display) -> CpuResidentError {
    CpuResidentError::invalid(reason.to_string())
}

fn buffer<T: Default + Clone>(length: usize) -> Result<Vec<T>, CpuResidentError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(length)
        .map_err(|error| CpuResidentError::busy(error.to_string()))?;
    result.resize(length, T::default());
    Ok(result)
}

/// **Why the CPU backend refuses the routed-stream profile, by name** (ADR-0068 section 13.4):
/// profile `qwen4-exp` (kind 14), schedule class 5 and a shape with a residual-stream block have
/// no engine here until the CPU's own slice lifts the refusal.
pub(crate) fn stream_refusal() -> CpuResidentError {
    use tenta_device::plugin::repr::stream_profile;
    CpuResidentError::unsupported(format!(
        "the {} profile (resident profile kind {}, schedule class {}, a shape with a \
         residual-stream block; ADR-0068) has no engine in the CPU backend yet",
        stream_profile::NAME,
        stream_profile::KIND,
        stream_profile::SCHEDULE_CLASS
    ))
}

fn profile(reference: &ProfileRefRepr) -> Result<&'static ResidentProfile, CpuResidentError> {
    reference.admit().map_err(artifact)?;
    if reference.name().map_err(artifact)? == tenta_device::plugin::repr::stream_profile::NAME {
        return Err(stream_refusal());
    }
    let profile = resident_profiles()
        .map_err(artifact)?
        .iter()
        .find(|profile| {
            let Ok(body) = ContentHashRepr::of(&profile.body_hash) else {
                return false;
            };
            let Ok(schema) = ContentHashRepr::of(&profile.schema_ref) else {
                return false;
            };
            ProfileRefRepr::new(profile.name, profile.version, body, schema)
                .is_ok_and(|known| known == *reference)
        })
        .ok_or_else(|| CpuResidentError::invalid("CPU profile is not registered"))?;
    let kind = profile.decode_body().map_err(artifact)?.profile_kind;
    if !computes(kind) {
        return Err(CpuResidentError::unsupported(format!(
            "CPU resident consumer computes only kind0, kind3, kind4, kind5, kind6, kind8, kind9, kind10, kind15 and kind16, not the profile {}",
            profile.name
        )));
    }
    Ok(profile)
}

/// **The profile kinds a CPU resident load computes**: the text encoders, Whisper, the vision tower, the hybrid and the
/// dense decoder, the Piper voice, the post-norm cross-encoder and Gemma 4's text decoder (the CPU oracle of the ADR-0016
/// amendment of 2026-12-02, on the dense decoder's seats).
const fn computes(kind: ResidentProfileKind) -> bool {
    matches!(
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
    )
}

/// **The kind of the registered profile `manifest` names**, where a CPU resident load computes it ([`computes`]); `None`
/// for a profile the registry does not hold or the CPU does not load. For pricing (ABI 57): it admits nothing.
pub(crate) fn manifest_profile_kind(manifest: &ExecutionManifest) -> Option<ResidentProfileKind> {
    let named = &manifest.profile;
    resident_profiles()
        .ok()?
        .iter()
        .find(|profile| {
            profile.name == named.name
                && profile.version == named.version
                && profile.body_hash == named.body_hash
                && profile.schema_ref == named.schema_ref
        })?
        .decode_body()
        .ok()
        .map(|body| body.profile_kind)
        .filter(|kind| computes(*kind))
}

pub(crate) fn decoder_binding() -> Result<BindingSchemaExpectation, CpuResidentError> {
    use tenta_plan::binding::{BindingSchema, BindingSchemaId, BindingSchemaVersion};
    let schema = BindingSchema::seal(
        BindingSchemaId::new("decode-v1").map_err(artifact)?,
        BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .map_err(artifact)?;
    Ok(BindingSchemaExpectation {
        id: schema.id().as_str().to_owned(),
        version: schema.version().get(),
        hash: schema.canonical_hash().clone(),
    })
}

pub(crate) fn capability(
    reference: &ProfileRefRepr,
) -> Result<ModelArtifactLoadCapabilityRepr, CpuResidentError> {
    let kind = profile(reference)?
        .decode_body()
        .map_err(artifact)?
        .profile_kind;
    let mut registry = [0; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS];
    if matches!(
        kind,
        ResidentProfileKind::Qwen3Dense | ResidentProfileKind::GemmaEmbedding2
    ) {
        let (word, bit) = tenta_core_types::encoding_code::registry_capability_bit(
            tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT,
        )
        .ok_or_else(|| CpuResidentError::invalid("CPU affine registry destination"))?;
        registry[word] |= 1 << bit;
    }
    // The Gemma text encoder also reads the K-quant files' blocks: `Q4_K` as the raw row-major
    // embedding (3) and interleaved (7), `Q6_K` (8) and, in the registry's words, `Q5_K` (121).
    // The dense `qwen3` profile names exactly two K-quant rows, `Q6_K` (8, the embedding and tied
    // head included) and `Q5_K` (121), and the same decoder reads them (a Q5_K_M Jina or Qwen3
    // reranker file); it names no `Q4_K` row, so none is advertised. The Llama bidirectional
    // profile names `Q8_0` alone.
    let mut supported_encodings = (1 << 0) | (1 << 6);
    if matches!(
        kind,
        ResidentProfileKind::GemmaEmbedding2 | ResidentProfileKind::Qwen3Dense
    ) {
        supported_encodings |= 1 << 8;
        if kind == ResidentProfileKind::GemmaEmbedding2 {
            supported_encodings |= (1 << 3) | (1 << 7);
        }
        let (word, bit) = tenta_core_types::encoding_code::registry_capability_bit(
            tenta_core_types::encoding_code::Q5_K_RESIDENT,
        )
        .ok_or_else(|| CpuResidentError::invalid("CPU Q5_K registry destination"))?;
        registry[word] |= 1 << bit;
    }
    // Whisper's planes are fp16 row-major (2) and its constants F32 (0), on the speech schedule
    // (class 2, ADR-0016 amendment of 2026-10-27).
    let whisper = crate::whisper_resident::is_whisper(kind);
    if whisper {
        supported_encodings = (1 << 0) | (1 << 2);
    }
    // The vision tower's planes are `BF16` row-major as stored (1) and its constants F32 (0), on
    // the Whisper encoder's schedule (class 2, ADR-0016 amendment of 2026-11-01). Only the BF16
    // mmproj is a source of this profile version: a `Q8_0` or `F16` matrix is no destination here.
    let vision = crate::vision_resident::is_vision(kind);
    if vision {
        supported_encodings = (1 << 0) | (1 << 1);
    }
    // The Qwen3.5 hybrid (TF-P02-104 slice 1) reads its resident blocks interleaved as the producer
    // lays them for every backend: `Q8_0` steps (6), `Q4_K` (7), `Q6_K` (8) and, in the registry's
    // words, `Q5_K` (121); its norms and recurrence constants are F32 (0). Mixed schedule, class 1.
    if crate::hybrid_resident::is_hybrid(kind) {
        supported_encodings = (1 << 0) | (1 << 6) | (1 << 7) | (1 << 8);
        let (word, bit) = tenta_core_types::encoding_code::registry_capability_bit(
            tenta_core_types::encoding_code::Q5_K_RESIDENT,
        )
        .ok_or_else(|| CpuResidentError::invalid("CPU Q5_K registry destination"))?;
        registry = [0; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS];
        registry[word] |= 1 << bit;
    }
    // The dense decoder (Bielik, profile kind 0) reads its planes row-major as the producer lays them: `Q4_K` (3) and `Q6_K` (4); its norms are F32 (0), on the dense
    // schedule (class 0).
    let dense = crate::dense_resident::is_dense(kind);
    if dense {
        supported_encodings = (1 << 0) | (1 << 3) | (1 << 4);
        registry = [0; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS];
    }
    // Gemma 4's text decoder (kind 16) keeps every tensor in its file's encoding: `F32` (0), `F16` (2), `Q6_K` (4) and,
    // in the registry's words, `Q4_0` (108); on the mixed schedule (class 1).
    let gemma4 = kind == ResidentProfileKind::Gemma4Text;
    if gemma4 {
        supported_encodings = (1 << 0) | (1 << 2) | (1 << 4);
        let (word, bit) = tenta_core_types::encoding_code::registry_capability_bit(
            tenta_core_types::encoding_code::Q4_0_SOURCE,
        )
        .ok_or_else(|| CpuResidentError::invalid("CPU Q4_0 registry source"))?;
        registry[word] |= 1 << bit;
    }
    // A Piper voice's constants are F32 (0) alone, on the voice schedule (class 3, ADR-0016 amendment of 2026-11-01).
    let voice = kind == ResidentProfileKind::PiperVits;
    if voice {
        supported_encodings = 1 << 0;
        registry = [0; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS];
    }
    // The post-norm cross-encoder (profile kind 15, ADR-0043 amendment of 2026-12-01) keeps every tensor `F32` as
    // released (0), its matrices in the weights span and its vectors constants, on the encoders' schedule (class 1).
    if crate::post_norm_resident::is_post_norm(kind) {
        supported_encodings = 1 << 0;
        registry = [0; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS];
    }
    Ok(ModelArtifactLoadCapabilityRepr {
        struct_size: std::mem::size_of::<ModelArtifactLoadCapabilityRepr>(),
        profile: *reference,
        manifest_version: ModelArtifactLoadCapabilityRepr::MANIFEST_VERSION,
        supported_encodings,
        supported_schedule_classes: if voice {
            1 << 3
        } else if dense && !gemma4 {
            1 << 0
        } else if whisper || vision {
            1 << 2
        } else {
            1 << 1
        },
        max_chunk_bytes: ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES,
        supported_registry_encodings: registry,
        // ABI 36 (ADR-0064): the host holds every row of a plugin that declares the group to state the figures (`declares_async_step`
        // must equal the declaration); the seat models complete a step inside the enqueue (`crate::async_step`), one ticket live on an
        // executable, and the one-shot encoders state the same bound for a word they are never asked.
        max_in_flight: 1,
        max_in_flight_per_seat: 1,
    })
}

pub(crate) struct CpuResidentLoad {
    pub device: u64,
    pub security: SecurityEnvelope,
    pub incarnation: u64,
    pub source: SourceOperationContext,
    committed: BTreeMap<(u32, u64), (usize, ContentHashRepr)>,
    pub workspace: u64,
    pub model: Option<u64>,
    pub snapshot: ModelSnapshotRepr,
    pub manifest: ExecutionManifest,
    profile: &'static ResidentProfile,
    pub policy: WorkspacePolicyRepr,
    pub positions: usize,
    pub working_positions: usize,
    pub weights: Arc<Vec<u8>>,
    pub constants: Vec<u8>,
    constant_written: Vec<u8>,
    metadata: Vec<u8>,
    metadata_written: Vec<u8>,
    weights_verified: LeafLedger,
    pub program: Option<Arc<CpuEncoderProgram>>,
    /// The request scratches a text encoder holds (ADR-0016 amendment of 2026-11-05): [`crate::encoder_sizing::request_scratches`] of them, one taken by each request for its encode.
    pub scratches: Vec<CpuEncoderScratch>,
    /// The sealed speech model of a `whisper-encoder-decoder` load (TF-P02-118), read in place
    /// from `weights`; `program` stays absent for it.
    pub whisper: Option<Arc<crate::whisper_engine::WhisperModel>>,
    /// The sealed Piper voice of a `piper-vits` load (ABI 35 group 34): no seat and no executable, the tensors rebuilt from the constants at the seal.
    pub voice: Option<Arc<crate::piper_voice::VoiceModel>>,
    /// One self cache and cross region a policy seat, allocated at the seal.
    pub speech_seats: Vec<Option<crate::whisper_engine::WhisperSeat>>,
    /// The sealed vision tower of a `qwen3vl-vision-tower` load (ADR-0065), its planes read in
    /// place from `weights`; `program` stays absent for it.
    pub vision: Option<Arc<crate::vision_engine::VisionModel>>,
    /// A tower seat a policy seat: its range of the one pool, its rows and windows (no buffer).
    pub vision_seats: Vec<Option<crate::vision_engine::CpuVisionSeat>>,
    /// The tower's one row pool and one working window, shared by every seat, allocated at the
    /// seal and charged once (the encoder cache of vLLM: one fixed budget, none a seat).
    pub vision_store: Option<crate::vision_engine::VisionStore>,
    /// The sealed post-norm cross-encoder of a `post-norm-encoder` load (profile kind 15), its planes read in place from
    /// `weights`; `program` stays absent for it.
    pub post_norm: Option<Arc<crate::post_norm_engine::PostNormModel>>,
    /// The sealed program of a `qwen35-hybrid` load (TF-P02-104 slice 1), its planes read in place
    /// from `weights`; `program` stays absent for it.
    pub hybrid: Option<Arc<crate::hybrid_engine::HybridProgram>>,
    /// One seat (attention caches, recurrent states and windows, working buffers) a policy seat,
    /// allocated at the seal.
    pub hybrid_seats: Vec<Option<crate::hybrid_engine::HybridSeat>>,
    /// The sealed program of a dense decoder load (`DenseNative`, TF-P02-104 text generation), its planes read in place from `weights`.
    pub dense: Option<Arc<crate::dense_engine::DenseProgram>>,
    /// The dense decoder's seats, by seat id; a seat is allocated exactly while its id is held (group 38).
    pub dense_seats: Vec<Option<crate::dense_engine::DenseSeat>>,
    /// **The decoder's key/value pool** (a hybrid's or a dense one's, ADR-0069 B3): one key and one value arena an
    /// attention layer in blocks of sixteen positions, handed out by the shared seat pool's table; every seat of the load,
    /// a spare's included, holds a record of it. Made at the seal with nothing backed; `None` for every other family.
    pub kv_pool: Option<Arc<crate::kv_arena::CpuKvArenas>>,
    /// **The directory the load makes its own unnamed disk files in** (group 46 `set_disk_directory`, ABI 66): set
    /// once, before the first chunk; `None` for a load told none.
    pub disk_directory: Option<std::path::PathBuf>,
    /// **The pool's key/value disk tier** (plan role 21 `kv-disk-store`, ADR-0069 B3 step 2): the pool's store of disk
    /// slots, its file in `disk_directory`, the shared host copy queue and job table; made at the seal where the plan
    /// named the role, `None` otherwise.
    pub kv_tier: Option<crate::kv_tier::CpuKvTier>,
    /// **Why the load cannot serve one request of its whole window from `P` and its room** (a one-budget hybrid's,
    /// `hybrid_resident::whole_window_refusal`, read at the begin): the refusal owed to a plan that names no key/value
    /// disk store, answered by the plan word and again by the seal; `None` for a load that can, and for every other
    /// family (their begins refuse it themselves).
    pub window_owed: Option<String>,
    /// Whole hybrid seats swapped out to host memory (ADR-0055), by the host's handle, and the bytes
    /// the host lets them hold (`set_prefix_store_budget`).
    pub hybrid_parked: BTreeMap<u64, crate::hybrid_words::ParkedHybridSeat>,
    pub hybrid_park_budget: u64,
    /// The prefixes published for sharing (ABI 26 group 28 on a hybrid): a copy of the seat at exactly the handle's positions, by the host's handle, and the host bytes the
    /// store may hold (ABI 27 group 29, `set_snapshot_budget`).
    pub hybrid_published: BTreeMap<u64, crate::hybrid_words::PublishedPrefix>,
    pub snapshot_budget: u64,
    /// The compute-precision plan (ADR-0050) the load was given, once, before its first chunk.
    pub precision: Option<crate::precision::EncoderPrecision>,
    /// **The vision tower load a `qwen35-hybrid` reads image rows from** (ABI 38 `attach_tower`):
    /// text seat `s` takes the rows tower seat `s` holds. Forgotten when either model is released.
    pub tower: Option<u64>,
    /// The seat ids `acquire_seat` has taken (ABI 41 group 38) and `retire_seat` has not given back; a hybrid's seat is allocated exactly while its id is here.
    pub acquired: Vec<bool>,
    pub claimed: Vec<bool>,
    pub promises: Vec<usize>,
    pub held: Vec<usize>,
    pub occupancy: Vec<u64>,
    pub before_available: u64,
    pub model_reserved: u64,
    pub workspace_reserved: u64,
    pub model_backed: u64,
    /// **The part of `model_reserved` that is a second layout of the weights** (the memory contract's C1.1; the line's
    /// `weights_prepared`): a text encoder's prepared Q8 tiles' promise (ADR-0016 amendment of 2026-11-05), or a Whisper
    /// load's 8-bit encoder planes (owner decision of 2026-11-06); backed with the model at the seal, `0` for a model without one.
    pub prepared_charge: u64,
    /// What that layout would take whole (`0` for a model without one): a text encoder's seal grows `prepared_charge` toward
    /// it with the decoded-plane scratch an integer-only model does not need; a Whisper load's is its planes, promised whole.
    pub prepared_wanted: u64,
    pub arena_charge: u64,
    pub workspace_backed: u64,
    pub model_released: bool,
    pub workspace_released: bool,
    poisoned: bool,
    /// **This workspace's account of the CPU device's one byte budget** (ABI 50, the memory plan's A12): `Some` exactly
    /// under `POOL_ONE_BUDGET`, joined at the begin (`seat_lifecycle::join_device_budget`), every record of `P` the load
    /// holds a grant of it; dropped with the workspace, which gives every record and every hold back to the device.
    pub budget_account: Option<std::sync::Arc<tenta_cache::device_ledger::Account>>,
    /// **The part of `workspace_reserved` that is records of the device's one byte budget `P`** (ABI 50, A12; ADR-0069
    /// step 2a): a text encoder's running requests' caches and every made one-budget seat's record. They are the load's
    /// `Pool` account's (mapped, or granted at the begin and mapped at the seal, [`Self::loading_records`]) and nothing
    /// else of the device's ledger; the rest of the workspace is its `Fixed` account's.
    pub pool_reserved: u64,
    /// The part of `workspace_backed` those records back.
    pub pool_backed: u64,
    /// **A text encoder's caches granted in `P` at its begin, mapped at its seal** (ADR-0069 step 2a): pending, so
    /// counted among the device's unbacked promises until the seal; given back with the load where it is aborted or its
    /// seal refused.
    pub loading_records: Option<crate::seat_lifecycle::HeldGrant>,
    /// **Each made one-budget seat's record past what its allocation backs** (ADR-0069 step 2a): the seat's charge less
    /// its buffers (its products' tiles, the worker's peak), granted in `P` with the record and kept pending for the
    /// seat's life, so every other request of the device is held beside the room the seat's passes will take; given
    /// back first when the seat is freed. By seat id.
    pub seat_unbacked: BTreeMap<usize, crate::seat_lifecycle::HeldGrant>,
    /// **The seats' records, as the shared record pools keep them** (ADR-0069 step 4, `tenta_pool_runtime::records`):
    /// which seat id owns which record slot of the `States` table, which free slots still hold memory (spares), and the
    /// order a trim and a give-back take them in. A seat made on demand is one `State` record, the whole seat.
    pub records: tenta_pool_runtime::PoolRecords,
    /// **The spare records' buffers, by record slot**: a seat that holds nothing gives its record back as a spare, which
    /// keeps its buffers and its charge until another seat of the workspace takes it (moved and zeroed) or a trim or a
    /// give-back frees it.
    pub spare_seats: BTreeMap<u32, crate::seat_lifecycle::SpareSeat>,
}

impl CpuResidentLoad {
    /// **The workspace's charge in the device's `Fixed` account**: reserved and backed, the records of `P` aside.
    pub(crate) const fn workspace_fixed(&self) -> (u64, u64) {
        (
            self.workspace_reserved.saturating_sub(self.pool_reserved),
            self.workspace_backed.saturating_sub(self.pool_backed),
        )
    }
}

pub(crate) struct CpuResidentAck {
    security: SecurityEnvelope,
    incarnation: u64,
    source: SourceOperationContext,
    workspace: u64,
    aborted: bool,
    pub charge: u64,
    /// The account the acknowledgement's page was kept in: the bookkeeping promise it came out of.
    pub class: ChargeClass,
}

#[derive(Default)]
pub(crate) struct CpuResidentState {
    pub loads: BTreeMap<u64, CpuResidentLoad>,
    pub retired: BTreeMap<u64, CpuResidentAck>,
    pub models: BTreeMap<u64, u64>,
    pub workspaces: BTreeMap<u64, u64>,
    pub executables: BTreeMap<u64, crate::encoder_runtime::CpuEncoderExecutable>,
    pub installations: BTreeMap<u64, SourceOperationContext>,
}

impl std::fmt::Debug for CpuResidentState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuResidentState")
            .field("loads", &self.loads.len())
            .field("models", &self.models.len())
            .finish()
    }
}

impl CpuResidentLoad {
    /// The allocated bytes of the constants' coverage map (a test's view of a private field).
    #[cfg(test)]
    pub(crate) fn constant_written_capacity(&self) -> usize {
        self.constant_written.capacity()
    }

    /// **The record one seat of this load draws from `P` under one budget** (ABI 50, the memory contract's C2.2): a
    /// decoder's seat (its caches, working buffers and, for a hybrid, its workers' peak) or, under one budget, a Whisper
    /// seat, at the load's window, from the snapshot and the manifest, so it is known before the seal: the figure the begin
    /// held to `P` (`seat_lifecycle::admit_one_seat`) and the one each made seat is granted. Zero for a load whose seats
    /// are no records (a text encoder's records are its begin's, a voice and a tower hold none).
    ///
    /// # Errors
    ///
    /// `INVALID` where the figures overflow or the shape is not the family's.
    pub(crate) fn one_seat_record(&self) -> Result<u64, CpuResidentError> {
        let kind = self.profile.decode_body().map_err(artifact)?.profile_kind;
        let page = crate::placement::page_bytes();
        if crate::hybrid_resident::is_hybrid(kind) {
            let (widths, layers, attention_layers) =
                crate::hybrid_resident::declared(&self.snapshot)?;
            return crate::hybrid_resident::workspace_charge(
                &widths,
                layers,
                attention_layers,
                self.positions,
                1,
                page,
            );
        }
        if crate::dense_resident::is_dense(kind) {
            let widths = crate::dense_resident::declared_shape(&self.snapshot.shape)?;
            return crate::dense_resident::workspace_charge(
                &widths,
                self.positions as u64,
                1,
                page,
            );
        }
        if crate::whisper_resident::is_whisper(kind)
            && crate::placement::pool_mode(&self.policy) == crate::placement::PoolMode::OneBudget
        {
            let geometry = crate::whisper_resident::ManifestGeometry::of(&self.manifest)?;
            return crate::whisper_resident::workspace_charge(
                &geometry,
                self.positions as u64,
                1,
                page,
            );
        }
        Ok(0)
    }

    /// **The record of the one seat a request is served with**: [`Self::one_seat_record`], or, where the plan names a
    /// key/value disk store (`tiered`: a hybrid's or a dense decoder's), the seat at the tier's floor
    /// (`hybrid_resident::floor_seat`, `dense_resident::floor_seat`), the rest of its window being the tier's.
    ///
    /// # Errors
    ///
    /// As [`Self::one_seat_record`].
    pub(crate) fn served_seat_record(&self, tiered: bool) -> Result<u64, CpuResidentError> {
        let whole = self.one_seat_record()?;
        let kind = self.profile.decode_body().map_err(artifact)?.profile_kind;
        if tiered && crate::dense_resident::is_dense(kind) {
            let widths = crate::dense_resident::declared_shape(&self.snapshot.shape)?;
            return Ok(crate::dense_resident::floor_seat(
                &widths,
                self.positions as u64,
                crate::placement::page_bytes(),
            )?
            .min(whole));
        }
        if !tiered || !crate::hybrid_resident::is_hybrid(kind) {
            return Ok(whole);
        }
        let (widths, layers, attention_layers) = crate::hybrid_resident::declared(&self.snapshot)?;
        Ok(crate::hybrid_resident::floor_seat(
            &widths,
            layers,
            attention_layers,
            self.positions as u64,
            crate::placement::page_bytes(),
        )?
        .min(whole))
    }

    /// Whether the load is sealed: an encoder program, a speech model, a vision tower or a hybrid
    /// program is published.
    pub(crate) const fn sealed(&self) -> bool {
        self.program.is_some()
            || self.whisper.is_some()
            || self.voice.is_some()
            || self.vision.is_some()
            || self.post_norm.is_some()
            || self.hybrid.is_some()
            || self.dense.is_some()
    }
}

impl CpuResidentState {
    pub(crate) fn device_holds(&self, device: u64) -> bool {
        self.loads.values().any(|load| load.device == device)
    }
}

pub(crate) fn own_device(
    backend: &CpuBackend,
    device: DeviceHandle,
    context: &ModelLoadContextRepr,
    function: GroupFunction,
) -> Result<u64, CpuResidentError> {
    context.admit(function).map_err(artifact)?;
    backend.admit_graph_call(function)?;
    let raw = backend.device_raw_for_graph(device)?;
    if context.device_incarnation != device.generation()
        || backend.device_security_for_graph(raw)? != context.security
    {
        return Err(CpuResidentError::denied());
    }
    let registration = backend
        .residents()
        .installations
        .get(&raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU source parent is not installed"))?;
    if registration.endpoint_id != context.source_operation.endpoint_id
        || registration.parent_incarnation != context.source_operation.parent_incarnation
        || registration.transport_incarnation != context.source_operation.transport_incarnation
    {
        return Err(CpuResidentError::denied());
    }
    Ok(raw)
}

fn extent(a: u64, b: u64) -> Result<u64, CpuResidentError> {
    a.checked_mul(b)
        .ok_or_else(|| CpuResidentError::invalid("CPU demand overflow"))
}

/// **What the begin reserves for one running request of `positions` positions beside its cache**: the most its scratch and
/// its pass can allocate whatever program the seal builds (the owner's decision of 2026-11-16: a reservation is its
/// allocations), so the seal only gives back. The begin knows the manifest's formats (`formats`,
/// `ProductFormats::of_manifest`) but not which plane has which, nor the plan, which may still choose the exact path; so it
/// is the larger of the integer path over every format the manifest names (as many activation sets as a group can hold)
/// and the exact path.
pub(crate) fn working_bound(
    snapshot: &ModelSnapshotRepr,
    formats: crate::encoder_sizing::ProductFormats,
    positions: u64,
    page: u64,
) -> Result<u64, CpuResidentError> {
    use crate::encoder_sizing::{ProductFormats, RequestWidths, request_demand};
    let figure = |formats| -> Result<u64, CpuResidentError> {
        request_demand(
            &RequestWidths::of_shape(&snapshot.shape, formats)?,
            positions,
            positions,
            page,
        )?
        .total()
    };
    Ok(figure(formats)?.max(figure(ProductFormats::of(None))?))
}

/// **The prepared Q8 tiles' room under the device ceiling** (ABI 64, `pool-accounting`'s `parameters[2]`, ADR-0050
/// amendment of 2026-11-21): the begin sizes the tiles at the device's measured room, which the operator's `--vram` does not
/// reach (the review of 078bcfdc6, its second High: a Q8 encoder at `--vram 8GiB` held its tiles past the ceiling), so they
/// are held to what the room the host states leaves beside everything else the load holds outside `P` (its weights' charge
/// less the tiles, and its workspace of `workspace` bytes less its records of `P`); no bound where the plan states none.
pub(crate) fn prepared_room_under_the_device(record: &CpuResidentLoad, workspace: u64) -> u64 {
    let room = record
        .precision
        .as_ref()
        .map_or(0, |chosen| chosen.device_room);
    prepared_room_beside(
        room,
        record
            .model_reserved
            .saturating_sub(record.prepared_charge)
            .saturating_add(workspace.saturating_sub(record.pool_reserved)),
    )
}

/// **What a device room of `room` bytes leaves the prepared tiles beside `others` bytes the load holds outside `P`**: no
/// bound for a room of zero (none stated), else the room past the others, nothing where they fill it.
pub(crate) const fn prepared_room_beside(room: u64, others: u64) -> u64 {
    if room == 0 {
        u64::MAX
    } else {
        room.saturating_sub(others)
    }
}

/// **Cuts a text encoder's promised tiles to the device ceiling's room** ([`prepared_room_under_the_device`]) when its plan
/// is set: the promise past the room is given back to the ledger, the rest built and kept as before; the line says so
/// (`tenta cpu prepared_weights_cut=.. kept=.. device_room=..`).
///
/// # Errors
/// The ledger refuses the refund.
fn cut_prepared_to_the_device_room(
    backend: &mut CpuBackend,
    raw: u64,
) -> Result<(), CpuResidentError> {
    let record = backend
        .residents_mut()
        .loads
        .get_mut(&raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
    let allowed = prepared_room_under_the_device(record, record.workspace_reserved);
    if record.prepared_charge <= allowed {
        return Ok(());
    }
    let excess = record.prepared_charge - allowed;
    let room = record
        .precision
        .as_ref()
        .map_or(0, |chosen| chosen.device_room);
    // (the refund first, the record lowered only once the ledger took it back: the review of ab12dcd8e, its Low)
    backend.refund_memory(ChargeClass::Weights, excess, 0)?;
    let record = backend
        .residents_mut()
        .loads
        .get_mut(&raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
    record.prepared_charge = allowed;
    record.model_reserved -= excess;
    eprintln!("tenta cpu prepared_weights_cut={excess} kept={allowed} device_room={room}");
    Ok(())
}

/// **How the seal re-cuts a text encoder's workspace reservation** to its program's allocations ([`recut`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Recut {
    /// What goes back to the ledger.
    pub given_back: u64,
    /// What moves to the prepared tiles the begin could not hold.
    pub moved: u64,
    /// What the program needs past the begin's reservation, reserved at the seal.
    pub short: u64,
}

/// **The re-cut of a workspace reservation of `reserved` bytes to `need`**: what the begin reserved past the need goes first
/// to the prepared tiles' unheld room (`prepared_room`) and the rest back to the ledger; what the need passes it is reserved.
pub(crate) const fn recut(reserved: u64, need: u64, prepared_room: u64) -> Recut {
    let surplus = reserved.saturating_sub(need);
    let moved = if surplus < prepared_room {
        surplus
    } else {
        prepared_room
    };
    Recut {
        given_back: surplus - moved,
        moved,
        short: need.saturating_sub(reserved),
    }
}

/// **What a text encoder's program needs for its running requests**: each request's scratch and pass allocations
/// (`encoder_sizing::request_demand` of the program's widths) and its cache, times the requests the load runs at once.
pub(crate) fn program_need(
    program: &CpuEncoderProgram,
    record: &CpuResidentLoad,
    page: u64,
) -> Result<(crate::encoder_sizing::RequestDemand, u64), CpuResidentError> {
    let requests = u64::from(crate::encoder_sizing::request_scratches(
        crate::placement::pool_mode(&record.policy),
        record.policy.seats,
    ));
    let demand = crate::encoder_sizing::request_demand(
        &program.request_widths().map_err(artifact)?,
        record.working_positions as u64,
        record.positions as u64,
        page,
    )?;
    let need = demand
        .total()?
        .checked_add(crate::encoder_sizing::cache_charge(
            &record.snapshot.shape,
            record.positions as u64,
            page,
        )?)
        .and_then(|n| n.checked_mul(requests))
        .ok_or_else(|| CpuResidentError::invalid("CPU workspace list overflow"))?;
    Ok((demand, need))
}

/// **The seal's settlement of a text encoder's reservation** (the re-cut `cut` to `need`, the program's allocations and
/// caches) and of its backing (`scratches` for the workspace, `model` for the vectors and prepared tiles): the shortfall
/// is reserved first, refused `BUSY` with nothing changed; then the backing, the shortfall given back if it is refused; then
/// the surplus past the prepared tiles' room goes back to the ledger, and only then does the record hold the new figures.
pub(crate) fn settle_workspace(
    backend: &mut CpuBackend,
    raw: u64,
    need: u64,
    cut: Recut,
    (scratches, model): (u64, u64),
) -> Result<(), CpuResidentError> {
    const FIXED: ChargeClass = ChargeClass::Fixed;
    const WEIGHTS: ChargeClass = ChargeClass::Weights;
    // the records of `P` among the scratches are the caches the begin was granted; the rest is the `Fixed` account's
    let pool = backend
        .residents()
        .loads
        .get(&raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?
        .pool_reserved;
    let pool_backed = pool.min(scratches);
    let fixed_backed = scratches - pool_backed;
    if cut.short > 0 {
        backend
            .reserve_memory(FIXED, cut.short)
            .map_err(|refusal| {
                CpuResidentError::busy(format!(
                    "the encoder's program allocates {} bytes past what its begin reserved, and the budget does not hold \
                     them: {refusal:?}",
                    cut.short
                ))
            })?;
    }
    // what moves to the prepared tiles leaves the workspace's account for the model's: given back first, so the model's
    // request finds the room it leaves; a device whose room fell under its promises in between gives them back
    // instead, and the seal is refused `BUSY` with the record holding what the ledger holds
    if cut.moved > 0 {
        backend.refund_memory(FIXED, cut.moved, 0)?;
        if backend.reserve_memory(WEIGHTS, cut.moved).is_err() {
            let record = backend
                .residents_mut()
                .loads
                .get_mut(&raw)
                .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
            record.workspace_reserved -= cut.moved;
            return Err(CpuResidentError::busy(format!(
                "the device's room in memory fell under its promises while the seal moved {} bytes to the prepared tiles",
                cut.moved
            )));
        }
    }
    if let Err(error) = backend.back_memory_all(&[(FIXED, fixed_backed), (WEIGHTS, model)]) {
        if cut.short > 0 {
            backend.refund_memory(FIXED, cut.short, 0)?;
        }
        if cut.moved > 0 {
            backend.refund_memory(WEIGHTS, cut.moved, 0)?;
            if let Some(record) = backend.residents_mut().loads.get_mut(&raw) {
                record.workspace_reserved -= cut.moved;
            }
        }
        return Err(error.into());
    }
    if cut.given_back > 0 {
        backend.refund_memory(FIXED, cut.given_back, 0)?;
    }
    let record = backend
        .residents_mut()
        .loads
        .get_mut(&raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
    // the caches the begin was granted in `P` are allocated: their records are mapped
    if let Some(granted) = record.loading_records.take() {
        granted.mapped();
    }
    record.prepared_charge += cut.moved;
    record.model_reserved += cut.moved;
    record.workspace_reserved = need;
    record.workspace_backed = scratches;
    record.pool_backed = pool_backed;
    record.model_backed = record
        .model_backed
        .checked_add(model)
        .ok_or_else(|| CpuResidentError::invalid("CPU parameter backing overflow"))?;
    Ok(())
}

/// **A refusal for want of room names the limit it came from**: the seats, the window asked, the working set a seat holds (and what a position of it costs), the cache, the
/// model, what is available and the largest window the same seats fit, so an operator sees which of the three to cut. The working set of a seat grows with the window (about
/// `8 * hidden + 2 * feed_forward` floats a position for a text encoder), inside the one measured resident budget the weights, the prepared tiles and every seat's cache
/// share (ADR-0016 amendment of 2026-11-17).
fn name_the_window_limit(
    refusal: CpuResidentError,
    (snapshot, formats): (&ModelSnapshotRepr, crate::encoder_sizing::ProductFormats),
    policy: &WorkspacePolicyRepr,
    model: u64,
    room: u64,
    page: u64,
) -> CpuResidentError {
    if refusal.status() != Status::BUSY {
        return refusal;
    }
    // the scratch is charged for the requests that run at once, not for every seat (ADR-0016 amendment of 2026-11-05)
    let seats = u64::from(policy.seats);
    let requests = u64::from(crate::encoder_sizing::request_scratches(
        crate::placement::pool_mode(policy),
        policy.seats,
    ));
    let selected = policy.selected_context;
    // the limit `fit_pool` enforces: the room, or the pool budget the operator wrote where that is smaller
    let room = if policy.pool_kind == WorkspacePolicyRepr::POOL_FIT_BUDGET {
        room.min(policy.pool_value)
    } else {
        room
    };
    // under one budget (ABI 50) the running requests' caches are drawn from `P` too (`fit_pool`)
    let budget = crate::placement::one_budget(policy);
    let fits = |cache: u64, total: u64| {
        total <= room
            && budget.is_none_or(|p| {
                cache
                    .checked_mul(requests)
                    .is_some_and(|caches| caches <= p)
            })
    };
    let demand = |positions: u64| -> Option<(u64, u64, u64)> {
        let working = working_bound(snapshot, formats, positions, page).ok()?;
        let cache = crate::encoder_sizing::cache_charge(&snapshot.shape, positions, page).ok()?;
        let total = working
            .checked_add(cache)?
            .checked_mul(requests)?
            .checked_add(model)?;
        Some((working, cache, total))
    };
    let Some((working, cache, total)) = demand(selected) else {
        return refusal;
    };
    let (mut lower, mut upper) = (0_u64, selected.div_ceil(16));
    while lower < upper {
        let middle = lower + (upper - lower).div_ceil(2);
        if demand((middle * 16).min(selected)).is_some_and(|(_, cache, total)| fits(cache, total)) {
            lower = middle;
        } else {
            upper = middle - 1;
        }
    }
    let largest = (lower * 16).min(selected);
    let one_budget = budget.map_or_else(String::new, |p| {
        format!(
            ", and their caches, {} bytes, against the one budget P = {p} bytes they are drawn from",
            cache.saturating_mul(requests)
        )
    });
    let reason = format!(
        "{}: {seats} seat(s) of a {selected}-position window, the scratch of {requests} running request(s) at {working} bytes of working set each ({} bytes a position) and {cache} bytes of cache each, beside {model} bytes of model: \
             {total} bytes against {room} available{one_budget}; the window fits {largest} positions (a smaller model, or a shorter window, fits more)",
        refusal.reason,
        working / selected.max(1)
    );
    // the refusal's own words name its code (the shared classifier reads the whole sentence, the one-budget clause's
    // budget included, not only the record's first 256 bytes)
    CpuResidentError { reason, ..refusal }
}

pub(crate) fn begin(
    backend: &mut CpuBackend,
    device: DeviceHandle,
    context: &ModelLoadContextRepr,
    snapshot: &ModelSnapshotRepr,
    policy: &WorkspacePolicyRepr,
    address: &ContentHashRepr,
    encoded: &[u8],
) -> Result<ModelLoadWorkspacePairRepr, CpuResidentError> {
    let raw = own_device(backend, device, context, GroupFunction::BeginModelLoad)?;
    snapshot.admit().map_err(artifact)?;
    policy.admit().map_err(artifact)?;
    // A shape with a residual-stream block is the routed-stream profile's, whatever profile the
    // snapshot names (ADR-0068): refused by name before anything is reserved.
    if snapshot.shape.stream.stream_present != 0 {
        return Err(stream_refusal());
    }
    let profile = profile(&snapshot.profile)?;
    let kind = profile.decode_body().map_err(artifact)?.profile_kind;
    let speech = crate::whisper_resident::is_whisper(kind);
    let vision = crate::vision_resident::is_vision(kind);
    let dense = crate::dense_resident::is_dense(kind);
    // a decoder's geometry is its own (its window bounded by the resident budget, not by the encoders' 8,192); every
    // family's charges are the device's one ledger's, held to the measured resident budget (ADR-0016 amendment of 2026-11-17)
    let hybrid = crate::hybrid_resident::is_hybrid(kind) || dense;
    let voice = kind == ResidentProfileKind::PiperVits;
    let post_norm = crate::post_norm_resident::is_post_norm(kind);
    // Gemma 4's text decoder: the dense decoder's seats over its file's encodings, on the mixed schedule
    let gemma4 = kind == ResidentProfileKind::Gemma4Text;
    // A text encoder answers inputs of at most `ENCODER_WINDOW` positions whatever window the
    // served model declares (a 262,144-position embedding model is served over 8,192): the
    // window it is sized and loaded for is the smaller, as the Apple GPU backend's is.
    let clamped;
    let policy =
        if !speech && !vision && !hybrid && !voice && policy.selected_context > ENCODER_WINDOW {
            clamped = WorkspacePolicyRepr {
                selected_context: ENCODER_WINDOW,
                ..*policy
            };
            &clamped
        } else {
            policy
        };
    // A speech model's, a vision tower's, a hybrid's and a post-norm encoder's geometry is the manifest's and its
    // metadata's (`whisper_resident`, `vision_resident`, `hybrid_resident`, `post_norm_resident`), not the encoder
    // kernels' blocked widths (a post-norm encoder's window is still cut to the encoders' 8,192 above).
    if speech || vision || hybrid || voice || post_norm {
        snapshot
            .shape
            .admit_for(GroupFunction::BeginModelLoad)
            .map_err(artifact)?;
    } else {
        crate::encoder_sizing::admit(&snapshot.shape, GroupFunction::BeginModelLoad)?;
    }
    let measured = backend.figures();
    let page = measured
        .page
        .ok_or_else(|| CpuResidentError::invalid("CPU resident needs measured OS page"))?;
    if measured.available.is_none() || measured.kernel_reserve.is_none() {
        return Err(CpuResidentError::invalid(
            "CPU resident needs measured OS available memory/headroom",
        ));
    }
    if encoded.is_empty()
        || encoded.len() > tenta_execution_artifact::MAX_BODY_BYTES
        || backend.residents().loads.len() >= 4
        || policy.seats > crate::MAX_WORKSPACE_SEATS
        // a vision tower's selected context is the most patches one window holds (up to the
        // block's 16,384), not text positions; a qwen35-hybrid's window is bounded by its own
        // resident budget (`hybrid_resident::admit_budget`), not by the encoders' 8,192
        || (!vision && !hybrid && policy.selected_context > ENCODER_WINDOW)
        || policy.selected_context > snapshot.shape.context
    {
        return Err(CpuResidentError::invalid(
            "CPU resident manifest/control/context bound",
        ));
    }
    // A full table names its oldest fully terminal slot now, before any effect; it is removed only
    // after the last refusal check of this Begin, so a refused Begin changes nothing.
    let reclaim = slot_to_reclaim(backend)?;
    // The provisional grammar promise precedes the first shared decoder and is refined before arena growth.
    let provisional = extent(encoded.len() as u64, 32)?
        .checked_add(64 * 1024)
        .ok_or_else(|| CpuResidentError::invalid("CPU parser promise overflow"))?;
    let parse_promise = backend.reserve_memory(ChargeClass::Fixed, provisional)?;
    // (a one-budget hybrid's alone: `CpuResidentLoad::window_owed`)
    let mut window_owed = None;
    let prepared = (|| -> Result<_, CpuResidentError> {
        let manifest = ExecutionManifest::decode(encoded).map_err(artifact)?;
        let binding = decoder_binding()?;
        if manifest.binding_schema_id != binding.id
            || manifest.binding_schema_version != binding.version
            || manifest.binding_schema_hash != binding.hash
        {
            return Err(CpuResidentError::invalid(
                "CPU resident consumer supports only canonical decode-v1/v1 binding schema",
            ));
        }
        if ContentHashRepr::of(&manifest.content_address().map_err(artifact)?).map_err(artifact)?
            != *address
            || ContentHashRepr::of(&manifest.model_snapshot_hash).map_err(artifact)?
                != snapshot.snapshot_hash
            || manifest.profile.name != profile.name
            || manifest.profile.version != profile.version
            || manifest.profile.body_hash != profile.body_hash
            || manifest.profile.schema_ref != profile.schema_ref
            || manifest.schedule_class
                != if voice {
                    3
                } else if dense && !gemma4 {
                    0
                } else if speech || vision {
                    2
                } else {
                    1
                }
            || manifest.tensors.iter().any(|tensor| {
                if voice {
                    !matches!((tensor.span, tensor.encoding), (1, 0))
                } else if speech {
                    !matches!((tensor.span, tensor.encoding), (0, 2) | (1, 0))
                } else if vision {
                    !matches!((tensor.span, tensor.encoding), (0, 1) | (1, 0))
                } else if post_norm {
                    !matches!((tensor.span, tensor.encoding), (0 | 1, 0))
                } else if gemma4 {
                    !matches!(
                        (tensor.span, tensor.encoding),
                        (0, 2 | 4 | tenta_core_types::encoding_code::Q4_0_SOURCE) | (1, 0)
                    )
                } else if dense {
                    !matches!((tensor.span, tensor.encoding), (0, 3 | 4) | (1, 0))
                } else if hybrid {
                    !matches!(
                        (tensor.span, tensor.encoding),
                        (0, 6 | 7 | 8 | 121) | (1, 0)
                    )
                } else {
                    !matches!(
                        (tensor.span, tensor.encoding),
                        (0, 3 | 6 | 7 | 8 | 121 | 185) | (1, 0)
                    )
                }
            })
        {
            return Err(CpuResidentError::invalid(
                "CPU manifest address/profile/snapshot/destination",
            ));
        }
        if manifest.tensors.iter().any(|tensor| tensor.encoding == 185) {
            use tenta_core_types::{ContentHash, FrozenModelProfile, SchemaId};
            let source = snapshot.source_artifact_hash.to_hash().map_err(artifact)?;
            let domain = SchemaId::new("gguf-artifact", 1).map_err(artifact)?;
            let known = [
                FrozenModelProfile::JinaV5SmallRetrievalMlx4Bit,
                FrozenModelProfile::JinaV5SmallRetrievalMlx8Bit,
                FrozenModelProfile::EmbeddingGemma2Mlx4Bit,
                FrozenModelProfile::EmbeddingGemma2Mlx5Bit,
                FrozenModelProfile::EmbeddingGemma2Mlx6Bit,
                FrozenModelProfile::EmbeddingGemma2Mlx8Bit,
            ];
            if !matches!(
                profile.decode_body().map_err(artifact)?.profile_kind,
                ResidentProfileKind::Qwen3Dense | ResidentProfileKind::GemmaEmbedding2
            ) || !known.into_iter().any(|candidate| {
                candidate.file_len() == snapshot.source_artifact_length
                    && ContentHash::new(domain.clone(), candidate.sha256()) == source
            }) {
                return Err(CpuResidentError::invalid(
                    "CPU affine source is not an authorized frozen deployment",
                ));
            }
        }
        let weight_span = manifest
            .spans
            .iter()
            .find(|s| s.ordinal == 0)
            .ok_or_else(|| CpuResidentError::invalid("CPU weight span"))?;
        let constants_span = manifest
            .spans
            .iter()
            .find(|s| s.ordinal == 1)
            .ok_or_else(|| CpuResidentError::invalid("CPU constants span"))?;
        let metadata_section = manifest
            .sections
            .iter()
            .find(|s| s.kind == 1)
            .ok_or_else(|| CpuResidentError::invalid("CPU metadata section"))?;
        if metadata_section.length == 0
            || metadata_section.length > MAX_RESIDENT_PROFILE_METADATA_BYTES as u64
        {
            return Err(CpuResidentError::invalid("CPU metadata length"));
        }
        if policy.kv_in_host != 0
            || (policy.weights_on_card_kind == WorkspacePolicyRepr::WEIGHTS_AT_MOST
                && policy.weights_on_card_value < weight_span.length)
        {
            return Err(CpuResidentError::invalid(
                "CPU consumer requires its parameter arena and KV in its unified device tier",
            ));
        }
        let constants = constants_span.length;
        let metadata = metadata_section.length;
        let weights = weight_span.length;
        let model = model_charge(weights, constants, encoded.len() as u64, metadata, page)?.begin;
        // **Every family's room is the measured resident budget** (ADR-0016 amendment of 2026-11-17): `MemAvailable` less
        // `max(vm.min_free_kbytes, MemTotal / 16, 2 GiB)` and the ledger's unbacked promises, measured now; a machine that
        // does not say is refused by name
        let (budget, room) = backend
            .resident_fit_room(&measured, parse_promise)
            .ok_or_else(|| {
                CpuResidentError::unsupported(
                    "a model on the CPU: the operating system does not give MemTotal, MemAvailable and \
                     vm.min_free_kbytes, which its resident budget is measured from",
                )
            })?;
        let mut model_total = model;
        let mut prepared_charge = 0u64;
        let mut prepared_wanted = 0u64;
        let (pool_positions, workspace) = if voice {
            // a voice holds no seat and no cache: its workspace is the planes of one request at its widest
            if policy.seats == 0
                || model
                    .checked_add(crate::piper_voice::VOICE_WORKING_BYTES)
                    .is_none_or(|total| total > room)
            {
                return Err(CpuResidentError::busy(
                    "the voice and its working set exceed the available budget",
                ));
            }
            (
                policy.selected_context,
                charge(crate::piper_voice::VOICE_WORKING_BYTES, page).map_err(artifact)?,
            )
        } else if speech {
            // the encoder's 8-bit planes are a second layout of the weights, the model's (C1.1): promised with its charge,
            // as the text encoders' prepared tiles are
            let (positions, workspace, planes) = crate::whisper_resident::begin_workspace(
                &manifest, snapshot, policy, model, room, page,
            )?;
            prepared_charge = planes;
            prepared_wanted = planes;
            model_total = model
                .checked_add(planes)
                .ok_or_else(|| CpuResidentError::invalid("CPU model charge"))?;
            (positions, workspace)
        } else if vision {
            crate::vision_resident::begin_workspace(&manifest, snapshot, policy, model, room, page)?
        } else if post_norm {
            // one encode's working rows at the window, whatever the seats: the model holds no cache
            crate::post_norm_resident::begin_workspace(snapshot, policy, model, room, page)?
        } else if hybrid {
            if dense {
                let begun = crate::dense_resident::begin_workspace(
                    &manifest, snapshot, policy, model, &budget, room, page,
                )?;
                window_owed = crate::dense_resident::whole_window_refusal(
                    snapshot, policy, model, &budget, room, page,
                )?
                .map(|refusal| refusal.reason);
                begun
            } else {
                let begun = crate::hybrid_resident::begin_workspace(
                    &manifest, snapshot, policy, model, &budget, room, page,
                )?;
                window_owed = crate::hybrid_resident::whole_window_refusal(
                    snapshot, policy, model, &budget, room, page,
                )?
                .map(|refusal| refusal.reason);
                begun
            }
        } else {
            // every program the seal can build from this manifest: its formats, and the exact path its plan may choose
            let formats = crate::encoder_sizing::ProductFormats::of_manifest(&manifest);
            let working = working_bound(snapshot, formats, policy.selected_context, page)?;
            // the prepared Q8 tiles are an optimisation: promised only when the pool still fits beside them, otherwise the model loads without
            let wanted = crate::encoder_sizing::prepared_tiles(&manifest, page)?;
            // the pool is cut exactly as without the tiles; they get what that pool leaves of the budget, at most `wanted` (a part of them is kept and the rest built per request as before)
            let base = crate::encoder_sizing::fit_pool(
                &snapshot.shape,
                policy,
                model,
                working,
                room,
                page,
            )
            .map_err(|refusal| {
                name_the_window_limit(refusal, (snapshot, formats), policy, model, room, page)
            })?;
            let holds = |tiles: u64| {
                model
                    .checked_add(tiles)
                    .and_then(|n| n.checked_add(PREPARED_MARGIN_BYTES))
                    .and_then(|with| {
                        crate::encoder_sizing::fit_pool(
                            &snapshot.shape,
                            policy,
                            with,
                            working,
                            room,
                            page,
                        )
                        .ok()
                    })
                    .is_some_and(|fit| fit == base)
            };
            let granted = if wanted == 0 {
                0
            } else if holds(wanted) {
                wanted
            } else {
                // the largest whole number of pages the unchanged pool still leaves room for
                let (mut low, mut high) = (0u64, wanted / page);
                while low < high {
                    let middle = low + (high - low).div_ceil(2);
                    if holds(middle * page) {
                        low = middle;
                    } else {
                        high = middle - 1;
                    }
                }
                low * page
            };
            prepared_charge = granted;
            prepared_wanted = wanted;
            model_total = model + granted;
            base
        };
        let mut located = Vec::new();
        located
            .try_reserve_exact(manifest.tensors.len())
            .map_err(|e| CpuResidentError::busy(e.to_string()))?;
        for tensor in manifest.tensors.iter().filter(|t| t.span == 0) {
            let mut leaves = Vec::new();
            leaves
                .try_reserve_exact(tensor.chunks.len())
                .map_err(|e| CpuResidentError::busy(e.to_string()))?;
            leaves.extend_from_slice(&tensor.chunks);
            located.push((tensor.offset, tensor.length, leaves));
        }
        located.sort_unstable_by_key(|t| t.0);
        let ledger = LeafLedger::from_tensors(weights, &located).map_err(artifact)?;
        Ok((
            manifest,
            weights,
            constants,
            metadata,
            ledger,
            pool_positions as usize,
            model_total,
            workspace,
            prepared_charge,
            prepared_wanted,
        ))
    })();
    let (
        manifest,
        weight_bytes,
        constant_bytes,
        metadata_bytes,
        ledger,
        positions,
        model_reserved,
        workspace_reserved,
        prepared_charge,
        prepared_wanted,
    ) = match prepared {
        Ok(value) => value,
        Err(error) => {
            backend.refund_memory(ChargeClass::Fixed, parse_promise, 0)?;
            return Err(error);
        }
    };
    // **Under one budget the workspace is an account of the device's one `P`** (ABI 50, the memory plan's A12), taken
    // before anything is reserved: a text encoder's running requests' caches are its records from the start (`fit_pool`
    // cut the window so `P` holds them), a decoder's and a Whisper load's records are its seats, the first included
    // (`seat_lifecycle`, C2.2); another `P` on the device, or caches the device's budget no longer holds, is refused by name
    let fixed_records = if crate::placement::pool_mode(policy)
        == crate::placement::PoolMode::OneBudget
        && !(voice || speech || vision || hybrid || post_norm)
    {
        crate::encoder_sizing::cache_charge(&snapshot.shape, positions as u64, page)
            .ok()
            .and_then(|cache| {
                cache.checked_mul(u64::from(crate::encoder_sizing::request_scratches(
                    crate::placement::PoolMode::OneBudget,
                    policy.seats,
                )))
            })
    } else {
        Some(0)
    };
    let pool_reserved = fixed_records.unwrap_or(0);
    let (budget_account, loading_records, deferred_records) = match fixed_records
        .ok_or_else(|| CpuResidentError::invalid("CPU encoder cache figures overflow"))
        .and_then(|records| crate::seat_lifecycle::join_device_budget(backend, policy, records))
    {
        Ok(Some(joined)) => (Some(joined.account), joined.granted, joined.deferred),
        Ok(None) => (None, None, 0),
        Err(error) => {
            backend.refund_memory(ChargeClass::Fixed, parse_promise, 0)?;
            return Err(error);
        }
    };
    // **Transfer the parser promise without a moment when its owned allocations are uncharged**: the workspace's part
    // beside its records of `P` is the `Fixed` account's, the model's the `Weights` account's. The parser promise is
    // brought to the workspace's part first, so the model's request is held to exactly the room the whole charge less the
    // parser promise needs, as one request would be
    let Some(fixed) = workspace_reserved.checked_sub(pool_reserved) else {
        backend.refund_memory(ChargeClass::Fixed, parse_promise, 0)?;
        return Err(CpuResidentError::invalid("CPU reservation total"));
    };
    if fixed >= parse_promise {
        if fixed > parse_promise
            && let Err(error) = backend.reserve_memory(ChargeClass::Fixed, fixed - parse_promise)
        {
            backend.refund_memory(ChargeClass::Fixed, parse_promise, 0)?;
            return Err(error.into());
        }
    } else {
        backend.refund_memory(ChargeClass::Fixed, parse_promise - fixed, 0)?;
    }
    if let Err(error) = backend.reserve_memory(ChargeClass::Weights, model_reserved) {
        backend.refund_memory(ChargeClass::Fixed, fixed, 0)?;
        return Err(error.into());
    }
    // every road that refuses the begin from here gives the whole charge back; the caches' grant goes back with it
    let refund_all = |backend: &mut CpuBackend| -> Result<(), CpuResidentError> {
        backend.refund_memory(ChargeClass::Weights, model_reserved, 0)?;
        backend.refund_memory(ChargeClass::Fixed, fixed, 0)?;
        Ok(())
    };
    let allocated = (|| -> Result<_, CpuResidentError> {
        backend.admit_memory_growth()?;
        let weights = buffer::<u8>(usize::try_from(weight_bytes).map_err(artifact)?)?;
        let constants = buffer::<u8>(usize::try_from(constant_bytes).map_err(artifact)?)?;
        let constant_written = buffer::<u8>(constants.len())?;
        let metadata = buffer::<u8>(usize::try_from(metadata_bytes).map_err(artifact)?)?;
        let metadata_written = buffer::<u8>(metadata.len())?;
        let mut claimed = Vec::new();
        claimed
            .try_reserve_exact(policy.seats as usize)
            .map_err(|e| CpuResidentError::busy(e.to_string()))?;
        claimed.resize(policy.seats as usize, false);
        let promises = buffer::<usize>(policy.seats as usize)?;
        let held = buffer::<usize>(policy.seats as usize)?;
        let mut occupancy = buffer::<u64>(policy.seats as usize)?;
        occupancy.fill(u64::MAX);
        let backed = charge(weight_bytes, page).map_err(artifact)?
            + charge(constant_bytes, page).map_err(artifact)?;
        Ok((
            weights,
            constants,
            constant_written,
            metadata,
            metadata_written,
            claimed,
            promises,
            held,
            occupancy,
            backed,
        ))
    })();
    let (
        weights,
        constants,
        constant_written,
        metadata,
        metadata_written,
        claimed,
        promises,
        held,
        occupancy,
        backed,
    ) = match allocated {
        Ok(value) => value,
        Err(error) => {
            refund_all(backend)?;
            return Err(error);
        }
    };
    // **fixed records that fit only once other workspaces' idle seats go back are granted now** (ABI 50, the memory
    // contract's C2), after the last step that could refuse the begin: a begin refused before changes no other workspace
    let loading_records = match budget_account.as_ref() {
        Some(account) if deferred_records > 0 => {
            match crate::seat_lifecycle::map_deferred(backend, account, deferred_records) {
                Ok(granted) => granted,
                Err(error) => {
                    refund_all(backend)?;
                    return Err(error);
                }
            }
        }
        _ => loading_records,
    };
    backend.back_memory(ChargeClass::Weights, backed)?;
    if let Some(victim) = reclaim {
        reclaim_slot(backend, victim);
    }
    let (load, generation) = backend.raw_for_graph();
    let (workspace, _) = backend.raw_for_graph();
    let record = CpuResidentLoad {
        device: raw,
        security: context.security,
        incarnation: context.device_incarnation,
        source: context.source_operation,
        committed: BTreeMap::new(),
        workspace,
        model: None,
        snapshot: *snapshot,
        manifest,
        profile,
        policy: *policy,
        positions,
        working_positions: policy.selected_context as usize,
        weights: Arc::new(weights),
        constants,
        constant_written,
        metadata,
        metadata_written,
        weights_verified: ledger,
        program: None,
        scratches: Vec::new(),
        whisper: None,
        voice: None,
        speech_seats: Vec::new(),
        vision: None,
        vision_seats: Vec::new(),
        vision_store: None,
        post_norm: None,
        hybrid: None,
        hybrid_seats: Vec::new(),
        dense: None,
        dense_seats: Vec::new(),
        kv_pool: None,
        disk_directory: None,
        kv_tier: None,
        window_owed,
        hybrid_parked: BTreeMap::new(),
        hybrid_park_budget: 0,
        hybrid_published: BTreeMap::new(),
        snapshot_budget: 0,
        precision: None,
        tower: None,
        acquired: vec![false; claimed.len()],
        claimed,
        promises,
        held,
        occupancy,
        before_available: measured
            .available
            .ok_or_else(|| CpuResidentError::invalid("CPU physical baseline"))?,
        model_reserved,
        workspace_reserved,
        prepared_charge,
        prepared_wanted,
        model_backed: backed,
        arena_charge: backed,
        workspace_backed: 0,
        model_released: false,
        workspace_released: false,
        poisoned: false,
        budget_account,
        pool_reserved,
        pool_backed: 0,
        loading_records,
        seat_unbacked: BTreeMap::new(),
        records: crate::seat_lifecycle::seat_records(policy.seats as usize),
        spare_seats: BTreeMap::new(),
    };
    let shares = record
        .budget_account
        .as_ref()
        .is_some_and(|account| account.shared());
    backend.residents_mut().workspaces.insert(workspace, load);
    backend.residents_mut().loads.insert(load, record);
    // **a begin that made the device's budget shared lets the other workspaces' empty seats give their records back**
    // (ABI 50, A12), once nothing can refuse it any more
    if shares {
        crate::seat_lifecycle::sweep_shared(backend);
    }
    Ok(ModelLoadWorkspacePairRepr {
        struct_size: std::mem::size_of::<ModelLoadWorkspacePairRepr>(),
        load: ModelLoadHandle::new(load, generation),
        workspace: WorkspaceHandle::new(workspace, generation),
    })
}

/// Table bound shared by live loads and retained terminal acknowledgements.
const RESIDENT_SLOTS: usize = 64;

/// Whether a retained acknowledgement is terminal and referenced by nothing: no load row, no
/// executable bound to a model of that load. (`retire` only runs once the load's
/// model and workspace are both released or the load is aborted, so these hold by construction;
/// they are re-checked here because reclamation must never depend on that history.)
fn slot_is_reclaimable(backend: &CpuBackend, load: u64) -> bool {
    let residents = backend.residents();
    !residents.loads.contains_key(&load)
        && !residents.executables.values().any(|executable| {
            executable
                .model
                .is_some_and(|(model, _)| residents.models.get(&model) == Some(&load))
        })
}

/// The slot a Begin may take: `None` while the table has room, the lowest (oldest) reclaimable
/// acknowledgement's load handle when it is full, and the existing bound refusal when every slot is
/// still owned. Handles are monotonic and never reissued, so a retired handle never names the
/// slot's next occupant.
fn slot_to_reclaim(backend: &CpuBackend) -> Result<Option<u64>, CpuResidentError> {
    let residents = backend.residents();
    if residents.loads.len() + residents.retired.len() < RESIDENT_SLOTS {
        return Ok(None);
    }
    residents
        .retired
        .keys()
        .copied()
        .find(|load| slot_is_reclaimable(backend, *load))
        .map(Some)
        .ok_or_else(|| CpuResidentError::invalid("CPU resident manifest/control/context bound"))
}

/// Drops one terminal acknowledgement with its workspace and model index rows. The acknowledgement
/// owns exactly its own page charge, which is the only thing refunded; load, workspace and model
/// charges were settled at their real owners before the slot became terminal. Infallible: it runs
/// after the new Begin's last fallible step, so a refund error cannot strand the new backing.
fn reclaim_slot(backend: &mut CpuBackend, load: u64) {
    let residents = backend.residents_mut();
    let ack = residents.retired.remove(&load);
    debug_assert!(
        ack.is_some(),
        "the reclaim victim was chosen from the table"
    );
    let Some(ack) = ack else {
        return;
    };
    residents.workspaces.remove(&ack.workspace);
    residents.models.retain(|_, owner| *owner != load);
    let refunded = backend.refund_memory(ack.class, ack.charge, 0);
    debug_assert!(refunded.is_ok(), "the acknowledgement's own charge is held");
}

/// **The voice a group 34 word names** (ABI 35): the context held to the envelope and device incarnation the voice was sealed under, the handle's generation fenced.
/// A sealed model that is not a voice is refused `INVALID` by name.
pub(crate) fn voice_of(
    backend: &CpuBackend,
    model: ModelHandle,
    context: &ModelLoadContextRepr,
    function: GroupFunction,
) -> Result<Arc<crate::piper_voice::VoiceModel>, CpuResidentError> {
    context.admit(function).map_err(artifact)?;
    let load = backend
        .residents()
        .models
        .get(&model.0.raw)
        .copied()
        .ok_or_else(|| CpuResidentError::invalid("CPU voice handle"))?;
    if backend.residents().retired.contains_key(&load) {
        retired_owner(backend, load, context, model.generation(), function)?;
        return Err(already_released());
    }
    let record = backend
        .residents()
        .loads
        .get(&load)
        .ok_or_else(|| CpuResidentError::invalid("CPU voice model"))?;
    check_owner(record, context, model.generation())?;
    if record.model_released {
        return Err(already_released());
    }
    record
        .voice
        .clone()
        .ok_or_else(|| CpuResidentError::invalid("the sealed model is not a voice"))
}

pub(crate) fn load_of(
    backend: &CpuBackend,
    load: ModelLoadHandle,
    context: &ModelLoadContextRepr,
    function: GroupFunction,
) -> Result<u64, CpuResidentError> {
    context.admit(function).map_err(artifact)?;
    let record = backend
        .residents()
        .loads
        .get(&load.0.raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU model load handle"))?;
    check_owner(record, context, load.generation())?;
    own_device(
        backend,
        DeviceHandle::new(record.device, record.incarnation),
        context,
        function,
    )?;
    Ok(load.0.raw)
}

fn check_owner(
    record: &CpuResidentLoad,
    context: &ModelLoadContextRepr,
    generation: u64,
) -> Result<(), CpuResidentError> {
    if record.security != context.security
        || record.incarnation != context.device_incarnation
        || generation != record.incarnation
        || context.source_operation.endpoint_id != record.source.endpoint_id
        || context.source_operation.parent_incarnation != record.source.parent_incarnation
        || context.source_operation.transport_incarnation != record.source.transport_incarnation
    {
        return Err(CpuResidentError::denied());
    }
    Ok(())
}

pub(crate) fn write(
    backend: &mut CpuBackend,
    load: ModelLoadHandle,
    context: &ModelLoadContextRepr,
    component: u32,
    offset: u64,
    input: &[u8],
    hash: &ContentHashRepr,
) -> Result<(), CpuResidentError> {
    let raw = load_of(backend, load, context, GroupFunction::WriteModelChunk)?;
    let record = backend
        .residents_mut()
        .loads
        .get_mut(&raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
    if record.poisoned || record.sealed() || record.model_released {
        return Err(CpuResidentError::invalid("CPU write load state"));
    }
    let result = (|| -> Result<(), CpuResidentError> {
        if record.poisoned || record.sealed() || input.is_empty() || input.len() > 16 * 1024 * 1024
        {
            return Err(CpuResidentError::invalid(
                "CPU write load state or chunk length",
            ));
        }
        let start = usize::try_from(offset).map_err(artifact)?;
        let end = start
            .checked_add(input.len())
            .ok_or_else(|| CpuResidentError::invalid("CPU chunk overflow"))?;
        if let Some((length, previous)) = record.committed.get(&(component, offset)) {
            let stored = match component {
                COMPONENT_WEIGHTS => record.weights.get(start..end),
                COMPONENT_CONSTANTS => record.constants.get(start..end),
                COMPONENT_METADATA => record.metadata.get(start..end),
                _ => None,
            };
            if *length == input.len() && *previous == *hash && stored == Some(input) {
                return Ok(());
            }
            return Err(CpuResidentError::invalid("CPU conflicting duplicate chunk"));
        }
        match component {
            COMPONENT_WEIGHTS => {
                let arena = Arc::get_mut(&mut record.weights).ok_or_else(|| {
                    CpuResidentError::invalid("CPU weight arena is already shared")
                })?;
                let into = arena
                    .get_mut(start..end)
                    .ok_or_else(|| CpuResidentError::invalid("CPU weight write outside span"))?;
                let range = record
                    .weights_verified
                    .locate(offset, input.len() as u64)
                    .map_err(|e| CpuResidentError::invalid(format!("CPU leaf range: {e:?}")))?;
                record
                    .weights_verified
                    .verify(range, input, &hash.to_hash().map_err(artifact)?)
                    .map_err(|e| {
                        CpuResidentError::invalid(format!("CPU leaf verification: {e:?}"))
                    })?;
                into.copy_from_slice(input);
                record.weights_verified.mark(range);
            }
            COMPONENT_CONSTANTS | COMPONENT_METADATA => {
                if ContentHashRepr::of(&chunk_hash(input).map_err(artifact)?).map_err(artifact)?
                    != *hash
                {
                    return Err(CpuResidentError::invalid("CPU flat chunk hash"));
                }
                let (into, written) = if component == COMPONENT_CONSTANTS {
                    (&mut record.constants, &mut record.constant_written)
                } else {
                    (&mut record.metadata, &mut record.metadata_written)
                };
                let into = into
                    .get_mut(start..end)
                    .ok_or_else(|| CpuResidentError::invalid("CPU flat write outside component"))?;
                let coverage = &mut written[start..end];
                if coverage.iter().any(|byte| *byte != 0) {
                    let exact = coverage.iter().enumerate().all(|(index, byte)| {
                        let expected = 1
                            | (u8::from(index == 0) * 2)
                            | (u8::from(index + 1 == input.len()) * 4);
                        *byte == expected
                    });
                    if exact && into == input {
                        return Ok(());
                    }
                    return Err(CpuResidentError::invalid(
                        "CPU conflicting duplicate flat extent or bytes",
                    ));
                }
                into.copy_from_slice(input);
                coverage.fill(1);
                coverage[0] |= 2;
                coverage[input.len() - 1] |= 4;
            }
            _ => return Err(CpuResidentError::invalid("CPU unknown model component")),
        }
        if component == COMPONENT_WEIGHTS {
            record
                .committed
                .insert((component, offset), (input.len(), *hash));
        }
        Ok(())
    })();
    if result.is_err() {
        poison(backend, raw)?;
    }
    result
}

fn poison(backend: &mut CpuBackend, raw: u64) -> Result<(), CpuResidentError> {
    let record = backend
        .residents_mut()
        .loads
        .get_mut(&raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
    record.poisoned = true;
    record.weights = Arc::new(Vec::new());
    record.constants = Vec::new();
    record.constant_written = Vec::new();
    record.metadata = Vec::new();
    record.metadata_written = Vec::new();
    record.committed = BTreeMap::new();
    record.weights_verified = LeafLedger::from_tensors(0, &[]).map_err(artifact)?;
    let amount = record.arena_charge;
    record.model_reserved -= amount;
    record.model_backed -= amount;
    record.arena_charge = 0;
    backend.refund_memory(ChargeClass::Weights, amount, amount)?;
    Ok(())
}

/// **The constants span given back once a seal has copied out of it what the model reads** (the memory contract's C1.1
/// and C5, `evidence/TF-P02-104/cpu-working-set-parts-20261116.md`, "The constants held once" and "The encoders, the tower
/// and the voice hold their constants once"): the hybrid's and the dense decoder's vector arena, Whisper's `f32` vectors, a
/// text encoder's vector arena (`MixedPlan::vector_values`), the vision tower's vectors, tables and convolution taps and
/// the Piper voice's rebuilt tensors hold every value the model reads of the span, and nothing reads the span after the
/// seal (a write is refused once sealed, a second seal answers its handle before touching it, and the words (group 20's
/// encode and its selected logits, the tower's windows, the voice's words), the prefix and seat images, the snapshots and
/// the parked seats read the model; the span is the load's own `Vec`, never shared with another load, since group 37
/// shares graph loads' weights alone), so the span and its coverage map are dropped. The span's own
/// charge, reserved and backed at the begin, and the coverage map's share of the bookkeeping promise (reserved, never
/// backed: [`coverage_share`]) go back to the load's ledger first; the record is changed only once the ledger took
/// them, so a refused refund leaves the load as the seal published it.
fn release_constants(backend: &mut CpuBackend, raw: u64) -> Result<(), CpuResidentError> {
    let page = crate::placement::page_bytes();
    let record = backend
        .residents()
        .loads
        .get(&raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
    // the begin's charge of the span: its length, page charged (`begin`'s `charge(constant_bytes)`)
    let span = charge(record.constants.len() as u64, page).map_err(artifact)?;
    let share = coverage_share(record.constant_written.len() as u64, page);
    let (Some(reserved), Some(backed), Some(arena), Some(given)) = (
        record
            .model_reserved
            .checked_sub(span)
            .and_then(|n| n.checked_sub(share)),
        record.model_backed.checked_sub(span),
        record.arena_charge.checked_sub(span),
        span.checked_add(share),
    ) else {
        return Err(CpuResidentError::invalid(
            "CPU constants span past the model's charge",
        ));
    };
    if backed > reserved {
        return Err(CpuResidentError::invalid(
            "CPU model backing past its reservation without the constants",
        ));
    }
    backend.refund_memory(ChargeClass::Weights, given, span)?;
    let record = backend
        .residents_mut()
        .loads
        .get_mut(&raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
    record.constants = Vec::new();
    record.constant_written = Vec::new();
    record.model_reserved = reserved;
    record.model_backed = backed;
    record.arena_charge = arena;
    Ok(())
}

/// **The constants' coverage map's share of a load's bookkeeping promise**: the begin promises twice the constants among its
/// bookkeeping ([`bookkeeping_bytes`]), one of them the coverage map (`constant_written`, one byte a constants byte); the
/// promise is page charged as a whole, so the map's share is its length in whole pages, never more than it added.
pub(crate) const fn coverage_share(map: u64, page: u64) -> u64 {
    map / page * page
}

/// **A load's charge for its model** (every family's: the text encoders, Whisper, the vision tower, the voice and the
/// decoders), beside any second layout of its weights (`prepared_charge`) and its workspace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ModelCharge {
    /// What the begin reserves: the weights span, the constants span and the bookkeeping promise ([`bookkeeping_bytes`]),
    /// each page charged.
    pub begin: u64,
    /// What the load holds once sealed: the begin's less the constants span and its coverage map's share of the promise,
    /// which the seal gives back ([`release_constants`]); what it copied out of the span is backed against the promise.
    pub sealed: u64,
}

/// **The model charge of a load of `weights` and `constants` span bytes, a manifest of `manifest` encoded bytes and
/// resident metadata of `metadata` bytes** ([`ModelCharge`]): the begin's figure and, from the same pieces, what the seal
/// leaves (the working-set word's `device_weight_bytes`, ABI 57).
///
/// # Errors
///
/// `INVALID` where the figures overflow or the page is not a power of two.
pub(crate) fn model_charge(
    weights: u64,
    constants: u64,
    manifest: u64,
    metadata: u64,
    page: u64,
) -> Result<ModelCharge, CpuResidentError> {
    let bookkeeping = bookkeeping_bytes(manifest, metadata, constants)?;
    let span = charge(constants, page).map_err(artifact)?;
    let begin = charge(weights, page)
        .map_err(artifact)?
        .checked_add(span)
        .and_then(|n| n.checked_add(charge(bookkeeping, page).ok()?))
        .ok_or_else(|| CpuResidentError::invalid("CPU model charge"))?;
    let sealed = begin
        .checked_sub(span)
        .and_then(|n| n.checked_sub(coverage_share(constants, page)))
        .ok_or_else(|| CpuResidentError::invalid("CPU model charge"))?;
    Ok(ModelCharge { begin, sealed })
}

/// **The bytes of a load's bookkeeping promise** (reserved at the begin, never backed): 32 times the encoded manifest and
/// its metadata, twice the constants (the coverage map, and room for what the seal copies), and 64 KiB.
pub(crate) fn bookkeeping_bytes(
    manifest: u64,
    metadata: u64,
    constants: u64,
) -> Result<u64, CpuResidentError> {
    extent(manifest + metadata, 32)?
        .checked_add(extent(constants, 2)?)
        .and_then(|n| n.checked_add(64 * 1024))
        .ok_or_else(|| CpuResidentError::invalid("CPU bookkeeping overflow"))
}

fn retired_owner<'a>(
    backend: &'a CpuBackend,
    raw: u64,
    context: &ModelLoadContextRepr,
    generation: u64,
    function: GroupFunction,
) -> Result<&'a CpuResidentAck, CpuResidentError> {
    context.admit(function).map_err(artifact)?;
    backend.admit_graph_call(function)?;
    let ack = backend
        .residents()
        .retired
        .get(&raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU retired load"))?;
    if ack.incarnation != generation
        || ack.incarnation != context.device_incarnation
        || ack.security != context.security
        || ack.source.endpoint_id != context.source_operation.endpoint_id
        || ack.source.parent_incarnation != context.source_operation.parent_incarnation
        || ack.source.transport_incarnation != context.source_operation.transport_incarnation
    {
        return Err(CpuResidentError::denied());
    }
    Ok(ack)
}

/// **A voice the load could not build**: its own input refused (`INVALID`), anything else the room it found (`BUSY`).
pub(crate) fn voice_load_refusal(e: std::io::Error) -> CpuResidentError {
    load_refusal(e, InputKinds::InvalidInput)
}

/// **An encoder program the load could not build**: its own input or data refused (`INVALID`), anything else the room
/// it found (`BUSY`).
pub(crate) fn program_load_refusal(e: std::io::Error) -> CpuResidentError {
    load_refusal(e, InputKinds::InvalidInputOrData)
}

/// **A load's error by the shared rule** (ADR-0069 step 1, `room_word_class`): the caller's `input` kinds the
/// artifact's (`INVALID`), every other error the room the load found (`BUSY`).
fn load_refusal(e: std::io::Error, input: InputKinds) -> CpuResidentError {
    match room_word_class(&e, input) {
        RefusalClass::Invalid => artifact(e),
        _ => CpuResidentError::busy(e.to_string()),
    }
}

/// A resident released twice: `ALREADY_RELEASED`, the caller's, the device's record left as it was.
pub(crate) fn already_released() -> CpuResidentError {
    CpuResidentError {
        class: ResidentClass::Refusal(RefusalClass::AlreadyReleased),
        rule: ReasonRule::NoRecord,
        reason: "CPU resident already released".to_owned(),
    }
}

fn retire(backend: &mut CpuBackend, raw: u64, aborted: bool) -> Result<(), CpuResidentError> {
    let record = backend
        .residents_mut()
        .loads
        .remove(&raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
    let retained = charge(
        std::mem::size_of::<CpuResidentAck>() as u64,
        crate::placement::page_bytes(),
    )
    .map_err(artifact)?;
    // the acknowledgement's page is kept out of the bookkeeping promise it outlives: the model's where it holds one, else
    // the workspace's unbacked part (an aborted load's)
    let (workspace, workspace_backed) = record.workspace_fixed();
    let model_unbacked = record.model_reserved.saturating_sub(record.model_backed);
    let class = if model_unbacked >= retained {
        ChargeClass::Weights
    } else if workspace.saturating_sub(workspace_backed) >= retained {
        ChargeClass::Fixed
    } else {
        return Err(CpuResidentError::invalid(
            "CPU retired authority is uncharged",
        ));
    };
    let (model_kept, workspace_kept) = if class == ChargeClass::Weights {
        (retained, 0)
    } else {
        (0, retained)
    };
    let ack = CpuResidentAck {
        security: record.security,
        incarnation: record.incarnation,
        source: record.source,
        workspace: record.workspace,
        aborted,
        charge: retained,
        class,
    };
    let model = (record.model_reserved - model_kept, record.model_backed);
    let workspace = (workspace - workspace_kept, workspace_backed);
    // the load's records of `P`, and a text encoder's caches granted at its begin, go back with its account
    drop(record);
    backend.residents_mut().retired.insert(raw, ack);
    backend.refund_memory(ChargeClass::Weights, model.0, model.1)?;
    backend.refund_memory(ChargeClass::Fixed, workspace.0, workspace.1)?;
    Ok(())
}

pub(crate) fn collect_released(backend: &mut CpuBackend) -> Result<(), CpuResidentError> {
    let mut candidates = [0; 4];
    let mut count = 0;
    for (raw, record) in &backend.residents().loads {
        if (record.model_released || record.workspace_released)
            && !record.claimed.iter().any(|v| *v)
            && !backend.residents().executables.values().any(|e| {
                e.model
                    .is_some_and(|(model, _)| Some(model) == record.model)
            })
        {
            candidates[count] = *raw;
            count += 1;
        }
    }
    for raw in candidates.into_iter().take(count) {
        let record = backend
            .residents_mut()
            .loads
            .get_mut(&raw)
            .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
        let mut model = (0, 0);
        let mut workspace = (0, 0);
        if record.model_released {
            record.weights = Arc::new(Vec::new());
            record.constants = Vec::new();
            record.program = None;
            record.whisper = None;
            record.voice = None;
            record.vision = None;
            record.post_norm = None;
            record.hybrid = None;
            record.dense = None;
            model = (record.model_backed, record.model_backed);
            record.model_reserved -= record.model_backed;
            record.model_backed = 0;
            record.arena_charge = 0;
        }
        if record.workspace_released {
            record.scratches = Vec::new();
            // A speech model's seats (cross regions, self caches) are the workspace's.
            record.speech_seats = Vec::new();
            // A vision tower's seats and its pool and working window are the workspace's.
            record.vision_seats = Vec::new();
            record.vision_store = None;
            // A hybrid's seats (caches, recurrent states, working buffers) are the workspace's.
            record.hybrid_seats = Vec::new();
            record.dense_seats = Vec::new();
            record.hybrid_parked = BTreeMap::new();
            record.hybrid_published = BTreeMap::new();
            // the workspace's records of the device's one budget go back with its seats (ABI 50, A12), its account's
            // holds with them; the rest of it is the device's `Fixed` account's
            workspace = record.workspace_fixed();
            record.loading_records = None;
            record.seat_unbacked = BTreeMap::new();
            record.spare_seats = BTreeMap::new();
            record.records = crate::seat_lifecycle::seat_records(record.acquired.len());
            // the key/value pool's extents went back with the seats: it holds the account no more
            if let Some(pool) = record.kv_pool.as_ref() {
                let _ = pool.adopt_account(None);
            }
            record.budget_account = None;
            record.workspace_reserved = 0;
            record.workspace_backed = 0;
            record.pool_reserved = 0;
            record.pool_backed = 0;
        }
        let terminal = record.workspace_released && record.model_released;
        backend.refund_memory(ChargeClass::Weights, model.0, model.1)?;
        backend.refund_memory(ChargeClass::Fixed, workspace.0, workspace.1)?;
        if terminal {
            retire(backend, raw, false)?;
        }
    }
    Ok(())
}

pub(crate) fn seal(
    backend: &mut CpuBackend,
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: &ModelLoadContextRepr,
) -> Result<ModelHandle, CpuResidentError> {
    if backend.residents().retired.contains_key(&load.0.raw) {
        let ack = retired_owner(
            backend,
            load.0.raw,
            context,
            load.generation(),
            GroupFunction::SealModel,
        )?;
        if ack.workspace != workspace.0.raw || workspace.generation() != ack.incarnation {
            return Err(CpuResidentError::denied());
        }
        return Err(already_released());
    }
    let raw = load_of(backend, load, context, GroupFunction::SealModel)?;
    let original = &backend.residents().loads[&raw];
    if original.workspace != workspace.0.raw || workspace.generation() != original.incarnation {
        return Err(CpuResidentError::invalid("CPU seal workspace association"));
    }
    if original.model_released || original.workspace_released {
        return Err(already_released());
    }
    if let Some(model) = original.model {
        return Ok(ModelHandle::new(model, original.incarnation));
    }
    // **A load that set no plan has the other accounting** (ABI 50): it is not sealed under one
    // budget, and a plan's accounting was held to the workspace when it was set; refused before
    // any effect
    crate::placement::accounting_is_the_workspaces(
        crate::precision::pool_mode_of(original.precision.as_ref()),
        &original.policy,
    )?;
    // **a model's `@budget` caps its own account of the device's budget from the seal on** (ABI 52, as NVIDIA caps its
    // account at the seal): held to the records one request needs again (refused before any other effect), so every record
    // the model's seats take is under it
    crate::seat_lifecycle::cap_account(original)?;
    let result = (|| -> Result<ModelHandle, CpuResidentError> {
        backend.admit_memory_growth()?;
        let record = backend
            .residents_mut()
            .loads
            .get_mut(&raw)
            .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
        if record.workspace != workspace.0.raw
            || workspace.generation() != record.incarnation
            || record.poisoned
            || record.sealed()
            || !record.weights_verified.is_complete()
            || record.metadata_written.contains(&0)
        {
            return Err(CpuResidentError::invalid(
                "CPU seal association or incomplete/poisoned load",
            ));
        }
        for tensor in record.manifest.tensors.iter().filter(|t| t.span == 1) {
            let start = usize::try_from(tensor.offset).map_err(artifact)?;
            let end = start
                .checked_add(tensor.length as usize)
                .ok_or_else(|| CpuResidentError::invalid("CPU constants extent"))?;
            if record
                .constant_written
                .get(start..end)
                .is_none_or(|written| written.contains(&0))
                || record
                    .constants
                    .get(start..end)
                    .is_none_or(|bytes| chunk_leaves(bytes) != tensor.chunks)
            {
                return Err(CpuResidentError::invalid(
                    "CPU constants tensor incomplete or leaf mismatch",
                ));
            }
        }
        let source = AdmittedSourceDescriptor {
            identity: record
                .snapshot
                .source_artifact_hash
                .to_hash()
                .map_err(artifact)?,
            length: record.snapshot.source_artifact_length,
        };
        let binding = BindingSchemaExpectation {
            id: record.manifest.binding_schema_id.clone(),
            version: record.manifest.binding_schema_version,
            hash: record.manifest.binding_schema_hash.clone(),
        };
        let expected = record.snapshot.snapshot_hash.to_hash().map_err(artifact)?;
        let metadata = ResidentMetadata::decode(
            &record.metadata,
            &ResidentMetadataContext {
                profile: record.profile,
                manifest: Some(&record.manifest),
                admitted_source: &source,
                expected_model_snapshot: &expected,
                expected_binding_schema: &binding,
            },
        )
        .map_err(artifact)?;
        let shape = metadata.shape;
        let recurrence = shape.recurrence;
        let actual_shape = ModelShapeRepr {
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
            recurrence_state: recurrence.map_or(0, |it| it.state as u64),
            recurrence_key_heads: recurrence.map_or(0, |it| it.key_heads as u64),
            recurrence_value_heads: recurrence.map_or(0, |it| it.value_heads as u64),
            recurrence_conv_kernel: recurrence.map_or(0, |it| it.conv_kernel as u64),
            recurrence_full_attention_interval: recurrence
                .map_or(0, |it| it.full_attention_interval as u64),
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::of(shape.moe.as_ref()),
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::of(shape.stream.as_ref()),
        };
        if record.snapshot.shape != actual_shape {
            return Err(CpuResidentError::invalid(
                "CPU resident metadata and snapshot shape disagree",
            ));
        }
        if crate::whisper_resident::is_whisper(
            record.profile.decode_body().map_err(artifact)?.profile_kind,
        ) {
            let sealed = crate::whisper_resident::seal(
                &metadata,
                &record.manifest,
                &record.weights,
                &record.constants,
                // the encoder's integer product unless the load's plan asked for `f32` (owner decision of 2026-11-06); the decoder is always the exact one
                record
                    .precision
                    .as_ref()
                    .and_then(|chosen| chosen.compute)
                    .unwrap_or(crate::encoder_int::Compute::Int),
                record.policy.seats,
                crate::placement::pool_mode(&record.policy)
                    == crate::placement::PoolMode::OneBudget,
                record.positions,
                record.workspace_reserved,
                crate::placement::page_bytes(),
            )?;
            // **the encoder's 8-bit planes are the model's** (a second layout of its weights, C1.1): backed against the
            // promise the begin made with the model's charge; a plan that keeps the encoder in `f32` builds none, and that
            // promise goes back to the ledger
            let unbuilt = record
                .prepared_charge
                .checked_sub(sealed.planes)
                .ok_or_else(|| {
                    CpuResidentError::invalid(
                        "the Whisper encoder's planes exceed the model's promise",
                    )
                })?;
            // the `f32` vectors copied out of the constants are the model's too, backed against the begin's bookkeeping
            // promise, as every decoder's are
            let model_backing = sealed
                .copied
                .checked_add(sealed.planes)
                .ok_or_else(|| CpuResidentError::invalid("CPU publication backing overflow"))?;
            if record
                .model_backed
                .checked_add(model_backing)
                .is_none_or(|backed| backed > record.model_reserved - unbuilt)
            {
                return Err(CpuResidentError::invalid(
                    "the Whisper model's copied constants and encoder planes exceed the model's promise",
                ));
            }

            // the unbuilt planes' promise goes back first, and the record with it, so a refused refund leaves nothing
            // backed and a refused backing leaves the record and the ledger agreeing
            if unbuilt > 0 {
                backend.refund_memory(ChargeClass::Weights, unbuilt, 0)?;
                let record = backend
                    .residents_mut()
                    .loads
                    .get_mut(&raw)
                    .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
                record.model_reserved -= unbuilt;
                record.prepared_charge = sealed.planes;
            }
            backend.back_memory_all(&[
                (ChargeClass::Fixed, sealed.seats_backed),
                (ChargeClass::Weights, model_backing),
            ])?;
            let record = backend
                .residents_mut()
                .loads
                .get_mut(&raw)
                .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
            if record.prepared_wanted > 0 {
                eprintln!(
                    "tenta cpu prepared_weights={} bytes={} wanted={}",
                    if sealed.planes > 0 { "on" } else { "off" },
                    sealed.planes,
                    record.prepared_wanted,
                );
            }
            record.whisper = Some(sealed.model);
            record.speech_seats = sealed.seats;
            record.workspace_backed = sealed.seats_backed;
            record.model_backed += model_backing;
            release_constants(backend, raw)?;
            let (model, generation) = backend.raw_for_graph();
            backend
                .residents_mut()
                .loads
                .get_mut(&raw)
                .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?
                .model = Some(model);
            backend.residents_mut().models.insert(model, raw);
            return Ok(ModelHandle::new(model, generation));
        }
        if record.profile.decode_body().map_err(artifact)?.profile_kind
            == ResidentProfileKind::PiperVits
        {
            let model = crate::piper_voice::VoiceModel::from_resident(&metadata, &record.constants)
                .map(Arc::new)
                .map_err(voice_load_refusal)?;
            // the tensors rebuilt out of the constants are the model's, backed against the begin's bookkeeping promise, and the
            // span then goes back (`release_constants`); the working set is the workspace's
            let copied =
                charge(model.copied_bytes, crate::placement::page_bytes()).map_err(artifact)?;
            if record
                .model_backed
                .checked_add(copied)
                .is_none_or(|backed| backed > record.model_reserved)
            {
                return Err(CpuResidentError::invalid(
                    "the voice's copied tensors exceed the model's promise",
                ));
            }
            let backed = record.workspace_reserved;
            backend
                .back_memory_all(&[(ChargeClass::Fixed, backed), (ChargeClass::Weights, copied)])?;
            let record = backend
                .residents_mut()
                .loads
                .get_mut(&raw)
                .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
            record.voice = Some(model);
            record.workspace_backed = backed;
            record.model_backed += copied;
            release_constants(backend, raw)?;
            let (model, generation) = backend.raw_for_graph();
            backend
                .residents_mut()
                .loads
                .get_mut(&raw)
                .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?
                .model = Some(model);
            backend.residents_mut().models.insert(model, raw);
            return Ok(ModelHandle::new(model, generation));
        }
        if crate::vision_resident::is_vision(
            record.profile.decode_body().map_err(artifact)?.profile_kind,
        ) {
            let (model, store, seats, backed, copied) = crate::vision_resident::seal(
                &metadata,
                &record.manifest,
                &record.snapshot,
                &record.weights,
                &record.constants,
                record.policy.seats,
                record.positions,
                record.workspace_reserved,
                crate::placement::page_bytes(),
            )?;
            // the vectors and tables copied out of the constants are the model's, backed against
            // the begin's bookkeeping promise
            if record
                .model_backed
                .checked_add(copied)
                .is_none_or(|backed| backed > record.model_reserved)
            {
                return Err(CpuResidentError::invalid(
                    "the vision tower's copied constants exceed the model's promise",
                ));
            }
            backend
                .back_memory_all(&[(ChargeClass::Fixed, backed), (ChargeClass::Weights, copied)])?;
            let record = backend
                .residents_mut()
                .loads
                .get_mut(&raw)
                .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
            record.vision = Some(model);
            record.vision_store = Some(store);
            record.vision_seats = seats;
            record.workspace_backed = backed;
            record.model_backed += copied;
            release_constants(backend, raw)?;
            let (model, generation) = backend.raw_for_graph();
            backend
                .residents_mut()
                .loads
                .get_mut(&raw)
                .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?
                .model = Some(model);
            backend.residents_mut().models.insert(model, raw);
            return Ok(ModelHandle::new(model, generation));
        }
        if crate::post_norm_resident::is_post_norm(
            record.profile.decode_body().map_err(artifact)?.profile_kind,
        ) {
            let (model, backed, copied) = crate::post_norm_resident::seal(
                &metadata,
                &record.snapshot,
                &record.weights,
                &record.constants,
                record.positions,
                record.workspace_reserved,
                crate::placement::page_bytes(),
            )?;
            // the vectors copied out of the constants are the model's, backed against the begin's bookkeeping promise,
            // and the span then goes back (`release_constants`); one encode's working rows are the workspace's
            if record
                .model_backed
                .checked_add(copied)
                .is_none_or(|total| total > record.model_reserved)
            {
                return Err(CpuResidentError::invalid(
                    "the post-norm encoder's copied constants exceed the model's promise",
                ));
            }
            backend
                .back_memory_all(&[(ChargeClass::Fixed, backed), (ChargeClass::Weights, copied)])?;
            let record = backend
                .residents_mut()
                .loads
                .get_mut(&raw)
                .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
            record.post_norm = Some(model);
            record.workspace_backed = backed;
            record.model_backed += copied;
            release_constants(backend, raw)?;
            let (model, generation) = backend.raw_for_graph();
            backend
                .residents_mut()
                .loads
                .get_mut(&raw)
                .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?
                .model = Some(model);
            backend.residents_mut().models.insert(model, raw);
            return Ok(ModelHandle::new(model, generation));
        }
        if crate::hybrid_resident::is_hybrid(
            record.profile.decode_body().map_err(artifact)?.profile_kind,
        ) {
            let (program, seats, backed, copied) = crate::hybrid_resident::seal(
                &metadata,
                &record.snapshot,
                &record.weights,
                &record.constants,
                // the prompt's product is the load's plan's, the integer one unless the plan asked for `f32` (owner decision of 2026-11-06)
                record
                    .precision
                    .as_ref()
                    .and_then(|chosen| chosen.compute)
                    .unwrap_or(crate::encoder_int::Compute::Int),
                // a decode token's product and the head's are the plan's `decode-activation`, the exact one where it names none (no backend default: the host's
                // plan decides; owner decision of 2026-11-25)
                record
                    .precision
                    .as_ref()
                    .and_then(|chosen| chosen.decode_compute)
                    .unwrap_or(crate::encoder_int::Compute::Exact),
                record.policy.seats,
                crate::placement::pool_mode(&record.policy)
                    == crate::placement::PoolMode::OneBudget,
                record.positions,
                record.workspace_reserved,
                crate::placement::page_bytes(),
            )?;
            // the load's key/value pool: its table and its arenas, nothing backed (ADR-0069 B3)
            let kv_pool = program
                .kv_pool(record.positions, record.policy.seats as usize)
                .map_err(|e| CpuResidentError::invalid(e.to_string()))?;
            let kv_tier = kv_tier_of(record, &kv_pool)?;
            let window = record.positions;
            // the vector arena and layer table copied out of the constants are the model's, backed
            // against the begin's bookkeeping promise
            if record
                .model_backed
                .checked_add(copied)
                .is_none_or(|backed| backed > record.model_reserved)
            {
                return Err(CpuResidentError::invalid(
                    "the hybrid's copied constants exceed the model's promise",
                ));
            }
            let tier_charge = charge_kv_tier(backend, kv_tier.as_ref())?;
            // (the tier's and the parts scratch's are one fixed part from here: backed, kept and refunded together)
            let tiered = kv_tier.is_some();
            let tier_charge = match charge_parts(
                backend,
                crate::hybrid_engine::parts_bytes(program.widths.parts(), window, tiered),
                || program.hold_parts(window, tiered),
            ) {
                Ok(parts) => tier_charge + parts,
                Err(error) => {
                    backend.refund_memory(ChargeClass::Fixed, tier_charge, 0)?;
                    return Err(error);
                }
            };
            if let Err(error) = backend.back_memory_all(&[
                (ChargeClass::Fixed, backed + tier_charge),
                (ChargeClass::Weights, copied),
            ]) {
                backend.refund_memory(ChargeClass::Fixed, tier_charge, 0)?;
                return Err(error.into());
            }
            let record = backend
                .residents_mut()
                .loads
                .get_mut(&raw)
                .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
            // under one budget the pool's extents are grants of the load's account (ADR-0069 step 4)
            if let Some(account) = record.budget_account.clone() {
                let granule = account.granule();
                kv_pool
                    .adopt_account(Some(account))
                    .map_err(|short| CpuResidentError::busy(format!("{short:?}")))?;
                kv_pool.note_extents(granule);
            }
            record.kv_pool = Some(kv_pool);
            record.kv_tier = kv_tier;
            record.workspace_reserved += tier_charge;
            record.hybrid = Some(program);
            record.hybrid_seats = seats;
            record.workspace_backed = backed + tier_charge;
            record.model_backed += copied;
            release_constants(backend, raw)?;
            let (model, generation) = backend.raw_for_graph();
            backend
                .residents_mut()
                .loads
                .get_mut(&raw)
                .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?
                .model = Some(model);
            backend.residents_mut().models.insert(model, raw);
            return Ok(ModelHandle::new(model, generation));
        }
        if crate::dense_resident::is_dense(
            record.profile.decode_body().map_err(artifact)?.profile_kind,
        ) {
            let (program, seats, backed, copied) = crate::dense_resident::seal(
                &metadata,
                &record.snapshot,
                record.weights.len(),
                &record.constants,
                // the integer product (Q8 activations against the weights' own codes) for the prompt AND the decode unless the load's plan asked for `f32` (owner decision of 2026-11-07;
                // `--prompt-precision exact` is the opt-out)
                record
                    .precision
                    .as_ref()
                    .and_then(|chosen| chosen.compute)
                    .unwrap_or(crate::encoder_int::Compute::Int),
                record.policy.seats,
                crate::placement::pool_mode(&record.policy)
                    == crate::placement::PoolMode::OneBudget,
                record.positions,
                record.workspace_reserved,
                crate::placement::page_bytes(),
            )?;
            // the load's key/value pool: its table and its arenas, nothing backed (ADR-0069 B3)
            let kv_pool = program
                .kv_pool(record.positions, record.policy.seats as usize)
                .map_err(|e| CpuResidentError::invalid(e.to_string()))?;
            let kv_tier = kv_tier_of(record, &kv_pool)?;
            if record
                .model_backed
                .checked_add(copied)
                .is_none_or(|backed| backed > record.model_reserved)
            {
                return Err(CpuResidentError::invalid(
                    "the dense decoder's copied constants exceed the model's promise",
                ));
            }
            let window = record.positions;
            let tier_charge = charge_kv_tier(backend, kv_tier.as_ref())?;
            // (the tier's and the parts scratch's are one fixed part from here: backed, kept and refunded together; a
            // load with a tier attends a seat past the stream window in parts, any other by its in-memory road alone)
            let tiered = kv_tier.is_some();
            let tier_charge = match charge_parts(
                backend,
                crate::hybrid_engine::parts_bytes(program.parts_widths(), window, tiered),
                || program.hold_parts(window, tiered),
            ) {
                Ok(parts) => tier_charge + parts,
                Err(error) => {
                    backend.refund_memory(ChargeClass::Fixed, tier_charge, 0)?;
                    return Err(error);
                }
            };
            if let Err(error) = backend.back_memory_all(&[
                (ChargeClass::Fixed, backed + tier_charge),
                (ChargeClass::Weights, copied),
            ]) {
                backend.refund_memory(ChargeClass::Fixed, tier_charge, 0)?;
                return Err(error.into());
            }
            let record = backend
                .residents_mut()
                .loads
                .get_mut(&raw)
                .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
            // under one budget the pool's extents are grants of the load's account (ADR-0069 step 4)
            if let Some(account) = record.budget_account.clone() {
                let granule = account.granule();
                kv_pool
                    .adopt_account(Some(account))
                    .map_err(|short| CpuResidentError::busy(format!("{short:?}")))?;
                kv_pool.note_extents(granule);
            }
            record.kv_pool = Some(kv_pool);
            record.kv_tier = kv_tier;
            record.workspace_reserved += tier_charge;
            record.dense = Some(program);
            record.dense_seats = seats;
            record.workspace_backed = backed + tier_charge;
            record.model_backed += copied;
            release_constants(backend, raw)?;
            let (model, generation) = backend.raw_for_graph();
            backend
                .residents_mut()
                .loads
                .get_mut(&raw)
                .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?
                .model = Some(model);
            backend.residents_mut().models.insert(model, raw);
            return Ok(ModelHandle::new(model, generation));
        }
        let mut program = CpuEncoderProgram::new(
            record.profile.decode_body().map_err(artifact)?.profile_kind,
            metadata,
            &record.constants,
        )
        .map_err(program_load_refusal)?;
        program.compute = crate::encoder_int::Compute::of_load(
            record.precision.as_ref().and_then(|chosen| chosen.compute),
        );
        // **An integer-only model needs no decoded plane** (ADR-0016 amendment of 2026-11-05, proposed): when every plane is computed in integers the
        // decoded-plane scratch of each seat shrinks to the head's one row
        program.cut_decoded_scratch().map_err(artifact)?;
        // **The reservation is re-cut to the program's allocations** (owner decision of 2026-11-16, ADR-0016 amendment of
        // that date): the begin sized it from the shape; the program names each product's format, its compute mode and
        // EmbeddingGemma 2's per-layer products. What the begin reserved past them goes first to the prepared tiles the begin
        // could not hold and is otherwise given back; what they need past it is reserved now, or the seal is refused `BUSY`
        // with nothing changed.
        let page = crate::placement::page_bytes();
        let requests = u64::from(crate::encoder_sizing::request_scratches(
            crate::placement::pool_mode(&record.policy),
            record.policy.seats,
        ));
        let (demand, need) = program_need(&program, record, page)?;
        // (the tiles still wanted, held to the device ceiling's room beside the workspace the program needs, ABI 64)
        let cut = recut(
            record.workspace_reserved,
            need,
            record
                .prepared_wanted
                .saturating_sub(record.prepared_charge)
                .min(
                    prepared_room_under_the_device(record, need)
                        .saturating_sub(record.prepared_charge),
                ),
        );
        eprintln!(
            "tenta cpu encoder_reserve requests={requests} begin={} program={need} scratch={} transients={} given_back={} \
             to_prepared={} reserved_more={}",
            record.workspace_reserved,
            demand.scratch * requests,
            demand.transients * requests,
            cut.given_back,
            cut.moved,
            cut.short,
        );
        let moved = cut.moved;
        let prepared_charge = record.prepared_charge + moved;
        let model_reserved = record.model_reserved + moved;
        let workspace_reserved = need;
        if record.prepared_wanted > 0 {
            eprintln!(
                "tenta cpu prepared_weights={} bytes={prepared_charge} wanted={} decoded_scratch={}",
                if prepared_charge > 0 { "on" } else { "off" },
                record.prepared_wanted,
                if moved > 0 { "released" } else { "kept" },
            );
        }
        // the prepared Q8 tiles the begin promised, and what the seal added (none when it could not): backed whole here, filled by the requests that need them
        if prepared_charge > 0 {
            program.prepared = Some(Arc::new(crate::encoder_int::PreparedWeights::new(
                prepared_charge,
            )));
        }
        let vector_bytes = (program.plan.vector_values.capacity() as u64)
            .checked_mul(4)
            .ok_or_else(|| CpuResidentError::invalid("CPU parameter vectors overflow"))?;
        let vector_charge =
            charge(vector_bytes, crate::placement::page_bytes()).map_err(artifact)?;
        if record
            .model_backed
            .checked_add(vector_charge)
            .and_then(|n| n.checked_add(prepared_charge))
            .is_none_or(|backed| backed > model_reserved)
        {
            return Err(CpuResidentError::invalid(
                "CPU retained vectors exceed model bookkeeping promise",
            ));
        }
        let planned = CpuEncoderScratch::planned_charge(
            &program,
            record.working_positions,
            record.positions,
            page,
        )
        .map_err(artifact)?
        .checked_mul(requests)
        .ok_or_else(|| CpuResidentError::invalid("CPU workspace list overflow"))?;
        if planned > workspace_reserved {
            return Err(CpuResidentError::invalid(
                "CPU actual allocation list exceeds pre-admitted workspace bound",
            ));
        }
        let mut prepared = Vec::new();
        prepared
            .try_reserve_exact(requests as usize)
            .map_err(|e| CpuResidentError::busy(e.to_string()))?;
        let mut backed = 0u64;
        for _ in 0..requests {
            let scratch =
                CpuEncoderScratch::new(&program, record.working_positions, record.positions)
                    .map_err(|error| CpuResidentError::busy(error.to_string()))?;
            backed = backed
                .checked_add(
                    scratch
                        .charged_bytes(crate::placement::page_bytes())
                        .map_err(artifact)?,
                )
                .ok_or_else(|| CpuResidentError::invalid("CPU workspace list overflow"))?;
            prepared.push(scratch);
        }
        if backed > workspace_reserved {
            return Err(CpuResidentError::invalid(
                "CPU actual allocation list exceeds pre-admitted workspace bound",
            ));
        }
        let program = Arc::new(program);
        let model_backing = vector_charge
            .checked_add(prepared_charge)
            .ok_or_else(|| CpuResidentError::invalid("CPU publication backing overflow"))?;
        settle_workspace(backend, raw, need, cut, (backed, model_backing))?;
        let record = backend
            .residents_mut()
            .loads
            .get_mut(&raw)
            .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
        record.program = Some(program);
        record.scratches = prepared;
        release_constants(backend, raw)?;
        let (model, generation) = backend.raw_for_graph();
        backend
            .residents_mut()
            .loads
            .get_mut(&raw)
            .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?
            .model = Some(model);
        backend.residents_mut().models.insert(model, raw);
        Ok(ModelHandle::new(model, generation))
    })();
    if result
        .as_ref()
        .is_err_and(|e| e.status() == Status::INVALID)
    {
        poison(backend, raw)?;
    }
    result
}

pub(crate) fn capacity(
    backend: &CpuBackend,
    workspace: WorkspaceHandle,
    context: &ModelLoadContextRepr,
) -> Result<WorkspaceCapacityRepr, CpuResidentError> {
    context
        .admit(GroupFunction::GetWorkspaceCapacity)
        .map_err(artifact)?;
    let raw = *backend
        .residents()
        .workspaces
        .get(&workspace.0.raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU workspace"))?;
    let record = backend
        .residents()
        .loads
        .get(&raw)
        .ok_or_else(already_released)?;
    check_owner(record, context, workspace.generation())?;
    if record.workspace_released {
        return Err(already_released());
    }
    Ok(WorkspaceCapacityRepr {
        struct_size: std::mem::size_of::<WorkspaceCapacityRepr>(),
        served_window: record.positions as u64,
        seats: record.policy.seats,
        seats_reserved: 0,
        admission_padding: 0,
        pool_blocks: (record.positions.div_ceil(16) * record.policy.seats as usize) as u64,
    })
}

pub(crate) fn abort(
    backend: &mut CpuBackend,
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: &ModelLoadContextRepr,
) -> Result<(), CpuResidentError> {
    if backend.residents().retired.contains_key(&load.0.raw) {
        let ack = retired_owner(
            backend,
            load.0.raw,
            context,
            load.generation(),
            GroupFunction::AbortModelLoad,
        )?;
        if ack.workspace == workspace.0.raw
            && workspace.generation() == ack.incarnation
            && ack.aborted
        {
            return Ok(());
        }
        return Err(already_released());
    }
    let raw = load_of(backend, load, context, GroupFunction::AbortModelLoad)?;
    let record = &backend.residents().loads[&raw];
    if record.workspace != workspace.0.raw
        || workspace.generation() != record.incarnation
        || record.sealed()
    {
        return Err(CpuResidentError::invalid(
            "CPU abort association or sealed load",
        ));
    }
    retire(backend, raw, true)
}

pub(crate) fn release(
    backend: &mut CpuBackend,
    raw: u64,
    context: &ModelLoadContextRepr,
    workspace: bool,
    generation: u64,
) -> Result<(), CpuResidentError> {
    let function = if workspace {
        GroupFunction::ReleaseWorkspace
    } else {
        GroupFunction::ReleaseModel
    };
    context.admit(function).map_err(artifact)?;
    let load = if workspace {
        backend.residents().workspaces.get(&raw)
    } else {
        backend.residents().models.get(&raw)
    }
    .copied()
    .ok_or_else(|| CpuResidentError::invalid("CPU release handle"))?;
    if backend.residents().retired.contains_key(&load) {
        retired_owner(backend, load, context, generation, function)?;
        return Err(already_released());
    }
    let record = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| CpuResidentError::invalid("CPU release model"))?;
    check_owner(record, context, generation)?;
    if record.claimed.iter().any(|held| *held) {
        return Err(CpuResidentError::busy(
            "a CPU encoder call holds the workspace",
        ));
    }
    if workspace {
        if record.workspace_released {
            return Err(already_released());
        }
        if record.model.is_none() {
            return Err(CpuResidentError::invalid(
                "CPU loading workspace must be aborted",
            ));
        }
        record.workspace_released = true;
    } else {
        if record.model_released {
            return Err(already_released());
        }
        record.model_released = true;
    }
    // **A released model is paired with nothing** (ABI 38): a text model's tower takes windows
    // again, and a tower's text models embed their pads as a model with no tower does.
    for record in backend.residents_mut().loads.values_mut() {
        if record.tower == Some(load) {
            record.tower = None;
        }
    }
    if let Some(record) = backend.residents_mut().loads.get_mut(&load) {
        record.tower = None;
    }
    collect_released(backend)
}

#[cfg(test)]
#[path = "encoder_load_tests.rs"]
pub(crate) mod tests;

/// **A sealed hybrid installed without its artifact** (tests only, TF-P02-104 slice 3): a synthetic
/// program and weights arena put where a seal puts them, on an open device, with `seats` seats of
/// `positions` positions, so the words that step a hybrid can be held to the engine's bits on a
/// model small enough to build in a test. No charge is reserved or backed; `host::reset` takes it
/// away. Answers the model and workspace handles a seat context names.
#[cfg(test)]
pub(crate) fn install_hybrid_for_test(
    backend: &mut CpuBackend,
    device: DeviceHandle,
    program: crate::hybrid_engine::HybridProgram,
    weights: Vec<u8>,
    seats: u32,
    positions: usize,
) -> Result<(ModelHandle, WorkspaceHandle), CpuResidentError> {
    let raw = backend.device_raw_for_graph(device)?;
    let security = backend.device_security_for_graph(raw)?;
    let profile = resident_profiles()
        .map_err(artifact)?
        .iter()
        .find(|profile| profile.name == "qwen35-hybrid")
        .ok_or_else(|| CpuResidentError::invalid("the qwen35-hybrid profile"))?;
    let hash = |byte: u8| -> Result<tenta_core_types::ContentHash, CpuResidentError> {
        Ok(tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::new("test-hybrid", 1).map_err(artifact)?,
            [byte; 32],
        ))
    };
    let manifest = ExecutionManifest {
        profile: profile.descriptor(),
        model_snapshot_hash: hash(1)?,
        binding_schema_id: "decode-v1".to_owned(),
        binding_schema_version: 1,
        binding_schema_hash: decoder_binding()?.hash,
        schedule_class: 1,
        schedule_hash: hash(2)?,
        spans: Vec::new(),
        tensors: Vec::new(),
        sections: Vec::new(),
        regions: Vec::new(),
    };
    let zero = ContentHashRepr::ZERO;
    let shape = ModelShapeRepr {
        struct_size: std::mem::size_of::<ModelShapeRepr>(),
        layers: program.layers.len() as u64,
        hidden: program.widths.hidden as u64,
        feed_forward: program.widths.feed_forward as u64,
        query_heads: program.widths.query_heads as u64,
        kv_heads: program.widths.kv_heads as u64,
        head_dim: program.widths.head_dim as u64,
        kv_elements: program.widths.kv() as u64,
        rotary_dim: program.widths.rotary_dim as u64,
        rope_base_bits: program.rope_base.to_bits(),
        epsilon_bits: program.epsilon.to_bits(),
        context: positions as u64,
        vocabulary: program.widths.vocabulary as u64,
        recurrence_present: 1,
        recurrence_reserved: 0,
        recurrence_state: program.widths.state as u64,
        recurrence_key_heads: program.widths.key_heads as u64,
        recurrence_value_heads: program.widths.value_heads as u64,
        recurrence_conv_kernel: program.widths.conv_kernel as u64,
        recurrence_full_attention_interval: program.full_attention_interval as u64,
        moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
        stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
    };
    let snapshot = ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: zero,
        source_artifact_length: 0,
        profile: ProfileRefRepr::new(profile.name, profile.version, zero, zero)
            .map_err(artifact)?,
        shape_hash: zero,
        shape,
        pinned_model_hash: zero,
        pinned_processors_hash: zero,
        pinned_configuration_hash: zero,
        snapshot_hash: zero,
    };
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats,
        seats_reserved: 0,
        selected_context: positions as u64,
        prefill_chunk_tokens: 256,
    };
    let kv_pool = program
        .kv_pool(positions, seats as usize)
        .map_err(|e| CpuResidentError::invalid(e.to_string()))?;
    let mut hybrid_seats = Vec::new();
    for _ in 0..seats {
        hybrid_seats.push(Some(
            program
                .seat_in(&kv_pool)
                .map_err(|e| CpuResidentError::invalid(e.to_string()))?,
        ));
    }
    let count = seats as usize;
    let (load, generation) = backend.raw_for_graph();
    let (workspace, _) = backend.raw_for_graph();
    let (model, _) = backend.raw_for_graph();
    let mut record = CpuResidentLoad {
        device: raw,
        security,
        incarnation: generation,
        source: SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 0,
            parent_incarnation: 0,
            row_id: 0,
            row_incarnation: 0,
            transport_incarnation: 0,
            operation_nonce: 0,
        },
        committed: BTreeMap::new(),
        workspace,
        model: Some(model),
        snapshot,
        manifest,
        profile,
        policy,
        positions,
        working_positions: positions,
        weights: Arc::new(weights),
        constants: Vec::new(),
        constant_written: Vec::new(),
        metadata: Vec::new(),
        metadata_written: Vec::new(),
        weights_verified: LeafLedger::from_tensors(0, &[]).map_err(artifact)?,
        program: None,
        scratches: Vec::new(),
        whisper: None,
        voice: None,
        speech_seats: Vec::new(),
        vision: None,
        vision_seats: Vec::new(),
        vision_store: None,
        post_norm: None,
        hybrid: Some(Arc::new(program)),
        hybrid_seats,
        dense: None,
        dense_seats: Vec::new(),
        kv_pool: Some(kv_pool),
        disk_directory: None,
        kv_tier: None,
        window_owed: None,
        hybrid_parked: BTreeMap::new(),
        hybrid_park_budget: 0,
        hybrid_published: BTreeMap::new(),
        snapshot_budget: 0,
        precision: None,
        tower: None,
        acquired: vec![true; count],
        claimed: vec![false; count],
        promises: vec![0; count],
        held: vec![0; count],
        occupancy: vec![u64::MAX; count],
        before_available: 0,
        model_reserved: 0,
        prepared_charge: 0,
        prepared_wanted: 0,
        workspace_reserved: 0,
        model_backed: 0,
        arena_charge: 0,
        workspace_backed: 0,
        model_released: false,
        workspace_released: false,
        poisoned: false,
        budget_account: None,
        pool_reserved: 0,
        pool_backed: 0,
        loading_records: None,
        seat_unbacked: BTreeMap::new(),
        records: crate::seat_lifecycle::seat_records(count),
        spare_seats: BTreeMap::new(),
    };
    // the installed seats are records of the workspace's record pools, as a seat `make_live` made is (ADR-0069 step 4)
    crate::seat_lifecycle::adopt_made_seats(&mut record);
    let residents = backend.residents_mut();
    residents.workspaces.insert(workspace, load);
    residents.models.insert(model, load);
    residents.loads.insert(load, record);
    Ok((
        ModelHandle::new(model, generation),
        WorkspaceHandle::new(workspace, generation),
    ))
}

/// **Why a load is refused a key/value disk store** (role 21, ABI 66), `None` for the two that take it: the
/// qwen35-hybrid, whose seats fold a recurrence and never rewind, and the dense decoder, whose seats rewind (ADR-0069's
/// amendment of 2026-11-25: a step below what its seat holds cuts the blocks past its base and fills the block it
/// begins inside back, `seat_lifecycle::make_writes_ready`). Any other model holds no pool.
pub(crate) const fn disk_store_refusal(recurrent: bool, dense: bool) -> Option<&'static str> {
    if recurrent || dense {
        None
    } else {
        Some(
            "the plan requires kv-disk-store, and this model holds no key/value pool to keep on disk",
        )
    }
}

/// **The key/value disk tier of a load's pool** (plan role 21, ADR-0069 B3 step 2), made at the seal where the plan named
/// the role: its store of disk slots and its file in the directory group 46 named. A plan that named the role for a load
/// told no directory is refused by name, nothing made.
fn kv_tier_of(
    record: &CpuResidentLoad,
    kv_pool: &Arc<crate::kv_arena::CpuKvArenas>,
) -> Result<Option<crate::kv_tier::CpuKvTier>, CpuResidentError> {
    let bytes = record
        .precision
        .as_ref()
        .map_or(0, |chosen| chosen.disk_bytes);
    if bytes == 0 {
        // **the whole window is owed where no tier lies below the pool** (`CpuResidentLoad::window_owed`: the plan word
        // answered it already; this is the seal of a load sent no plan)
        return match record.window_owed.as_ref() {
            Some(owed) => Err(CpuResidentError::unsupported(owed.clone())),
            None => Ok(None),
        };
    }
    let directory = record.disk_directory.as_deref().ok_or_else(|| {
        CpuResidentError::invalid(
            "the plan names kv-disk-store and the load was told no disk directory (group 46)",
        )
    })?;
    // (a plan that asks the seal gets a sealed file or no tier: `CpuKvTier::create_sealed`)
    if record
        .precision
        .as_ref()
        .is_some_and(|chosen| chosen.disk_sealed)
    {
        crate::kv_tier::CpuKvTier::create_sealed(kv_pool, directory, bytes).map(Some)
    } else {
        crate::kv_tier::CpuKvTier::create(kv_pool, directory, bytes).map(Some)
    }
}

/// **Charges a load's key/value disk tier to the workspace** (a part of the CPU's measured ledger, `ChargeClass::Fixed`):
/// what the tier holds in host memory (`CpuKvTier::resident_bytes`: the store's seals and scratch, the stream window, the
/// copy buffer), reserved here and backed with the seal's workspace; zero without a tier. A device without the room
/// refuses the seal by name, a figure past a word is refused `INVALID` by name.
fn charge_kv_tier(
    backend: &mut CpuBackend,
    tier: Option<&crate::kv_tier::CpuKvTier>,
) -> Result<u64, CpuResidentError> {
    let Some(tier) = tier else {
        return Ok(0);
    };
    let bytes = tier.resident_bytes()?;
    Ok(backend.reserve_memory(ChargeClass::Fixed, bytes)?)
}

/// **The load's parts scratch reserved and made at the seal** (`HybridProgram::parts`, `DenseProgram::parts`): the
/// scores and sums of a row group attended part by part, one buffer a load, reserved for `bytes`
/// (`hybrid_engine::parts_bytes` over the window: a hybrid's plan that names the disk tier or a window whose keys reach
/// the in-memory threshold, a dense decoder's window alone) and allocated by `hold`; zero otherwise. The plan's
/// working-set word prices the same figure (`plugin::with_parts`). A device without the room refuses the seal by name.
fn charge_parts(
    backend: &mut CpuBackend,
    bytes: Option<u64>,
    hold: impl FnOnce() -> std::io::Result<()>,
) -> Result<u64, CpuResidentError> {
    let bytes =
        bytes.ok_or_else(|| CpuResidentError::invalid("the parts scratch is past a word"))?;
    if bytes == 0 {
        return Ok(0);
    }
    let reserved = backend.reserve_memory(ChargeClass::Fixed, bytes)?;
    if let Err(error) = hold() {
        backend.refund_memory(ChargeClass::Fixed, reserved, 0)?;
        return Err(CpuResidentError::invalid(format!(
            "the parts scratch of {bytes} bytes: {error}"
        )));
    }
    Ok(reserved)
}

/// **Sets the directory the load makes its own unnamed disk files in** (group 46 `set_disk_directory`, ABI 66, ADR-0013
/// amendment of 2026-11-22): once, on a load between its begin and its first chunk, refused `INVALID` otherwise (a
/// load nobody began, a load written to, sealed or poisoned, a directory set already) and for a directory in which no
/// unnamed file can be made (a probe of the tier's own file, made and dropped). Policy input, never authority: the
/// backend falls back to no other directory.
pub(crate) fn set_disk_directory(
    backend: &mut CpuBackend,
    load: ModelLoadHandle,
    context: &ModelLoadContextRepr,
    directory: &tenta_device::plugin::repr::DiskDirectoryRepr,
) -> Result<(), CpuResidentError> {
    let raw = load_of(backend, load, context, GroupFunction::SetDiskDirectory)?;
    let path = std::path::PathBuf::from(directory.directory().map_err(artifact)?);
    {
        let record = backend
            .residents()
            .loads
            .get(&raw)
            .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
        if record.poisoned || record.sealed() || record.model_released {
            return Err(CpuResidentError::invalid("CPU disk directory load state"));
        }
        if !record.committed.is_empty() || record.disk_directory.is_some() {
            return Err(CpuResidentError::invalid(
                "the disk directory is set once, before the first chunk",
            ));
        }
    }
    crate::kv_tier::probe_directory(&path)?;
    backend
        .residents_mut()
        .loads
        .get_mut(&raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?
        .disk_directory = Some(path);
    Ok(())
}

/// **Sets a load's compute-precision plan** (ADR-0050): once, before the first chunk. A required entry this backend
/// does not compute is refused with nothing changed.
pub(crate) fn set_precision_plan(
    backend: &mut CpuBackend,
    load: ModelLoadHandle,
    context: &ModelLoadContextRepr,
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> Result<Vec<tenta_device::plugin::repr::PrecisionRoleRepr>, CpuResidentError> {
    let raw = load_of(backend, load, context, GroupFunction::SetPrecisionPlan)?;
    // each family resolves the plan its own way, the pricing word's too (`precision::PlanFamily`): the dense decoder's
    // mode is its plan's alone (owner decision of 2026-11-05), the `qwen35-hybrid` decoder computes its decode tokens in
    // either product and the Whisper decoder in the exact one only
    let family = backend
        .residents()
        .loads
        .get(&raw)
        .and_then(|record| record.profile.decode_body().ok())
        .map(|body| body.profile_kind);
    let decoder = family.is_some_and(crate::dense_resident::is_dense);
    let family = family.map_or(
        crate::precision::PlanFamily::OneProduct,
        crate::precision::PlanFamily::of_kind,
    );
    let hybrid = matches!(family, crate::precision::PlanFamily::TwoModes { .. });
    let chosen = family
        .resolve(plan)
        .map_err(CpuResidentError::unsupported)?;
    let recurrent = backend
        .residents()
        .loads
        .get(&raw)
        .and_then(|record| record.profile.decode_body().ok())
        .is_some_and(|body| crate::hybrid_resident::is_hybrid(body.profile_kind));
    if chosen.disk_bytes > 0
        && let Some(refusal) = disk_store_refusal(recurrent, decoder)
    {
        return Err(CpuResidentError::unsupported(refusal));
    }
    let record = backend
        .residents_mut()
        .loads
        .get_mut(&raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
    if record.poisoned || record.sealed() || record.model_released {
        return Err(CpuResidentError::invalid("CPU precision load state"));
    }
    if !record.committed.is_empty() || record.precision.is_some() {
        return Err(CpuResidentError::busy(
            "the precision plan is set once, before the first chunk",
        ));
    }
    // **The plan's accounting is the workspace's** (ABI 50): either mismatch is refused with nothing changed
    crate::placement::accounting_is_the_workspaces(chosen.pool_mode(), &record.policy)?;
    // **a plan that names no key/value disk store is owed the whole window** (`CpuResidentLoad::window_owed`: the begin
    // held `P` and the room to the tier's floor, the least any plan serves with): refused in the begin's own words,
    // nothing changed and no chunk read yet
    if chosen.disk_bytes == 0
        && let Some(owed) = record.window_owed.as_ref()
    {
        return Err(CpuResidentError::unsupported(owed.clone()));
    }
    // **a model's `@budget` must hold the records it serves one request with** (ABI 52): a cap short of them is refused by
    // name with nothing changed; the seal puts it on the account
    crate::seat_lifecycle::admit_account_cap(record, chosen.account_cap, chosen.disk_bytes > 0)?;
    let answers = chosen.answers.clone();
    record.precision = Some(chosen);
    // **a text encoder's tiles are held to the device ceiling's room** (ABI 64): the decoders and the speech and vision
    // models' second layouts are not optimisations a ceiling may cut
    if !hybrid && !decoder {
        cut_prepared_to_the_device_room(backend, raw)?;
    }
    Ok(answers)
}

/// **The effective plan of the seat's sealed model**: what its products really compute.
pub(crate) fn get_precision_plan(
    backend: &CpuBackend,
    seat: &tenta_device::plugin::repr::SeatContextRepr,
) -> Result<Vec<tenta_device::plugin::repr::PrecisionRoleRepr>, CpuResidentError> {
    let raw = crate::encoder_runtime::seat_load(backend, seat, GroupFunction::GetPrecisionPlan)
        .or_else(|_| {
            // a speech, vision or hybrid seat: the model is still the seat's
            backend
                .residents()
                .models
                .get(&seat.model.0.raw)
                .copied()
                .ok_or_else(|| CpuResidentError::invalid("CPU model"))
        })?;
    let record = backend
        .residents()
        .loads
        .get(&raw)
        .ok_or_else(|| CpuResidentError::invalid("CPU load absent"))?;
    if let Some(program) = record.dense.as_ref() {
        // the dense decoder: integer-capable, its mode its plan's
        return Ok(crate::precision::effective(
            record.precision.as_ref(),
            true,
            program.compute,
        ));
    }
    if let Some(model) = record.whisper.as_ref() {
        // the speech model: its encoder in the plan's product, its decoder in the exact one
        return Ok(crate::precision::effective_hybrid(
            record.precision.as_ref(),
            model.compute(),
            crate::encoder_int::Compute::Exact,
        ));
    }
    if let Some(program) = record.hybrid.as_ref() {
        // the hybrid: its prompt tokens in the plan's prompt product, its decode tokens and its head in the plan's decode product
        return Ok(crate::precision::effective_hybrid(
            record.precision.as_ref(),
            program.prompt_compute,
            program.decode_compute,
        ));
    }
    let (encoder, compute) = record
        .program
        .as_ref()
        .map_or((false, crate::encoder_int::Compute::default()), |program| {
            (true, program.compute)
        });
    Ok(crate::precision::effective(
        record.precision.as_ref(),
        encoder,
        compute,
    ))
}
