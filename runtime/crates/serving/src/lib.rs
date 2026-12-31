// =============================================================================
// File: lib.rs
// Description: The serving core: one entry, entered identically by HTTP and by the CLI, realising
//              chapter 38.1 and 38.2 over the contracts the rest of the wave built.
// Example: let answer = entry.serve(&request, &ports, &mut runtime, ..)?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! `ARCH-BENCHMARKING` says every benchmark goes down the same path as production traffic and that
//! no entry point bypasses admission, tokenization, the scheduler, sampling and detokenization.
//! `ADR-0004` names the path that sentence is about: **one public entry of this crate, realising
//! `ARCH-REQUEST-FLOW`, called by the same code whether the request arrived over HTTP or through
//! `runtime/tools/tenta`.** Every measurement that does not come in through it is diagnostic.
//!
//! [`entry::ServingEntry::serve`] is that entry. What follows is what makes the sentence true
//! rather than aspirational.
//!
//! ## One request type, so there is one path
//!
//! [`request::ServingRequest`] is what the entry takes. The HTTP reader's whole job is to build
//! one; the CLI builds the same value directly. Two request types would be two paths that happened
//! to call one function, and their first divergence would be invisible.
//!
//! ## One entry, enforced from outside the crate
//!
//! A test inside this crate cannot prove that nothing goes round it, because the change that adds
//! the bypass can delete the test. `runtime/tools/task-validator` therefore reads
//! `data/measured-path.md` and the manifests, and refuses a direct edge from the binary to any
//! crate this core reaches — `E139` — and an allowlist line that has stopped being true — `E140`.
//! Those rules stand outside both manifests they compare.
//!
//! ## One measurement point, and only this crate may name the production path
//!
//! `ADR-0004` point 3 derives the point rather than choosing it: emission happens only after the
//! commit that produced the fragment, so the instant a number is taken against is the instant the
//! core hands the transport a fragment, indexed by `OutputSequence`. That identifier is
//! [`measure::SERVING_EMISSION_POINT`]. And `MeasuredPath::ProductionServing` is now
//! `#[non_exhaustive]` in `tenta-telemetry`: it cannot be written by name outside that crate, and
//! the macro that mints it refuses to expand outside this one.
//!
//! **Corrected 2026-08-22, round 5.** Until that date the mint was also re-issued here as a public
//! function, so every dependent of this crate — `runtime/tools/tenta` among them — obtained a
//! production token in one line. It is `pub(crate)` now, and a doctest is compiled as its own
//! crate against this one, so the route the critic panel took is a compilation error:
//!
//! ```compile_fail
//! let _ = tenta_serving::production_measured_path();
//! ```
//!
//! **Corrected 2026-08-25.** Entering the entry was the whole of what the production label meant,
//! and it is strictly weaker than what the label stands for: the stack beneath the entry is
//! trait-shaped ([`ports`]), this crate ships the fixture wiring on purpose, and a `ServingCell`
//! built over it — `StubBackend`, no device — obtained `production-serving` and explained itself in
//! a note beside the number. `ARCHITECTURE.md` chapter 37 bans exactly that entrance. The label now
//! requires the second thing it claims: [`ports::FlowRuntime::attested_device`] is what the
//! backend attests it ran on, the entry records it on the answer, and
//! [`measure::ServingCell::reduce`] mints the production token only for a cell whose every answer
//! attested the same hardware. A cell taken with nothing under the entry reduces as
//! `diagnostic-harness` and `GateResult::admit` refuses it.
//!
//! **Corrected again the same day, and the second correction is the one that matters.** The first
//! version of the paragraph above was true and useless: `executing_device` was a **default method
//! of a public trait** answering `Option<PhysicalDeviceId>`, so the attestation was whatever the
//! implementor cared to write. The critic panel wrapped [`fixture::FixtureRuntime`] in a newtype
//! that delegated `open`, `plan_variants` and `last_device_occupancy` and overrode that one method,
//! and took a fully admitted `GateResult` — `path=production-serving`, `138.8371 tokens/s` — off
//! `StubBackend` on a seat with no device, without touching a line of shipped code. The refusal it
//! did meet came from the variation clause, which is a statistic and not a path.
//!
//! The answer is now a [`DeviceAttestation`], and the one call in the tree reads the identity off
//! an open KFD context instead of taking it as an argument. The panel's newtype is a compilation
//! error, and `a_runtime_the_caller_wrote_cannot_attest_a_device` is that newtype kept as a test.
//!
//! **What this paragraph used to claim, and withdrew on 2026-09-08:** that the type "this crate
//! cannot construct and neither can `runtime/tools/tenta`", its one mint being a macro whose
//! const-assert closes the door. That is false, and `core-types/src/attestation.rs` says so at the
//! constructor: `DeviceAttestation::__attested_by_backend_crate` is `pub`, takes the crate name as
//! an **argument**, and outside a `const` context checks it with an ordinary `assert!`. The
//! const-assert covers the macro, not the type. What actually holds the line is a workspace source
//! sweep — `tenta-telemetry`'s `only_a_backend_crate_attests_an_executing_device` — and a sweep is
//! a convention, not a closure. A critic obtained a genuine attestation of the real card from
//! `runtime/tools/tenta` and reduced it to `path=production-serving`; the transcript is
//! `evidence/TF-P02-055/one-session-one-executor.md`, part fifteen.
//!
//! What crosses the boundary instead is [`measure::ServingCell`]: its samples are read off a
//! [`entry::ServingAnswer`] this entry returned, and its [`measure::ServingReduction`] renders the
//! path as a name rather than handing back the `MeasuredPath` value that `TrialSet::counted` would
//! accept beside anybody's numbers. There is no publicly reachable item in this crate that hands a
//! `MeasuredPathToken` out at all, and `tenta-telemetry`'s
//! `only_the_serving_crate_mints_the_production_path` fails if one appears — under any name and in
//! any shape, in any crate of the workspace. The sweep's own edge is written down where the
//! guarantee is, on `MeasuredPath` in `tenta-telemetry`, rather than implied here.
//!
//! ## What this crate deliberately does not do
//!
//! It schedules nothing and executes nothing. Those are `TF-P02-020`'s and a backend's, and they
//! arrive here as the traits in [`ports`]. An entry with a port missing **refuses**; it does not
//! perform the step by some other means.
//!
//! **The first two items of that list left it, and the reason is the same one both times.** Steps 4
//! and 5 — the chat template and the tokenizer — *are* steps of `ARCH-REQUEST-FLOW`, and
//! `data/measured-path.md` names both in the sentence that argues its conduit list. A step of the
//! flow performed beside the entry is the bypass `ADR-0004` is about, whatever crate it is written
//! in, so the lead's ruling of 2026-08-21 for `tenta-model-formats` and of 2026-08-26 for
//! `tenta-cache` applies to them too: **the edge goes to the core, not the rule.** Step 5 arrived
//! with [`model::FrozenPromptEncoder`]; step 4 arrives with [`template::ModelDeclaredTemplate`],
//! which reads `tokenizer.chat_template` out of the admitted file and evaluates it inside
//! `tenta-templates`' sandbox. Both are still installed **through** [`ports`] — the entry drives a
//! trait and refuses when nothing is behind it — and neither is reachable from
//! `runtime/tools/tenta` except through this crate.
//!
//! What has not changed is the rule the sentence existed to state: the entry performs no step by
//! some other means. There is no fallback renderer and no fallback tokenizer; a deployment that has
//! not installed one is refused.

pub mod auth;
/// The text-to-speech host half the binary reaches through the serving core (the core already depends on `tenta-tts`; a direct edge from the binary would be the bypass `E139`
/// names): the Supertonic pipeline, its refusal type and the WAVE writer.
pub mod tts {
    pub use tenta_tts::{TtsRefusal, supertonic, wav};
}
pub mod composition;
pub mod concurrent;
pub mod config;
pub mod convert;
pub mod convert_asr;
pub mod convert_flash_next;
pub mod convert_hybrid;
pub(crate) mod convert_post_norm;
pub mod device_room;
pub mod dflash;
mod draft_refusals;
pub mod drain;
pub mod dspine;
pub(crate) mod effort;
pub mod encode;
pub mod encoder_model;
pub mod encoding;
pub(crate) mod ended_requests;
pub mod engine;
pub mod entry;
pub mod error;
pub mod execute;
pub mod gather;
pub mod gathered_prompt;
pub mod gemma4_artifact;
pub(crate) mod grant_queue;
pub mod graph;
pub mod graph_charges;
pub mod http;
pub(crate) mod image_export;
pub mod image_input;
pub mod keepalive;
mod lone_gate;
pub mod measure;
pub mod member;
pub mod member_words;
pub mod model;
pub mod models_route;
pub mod moe_artifact;
pub mod mtp;
pub mod multipart;
pub mod muse_glimmer_artifact;
mod no_number_rows;
pub mod ocr;
pub(crate) mod osfs;
pub mod patch_model;
pub mod pictures;
pub mod piper_artifact;
pub mod placement;
pub mod ports;
pub mod post_norm_artifact;
pub mod prefix_cache;
pub mod prefix_cache_server;
pub mod prefix_persist;
pub mod prefix_remote;
pub mod prefix_remote_tier;
pub(crate) mod prefix_seal;
pub mod prefix_tiers;
pub mod producer;
pub mod products;
pub mod quota;
pub mod qwen3_asr_artifact;
pub mod qwen4exp_artifact;
pub mod rank_ledger;
pub mod reasoning;
pub mod receive;
pub mod replicas;
pub mod request;
mod room_hold;
pub mod sampling;
pub mod server;
pub mod server_log;
pub mod side_rows;
pub mod slots;
pub mod speech_model;
pub mod speech_replicas;
pub mod speech_route;
pub mod stages;
pub mod startup_output;
pub mod stats;
pub mod stream;
pub mod stream_artifact;
pub mod template;
pub mod tensor_frame;
pub mod tier_moves;
pub mod tool_calls;
pub mod transport;
mod turns;
pub mod vision_artifact;
pub mod voice_model;
pub mod voxcpm2_artifact;
pub mod whisper_artifact;
pub mod wire;

#[cfg(any(test, feature = "fixture"))]
pub mod fixture;

pub use tenta_device::hot_gap;

/// **The diagnostic critical-path instrument**, re-exported for the reason every other
/// `tenta-device` name here is: the direct executor lives in `runtime/tools/tenta`, which may not
/// name `tenta-device`, and the two paths have to be timed by one clock and reported in one table
/// or the comparison is between two instruments.
pub mod hot_trace {
    pub use tenta_device::hot_trace::{
        Leg, LegGuard, Point, Span, add, ask, ask_rounds, current_leg, enabled, observed, open,
        report_lines, reset,
    };
}

/// **The CPU's operator settings**, re-exported because the binary may not name `tenta-cpu-simd`
/// itself (the serving core reaches it): `--cpu-simd-level`, `--cpu-participants` and `--cpu-load`,
/// each set once before anything dispatches or the process-wide pool starts.
pub mod cpu_settings {
    pub use tenta_cpu_simd::{
        LEVEL_CAP_FLAG, LOAD_SIGNAL_FLAG, PARTICIPANTS_CAP_FLAG, cap_level, cap_participants,
        load_signal,
    };
}

/// **The model-port vocabulary a composition root loads a resident model through** (ADR-0034
/// Stage 3, slice S3).
///
/// Re-exported for the reason every other `tenta-device` name above is: `ADR-0004` point 7 makes a
/// direct edge from `runtime/tools/tenta` to a crate this core reaches a hard `E139`, and the binary
/// now registers a plugin, opens its device, begins a model load, streams the chunks
/// [`producer::ProducedManifest::upload`] cuts, seals it and builds an [`AdapterModelStepExecutor`]
/// over it. Nothing is defined here: every name belongs to the ABI crate that owns the contract.
pub mod plugin {
    pub use tenta_core_types::encoding_code::{
        PLAN_BF16, PLAN_FP8_E4M3, PLAN_FP16, PLAN_INT8, PLAN_INT16, PLAN_MXFP4, PLAN_Q8_BLOCKS,
    };
    pub use tenta_device::plugin::api::{BackendCreateInfo, BindInfoRepr};
    pub use tenta_device::plugin::error::{PluginRefusal, PluginResult};
    pub use tenta_device::plugin::ffi::keep_own_pages;
    #[cfg(unix)]
    pub use tenta_device::plugin::ffi::{end_by_signal, put_output_on, tell_stop_signals};
    pub use tenta_device::plugin::ffi::{end_process_at_once, restore_default_stop_signals};
    pub use tenta_device::plugin::groups::{CapabilityPredicate, FunctionGroup, GroupFunction};
    pub use tenta_device::plugin::hosting::{
        BootstrapCause, BootstrapObservation, BootstrapObservationReady,
    };
    /// The plugin calls the process is inside, for a watcher of its loops.
    pub use tenta_device::plugin::in_call;
    /// Host bodies that overlap only across plugin step words (TF-P02-117).
    pub use tenta_device::plugin::overlap;
    pub use tenta_device::plugin::registry::HostedBackendConstruction;
    pub use tenta_device::plugin::registry::{AdapterRegistry, RegisteredPlugin};
    pub use tenta_device::plugin::repr::{
        ArtifactRepr, ContentHashRepr, DiskDirectoryRepr, ExecutionBufferRepr, KvBlockBytesRepr,
        KvLayoutRepr, ModelArtifactLoadCapabilityRepr, ModelHandle, ModelShapeRepr,
        ModelSnapshotRepr, MoeShapeRepr, PlacementCapabilitiesRepr, PlacementLedgerRepr,
        PlacementReportRepr, ProfileRefRepr, RefusalReasonRepr, SeatCapacityRepr, SeatContextRepr,
        SecurityEnvelope, SliceRepr, StreamShapeRepr, StreamingWindowRepr, SuppressedTokensRepr,
        WeightTiersRepr, WorkingSetRepr, WorkspaceHandle, WorkspacePolicyRepr,
    };
    pub use tenta_device::plugin::repr::{
        DEVICE_SPAN_MAX_STAGES, TENSOR_SPAN_MAX_RANKS, TensorCompositionRepr, TensorLinkRepr,
        TensorMemberRepr, TensorPlacementQueryRepr, TensorPlacementRepr,
    };
    pub use tenta_device::plugin::repr::{
        PRECISION_PLAN_MAX_ROLES, PrecisionCapabilityRepr, PrecisionRoleRepr, admit_effective_plan,
        admit_precision_plan, precision_role,
    };
    pub use tenta_device::plugin::repr::{
        SPEECH_STEP_MAX_ROWS, SpeechPatchesInfoRepr, SpeechPrefillInput, SpeechStepAnswerRepr,
        SpeechStepInput,
    };
    pub use tenta_device::plugin::repr::{
        SYNTHESIS_ROWS_MAX, SynthesisAnswerRepr, SynthesisInput, VoiceInfoRepr,
    };
    pub use tenta_device::plugin::session::{
        AllocationFront, BackendFront, DeviceFront, EventRetentionPolicy, ExecutableFront,
        ExecutionBufferBinding, ExecutionFront, ExecutionResourceOwner, ModelCall, ModelFront,
        ModelLoadFront, ModelLoadWorkspacePairFront, ModelOperation, ModelPort, RegisteredHost,
        WorkspaceFront,
    };
    pub use tenta_device::plugin::status::Status;
    pub use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
    pub use tenta_device::plugin::{
        CurrentSourceOperation, OriginalDirectoryCensusCause, OriginalDirectoryCensusObservation,
        OriginalParentConstructionCause, OriginalSourceControlRequestClass,
        OriginalSourceControlRequestRefusal, OriginalSourceControlRequests, OriginalSourceParent,
        OriginalSourceParentConstruction, ProcessEntryChannelCause, ProcessEntryChannelOutcome,
        SourceGateRefusal, SourceOperationLoan, SourceOperationRefusal, SourceRowCause,
        StartupAcquisitionCause, StartupConstruction, observe_original_launch_directory,
        open_original_launch_child,
    };
    pub use tenta_device::plugin::{
        OriginalExecutableLoadCause, OriginalExecutableLoadObservation,
        observe_original_executable_loads,
    };

    /// The conforming fixture backend and the in-process host over it, for a composition root's
    /// own tests. Off by default, like [`crate::fixture`].
    #[cfg(any(test, feature = "fixture"))]
    pub mod fixture {
        pub use tenta_device::plugin::conformance::{
            CONFORMANCE_METADATA, conformance_metadata_hash, conformance_metadata_manifest,
        };
        pub use tenta_device::plugin::fixture::{
            Behaviour, FIXTURE_WORKING_SET_BYTES, behaviour_lock, canonical_fixture_chunk_hash,
            canonical_fixture_hash, canonical_fixture_manifest, canonical_fixture_payload,
            canonical_fixture_policy, canonical_fixture_snapshot, configure, conforming_tables,
            model_resource_snapshot, refuse_after, refuse_only, refuse_only_with,
        };
        pub use tenta_device::plugin::hosting::InProcessAdapter;
        pub use tenta_device::plugin::session::TrustedExecutionHost;
    }
}
#[cfg(test)]
mod tests;

pub use auth::{
    AuthenticationGate, ContextAuthorities, CredentialVerifier, PresentedCredential,
    VerifiedIdentity,
};
pub use concurrent::{
    ConcurrentServing, PreemptionCounts, STANDSTILL, SeatProgress, SeatRefused, Turn,
};
pub use config::{
    CapabilityVerifier, ConfigDomain, ConfigKey, ConfigProvenance, ConfigValueSnapshot,
    DeclaredValue, HardSecurityLimits, HardwareLevel, Hierarchy, HierarchyLevel, Level, LevelDraft,
    ModelLevel, ProvenanceEvidence, ResolvedValue, ServingConfiguration, StateLevel,
    ValidationStatus,
};
pub use encode::{EncoderOutcome, PreprocessingVersions, ResultCacheKey, ResultKeyInput};
pub use entry::{
    EncodeRound, EncoderAnswer, ServingAnswer, ServingEntry, ServingOutcome, StagedEncode,
    TensorGraphAnswer,
};
pub use error::{ServingRefusal, ServingRefusalView, ServingResult, SpeechCode};
pub use execute::{
    AdapterModelStepExecutor, AdapterModelStepExecutorOptions, BATCHED_DECODE_FLOOR,
    BackendDeclarations, BatchedStep, BusyWithoutEffect, ExecutorBackend,
    ExecutorConstructionError, ExecutorEvent, ExecutorFlowRuntime, ExecutorObserver,
    ModelStepExecutor, OutputTransformFactory, PrefixSharing, PrefixTier, PrefixTierBudgets,
    RequestIdentity, SharedExecutor, SwapCounts, opening_padding, promise_for,
};
pub use http::{HttpLimits, HttpRequest, HttpResponse};
pub use measure::{
    DEVICE_OCCUPANCY_POINT, DecodeStepMeasurement, Emission, EmissionTimeline, HostOverheadLedger,
    SERVING_EMISSION_POINT, SERVING_PHASE_WALL_CLOCK_POINT, ServingCell, ServingQuantity,
    ServingQuantityKind, ServingReduction,
};
pub use model::{
    AdmittedModel, AdmittedModelSnapshot, AdmittedTensor, DeclaredSampling, FrozenPromptEncoder,
    LeadingSpacePolicy, ModelClass, PromptFraming, QuantizationType, TensorDescriptor,
    TokenizerAlgorithm, resident_profile_kind,
};
pub use models_route::{
    MODELS_ROUTE, ModelsAsk, model_json, model_list_json, models_answer, visible_names,
};
pub use ports::{
    CapacityShort, ChatTemplateRenderer, EmbeddingResultCache, EncoderModel, FlowPlan, FlowRuntime,
    GraphModel, GraphOnly, GraphPinnedVersions, InstalledPorts, ModelCatalog, ModelVersions,
    PromptEncoder, PromptText, PromptTurn, RenderContext, ResolvedModel, SwapIn,
};
pub use producer::{ManifestProducer, ProducedManifest, ProducerPass, SequentialCause};
pub use quota::{AdmissionHold, TenantGovernor, TenantQuota};
pub use reasoning::{
    GEMMA_THINKING_OPENER, MUSE_GLIMMER_NEXT_MESSAGE, MUSE_GLIMMER_REPLY_HEADERS,
    MUSE_GLIMMER_THINKING_HEADER, REASONING_SPEC_GEMMA, REASONING_SPEC_MUSE_GLIMMER,
    REASONING_SPEC_NONE, ReasoningChannel, ReasoningSpan, ReasoningSplitter, SplitAnswer,
};
pub use request::{ServiceClass, ServingRequest, ServingTrace};
pub use sampling::{OrderedSampling, RowPeak, SharedVocabulary, scan_row, unnamed_sampling};
pub use server::{
    Accepted, Arrived, CHAT_COMPLETIONS_ROUTE, GraphRoutes, HttpServer, SERVE_ROUTE, STATS_ROUTE,
    TENSORS_ROUTE, answered_graph_routes, answered_routes,
};
/// The pass planner's hold (ADR-0069 step 6): how long one prefill slice holds the device.
pub use tenta_schedule::planner::HOLD;
/// The SHA-256 of `bytes`, for a caller that names or checks a file by its content (the entry
/// binary's extracted companion executable). The one place outside this crate's own flows that
/// reaches the hash, so a binary needs no direct edge to the hash crate.
#[must_use]
pub fn sha256_of(bytes: &[u8]) -> [u8; 32] {
    use sha2::Digest as _;
    sha2::Sha256::digest(bytes).into()
}

pub use speech_replicas::SpeechReplicas;
pub use speech_route::{
    DEFAULT_SPEECH_UPLOAD_BYTES, OwnedSpeechRequest, OwnedVoiceRequest, SPEECH_ROUTE, SpeechAnswer,
    SpeechAsk, SpeechModel, SpeechRequest, TRANSCRIPTIONS_ROUTE, TRANSLATIONS_ROUTE, VoiceAnswer,
    VoiceRequest,
};
pub use stats::{
    CompositionFigures, DrafterFigures, KvStats, ModelStats, RequestPhase, RequestStats, SeatStats,
    StartFigures, StartPlacement, StatsAsk, StatsReport,
};
pub use stream::{EVENT_STREAM_MEDIA_TYPE, EventStreamTransport, asks_for_event_stream};
pub use template::{CHAT_TEMPLATE_KEY, ModelDeclaredTemplate};
pub use tenta_model_formats::{ReleasePin, releases};
pub use tenta_whisper::Task as SpeechTask;
pub use tenta_whisper::format::TranscriptionFormat;
// `TF-P02-055`: one shape for both families, so the engines stop each assembling their own.
pub use tenta_core_types::{LayerKind, ModelShape, RecurrenceShape};
// TF-P02-095 S21: what a frozen file's products read, and the default precision it declares.
pub use tenta_core_types::{ActivationFormat, ModelFamily, PrecisionLineage};
pub use tenta_execution_artifact::ResidentProfileKind;
pub use tenta_model_formats::Lineage;
pub use transport::{CollectingTransport, MeasuringTransport, SharedCollectingTransport};

// The measurement surface the binary reduces its cells with. Re-exported rather than depended on
// directly, because `ADR-0004` point 7 makes a direct edge from `runtime/tools/tenta` to any crate
// this core reaches a hard `E139`: the binary reaches `tenta-telemetry` through here, and that is
// the only road. The production token is minted below and travels with the trials.
// The vocabulary a composition root has to speak to install an executor and a step-19 transform
// program, re-exported for the same reason `tenta-telemetry` is: `ADR-0004` point 7 makes a direct
// edge from `runtime/tools/tenta` to any crate this core reaches a hard `E139`, so the binary
// reaches these through here and there is no other road. Nothing new is defined — every name below
// belongs to the card that owns the contract, and a second definition of any of them is exactly
// what the measured-path rule exists to stop.
// The capacity descriptor the binary sizes its own KV cache with, on the same road and for the
// same reason as `tenta-telemetry`: once `tenta-processors` brought `tenta-cache` inside this
// crate's closure, a direct edge from `runtime/tools/tenta` to it became the bypass `E139` names.
// Nothing new is defined here — the geometry and its refusal belong to `tenta-cache`.
pub use tenta_cache::capacity::{BlockTable, CacheGeometry, CapacityRefusal, CapacityResult};
// The narrow state encodings of `TF-P02-067`, on the same road and for the same reason: the binary's
// `TF_CACHE_NVFP4` diagnostic holds the key and value cache to what an `nvfp4` cache would hold, and
// it must do so with **the** reference — the one the hardware packer is held to byte for byte. A
// second copy of that arithmetic in the binary is precisely the mistake that card exists to prevent,
// and a direct edge from `runtime/tools/tenta` to `tenta-state` is the bypass `E139` names. Nothing
// new is defined here.
pub use tenta_core_types::{
    ContentHash, DeviceAttestation, PhysicalDeviceId, ProvisionedClock, RequestId, SchemaId,
    SecureClock, SecureTimestamp, SecurityContextId, TenantId,
};
pub use tenta_device::concurrency::{
    BatchMutationCapabilities,
    BatchMutationSafePoint,
    CompactionMode,
    // The only source of truth about concurrency, on the same road as everything else the binary
    // reaches: a direct edge from `runtime/tools/tenta` to `tenta-device` would be the `E139`
    // bypass, so the declaration a backend makes about its seats comes through this core.
    ExecutionConcurrencyCapabilities,
    PreemptionCapabilities,
    StateMoveSemantics,
};
pub use tenta_device::isolation::ExecutionIsolationCapabilities;
pub use tenta_executor::batch::{
    BatchIndex, BatchIndexBinding, BatchIndexEntry, OccupiedBatchIndexEntry, VacantBatchIndexEntry,
};
pub use tenta_executor::identity::{AttemptRecoveryDomainId, BackendIncarnationId};
pub use tenta_state::encoding::codec::{decode_nvfp4_row, encode_nvfp4_row};
// The slot a step runs on. It is an argument of `ModelStepExecutor` now, so a backend outside this
// crate has to be able to name it — and, per `E139`, has to reach it through here.
pub use tenta_executor::recovery::{
    AttemptRecoveryCapabilities, AttemptRecoveryLevel, AttemptRecoveryOperationCapability,
    BackendOperationKind,
};
pub use tenta_executor::slot::{RequestSlotId, RequestSlotLease, SlotLeaseState, SlotRegistry};
pub use tenta_request_runtime::detokenize::StopReason;
pub use tenta_request_runtime::dispatch::OutputTransport;
pub use tenta_request_runtime::error::{StepCommitRefusal, StepCommitResult};
pub use tenta_request_runtime::intake::{
    GenerationParameters, GrammarDialect, PinnedVersions, PromptWindowPolicy, ResponseFormat,
};
pub use tenta_request_runtime::sample::{
    DeviceDraw, OutputTransformStep, SampledRowPick, SelectionInput, StepLogits, TokenSelection,
};
pub use tenta_request_runtime::step::FlowStep;
pub use tenta_security::{
    AuditRecord, AuditSink, Decision, Scope, ScopeSet, SecurityContext, SubjectId,
};

pub use tenta_telemetry::{
    CellRatio, ContextTokens, DeclaredWarmup, EnvironmentField, EnvironmentLabel,
    EnvironmentRecord, FrozenReference, FrozenReferenceBinary, GateResult, HostEnvironment,
    HostOverheadPart, MeanStatistics, MeasuredPath, MeasuredPathToken, Measurement,
    MeasurementConditions, MeasurementProtocol, MetricKind, PercentBusy, PowerMilliwatts, Recorded,
    Reduction, ReferenceAnswerControl, ReferenceCell, ReferenceChoice, Reported, TelemetryError,
    TrialSet, UnavailableReason,
};

/// The token that says a number came down the production serving path.
///
/// `ADR-0004` point 7: "the `path` parameter stops being supplied by the caller and comes only from
/// a token that only the `tenta-serving` entry can issue." This is that issuance, and it is the only
/// one in the tree — `tenta_telemetry::production_serving_measured_path!` const-asserts the calling
/// crate's name, so it will not expand anywhere else, and
/// `MeasuredPath::ProductionServing` is `#[non_exhaustive]`, so the variant cannot be written by
/// name outside `tenta-telemetry` either.
///
/// **`pub(crate)` since 2026-08-22, `TF-P02-024` round 5, and this is the correction of a false
/// claim rather than a tidy-up.** It used to be `pub`. The critic panel compiled a crate outside
/// the workspace whose one dependency was `tenta-serving`, called this function, and printed
/// `production-serving`: every dependent of this crate could mint the token in one line, including
/// `runtime/tools/tenta`, whose `bench`, `gate`, `sequential` and `batch` commands the ledger
/// records as able to mint only `DiagnosticHarness`. The tree sweep in `tenta-telemetry` could not
/// see it either, because `production_measured_path` is not a substring of the two names it looked
/// for.
///
/// So the token no longer crosses the crate boundary. What crosses is
/// [`measure::ServingCell`], whose samples can only have come from a [`ServingAnswer`] this entry
/// returned, and [`measure::ServingReduction`], which renders the path as a name instead of
/// handing back the `MeasuredPath` value that `TrialSet::counted` would accept beside anybody's
/// numbers.
///
/// A doctest of this crate *can* expand the macro, because `cargo` gives rustdoc the same
/// `CARGO_CRATE_NAME` it gives the crate — which is the guard working, not a hole in it. The two
/// `compile_fail` doctests that show the refusal live in `tenta-telemetry`, where the crate name is
/// a different one.
#[must_use]
pub(crate) fn production_measured_path() -> MeasuredPathToken {
    tenta_telemetry::production_serving_measured_path!()
}

// `pub fn measured_path_name() -> &'static str` stood here until 2026-08-25 and was removed rather
// than repaired. It answered `production-serving` whatever had run, so any dependent of this crate
// could print the production label beside a number of its own — and this crate's own host-overhead
// harness did exactly that, over fixture ports with no device, in
// `evidence/TF-P02-024/raw/host-overhead-2026-08-21-run-01.txt:9`. A label is a claim about a run;
// a constant cannot make one. What a report prints now is
// `measure::ServingReduction::measured_path`, which is the path the cell's own answers were taken
// down.

// The diagnostic half used to be re-issued here as `pub fn diagnostic_measured_path()`. It was
// removed on 2026-08-22 so that the rule guarding the production half can be absolute: **no public
// function outside `tenta-telemetry` returns a `MeasuredPathToken`.** A rule with one argued
// exception is a rule with a list to keep in agreement by hand, and this tree has paid for that
// six times. Nothing is lost — `ADR-0004` point 10 still requires a tool that measured off the
// path to say so, and it says so with `tenta_serving::MeasuredPathToken::diagnostic()`, which is
// re-exported above and is public in the crate that defines it because declaring a harness result
// is nobody's privilege.
