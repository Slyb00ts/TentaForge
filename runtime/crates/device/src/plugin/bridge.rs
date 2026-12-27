// =============================================================================
// File: bridge.rs
// Description: The same function table, one process further away. A length-framed codec, a client
//              that is a `WorkerTransport`, and a server that drives one.
// Example: let mut client = BridgeClient::new(stream, generation);
// =============================================================================

//! The worker-process mode is not a second contract. It is [`crate::plugin::hosting::WorkerTransport`]
//! with a socket in the middle, and everything the ABI carries — opaque handles, the security
//! envelope, generation leases, lifecycle events — is carried here too, field by field.
//!
//! Three things are deliberate.
//!
//! **Every value is encoded field by field.** Nothing is memcpy'd out of a `#[repr(C)]` struct into
//! a byte buffer: padding bytes are not initialised, and copying them would be reading uninitialised
//! memory to send it to another process. The cost is this file's length; the benefit is that it is
//! all safe code, and that a field added to a wire type without an encoder does not compile.
//!
//! **A refusal crosses as its code.** The payloads of a [`crate::plugin::error::PluginRefusal`] are
//! values of the process that raised it. What crosses is
//! [`crate::plugin::error::RefusalCode`] and its status; ordinary calls retain
//! [`crate::plugin::error::PluginRefusal::Bridged`], while cleanup calls rebuild only the local
//! function-bearing variants whose operation is fixed by the opcode.
//!
//! **The generation is the client's, not the worker's.** A restarted worker is a new incarnation
//! with a new generation, and every handle the previous one issued is fenced by
//! [`crate::plugin::repr::OpaqueHandle::fenced`] on this side. The worker cannot un-fence itself by
//! answering with an old number.

use crate::plugin::api::{
    BackendCreateInfo, BindInfoRepr, BlockRangeRepr, CapabilityBlobRepr, ExecuteInfoRepr,
    ExecuteResultRepr, HealthRepr, MaintenanceCommitInfoRepr, OpenedDeviceIdentityReport,
    StateTransitionRepr, WrongAnswerDeclarationRepr,
};
use crate::plugin::error::{BridgeDefect, PluginRefusal, PluginResult, RefusalCode};
use crate::plugin::event_registry::EventRegistry;
use crate::plugin::event_registry::{
    AllocationDependencies, DedupeIdentity, EventAllocationKey, EventCompletion, EventParent,
    IdentitySnapshot, WaitRetention,
};
use crate::plugin::ffi;
use crate::plugin::groups::GroupFunction;
use crate::plugin::hosting::{
    AsyncStateOutcome, BackendAdapter, ExecutionBuffers, HostingMode, MAX_PROBE_ENTRIES,
    TrustedModelTransport, WorkerOwnerState, WorkerTransport, WrongAnswerDeclaration,
    validate_device_entry,
};
use crate::plugin::lifecycle::{LifecycleHandle, LifecyclePhase};
use crate::plugin::repr::{
    ArtifactRepr, AttemptRecoveryOperationCapabilityRepr, AttentionKindRepr,
    BackendAttemptStatusRepr, BackendHandle, BackendSubmitIdentity, BatchedStepRepr,
    CacheEncodingRowRepr, ContentHashRepr, DeviceHandle, DurabilityProofRepr, EventHandle,
    ExecutableHandle, ExecutionBufferRepr, KvLayoutRepr, ModelArtifactLoadCapabilityRepr,
    ModelHandle, ModelLoadContextRepr, ModelLoadHandle, ModelLoadWorkspacePairRepr, ModelShapeRepr,
    ModelSnapshotRepr, MoeShapeRepr, OpaqueHandle, OperationAttemptKeyRepr,
    PlacementCapabilitiesRepr, PlacementLedgerRepr, PlacementReportRepr, PrefixContextRepr,
    ProfileRefRepr, QueueHandle, RecoveryDomainPositionRepr, SeatCapacityRepr, SeatContextRepr,
    SeatReservationRepr, SecurityEnvelope, SliceRepr, StateHandle,
    StateRepresentationRequirementRepr, StoreHandle, StreamShapeRepr, SuppressedTokensRepr,
    WorkingSetRepr, WorkspaceCapacityRepr, WorkspaceHandle, WorkspacePolicyRepr,
};
use crate::plugin::repr::{
    DiskDirectoryRepr, EncodeInput, EncodeOutput, KvBlockBytesRepr, StreamingWindowRepr,
    WeightTiersRepr, WeightsOnDiskRepr,
};
use crate::plugin::repr::{GraphLoadAnswerRepr, GraphPortRepr};
use crate::plugin::repr::{PRECISION_PLAN_MAX_ROLES, PrecisionCapabilityRepr, PrecisionRoleRepr};
use std::borrow::Cow;
use std::io::{Read, Write};

use crate::plugin::hosting::SourceParentInstallReply;
use crate::plugin::repr::SourceOperationContext;
use crate::plugin::repr::SourceParentEndpoint;

/// What a message is asking for. One per method of the adapter contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
#[non_exhaustive]
pub enum Opcode {
    Create = 1,
    Destroy = 2,
    OpenDevice = 3,
    Capabilities = 4,
    Health = 5,
    CreateQueue = 6,
    Submit = 7,
    CompileRegion = 8,
    Bind = 9,
    Execute = 10,
    MaterializeState = 11,
    MaintenanceCommit = 12,
    PrefetchBlocks = 13,
    OpenStore = 14,
    DurabilityProof = 15,
    RecoveryPosition = 16,
    RecoverableIncarnations = 17,
    OperationCapability = 18,
    QueryAttemptStatus = 19,
    DispatchDeduplicated = 20,
    /// Ends the worker's loop. Not part of the adapter contract: it is how a test stops a worker
    /// that is behaving, as opposed to killing one that is not.
    Shutdown = 21,
    Alloc = 22,
    Free = 23,
    CopyFromHost = 24,
    CopyToHost = 25,
    WrongAnswerProbes = 26,
    SetLifecyclePhase = 27,
    GetModelLoadCapability = 28,
    BeginModelLoad = 29,
    WriteModelChunk = 30,
    SealModel = 31,
    AbortModelLoad = 32,
    ReleaseModel = 33,
    CloseDevice = 34,
    DestroyQueue = 35,
    QueryEvent = 36,
    WaitEvent = 37,
    CancelEvent = 38,
    UnloadRegion = 39,
    ReleaseState = 40,
    CloseStore = 41,
    AttachWorkspace = 42,
    GetWorkspaceCapacity = 43,
    ReleaseWorkspace = 44,
    ProbeDevices = 45,
    GetDeviceDescriptor = 46,
    /// The ADR-0031 opened device identity report of one device handle.
    GetOpenedDeviceIdentity = 47,
    // The ADR-0034 Stage 2 model-execution-state group, in the order of its function table.
    BindModel = 48,
    ReserveSeat = 49,
    TruncateSeat = 50,
    GetSeatCapacity = 51,
    ParkPrefix = 52,
    UnparkPrefix = 53,
    DropParkedPrefix = 54,
    ReadParkedPrefix = 55,
    AdmitParkedPrefix = 56,
    RestorePrefixBytes = 57,
    GraftPrefixBytes = 58,
    DecodeBatched = 59,
    ReleaseSeat = 60,
    /// `WaitEvent` from a typed session whose front retires with the wait (ADR-0036): the same
    /// callback and arguments, and the worker keeps no terminal record of the handle afterwards.
    WaitEventRetiringFront = 61,
    // The ADR-0037 serving-support group, in the order of its function table.
    SetPrefixStoreBudget = 62,
    GetPlacementLedger = 63,
    LastStepOccupancy = 64,
    /// The ADR-0038 step word. One request, one reply, the rows inside it.
    StepRows = 65,
    // The ADR-0039 placement-capabilities group, in the order of its function table. Each is one
    // device handle and a few fixed-width words each way: no reply here approaches a frame.
    GetPlacementCapabilities = 66,
    GetKvBlockBytes = 67,
    WorkingSetBytes = 68,
    // The ADR-0040 weight-streaming group, in the order of its function table. The window's cost
    // is a device handle, a shape, a manifest (the load's own, under the 64 MiB a load's manifest
    // may be) and a count; the tiers are a load, its context and a 1 056-byte representation; the
    // disk share is a seat. None approaches a frame.
    StreamingWindowBytes = 69,
    SetWeightTiers = 70,
    GetWeightsOnDisk = 71,
    InstallSourceParent = 72,
    // The ADR-0043 encode word. The request carries every input's tokens and selection and the
    // width each destination is; the reply carries the destinations' words, bounded against the
    // frame on both sides before anything is allocated for them.
    Encode = 73,
    // The ADR-0045 graph words. `BeginGraphLoad` carries the load with its ports inline and the
    // artifact's bytes (for `onnx-graph` v1, the head); the arena's chunks travel through
    // `WriteModelChunk`. `RunGraph` carries every input's bytes and every output's capacity, and
    // its reply the written bytes only. Both frames are bounded on both sides before anything is
    // allocated.
    BeginGraphLoad = 74,
    RunGraph = 75,
    // ABI 19's cache-encoding row (ADR-0039 amendment of 2026-10-06): a device handle out, three
    // words back.
    GetCacheEncodings = 76,
    // ABI 20's speculative-verification group, in the order of its function table. `VerifyRows`
    // carries every run's slot, position and tokens and the row width, and its reply the rows,
    // bounded against the frame on both sides before anything is allocated; `CommitVerified`
    // carries every seat's kept count; `Draft` carries the slot count, at most 32.
    VerifyRows = 77,
    CommitVerified = 78,
    AttachDrafter = 79,
    Draft = 80,
    // ABI 21's device-span group, in the order of its function table. `SpanModel` carries a load,
    // its context and two to thirty-two stages (eight before ABI 24) of a device handle and a layer end each, bounded against
    // the frame and the stage limit on both sides before anything is allocated; `GetStageLedger`
    // carries a seat and a stage index, and its reply is one fixed-size ledger.
    SpanModel = 81,
    GetStageLedger = 82,
    // ABI 22's compute-precision group, in the order of its function table. Every plan, answer and
    // capability list is at most 32 entries, bounded against the frame and that limit on both
    // sides before anything is allocated; the working-set reply is one fixed-size report. Since ABI 57 the working-set
    // request carries the model's manifest after the shape (its address and its bytes, empty for none), and since ABI 58
    // the model's resident metadata after the manifest, the same way.
    GetPrecisionCapabilities = 83,
    PlanWorkingSetBytes = 84,
    SetPrecisionPlan = 85,
    GetPrecisionPlan = 86,
    // ABI 23's tensor-span group, in the order of its function table. `SpanTensor` carries a load,
    // its context and two to thirty-two ranks (eight before ABI 24) of a device handle each;
    // `GetTensorPlacement` a device, a shape, a manifest, a query and a plan, and its reply at most
    // thirty-two rank answers; `GetTensorLinks` a seat and a capacity of at most 496, its reply at
    // most that many links. Every list is bounded against the frame and its limit on both sides
    // before anything is allocated.
    SpanTensor = 87,
    GetTensorPlacement = 88,
    GetTensorLinks = 89,
    // ABI 24's tensor-composition group: a seat, and one fixed-size composition in reply.
    GetTensorComposition = 90,
    // ABI 25's tensor-exchange group: a load, its context, one fixed-size member and one to
    // thirty-one ranks of a device handle each, the list bounded against the frame and the span's
    // rank limit on both sides before anything is allocated.
    JoinTensorGroup = 91,
    // ABI 26's cache-sharing group, in the order of its function table: each carries one
    // fixed-size share and answers one word.
    PublishPrefix = 92,
    AttachPrefix = 93,
    DropPrefix = 94,
    GetPrefixHolding = 95,
    // ABI 27's recurrent-snapshots group, in the order of its function table: a seat and a budget
    // answered by nothing; a seat answered by one fixed-size store.
    SetSnapshotBudget = 96,
    GetSnapshotStore = 97,
    // ABI 28's prefix-transfer group, in the order of its function table: a transfer and a window
    // length answered by the answer and the window's bytes; a transfer and a window of bytes
    // answered by one `u64`.
    ExportPrefix = 98,
    ImportPrefix = 99,
    // ABI 30's batched-prefill group: every chunk's slot, decision, position and tokens and the
    // row width, and its reply the deciding chunks' rows, bounded against the frame on both sides
    // before anything is allocated.
    PrefillRows = 100,
    // ABI 31's speech-window group: a feature window (its shape and values, bounded against the
    // frame before anything is allocated) answered by one `u64`, the region's shape answered by a
    // wire struct, and the release answered by nothing.
    EncodeFeatures = 101,
    GetCrossRegion = 102,
    DropCross = 103,
    // ABI 32's greedy-rows group, in the order of its function table: the steps or chunks, one flag
    // an entry and the row width, and its reply the count, the presence bytes (`StepGreedy`), the
    // unflagged entries' rows and the flagged entries' records, bounded against the frame on both
    // sides before anything is allocated.
    StepGreedy = 104,
    PrefillGreedy = 105,
    // ABI 33's greedy verify, appended to the same group: the runs, one flag a run and the row
    // width in, and its reply the rows answered, the unflagged runs' rows and the flagged runs'
    // records (a [`GreedyRowsMessage`] with no presence bytes), bounded as 104 and 105 are.
    VerifyGreedy = 106,
    // ABI 35's speech-synthesis group, in the order of its function table: the voice's description
    // answered by a wire struct, and a request (its ids, scales and seed, and the destination's
    // length) answered by the count written and the samples, bounded against the frame on both
    // sides before anything is allocated.
    GetVoice = 107,
    Synthesize = 108,
    // ABI 36's asynchronous-step group (ADR-0064), in the order of its function table: the two
    // enqueues answer nothing but acceptance, the poll a wire struct, and the collect the rows and
    // presence bytes of a `step_rows` (a step ticket) or the cross positions (an encode ticket),
    // bounded against the frame on both sides before anything is allocated. A lost enqueue reply
    // is never retried.
    EnqueueStepRows = 109,
    EnqueueEncodeFeatures = 110,
    PollStep = 111,
    CollectStep = 112,
    // ABI 38's tower-attachment word (ADR-0065): two seat contexts, as `attach_drafter`'s cross,
    // and an empty reply.
    AttachTower = 113,
    // ABI 39's shared-graph-weights word: a load, a sealed model and a context in, an empty reply.
    ShareGraphWeights = 114,
    // ABI 41's seat-lifecycle group (ADR-0067), in the order of its function table: the acquire
    // answers a wire struct, the retire an empty reply, the supply a wire struct. All three carry
    // one seat context.
    AcquireSeat = 115,
    RetireSeat = 116,
    GetSeatSupply = 117,
    // ABI 42's refusal-reason word: a device handle in, a wire struct out.
    GetRefusalReason = 118,
    // ABI 43's speech-batch word: a voice's model and context, then the rows (each one request's ids,
    // scales and seed, and its destination's length); its reply every row's answer and the samples it
    // wrote, bounded against the frame on both sides before anything is allocated.
    SynthesizeRows = 119,
    // ABI 44's chained greedy words: the enqueue carries the executable, the seat context, the steps
    // (a `ChainedStepRepr` each) and the ticket and answers nothing; the collect carries the
    // executable, the ticket and the number of picks owed, and answers one `GreedyPickRepr` a step
    // (bounded against the frame on both sides before anything is allocated).
    EnqueueStepGreedy = 120,
    CollectStepGreedy = 121,
    // ABI 45's sampled-rows group, in the order of its function table: the steps or runs, one kind
    // and one `SamplingParamsRepr` an entry and the row width in, and its reply the count, the
    // presence bytes (`StepSampled`), the kind-0 entries' rows, the kind-1 entries' greedy records
    // and the kind-2 entries' sampled records (a [`SampledRowsMessage`]), bounded against the
    // frame on both sides before anything is allocated.
    StepSampled = 122,
    VerifySampled = 123,
    // ABI 46's two words of the sampled-rows group: `VerifySpeculative` is `VerifySampled` with the
    // proposal records in and the speculative records out (a [`SpeculativeRowsMessage`]);
    // `DraftSampled` is `Draft` with the parameters in and the proposal records out (a
    // [`DraftSampledMessage`]); both bounded against the frame on both sides first.
    VerifySpeculative = 124,
    DraftSampled = 125,
    // ABI 47's three unit-tier words of group 19 (ADR-0068): `PlanUnitTiers` carries the device,
    // the shape, the manifest and the routing profile's counts (bounded on both sides first) and
    // answers a `UnitTierPlanRepr`; `SetUnitHomes` carries the load, its context and a
    // `UnitHomesRepr`; `GetUnitTiers` carries the seat and answers a `UnitTierLedgerRepr`.
    PlanUnitTiers = 126,
    SetUnitHomes = 127,
    GetUnitTiers = 128,
    // ABI 49's seat-image group, in the order of its function table: `ExportSeat` carries an image
    // word and a window length and answers the answer and the window's bytes (a
    // [`ParkedPrefixMessage`], the length bounded against the frame on both sides before anything
    // is allocated); `ImportSeat` carries an image word and a window of bytes and answers a
    // `SeatImageAnswerRepr`; `GetSeatImageLimits` carries a seat context and answers a
    // `SeatImageLimitsRepr`.
    ExportSeat = 129,
    ImportSeat = 130,
    GetSeatImageLimits = 131,
    // ABI 53's seat pin: a seat context and the pin word (0 or 1); its reply nothing.
    PinSeat = 132,
    // ABI 56's seat spill: a seat context and the blocks asked; its reply the blocks moved.
    SpillSeat = 133,
    // ABI 56's stage working set: the device, the shape, the manifest (ABI 57: its address and its bytes, empty for
    // none), the resident metadata (ABI 58, the same way), seats, positions, the plan and the stages; its reply one
    // working set a stage.
    PlanStageWorkingSet = 134,
    // ABI 59's prefix spill: a prefix share and the blocks asked; its reply the blocks planned.
    SpillPrefix = 135,
    // ABI 66's disk directory: a load, its context and a 1 040-byte representation; its reply nothing.
    SetDiskDirectory = 136,
    // ABI 78's step side rows: a workspace context, the rows (each a `BatchedStepRepr`), the heads, the row bytes and the
    // payload's bytes (length-prefixed, bounded against the frame on both sides first); its reply nothing.
    StageSideRows = 137,
    // ABI 84's verify-call rows: a workspace context; its reply the worker's admitted answer (a `u64`).
    VerifyCallRows = 138,
    // ABI 86's seat let go: a seat context; its reply nothing.
    LetGoDrafting = 139,
    // ABI 87's speech patches (group 51): a model and its load context; its reply a `SpeechPatchesInfoRepr`.
    GetSpeechPatches = 140,
    // A model, its load context, the reference's samples and the latents' capacity; its reply the patch count and the
    // latents written.
    EncodeReference = 141,
    // An executable, a seat context and the prompt (positions, latents, flow, cfg, least and most patches); its reply
    // nothing.
    PrefillSpeech = 142,
    // An executable, a workspace context and the rows (slot, patch, noise, destination capacity); its reply every row's
    // answer and, in row order, the samples the row wrote.
    StepSpeechRows = 143,
    // ABI 92's drafts that give way: a seat context and the flag; its reply the bytes moved (a `u64`).
    HoldDrafting = 144,
}

/// Maximum encoded payload, excluding the four-byte frame prefix.
pub const MAX_FRAME_PAYLOAD: usize = 64 * 1024 * 1024 + 4096;

/// Bytes one `BatchedStepRepr` takes on the wire (its size word, slot, token and position).
const STEP_ENCODED_BYTES: usize = 24;

/// The most side-row bytes a `StageSideRows` frame carries (ABI 78): the word's own bound.
const SIDE_ROWS_MAX_BYTES: usize = crate::plugin::repr::STEP_SIDE_ROWS_MAX_BYTES as usize;
const MAX_CLEANUP_REPLY: usize = 12;

const COPY_TO_HOST_REPLY_OVERHEAD: usize = 4 + 16 + 8;
/// The reply prefix of a `read_parked_prefix`: the disposition word, the positions and the length.
const PARKED_PREFIX_REPLY_OVERHEAD: usize = 4 + 8 + 8;
/// The reply prefix of an `export_prefix`: the disposition word, the answer and the window's length
/// (ABI 28); the same shape as a parked prefix read, carried by [`ParkedPrefixMessage`].
const EXPORT_PREFIX_REPLY_OVERHEAD: usize = 4 + 8 + 8;
/// The reply prefix of a `step_rows`: the disposition word, the rows answered, the presence length
/// prefix and the count of destinations (ADR-0038).
pub(super) const STEP_ROWS_REPLY_OVERHEAD: usize = 4 + 8 + 8 + 8;
/// What one row adds to that beyond its own words: its presence byte and its own length prefix.
pub(super) const STEP_ROWS_REPLY_PER_ROW: usize = 1 + 8;
/// The reply prefix of an `encode`: the disposition word, the count written and the count of
/// destinations (ADR-0043).
pub(super) const ENCODE_REPLY_OVERHEAD: usize = 4 + 8 + 8;
/// What one destination adds to that beyond its own words: its length prefix.
pub(super) const ENCODE_REPLY_PER_OUTPUT: usize = 8;
// CopyToHost holds the destination while its reply is encoded, so both bounded buffers are
// accounted for before the destination is allocated.
const MAX_COPY_TO_HOST_AGGREGATE: usize = MAX_FRAME_PAYLOAD * 2 - COPY_TO_HOST_REPLY_OVERHEAD;

/// **Whether a step word's reply could be encoded into one frame** (ADR-0038), asked before the
/// request is sent and again before the worker allocates anything (ADR-0012).
///
/// The words are the bulk of the reply and they are not all of it. Every neighbouring opcode that
/// bounds a reply subtracts what that reply carries besides its payload, and a bound that did not
/// would admit a request just inside the cap, run its steps, and then fail to encode the answer —
/// an effect published with nothing left to deliver it. One function so the two sides cannot drift.
pub(super) fn step_rows_reply_fits(steps: usize, width: usize) -> bool {
    let words = steps
        .checked_mul(width)
        .and_then(|words| words.checked_mul(std::mem::size_of::<f32>()));
    let per_row = steps.checked_mul(STEP_ROWS_REPLY_PER_ROW);
    words
        .zip(per_row)
        .and_then(|(words, per_row)| words.checked_add(per_row))
        .and_then(|bytes| bytes.checked_add(STEP_ROWS_REPLY_OVERHEAD))
        .is_some_and(|bytes| bytes <= MAX_FRAME_PAYLOAD)
}

/// **Whether an `encode` reply could be encoded into one frame** (ADR-0043), asked before the
/// request is sent and again before the worker allocates anything (ADR-0012). One function, as
/// [`step_rows_reply_fits`] is one, so the two sides cannot drift.
pub(super) fn encode_reply_fits(widths: &[usize]) -> bool {
    let mut bytes = Some(ENCODE_REPLY_OVERHEAD);
    for width in widths {
        bytes = bytes
            .zip(width.checked_mul(std::mem::size_of::<f32>()))
            .and_then(|(total, words)| total.checked_add(words))
            .and_then(|total| total.checked_add(ENCODE_REPLY_PER_OUTPUT));
    }
    bytes.is_some_and(|bytes| bytes <= MAX_FRAME_PAYLOAD)
}

/// **Whether a `verify_rows` reply could be encoded into one frame** (ABI 20), asked before the
/// request is sent and again before the worker allocates anything (ADR-0012). The reply is an
/// [`EncodeMessage`]: the count written and `rows` rows of `width` words, each length-prefixed.
pub(super) fn verify_rows_reply_fits(rows: usize, width: usize) -> bool {
    width
        .checked_mul(std::mem::size_of::<f32>())
        .and_then(|words| words.checked_add(ENCODE_REPLY_PER_OUTPUT))
        .and_then(|per_row| per_row.checked_mul(rows))
        .and_then(|bytes| bytes.checked_add(ENCODE_REPLY_OVERHEAD))
        .is_some_and(|bytes| bytes <= MAX_FRAME_PAYLOAD)
}

/// The reply prefix of a `step_greedy` or `prefill_greedy` (ABI 32): the disposition word, the
/// count answered, the presence length prefix, the row count and the record count.
pub(super) const GREEDY_REPLY_OVERHEAD: usize = 4 + 8 + 8 + 8 + 8;
/// The bytes one greedy record takes on the wire: its four words.
pub(super) const GREEDY_PICK_WIRE_BYTES: usize = 16;

/// **Whether a greedy word's reply could be encoded into one frame** (ABI 32), asked before the
/// request is sent and again before the worker allocates anything (ADR-0012), as
/// [`verify_rows_reply_fits`] is for the rows: `presence` presence bytes, `rows` rows of `width`
/// words each length-prefixed, and `records` records. One function so the two sides cannot drift.
pub(super) fn greedy_reply_fits(
    presence: usize,
    rows: usize,
    width: usize,
    records: usize,
) -> bool {
    let rows = width
        .checked_mul(std::mem::size_of::<f32>())
        .and_then(|words| words.checked_add(ENCODE_REPLY_PER_OUTPUT))
        .and_then(|per_row| per_row.checked_mul(rows));
    let records = records.checked_mul(GREEDY_PICK_WIRE_BYTES);
    rows.zip(records)
        .and_then(|(rows, records)| rows.checked_add(records))
        .and_then(|bytes| bytes.checked_add(presence))
        .and_then(|bytes| bytes.checked_add(GREEDY_REPLY_OVERHEAD))
        .is_some_and(|bytes| bytes <= MAX_FRAME_PAYLOAD)
}

/// The reply prefix of a `step_sampled` or `verify_sampled` (ABI 45): the disposition word, the
/// count answered, the presence length prefix, the row count and the two record counts.
pub(super) const SAMPLED_REPLY_OVERHEAD: usize = 4 + 8 + 8 + 8 + 8 + 8;
/// The bytes one sampled record takes on the wire: its four words.
pub(super) const SAMPLED_PICK_WIRE_BYTES: usize = 16;
/// The bytes one sampling parameter record takes on the wire: its six fields.
pub(super) const SAMPLING_PARAMS_WIRE_BYTES: usize = 32;

/// **Whether a sampled word's reply could be encoded into one frame** (ABI 45), asked before the
/// request is sent and again before the worker allocates anything (ADR-0012), as
/// [`greedy_reply_fits`] is: `presence` presence bytes, `rows` rows of `width` words each
/// length-prefixed, `greedy` greedy records and `sampled` sampled records.
pub(super) fn sampled_reply_fits(
    presence: usize,
    rows: usize,
    width: usize,
    greedy: usize,
    sampled: usize,
) -> bool {
    let rows = width
        .checked_mul(std::mem::size_of::<f32>())
        .and_then(|words| words.checked_add(ENCODE_REPLY_PER_OUTPUT))
        .and_then(|per_row| per_row.checked_mul(rows));
    let greedy = greedy.checked_mul(GREEDY_PICK_WIRE_BYTES);
    let sampled = sampled.checked_mul(SAMPLED_PICK_WIRE_BYTES);
    rows.zip(greedy)
        .zip(sampled)
        .and_then(|((rows, greedy), sampled)| rows.checked_add(greedy)?.checked_add(sampled))
        .and_then(|bytes| bytes.checked_add(presence))
        .and_then(|bytes| bytes.checked_add(SAMPLED_REPLY_OVERHEAD))
        .is_some_and(|bytes| bytes <= MAX_FRAME_PAYLOAD)
}

/// **The bytes of a `RunGraph` request frame before its requests** (ADR-0045): the opcode, the
/// seat context and the request count.
pub(crate) const RUN_GRAPH_REQUEST_PREFIX: usize = 4 + SEAT_CONTEXT_WIRE_BYTES + 8;
/// A seat context on the wire: its size word, envelope, incarnation, two handles, slot and
/// reserved word.
pub(crate) const SEAT_CONTEXT_WIRE_BYTES: usize = 8 + 16 + 8 + 16 + 16 + 4 + 4;
/// What one request adds to a `RunGraph` request beyond its tensors: its two counts.
pub(crate) const RUN_GRAPH_REQUEST_PER_REQUEST: usize = 8 + 8;
/// What one input adds beyond its own bytes: port, dtype, rank, shape and the length prefix.
pub(crate) const RUN_GRAPH_REQUEST_PER_INPUT: usize = 4 + 4 + 4 + 8 * 8 + 8;
/// What one output adds to a request: port, dtype and capacity.
pub(crate) const RUN_GRAPH_REQUEST_PER_OUTPUT: usize = 4 + 4 + 8;
/// **The bytes of a `RunGraph` reply before its requests**: the disposition word, the count
/// answered and the request count.
pub(crate) const RUN_GRAPH_REPLY_PREFIX: usize = 4 + 8 + 8;
/// What one request adds to a reply beyond its outputs: its output count.
pub(crate) const RUN_GRAPH_REPLY_PER_REQUEST: usize = 8;
/// What one output adds to a reply beyond its own bytes: rank, shape, `written` and the length
/// prefix.
pub(crate) const RUN_GRAPH_REPLY_PER_OUTPUT: usize = 4 + 8 * 8 + 8 + 8;

/// **The bytes of a `RunGraph` request frame** (ADR-0045): its prefix, every request's
/// descriptors and every input's bytes, summed with checked arithmetic. `None` on overflow. The
/// host's encoder is sized to exactly this before it writes a byte.
pub(crate) fn run_graph_request_bytes(
    requests: &[crate::plugin::graph::RunGraphSizes],
) -> Option<u64> {
    let mut bytes = Some(RUN_GRAPH_REQUEST_PREFIX as u64);
    for request in requests {
        bytes = bytes.and_then(|total| total.checked_add(RUN_GRAPH_REQUEST_PER_REQUEST as u64));
        for input in &request.inputs {
            bytes = bytes
                .and_then(|total| total.checked_add(RUN_GRAPH_REQUEST_PER_INPUT as u64))
                .and_then(|total| total.checked_add(*input));
        }
        for _ in &request.capacities {
            bytes = bytes.and_then(|total| total.checked_add(RUN_GRAPH_REQUEST_PER_OUTPUT as u64));
        }
    }
    bytes
}

/// **The largest `RunGraph` reply frame** (ADR-0045), at the output **capacities**: the prefix,
/// every request's count and every output's words and bytes. `None` on overflow. The host refuses
/// a reply whose declared length exceeds it before it reserves the reply.
pub(crate) fn run_graph_reply_bytes(
    requests: &[crate::plugin::graph::RunGraphSizes],
) -> Option<u64> {
    let mut bytes = Some(RUN_GRAPH_REPLY_PREFIX as u64);
    for request in requests {
        bytes = bytes.and_then(|total| total.checked_add(RUN_GRAPH_REPLY_PER_REQUEST as u64));
        for capacity in &request.capacities {
            bytes = bytes
                .and_then(|total| total.checked_add(RUN_GRAPH_REPLY_PER_OUTPUT as u64))
                .and_then(|total| total.checked_add(*capacity));
        }
    }
    bytes
}

/// **Whether a `RunGraph` request fits one frame** (ADR-0045): [`run_graph_request_bytes`]
/// within the frame. Asked by the host in both hosting modes before any effect, and again by the
/// worker before it allocates.
pub(crate) fn run_graph_request_fits(requests: &[crate::plugin::graph::RunGraphSizes]) -> bool {
    run_graph_request_bytes(requests).is_some_and(|bytes| bytes <= MAX_FRAME_PAYLOAD as u64)
}

/// **Whether a `RunGraph` reply could be encoded into one frame** (ADR-0045), computed from the
/// output **capacities** — at `max` for value-dependent dimensions — before the request is sent,
/// so a reply can never be cut short. Asked again by the worker before it allocates.
pub(crate) fn run_graph_reply_fits(requests: &[crate::plugin::graph::RunGraphSizes]) -> bool {
    run_graph_reply_bytes(requests).is_some_and(|bytes| bytes <= MAX_FRAME_PAYLOAD as u64)
}

/// What one request of a run adds to the bridge client's own host bookkeeping: its entry in the
/// answers, the capacities and the borrowed input lists.
pub(crate) const RUN_GRAPH_HOST_PER_REQUEST: u64 = (2 * std::mem::size_of::<Vec<u64>>()
    + std::mem::size_of::<&[crate::plugin::graph::GraphTensor<'static>]>())
    as u64;
/// What one output of a run adds to the bridge client's own host bookkeeping: its decoded answer,
/// its reply offset and its retained capacity.
pub(crate) const RUN_GRAPH_HOST_PER_OUTPUT: u64 = (std::mem::size_of::<
    crate::plugin::graph::GraphAnswer,
>() + std::mem::size_of::<usize>()
    + std::mem::size_of::<u64>()) as u64;

/// **The bridge client's host staging for one `RunGraph`** (S4d E2): the request frame, which is
/// released once it is written, or the reply frame at the outputs' capacities, whichever is
/// larger, plus the client's per-request and per-output bookkeeping. Nothing else of the run is
/// allocated by the client: inputs are encoded from the caller's borrowed bytes, and the reply is
/// copied from the received frame straight into the caller's outputs. `None` on overflow.
pub(crate) fn run_graph_host_staging(
    requests: &[crate::plugin::graph::RunGraphSizes],
) -> Option<u64> {
    let request = run_graph_request_bytes(requests)?;
    let reply = run_graph_reply_bytes(requests)?;
    let outputs = requests.iter().try_fold(0_u64, |total, request| {
        total.checked_add(request.capacities.len() as u64)
    })?;
    let bookkeeping = (requests.len() as u64)
        .checked_mul(RUN_GRAPH_HOST_PER_REQUEST)?
        .checked_add(outputs.checked_mul(RUN_GRAPH_HOST_PER_OUTPUT)?)?;
    request.max(reply).checked_add(bookkeeping)
}

/// **The `WriteModelChunk` request frame's fixed bytes**: the opcode (4), the load (16), the load
/// context (96), the component (4), the offset (8), the chunk's length prefix (8) and its hash
/// (72). The chunk's bytes follow.
pub(crate) const WRITE_MODEL_CHUNK_FRAME_FIXED_BYTES: usize = 4 + 16 + 96 + 4 + 8 + 8 + 72;
/// The largest reply a staged load word accepts: a refusal's disposition, code and status (12),
/// or a `BeginGraphLoad` answer's disposition and representation (4 + 56).
pub(crate) const GRAPH_LOAD_REPLY_BYTES: usize = 4 + 56;

/// **The bytes of a `BeginGraphLoad` request frame**: the fixed bytes, one row per port and the
/// artifact. `None` on overflow.
pub(crate) fn begin_graph_load_request_bytes(artifact: u64, ports: u64) -> Option<u64> {
    (crate::plugin::graph::GRAPH_BEGIN_FRAME_FIXED_BYTES as u64)
        .checked_add(ports.checked_mul(crate::plugin::graph::GRAPH_PORT_FRAME_BYTES as u64)?)?
        .checked_add(artifact)
}

/// **The bytes of a `WriteModelChunk` request frame**: the fixed bytes and the chunk. `None` on
/// overflow.
pub(crate) fn write_model_chunk_request_bytes(chunk: u64) -> Option<u64> {
    (WRITE_MODEL_CHUNK_FRAME_FIXED_BYTES as u64).checked_add(chunk)
}

/// **The bridge client's host staging for one graph load's transport** (S4d E2): the
/// `BeginGraphLoad` frame or the largest `WriteModelChunk` frame, whichever is larger. Each frame
/// is released once it is written, before its reply (at most [`GRAPH_LOAD_REPLY_BYTES`], always
/// smaller than the begin frame) is reserved. `None` on overflow.
pub(crate) fn graph_load_host_staging(
    artifact: u64,
    ports: u64,
    largest_chunk: u64,
) -> Option<u64> {
    Some(
        begin_graph_load_request_bytes(artifact, ports)?
            .max(write_model_chunk_request_bytes(largest_chunk)?),
    )
}

#[cfg(test)]
use std::cell::Cell;

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TestReplyBufferSnapshot {
    pub(crate) pointer: usize,
    pub(crate) capacity: usize,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TestReplyBufferTrace {
    pub(crate) count: usize,
    pub(crate) entries: [TestReplyBufferSnapshot; 16],
}

#[cfg(test)]
const EMPTY_REPLY_BUFFER_SNAPSHOT: TestReplyBufferSnapshot = TestReplyBufferSnapshot {
    pointer: 0,
    capacity: 0,
};

#[cfg(test)]
const EMPTY_REPLY_BUFFER_TRACE: TestReplyBufferTrace = TestReplyBufferTrace {
    count: 0,
    entries: [EMPTY_REPLY_BUFFER_SNAPSHOT; 16],
};

#[cfg(test)]
thread_local! {
    static FAIL_BRIDGE_ALLOCATION: Cell<Option<usize>> = const { Cell::new(None) };
    static FAIL_REPLY_RESERVATION: Cell<bool> = const { Cell::new(false) };
    static REPLY_BUFFER_CAPACITY: Cell<Option<usize>> = const { Cell::new(None) };
    static REPLY_BUFFER_TRACE: Cell<TestReplyBufferTrace> =
        const { Cell::new(EMPTY_REPLY_BUFFER_TRACE) };
}

#[cfg(test)]
pub(crate) fn fail_next_bridge_allocation() {
    FAIL_BRIDGE_ALLOCATION.with(|state| state.set(Some(0)));
}

#[cfg(test)]
pub(crate) fn fail_bridge_allocation_after(skips: usize) {
    FAIL_BRIDGE_ALLOCATION.with(|state| state.set(Some(skips)));
}

#[cfg(test)]
pub(crate) fn fail_next_reply_reservation() {
    FAIL_REPLY_RESERVATION.with(|state| state.set(true));
}

#[cfg(test)]
pub(crate) fn test_set_reply_buffer_capacity(capacity: Option<usize>) {
    REPLY_BUFFER_CAPACITY.with(|state| state.set(capacity));
}

#[cfg(test)]
pub(crate) fn test_reset_reply_buffer_trace() {
    REPLY_BUFFER_TRACE.with(|trace| trace.set(EMPTY_REPLY_BUFFER_TRACE));
}

#[cfg(test)]
pub(crate) fn test_reply_buffer_trace() -> TestReplyBufferTrace {
    REPLY_BUFFER_TRACE.with(Cell::get)
}

#[cfg(test)]
fn record_reply_buffer(buffer: &Vec<u8>) {
    REPLY_BUFFER_TRACE.with(|trace| {
        let mut current = trace.get();
        if let Some(entry) = current.entries.get_mut(current.count) {
            *entry = TestReplyBufferSnapshot {
                pointer: buffer.as_ptr() as usize,
                capacity: buffer.capacity(),
            };
            current.count += 1;
            trace.set(current);
        }
    });
}

#[cfg(test)]
fn bridge_allocation_is_injected() -> bool {
    FAIL_BRIDGE_ALLOCATION.with(|state| match state.get() {
        None => false,
        Some(0) => {
            state.set(None);
            true
        }
        Some(skips) => {
            state.set(Some(skips - 1));
            false
        }
    })
}

#[cfg(not(test))]
fn bridge_allocation_is_injected() -> bool {
    false
}

fn try_reserve_exact<T>(values: &mut Vec<T>, count: usize) -> Result<(), BridgeReservationCause> {
    if bridge_allocation_is_injected() {
        return Err(BridgeReservationCause::Injected);
    }
    values
        .try_reserve_exact(count)
        .map_err(BridgeReservationCause::Allocation)
}

#[derive(Debug)]
enum BridgeReservationCause {
    Injected,
    Allocation(std::collections::TryReserveError),
}

fn reserve_reply_buffer(values: &mut Vec<u8>) -> Result<(), BridgeReservationCause> {
    #[cfg(test)]
    if FAIL_REPLY_RESERVATION.with(|state| state.replace(false)) {
        return Err(BridgeReservationCause::Injected);
    }
    #[cfg(test)]
    if FAIL_BRIDGE_ALLOCATION.with(|state| {
        if state.get() == Some(0) {
            state.set(None);
            true
        } else {
            false
        }
    }) {
        return Err(BridgeReservationCause::Injected);
    }
    values
        .try_reserve_exact(reply_buffer_capacity())
        .map_err(BridgeReservationCause::Allocation)
}

fn reply_buffer_capacity() -> usize {
    #[cfg(test)]
    {
        REPLY_BUFFER_CAPACITY.with(|capacity| capacity.get().unwrap_or(MAX_FRAME_PAYLOAD))
    }
    #[cfg(not(test))]
    MAX_FRAME_PAYLOAD
}

pub(crate) fn checked_frame_length(current: usize, additional: usize) -> PluginResult<usize> {
    let next = current
        .checked_add(additional)
        .ok_or(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
    if next > MAX_FRAME_PAYLOAD {
        return Err(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        });
    }
    Ok(next)
}

impl Opcode {
    const ALL: [Opcode; 144] = [
        Opcode::Create,
        Opcode::Destroy,
        Opcode::OpenDevice,
        Opcode::Capabilities,
        Opcode::Health,
        Opcode::CreateQueue,
        Opcode::Submit,
        Opcode::CompileRegion,
        Opcode::Bind,
        Opcode::Execute,
        Opcode::MaterializeState,
        Opcode::MaintenanceCommit,
        Opcode::PrefetchBlocks,
        Opcode::OpenStore,
        Opcode::DurabilityProof,
        Opcode::RecoveryPosition,
        Opcode::RecoverableIncarnations,
        Opcode::OperationCapability,
        Opcode::QueryAttemptStatus,
        Opcode::DispatchDeduplicated,
        Opcode::Shutdown,
        Opcode::Alloc,
        Opcode::Free,
        Opcode::CopyFromHost,
        Opcode::CopyToHost,
        Opcode::WrongAnswerProbes,
        Opcode::SetLifecyclePhase,
        Opcode::GetModelLoadCapability,
        Opcode::BeginModelLoad,
        Opcode::WriteModelChunk,
        Opcode::SealModel,
        Opcode::AbortModelLoad,
        Opcode::ReleaseModel,
        Opcode::CloseDevice,
        Opcode::DestroyQueue,
        Opcode::QueryEvent,
        Opcode::WaitEvent,
        Opcode::CancelEvent,
        Opcode::UnloadRegion,
        Opcode::ReleaseState,
        Opcode::CloseStore,
        Opcode::AttachWorkspace,
        Opcode::GetWorkspaceCapacity,
        Opcode::ReleaseWorkspace,
        Opcode::ProbeDevices,
        Opcode::GetDeviceDescriptor,
        Opcode::GetOpenedDeviceIdentity,
        Opcode::BindModel,
        Opcode::ReserveSeat,
        Opcode::TruncateSeat,
        Opcode::GetSeatCapacity,
        Opcode::ParkPrefix,
        Opcode::UnparkPrefix,
        Opcode::DropParkedPrefix,
        Opcode::ReadParkedPrefix,
        Opcode::AdmitParkedPrefix,
        Opcode::RestorePrefixBytes,
        Opcode::GraftPrefixBytes,
        Opcode::DecodeBatched,
        Opcode::ReleaseSeat,
        Opcode::WaitEventRetiringFront,
        Opcode::SetPrefixStoreBudget,
        Opcode::GetPlacementLedger,
        Opcode::LastStepOccupancy,
        Opcode::StepRows,
        Opcode::GetPlacementCapabilities,
        Opcode::GetKvBlockBytes,
        Opcode::WorkingSetBytes,
        Opcode::StreamingWindowBytes,
        Opcode::SetWeightTiers,
        Opcode::GetWeightsOnDisk,
        Opcode::InstallSourceParent,
        Opcode::Encode,
        Opcode::BeginGraphLoad,
        Opcode::RunGraph,
        Opcode::GetCacheEncodings,
        Opcode::VerifyRows,
        Opcode::CommitVerified,
        Opcode::AttachDrafter,
        Opcode::Draft,
        Opcode::SpanModel,
        Opcode::GetStageLedger,
        Opcode::GetPrecisionCapabilities,
        Opcode::PlanWorkingSetBytes,
        Opcode::SetPrecisionPlan,
        Opcode::GetPrecisionPlan,
        Opcode::SpanTensor,
        Opcode::GetTensorPlacement,
        Opcode::GetTensorLinks,
        Opcode::GetTensorComposition,
        Opcode::JoinTensorGroup,
        Opcode::PublishPrefix,
        Opcode::AttachPrefix,
        Opcode::DropPrefix,
        Opcode::GetPrefixHolding,
        Opcode::SetSnapshotBudget,
        Opcode::GetSnapshotStore,
        Opcode::ExportPrefix,
        Opcode::ImportPrefix,
        Opcode::PrefillRows,
        Opcode::EncodeFeatures,
        Opcode::GetCrossRegion,
        Opcode::DropCross,
        Opcode::StepGreedy,
        Opcode::PrefillGreedy,
        Opcode::VerifyGreedy,
        Opcode::GetVoice,
        Opcode::Synthesize,
        Opcode::EnqueueStepRows,
        Opcode::EnqueueEncodeFeatures,
        Opcode::PollStep,
        Opcode::CollectStep,
        Opcode::AttachTower,
        Opcode::ShareGraphWeights,
        Opcode::AcquireSeat,
        Opcode::RetireSeat,
        Opcode::GetSeatSupply,
        Opcode::GetRefusalReason,
        Opcode::SynthesizeRows,
        Opcode::EnqueueStepGreedy,
        Opcode::CollectStepGreedy,
        Opcode::StepSampled,
        Opcode::VerifySampled,
        Opcode::VerifySpeculative,
        Opcode::DraftSampled,
        Opcode::PlanUnitTiers,
        Opcode::SetUnitHomes,
        Opcode::GetUnitTiers,
        Opcode::ExportSeat,
        Opcode::ImportSeat,
        Opcode::GetSeatImageLimits,
        Opcode::PinSeat,
        Opcode::SpillSeat,
        Opcode::PlanStageWorkingSet,
        Opcode::SpillPrefix,
        Opcode::SetDiskDirectory,
        Opcode::StageSideRows,
        Opcode::VerifyCallRows,
        Opcode::LetGoDrafting,
        Opcode::GetSpeechPatches,
        Opcode::EncodeReference,
        Opcode::PrefillSpeech,
        Opcode::StepSpeechRows,
        Opcode::HoldDrafting,
    ];

    fn from_raw(raw: u32) -> PluginResult<Self> {
        for opcode in Self::ALL {
            if opcode as u32 == raw {
                return Ok(opcode);
            }
        }
        Err(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::UnknownOpcode,
        })
    }

    /// The ABI function this opcode carries, when it carries one.
    ///
    /// The bridge's phase gate reads its answer out of [`GroupFunction::draining_admission`], the
    /// same declaration the in-process adapter reads, so "identical in both modes" holds for
    /// draining without a second list of which calls a draining backend serves.
    ///
    /// Exhaustive and without a catch-all, for the same reason the admission table is: an opcode
    /// added here must say what it is, and `None` is a statement — `Shutdown` is how a test stops a
    /// worker that is behaving, not a call of the adapter contract, and it has to keep working
    /// precisely when the backend is going down.
    const fn function(self) -> Option<GroupFunction> {
        match self {
            Self::Create => Some(GroupFunction::Create),
            Self::Destroy => Some(GroupFunction::Destroy),
            Self::OpenDevice => Some(GroupFunction::OpenDevice),
            Self::Capabilities => Some(GroupFunction::GetCapabilities),
            Self::Health => Some(GroupFunction::Health),
            Self::CreateQueue => Some(GroupFunction::CreateQueue),
            Self::Submit => Some(GroupFunction::Submit),
            Self::CompileRegion => Some(GroupFunction::CompileRegion),
            Self::Bind => Some(GroupFunction::Bind),
            Self::Execute => Some(GroupFunction::Execute),
            Self::MaterializeState => Some(GroupFunction::MaterializeState),
            Self::MaintenanceCommit => Some(GroupFunction::MaintenanceCommit),
            Self::PrefetchBlocks => Some(GroupFunction::PrefetchBlocks),
            Self::OpenStore => Some(GroupFunction::OpenStore),
            Self::DurabilityProof => Some(GroupFunction::DurabilityProof),
            Self::RecoveryPosition => Some(GroupFunction::GetRecoveryPosition),
            Self::RecoverableIncarnations => Some(GroupFunction::GetRecoverableIncarnations),
            Self::OperationCapability => Some(GroupFunction::GetOperationCapability),
            Self::QueryAttemptStatus => Some(GroupFunction::QueryAttemptStatus),
            Self::DispatchDeduplicated => Some(GroupFunction::DispatchDeduplicated),
            Self::Shutdown => None,
            Self::Alloc => Some(GroupFunction::Alloc),
            Self::Free => Some(GroupFunction::Free),
            Self::CopyFromHost => Some(GroupFunction::CopyFromHost),
            Self::CopyToHost => Some(GroupFunction::CopyToHost),
            Self::WrongAnswerProbes => Some(GroupFunction::WrongAnswerProbes),
            Self::SetLifecyclePhase => Some(GroupFunction::SetLifecyclePhase),
            Self::GetModelLoadCapability => Some(GroupFunction::GetModelLoadCapability),
            Self::BeginModelLoad => Some(GroupFunction::BeginModelLoad),
            Self::WriteModelChunk => Some(GroupFunction::WriteModelChunk),
            Self::SealModel => Some(GroupFunction::SealModel),
            Self::AbortModelLoad => Some(GroupFunction::AbortModelLoad),
            Self::ReleaseModel => Some(GroupFunction::ReleaseModel),
            Self::CloseDevice => Some(GroupFunction::CloseDevice),
            Self::DestroyQueue => Some(GroupFunction::DestroyQueue),
            Self::QueryEvent => Some(GroupFunction::QueryEvent),
            Self::WaitEvent | Self::WaitEventRetiringFront => Some(GroupFunction::WaitEvent),
            Self::CancelEvent => Some(GroupFunction::CancelEvent),
            Self::UnloadRegion => Some(GroupFunction::UnloadRegion),
            Self::ReleaseState => Some(GroupFunction::ReleaseState),
            Self::CloseStore => Some(GroupFunction::CloseStore),
            Self::AttachWorkspace => Some(GroupFunction::AttachWorkspace),
            Self::GetWorkspaceCapacity => Some(GroupFunction::GetWorkspaceCapacity),
            Self::ReleaseWorkspace => Some(GroupFunction::ReleaseWorkspace),
            Self::ProbeDevices => Some(GroupFunction::Probe),
            Self::GetDeviceDescriptor => Some(GroupFunction::GetDescriptor),
            Self::GetOpenedDeviceIdentity => Some(GroupFunction::GetOpenedDeviceIdentity),
            Self::BindModel => Some(GroupFunction::BindModel),
            Self::ReserveSeat => Some(GroupFunction::ReserveSeat),
            Self::TruncateSeat => Some(GroupFunction::TruncateSeat),
            Self::GetSeatCapacity => Some(GroupFunction::GetSeatCapacity),
            Self::ParkPrefix => Some(GroupFunction::ParkPrefix),
            Self::UnparkPrefix => Some(GroupFunction::UnparkPrefix),
            Self::DropParkedPrefix => Some(GroupFunction::DropParkedPrefix),
            Self::ReadParkedPrefix => Some(GroupFunction::ReadParkedPrefix),
            Self::AdmitParkedPrefix => Some(GroupFunction::AdmitParkedPrefix),
            Self::RestorePrefixBytes => Some(GroupFunction::RestorePrefixBytes),
            Self::GraftPrefixBytes => Some(GroupFunction::GraftPrefixBytes),
            Self::DecodeBatched => Some(GroupFunction::DecodeBatched),
            Self::ReleaseSeat => Some(GroupFunction::ReleaseSeat),
            Self::SetPrefixStoreBudget => Some(GroupFunction::SetPrefixStoreBudget),
            Self::GetPlacementLedger => Some(GroupFunction::GetPlacementLedger),
            Self::LastStepOccupancy => Some(GroupFunction::LastStepOccupancy),
            Self::StepRows => Some(GroupFunction::StepRows),
            Self::GetPlacementCapabilities => Some(GroupFunction::GetPlacementCapabilities),
            Self::GetKvBlockBytes => Some(GroupFunction::GetKvBlockBytes),
            Self::WorkingSetBytes => Some(GroupFunction::WorkingSetBytes),
            Self::GetCacheEncodings => Some(GroupFunction::GetCacheEncodings),
            Self::StreamingWindowBytes => Some(GroupFunction::StreamingWindowBytes),
            Self::SetWeightTiers => Some(GroupFunction::SetWeightTiers),
            Self::GetWeightsOnDisk => Some(GroupFunction::GetWeightsOnDisk),
            Self::InstallSourceParent => Some(GroupFunction::InstallSourceParent),
            Self::Encode => Some(GroupFunction::Encode),
            Self::BeginGraphLoad => Some(GroupFunction::BeginGraphLoad),
            Self::RunGraph => Some(GroupFunction::RunGraph),
            Self::VerifyRows => Some(GroupFunction::VerifyRows),
            Self::CommitVerified => Some(GroupFunction::CommitVerified),
            Self::AttachDrafter => Some(GroupFunction::AttachDrafter),
            Self::Draft => Some(GroupFunction::Draft),
            Self::SpanModel => Some(GroupFunction::SpanModel),
            Self::GetStageLedger => Some(GroupFunction::GetStageLedger),
            Self::GetPrecisionCapabilities => Some(GroupFunction::GetPrecisionCapabilities),
            Self::PlanWorkingSetBytes => Some(GroupFunction::PlanWorkingSetBytes),
            Self::SetPrecisionPlan => Some(GroupFunction::SetPrecisionPlan),
            Self::GetPrecisionPlan => Some(GroupFunction::GetPrecisionPlan),
            Self::SpanTensor => Some(GroupFunction::SpanTensor),
            Self::GetTensorPlacement => Some(GroupFunction::GetTensorPlacement),
            Self::GetTensorLinks => Some(GroupFunction::GetTensorLinks),
            Self::GetTensorComposition => Some(GroupFunction::GetTensorComposition),
            Self::JoinTensorGroup => Some(GroupFunction::JoinTensorGroup),
            Self::PublishPrefix => Some(GroupFunction::PublishPrefix),
            Self::AttachPrefix => Some(GroupFunction::AttachPrefix),
            Self::DropPrefix => Some(GroupFunction::DropPrefix),
            Self::GetPrefixHolding => Some(GroupFunction::GetPrefixHolding),
            Self::SetSnapshotBudget => Some(GroupFunction::SetSnapshotBudget),
            Self::GetSnapshotStore => Some(GroupFunction::GetSnapshotStore),
            Self::ExportPrefix => Some(GroupFunction::ExportPrefix),
            Self::ImportPrefix => Some(GroupFunction::ImportPrefix),
            Self::PrefillRows => Some(GroupFunction::PrefillRows),
            Self::EncodeFeatures => Some(GroupFunction::EncodeFeatures),
            Self::GetCrossRegion => Some(GroupFunction::GetCrossRegion),
            Self::DropCross => Some(GroupFunction::DropCross),
            Self::StepGreedy => Some(GroupFunction::StepGreedy),
            Self::PrefillGreedy => Some(GroupFunction::PrefillGreedy),
            Self::VerifyGreedy => Some(GroupFunction::VerifyGreedy),
            Self::GetVoice => Some(GroupFunction::GetVoice),
            Self::Synthesize => Some(GroupFunction::Synthesize),
            Self::EnqueueStepRows => Some(GroupFunction::EnqueueStepRows),
            Self::EnqueueEncodeFeatures => Some(GroupFunction::EnqueueEncodeFeatures),
            Self::PollStep => Some(GroupFunction::PollStep),
            Self::CollectStep => Some(GroupFunction::CollectStep),
            Self::AttachTower => Some(GroupFunction::AttachTower),
            Self::ShareGraphWeights => Some(GroupFunction::ShareGraphWeights),
            Self::AcquireSeat => Some(GroupFunction::AcquireSeat),
            Self::RetireSeat => Some(GroupFunction::RetireSeat),
            Self::GetSeatSupply => Some(GroupFunction::GetSeatSupply),
            Self::GetRefusalReason => Some(GroupFunction::GetRefusalReason),
            Self::SynthesizeRows => Some(GroupFunction::SynthesizeRows),
            Self::EnqueueStepGreedy => Some(GroupFunction::EnqueueStepGreedy),
            Self::CollectStepGreedy => Some(GroupFunction::CollectStepGreedy),
            Self::StepSampled => Some(GroupFunction::StepSampled),
            Self::VerifySampled => Some(GroupFunction::VerifySampled),
            Self::VerifySpeculative => Some(GroupFunction::VerifySpeculative),
            Self::DraftSampled => Some(GroupFunction::DraftSampled),
            Self::PlanUnitTiers => Some(GroupFunction::PlanUnitTiers),
            Self::SetUnitHomes => Some(GroupFunction::SetUnitHomes),
            Self::GetUnitTiers => Some(GroupFunction::GetUnitTiers),
            Self::ExportSeat => Some(GroupFunction::ExportSeat),
            Self::ImportSeat => Some(GroupFunction::ImportSeat),
            Self::GetSeatImageLimits => Some(GroupFunction::GetSeatImageLimits),
            Self::PinSeat => Some(GroupFunction::PinSeat),
            Self::SpillSeat => Some(GroupFunction::SpillSeat),
            Self::PlanStageWorkingSet => Some(GroupFunction::PlanStageWorkingSet),
            Self::SpillPrefix => Some(GroupFunction::SpillPrefix),
            Self::SetDiskDirectory => Some(GroupFunction::SetDiskDirectory),
            Self::StageSideRows => Some(GroupFunction::StageSideRows),
            Self::VerifyCallRows => Some(GroupFunction::VerifyCallRows),
            Self::LetGoDrafting => Some(GroupFunction::LetGoDrafting),
            Self::HoldDrafting => Some(GroupFunction::HoldDrafting),
            Self::GetSpeechPatches => Some(GroupFunction::GetSpeechPatches),
            Self::EncodeReference => Some(GroupFunction::EncodeReference),
            Self::PrefillSpeech => Some(GroupFunction::PrefillSpeech),
            Self::StepSpeechRows => Some(GroupFunction::StepSpeechRows),
        }
    }
}

/// Writes values into a frame.
#[derive(Debug, Default)]
pub struct Encoder {
    bytes: Vec<u8>,
    error: Option<PluginRefusal>,
    fixed_capacity: bool,
    /// The exact length a staged request must have when it is finished (S4d E2).
    exact: Option<usize>,
    /// The allocator's raw refusal of a staged request's reservation (S4d E2 review), taken by
    /// the client that sends it.
    reservation: Option<BridgeReservationCause>,
}

impl Encoder {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bytes: Vec::new(),
            error: None,
            fixed_capacity: false,
            exact: None,
            reservation: None,
        }
    }

    fn with_buffer(mut bytes: Vec<u8>) -> Self {
        bytes.clear();
        Self {
            bytes,
            error: None,
            fixed_capacity: true,
            exact: None,
            reservation: None,
        }
    }

    /// **A request of exactly `length` bytes, reserved once before its first byte** (S4d E2): the
    /// buffer never grows, so the host's staging for the frame is `length` and nothing more. A
    /// length past the frame, or a reservation that fails, is held as the encoder's error and
    /// surfaces at [`Self::finish`], as an overflowing append does; so does a request that does not
    /// come out at exactly `length`.
    fn exact(opcode: Opcode, length: Option<u64>) -> Self {
        let mut encoder = Self {
            bytes: Vec::new(),
            error: None,
            fixed_capacity: true,
            exact: None,
            reservation: None,
        };
        let past_frame = PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        };
        match length
            .and_then(|length| usize::try_from(length).ok())
            .filter(|length| *length <= MAX_FRAME_PAYLOAD)
        {
            None => encoder.error = Some(past_frame),
            Some(length) => {
                if let Err(cause) = try_reserve_exact(&mut encoder.bytes, length) {
                    // The allocator's refusal is not a frame defect (S4d E2 review): its own
                    // defect, and the raw cause kept for the client to retain.
                    encoder.error = Some(PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::RequestReservation,
                    });
                    encoder.reservation = Some(cause);
                } else {
                    encoder.exact = Some(length);
                    encoder.u32(opcode as u32);
                }
            }
        }
        encoder
    }

    /// Starts a request with its opcode so the request is built in one bounded buffer.
    #[must_use]
    pub fn with_opcode(opcode: Opcode) -> Self {
        let mut encoder = Self::new();
        encoder.u32(opcode as u32);
        encoder
    }

    fn append(&mut self, bytes: &[u8]) {
        if self.error.is_some() {
            return;
        }
        if checked_frame_length(self.bytes.len(), bytes.len()).is_err() {
            self.error = Some(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
            return;
        }
        if self.fixed_capacity {
            if self.bytes.capacity().saturating_sub(self.bytes.len()) < bytes.len() {
                self.error = Some(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
                return;
            }
        } else if try_reserve_exact(&mut self.bytes, bytes.len()).is_err() {
            self.error = Some(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
            return;
        }
        self.bytes.extend_from_slice(bytes);
    }

    pub fn u32(&mut self, value: u32) {
        self.append(&value.to_le_bytes());
    }

    pub fn u64(&mut self, value: u64) {
        self.append(&value.to_le_bytes());
    }

    pub fn usize(&mut self, value: usize) {
        self.u64(value as u64);
    }

    pub fn bytes32(&mut self, value: &[u8; 32]) {
        self.append(value);
    }

    /// Sixteen raw bytes, without a length prefix.
    pub fn bytes16(&mut self, value: &[u8; 16]) {
        self.append(value);
    }

    /// A spill directory's fixed array (ADR-0040), raw, without a length prefix: its length is a
    /// field of the representation that carries it.
    pub fn spill_dir(&mut self, value: &[u8; WeightTiersRepr::SPILL_DIR_CAPACITY]) {
        self.append(value);
    }

    /// A disk directory's fixed array (ABI 66), raw, without a length prefix: its length is a field of the
    /// representation that carries it.
    pub fn directory(&mut self, value: &[u8; DiskDirectoryRepr::DIRECTORY_CAPACITY]) {
        self.append(value);
    }

    /// A member's relay path field (ABI 25), raw, without a length prefix: its length is the
    /// field's own, and what it may hold is [`crate::plugin::repr::TensorMemberRepr::admit`]'s.
    pub fn relay_path(
        &mut self,
        value: &[u8; crate::plugin::repr::TENSOR_MEMBER_RELAY_PATH_BYTES],
    ) {
        self.append(value);
    }

    /// A refusal record's detail buffer (ABI 42), raw, without a length prefix: the record's own
    /// `detail_len` says how much is text, and [`crate::plugin::repr::RefusalReasonRepr::admit`]
    /// what it may hold.
    pub fn refusal_detail(
        &mut self,
        value: &[u8; crate::plugin::repr::RefusalReasonRepr::DETAIL_BYTES],
    ) {
        self.append(value);
    }

    /// A byte payload, length-prefixed. The one place raw bytes cross the bridge, and they cross
    /// as a payload rather than as a pointer for the reason the module header gives.
    pub fn slice_u8(&mut self, values: &[u8]) {
        self.usize(values.len());
        self.append(values);
    }

    pub fn slice_u64(&mut self, values: &[u64]) {
        self.usize(values.len());
        for value in values {
            self.u64(*value);
        }
    }

    /// A list of 32-bit words, length-prefixed: an `encode` input's tokens or selection
    /// (ADR-0043).
    pub fn slice_u32(&mut self, values: &[u32]) {
        self.usize(values.len());
        for value in values {
            self.u32(*value);
        }
    }

    /// A row of single-precision words, length-prefixed, as the little-endian bit patterns the ABI
    /// already moves them as (ADR-0038).
    pub fn slice_f32(&mut self, values: &[f32]) {
        self.usize(values.len());
        for value in values {
            self.u32(value.to_bits());
        }
    }

    /// Takes the allocator's raw refusal of this request's reservation, if there was one.
    fn take_reservation(&mut self) -> Option<BridgeReservationCause> {
        self.reservation.take()
    }

    pub fn finish(self) -> PluginResult<Vec<u8>> {
        if let Some(error) = self.error {
            return Err(error);
        }
        if self.exact.is_some_and(|length| length != self.bytes.len()) {
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
        }
        Ok(self.bytes)
    }
}

/// Reads values back out of a frame, refusing to read past its end.
#[derive(Debug)]
pub struct Decoder<'frame> {
    bytes: &'frame [u8],
    at: usize,
}

impl<'frame> Decoder<'frame> {
    #[must_use]
    pub const fn new(bytes: &'frame [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    #[must_use]
    pub fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.at)
    }

    pub fn expect_end(&self) -> PluginResult<()> {
        if self.at == self.bytes.len() {
            Ok(())
        } else {
            Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::TrailingBytes,
            })
        }
    }

    fn take(&mut self, count: usize) -> PluginResult<&'frame [u8]> {
        let end = self
            .at
            .checked_add(count)
            .ok_or(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            })?;
        let slice = self
            .bytes
            .get(self.at..end)
            .ok_or(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::ShortFrame,
            })?;
        self.at = end;
        Ok(slice)
    }

    pub fn u32(&mut self) -> PluginResult<u32> {
        let bytes = self.take(4)?;
        let array: [u8; 4] = bytes
            .try_into()
            .map_err(|_| PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::ShortFrame,
            })?;
        Ok(u32::from_le_bytes(array))
    }

    pub fn u64(&mut self) -> PluginResult<u64> {
        let bytes = self.take(8)?;
        let array: [u8; 8] = bytes
            .try_into()
            .map_err(|_| PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::ShortFrame,
            })?;
        Ok(u64::from_le_bytes(array))
    }

    pub fn usize(&mut self) -> PluginResult<usize> {
        let value = self.u64()?;
        usize::try_from(value).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })
    }

    pub fn bytes32(&mut self) -> PluginResult<[u8; 32]> {
        let bytes = self.take(32)?;
        bytes.try_into().map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::ShortFrame,
        })
    }

    /// Sixteen raw bytes; fewer remaining is `ShortFrame`.
    pub fn bytes16(&mut self) -> PluginResult<[u8; 16]> {
        let bytes = self.take(16)?;
        bytes.try_into().map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::ShortFrame,
        })
    }

    /// A spill directory's fixed array (ADR-0040); fewer bytes remaining is `ShortFrame`.
    pub fn spill_dir(&mut self) -> PluginResult<[u8; WeightTiersRepr::SPILL_DIR_CAPACITY]> {
        let bytes = self.take(WeightTiersRepr::SPILL_DIR_CAPACITY)?;
        bytes.try_into().map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::ShortFrame,
        })
    }

    /// A disk directory's fixed array (ABI 66); fewer bytes remaining is `ShortFrame`.
    pub fn directory(&mut self) -> PluginResult<[u8; DiskDirectoryRepr::DIRECTORY_CAPACITY]> {
        let bytes = self.take(DiskDirectoryRepr::DIRECTORY_CAPACITY)?;
        bytes.try_into().map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::ShortFrame,
        })
    }

    /// A member's relay path field (ABI 25); fewer bytes remaining is `ShortFrame`.
    pub fn relay_path(
        &mut self,
    ) -> PluginResult<[u8; crate::plugin::repr::TENSOR_MEMBER_RELAY_PATH_BYTES]> {
        let bytes = self.take(crate::plugin::repr::TENSOR_MEMBER_RELAY_PATH_BYTES)?;
        bytes.try_into().map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::ShortFrame,
        })
    }

    /// A refusal record's detail buffer (ABI 42); fewer bytes remaining is `ShortFrame`.
    pub fn refusal_detail(
        &mut self,
    ) -> PluginResult<[u8; crate::plugin::repr::RefusalReasonRepr::DETAIL_BYTES]> {
        let bytes = self.take(crate::plugin::repr::RefusalReasonRepr::DETAIL_BYTES)?;
        bytes.try_into().map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::ShortFrame,
        })
    }

    /// Reads a length-prefixed byte payload, refusing one that runs past the frame.
    ///
    /// `take` is what refuses the length: a frame that claims more bytes than it carries is
    /// `LengthPastFrame`, and nothing is allocated on the strength of the claim before it is
    /// checked.
    pub fn slice_u8(&mut self) -> PluginResult<Vec<u8>> {
        let count = self.usize()?;
        let source = self.take(count)?;
        let mut values = Vec::new();
        try_reserve_exact(&mut values, count).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        values.extend_from_slice(source);
        Ok(values)
    }

    pub fn borrowed_slice_u8(&mut self, limit: usize) -> PluginResult<&'frame [u8]> {
        let count = self.usize()?;
        if count > limit || count > self.remaining() {
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
        }
        self.take(count)
    }

    pub fn slice_u64(&mut self) -> PluginResult<Vec<u64>> {
        let len = self.usize()?;
        let bytes =
            len.checked_mul(std::mem::size_of::<u64>())
                .ok_or(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                })?;
        if bytes > self.remaining() {
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
        }
        let mut values = Vec::new();
        try_reserve_exact(&mut values, len).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..len {
            values.push(self.u64()?);
        }
        Ok(values)
    }

    /// Reads a length-prefixed list of 32-bit words, refusing one that runs past the frame before
    /// anything is allocated on the strength of its claim.
    pub fn slice_u32(&mut self) -> PluginResult<Vec<u32>> {
        let len = self.usize()?;
        let bytes =
            len.checked_mul(std::mem::size_of::<u32>())
                .ok_or(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                })?;
        if bytes > self.remaining() {
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
        }
        let mut values = Vec::new();
        try_reserve_exact(&mut values, len).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..len {
            values.push(self.u32()?);
        }
        Ok(values)
    }

    /// Reads a length-prefixed row of single-precision words, refusing one that runs past the
    /// frame before anything is allocated on the strength of its claim.
    pub fn slice_f32(&mut self) -> PluginResult<Vec<f32>> {
        let len = self.usize()?;
        let bytes =
            len.checked_mul(std::mem::size_of::<f32>())
                .ok_or(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                })?;
        if bytes > self.remaining() {
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
        }
        let mut values = Vec::new();
        try_reserve_exact(&mut values, len).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..len {
            values.push(f32::from_bits(self.u32()?));
        }
        Ok(values)
    }

    fn skip_slice_u64(&mut self) -> PluginResult<()> {
        let count = self.usize()?;
        let bytes =
            count
                .checked_mul(std::mem::size_of::<u64>())
                .ok_or(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                })?;
        self.take(bytes).map(|_| ())
    }
}

/// A value that crosses the bridge, encoded field by field.
pub trait Wire: Sized {
    fn encode(&self, encoder: &mut Encoder);
    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self>;
}

const DEVICE_ENTRY_WIRE_BYTES: usize = 56;

impl Wire for crate::plugin::api::DeviceEntryRepr {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u64(self.physical_device);
        encoder.u64(self.adapter_instance);
        encoder.bytes32(&self.adapter_path_kind);
        encoder.u32(self.adapter_path_kind_len);
        encoder.u32(self.adapter_path_version);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        Ok(Self {
            physical_device: decoder.u64()?,
            adapter_instance: decoder.u64()?,
            adapter_path_kind: decoder.bytes32()?,
            adapter_path_kind_len: decoder.u32()?,
            adapter_path_version: decoder.u32()?,
        })
    }
}

struct DeviceListMessage(Vec<crate::plugin::api::DeviceEntryRepr>);

fn decode_device_list_into(
    decoder: &mut Decoder<'_>,
    entries: &mut Vec<crate::plugin::api::DeviceEntryRepr>,
) -> PluginResult<()> {
    let count = usize::try_from(decoder.u32()?).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    if count > MAX_PROBE_ENTRIES {
        return Err(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        });
    }
    ensure_count_fits(decoder, count, DEVICE_ENTRY_WIRE_BYTES)?;
    try_reserve_exact(entries, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        entries.push(crate::plugin::api::DeviceEntryRepr::decode(decoder)?);
    }
    Ok(())
}

impl Wire for DeviceListMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u32(u32::try_from(self.0.len()).unwrap_or(u32::MAX));
        for entry in &self.0 {
            entry.encode(encoder);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let mut entries = Vec::new();
        decode_device_list_into(decoder, &mut entries)?;
        Ok(Self(entries))
    }
}

macro_rules! wire_struct {
    ($name:ty { $($field:ident : $kind:ident),* $(,)? }) => {
        impl Wire for $name {
            fn encode(&self, encoder: &mut Encoder) {
                $(wire_struct!(@put encoder, self.$field, $kind);)*
            }

            fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
                Ok(Self {
                    $($field: wire_struct!(@get decoder, $kind)?,)*
                })
            }
        }
    };
    (@put $encoder:ident, $value:expr, u32) => { $encoder.u32($value) };
    (@put $encoder:ident, $value:expr, u64) => { $encoder.u64($value) };
    (@put $encoder:ident, $value:expr, i32) => { $encoder.u32($value as u32) };
    (@put $encoder:ident, $value:expr, i64) => { $encoder.u64($value as u64) };
    (@put $encoder:ident, $value:expr, usize) => { $encoder.usize($value) };
    (@put $encoder:ident, $value:expr, f32) => { $encoder.u32($value.to_bits()) };
    (@put $encoder:ident, $value:expr, bytes32) => { $encoder.bytes32(&$value) };
    (@put $encoder:ident, $value:expr, bytes16) => { $encoder.bytes16(&$value) };
    (@put $encoder:ident, $value:expr, spill_dir) => { $encoder.spill_dir(&$value) };
    (@put $encoder:ident, $value:expr, directory) => { $encoder.directory(&$value) };
    (@put $encoder:ident, $value:expr, relay_path) => { $encoder.relay_path(&$value) };
    (@put $encoder:ident, $value:expr, refusal_detail) => { $encoder.refusal_detail(&$value) };
    (@put $encoder:ident, $value:expr, nested) => { $value.encode($encoder) };
    (@put $encoder:ident, $value:expr, nested3) => {
        for item in &$value {
            item.encode($encoder);
        }
    };
    (@put $encoder:ident, $value:expr, words4) => {
        for word in $value {
            $encoder.u64(word);
        }
    };
    (@put $encoder:ident, $value:expr, words8) => {
        for word in $value {
            $encoder.u64(word);
        }
    };
    (@put $encoder:ident, $value:expr, halfwords16) => {
        for word in $value {
            $encoder.u32(word);
        }
    };
    (@put $encoder:ident, $value:expr, halfwords8) => {
        for word in $value {
            $encoder.u32(word);
        }
    };
    (@get $decoder:ident, u32) => { $decoder.u32() };
    (@get $decoder:ident, u64) => { $decoder.u64() };
    (@get $decoder:ident, i32) => { $decoder.u32().map(|word| word as i32) };
    (@get $decoder:ident, i64) => { $decoder.u64().map(|word| word as i64) };
    (@get $decoder:ident, usize) => { $decoder.usize() };
    (@get $decoder:ident, f32) => { $decoder.u32().map(f32::from_bits) };
    (@get $decoder:ident, bytes32) => { $decoder.bytes32() };
    (@get $decoder:ident, bytes16) => { $decoder.bytes16() };
    (@get $decoder:ident, spill_dir) => { $decoder.spill_dir() };
    (@get $decoder:ident, directory) => { $decoder.directory() };
    (@get $decoder:ident, relay_path) => { $decoder.relay_path() };
    (@get $decoder:ident, refusal_detail) => { $decoder.refusal_detail() };
    (@get $decoder:ident, nested) => { Wire::decode($decoder) };
    (@get $decoder:ident, nested3) => {
        (|| -> PluginResult<[_; 3]> {
            Ok([
                Wire::decode($decoder)?,
                Wire::decode($decoder)?,
                Wire::decode($decoder)?,
            ])
        })()
    };
    (@get $decoder:ident, words4) => {
        (|| -> PluginResult<[u64; 4]> {
            let mut words = [0_u64; 4];
            for word in &mut words {
                *word = $decoder.u64()?;
            }
            Ok(words)
        })()
    };
    (@get $decoder:ident, words8) => {
        (|| -> PluginResult<[u64; 8]> {
            let mut words = [0_u64; 8];
            for word in &mut words {
                *word = $decoder.u64()?;
            }
            Ok(words)
        })()
    };
    (@get $decoder:ident, halfwords16) => {
        (|| -> PluginResult<[u32; 16]> {
            let mut words = [0_u32; 16];
            for word in &mut words {
                *word = $decoder.u32()?;
            }
            Ok(words)
        })()
    };
    (@get $decoder:ident, halfwords8) => {
        (|| -> PluginResult<[u32; 8]> {
            let mut words = [0_u32; 8];
            for word in &mut words {
                *word = $decoder.u32()?;
            }
            Ok(words)
        })()
    };
}

wire_struct!(ContentHashRepr {
    digest: bytes32,
    schema_name: bytes32,
    schema_version: u32,
    schema_name_len: u32,
});

wire_struct!(SecurityEnvelope {
    security_context: u64,
    tenant: u64,
});

wire_struct!(OperationAttemptKeyRepr {
    operation_kind: u32,
    sequence: u32,
    incarnation: u64,
    recovery_domain: u64,
    portable_identity: nested,
});

wire_struct!(ProfileRefRepr {
    name: bytes32,
    name_len: u32,
    version: u32,
    body_hash: nested,
    schema_ref: nested,
});

wire_struct!(StateRepresentationRequirementRepr {
    struct_size: usize,
    is_exact: u32,
    error_contract: u32,
    phase: u32,
    layout_class: u32,
    memory_space: u64,
    tier: u32,
    profile: nested,
});

wire_struct!(StateTransitionRepr {
    from: nested,
    to: nested,
    is_lossy: u32,
    admission: nested,
    durability_class: u32,
    orphan_ref: nested,
});

wire_struct!(BlockRangeRepr {
    first_block: u64,
    block_count: u64,
    tier: u32,
    reserved: u32,
});

wire_struct!(CapabilityBlobRepr {
    struct_size: usize,
    predicates: u64,
    predicates_high: u64,
    compliance_scopes: u32,
    reserved: u32,
});

// The ADR-0031 report: 32 encoded bytes, field by field, no pointer and no length prefix. The
// decoder does not admit it; the client admits the decoded value before returning it.
wire_struct!(OpenedDeviceIdentityReport {
    struct_size: usize,
    version: u32,
    identity_kind: u32,
    identity: bytes16,
});

// The three ADR-0039 placement reports, field by field. The decoder does not admit them; the
// client admits the decoded value before returning it, as it does the identity report.
wire_struct!(PlacementCapabilitiesRepr {
    struct_size: usize,
    tier_count: u32,
    reserved: u32,
    device_free: u64,
    device_total: u64,
    host_free: u64,
    host_total: u64,
    allocation_granule: u64,
    alignment: u64,
    driver_headroom: u64,
    block_positions: u64,
    prefill_chunk_positions: u64,
});

// ABI 19's cache-encoding row: three words. The client admits it before returning it.
wire_struct!(CacheEncodingRowRepr {
    struct_size: usize,
    pairs: u64,
    reserved: u64,
});

wire_struct!(KvBlockBytesRepr {
    struct_size: usize,
    key_encoding: u32,
    value_encoding: u32,
    block_positions: u64,
    cache_layers: u64,
    key_bytes_per_block: u64,
    value_bytes_per_block: u64,
    key_slack_bytes: u64,
    value_slack_bytes: u64,
    most_pool_bytes: u64,
});

wire_struct!(WorkingSetRepr {
    struct_size: usize,
    allocations: u64,
    bytes: u64,
    budgeted: u64,
    host_resident_weight_bytes: u64,
    host_held_bytes: u64,
    pass_scratch_bytes: u64,
    graph_bytes: u64,
    code_bytes: u64,
    exchange_bytes: u64,
    weights_prepared_bytes: u64,
    device_weight_bytes: u64,
});

// The two ADR-0040 representations. The client admits the window report it decodes; the worker's
// in-process adapter admits the tiers before its plugin is reached.
wire_struct!(StreamingWindowRepr {
    struct_size: usize,
    slots: u64,
    unit_bytes: u64,
    window_bytes: u64,
    units: u64,
    resident_bytes: u64,
});

// The seat's disk share. The client admits it against the disk ceiling it saw set on the model's
// load, as the in-process adapter does.
wire_struct!(WeightsOnDiskRepr {
    struct_size: usize,
    weights_on_disk: u64,
});

// The three ABI 47 unit-tier representations. The client admits the plan and the ledger it
// decodes; the worker's in-process adapter admits the homes before its plugin is reached.
wire_struct!(crate::plugin::repr::UnitClassRepr {
    unit_bytes: u64,
    units: u64,
});

wire_struct!(crate::plugin::repr::UnitTierPlanRepr {
    struct_size: usize,
    classes: nested3,
    fixed_bytes: u64,
    profile_counts: u64,
});

wire_struct!(crate::plugin::repr::UnitHomeCountsRepr {
    card: u64,
    host: u64,
    disk: u64,
});

wire_struct!(crate::plugin::repr::UnitHomesRepr {
    struct_size: usize,
    classes: nested3,
    card_pool_slots: u64,
    host_cache_slots: u64,
    profile_present: u32,
    reserved: u32,
    profile: nested,
});

wire_struct!(crate::plugin::repr::UnitTierBytesRepr {
    card_bytes: u64,
    host_bytes: u64,
    disk_bytes: u64,
});

wire_struct!(crate::plugin::repr::UnitTierLedgerRepr {
    struct_size: usize,
    classes: nested3,
    card_pool_bytes: u64,
    host_cache_bytes: u64,
    hits: u64,
    cpu_computed: u64,
    link_read: u64,
    copied: u64,
    disk_reads: u64,
});

wire_struct!(WeightTiersRepr {
    struct_size: usize,
    host_bytes: u64,
    disk_bytes: u64,
    spill_dir_len: u32,
    reserved: u32,
    spill_dir: spill_dir,
});

wire_struct!(DiskDirectoryRepr {
    struct_size: usize,
    directory_len: u32,
    reserved: u32,
    directory: directory,
});

wire_struct!(HealthRepr {
    struct_size: usize,
    healthy: u32,
    incarnation: u64,
    reset_count: u64,
});

wire_struct!(DurabilityProofRepr {
    manifest_hash: nested,
    proof: nested,
    durability_class: u32,
    is_present: u32,
});

wire_struct!(RecoveryDomainPositionRepr {
    domain: u64,
    sequence: u64,
    micros_since_domain_epoch: u64,
    attestation: nested,
    is_attested: u32,
    takeover_semantics: u32,
});

wire_struct!(AttemptRecoveryOperationCapabilityRepr {
    operation_kind: u32,
    level: u32,
    in_flight_lease_millis: u64,
    max_resolution_millis: u64,
    has_in_flight_lease: u32,
    has_max_resolution: u32,
});

wire_struct!(BackendAttemptStatusRepr {
    tag: u32,
    result_hash: nested,
    start_record: nested,
    resolution_deadline_micros: u64,
});

wire_struct!(BackendCreateInfo {
    struct_size: usize,
    abi_version: u32,
    generation: u32,
    security: nested,
});

wire_struct!(ExecutionBufferRepr {
    allocation: u64,
    offset: u64,
    length: u64,
    slot: u32,
    access: u32,
});

/// A bind, with its allocation slice carried as a list rather than as a pointer.
///
/// Same reason as [`SubmitIdentityMessage`]: a `SliceRepr` is an address in the sender's process,
/// so what crosses is the values, and the receiver rebuilds a descriptor over its own copy.
#[derive(Clone, Debug)]
pub struct BindMessage<'a> {
    pub struct_size: usize,
    pub constraint_profile: ProfileRefRepr,
    pub carries_exact_requirement: u32,
    pub security: SecurityEnvelope,
    pub allocations: Cow<'a, [ExecutionBufferRepr]>,
}

impl<'a> BindMessage<'a> {
    /// The message for a bind and the allocations it is over.
    #[must_use]
    pub fn of(info: &BindInfoRepr, allocations: &'a [ExecutionBufferRepr]) -> Self {
        Self {
            struct_size: info.struct_size,
            constraint_profile: info.constraint_profile,
            carries_exact_requirement: info.carries_exact_requirement,
            security: info.security,
            allocations: Cow::Borrowed(allocations),
        }
    }

    /// The bind, with a descriptor over this side's copy of the allocations.
    #[must_use]
    pub fn info(&self) -> BindInfoRepr {
        BindInfoRepr {
            struct_size: self.struct_size,
            constraint_profile: self.constraint_profile,
            carries_exact_requirement: self.carries_exact_requirement,
            security: self.security,
            allocations: SliceRepr::of(&self.allocations),
        }
    }
}

impl Wire for BindMessage<'_> {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.usize(self.struct_size);
        self.constraint_profile.encode(encoder);
        encoder.u32(self.carries_exact_requirement);
        self.security.encode(encoder);
        encoder.usize(self.allocations.len());
        for value in self.allocations.iter() {
            value.encode(encoder);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let struct_size = decoder.usize()?;
        let constraint_profile = Wire::decode(decoder)?;
        let carries_exact_requirement = decoder.u32()?;
        let security = Wire::decode(decoder)?;
        let count = decoder.usize()?;
        let mut allocations = Vec::new();
        try_reserve_exact(&mut allocations, count).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..count {
            allocations.push(ExecutionBufferRepr::decode(decoder)?);
        }
        Ok(Self {
            struct_size,
            constraint_profile,
            carries_exact_requirement,
            security,
            allocations: Cow::Owned(allocations),
        })
    }
}

impl Wire for OpaqueHandle {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u64(self.raw);
        encoder.u64(self.generation);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let raw = decoder.u64()?;
        let generation = decoder.u64()?;
        Ok(Self { raw, generation })
    }
}

macro_rules! wire_handle {
    ($($name:ident),+ $(,)?) => {
        $(
            impl Wire for $name {
                fn encode(&self, encoder: &mut Encoder) {
                    self.0.encode(encoder);
                }

                fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
                    Ok(Self(OpaqueHandle::decode(decoder)?))
                }
            }
        )+
    };
}

wire_handle!(
    BackendHandle,
    DeviceHandle,
    QueueHandle,
    EventHandle,
    ExecutableHandle,
    StateHandle,
    StoreHandle,
    ModelLoadHandle,
    ModelHandle,
    WorkspaceHandle,
);

wire_struct!(SourceOperationContext {
    struct_size: u64,
    revision: u32,
    reserved: u32,
    endpoint_id: u64,
    parent_incarnation: u64,
    row_id: u64,
    row_incarnation: u64,
    transport_incarnation: u64,
    operation_nonce: u64,
});

wire_struct!(ModelLoadContextRepr {
    struct_size: u64,
    security: nested,
    device_incarnation: u64,
    source_operation: nested,
});

wire_struct!(ModelArtifactLoadCapabilityRepr {
    struct_size: usize,
    profile: nested,
    manifest_version: u32,
    supported_encodings: u64,
    supported_schedule_classes: u64,
    max_chunk_bytes: u64,
    supported_registry_encodings: words8,
    max_in_flight: u32,
    max_in_flight_per_seat: u32,
});

wire_struct!(MoeShapeRepr {
    moe_present: u64,
    expert_count: u64,
    top_k: u64,
    expert_width: u64,
    shared_experts: u64,
    shared_width: u64,
    moe_layers: u64,
    shared_gate: u64,
});

wire_struct!(StreamShapeRepr {
    stream_present: u64,
    branches: u64,
    branch_rank: u64,
    index_heads: u64,
    index_kv_heads: u64,
    index_head_dim: u64,
    index_budget: u64,
    index_block: u64,
    table_layer: u64,
    table_rows: u64,
    table_width: u64,
    table_heads: u64,
    table_conv_kernel: u64,
    table_conv_dilation: u64,
    draft_layers: u64,
    reserved: u64,
});

wire_struct!(AttentionKindRepr {
    kv_elements: u64,
    head_dim: u64,
    rotated_pairs: u64,
    window: u64,
});

wire_struct!(KvLayoutRepr {
    layout_present: u64,
    owning_layers: u64,
    windowed_layers: words4,
    windowed: nested,
    full: nested,
});

wire_struct!(SuppressedTokensRepr {
    count: u32,
    reserved: u32,
    ids: halfwords16,
});

wire_struct!(ModelShapeRepr {
    struct_size: usize,
    layers: u64,
    hidden: u64,
    feed_forward: u64,
    query_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    kv_elements: u64,
    rotary_dim: u64,
    rope_base_bits: u32,
    epsilon_bits: u32,
    context: u64,
    vocabulary: u64,
    recurrence_present: u32,
    recurrence_reserved: u32,
    recurrence_state: u64,
    recurrence_key_heads: u64,
    recurrence_value_heads: u64,
    recurrence_conv_kernel: u64,
    recurrence_full_attention_interval: u64,
    moe: nested,
    stream: nested,
    kv_layout: nested,
    suppressed: nested,
    gdp: words4,
});

wire_struct!(ModelSnapshotRepr {
    struct_size: usize,
    source_artifact_hash: nested,
    source_artifact_length: u64,
    profile: nested,
    shape_hash: nested,
    shape: nested,
    pinned_model_hash: nested,
    pinned_processors_hash: nested,
    pinned_configuration_hash: nested,
    snapshot_hash: nested,
});

wire_struct!(WorkspacePolicyRepr {
    struct_size: usize,
    pool_kind: u32,
    pool_reserved: u32,
    pool_value: u64,
    weights_on_card_kind: u32,
    weights_on_card_value: u64,
    kv_in_host: u64,
    seats: u32,
    seats_reserved: u32,
    selected_context: u64,
    prefill_chunk_tokens: u64,
});

wire_struct!(ModelLoadWorkspacePairRepr {
    struct_size: usize,
    load: nested,
    workspace: nested,
});

wire_struct!(WorkspaceCapacityRepr {
    struct_size: usize,
    served_window: u64,
    seats: u32,
    seats_reserved: u32,
    admission_padding: u64,
    pool_blocks: u64,
});

wire_struct!(GraphPortRepr {
    struct_size: usize,
    role: u32,
    pair: u32,
    dtype: u32,
    rank: u32,
    min: words8,
    max: words8,
    symbol: halfwords8,
    value_dependent: u32,
    reserved: u32,
});

wire_struct!(GraphLoadAnswerRepr {
    struct_size: usize,
    load: nested,
    workspace: nested,
    arena_bytes_per_seat: u64,
    reserved: u64,
});

/// A port on the wire: its size word, four words, three arrays of eight and two words.
const GRAPH_PORT_WIRE_BYTES: usize = 8 + 4 * 4 + 8 * 8 * 2 + 4 * 8 + 4 + 4;

/// **A graph load, owned, as [`Opcode::BeginGraphLoad`] carries it** (ADR-0045): the fields of
/// [`crate::plugin::graph::GraphLoad`] with both port lists inline.
#[derive(Clone, Debug)]
pub struct GraphLoadMessage {
    pub source_artifact_hash: ContentHashRepr,
    pub source_artifact_length: u64,
    pub profile: ProfileRefRepr,
    pub signature_hash: ContentHashRepr,
    pub snapshot_hash: ContentHashRepr,
    pub seats: u32,
    pub max_requests: u32,
    pub weights_on_card_kind: u32,
    pub weights_on_card_value: u64,
    pub inputs: Vec<GraphPortRepr>,
    pub outputs: Vec<GraphPortRepr>,
}

impl GraphLoadMessage {
    #[cfg(test)]
    fn of(load: &crate::plugin::graph::GraphLoad<'_>) -> Self {
        Self {
            source_artifact_hash: load.source_artifact_hash,
            source_artifact_length: load.source_artifact_length,
            profile: load.profile,
            signature_hash: load.signature_hash,
            snapshot_hash: load.snapshot_hash,
            seats: load.seats,
            max_requests: load.max_requests,
            weights_on_card_kind: load.weights_on_card_kind,
            weights_on_card_value: load.weights_on_card_value,
            inputs: load.inputs.to_vec(),
            outputs: load.outputs.to_vec(),
        }
    }

    fn borrowed(&self) -> crate::plugin::graph::GraphLoad<'_> {
        crate::plugin::graph::GraphLoad {
            source_artifact_hash: self.source_artifact_hash,
            source_artifact_length: self.source_artifact_length,
            profile: self.profile,
            signature_hash: self.signature_hash,
            snapshot_hash: self.snapshot_hash,
            seats: self.seats,
            max_requests: self.max_requests,
            weights_on_card_kind: self.weights_on_card_kind,
            weights_on_card_value: self.weights_on_card_value,
            inputs: &self.inputs,
            outputs: &self.outputs,
        }
    }
}

fn decode_ports(decoder: &mut Decoder<'_>) -> PluginResult<Vec<GraphPortRepr>> {
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, GRAPH_PORT_WIRE_BYTES)?;
    if count > crate::plugin::graph::GRAPH_MAX_PORTS {
        return Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::BeginGraphLoad,
        });
    }
    let mut ports = Vec::new();
    try_reserve_exact(&mut ports, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        ports.push(GraphPortRepr::decode(decoder)?);
    }
    Ok(ports)
}

/// **A graph load on the wire**, encoded from the host's borrowed spelling: the one encoding of
/// [`GraphLoadMessage`], so the client sends its load without an owned copy of the port lists.
fn encode_graph_load(encoder: &mut Encoder, load: &crate::plugin::graph::GraphLoad<'_>) {
    load.source_artifact_hash.encode(encoder);
    encoder.u64(load.source_artifact_length);
    load.profile.encode(encoder);
    load.signature_hash.encode(encoder);
    load.snapshot_hash.encode(encoder);
    encoder.u32(load.seats);
    encoder.u32(load.max_requests);
    encoder.u32(load.weights_on_card_kind);
    encoder.u64(load.weights_on_card_value);
    for list in [load.inputs, load.outputs] {
        encoder.usize(list.len());
        for port in list {
            port.encode(encoder);
        }
    }
}

impl Wire for GraphLoadMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encode_graph_load(encoder, &self.borrowed());
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        Ok(Self {
            source_artifact_hash: ContentHashRepr::decode(decoder)?,
            source_artifact_length: decoder.u64()?,
            profile: ProfileRefRepr::decode(decoder)?,
            signature_hash: ContentHashRepr::decode(decoder)?,
            snapshot_hash: ContentHashRepr::decode(decoder)?,
            seats: decoder.u32()?,
            max_requests: decoder.u32()?,
            weights_on_card_kind: decoder.u32()?,
            weights_on_card_value: decoder.u64()?,
            inputs: decode_ports(decoder)?,
            outputs: decode_ports(decoder)?,
        })
    }
}

/// **One input of a `RunGraph` request, owned**: its descriptor and its bytes, held in storage
/// aligned to eight once decoded.
#[derive(Clone, Debug)]
pub struct RunGraphInputWire {
    pub port: u32,
    pub dtype: u32,
    pub rank: u32,
    pub shape: [u64; 8],
    pub bytes: crate::plugin::graph::TensorStorage,
}

/// **One request of a `RunGraph` call, owned**: its inputs and, per output, `(port, dtype,
/// capacity)`.
#[derive(Clone, Debug, Default)]
pub struct RunGraphRequestWire {
    pub inputs: Vec<RunGraphInputWire>,
    pub outputs: Vec<(u32, u32, u64)>,
}

/// The requests of one [`Opcode::RunGraph`] after the seat (ADR-0045).
#[derive(Clone, Debug, Default)]
pub struct RunGraphRequestMessage {
    pub requests: Vec<RunGraphRequestWire>,
}

impl RunGraphRequestMessage {
    /// What crosses a frame for each request, read from the owned message.
    fn sizes(&self) -> Vec<crate::plugin::graph::RunGraphSizes> {
        self.requests
            .iter()
            .map(|request| crate::plugin::graph::RunGraphSizes {
                inputs: request
                    .inputs
                    .iter()
                    .map(|input| input.bytes.as_bytes().len() as u64)
                    .collect(),
                capacities: request
                    .outputs
                    .iter()
                    .map(|(_, _, capacity)| *capacity)
                    .collect(),
            })
            .collect()
    }
}

/// One input of a `RunGraph` request on the wire: port, dtype, rank, shape and its bytes.
fn encode_run_graph_input(
    encoder: &mut Encoder,
    port: u32,
    dtype: u32,
    rank: u32,
    shape: &[u64; 8],
    bytes: &[u8],
) {
    encoder.u32(port);
    encoder.u32(dtype);
    encoder.u32(rank);
    for extent in shape {
        encoder.u64(*extent);
    }
    encoder.slice_u8(bytes);
}

/// One output of a `RunGraph` request on the wire: port, dtype and capacity.
fn encode_run_graph_output(encoder: &mut Encoder, port: u32, dtype: u32, capacity: u64) {
    encoder.u32(port);
    encoder.u32(dtype);
    encoder.u64(capacity);
}

/// **The requests of a `RunGraph` on the wire, from the caller's borrowed requests** (S4d E2):
/// byte for byte what [`RunGraphRequestMessage`] encodes, without an owned copy of any input.
fn encode_run_graph_requests(
    encoder: &mut Encoder,
    requests: &[crate::plugin::graph::GraphRequest<'_, '_>],
) {
    encoder.usize(requests.len());
    for request in requests {
        encoder.usize(request.inputs.len());
        for tensor in request.inputs {
            encode_run_graph_input(
                encoder,
                tensor.port,
                tensor.dtype,
                tensor.rank,
                &tensor.shape,
                tensor.bytes,
            );
        }
        encoder.usize(request.outputs.len());
        for output in request.outputs.iter() {
            encode_run_graph_output(
                encoder,
                output.port,
                output.dtype,
                output.bytes.len() as u64,
            );
        }
    }
}

impl Wire for RunGraphRequestMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.usize(self.requests.len());
        for request in &self.requests {
            encoder.usize(request.inputs.len());
            for input in &request.inputs {
                encode_run_graph_input(
                    encoder,
                    input.port,
                    input.dtype,
                    input.rank,
                    &input.shape,
                    input.bytes.as_bytes(),
                );
            }
            encoder.usize(request.outputs.len());
            for (port, dtype, capacity) in &request.outputs {
                encode_run_graph_output(encoder, *port, *dtype, *capacity);
            }
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let function = GroupFunction::RunGraph;
        let count = decoder.usize()?;
        ensure_count_fits(decoder, count, RUN_GRAPH_REQUEST_PER_REQUEST)?;
        if count > crate::plugin::graph::GRAPH_MAX_REQUESTS as usize {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut requests = Vec::new();
        try_reserve_exact(&mut requests, count).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..count {
            let inputs_count = decoder.usize()?;
            ensure_count_fits(decoder, inputs_count, RUN_GRAPH_REQUEST_PER_INPUT)?;
            if inputs_count > crate::plugin::graph::GRAPH_MAX_PORTS {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            let mut request = RunGraphRequestWire::default();
            try_reserve_exact(&mut request.inputs, inputs_count).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            for _ in 0..inputs_count {
                let port = decoder.u32()?;
                let dtype = decoder.u32()?;
                let rank = decoder.u32()?;
                let mut shape = [0_u64; 8];
                for extent in &mut shape {
                    *extent = decoder.u64()?;
                }
                // Copied into storage aligned to eight before the backend sees it.
                let bytes = decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
                let bytes = crate::plugin::graph::TensorStorage::copied(bytes, function)?;
                request.inputs.push(RunGraphInputWire {
                    port,
                    dtype,
                    rank,
                    shape,
                    bytes,
                });
            }
            let outputs_count = decoder.usize()?;
            ensure_count_fits(decoder, outputs_count, RUN_GRAPH_REQUEST_PER_OUTPUT)?;
            if outputs_count > crate::plugin::graph::GRAPH_MAX_PORTS {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            try_reserve_exact(&mut request.outputs, outputs_count).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            for _ in 0..outputs_count {
                request
                    .outputs
                    .push((decoder.u32()?, decoder.u32()?, decoder.u64()?));
            }
            requests.push(request);
        }
        Ok(Self { requests })
    }
}

/// **One answered output of a `RunGraph` reply**: the three answered words and exactly the
/// `written` bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunGraphOutputWire {
    pub rank: u32,
    pub shape: [u64; 8],
    pub written: u64,
    pub bytes: Vec<u8>,
}

/// The reply of one [`Opcode::RunGraph`]: the count answered and every request's outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunGraphReplyMessage {
    pub answered: u64,
    pub requests: Vec<Vec<RunGraphOutputWire>>,
}

impl Wire for RunGraphReplyMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u64(self.answered);
        encoder.usize(self.requests.len());
        for outputs in &self.requests {
            encoder.usize(outputs.len());
            for output in outputs {
                encoder.u32(output.rank);
                for extent in output.shape {
                    encoder.u64(extent);
                }
                encoder.u64(output.written);
                encoder.slice_u8(&output.bytes);
            }
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let answered = decoder.u64()?;
        let count = decoder.usize()?;
        ensure_count_fits(decoder, count, RUN_GRAPH_REPLY_PER_REQUEST)?;
        let mut requests = Vec::new();
        try_reserve_exact(&mut requests, count).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..count {
            let outputs_count = decoder.usize()?;
            ensure_count_fits(decoder, outputs_count, RUN_GRAPH_REPLY_PER_OUTPUT)?;
            let mut outputs = Vec::new();
            try_reserve_exact(&mut outputs, outputs_count).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            for _ in 0..outputs_count {
                let rank = decoder.u32()?;
                let mut shape = [0_u64; 8];
                for extent in &mut shape {
                    *extent = decoder.u64()?;
                }
                let written = decoder.u64()?;
                let bytes = decoder.slice_u8()?;
                outputs.push(RunGraphOutputWire {
                    rank,
                    shape,
                    written,
                    bytes,
                });
            }
            requests.push(outputs);
        }
        Ok(Self { answered, requests })
    }
}

/// **A `RunGraph` reply as the client reads it** (S4d E2): the answered words of every output
/// and where its row starts in the received frame, so rows are copied from the frame straight into
/// the caller's outputs.
struct RunGraphReplyLayout {
    answered: u64,
    answers: Vec<Vec<crate::plugin::graph::GraphAnswer>>,
    rows: Vec<usize>,
}

/// **Reads a `RunGraph` reply against the requests it answers**: the request count and every
/// request's output count must be the ones sent, and each row's byte length its `written`, before
/// any of the reply's bookkeeping grows past what those counts fix. A reply that breaks either is
/// malformed and fences, as a reply whose row is shorter than its `written` always has.
fn decode_run_graph_reply(
    decoder: &mut Decoder<'_>,
    requests: &[crate::plugin::graph::GraphRequest<'_, '_>],
    function: GroupFunction,
) -> PluginResult<RunGraphReplyLayout> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    let reserve_failed = |_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    };
    let answered = decoder.u64()?;
    if decoder.usize()? != requests.len() {
        return Err(malformed());
    }
    let outputs = requests
        .iter()
        .map(|request| request.outputs.len())
        .sum::<usize>();
    let mut answers = Vec::new();
    try_reserve_exact(&mut answers, requests.len()).map_err(reserve_failed)?;
    let mut rows = Vec::new();
    try_reserve_exact(&mut rows, outputs).map_err(reserve_failed)?;
    for request in requests {
        if decoder.usize()? != request.outputs.len() {
            return Err(malformed());
        }
        let mut request_answers = Vec::new();
        try_reserve_exact(&mut request_answers, request.outputs.len()).map_err(reserve_failed)?;
        for _ in 0..request.outputs.len() {
            let rank = decoder.u32()?;
            let mut shape = [0_u64; 8];
            for extent in &mut shape {
                *extent = decoder.u64()?;
            }
            let written = decoder.u64()?;
            let row = decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
            if row.len() as u64 != written {
                return Err(malformed());
            }
            rows.push(decoder.at - row.len());
            request_answers.push(crate::plugin::graph::GraphAnswer {
                rank,
                shape,
                written,
            });
        }
        answers.push(request_answers);
    }
    Ok(RunGraphReplyLayout {
        answered,
        answers,
        rows,
    })
}

wire_struct!(SeatContextRepr {
    struct_size: usize,
    security: nested,
    device_incarnation: u64,
    model: nested,
    workspace: nested,
    slot: u32,
    reserved: u32,
});

wire_struct!(SeatReservationRepr {
    struct_size: usize,
    granted: u32,
    prompt_word: u32,
    blocks_wanted: u64,
    blocks_available: u64,
});

wire_struct!(SeatCapacityRepr {
    struct_size: usize,
    held_blocks: u64,
    pool_blocks: u64,
    minimum_prefill_chunk: u64,
    prefix_bytes_per_block: u64,
    prefix_block_positions: u64,
    parked_prefix_capacity: u64,
    widest_parked_prefix_bytes: u64,
});

wire_struct!(PlacementReportRepr {
    struct_size: usize,
    blocks: u64,
    free: u64,
    cache_bytes: u64,
    asked_kind: u32,
    asked_reserved: u32,
    asked_value: u64,
    fitted_present: u32,
    card_free_present: u32,
    kfd_available: u64,
    card_free: u64,
    fitted_to_present: u32,
    reserved: u32,
    fitted_to: u64,
    store_blocks: u64,
    store_free: u64,
    leaving: u64,
});

wire_struct!(PrefixContextRepr {
    struct_size: usize,
    security: nested,
    device_incarnation: u64,
    model: nested,
    workspace: nested,
    slot: u32,
    reserved: u32,
    handle: u64,
    positions: u64,
    was_at: u64,
    at: u64,
});

// ABI 26's share (ADR-0052), every word as it is laid out; both sides admit it.
wire_struct!(crate::plugin::repr::PrefixShareRepr {
    struct_size: usize,
    security: nested,
    device_incarnation: u64,
    model: nested,
    workspace: nested,
    slot: u32,
    scope: u32,
    handle: u64,
    positions: u64,
    owner_tenant: u64,
    owner_context: u64,
});

// ABI 28's transfer (ADR-0054), every word as it is laid out; both sides admit it.
wire_struct!(crate::plugin::repr::PrefixTransferRepr {
    struct_size: usize,
    share: nested,
    offset: u64,
    image_bytes: u64,
});

wire_struct!(crate::plugin::repr::PrefixHoldingRepr {
    struct_size: usize,
    handle_freeable: u64,
    seat_freeable: u64,
});

// ABI 32's greedy record (ADR-0063), every word as it is laid out; the client admits it.
wire_struct!(crate::plugin::repr::GreedyPickRepr {
    token: u32,
    candidates: u32,
    value: u32,
    reserved: u32,
});

// ABI 45's sampling parameters and sampled record, every word as it is laid out; both sides admit
// them.
wire_struct!(crate::plugin::repr::SamplingParamsRepr {
    temperature: f32,
    top_p: f32,
    top_k: u32,
    soft_cap: f32,
    seed: u64,
    position: u64,
});

wire_struct!(crate::plugin::repr::SampledPickRepr {
    token: u32,
    candidates: u32,
    draws: u32,
    reserved: u32,
});

wire_struct!(crate::plugin::repr::SpeculativePickRepr {
    token: u32,
    verdict: u32,
    candidates: u32,
    reserved: u32,
});

/// The bytes one proposal record takes on the wire (ABI 46): its token, count, sixteen ids and
/// sixteen scores, each four bytes.
pub(super) const DRAFT_PROPOSAL_WIRE_BYTES: usize = 136;

impl Wire for crate::plugin::repr::DraftProposalRepr {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u32(self.token);
        encoder.u32(self.count);
        for id in self.ids {
            encoder.u32(id);
        }
        for score in self.scores {
            encoder.u32(score.to_bits());
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let mut record = Self {
            token: decoder.u32()?,
            count: decoder.u32()?,
            ..Self::default()
        };
        for id in &mut record.ids {
            *id = decoder.u32()?;
        }
        for score in &mut record.scores {
            *score = f32::from_bits(decoder.u32()?);
        }
        Ok(record)
    }
}

/// Proposal records of one request, owned; a claim of more records than the frame could hold is
/// refused before anything is allocated for it.
fn decode_proposals(
    decoder: &mut Decoder<'_>,
) -> PluginResult<Vec<crate::plugin::repr::DraftProposalRepr>> {
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, DRAFT_PROPOSAL_WIRE_BYTES)?;
    let mut records = Vec::new();
    try_reserve_exact(&mut records, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        records.push(crate::plugin::repr::DraftProposalRepr::decode(decoder)?);
    }
    Ok(records)
}

// ABI 31's cross region (ADR-0060), every word as it is laid out; the client admits it.
wire_struct!(crate::plugin::repr::CrossRegionRepr {
    struct_size: usize,
    needs_cross: u32,
    bins: u32,
    frames: u32,
    cross_positions: u32,
    bytes: u64,
    flags: u32,
    row_width: u32,
});

// ABI 35's voice description (ADR-0013 amendment of 2026-11-01), every word as it is laid out; the
// client admits it.
wire_struct!(crate::plugin::repr::VoiceInfoRepr {
    struct_size: usize,
    sample_rate: u32,
    id_count: u32,
    max_ids: u32,
    max_frames_per_id: u32,
    hop: u32,
    max_in_flight: u32,
    working_set_bytes: u64,
    noise_scale_default: f32,
    length_scale_default: f32,
    noise_w_default: f32,
    length_scale_min: f32,
    length_scale_max: f32,
    reserved: u32,
});

// ABI 36's ticket state (ADR-0064), every word as it is laid out; the client admits it.
wire_struct!(crate::plugin::repr::StepStateRepr {
    struct_size: usize,
    state: u32,
    code: u32,
});

// ABI 41's seat answers (ADR-0067), every word as it is laid out; the client admits them.
wire_struct!(crate::plugin::repr::SeatAcquireRepr {
    struct_size: usize,
    seat: u32,
    exhausted: u32,
});
// ABI 87's speech model description, every word as it is laid out; the client admits it.
wire_struct!(crate::plugin::repr::SpeechPatchesInfoRepr {
    struct_size: usize,
    out_sample_rate: u32,
    patch_samples: u32,
    patch_frames: u32,
    latent_width: u32,
    reference_sample_rate: u32,
    reference_patch_samples: u32,
    max_patches: u32,
    max_positions: u32,
    max_steps: u32,
    default_steps: u32,
    default_cfg: f32,
    default_min_patches: u32,
    text_vocab: u32,
    audio_start: u32,
    audio_end: u32,
    ref_start: u32,
    ref_end: u32,
    max_prompt_positions: u32,
    stream_state_bytes: u64,
});
// ABI 87's prompt position, flow step and row answer, every word as it is laid out; each side admits them.
wire_struct!(crate::plugin::repr::SpeechPositionRepr {
    kind: u32,
    value: u32,
});
wire_struct!(crate::plugin::repr::SpeechFlowStepRepr {
    t: f32,
    dt: f32,
    guided: u32,
    reserved: u32,
});
wire_struct!(crate::plugin::repr::SpeechStepAnswerRepr {
    samples: u64,
    stop: u32,
    status: u32,
});
// ABI 88's prompt row answer, every word as it is laid out; the client admits it.
wire_struct!(crate::plugin::repr::SpeechPrefillAnswerRepr {
    status: u32,
    reserved: u32,
});
// ABI 43's row answer, every word as it is laid out; the client admits it.
wire_struct!(crate::plugin::repr::SynthesisAnswerRepr {
    written: u64,
    status: u32,
    reserved: u32,
});
// ABI 42's refusal record, every word as it is laid out; the client admits it.
wire_struct!(crate::plugin::repr::RefusalReasonRepr {
    struct_size: usize,
    code: u32,
    detail_len: u32,
    detail: refusal_detail,
});
wire_struct!(crate::plugin::repr::SeatSupplyRepr {
    struct_size: usize,
    free_seats: u64,
    id_bound: u64,
    seat_acquire_bytes: u64,
    reserved: u64,
});

// ABI 49's seat image word, its import answer and its limits, every word as it is laid out; both
// sides admit them.
wire_struct!(crate::plugin::repr::SeatImageRepr {
    struct_size: usize,
    seat: nested,
    start: u64,
    len: u64,
    offset: u64,
    image_bytes: u64,
    flags: u32,
    reserved: u32,
});
wire_struct!(crate::plugin::repr::SeatImageAnswerRepr {
    struct_size: usize,
    positions: u64,
    exhausted: u32,
    reserved: u32,
});
wire_struct!(crate::plugin::repr::SeatImageLimitsRepr {
    struct_size: usize,
    window_bytes: u64,
    max_image_bytes: u64,
    ranged: u32,
    carries_drafter: u32,
    seat_reads_unfenced: u32,
    host_tier_reachable: u32,
    reserved: u64,
});

// ABI 27's snapshot store (ADR-0053), every word as it is laid out; the client admits it.
wire_struct!(crate::plugin::repr::SnapshotStoreRepr {
    struct_size: usize,
    page_bytes: u64,
    pages: u64,
    held: u64,
    grid_positions: u64,
    residence: u32,
    flags: u32,
});

wire_struct!(PlacementLedgerRepr {
    struct_size: usize,
    card_before: u64,
    card_now: u64,
    weights: u64,
    weights_on_card: u64,
    weights_in_host: u64,
    cache: u64,
    cache_on_card: u64,
    cache_in_host: u64,
    working: u64,
    host: u64,
    on_card_total: u64,
    card_says: i64,
    unaccounted: i64,
    consistent: u32,
    reserved: u32,
    live_card: u64,
    live_host: u64,
    parked_card: u64,
    parked_host: u64,
    parked_units: u64,
    quarantined_card: u64,
    quarantined_host: u64,
    quarantined_units: u64,
    kernel_owned_card: u64,
    kernel_owned_host: u64,
    retired_units: u64,
    blocking_queues: u64,
    queue_create_failures: u64,
    unrung_destroy_failures: u64,
    frozen_queues: u64,
    queue_quarantine_kind: u32,
    queue_quarantine_errno: i32,
    freeze_kind: u32,
    freeze_errno: i32,
    freeze_phase: u32,
    freeze_reserved: u32,
});

wire_struct!(BatchedStepRepr {
    struct_size: usize,
    slot: u32,
    token: u32,
    position: u64,
});

// ABI 44's chained greedy step, every word as it is laid out; both sides admit it.
wire_struct!(crate::plugin::repr::ChainedStepRepr {
    struct_size: usize,
    slot: u32,
    token: u32,
    position: u64,
    token_source: u32,
    reserved: u32,
});

/// The wire size of one [`crate::plugin::repr::ChainedStepRepr`]: a length word, four `u32`s and a `u64`.
const CHAINED_STEP_WIRE_BYTES: usize = 8 + 4 + 4 + 8 + 4 + 4;

fn decode_enqueued_chained_steps(
    decoder: &mut Decoder<'_>,
) -> PluginResult<Vec<crate::plugin::repr::ChainedStepRepr>> {
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, CHAINED_STEP_WIRE_BYTES)?;
    let mut steps = Vec::new();
    try_reserve_exact(&mut steps, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        steps.push(crate::plugin::repr::ChainedStepRepr::decode(decoder)?);
    }
    Ok(steps)
}

/// **Whether a `collect_step_greedy` reply of `picks` records fits one frame**, the one rule both
/// sides hold the same number to (ABI 44).
fn chained_picks_reply_fits(picks: usize) -> bool {
    picks
        .checked_mul(GREEDY_PICK_WIRE_BYTES)
        .and_then(|bytes| bytes.checked_add(64))
        .is_some_and(|bytes| bytes <= MAX_FRAME_PAYLOAD)
}

/// The reply of one [`Opcode::CollectStepGreedy`] (ABI 44): the number answered and its records.
#[derive(Debug)]
pub struct ChainedPicksMessage {
    pub written: u64,
    pub picks: Vec<crate::plugin::repr::GreedyPickRepr>,
}

impl Wire for ChainedPicksMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u64(self.written);
        encoder.usize(self.picks.len());
        for pick in &self.picks {
            pick.encode(encoder);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let written = decoder.u64()?;
        let records = decoder.usize()?;
        ensure_count_fits(decoder, records, GREEDY_PICK_WIRE_BYTES)?;
        let mut picks = Vec::new();
        try_reserve_exact(&mut picks, records).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..records {
            picks.push(crate::plugin::repr::GreedyPickRepr::decode(decoder)?);
        }
        Ok(Self { written, picks })
    }
}

/// The two structures `get_seat_capacity` answers, as one reply.
///
/// They cross together because they are read together: the seat's figures and the pool's placement
/// come off the same pool under the same lock, and splitting the reply would let the two halves be
/// taken at different moments in worker hosting while they cannot be in process.
#[derive(Clone, Copy, Debug)]
pub struct SeatCapacityMessage {
    pub capacity: SeatCapacityRepr,
    pub placement: PlacementReportRepr,
}

impl Wire for SeatCapacityMessage {
    fn encode(&self, encoder: &mut Encoder) {
        self.capacity.encode(encoder);
        self.placement.encode(encoder);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        Ok(Self {
            capacity: Wire::decode(decoder)?,
            placement: Wire::decode(decoder)?,
        })
    }
}

/// A parked prefix's positions and its bytes, as one reply.
///
/// This is the one asymmetry between the two hosting modes that the design names: the bytes are
/// copied across the socket here and are not in process. That is a cost difference and not a
/// contract difference — the prefix tiers already treat a host copy as the road a recall takes.
#[derive(Clone, Debug)]
pub struct ParkedPrefixMessage {
    pub positions: u64,
    pub bytes: Vec<u8>,
}

impl Wire for ParkedPrefixMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u64(self.positions);
        encoder.slice_u8(&self.bytes);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        Ok(Self {
            positions: decoder.u64()?,
            bytes: decoder.slice_u8()?,
        })
    }
}

/// A batched decode's row count and its per-step presence bytes, as one reply.
///
/// Only these cross: the rows themselves land in the output allocation and are read back by an
/// ordinary `copy_to_host`.
#[derive(Clone, Debug)]
pub struct BatchedDecodeMessage {
    pub rows: u64,
    pub presence: Vec<u8>,
}

impl Wire for BatchedDecodeMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u64(self.rows);
        encoder.slice_u8(&self.presence);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        Ok(Self {
            rows: decoder.u64()?,
            presence: decoder.slice_u8()?,
        })
    }
}

/// The reply of one [`Opcode::StepRows`]: the rows in submitted order, the presence bytes and the
/// count.
///
/// The rows cross as a payload rather than as a pointer, for the reason the module header gives
/// and for the one ADR-0038 adds: a host address is meaningless in another process, so the word
/// that answers into caller storage in process answers into a frame across one, and the caller
/// copies the frame into its own storage. The answers are identical; the mechanism is not, and
/// only the mechanism differs.
#[derive(Debug)]
pub struct StepRowsMessage {
    pub rows: u64,
    pub presence: Vec<u8>,
    /// One row per step, in submitted order, each one vocabulary wide.
    pub values: Vec<Vec<f32>>,
}

impl Wire for StepRowsMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u64(self.rows);
        encoder.slice_u8(&self.presence);
        encoder.usize(self.values.len());
        for row in &self.values {
            encoder.slice_f32(row);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let rows = decoder.u64()?;
        let presence = decoder.slice_u8()?;
        let count = decoder.usize()?;
        // Eight bytes is the smallest a row can encode to — its own length prefix — so a claim of
        // more rows than the frame could hold is refused before anything is allocated for it.
        if count
            .checked_mul(std::mem::size_of::<usize>())
            .is_none_or(|bytes| bytes > decoder.remaining())
        {
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
        }
        let mut values = Vec::new();
        try_reserve_exact(&mut values, count).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..count {
            values.push(decoder.slice_f32()?);
        }
        Ok(Self {
            rows,
            presence,
            values,
        })
    }
}

/// The request of one [`Opcode::Encode`] after the executable and the seat: every input, owned,
/// and the width each destination is (ADR-0043).
///
/// One type for the worker's two readers — the one that checks a request's shape before anything
/// runs and the one that dispatches it — so the two cannot read different requests out of one
/// frame.
#[derive(Debug, PartialEq, Eq)]
pub struct EncodeRequestMessage {
    /// `(output code, tokens, selection)` per input, in submitted order.
    pub inputs: Vec<(u32, Vec<u32>, Vec<u32>)>,
    /// The width of each destination, in submitted order.
    pub widths: Vec<usize>,
}

impl EncodeRequestMessage {
    /// The borrowed inputs this request spells, or the refusal for an output code this ABI does
    /// not name.
    fn borrowed(&self) -> PluginResult<Vec<EncodeInput<'_>>> {
        let mut inputs = Vec::new();
        try_reserve_exact(&mut inputs, self.inputs.len()).map_err(|_| {
            PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            }
        })?;
        for (output, tokens, select) in &self.inputs {
            let output = match *output {
                crate::plugin::repr::ENCODE_OUTPUT_HIDDEN if select.is_empty() => {
                    EncodeOutput::Hidden
                }
                crate::plugin::repr::ENCODE_OUTPUT_MEAN_HIDDEN if select.is_empty() => {
                    EncodeOutput::MeanHidden
                }
                crate::plugin::repr::ENCODE_OUTPUT_FIRST_HIDDEN if select.is_empty() => {
                    EncodeOutput::FirstHidden
                }
                crate::plugin::repr::ENCODE_OUTPUT_SELECTED_LOGITS => {
                    EncodeOutput::SelectedLogits(select)
                }
                _ => {
                    return Err(PluginRefusal::MalformedBuffer {
                        function: GroupFunction::Encode,
                    });
                }
            };
            inputs.push(EncodeInput { tokens, output });
        }
        Ok(inputs)
    }
}

impl Wire for EncodeRequestMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.usize(self.inputs.len());
        for (output, tokens, select) in &self.inputs {
            encoder.u32(*output);
            encoder.slice_u32(tokens);
            encoder.slice_u32(select);
        }
        encoder.usize(self.widths.len());
        for width in &self.widths {
            encoder.usize(*width);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let count = decoder.usize()?;
        // An input is at least its code and two length prefixes, twenty bytes; a claim of more
        // inputs than the frame could hold is refused before anything is allocated for it.
        ensure_count_fits(decoder, count, 4 + 8 + 8)?;
        if count > crate::plugin::repr::ENCODE_MAX_INPUTS {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Encode,
            });
        }
        let mut inputs = Vec::new();
        try_reserve_exact(&mut inputs, count).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..count {
            let output = decoder.u32()?;
            let tokens = decoder.slice_u32()?;
            let select = decoder.slice_u32()?;
            inputs.push((output, tokens, select));
        }
        let widths_count = decoder.usize()?;
        ensure_count_fits(decoder, widths_count, 8)?;
        let mut widths = Vec::new();
        try_reserve_exact(&mut widths, widths_count).map_err(|_| {
            PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            }
        })?;
        for _ in 0..widths_count {
            widths.push(decoder.usize()?);
        }
        Ok(Self { inputs, widths })
    }
}

/// The reply of one [`Opcode::Encode`]: the count written and every destination's words, in
/// submitted order (ADR-0043). The words cross as a payload, as [`StepRowsMessage`]'s do, and the
/// client copies them into the caller's own storage.
#[derive(Debug)]
pub struct EncodeMessage {
    pub written: u64,
    pub values: Vec<Vec<f32>>,
}

impl Wire for EncodeMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u64(self.written);
        encoder.usize(self.values.len());
        for row in &self.values {
            encoder.slice_f32(row);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let written = decoder.u64()?;
        let count = decoder.usize()?;
        ensure_count_fits(decoder, count, std::mem::size_of::<usize>())?;
        let mut values = Vec::new();
        try_reserve_exact(&mut values, count).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..count {
            values.push(decoder.slice_f32()?);
        }
        Ok(Self { written, values })
    }
}

/// The reply of one [`Opcode::StepSampled`] or [`Opcode::VerifySampled`] (ABI 45): the count
/// answered, the presence bytes (none for `VerifySampled`), the kind-0 entries' rows, the kind-1
/// entries' greedy records and the kind-2 entries' sampled records, each in entry order. They
/// cross as a payload, as [`GreedyRowsMessage`]'s do, and the client copies them into the
/// caller's own storage.
#[derive(Debug)]
pub struct SampledRowsMessage {
    pub answered: u64,
    pub presence: Vec<u8>,
    pub values: Vec<Vec<f32>>,
    pub greedy: Vec<crate::plugin::repr::GreedyPickRepr>,
    pub sampled: Vec<crate::plugin::repr::SampledPickRepr>,
}

impl Wire for SampledRowsMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u64(self.answered);
        encoder.slice_u8(&self.presence);
        encoder.usize(self.values.len());
        for row in &self.values {
            encoder.slice_f32(row);
        }
        encoder.usize(self.greedy.len());
        for pick in &self.greedy {
            pick.encode(encoder);
        }
        encoder.usize(self.sampled.len());
        for pick in &self.sampled {
            pick.encode(encoder);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let past_frame = || PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        };
        let answered = decoder.u64()?;
        let presence = decoder.slice_u8()?;
        let count = decoder.usize()?;
        // A row is at least its own length prefix: a claim of more rows than the frame could hold
        // is refused before anything is allocated for it.
        ensure_count_fits(decoder, count, std::mem::size_of::<usize>())?;
        let mut values = Vec::new();
        try_reserve_exact(&mut values, count).map_err(|_| past_frame())?;
        for _ in 0..count {
            values.push(decoder.slice_f32()?);
        }
        let records = decoder.usize()?;
        ensure_count_fits(decoder, records, GREEDY_PICK_WIRE_BYTES)?;
        let mut greedy = Vec::new();
        try_reserve_exact(&mut greedy, records).map_err(|_| past_frame())?;
        for _ in 0..records {
            greedy.push(crate::plugin::repr::GreedyPickRepr::decode(decoder)?);
        }
        let records = decoder.usize()?;
        ensure_count_fits(decoder, records, SAMPLED_PICK_WIRE_BYTES)?;
        let mut sampled = Vec::new();
        try_reserve_exact(&mut sampled, records).map_err(|_| past_frame())?;
        for _ in 0..records {
            sampled.push(crate::plugin::repr::SampledPickRepr::decode(decoder)?);
        }
        Ok(Self {
            answered,
            presence,
            values,
            greedy,
            sampled,
        })
    }
}

/// The reply of one [`Opcode::VerifySpeculative`] (ABI 46): [`SampledRowsMessage`]'s answers and
/// the speculative records, in record order.
#[derive(Debug)]
pub struct SpeculativeRowsMessage {
    pub rows: SampledRowsMessage,
    pub speculative: Vec<crate::plugin::repr::SpeculativePickRepr>,
}

impl Wire for SpeculativeRowsMessage {
    fn encode(&self, encoder: &mut Encoder) {
        self.rows.encode(encoder);
        encoder.usize(self.speculative.len());
        for pick in &self.speculative {
            pick.encode(encoder);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let rows = SampledRowsMessage::decode(decoder)?;
        let records = decoder.usize()?;
        ensure_count_fits(decoder, records, SAMPLED_PICK_WIRE_BYTES)?;
        let mut speculative = Vec::new();
        try_reserve_exact(&mut speculative, records).map_err(|_| {
            PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            }
        })?;
        for _ in 0..records {
            speculative.push(crate::plugin::repr::SpeculativePickRepr::decode(decoder)?);
        }
        Ok(Self { rows, speculative })
    }
}

/// The reply of one [`Opcode::DraftSampled`] (ABI 46): the records written and the whole
/// destination, of which the client copies only the first `written`, as [`DraftMessage`]'s.
#[derive(Debug)]
pub struct DraftSampledMessage {
    pub written: u64,
    pub proposals: Vec<crate::plugin::repr::DraftProposalRepr>,
}

impl Wire for DraftSampledMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u64(self.written);
        encoder.usize(self.proposals.len());
        for record in &self.proposals {
            record.encode(encoder);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let written = decoder.u64()?;
        let proposals = decode_proposals(decoder)?;
        Ok(Self { written, proposals })
    }
}

/// The sampling parameters of one [`Opcode::StepSampled`] or [`Opcode::VerifySampled`] request
/// (ABI 45), one an entry, owned; a claim of more records than the frame could hold is refused
/// before anything is allocated for it.
fn decode_sampling_params(
    decoder: &mut Decoder<'_>,
) -> PluginResult<Vec<crate::plugin::repr::SamplingParamsRepr>> {
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, SAMPLING_PARAMS_WIRE_BYTES)?;
    let mut params = Vec::new();
    try_reserve_exact(&mut params, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        params.push(crate::plugin::repr::SamplingParamsRepr::decode(decoder)?);
    }
    Ok(params)
}

/// The reply of one [`Opcode::StepGreedy`] or [`Opcode::PrefillGreedy`] (ABI 32): the count
/// answered, the presence bytes (none for `PrefillGreedy`), the unflagged entries' rows and the
/// flagged entries' records, each in entry order. They cross as a payload, as
/// [`StepRowsMessage`]'s rows do, and the client copies them into the caller's own storage.
#[derive(Debug)]
pub struct GreedyRowsMessage {
    pub answered: u64,
    pub presence: Vec<u8>,
    pub values: Vec<Vec<f32>>,
    pub picks: Vec<crate::plugin::repr::GreedyPickRepr>,
}

impl Wire for GreedyRowsMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u64(self.answered);
        encoder.slice_u8(&self.presence);
        encoder.usize(self.values.len());
        for row in &self.values {
            encoder.slice_f32(row);
        }
        encoder.usize(self.picks.len());
        for pick in &self.picks {
            pick.encode(encoder);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let answered = decoder.u64()?;
        let presence = decoder.slice_u8()?;
        let count = decoder.usize()?;
        // A row is at least its own length prefix: a claim of more rows than the frame could hold
        // is refused before anything is allocated for it.
        ensure_count_fits(decoder, count, std::mem::size_of::<usize>())?;
        let mut values = Vec::new();
        try_reserve_exact(&mut values, count).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..count {
            values.push(decoder.slice_f32()?);
        }
        let records = decoder.usize()?;
        ensure_count_fits(decoder, records, GREEDY_PICK_WIRE_BYTES)?;
        let mut picks = Vec::new();
        try_reserve_exact(&mut picks, records).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..records {
            picks.push(crate::plugin::repr::GreedyPickRepr::decode(decoder)?);
        }
        Ok(Self {
            answered,
            presence,
            values,
            picks,
        })
    }
}

/// The runs of one [`Opcode::VerifyRows`] request (ABI 20): `(slot, first_position, tokens)` per
/// run, owned. At most [`crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS`] runs, and a claim of
/// more runs than the frame could hold is refused before anything is allocated for it.
fn decode_verify_runs(
    decoder: &mut Decoder<'_>,
    function: GroupFunction,
) -> PluginResult<Vec<(u32, u64, Vec<u32>)>> {
    let count = decoder.usize()?;
    // A run is at least its slot, its position and a length prefix, twenty bytes.
    ensure_count_fits(decoder, count, 4 + 8 + 8)?;
    if count as u64 > crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    let mut runs = Vec::new();
    try_reserve_exact(&mut runs, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        let slot = decoder.u32()?;
        let first_position = decoder.u64()?;
        let tokens = decoder.slice_u32()?;
        runs.push((slot, first_position, tokens));
    }
    Ok(runs)
}

/// The chunks of one [`Opcode::PrefillRows`] request (ABI 30): `(slot, decides, decode_row,
/// first_position, prompt_end, tokens)` per chunk, owned (`prompt_end` since ABI 48, the decode-row
/// mark since ABI 65: the flags word crosses as [`crate::plugin::repr::PrefillChunkRepr::decides`]
/// does, any other bit and a mark the chunk does not admit refused). At most [`crate::plugin::repr::BATCHED_PREFILL_MAX_CHUNKS`] chunks
/// and [`crate::plugin::repr::BATCHED_PREFILL_MAX_TOKENS`] tokens, and a claim of more chunks than
/// the frame could hold is refused before anything is allocated for it.
type OwnedPrefillChunk = (u32, bool, bool, u64, u64, Vec<u32>);

fn decode_prefill_chunks(
    decoder: &mut Decoder<'_>,
    function: GroupFunction,
) -> PluginResult<Vec<OwnedPrefillChunk>> {
    let count = decoder.usize()?;
    // A chunk is at least its slot, its decision, its position, its prompt's end and a length
    // prefix, 32 bytes.
    ensure_count_fits(decoder, count, 4 + 4 + 8 + 8 + 8)?;
    if count == 0 || count as u64 > crate::plugin::repr::BATCHED_PREFILL_MAX_CHUNKS {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    let mut chunks = Vec::new();
    try_reserve_exact(&mut chunks, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    let mut total = 0_u64;
    for _ in 0..count {
        let slot = decoder.u32()?;
        let flags = decoder.u32()?;
        if flags
            & !(crate::plugin::repr::PREFILL_CHUNK_DECIDES
                | crate::plugin::repr::PREFILL_CHUNK_DECODE_ROW)
            != 0
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let decides = flags & crate::plugin::repr::PREFILL_CHUNK_DECIDES != 0;
        let decode_row = flags & crate::plugin::repr::PREFILL_CHUNK_DECODE_ROW != 0;
        let first_position = decoder.u64()?;
        let prompt_end = decoder.u64()?;
        let tokens = decoder.slice_u32()?;
        if crate::plugin::repr::admit_decode_row(decides, decode_row, tokens.len() as u64).is_none()
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        total = total.saturating_add(tokens.len() as u64);
        if total > crate::plugin::repr::BATCHED_PREFILL_MAX_TOKENS {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        chunks.push((
            slot,
            decides,
            decode_row,
            first_position,
            prompt_end,
            tokens,
        ));
    }
    Ok(chunks)
}

/// The window of one [`Opcode::EncodeFeatures`] request (ABI 31), owned: its fields as
/// [`crate::plugin::repr::FeatureWindowInput`] names them.
struct OwnedFeatureWindow {
    bins: u32,
    frames: u32,
    values: Vec<f32>,
    flags: u32,
    grid_width: u16,
    grid_height: u16,
}

impl OwnedFeatureWindow {
    /// The window, borrowing these values; the adapter admits it before the backend sees it.
    fn input(&self) -> crate::plugin::repr::FeatureWindowInput<'_> {
        crate::plugin::repr::FeatureWindowInput {
            bins: self.bins,
            frames: self.frames,
            values: &self.values,
            flags: self.flags,
            grid_width: self.grid_width,
            grid_height: self.grid_height,
        }
    }
}

/// Writes one window in the order [`decode_feature_window`] reads it: the shape, the values, then
/// the ABI 37 words that stand where `reserved` stood (`flags`, `grid_width`, `grid_height`).
fn encode_feature_window(
    encoder: &mut Encoder,
    window: &crate::plugin::repr::FeatureWindowInput<'_>,
) {
    encoder.u32(window.bins);
    encoder.u32(window.frames);
    encoder.slice_f32(window.values);
    encoder.u32(window.flags);
    encoder.u32(u32::from(window.grid_width));
    encoder.u32(u32::from(window.grid_height));
}

/// The window of one [`Opcode::EncodeFeatures`] request (ABI 31; image patches since ABI 37). The
/// claimed value count is bounded by [`crate::plugin::repr::FEATURE_WINDOW_ANY_MAX_VALUES`] and by
/// the frame before anything is allocated for it; a grid word past `u16` is malformed. The window's
/// own rules are the adapter's admission, the same on both sides.
fn decode_feature_window(decoder: &mut Decoder<'_>) -> PluginResult<OwnedFeatureWindow> {
    let malformed = || PluginRefusal::MalformedBuffer {
        function: GroupFunction::EncodeFeatures,
    };
    let bins = decoder.u32()?;
    let frames = decoder.u32()?;
    let count = decoder.usize()?;
    if count > crate::plugin::repr::FEATURE_WINDOW_ANY_MAX_VALUES {
        return Err(malformed());
    }
    ensure_count_fits(decoder, count, 4)?;
    let mut values = Vec::new();
    try_reserve_exact(&mut values, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        values.push(f32::from_bits(decoder.u32()?));
    }
    let flags = decoder.u32()?;
    let grid_width = u16::try_from(decoder.u32()?).map_err(|_| malformed())?;
    let grid_height = u16::try_from(decoder.u32()?).map_err(|_| malformed())?;
    Ok(OwnedFeatureWindow {
        bins,
        frames,
        values,
        flags,
        grid_width,
        grid_height,
    })
}

/// The steps of one [`Opcode::EnqueueStepRows`] (ABI 36), owned and bounded by the frame before
/// anything is allocated.
fn decode_enqueued_steps(decoder: &mut Decoder<'_>) -> PluginResult<Vec<BatchedStepRepr>> {
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, 24)?;
    let mut steps = Vec::new();
    try_reserve_exact(&mut steps, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        steps.push(BatchedStepRepr::decode(decoder)?);
    }
    Ok(steps)
}

/// **The shape of one [`Opcode::CollectStep`] request, held to the same rule on both sides**
/// (ABI 36): a step ticket's destinations (`rows` rows of `width` words and one presence byte each,
/// the reply fitting a frame) or an encode ticket's (none of the three).
fn check_collect_shape(rows: usize, presence: usize, width: usize) -> PluginResult<()> {
    let function = GroupFunction::CollectStep;
    let sound = if rows == 0 {
        presence == 0 && width == 0
    } else {
        presence == rows && width != 0 && step_rows_reply_fits(rows, width)
    };
    if sound {
        Ok(())
    } else {
        Err(PluginRefusal::MalformedBuffer { function })
    }
}

/// The request of one [`Opcode::Synthesize`] (ABI 35), owned: the ids, the three scales and the seed.
fn decode_synthesis_request(
    decoder: &mut Decoder<'_>,
) -> PluginResult<(Vec<u32>, f32, f32, f32, u64)> {
    let ids = decoder.slice_u32()?;
    if ids.len() > crate::plugin::repr::SYNTHESIS_MAX_IDS as usize {
        return Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::Synthesize,
        });
    }
    let noise_scale = f32::from_bits(decoder.u32()?);
    let length_scale = f32::from_bits(decoder.u32()?);
    let noise_w = f32::from_bits(decoder.u32()?);
    let seed = decoder.u64()?;
    Ok((ids, noise_scale, length_scale, noise_w, seed))
}

/// The rows of one [`Opcode::SynthesizeRows`] request (ABI 43), owned: each row's ids, three scales, seed and the length of the destination it asks for. A claim of more rows than
/// [`crate::plugin::repr::SYNTHESIS_ROWS_MAX`], or than the frame could hold, is refused before anything is allocated for it.
type SynthesisRowRequest = (Vec<u32>, f32, f32, f32, u64, usize);

fn decode_synthesis_rows(decoder: &mut Decoder<'_>) -> PluginResult<Vec<SynthesisRowRequest>> {
    let count = decoder.usize()?;
    // A row is at least its ids' length prefix, three scales, a seed and a capacity: 8 + 12 + 8 + 8 bytes.
    ensure_count_fits(decoder, count, 8 + 12 + 8 + 8)?;
    if count == 0 || count > crate::plugin::repr::SYNTHESIS_ROWS_MAX {
        return Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::SynthesizeRows,
        });
    }
    let mut rows = Vec::new();
    try_reserve_exact(&mut rows, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        let (ids, noise_scale, length_scale, noise_w, seed) = decode_synthesis_request(decoder)?;
        let capacity = decoder.usize()?;
        rows.push((ids, noise_scale, length_scale, noise_w, seed, capacity));
    }
    Ok(rows)
}

/// **Whether a `synthesize_rows` reply could be encoded into one frame** (ABI 43), asked before the request is sent and again before the worker allocates anything (ADR-0012), as
/// [`verify_rows_reply_fits`] is for rows of one width: every row's answer, its length prefix and the samples its destination could hold. One function so the two sides cannot drift.
pub(super) fn synthesis_rows_reply_fits(capacities: &[usize]) -> bool {
    capacities
        .iter()
        .try_fold(ENCODE_REPLY_OVERHEAD, |total, capacity| {
            capacity
                .checked_mul(std::mem::size_of::<f32>())
                .and_then(|bytes| bytes.checked_add(ENCODE_REPLY_PER_OUTPUT + 16))
                .and_then(|bytes| total.checked_add(bytes))
        })
        .is_some_and(|bytes| bytes <= MAX_FRAME_PAYLOAD)
}

/// The reply of one [`Opcode::SynthesizeRows`] (ABI 43): every row's answer and, in row order, the samples the row wrote.
#[derive(Debug)]
pub struct SynthesisRowsMessage {
    pub answers: Vec<crate::plugin::repr::SynthesisAnswerRepr>,
    pub values: Vec<Vec<f32>>,
}

impl Wire for SynthesisRowsMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.usize(self.answers.len());
        for answer in &self.answers {
            answer.encode(encoder);
        }
        encoder.usize(self.values.len());
        for row in &self.values {
            encoder.slice_f32(row);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let count = decoder.usize()?;
        ensure_count_fits(decoder, count, 16)?;
        if count > crate::plugin::repr::SYNTHESIS_ROWS_MAX {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SynthesizeRows,
            });
        }
        let mut answers = Vec::new();
        try_reserve_exact(&mut answers, count).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..count {
            answers.push(crate::plugin::repr::SynthesisAnswerRepr::decode(decoder)?);
        }
        let rows = decoder.usize()?;
        ensure_count_fits(decoder, rows, std::mem::size_of::<usize>())?;
        if rows != count {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SynthesizeRows,
            });
        }
        let mut values = Vec::new();
        try_reserve_exact(&mut values, rows).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..rows {
            values.push(decoder.slice_f32()?);
        }
        Ok(Self { answers, values })
    }
}

/// Bytes one [`crate::plugin::repr::SpeechPositionRepr`] takes on the wire.
const SPEECH_POSITION_BYTES: usize = 8;
/// Bytes one [`crate::plugin::repr::SpeechFlowStepRepr`] takes on the wire.
const SPEECH_FLOW_STEP_BYTES: usize = 16;
/// The least bytes one speech row takes on the wire: its slot, patch, noise length prefix and capacity.
const SPEECH_ROW_LEAST_BYTES: usize = 4 + 4 + 8 + 8;
/// The least bytes one prompt row takes on the wire: its slot, three length prefixes, `cfg`, `min_patches` and
/// `max_patches`.
const SPEECH_PREFILL_ROW_LEAST_BYTES: usize = 4 + 8 + 8 + 8 + 12;

/// **The bytes a request frame of these parts takes**, or `None` past the frame (ABI 87): the client asks it before it
/// encodes anything, so a call whose frame could not fit is the word's own refusal and never a frame the worker is sent.
fn speech_frame_fits(parts: &[usize]) -> bool {
    parts
        .iter()
        .try_fold(4_usize, |sum, part| sum.checked_add(*part))
        .is_some_and(|frame| frame <= MAX_FRAME_PAYLOAD)
}

/// One prompt row's prompt of an [`Opcode::PrefillSpeech`] request (ABI 87), owned. Counts past the model-independent bounds, or
/// past what the frame could hold, are refused before anything is allocated for them.
fn decode_speech_prefill(
    decoder: &mut Decoder<'_>,
) -> PluginResult<crate::plugin::repr::SpeechPrefill> {
    let function = GroupFunction::PrefillSpeech;
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, SPEECH_POSITION_BYTES)?;
    if count > crate::plugin::repr::SPEECH_MAX_POSITIONS as usize {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    let mut positions = Vec::new();
    try_reserve_exact(&mut positions, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        positions.push(crate::plugin::repr::SpeechPositionRepr::decode(decoder)?);
    }
    let latents = decoder.slice_f32()?;
    let steps = decoder.usize()?;
    ensure_count_fits(decoder, steps, SPEECH_FLOW_STEP_BYTES)?;
    if steps > crate::plugin::repr::SPEECH_MAX_FLOW_STEPS as usize {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    let mut flow = Vec::new();
    try_reserve_exact(&mut flow, steps).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..steps {
        flow.push(crate::plugin::repr::SpeechFlowStepRepr::decode(decoder)?);
    }
    let cfg = f32::from_bits(decoder.u32()?);
    let min_patches = decoder.u32()?;
    let max_patches = decoder.u32()?;
    Ok(crate::plugin::repr::SpeechPrefill {
        positions,
        latents,
        flow,
        cfg,
        min_patches,
        max_patches,
    })
}

/// The rows of one [`Opcode::PrefillSpeech`] request (ABI 88), owned. A claim of no row, of more than
/// [`crate::plugin::repr::SPEECH_STEP_MAX_ROWS`], or of more than the frame could hold, is refused before anything is
/// allocated for it.
fn decode_speech_prefill_rows(
    decoder: &mut Decoder<'_>,
) -> PluginResult<Vec<crate::plugin::repr::SpeechPrefillRow>> {
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, SPEECH_PREFILL_ROW_LEAST_BYTES)?;
    if count == 0 || count > crate::plugin::repr::SPEECH_STEP_MAX_ROWS {
        return Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::PrefillSpeech,
        });
    }
    let mut rows = Vec::new();
    try_reserve_exact(&mut rows, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        let slot = decoder.u32()?;
        let prompt = decode_speech_prefill(decoder)?;
        rows.push(crate::plugin::repr::SpeechPrefillRow { slot, prompt });
    }
    Ok(rows)
}

/// The reply of one [`Opcode::PrefillSpeech`] (ABI 88): every row's answer.
#[derive(Debug)]
pub struct SpeechPrefillMessage {
    pub answers: Vec<crate::plugin::repr::SpeechPrefillAnswerRepr>,
}

impl Wire for SpeechPrefillMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.usize(self.answers.len());
        for answer in &self.answers {
            answer.encode(encoder);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let count = decoder.usize()?;
        ensure_count_fits(decoder, count, 8)?;
        if count > crate::plugin::repr::SPEECH_STEP_MAX_ROWS {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::PrefillSpeech,
            });
        }
        let mut answers = Vec::new();
        try_reserve_exact(&mut answers, count).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..count {
            answers.push(crate::plugin::repr::SpeechPrefillAnswerRepr::decode(
                decoder,
            )?);
        }
        Ok(Self { answers })
    }
}

/// The rows of one [`Opcode::StepSpeechRows`] request (ABI 87), owned, each with the capacity of the destination it
/// asks for. A claim of no row, of more than [`crate::plugin::repr::SPEECH_STEP_MAX_ROWS`], or of more than the frame
/// could hold, is refused before anything is allocated for it.
fn decode_speech_rows(
    decoder: &mut Decoder<'_>,
) -> PluginResult<Vec<(crate::plugin::repr::SpeechStepRow, usize)>> {
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, SPEECH_ROW_LEAST_BYTES)?;
    if count == 0 || count > crate::plugin::repr::SPEECH_STEP_MAX_ROWS {
        return Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::StepSpeechRows,
        });
    }
    let mut rows = Vec::new();
    try_reserve_exact(&mut rows, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        let slot = decoder.u32()?;
        let patch = decoder.u32()?;
        let noise = decoder.slice_f32()?;
        let capacity = decoder.usize()?;
        rows.push((
            crate::plugin::repr::SpeechStepRow { slot, patch, noise },
            capacity,
        ));
    }
    Ok(rows)
}

/// The reply of one [`Opcode::StepSpeechRows`] (ABI 87): every row's answer and, in row order, the samples the row
/// wrote. Bounded as [`SynthesisRowsMessage`] is, by [`synthesis_rows_reply_fits`]: a row's answer is 16 bytes too.
#[derive(Debug)]
pub struct SpeechRowsMessage {
    pub answers: Vec<crate::plugin::repr::SpeechStepAnswerRepr>,
    pub values: Vec<Vec<f32>>,
}

impl Wire for SpeechRowsMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.usize(self.answers.len());
        for answer in &self.answers {
            answer.encode(encoder);
        }
        encoder.usize(self.values.len());
        for row in &self.values {
            encoder.slice_f32(row);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let function = GroupFunction::StepSpeechRows;
        let count = decoder.usize()?;
        ensure_count_fits(decoder, count, 16)?;
        if count > crate::plugin::repr::SPEECH_STEP_MAX_ROWS {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut answers = Vec::new();
        try_reserve_exact(&mut answers, count).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..count {
            answers.push(crate::plugin::repr::SpeechStepAnswerRepr::decode(decoder)?);
        }
        let rows = decoder.usize()?;
        ensure_count_fits(decoder, rows, std::mem::size_of::<usize>())?;
        if rows != count {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut values = Vec::new();
        try_reserve_exact(&mut values, rows).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..rows {
            values.push(decoder.slice_f32()?);
        }
        Ok(Self { answers, values })
    }
}

/// The commits of one [`Opcode::CommitVerified`] request (ABI 20), bounded as the runs are.
fn decode_commits(
    decoder: &mut Decoder<'_>,
) -> PluginResult<Vec<crate::plugin::repr::CommitVerifiedRepr>> {
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, 4 + 8)?;
    if count as u64 > crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS {
        return Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::CommitVerified,
        });
    }
    let mut commits = Vec::new();
    try_reserve_exact(&mut commits, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        let slot = decoder.u32()?;
        let kept = decoder.u64()?;
        commits.push(crate::plugin::repr::CommitVerifiedRepr::new(slot, kept));
    }
    Ok(commits)
}

/// The stages of one [`Opcode::SpanModel`] request (ABI 21): a device handle and a layer end each,
/// at most [`crate::plugin::repr::DEVICE_SPAN_MAX_STAGES`], and a claim of more stages than the
/// frame could hold is refused before anything is allocated for it. The list's own rules are
/// [`crate::plugin::repr::admit_device_span`]'s, asked by the adapter the worker calls.
/// **A routing profile's counts as they cross** (ABI 47 `plan_unit_tiers`): a count, then that
/// many 32-bit words, refused past [`crate::plugin::repr::UNIT_PROFILE_MAX_COUNTS`] or the frame
/// before anything is allocated on the strength of its claim.
pub(super) fn decode_unit_profile(decoder: &mut Decoder<'_>) -> PluginResult<Vec<u32>> {
    let count = decoder.usize()?;
    if count > crate::plugin::repr::UNIT_PROFILE_MAX_COUNTS {
        return Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::PlanUnitTiers,
        });
    }
    ensure_count_fits(decoder, count, std::mem::size_of::<u32>())?;
    let mut counts = Vec::new();
    try_reserve_exact(&mut counts, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        counts.push(decoder.u32()?);
    }
    Ok(counts)
}

/// **An artifact a working-set word carries on the wire** (ABI 57's manifest, ABI 58's resident metadata): its content
/// address and its bytes, an empty slice (beside the zero address) for none.
fn encode_working_set_artifact(encoder: &mut Encoder, artifact: Option<(&[u8], ContentHashRepr)>) {
    let (bytes, hash) = artifact.unwrap_or((&[], ContentHashRepr::ZERO));
    hash.encode(encoder);
    encoder.slice_u8(bytes);
}

/// The most bytes the manifest a working-set word carries may be: the manifest's 64 MiB.
const WORKING_SET_MANIFEST_BYTES: usize = 64 * 1024 * 1024;

/// **A bound of every field of a working-set or placement word beside its artifacts**: the handle, the shape, the two
/// content addresses and length words, the placement question, at most [`crate::plugin::repr::PRECISION_PLAN_MAX_ROLES`]
/// precision rows and the counts and seats; a stage list is added by its own length.
const WORKING_SET_WORD_FIELDS: usize = 64 * 1024;

/// The wire bytes of one stage of [`Opcode::PlanStageWorkingSet`] counted against the frame (its device handle and its
/// layer end, with room).
const WORKING_SET_STAGE_BYTES: usize = 16;

/// **Refuses, at admission, a working-set or placement word (groups 19 and 25, ABI 57, 58 and 83) whose manifest and
/// resident metadata would pass one frame** ([`MAX_FRAME_PAYLOAD`]): each is admitted alone (64 MiB and 4 MiB), so
/// together they can pass it, and the frame would be refused only as it is written, a protocol defect that retires the
/// worker. Refused here as [`PluginRefusal::MalformedBuffer`], before anything is encoded or sent, with no effect.
fn admit_working_set_frame(
    function: GroupFunction,
    artifacts: [usize; 2],
    stages: usize,
) -> PluginResult<()> {
    let bytes = artifacts[0]
        .checked_add(artifacts[1])
        .and_then(|bytes| bytes.checked_add(WORKING_SET_WORD_FIELDS))
        .and_then(|bytes| {
            stages
                .checked_mul(WORKING_SET_STAGE_BYTES)
                .and_then(|stages| bytes.checked_add(stages))
        });
    if bytes.is_some_and(|bytes| bytes <= MAX_FRAME_PAYLOAD) {
        Ok(())
    } else {
        Err(PluginRefusal::MalformedBuffer { function })
    }
}

/// An artifact's bytes on the wire, zero for none.
fn artifact_len(artifact: Option<(&[u8], ContentHashRepr)>) -> usize {
    artifact.map_or(0, |(bytes, _)| bytes.len())
}

/// [`encode_working_set_artifact`]'s reading, at most `bound` bytes: `None` for an empty slice. The worker's adapter
/// admits a present one again.
fn decode_working_set_artifact<'a>(
    decoder: &mut Decoder<'a>,
    bound: usize,
) -> PluginResult<Option<(&'a [u8], ContentHashRepr)>> {
    let hash = ContentHashRepr::decode(decoder)?;
    let bytes = decoder.borrowed_slice_u8(bound)?;
    Ok((!bytes.is_empty()).then_some((bytes, hash)))
}

/// The manifest (at most 64 MiB) and the resident metadata (at most the codec's 4 MiB) a working-set word carries, in
/// that order (ABI 57 and 58).
type WorkingSetArtifacts<'a> = (
    Option<(&'a [u8], ContentHashRepr)>,
    Option<(&'a [u8], ContentHashRepr)>,
);

/// Reads [`WorkingSetArtifacts`] off a working-set request.
fn decode_working_set_artifacts<'a>(
    decoder: &mut Decoder<'a>,
) -> PluginResult<WorkingSetArtifacts<'a>> {
    let manifest = decode_working_set_artifact(decoder, WORKING_SET_MANIFEST_BYTES)?;
    let metadata =
        decode_working_set_artifact(decoder, crate::plugin::hosting::WORKING_SET_METADATA_BYTES)?;
    Ok((manifest, metadata))
}

pub(super) fn decode_stages(
    decoder: &mut Decoder<'_>,
) -> PluginResult<Vec<crate::plugin::repr::DeviceStageRepr>> {
    let count = decoder.usize()?;
    // A stage is its device handle's two words and its layer end, twenty bytes.
    ensure_count_fits(decoder, count, 16 + 4)?;
    if count > crate::plugin::repr::DEVICE_SPAN_MAX_STAGES {
        return Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::SpanModel,
        });
    }
    let mut stages = Vec::new();
    try_reserve_exact(&mut stages, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        let device = DeviceHandle::decode(decoder)?;
        let layer_end = decoder.u32()?;
        stages.push(crate::plugin::repr::DeviceStageRepr::new(device, layer_end));
    }
    Ok(stages)
}

/// One plan role as it crosses (ABI 22): the four words and the parameters, 48 bytes. The size word
/// is this side's own, rebuilt on decode; both sides admit what they hold.
impl Wire for PrecisionRoleRepr {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u32(self.role);
        encoder.u32(self.requirement);
        encoder.u32(self.encoding);
        encoder.u32(self.reason);
        for value in self.parameters {
            encoder.u64(value);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let role = decoder.u32()?;
        let requirement = decoder.u32()?;
        let encoding = decoder.u32()?;
        let reason = decoder.u32()?;
        let mut parameters = [0_u64; 4];
        for value in &mut parameters {
            *value = decoder.u64()?;
        }
        Ok(Self {
            struct_size: std::mem::size_of::<Self>(),
            role,
            requirement,
            encoding,
            reason,
            parameters,
        })
    }
}

/// One capability row as it crosses (ABI 22), 96 bytes; the size word is rebuilt on decode.
impl Wire for PrecisionCapabilityRepr {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u32(self.role);
        encoder.u32(self.flags);
        encoder.u64(self.fixed_encodings);
        for word in self.registry_encodings {
            encoder.u64(word);
        }
        encoder.u64(self.parameter_min);
        encoder.u64(self.parameter_max);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let role = decoder.u32()?;
        let flags = decoder.u32()?;
        let fixed_encodings = decoder.u64()?;
        let mut registry_encodings =
            [0_u64; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS];
        for word in &mut registry_encodings {
            *word = decoder.u64()?;
        }
        Ok(Self {
            struct_size: std::mem::size_of::<Self>(),
            role,
            flags,
            fixed_encodings,
            registry_encodings,
            parameter_min: decoder.u64()?,
            parameter_max: decoder.u64()?,
        })
    }
}

/// The encoded width of one plan role and one capability row, which bounds a list's count against
/// the frame before anything is allocated.
pub(super) const PRECISION_ROLE_WIRE_BYTES: usize = 48;
const PRECISION_ROW_WIRE_BYTES: usize = 96;

/// **A bounded list of plan roles or capability rows (ABI 22)**: the count, then the items. A
/// count past [`PRECISION_PLAN_MAX_ROLES`], or one the frame could not hold, is refused before the
/// list is allocated.
pub(super) fn encode_precision_list<T: Wire>(encoder: &mut Encoder, items: &[T]) {
    encoder.usize(items.len());
    for item in items {
        item.encode(encoder);
    }
}

pub(super) fn decode_precision_list<T: Wire>(
    decoder: &mut Decoder<'_>,
    item_bytes: usize,
    function: GroupFunction,
) -> PluginResult<Vec<T>> {
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, item_bytes)?;
    if count > PRECISION_PLAN_MAX_ROLES {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    let mut items = Vec::new();
    try_reserve_exact(&mut items, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        items.push(T::decode(decoder)?);
    }
    Ok(items)
}

/// A list of plan roles on the wire, as one reply value.
struct PrecisionRolesMessage(Vec<PrecisionRoleRepr>);

impl Wire for PrecisionRolesMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encode_precision_list(encoder, &self.0);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        decode_precision_list(
            decoder,
            PRECISION_ROLE_WIRE_BYTES,
            GroupFunction::GetPrecisionPlan,
        )
        .map(Self)
    }
}

/// **A `set_precision_plan` answer on the wire** (ABI 69): the answered roles, then the arena a seat takes under the plan
/// (a graph load's, zero for any other).
struct PrecisionPlanAnswerMessage(Vec<PrecisionRoleRepr>, u64);

impl Wire for PrecisionPlanAnswerMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encode_precision_list(encoder, &self.0);
        encoder.u64(self.1);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let roles = decode_precision_list(
            decoder,
            PRECISION_ROLE_WIRE_BYTES,
            GroupFunction::SetPrecisionPlan,
        )?;
        Ok(Self(roles, decoder.u64()?))
    }
}

/// **Each stage's working set on the wire** (ABI 56), as one reply value: a count, bounded by
/// [`crate::plugin::repr::DEVICE_SPAN_MAX_STAGES`] before anything is allocated, then the working sets.
struct StageWorkingSets(Vec<WorkingSetRepr>);

impl Wire for StageWorkingSets {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.usize(self.0.len());
        for answer in &self.0 {
            answer.encode(encoder);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let count = decoder.usize()?;
        if count > crate::plugin::repr::DEVICE_SPAN_MAX_STAGES {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::PlanStageWorkingSet,
            });
        }
        let mut answers = Vec::new();
        try_reserve_exact(&mut answers, count).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..count {
            answers.push(WorkingSetRepr::decode(decoder)?);
        }
        Ok(Self(answers))
    }
}

/// A list of capability rows on the wire, as one reply value.
struct PrecisionRowsMessage(Vec<PrecisionCapabilityRepr>);

impl Wire for PrecisionRowsMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encode_precision_list(encoder, &self.0);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        decode_precision_list(
            decoder,
            PRECISION_ROW_WIRE_BYTES,
            GroupFunction::GetPrecisionCapabilities,
        )
        .map(Self)
    }
}

// ABI 23's representations, every word as it is laid out; both sides admit what they hold.
wire_struct!(crate::plugin::repr::TensorRankRepr {
    struct_size: usize,
    device: nested,
    pool_bytes: u64,
});

wire_struct!(crate::plugin::repr::TensorPlacementQueryRepr {
    struct_size: usize,
    ranks: u32,
    key_encoding: u32,
    value_encoding: u32,
    reserved: u32,
    seats: u64,
    positions: u64,
    chunk_tokens: u64,
});

wire_struct!(crate::plugin::repr::TensorPlacementRepr {
    struct_size: usize,
    rank: u32,
    layout: u32,
    whole_reason: u32,
    cached_key_heads: u32,
    key_groups: u32,
    slices: u32,
    cache_bytes_per_block: u64,
    weight_bytes: u64,
    exchange_bytes: u64,
    working_allocations: u64,
    working_bytes: u64,
    working_budgeted: u64,
});

wire_struct!(crate::plugin::repr::TensorLinkRepr {
    struct_size: usize,
    rank_a: u32,
    rank_b: u32,
    road: u32,
    measured: u32,
    latency_ns: u64,
    bytes_per_second: u64,
});

// ABI 24's composition, every word as it is laid out; both sides admit it.
wire_struct!(crate::plugin::repr::TensorCompositionRepr {
    struct_size: usize,
    ranks: u32,
    layout: u32,
    key_groups: u32,
    slices: u32,
    sum_rule: u32,
    canonical_depth: u32,
    step_exchange: u32,
    verify_exchange: u32,
    chunk_exchange: u32,
    exchange_encoding: u32,
    exchange_block: u32,
    reserved: u32,
});

// ABI 25's member, every word as it is laid out, fixed-size; both sides admit it with its list.
wire_struct!(crate::plugin::repr::TensorMemberRepr {
    struct_size: usize,
    ranks: u32,
    first_rank: u32,
    link: u32,
    reserved: u32,
    join_timeout_ms: u64,
    link_key: bytes32,
    relay_path: relay_path,
    reserved_tail: u32,
});

/// The encoded widths of one rank, one rank's placement and one link (ABI 23), which bound a list's
/// count against the frame before anything is allocated.
const TENSOR_RANK_WIRE_BYTES: usize = 32;
const TENSOR_PLACEMENT_WIRE_BYTES: usize = 80;
const TENSOR_LINK_WIRE_BYTES: usize = 40;

/// **A bounded list of ABI 23 items**: the count, then the items. A count past `limit`, or one the
/// frame could not hold, is refused before the list is allocated.
fn encode_tensor_list<T: Wire>(encoder: &mut Encoder, items: &[T]) {
    encoder.usize(items.len());
    for item in items {
        item.encode(encoder);
    }
}

fn decode_tensor_list<T: Wire>(
    decoder: &mut Decoder<'_>,
    item_bytes: usize,
    limit: usize,
    function: GroupFunction,
) -> PluginResult<Vec<T>> {
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, item_bytes)?;
    if count > limit {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    let mut items = Vec::new();
    try_reserve_exact(&mut items, count).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..count {
        items.push(T::decode(decoder)?);
    }
    Ok(items)
}

/// The ranks of one [`Opcode::SpanTensor`] request (ABI 23), at most
/// [`crate::plugin::repr::TENSOR_SPAN_MAX_RANKS`]. The list's own rules are
/// [`crate::plugin::repr::admit_tensor_span`]'s, asked by the adapter the worker calls.
pub(super) fn decode_tensor_ranks(
    decoder: &mut Decoder<'_>,
) -> PluginResult<Vec<crate::plugin::repr::TensorRankRepr>> {
    decode_tensor_list(
        decoder,
        TENSOR_RANK_WIRE_BYTES,
        crate::plugin::repr::TENSOR_SPAN_MAX_RANKS,
        GroupFunction::SpanTensor,
    )
}

/// The listed ranks of one [`Opcode::JoinTensorGroup`] request (ABI 25), at most
/// [`crate::plugin::repr::TENSOR_SPAN_MAX_RANKS`] and refused before the list is allocated. The
/// list's own rules, with the member's, are [`crate::plugin::repr::admit_tensor_member`]'s, asked
/// by the adapter the worker calls.
pub(super) fn decode_member_ranks(
    decoder: &mut Decoder<'_>,
) -> PluginResult<Vec<crate::plugin::repr::TensorRankRepr>> {
    decode_tensor_list(
        decoder,
        TENSOR_RANK_WIRE_BYTES,
        crate::plugin::repr::TENSOR_SPAN_MAX_RANKS,
        GroupFunction::JoinTensorGroup,
    )
}

/// A group's rank answers on the wire, as one reply value.
struct TensorPlacementMessage(Vec<crate::plugin::repr::TensorPlacementRepr>);

impl Wire for TensorPlacementMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encode_tensor_list(encoder, &self.0);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        decode_tensor_list(
            decoder,
            TENSOR_PLACEMENT_WIRE_BYTES,
            crate::plugin::repr::TENSOR_SPAN_MAX_RANKS,
            GroupFunction::GetTensorPlacement,
        )
        .map(Self)
    }
}

/// A group's links on the wire, as one reply value.
struct TensorLinksMessage(Vec<crate::plugin::repr::TensorLinkRepr>);

impl Wire for TensorLinksMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encode_tensor_list(encoder, &self.0);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        decode_tensor_list(
            decoder,
            TENSOR_LINK_WIRE_BYTES,
            crate::plugin::repr::TENSOR_LINKS_MAX,
            GroupFunction::GetTensorLinks,
        )
        .map(Self)
    }
}

/// The reply of one [`Opcode::Draft`] (ABI 20): the count written and the worker's whole
/// destination, of which the client copies only the first `written` tokens — the in-process arm
/// leaves the rest of the caller's storage as it was, and so does this one.
#[derive(Debug)]
pub struct DraftMessage {
    pub written: u64,
    pub tokens: Vec<u32>,
}

impl Wire for DraftMessage {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u64(self.written);
        encoder.slice_u32(&self.tokens);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let written = decoder.u64()?;
        let tokens = decoder.slice_u32()?;
        Ok(Self { written, tokens })
    }
}

impl Wire for ExecuteResultRepr {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.usize(self.struct_size);
        self.event.encode(encoder);
        encoder.u64(self.observed_submission_intent);
        self.observed_precondition_digest.encode(encoder);
        self.observed_security.encode(encoder);
        encoder.u64(self.output_bytes_written);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        Ok(Self {
            struct_size: decoder.usize()?,
            event: Wire::decode(decoder)?,
            observed_submission_intent: decoder.u64()?,
            observed_precondition_digest: Wire::decode(decoder)?,
            observed_security: Wire::decode(decoder)?,
            output_bytes_written: decoder.u64()?,
        })
    }
}

/// A submit identity, with its lease slice carried as a list rather than as a pointer.
///
/// The slice descriptor in `BackendSubmitIdentity` is an address in the sender's process. What
/// crosses is the leases themselves, and the receiver rebuilds a descriptor over its own copy —
/// which is why this type exists rather than a `Wire` impl on the identity.
#[derive(Clone, Debug)]
pub struct SubmitIdentityMessage<'a> {
    pub struct_size: usize,
    pub submission_intent: u64,
    pub snapshot_hash: ContentHashRepr,
    pub attempt: OperationAttemptKeyRepr,
    pub state_read_leases: Cow<'a, [u64]>,
    pub security: SecurityEnvelope,
}

impl<'a> SubmitIdentityMessage<'a> {
    /// Reads an identity and the leases it points at into a message.
    #[must_use]
    pub fn of(identity: &BackendSubmitIdentity, leases: &'a [u64]) -> Self {
        Self {
            struct_size: identity.struct_size,
            submission_intent: identity.submission_intent,
            snapshot_hash: identity.snapshot_hash,
            attempt: identity.attempt,
            state_read_leases: Cow::Borrowed(leases),
            security: identity.security,
        }
    }

    /// Rebuilds the identity over the receiver's own copy of the leases.
    #[must_use]
    pub fn identity(&self) -> BackendSubmitIdentity {
        BackendSubmitIdentity {
            struct_size: self.struct_size,
            submission_intent: self.submission_intent,
            snapshot_hash: self.snapshot_hash,
            attempt: self.attempt,
            state_read_lease_ids: SliceRepr::of(&self.state_read_leases),
            security: self.security,
        }
    }
}

impl Wire for SubmitIdentityMessage<'_> {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.usize(self.struct_size);
        encoder.u64(self.submission_intent);
        self.snapshot_hash.encode(encoder);
        self.attempt.encode(encoder);
        encoder.slice_u64(&self.state_read_leases);
        self.security.encode(encoder);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        Ok(Self {
            struct_size: decoder.usize()?,
            submission_intent: decoder.u64()?,
            snapshot_hash: Wire::decode(decoder)?,
            attempt: Wire::decode(decoder)?,
            state_read_leases: Cow::Owned(decoder.slice_u64()?),
            security: Wire::decode(decoder)?,
        })
    }
}

/// An execute, with both of its slices carried as lists.
#[derive(Clone, Debug)]
pub struct ExecuteMessage<'a> {
    pub struct_size: usize,
    pub identity: SubmitIdentityMessage<'a>,
    pub preconditions: Cow<'a, [StateRepresentationRequirementRepr]>,
    pub publication_contracts: Cow<'a, [ContentHashRepr]>,
    pub inputs: Cow<'a, [ExecutionBufferRepr]>,
    pub outputs: Cow<'a, [ExecutionBufferRepr]>,
}

impl Wire for ExecuteMessage<'_> {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.usize(self.struct_size);
        self.identity.encode(encoder);
        encoder.usize(self.preconditions.len());
        for value in self.preconditions.iter() {
            value.encode(encoder);
        }
        encoder.usize(self.publication_contracts.len());
        for value in self.publication_contracts.iter() {
            value.encode(encoder);
        }
        encoder.usize(self.inputs.len());
        for value in self.inputs.iter() {
            value.encode(encoder);
        }
        encoder.usize(self.outputs.len());
        for value in self.outputs.iter() {
            value.encode(encoder);
        }
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let struct_size = decoder.usize()?;
        let identity = SubmitIdentityMessage::decode(decoder)?;
        let precondition_count = decoder.usize()?;
        let mut preconditions = Vec::new();
        try_reserve_exact(&mut preconditions, precondition_count).map_err(|_| {
            PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            }
        })?;
        for _ in 0..precondition_count {
            preconditions.push(StateRepresentationRequirementRepr::decode(decoder)?);
        }
        let contract_count = decoder.usize()?;
        let mut publication_contracts = Vec::new();
        try_reserve_exact(&mut publication_contracts, contract_count).map_err(|_| {
            PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            }
        })?;
        for _ in 0..contract_count {
            publication_contracts.push(ContentHashRepr::decode(decoder)?);
        }
        let input_count = decoder.usize()?;
        let mut inputs = Vec::new();
        try_reserve_exact(&mut inputs, input_count).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..input_count {
            inputs.push(ExecutionBufferRepr::decode(decoder)?);
        }
        let output_count = decoder.usize()?;
        let mut outputs = Vec::new();
        try_reserve_exact(&mut outputs, output_count).map_err(|_| {
            PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            }
        })?;
        for _ in 0..output_count {
            outputs.push(ExecutionBufferRepr::decode(decoder)?);
        }
        Ok(Self {
            struct_size,
            identity,
            preconditions: Cow::Owned(preconditions),
            publication_contracts: Cow::Owned(publication_contracts),
            inputs: Cow::Owned(inputs),
            outputs: Cow::Owned(outputs),
        })
    }
}

/// A maintenance commit, with its transitions carried as a list.
#[derive(Clone, Debug)]
pub struct MaintenanceMessage<'a> {
    pub struct_size: usize,
    pub transitions: Cow<'a, [StateTransitionRepr]>,
    pub safe_point: ContentHashRepr,
    pub security: SecurityEnvelope,
}

impl Wire for MaintenanceMessage<'_> {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.usize(self.struct_size);
        encoder.usize(self.transitions.len());
        for value in self.transitions.iter() {
            value.encode(encoder);
        }
        self.safe_point.encode(encoder);
        self.security.encode(encoder);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let struct_size = decoder.usize()?;
        let count = decoder.usize()?;
        ensure_count_fits(decoder, count, 520)?;
        let mut transitions = Vec::new();
        try_reserve_exact(&mut transitions, count).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        for _ in 0..count {
            transitions.push(StateTransitionRepr::decode(decoder)?);
        }
        Ok(Self {
            struct_size,
            transitions: Cow::Owned(transitions),
            safe_point: Wire::decode(decoder)?,
            security: Wire::decode(decoder)?,
        })
    }
}

/// Retains a frame's original bytes and physical read or write causes.
pub struct OriginalFrameIo {
    header: [u8; 4],
    header_observed: usize,
    payload: Vec<u8>,
    payload_observed: usize,
    cleanup: [u8; MAX_CLEANUP_REPLY],
    declared_length: Option<usize>,
    first_interrupted: Option<std::io::Error>,
    interrupted_count: usize,
    first_io: Option<std::io::Error>,
    reservation: Option<BridgeReservationCause>,
    first_protocol: Option<BridgeDefect>,
    panic: Option<Box<dyn std::any::Any + Send>>,
    complete: bool,
}

impl std::fmt::Debug for OriginalFrameIo {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OriginalFrameIo")
            .field("header_observed", &self.header_observed)
            .field("payload_observed", &self.payload_observed)
            .field("declared_length", &self.declared_length)
            .field("payload_capacity", &self.payload.capacity())
            .field("first_interrupted", &self.first_interrupted)
            .field("interrupted_count", &self.interrupted_count)
            .field("first_io", &self.first_io)
            .field("reservation", &self.reservation)
            .field("first_protocol", &self.first_protocol)
            .field("panic_retained", &self.panic.is_some())
            .field("complete", &self.complete)
            .finish_non_exhaustive()
    }
}

impl OriginalFrameIo {
    #[must_use]
    pub fn holding() -> Self {
        Self {
            header: [0; 4],
            header_observed: 0,
            payload: Vec::new(),
            payload_observed: 0,
            cleanup: [0; MAX_CLEANUP_REPLY],
            declared_length: None,
            first_interrupted: None,
            interrupted_count: 0,
            first_io: None,
            reservation: None,
            first_protocol: None,
            panic: None,
            complete: false,
        }
    }

    pub fn payload(&self) -> &[u8] {
        self.payload
            .get(..self.payload_observed.min(self.payload.len()))
            .unwrap_or(&[])
    }

    pub fn io_refusal(&self) -> Option<&std::io::Error> {
        self.first_io.as_ref()
    }

    pub fn allocation_refusal(&self) -> Option<&std::collections::TryReserveError> {
        match self.reservation.as_ref() {
            Some(BridgeReservationCause::Allocation(cause)) => Some(cause),
            Some(BridgeReservationCause::Injected) | None => None,
        }
    }

    pub fn panic(&self) -> Option<crate::plugin::RetainedPanicView<'_>> {
        self.panic
            .as_deref()
            .map(crate::plugin::RetainedPanicView::new)
    }

    pub fn initialized_header(&self) -> &[u8] {
        self.header
            .get(..self.header_observed.min(self.header.len()))
            .unwrap_or(&[])
    }

    pub fn initialized_payload_bytes(&self) -> usize {
        self.payload_observed
    }

    /// **Gives back the payload's storage** (S4d E2) when the last frame completed with nothing
    /// retained: no cause, no panic, no partial progress. A frame that stopped keeps its bytes as
    /// they were, for the owner that retains the failure.
    fn release_payload(&mut self) {
        let settled = self.complete || (self.header_observed == 0 && self.payload_observed == 0);
        if settled
            && self.first_io.is_none()
            && self.reservation.is_none()
            && self.first_protocol.is_none()
            && self.panic.is_none()
        {
            self.payload = Vec::new();
            self.payload_observed = 0;
        }
    }

    fn begin(&mut self) -> PluginResult<()> {
        if self.first_io.is_some()
            || self.reservation.is_some()
            || self.first_protocol.is_some()
            || self.panic.is_some()
            || (!self.complete && (self.header_observed != 0 || self.payload_observed != 0))
        {
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::Closed,
            });
        }
        self.header = [0; 4];
        self.header_observed = 0;
        self.payload.clear();
        self.payload_observed = 0;
        self.declared_length = None;
        self.complete = false;
        Ok(())
    }

    fn interrupted(&mut self, cause: std::io::Error) -> PluginResult<()> {
        if self.first_interrupted.is_none() {
            self.first_interrupted = Some(cause);
        }
        let Some(count) = self.interrupted_count.checked_add(1) else {
            self.first_protocol = Some(BridgeDefect::LengthPastFrame);
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
        };
        self.interrupted_count = count;
        Ok(())
    }
}

/// Writes one length-framed message, retaining the original physical progress and causes.
pub fn write_frame<S: Write>(
    stream: &mut S,
    payload: &[u8],
    original: &mut OriginalFrameIo,
) -> PluginResult<()> {
    original.begin()?;
    if payload.len() > MAX_FRAME_PAYLOAD {
        original.first_protocol = Some(BridgeDefect::LengthPastFrame);
        return Err(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        });
    }
    let length = u32::try_from(payload.len()).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    original.header = length.to_le_bytes();
    original.declared_length = Some(payload.len());
    while original.header_observed < 4 || original.payload_observed < payload.len() {
        let header = original.header_observed < 4;
        let source = if header {
            original.header.get(original.header_observed..)
        } else {
            payload.get(original.payload_observed..)
        };
        let Some(source) = source else {
            original.first_protocol = Some(BridgeDefect::Closed);
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::Closed,
            });
        };
        let requested = source.len();
        let outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| stream.write(source)));
        match outcome {
            Ok(Ok(count)) if count != 0 && count <= requested => {
                if header {
                    original.header_observed += count;
                } else {
                    original.payload_observed += count;
                }
            }
            Ok(Ok(_)) => {
                original.first_protocol = Some(BridgeDefect::Closed);
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::Closed,
                });
            }
            Ok(Err(cause)) if cause.kind() == std::io::ErrorKind::Interrupted => {
                original.interrupted(cause)?;
            }
            Ok(Err(cause)) => {
                original.first_io = Some(cause);
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::Closed,
                });
            }
            Err(payload) => {
                original.panic = Some(payload);
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::Closed,
                });
            }
        }
    }
    loop {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| stream.flush())) {
            Ok(Ok(())) => {
                original.complete = true;
                break;
            }
            Ok(Err(cause)) if cause.kind() == std::io::ErrorKind::Interrupted => {
                original.interrupted(cause)?;
            }
            Ok(Err(cause)) => {
                original.first_io = Some(cause);
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::Closed,
                });
            }
            Err(payload) => {
                original.panic = Some(payload);
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::Closed,
                });
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum FrameReadOutcome {
    Frame,
    BoundaryEof,
    PartialHeader,
    PartialPayload,
    Oversize,
    TransportError,
}

enum ExactRead {
    Complete,
    Eof { observed: usize },
    TransportError,
}

fn read_exact_outcome<S: Read>(
    stream: &mut S,
    original: &mut OriginalFrameIo,
    length: usize,
    header: bool,
    cleanup: bool,
) -> ExactRead {
    loop {
        let observed = if header {
            original.header_observed
        } else {
            original.payload_observed
        };
        if observed == length {
            return ExactRead::Complete;
        }
        let buffer = if header {
            original.header.get_mut(observed..length)
        } else if cleanup {
            original.cleanup.get_mut(observed..length)
        } else {
            original.payload.get_mut(observed..length)
        };
        let Some(buffer) = buffer else {
            original.first_protocol = Some(BridgeDefect::LengthPastFrame);
            return ExactRead::TransportError;
        };
        let requested = buffer.len();
        let outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| stream.read(buffer)));
        match outcome {
            Ok(Ok(0)) => return ExactRead::Eof { observed },
            Ok(Ok(count)) if count <= requested => {
                if header {
                    original.header_observed += count;
                } else {
                    original.payload_observed += count;
                }
            }
            Ok(Ok(_)) => {
                original.first_protocol = Some(BridgeDefect::LengthPastFrame);
                return ExactRead::TransportError;
            }
            Ok(Err(cause)) if cause.kind() == std::io::ErrorKind::Interrupted => {
                if original.interrupted(cause).is_err() {
                    return ExactRead::TransportError;
                }
            }
            Ok(Err(cause)) => {
                original.first_io = Some(cause);
                return ExactRead::TransportError;
            }
            Err(payload) => {
                original.panic = Some(payload);
                return ExactRead::TransportError;
            }
        }
    }
}

fn read_frame_header<S: Read>(
    stream: &mut S,
    original: &mut OriginalFrameIo,
) -> Result<usize, FrameReadOutcome> {
    if original.begin().is_err() {
        return Err(FrameReadOutcome::TransportError);
    }
    match read_exact_outcome(stream, original, 4, true, false) {
        ExactRead::Complete => {
            let length = u32::from_le_bytes(original.header) as usize;
            original.declared_length = Some(length);
            Ok(length)
        }
        ExactRead::Eof { observed: 0 } => Err(FrameReadOutcome::BoundaryEof),
        ExactRead::Eof { .. } => {
            original.first_protocol = Some(BridgeDefect::ShortFrame);
            Err(FrameReadOutcome::PartialHeader)
        }
        ExactRead::TransportError => Err(FrameReadOutcome::TransportError),
    }
}

fn read_frame_payload<S: Read>(
    stream: &mut S,
    original: &mut OriginalFrameIo,
    length: usize,
    cleanup: bool,
) -> Result<(), FrameReadOutcome> {
    match read_exact_outcome(stream, original, length, false, cleanup) {
        ExactRead::Complete => {
            original.complete = true;
            Ok(())
        }
        ExactRead::Eof { .. } => {
            original.first_protocol = Some(BridgeDefect::ShortFrame);
            Err(FrameReadOutcome::PartialPayload)
        }
        ExactRead::TransportError => Err(FrameReadOutcome::TransportError),
    }
}

fn read_frame_outcome<S: Read>(stream: &mut S, original: &mut OriginalFrameIo) -> FrameReadOutcome {
    read_bounded_frame_outcome(stream, original, MAX_FRAME_PAYLOAD)
}

/// Reads one frame whose declared length must not exceed `limit` (itself at most the frame):
/// a longer declaration is `Oversize` before its payload is reserved.
fn read_bounded_frame_outcome<S: Read>(
    stream: &mut S,
    original: &mut OriginalFrameIo,
    limit: usize,
) -> FrameReadOutcome {
    let length = match read_frame_header(stream, original) {
        Ok(length) => length,
        Err(outcome) => return outcome,
    };
    if length > MAX_FRAME_PAYLOAD || length > limit {
        original.first_protocol = Some(BridgeDefect::LengthPastFrame);
        return FrameReadOutcome::Oversize;
    }
    if let Err(cause) = try_reserve_exact(&mut original.payload, length) {
        original.reservation = Some(cause);
        return FrameReadOutcome::Oversize;
    }
    original.payload.resize(length, 0);
    match read_frame_payload(stream, original, length, false) {
        Ok(()) => FrameReadOutcome::Frame,
        Err(outcome) => outcome,
    }
}

fn frame_read_refusal(outcome: FrameReadOutcome) -> PluginRefusal {
    match outcome {
        FrameReadOutcome::Oversize => PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        },
        _ => PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::Closed,
        },
    }
}

/// Reads into the original frame destination and lends its actually received payload.
pub fn read_frame<'owner, S: Read>(
    stream: &mut S,
    original: &'owner mut OriginalFrameIo,
) -> PluginResult<&'owner [u8]> {
    match read_frame_outcome(stream, original) {
        FrameReadOutcome::Frame => Ok(original.payload()),
        outcome => Err(frame_read_refusal(outcome)),
    }
}

/// [`read_frame`] for a reply whose largest legal length the caller computed before it sent the
/// request (S4d E2): a declared length past `limit` is refused before anything is reserved, so the
/// reply's staging is at most `limit`.
fn read_bounded_frame<'owner, S: Read>(
    stream: &mut S,
    original: &'owner mut OriginalFrameIo,
    limit: usize,
) -> PluginResult<&'owner [u8]> {
    match read_bounded_frame_outcome(stream, original, limit) {
        FrameReadOutcome::Frame => Ok(original.payload()),
        outcome => Err(frame_read_refusal(outcome)),
    }
}

fn read_cleanup_frame<'owner, S: Read>(
    stream: &mut S,
    original: &'owner mut OriginalFrameIo,
) -> PluginResult<&'owner [u8]> {
    let length = read_frame_header(stream, original).map_err(frame_read_refusal)?;
    if length > MAX_CLEANUP_REPLY || length > original.cleanup.len() {
        original.first_protocol = Some(BridgeDefect::LengthPastFrame);
        return Err(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        });
    }
    read_frame_payload(stream, original, length, true).map_err(frame_read_refusal)?;
    original
        .cleanup
        .get(..length)
        .ok_or(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })
}

const REPLY_OK: u32 = 0;
const REPLY_REFUSED: u32 = 1;
const REPLY_TERMINAL: u32 = 2;

struct DecodedReply<T> {
    result: PluginResult<T>,
    terminal: bool,
}

fn encode_reply_into<T: Wire>(buffer: &mut Vec<u8>, value: &T) -> PluginResult<()> {
    let mut encoder = Encoder::with_buffer(std::mem::take(buffer));
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        encoder.u32(REPLY_OK);
        value.encode(&mut encoder);
    }));
    let error = encoder.error.take();
    *buffer = encoder.bytes;
    match outcome {
        Ok(()) => error.map_or(Ok(()), Err),
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

fn encode_refusal_into(
    buffer: &mut Vec<u8>,
    refusal: &PluginRefusal,
    terminal: bool,
) -> PluginResult<()> {
    let mut encoder = Encoder::with_buffer(std::mem::take(buffer));
    encoder.u32(if terminal {
        REPLY_TERMINAL
    } else {
        REPLY_REFUSED
    });
    encoder.u32(refusal.code().0);
    encoder.u32(refusal.status().0);
    let error = encoder.error.take();
    *buffer = encoder.bytes;
    error.map_or(Ok(()), Err)
}

fn decode_reply_disposition<T: Wire>(payload: &[u8]) -> DecodedReply<T> {
    decode_reply_disposition_with(payload, |decoder| T::decode(decoder))
}

fn decode_reply_disposition_with<T, F>(payload: &[u8], decode: F) -> DecodedReply<T>
where
    F: FnOnce(&mut Decoder<'_>) -> PluginResult<T>,
{
    let mut decoder = Decoder::new(payload);
    let tag = match decoder.u32() {
        Ok(tag) => tag,
        Err(error) => {
            return DecodedReply {
                result: Err(error),
                terminal: false,
            };
        }
    };
    match tag {
        REPLY_OK => {
            let value = match decode(&mut decoder) {
                Ok(value) => value,
                Err(error) => {
                    return DecodedReply {
                        result: Err(error),
                        terminal: false,
                    };
                }
            };
            DecodedReply {
                result: decoder.expect_end().map(|()| value),
                terminal: false,
            }
        }
        REPLY_REFUSED | REPLY_TERMINAL => {
            let terminal = tag == REPLY_TERMINAL;
            let code = match decoder.u32() {
                Ok(raw) => RefusalCode(raw),
                Err(error) => {
                    return DecodedReply {
                        result: Err(error),
                        terminal,
                    };
                }
            };
            if code.name().is_err() {
                return DecodedReply {
                    result: Err(PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::UnknownReplyShape,
                    }),
                    terminal,
                };
            }
            let raw = match decoder.u32() {
                Ok(raw) => raw,
                Err(error) => {
                    return DecodedReply {
                        result: Err(error),
                        terminal,
                    };
                }
            };
            let status = crate::plugin::status::Status(raw);
            if let Err(error) = status.name() {
                return DecodedReply {
                    result: Err(error),
                    terminal,
                };
            }
            if !refusal_status_is_valid(code, status) {
                return DecodedReply {
                    result: Err(PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::UnknownReplyShape,
                    }),
                    terminal,
                };
            }
            let result = match decoder.expect_end() {
                Ok(()) => Err(PluginRefusal::Bridged { code, status }),
                Err(error) => Err(error),
            };
            DecodedReply { result, terminal }
        }
        _ => DecodedReply {
            result: Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::UnknownReplyShape,
            }),
            terminal: false,
        },
    }
}

fn operation_refusal(opcode: Opcode, refusal: PluginRefusal) -> PluginRefusal {
    let Some(function) = opcode.function() else {
        return refusal;
    };
    match refusal {
        PluginRefusal::Bridged {
            code: RefusalCode::PLUGIN_REFUSED,
            status,
        } if function_bearing_refusal(opcode) => PluginRefusal::PluginRefused { function, status },
        PluginRefusal::Bridged {
            code: RefusalCode::PLUGIN_PANICKED,
            status: crate::plugin::status::Status::PANIC,
        } if function_bearing_refusal(opcode) => PluginRefusal::PluginPanicked { function },
        PluginRefusal::Bridged {
            code: RefusalCode::MISSING_OUTPUT,
            ..
        } if function_bearing_refusal(opcode) => PluginRefusal::MissingOutput { function },
        PluginRefusal::Bridged {
            code: RefusalCode::MALFORMED_BUFFER,
            ..
        } if function_bearing_refusal(opcode) => PluginRefusal::MalformedBuffer { function },
        other => other,
    }
}

fn function_bearing_refusal(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::Submit
            | Opcode::Execute
            | Opcode::DispatchDeduplicated
            | Opcode::GetModelLoadCapability
            | Opcode::BeginModelLoad
            | Opcode::WriteModelChunk
            | Opcode::SealModel
            | Opcode::AbortModelLoad
            | Opcode::ReleaseModel
            | Opcode::AttachWorkspace
            | Opcode::GetWorkspaceCapacity
            | Opcode::ReleaseWorkspace
            | Opcode::ProbeDevices
            | Opcode::GetDeviceDescriptor
            | Opcode::GetOpenedDeviceIdentity
            | Opcode::BindModel
            | Opcode::ReserveSeat
            | Opcode::TruncateSeat
            | Opcode::GetSeatCapacity
            | Opcode::ParkPrefix
            | Opcode::UnparkPrefix
            | Opcode::DropParkedPrefix
            | Opcode::ReadParkedPrefix
            | Opcode::AdmitParkedPrefix
            | Opcode::RestorePrefixBytes
            | Opcode::GraftPrefixBytes
            | Opcode::DecodeBatched
            | Opcode::ReleaseSeat
            | Opcode::SetPrefixStoreBudget
            | Opcode::GetPlacementLedger
            | Opcode::LastStepOccupancy
            | Opcode::StepRows
            | Opcode::Encode
            | Opcode::BeginGraphLoad
            | Opcode::RunGraph
            | Opcode::GetPlacementCapabilities
            | Opcode::GetCacheEncodings
            | Opcode::GetKvBlockBytes
            | Opcode::WorkingSetBytes
            | Opcode::StreamingWindowBytes
            | Opcode::SetWeightTiers
            | Opcode::GetWeightsOnDisk
            | Opcode::PlanUnitTiers
            | Opcode::SetUnitHomes
            | Opcode::GetUnitTiers
            | Opcode::VerifyRows
            | Opcode::CommitVerified
            | Opcode::AttachDrafter
            | Opcode::Draft
            | Opcode::SpanModel
            | Opcode::GetStageLedger
            | Opcode::GetPrecisionCapabilities
            | Opcode::PlanWorkingSetBytes
            | Opcode::SetPrecisionPlan
            | Opcode::GetPrecisionPlan
            | Opcode::SpanTensor
            | Opcode::GetTensorPlacement
            | Opcode::GetTensorLinks
            | Opcode::GetTensorComposition
            | Opcode::JoinTensorGroup
            | Opcode::PublishPrefix
            | Opcode::AttachPrefix
            | Opcode::DropPrefix
            | Opcode::GetPrefixHolding
            | Opcode::SetSnapshotBudget
            | Opcode::GetSnapshotStore
            | Opcode::ExportPrefix
            | Opcode::ImportPrefix
            | Opcode::PrefillRows
            | Opcode::EncodeFeatures
            | Opcode::GetCrossRegion
            | Opcode::DropCross
            | Opcode::StepGreedy
            | Opcode::PrefillGreedy
            | Opcode::VerifyGreedy
            | Opcode::GetVoice
            | Opcode::Synthesize
            | Opcode::EnqueueStepRows
            | Opcode::EnqueueEncodeFeatures
            | Opcode::PollStep
            | Opcode::CollectStep
            | Opcode::AttachTower
            | Opcode::ShareGraphWeights
            | Opcode::AcquireSeat
            | Opcode::RetireSeat
            | Opcode::GetSeatSupply
            | Opcode::GetRefusalReason
            | Opcode::SynthesizeRows
            | Opcode::EnqueueStepGreedy
            | Opcode::CollectStepGreedy
            | Opcode::StepSampled
            | Opcode::VerifySampled
            | Opcode::VerifySpeculative
            | Opcode::DraftSampled
            | Opcode::ExportSeat
            | Opcode::ImportSeat
            | Opcode::GetSeatImageLimits
            | Opcode::PinSeat
            | Opcode::SpillSeat
            | Opcode::PlanStageWorkingSet
            | Opcode::SpillPrefix
            | Opcode::SetDiskDirectory
            | Opcode::StageSideRows
            | Opcode::VerifyCallRows
            | Opcode::LetGoDrafting
            | Opcode::HoldDrafting
            | Opcode::GetSpeechPatches
            | Opcode::EncodeReference
            | Opcode::PrefillSpeech
            | Opcode::StepSpeechRows
    )
}

fn cleanup_refusal(
    function: GroupFunction,
    code: RefusalCode,
    status: crate::plugin::status::Status,
) -> PluginRefusal {
    match code {
        RefusalCode::CAPABILITY_WITHOUT_FUNCTION => PluginRefusal::CapabilityWithoutFunction {
            group: function.group(),
            function,
            capability: function.group().presence().describe(),
        },
        RefusalCode::MISSING_OUTPUT => PluginRefusal::MissingOutput { function },
        RefusalCode::MALFORMED_BUFFER => PluginRefusal::MalformedBuffer { function },
        RefusalCode::CAPABILITY_WITHOUT_GROUP => PluginRefusal::CapabilityWithoutGroup {
            group: function.group(),
            capability: function.group().presence().describe(),
        },
        RefusalCode::GROUP_WITHOUT_CAPABILITY => PluginRefusal::GroupWithoutCapability {
            group: function.group(),
        },
        RefusalCode::LATE_UNSUPPORTED => PluginRefusal::LateUnsupported {
            group: function.group(),
            function,
        },
        RefusalCode::PLUGIN_PANICKED => PluginRefusal::PluginPanicked { function },
        RefusalCode::PLUGIN_REFUSED => PluginRefusal::PluginRefused { function, status },
        _ => PluginRefusal::Bridged { code, status },
    }
}

fn refusal_status_is_valid(code: RefusalCode, status: crate::plugin::status::Status) -> bool {
    match code {
        RefusalCode::PLUGIN_REFUSED => status != crate::plugin::status::Status::OK,
        RefusalCode::PLUGIN_PANICKED => status == crate::plugin::status::Status::PANIC,
        RefusalCode::NOT_ACCEPTING_WORK | RefusalCode::LIFECYCLE_OUT_OF_ORDER => {
            status == crate::plugin::status::Status::DRAINING
        }
        RefusalCode::UNLOAD_WITH_ACTIVE_RESOURCES => status == crate::plugin::status::Status::BUSY,
        RefusalCode::STALE_GENERATION => status == crate::plugin::status::Status::STALE_GENERATION,
        RefusalCode::WORKER_LOST => status == crate::plugin::status::Status::DEVICE_LOST,
        RefusalCode::ABI_VERSION_MISMATCH
        | RefusalCode::STRUCT_SIZE_MISMATCH
        | RefusalCode::EXTENSION_VERSION_MISMATCH
        | RefusalCode::UNKNOWN_EXTENSION => {
            status == crate::plugin::status::Status::VERSION_MISMATCH
        }
        RefusalCode::CAPABILITY_WITHOUT_GROUP
        | RefusalCode::CAPABILITY_WITHOUT_FUNCTION
        | RefusalCode::GROUP_WITHOUT_CAPABILITY
        | RefusalCode::LATE_UNSUPPORTED
        | RefusalCode::DEDUPE_FOR_NON_DEDUPE_KIND => {
            status == crate::plugin::status::Status::UNSUPPORTED
        }
        RefusalCode::SECURITY_CONTEXT_ALTERED | RefusalCode::TENANT_ALTERED => {
            status == crate::plugin::status::Status::DENIED
        }
        _ => status == crate::plugin::status::Status::INVALID,
    }
}

fn uncertain_model_load_reply(opcode: Opcode, refusal: &PluginRefusal) -> bool {
    if !matches!(
        opcode,
        Opcode::OpenDevice
            | Opcode::GetModelLoadCapability
            | Opcode::BeginModelLoad
            | Opcode::WriteModelChunk
            | Opcode::SetWeightTiers
            | Opcode::SetDiskDirectory
            | Opcode::SetUnitHomes
            | Opcode::SpanModel
            | Opcode::ShareGraphWeights
            | Opcode::SetPrecisionPlan
            | Opcode::SpanTensor
            | Opcode::JoinTensorGroup
            | Opcode::SealModel
            | Opcode::ReleaseModel
    ) {
        return false;
    }
    matches!(
        refusal,
        PluginRefusal::Bridged {
            code: RefusalCode::UNKNOWN_STATUS | RefusalCode::MISSING_OUTPUT,
            status: crate::plugin::status::Status::INVALID,
        }
    )
}

/// Sends a refusal down the wire and reads it back, as the two sides actually do it.
///
/// Exposed so that "the refusal survived" is a test of the codec rather than of a copy of it. It is
/// `#[cfg(any(test, feature = "fixture"))]` for the same reason the fixture is: it is a testing
/// entry point into a shipped codec, not part of the boundary.
#[cfg(any(test, feature = "fixture"))]
pub fn round_trip_refusal(refusal: &PluginRefusal) -> PluginRefusal {
    let mut bytes = Vec::new();
    let result = try_reserve_exact(&mut bytes, MAX_CLEANUP_REPLY)
        .map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })
        .and_then(|()| encode_refusal_into(&mut bytes, refusal, false))
        .and_then(|()| decode_refusal_bytes(&bytes));
    match result {
        Ok(()) => PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::UnknownReplyShape,
        },
        Err(carried) => carried,
    }
}

/// Reads a refusal reply as the client reads it, for a test that wants the bytes to be the input.
#[cfg(any(test, feature = "fixture"))]
pub fn decode_refusal_bytes(payload: &[u8]) -> PluginResult<()> {
    decode_reply_disposition::<Unit>(payload).result.map(|_| ())
}

/// The core's side of the bridge: an adapter that sends its calls to a worker.
///
/// It is generic over the stream so the same client drives a TCP socket to another process and a
/// pipe to a thread; what makes it the *worker* mode is that the plugin is on the other side, not
/// what the bytes travel through.
struct SourceWorkerInstallation {
    device: DeviceHandle,
    context: SourceOperationContext,
    transport_generation: u64,
    request: [u8; 88],
    request_written: usize,
    last_write: Option<usize>,
    last_read: Option<usize>,
    flush_entered: bool,
    flush_returned: bool,
    reply_header: [u8; 4],
    reply_header_read: usize,
    reply: [u8; 112],
    reply_length: Option<usize>,
    reply_read: usize,
    first_interrupted: Option<std::io::Error>,
    interrupted_count: usize,
    first_io: Option<std::io::Error>,
    first_protocol: Option<BridgeDefect>,
    panic: Option<Box<dyn std::any::Any + Send>>,
    acknowledged: bool,
}

impl std::fmt::Debug for SourceWorkerInstallation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SourceWorkerInstallation")
            .field("device", &self.device)
            .field("context", &self.context)
            .field("transport_generation", &self.transport_generation)
            .field("request_written", &self.request_written)
            .field("reply_header_read", &self.reply_header_read)
            .field("reply_length", &self.reply_length)
            .field("reply_read", &self.reply_read)
            .field("first_interrupted", &self.first_interrupted)
            .field("interrupted_count", &self.interrupted_count)
            .field("first_io", &self.first_io)
            .field("first_protocol", &self.first_protocol)
            .field("panic_retained", &self.panic.is_some())
            .field("acknowledged", &self.acknowledged)
            .finish_non_exhaustive()
    }
}

impl SourceWorkerInstallation {
    fn holding(
        device: DeviceHandle,
        context: SourceOperationContext,
        transport_generation: u64,
    ) -> Self {
        let mut request = [0_u8; 88];
        request[0..4].copy_from_slice(&84_u32.to_le_bytes());
        request[4..8].copy_from_slice(&(Opcode::InstallSourceParent as u32).to_le_bytes());
        request[8..16].copy_from_slice(&device.0.raw.to_le_bytes());
        request[16..24].copy_from_slice(&device.0.generation.to_le_bytes());
        request[24..32].copy_from_slice(&context.struct_size.to_le_bytes());
        request[32..36].copy_from_slice(&context.revision.to_le_bytes());
        request[36..40].copy_from_slice(&context.reserved.to_le_bytes());
        for (slot, value) in request[40..88].as_chunks_mut::<8>().0.iter_mut().zip([
            context.endpoint_id,
            context.parent_incarnation,
            context.row_id,
            context.row_incarnation,
            context.transport_incarnation,
            context.operation_nonce,
        ]) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
        Self {
            device,
            context,
            transport_generation,
            request,
            request_written: 0,
            last_write: None,
            last_read: None,
            flush_entered: false,
            flush_returned: false,
            reply_header: [0; 4],
            reply_header_read: 0,
            reply: [0; 112],
            reply_length: None,
            reply_read: 0,
            first_interrupted: None,
            interrupted_count: 0,
            first_io: None,
            first_protocol: None,
            panic: None,
            acknowledged: false,
        }
    }

    fn exchange<S: Read + Write>(&mut self, stream: &mut S) -> PluginResult<()> {
        if self.panic.is_some() {
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::Closed,
            });
        }
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.exchange_entered(stream)
        })) {
            Ok(result) => result,
            Err(payload) => {
                self.panic = Some(payload);
                Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::Closed,
                })
            }
        }
    }

    fn exchange_entered<S: Read + Write>(&mut self, stream: &mut S) -> PluginResult<()> {
        if self.request_written != 0
            || self.reply_header_read != 0
            || self.first_io.is_some()
            || self.first_protocol.is_some()
        {
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::Closed,
            });
        }
        while self.request_written < self.request.len() {
            let Some(pending) = self.request.get(self.request_written..) else {
                self.first_protocol = Some(BridgeDefect::Closed);
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::Closed,
                });
            };
            match stream.write(pending) {
                Ok(0) => {
                    self.last_write = Some(0);
                    self.first_protocol = Some(BridgeDefect::Closed);
                    return Err(PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::Closed,
                    });
                }
                Ok(count) => {
                    self.last_write = Some(count);
                    if count > self.request.len() - self.request_written {
                        self.first_protocol = Some(BridgeDefect::LengthPastFrame);
                        return Err(PluginRefusal::BridgeProtocol {
                            defect: BridgeDefect::LengthPastFrame,
                        });
                    }
                    self.request_written += count;
                }
                Err(cause) if cause.kind() == std::io::ErrorKind::Interrupted => {
                    if self.first_interrupted.is_none() {
                        self.first_interrupted = Some(cause);
                    }
                    let Some(count) = self.interrupted_count.checked_add(1) else {
                        self.first_protocol = Some(BridgeDefect::LengthPastFrame);
                        return Err(PluginRefusal::BridgeProtocol {
                            defect: BridgeDefect::LengthPastFrame,
                        });
                    };
                    self.interrupted_count = count;
                }
                Err(cause) => {
                    self.first_io = Some(cause);
                    return Err(PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::Closed,
                    });
                }
            }
        }
        loop {
            self.flush_entered = true;
            self.flush_returned = false;
            let flushed = stream.flush();
            self.flush_returned = true;
            match flushed {
                Ok(()) => break,
                Err(cause) if cause.kind() == std::io::ErrorKind::Interrupted => {
                    if self.first_interrupted.is_none() {
                        self.first_interrupted = Some(cause);
                    }
                    let Some(count) = self.interrupted_count.checked_add(1) else {
                        self.first_protocol = Some(BridgeDefect::LengthPastFrame);
                        return Err(PluginRefusal::BridgeProtocol {
                            defect: BridgeDefect::LengthPastFrame,
                        });
                    };
                    self.interrupted_count = count;
                }
                Err(cause) => {
                    self.first_io = Some(cause);
                    return Err(PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::Closed,
                    });
                }
            }
        }
        while self.reply_header_read < self.reply_header.len() {
            let Some(pending) = self.reply_header.get_mut(self.reply_header_read..) else {
                self.first_protocol = Some(BridgeDefect::LengthPastFrame);
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            };
            match stream.read(pending) {
                Ok(0) => {
                    self.last_read = Some(0);
                    self.first_protocol = Some(BridgeDefect::Closed);
                    return Err(PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::Closed,
                    });
                }
                Ok(count) => {
                    self.last_read = Some(count);
                    if count > self.reply_header.len() - self.reply_header_read {
                        self.first_protocol = Some(BridgeDefect::LengthPastFrame);
                        return Err(PluginRefusal::BridgeProtocol {
                            defect: BridgeDefect::LengthPastFrame,
                        });
                    }
                    self.reply_header_read += count;
                }
                Err(cause) if cause.kind() == std::io::ErrorKind::Interrupted => {
                    if self.first_interrupted.is_none() {
                        self.first_interrupted = Some(cause);
                    }
                    let Some(count) = self.interrupted_count.checked_add(1) else {
                        self.first_protocol = Some(BridgeDefect::LengthPastFrame);
                        return Err(PluginRefusal::BridgeProtocol {
                            defect: BridgeDefect::LengthPastFrame,
                        });
                    };
                    self.interrupted_count = count;
                }
                Err(cause) => {
                    self.first_io = Some(cause);
                    return Err(PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::Closed,
                    });
                }
            }
        }
        let length = u32::from_le_bytes(self.reply_header) as usize;
        self.reply_length = Some(length);
        if length > self.reply.len() {
            self.first_protocol = Some(BridgeDefect::LengthPastFrame);
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
        }
        while self.reply_read < length {
            let Some(pending) = self.reply.get_mut(self.reply_read..length) else {
                self.first_protocol = Some(BridgeDefect::LengthPastFrame);
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            };
            match stream.read(pending) {
                Ok(0) => {
                    self.last_read = Some(0);
                    self.first_protocol = Some(BridgeDefect::Closed);
                    return Err(PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::Closed,
                    });
                }
                Ok(count) => {
                    self.last_read = Some(count);
                    if count > length - self.reply_read {
                        self.first_protocol = Some(BridgeDefect::LengthPastFrame);
                        return Err(PluginRefusal::BridgeProtocol {
                            defect: BridgeDefect::LengthPastFrame,
                        });
                    }
                    self.reply_read += count;
                }
                Err(cause) if cause.kind() == std::io::ErrorKind::Interrupted => {
                    if self.first_interrupted.is_none() {
                        self.first_interrupted = Some(cause);
                    }
                    let Some(count) = self.interrupted_count.checked_add(1) else {
                        self.first_protocol = Some(BridgeDefect::LengthPastFrame);
                        return Err(PluginRefusal::BridgeProtocol {
                            defect: BridgeDefect::LengthPastFrame,
                        });
                    };
                    self.interrupted_count = count;
                }
                Err(cause) => {
                    self.first_io = Some(cause);
                    return Err(PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::Closed,
                    });
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct BridgeClient<S: Read + Write> {
    stream: S,
    /// The allocator's raw refusal of the last call's staged request, when its reservation failed
    /// (S4d E2 review; round 3, F3): the refusal is `BridgeProtocol { RequestReservation }`, the
    /// cause stays here, and every call clears it first.
    request_reservation: Option<BridgeReservationCause>,
    source_installations: [Option<SourceWorkerInstallation>; MAX_HOST_DEVICE_RECORDS],
    receive: OriginalFrameIo,
    write: OriginalFrameIo,
    outbound_payload: Vec<u8>,
    generation: u64,
    event_registry: EventRegistry,
    /// The registration's lifecycle, when this client came from one.
    ///
    /// `None` for a client that is not speaking for a registered backend — a test harness, or the
    /// contract-artifact example. The worker never holds one: a second lifecycle on the other side
    /// of the socket would be a second opinion about draining, and the core's is the one that
    /// counts.
    lifecycle: Option<LifecycleHandle>,
    terminal: bool,
    device_contexts: std::collections::HashMap<(u64, u64), DeviceContext>,
    model_loads: std::collections::HashMap<(u64, u64), ModelOwner>,
    load_workspaces: std::collections::HashMap<(u64, u64), WorkspaceHandle>,
    sealed_loads: std::collections::HashMap<(u64, u64), ModelHandle>,
    released_models: std::collections::HashSet<(u64, u64)>,
    /// **What each speech model is** (ABI 87), as its `get_speech_patches` answered through this client: the model's
    /// seat words are held to it before they are encoded; a model never asked here crosses and is held by the worker.
    speech_patches:
        std::collections::HashMap<(u64, u64), crate::plugin::repr::SpeechPatchesInfoRepr>,
    models: std::collections::HashMap<(u64, u64), ModelOwner>,
    workspaces: std::collections::HashMap<(u64, u64), WorkspaceOwner>,
    closing_devices: std::collections::HashSet<(u64, u64)>,
    /// **The disk ceiling each load's accepted tiers set** (ADR-0040 §4), by load, as the
    /// in-process adapter keeps it: what a model sealed from that load may report streaming.
    disk_ceilings: std::collections::HashMap<(u64, u64), u64>,
    /// **Loads whose unit homes the backend took** (ABI 47), as the in-process adapter keeps
    /// them: a model sealed from any other load places nothing by unit.
    unit_homes: std::collections::HashSet<(u64, u64)>,
    /// **The load kind, by workspace** (ADR-0045), as the in-process adapter keeps it: every
    /// workspace a `begin_graph_load` minted, with this side's own copy of its load.
    graph_workspaces: std::collections::HashMap<(u64, u64), crate::plugin::graph::GraphLoadRecord>,
    /// Every model sealed from a graph load.
    graph_models: std::collections::HashSet<(u64, u64)>,
    /// **What is left of a record that was reclaimed**, as the in-process adapter keeps it (see its `reclaimed`): the owner of a load, workspace or
    /// model whose family was fully released and made room, so a word naming it answers `ALREADY_RELEASED`. At most `RECLAIMED_MEMORY` keys.
    reclaimed: std::collections::HashMap<(u64, u64, u64), Reclaimed>,
    reclaimed_order: std::collections::VecDeque<(u64, u64, u64)>,
}

/// A reclaimed record's owner.
#[derive(Clone, Copy, Debug)]
struct Reclaimed {
    security: SecurityEnvelope,
    device_incarnation: u64,
    aborted: bool,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TestBridgeSnapshot {
    pub(crate) terminal: bool,
    pub(crate) device_contexts: usize,
    pub(crate) model_loads: usize,
    pub(crate) load_workspaces: usize,
    pub(crate) models: usize,
    pub(crate) workspaces: usize,
    pub(crate) sealed_loads: usize,
    pub(crate) released_models: usize,
    pub(crate) active_events: usize,
    pub(crate) pending_events: usize,
    pub(crate) uncertain_pending_events: usize,
    pub(crate) event_tombstones: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ModelOwner {
    device: (u64, u64),
    physical_device: u64,
    security: SecurityEnvelope,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkspaceOwner {
    model: (u64, u64),
    device: (u64, u64),
    security: SecurityEnvelope,
    released: bool,
    aborted: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeviceContext {
    physical_device: u64,
    security: SecurityEnvelope,
    /// The predicates the device's `get_capabilities` last answered through this client (masked as the bridge
    /// masks them), none before it was asked: what a sampled word's records are held to (ABI 71). Both blob words (ABI 87).
    predicates: u128,
}
const MAX_HOST_DEVICE_RECORDS: usize = 64;
/// The most records of each kind the client holds, live or released and not yet reclaimed (see the in-process adapter's constant).
const MAX_HOST_MODEL_RECORDS: usize = 64;
/// How many reclaimed handles the client remembers well enough to answer `ALREADY_RELEASED`.
const RECLAIMED_MEMORY: usize = 1024;
/// The kinds of handle a reclaimed key is of (a load, a workspace and a model may carry one raw number).
const KIND_LOAD: u64 = 0;
const KIND_WORKSPACE: u64 = 1;
const KIND_MODEL: u64 = 2;

impl<S: Read + Write> BridgeClient<S> {
    /// The allocator's raw refusal of the last call's staged request, kept distinct from the
    /// `BridgeProtocol { RequestReservation }` refusal that call returned (S4d E2 review). `None`
    /// when the last call's reservation did not fail, or when the failure was injected by a test.
    ///
    /// **Where it is consumed** (round 3, F3): only by the holder of this client — the worker host
    /// and the device crate's controls. The refusal itself crosses `BackendAdapter` unchanged and
    /// reaches serving as `GraphSessionRefusal::Plugin { refusal: BridgeProtocol {
    /// RequestReservation }, .. }` (a load or a run of a graph through a worker): a load keeps it
    /// as its failure's cause, a request is answered `ServingRefusal::GraphRunRefused` with it.
    /// Serving holds the session's `ExecutionFront`, never this client, so the raw
    /// `TryReserveError` stays here until the next call clears it.
    pub fn request_allocation_refusal(&self) -> Option<&std::collections::TryReserveError> {
        match self.request_reservation.as_ref() {
            Some(BridgeReservationCause::Allocation(cause)) => Some(cause),
            Some(BridgeReservationCause::Injected) | None => None,
        }
    }

    /// Whether the last call's staged request reservation failed (an allocator or an injected
    /// refusal).
    #[must_use]
    pub const fn request_reservation_failed(&self) -> bool {
        self.request_reservation.is_some()
    }

    /// **The client half of the placement group's preamble** (ADR-0039): the capability and the
    /// phase, the handle, and that the device is one this client opened — the in-process adapter's
    /// `placement_word`, in the same order, before anything is sent.
    fn admit_placement_word(
        &self,
        function: GroupFunction,
        device: DeviceHandle,
    ) -> PluginResult<()> {
        self.admit_local(function)?;
        self.validate_cleanup_handle(function, device.0)?;
        if self
            .device_contexts
            .contains_key(&(device.0.raw, device.0.generation))
        {
            Ok(())
        } else {
            Err(PluginRefusal::MalformedBuffer { function })
        }
    }

    /// **A working-set answer's device weights, held to the device's own memory** (ABI 57), as the in-process adapter
    /// holds them: zero passes, a nonzero figure past the device's placement report's `device_total` retires this
    /// incarnation, and a nonzero figure on a device whose report cannot be read is refused.
    fn hold_device_weights(
        &mut self,
        device: DeviceHandle,
        report: &WorkingSetRepr,
    ) -> PluginResult<()> {
        if report.device_weight_bytes == 0 {
            return Ok(());
        }
        let Ok(placement) = self.placement_capabilities(device) else {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::PlanWorkingSetBytes,
            });
        };
        report
            .admit_device_weights_within(placement.device_total)
            .map_err(|error| self.lost(error))
    }

    /// Wraps a connected stream. The generation is the registry's, and every handle that comes back
    /// is checked against it.
    #[must_use]
    pub fn new(stream: S, generation: u64) -> Self {
        Self {
            stream,
            source_installations: std::array::from_fn(|_| None),
            receive: OriginalFrameIo::holding(),
            write: OriginalFrameIo::holding(),
            outbound_payload: Vec::new(),
            request_reservation: None,
            generation,
            event_registry: EventRegistry::new(generation),
            lifecycle: None,
            terminal: false,
            device_contexts: std::collections::HashMap::new(),
            model_loads: std::collections::HashMap::new(),
            load_workspaces: std::collections::HashMap::new(),
            sealed_loads: std::collections::HashMap::new(),
            released_models: std::collections::HashSet::new(),
            speech_patches: std::collections::HashMap::new(),
            models: std::collections::HashMap::new(),
            workspaces: std::collections::HashMap::new(),
            closing_devices: std::collections::HashSet::new(),
            disk_ceilings: std::collections::HashMap::new(),
            unit_homes: std::collections::HashSet::new(),
            graph_workspaces: std::collections::HashMap::new(),
            graph_models: std::collections::HashSet::new(),
            reclaimed: std::collections::HashMap::new(),
            reclaimed_order: std::collections::VecDeque::new(),
        }
    }

    /// The client of a registered plugin, carrying that registration's lifecycle.
    ///
    /// The worker mode's counterpart to [`crate::plugin::hosting::InProcessAdapter::registered`].
    /// Without it the draining gate would hold in one hosting mode and not the other, which is the
    /// divergence invariant 52 exists to forbid.
    #[must_use]
    pub fn registered(stream: S, generation: u64, lifecycle: LifecycleHandle) -> Self {
        Self {
            stream,
            source_installations: std::array::from_fn(|_| None),
            receive: OriginalFrameIo::holding(),
            write: OriginalFrameIo::holding(),
            outbound_payload: Vec::new(),
            request_reservation: None,
            generation,
            event_registry: EventRegistry::new(generation),
            lifecycle: Some(lifecycle),
            terminal: false,
            device_contexts: std::collections::HashMap::new(),
            model_loads: std::collections::HashMap::new(),
            load_workspaces: std::collections::HashMap::new(),
            sealed_loads: std::collections::HashMap::new(),
            released_models: std::collections::HashSet::new(),
            speech_patches: std::collections::HashMap::new(),
            models: std::collections::HashMap::new(),
            workspaces: std::collections::HashMap::new(),
            closing_devices: std::collections::HashSet::new(),
            disk_ceilings: std::collections::HashMap::new(),
            unit_homes: std::collections::HashSet::new(),
            graph_workspaces: std::collections::HashMap::new(),
            graph_models: std::collections::HashSet::new(),
            reclaimed: std::collections::HashMap::new(),
            reclaimed_order: std::collections::VecDeque::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn test_snapshot(&self) -> TestBridgeSnapshot {
        let events = self.event_registry.test_snapshot();
        TestBridgeSnapshot {
            terminal: self.terminal,
            device_contexts: self.device_contexts.len(),
            model_loads: self.model_loads.len(),
            load_workspaces: self.load_workspaces.len(),
            models: self.models.len(),
            workspaces: self.workspaces.len(),
            sealed_loads: self.sealed_loads.len(),
            released_models: self.released_models.len(),
            active_events: events.active,
            pending_events: events.pending,
            uncertain_pending_events: events.uncertain_pending,
            event_tombstones: events.tombstones,
        }
    }

    #[cfg(test)]
    pub(crate) fn test_register_cleanup_handles(
        &mut self,
        events: &[EventHandle],
    ) -> PluginResult<()> {
        self.event_registry.test_register_cleanup_handles(events)
    }

    /// Ends the worker's loop.
    pub fn shutdown(&mut self) -> PluginResult<()> {
        self.request_reservation = None;
        if self.terminal {
            return Err(PluginRefusal::WorkerLost {
                incarnation: self.generation,
            });
        }
        let encoder = Encoder::with_opcode(Opcode::Shutdown);
        self.outbound_payload = encoder.finish()?;
        write_frame(&mut self.stream, &self.outbound_payload, &mut self.write)
            .map_err(|error| self.lost(error))?;
        let payload = match read_frame(&mut self.stream, &mut self.receive) {
            Ok(payload) => payload,
            Err(cause) => return Err(self.lost(cause)),
        };
        let decoded = decode_reply_disposition::<Unit>(payload);
        if decoded.terminal {
            self.terminal = true;
        }
        match decoded.result {
            Ok(Unit) if !self.terminal => {}
            Ok(_) => {
                return Err(PluginRefusal::WorkerLost {
                    incarnation: self.generation,
                });
            }
            Err(refusal @ PluginRefusal::Bridged { .. }) if decoded.terminal => {
                return Err(refusal);
            }
            Err(refusal @ PluginRefusal::Bridged { .. }) => return Err(refusal),
            Err(error) => return Err(self.lost(error)),
        }
        Ok(())
    }

    /// A socket that is gone is a device that is gone.
    ///
    /// Chapter 34: "A worker restart invalidates all handles, leases and callbacks of the previous
    /// incarnation — the core treats it as loss of a `Device`-class device." A closed or broken
    /// socket is exactly that, and it used to come back as a generic protocol error, which decodes
    /// to `Status::INVALID` — a retryable-looking answer for an incarnation that no longer exists.
    /// A malformed reply from a *live* worker stays `BridgeProtocol`: that is a bug in the plugin,
    /// not the loss of the device.
    /// The ownership mirrors remain quarantined until this adapter is dropped; a terminal fence is
    /// not proof that the worker released the corresponding physical resources.
    fn lost(&mut self, refusal: PluginRefusal) -> PluginRefusal {
        self.terminal = true;
        match refusal {
            PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::Closed,
            } => PluginRefusal::WorkerLost {
                incarnation: self.generation,
            },
            other => other,
        }
    }

    fn terminal<T>(&mut self, result: PluginResult<T>) -> PluginResult<T> {
        if self.terminal {
            result
        } else {
            result.map_err(|error| self.lost(error))
        }
    }

    fn terminal_fence(&mut self, handle: OpaqueHandle) -> PluginResult<()> {
        let result = self.fence(handle);
        self.terminal(result)
    }

    fn valid_output(&mut self, function: GroupFunction, handle: OpaqueHandle) -> PluginResult<()> {
        if handle.is_null() {
            return self.terminal(Err(PluginRefusal::MalformedBuffer { function }));
        }
        self.terminal_fence(handle)
    }

    fn device_owner(
        &self,
        device: DeviceHandle,
        security: SecurityEnvelope,
        function: GroupFunction,
    ) -> PluginResult<()> {
        if self
            .device_contexts
            .get(&(device.0.raw, device.0.generation))
            .is_some_and(|context| context.security == security)
        {
            Ok(())
        } else {
            Err(PluginRefusal::MalformedBuffer { function })
        }
    }

    fn load_owner(
        &self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> PluginResult<ModelOwner> {
        let owner = self
            .model_loads
            .get(&(load.0.raw, load.0.generation))
            .copied()
            .ok_or(PluginRefusal::MalformedBuffer { function })?;
        if owner.security == context.security
            && self
                .device_contexts
                .get(&owner.device)
                .is_some_and(|context| {
                    context.security == owner.security
                        && context.physical_device == owner.physical_device
                })
            && context.device_incarnation == owner.device.1
        {
            Ok(owner)
        } else {
            Err(PluginRefusal::MalformedBuffer { function })
        }
    }

    fn model_owner(
        &self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> PluginResult<ModelOwner> {
        let owner = self
            .models
            .get(&(model.0.raw, model.0.generation))
            .copied()
            .ok_or(PluginRefusal::MalformedBuffer { function })?;
        if owner.security == context.security
            && self
                .device_contexts
                .get(&owner.device)
                .is_some_and(|context| {
                    context.security == owner.security
                        && context.physical_device == owner.physical_device
                })
            && context.device_incarnation == owner.device.1
        {
            Ok(owner)
        } else {
            Err(PluginRefusal::MalformedBuffer { function })
        }
    }

    fn call<T: Wire>(&mut self, opcode: Opcode, encoder: Encoder) -> PluginResult<T> {
        self.call_with(opcode, encoder, |decoder| T::decode(decoder))
    }

    fn call_with<T, F>(&mut self, opcode: Opcode, encoder: Encoder, decode: F) -> PluginResult<T>
    where
        F: FnOnce(&mut Decoder<'_>) -> PluginResult<T>,
    {
        self.call_framed(opcode, encoder, None, decode)
    }

    /// **Gives back the client's retained frame buffers before a staged word** (S4d E2): the last
    /// request and the last settled reply. A staged word then allocates only its own frames, sized
    /// before they are reserved.
    fn release_frames(&mut self) {
        self.outbound_payload = Vec::new();
        self.receive.release_payload();
    }

    /// [`Self::call_with`] for a staged word (S4d E2): `encoder` is exact, the request is released
    /// once it is written, and a reply declared longer than `reply_limit` is refused before it is
    /// reserved, with the same fence as any other malformed reply.
    fn call_staged<T, F>(
        &mut self,
        opcode: Opcode,
        encoder: Encoder,
        reply_limit: usize,
        decode: F,
    ) -> PluginResult<T>
    where
        F: FnOnce(&mut Decoder<'_>) -> PluginResult<T>,
    {
        self.call_framed(opcode, encoder, Some(reply_limit), decode)
    }

    fn call_framed<T, F>(
        &mut self,
        opcode: Opcode,
        encoder: Encoder,
        staged_reply: Option<usize>,
        decode: F,
    ) -> PluginResult<T>
    where
        F: FnOnce(&mut Decoder<'_>) -> PluginResult<T>,
    {
        // The retained cause is this call's (S4d round 3, finding F3): a later call never reports
        // an earlier call's reservation failure.
        self.request_reservation = None;
        if self.terminal {
            return Err(PluginRefusal::WorkerLost {
                incarnation: self.generation,
            });
        }
        // The phase gate, before a byte is written. A refusal a draining backend owes the caller is
        // not something to learn from a worker: the worker hosts the plugin, the core holds the
        // lifecycle, and a call that has been refused must not reach the socket at all.
        if let (Some(lifecycle), Some(function)) = (self.lifecycle.as_ref(), opcode.function()) {
            lifecycle.admit_function(function)?;
        }
        let mut encoder = encoder;
        self.request_reservation = encoder.take_reservation();
        self.outbound_payload = encoder.finish()?;
        write_frame(&mut self.stream, &self.outbound_payload, &mut self.write)
            .map_err(|error| self.lost(error))?;
        let read = match staged_reply {
            None => read_frame(&mut self.stream, &mut self.receive),
            Some(limit) => {
                // The request is written whole: its bytes go before the reply is reserved.
                self.outbound_payload = Vec::new();
                read_bounded_frame(&mut self.stream, &mut self.receive, limit)
            }
        };
        let payload = match read {
            Ok(payload) => payload,
            Err(cause) => return Err(self.lost(cause)),
        };
        let decoded = decode_reply_disposition_with(payload, decode);
        if decoded.terminal {
            return match decoded.result {
                Ok(_) => {
                    self.terminal = true;
                    Err(PluginRefusal::WorkerLost {
                        incarnation: self.generation,
                    })
                }
                Err(error) => {
                    self.terminal = true;
                    Err(operation_refusal(opcode, error))
                }
            };
        }
        match decoded.result {
            Ok(value) => Ok(value),
            Err(
                refusal @ PluginRefusal::Bridged {
                    status:
                        crate::plugin::status::Status::PANIC
                        | crate::plugin::status::Status::DEVICE_LOST,
                    ..
                },
            ) => Err(self.lost(refusal)),
            Err(
                refusal @ PluginRefusal::Bridged {
                    code: RefusalCode::UNKNOWN_STATUS | RefusalCode::MISSING_OUTPUT,
                    ..
                },
            ) => Err(self.lost(refusal)),
            Err(refusal @ PluginRefusal::Bridged { .. })
                if uncertain_model_load_reply(opcode, &refusal) =>
            {
                Err(self.lost(refusal))
            }
            Err(refusal @ PluginRefusal::Bridged { .. }) => Err(operation_refusal(opcode, refusal)),
            Err(error) => Err(self.lost(error)),
        }
    }

    /// Refuses a handle that carries a generation this incarnation does not own.
    ///
    /// This is the fence, and it is on the receiving side deliberately: a worker that restarted
    /// cannot be trusted to know it restarted, and one that lies about its generation is refused by
    /// the same comparison as one that is merely stale.
    fn fence(&self, handle: OpaqueHandle) -> PluginResult<()> {
        if self.terminal {
            return Err(PluginRefusal::WorkerLost {
                incarnation: self.generation,
            });
        }
        handle.fenced(self.generation).map(|_| ())
    }

    fn validate_cleanup_handle(
        &self,
        function: GroupFunction,
        handle: OpaqueHandle,
    ) -> PluginResult<()> {
        if handle.is_null() {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.fence(handle)
    }

    fn cleanup_call<T: Wire>(&mut self, opcode: Opcode, encoder: Encoder) -> PluginResult<T> {
        self.request_reservation = None;
        let function = opcode.function().ok_or(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::UnknownOpcode,
        })?;
        if self.terminal {
            return Err(PluginRefusal::WorkerLost {
                incarnation: self.generation,
            });
        }
        if let Some(lifecycle) = self.lifecycle.as_ref() {
            lifecycle.admit_function(function)?;
        }
        let mut encoder = encoder;
        self.request_reservation = encoder.take_reservation();
        self.outbound_payload = encoder.finish()?;
        write_frame(&mut self.stream, &self.outbound_payload, &mut self.write)
            .map_err(|error| self.lost(error))?;
        let payload = match read_cleanup_frame(&mut self.stream, &mut self.receive) {
            Ok(payload) => payload,
            Err(cause) => return Err(self.lost(cause)),
        };
        let decoded = decode_reply_disposition(payload);
        if decoded.terminal {
            self.terminal = true;
        }
        match decoded.result {
            Ok(value) if !self.terminal => Ok(value),
            Ok(_) => Err(PluginRefusal::WorkerLost {
                incarnation: self.generation,
            }),
            Err(PluginRefusal::Bridged { code, status }) => {
                let refusal = cleanup_refusal(function, code, status);
                let terminal_status = matches!(
                    status,
                    crate::plugin::status::Status::PANIC
                        | crate::plugin::status::Status::DEVICE_LOST
                );
                if decoded.terminal {
                    Err(refusal)
                } else if terminal_status
                    || code == RefusalCode::UNKNOWN_STATUS
                    || matches!(
                        refusal,
                        PluginRefusal::MissingOutput { .. }
                            | PluginRefusal::PluginPanicked { .. }
                            | PluginRefusal::MalformedBuffer {
                                function: GroupFunction::QueryEvent,
                            }
                    )
                {
                    self.terminal(Err(refusal))
                } else {
                    Err(refusal)
                }
            }
            Err(error) if decoded.terminal => Err(error),
            Err(error) => Err(self.lost(error)),
        }
    }

    /// Whether the family of `load` is fully released (see the in-process adapter's `family_is_terminal`).
    fn family_is_terminal(&self, load: &(u64, u64)) -> bool {
        let Some(first_key) = self.load_workspaces.get(load) else {
            return false;
        };
        let Some(first) = self
            .workspaces
            .get(&(first_key.0.raw, first_key.0.generation))
        else {
            return false;
        };
        match self.sealed_loads.get(load) {
            // an aborted graph load is gone from its backend (ADR-0045); an aborted decoder load is gone from the host's view only once its
            // workspace is released too, as some backends keep the load's record until then
            None => {
                first.aborted
                    && (first.released
                        || self
                            .graph_workspaces
                            .contains_key(&(first_key.0.raw, first_key.0.generation)))
            }
            Some(model) => {
                let model = (model.0.raw, model.0.generation);
                self.released_models.contains(&model)
                    && self
                        .workspaces
                        .values()
                        .filter(|workspace| workspace.model == model)
                        .all(|workspace| workspace.released)
            }
        }
    }

    fn remember_reclaimed(&mut self, key: (u64, u64, u64), owner: Reclaimed) {
        if self.reclaimed.insert(key, owner).is_none() {
            self.reclaimed_order.push_back(key);
        }
        while self.reclaimed_order.len() > RECLAIMED_MEMORY {
            if let Some(oldest) = self.reclaimed_order.pop_front() {
                self.reclaimed.remove(&oldest);
            }
        }
    }

    /// Drops the family of `load` from every record map, remembering its handles as reclaimed (by kind: a load, a workspace and a model may carry
    /// the same raw number). Only a terminal family is passed; answers whether it was reclaimed (not when the memory to remember it could not be
    /// reserved, which leaves the family as it was).
    fn reclaim_family(&mut self, load: (u64, u64)) -> bool {
        let Some(owner) = self.model_loads.get(&load).copied() else {
            return false;
        };
        let first = self
            .load_workspaces
            .get(&load)
            .map(|workspace| (workspace.0.raw, workspace.0.generation));
        let model = self
            .sealed_loads
            .get(&load)
            .map(|model| (model.0.raw, model.0.generation));
        // an abort replays `Ok` only while the workspace was not released after it (a released one answers `ALREADY_RELEASED`)
        let aborted = first
            .and_then(|key| self.workspaces.get(&key))
            .is_some_and(|workspace| workspace.aborted && !workspace.released);
        let mut workspaces: Vec<(u64, u64)> = model.map_or_else(Vec::new, |model| {
            self.workspaces
                .iter()
                .filter(|(_, workspace)| workspace.model == model)
                .map(|(key, _)| *key)
                .collect()
        });
        if let Some(first) = first
            && !workspaces.contains(&first)
        {
            workspaces.push(first);
        }
        let remembered_count = 1 + workspaces.len() + usize::from(model.is_some());
        if self.reclaimed.try_reserve(remembered_count).is_err()
            || self.reclaimed_order.try_reserve(remembered_count).is_err()
        {
            return false;
        }
        let remembered = |aborted| Reclaimed {
            security: owner.security,
            device_incarnation: owner.device.1,
            aborted,
        };
        self.remember_reclaimed((KIND_LOAD, load.0, load.1), remembered(aborted));
        for workspace in &workspaces {
            self.remember_reclaimed(
                (KIND_WORKSPACE, workspace.0, workspace.1),
                remembered(false),
            );
            self.workspaces.remove(workspace);
            self.graph_workspaces.remove(workspace);
        }
        if let Some(model) = model {
            self.remember_reclaimed((KIND_MODEL, model.0, model.1), remembered(false));
            self.models.remove(&model);
            self.released_models.remove(&model);
            self.speech_patches.remove(&model);
            self.graph_models.remove(&model);
        }
        self.model_loads.remove(&load);
        self.load_workspaces.remove(&load);
        self.sealed_loads.remove(&load);
        self.disk_ceilings.remove(&load);
        self.unit_homes.remove(&load);
        true
    }

    /// Makes room for a new load: when a record table is full, the lowest-handle fully released family is reclaimed (see the in-process adapter's
    /// `make_room`; `new_load` is false for an attach, which needs a workspace's place only).
    fn make_room(&mut self, new_load: bool) {
        let loads_full = [
            self.model_loads.len(),
            self.load_workspaces.len(),
            self.graph_workspaces.len(),
        ]
        .into_iter()
        .any(|held| held >= MAX_HOST_MODEL_RECORDS);
        let full = (new_load && loads_full) || self.workspaces.len() >= MAX_HOST_MODEL_RECORDS;
        if !full {
            return;
        }
        let oldest = self
            .model_loads
            .keys()
            .filter(|load| self.family_is_terminal(load))
            .min()
            .copied();
        if let Some(load) = oldest {
            let _reclaimed = self.reclaim_family(load);
        }
    }

    /// The refusal for a word naming `key`, which is no record: `ALREADY_RELEASED` to the caller that held it, else a handle never seen.
    fn unknown_handle(
        &self,
        key: (u64, u64, u64),
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> PluginRefusal {
        match self.reclaimed.get(&key) {
            Some(held)
                if held.security == context.security
                    && held.device_incarnation == context.device_incarnation =>
            {
                PluginRefusal::PluginRefused {
                    function,
                    status: crate::plugin::status::Status::ALREADY_RELEASED,
                }
            }
            _ => PluginRefusal::MalformedBuffer { function },
        }
    }

    fn reserve_record<K: Ord + std::hash::Hash, V>(
        map: &mut std::collections::HashMap<K, V>,
        limit: usize,
        function: GroupFunction,
    ) -> PluginResult<()> {
        if map.len() >= limit {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        map.try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
        Ok(())
    }

    fn reserve_released_model(
        released_models: &mut std::collections::HashSet<(u64, u64)>,
        key: (u64, u64),
    ) -> PluginResult<()> {
        if released_models.contains(&key) {
            return Ok(());
        }
        if released_models.len() >= MAX_HOST_MODEL_RECORDS {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::ReleaseModel,
            });
        }
        released_models
            .try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::ReleaseModel,
            })
    }

    fn reserve_fence(
        fences: &mut std::collections::HashSet<(u64, u64)>,
        key: (u64, u64),
    ) -> PluginResult<()> {
        if !fences.contains(&key) {
            fences
                .try_reserve(1)
                .map_err(|_| PluginRefusal::MalformedBuffer {
                    function: GroupFunction::CloseDevice,
                })?;
        }
        Ok(())
    }

    fn admit_local(&self, function: GroupFunction) -> PluginResult<()> {
        if self.terminal {
            return Err(PluginRefusal::WorkerLost {
                incarnation: self.generation,
            });
        }
        if let Some(lifecycle) = self.lifecycle.as_ref() {
            lifecycle.admit_function(function)?;
        }
        Ok(())
    }

    fn event_error<T>(
        &mut self,
        reservation: crate::plugin::event_registry::EventReservation,
        error: PluginRefusal,
        uncertain: bool,
    ) -> PluginResult<T> {
        if uncertain {
            self.event_registry.mark_uncertain(reservation);
            if self.terminal {
                return Err(error);
            }
            return self.terminal(Err(error));
        } else {
            self.event_registry.release_reservation(reservation);
        }
        Err(error)
    }

    fn event_uncertain(error: &PluginRefusal) -> bool {
        matches!(
            error,
            PluginRefusal::WorkerLost { .. }
                | PluginRefusal::BridgeProtocol { .. }
                | PluginRefusal::PluginPanicked { .. }
                | PluginRefusal::MissingOutput { .. }
                | PluginRefusal::MalformedBuffer { .. }
                | PluginRefusal::Bridged {
                    code: RefusalCode::UNKNOWN_STATUS | RefusalCode::MISSING_OUTPUT,
                    ..
                }
                | PluginRefusal::Bridged {
                    status: crate::plugin::status::Status::PANIC
                        | crate::plugin::status::Status::DEVICE_LOST,
                    ..
                }
        )
    }
}

/// The empty reply. A call that answers with nothing still answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit;

impl Wire for u64 {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u64(*self);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        decoder.u64()
    }
}

impl Wire for u32 {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u32(*self);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        decoder.u32()
    }
}

impl Wire for Unit {
    fn encode(&self, _encoder: &mut Encoder) {}

    fn decode(_decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        Ok(Self)
    }
}

/// Bytes read out of a device allocation, with the event that settled the read.
///
/// The worker cannot write into the core's buffer, so a device-to-host copy answers with a payload
/// and the core copies it into the buffer it lent. That is the one asymmetry between the two
/// hosting modes in this direction and it is invisible above [`BackendAdapter`]: both modes hand
/// the caller the same filled `&mut [u8]` and the same event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostBytes {
    pub event: EventHandle,
    pub bytes: Vec<u8>,
}

impl Wire for HostBytes {
    fn encode(&self, encoder: &mut Encoder) {
        self.event.encode(encoder);
        encoder.slice_u8(&self.bytes);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        Ok(Self {
            event: Wire::decode(decoder)?,
            bytes: decoder.slice_u8()?,
        })
    }
}

impl Wire for WrongAnswerDeclaration {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.u32(u32::from(self.declared()));
        encoder.u32(u32::try_from(self.probes().len()).unwrap_or(u32::MAX));
        encoder.slice_u8(self.probes().join(",").as_bytes());
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        let declared = decoder.u32()?;
        let probe_count = decoder.u32()?;
        let names = decoder.slice_u8()?;
        // Rebuilt into the same report the in-process side reads, so the coherence check runs on
        // this side of the socket too. A worker that lost a name between its own adapter and this
        // encoding is refused here rather than believed, and both hosting modes refuse it as the
        // same `RefusalCode`.
        let report = WrongAnswerDeclarationRepr {
            struct_size: std::mem::size_of::<WrongAnswerDeclarationRepr>(),
            declared,
            probe_count,
            name_bytes: names.len(),
            required_name_bytes: names.len(),
        };
        WrongAnswerDeclaration::read(&report, &names)
    }
}

/// A list of incarnations, as a reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncarnationList(pub Vec<u64>);

impl Wire for IncarnationList {
    fn encode(&self, encoder: &mut Encoder) {
        encoder.slice_u64(&self.0);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        Ok(Self(decoder.slice_u64()?))
    }
}

/// An asynchronous state answer, as a reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsyncStateMessage {
    pub event: EventHandle,
    pub block_replica_leases: Vec<u64>,
    pub representation_generation_lease: u64,
}

impl Wire for AsyncStateMessage {
    fn encode(&self, encoder: &mut Encoder) {
        self.event.encode(encoder);
        encoder.slice_u64(&self.block_replica_leases);
        encoder.u64(self.representation_generation_lease);
    }

    fn decode(decoder: &mut Decoder<'_>) -> PluginResult<Self> {
        Ok(Self {
            event: Wire::decode(decoder)?,
            block_replica_leases: decoder.slice_u64()?,
            representation_generation_lease: decoder.u64()?,
        })
    }
}

impl<S: Read + Write> BackendAdapter for BridgeClient<S> {
    fn hosting(&self) -> HostingMode {
        HostingMode::WorkerProcess
    }

    fn terminally_fenced(&self) -> bool {
        self.terminal
    }

    fn generation(&self) -> u64 {
        self.generation
    }

    fn probe(
        &mut self,
        backend: crate::plugin::repr::BackendHandle,
    ) -> PluginResult<Vec<crate::plugin::api::DeviceEntryRepr>> {
        self.admit_local(GroupFunction::Probe)?;
        // Null is `MalformedBuffer` and another generation `StaleGeneration`, as in-process
        // hosting answers both, before any frame is written.
        self.validate_cleanup_handle(GroupFunction::Probe, backend.0)?;
        if self
            .event_registry
            .security_for_parent(EventParent::Backend(backend))
            .is_none()
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Probe,
            });
        }
        let mut result = Vec::new();
        try_reserve_exact(&mut result, MAX_PROBE_ENTRIES).map_err(|_| {
            PluginRefusal::MalformedBuffer {
                function: GroupFunction::Probe,
            }
        })?;
        let mut encoder = Encoder::with_opcode(Opcode::ProbeDevices);
        backend.encode(&mut encoder);
        // A decoded entry is checked by the same rule in-process hosting applies to the copied list;
        // a refused entry is a decode failure, so the call path retires this incarnation.
        self.call_with(Opcode::ProbeDevices, encoder, |decoder| {
            decode_device_list_into(decoder, &mut result)?;
            result
                .iter()
                .try_for_each(|entry| validate_device_entry(*entry, GroupFunction::Probe))
        })?;
        Ok(result)
    }

    fn descriptor(
        &mut self,
        device: crate::plugin::repr::DeviceHandle,
    ) -> PluginResult<crate::plugin::api::DeviceEntryRepr> {
        self.admit_local(GroupFunction::GetDescriptor)?;
        self.validate_cleanup_handle(GroupFunction::GetDescriptor, device.0)?;
        if !self
            .device_contexts
            .contains_key(&(device.0.raw, device.0.generation))
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetDescriptor,
            });
        }
        let mut encoder = Encoder::with_opcode(Opcode::GetDeviceDescriptor);
        device.encode(&mut encoder);
        self.call_with(Opcode::GetDeviceDescriptor, encoder, |decoder| {
            let entry = crate::plugin::api::DeviceEntryRepr::decode(decoder)?;
            validate_device_entry(entry, GroupFunction::GetDescriptor)?;
            Ok(entry)
        })
    }

    fn opened_device_identity(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<OpenedDeviceIdentityReport> {
        let function = GroupFunction::GetOpenedDeviceIdentity;
        self.admit_local(function)?;
        self.validate_cleanup_handle(function, device.0)?;
        if !self
            .device_contexts
            .contains_key(&(device.0.raw, device.0.generation))
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::GetOpenedDeviceIdentity);
        device.encode(&mut encoder);
        // The worker admitted the report before replying; the client admits it again, so a worker
        // that sends an inadmissible report, including identity kind 2 or 3, is a decode failure
        // and retires this incarnation.
        self.call_with(Opcode::GetOpenedDeviceIdentity, encoder, |decoder| {
            let report = OpenedDeviceIdentityReport::decode(decoder)?;
            report.admit()?;
            Ok(report)
        })
    }

    fn refusal_reason(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<crate::plugin::repr::RefusalReasonRepr> {
        let function = GroupFunction::GetRefusalReason;
        self.admit_local(function)?;
        self.validate_cleanup_handle(function, device.0)?;
        if !self
            .device_contexts
            .contains_key(&(device.0.raw, device.0.generation))
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::GetRefusalReason);
        device.encode(&mut encoder);
        // The worker admitted the record before replying; the client admits it again, so a worker
        // that sends an inadmissible one is a decode failure and retires this incarnation.
        self.call_with(Opcode::GetRefusalReason, encoder, |decoder| {
            let record = crate::plugin::repr::RefusalReasonRepr::decode(decoder)?;
            record.admit()?;
            Ok(record)
        })
    }

    fn placement_capabilities(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<PlacementCapabilitiesRepr> {
        let function = GroupFunction::GetPlacementCapabilities;
        self.admit_placement_word(function, device)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetPlacementCapabilities);
        device.encode(&mut encoder);
        // The worker admitted the report before replying; the client admits it again, so a worker
        // that sends a zero granule, or more free than total, is a decode failure and retires
        // this incarnation — the identity report's rule (ADR-0031, ADR-0039).
        self.call_with(Opcode::GetPlacementCapabilities, encoder, |decoder| {
            let report = PlacementCapabilitiesRepr::decode(decoder)?;
            report.admit()?;
            Ok(report)
        })
    }

    fn cache_encodings(&mut self, device: DeviceHandle) -> PluginResult<CacheEncodingRowRepr> {
        let function = GroupFunction::GetCacheEncodings;
        self.admit_placement_word(function, device)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetCacheEncodings);
        device.encode(&mut encoder);
        // Admitted by the worker before it replied, and again here: a row that is not one is a
        // decode failure and retires this incarnation, as the report's rule is.
        self.call_with(Opcode::GetCacheEncodings, encoder, |decoder| {
            let row = CacheEncodingRowRepr::decode(decoder)?;
            row.admit()?;
            Ok(row)
        })
    }

    fn kv_block_bytes(
        &mut self,
        device: DeviceHandle,
        shape: &ModelShapeRepr,
        key_encoding: u32,
        value_encoding: u32,
    ) -> PluginResult<KvBlockBytesRepr> {
        let function = GroupFunction::GetKvBlockBytes;
        self.admit_placement_word(function, device)?;
        shape.admit_placement_shape(function)?;
        if !KvBlockBytesRepr::defines(key_encoding) || !KvBlockBytesRepr::defines(value_encoding) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::GetKvBlockBytes);
        device.encode(&mut encoder);
        shape.encode(&mut encoder);
        encoder.u32(key_encoding);
        encoder.u32(value_encoding);
        let layers = shape.layers;
        self.call_with(Opcode::GetKvBlockBytes, encoder, |decoder| {
            let report = KvBlockBytesRepr::decode(decoder)?;
            report.admit(key_encoding, value_encoding, layers)?;
            Ok(report)
        })
    }

    fn working_set(
        &mut self,
        device: DeviceHandle,
        shape: &ModelShapeRepr,
        seats: u64,
        positions: u64,
        chunk_tokens: u64,
    ) -> PluginResult<WorkingSetRepr> {
        let function = GroupFunction::WorkingSetBytes;
        self.admit_placement_word(function, device)?;
        shape.admit_for(function)?;
        if seats == 0 || positions == 0 || chunk_tokens == 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::WorkingSetBytes);
        device.encode(&mut encoder);
        shape.encode(&mut encoder);
        encoder.u64(seats);
        encoder.u64(positions);
        encoder.u64(chunk_tokens);
        self.call_with(Opcode::WorkingSetBytes, encoder, |decoder| {
            let report = WorkingSetRepr::decode(decoder)?;
            report.admit()?;
            Ok(report)
        })
    }

    fn precision_capabilities(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<Vec<PrecisionCapabilityRepr>> {
        let function = GroupFunction::GetPrecisionCapabilities;
        self.admit_placement_word(function, device)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetPrecisionCapabilities);
        device.encode(&mut encoder);
        let PrecisionRowsMessage(rows) = self.call(Opcode::GetPrecisionCapabilities, encoder)?;
        // Held to the rule the in-process arm holds the plugin's answer to; one that breaks it is
        // a worker answering rows it does not compute.
        if rows.is_empty() || crate::plugin::repr::admit_precision_capabilities(&rows).is_err() {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        Ok(rows)
    }

    fn plan_working_set(
        &mut self,
        device: DeviceHandle,
        shape: &ModelShapeRepr,
        manifest: Option<(&[u8], ContentHashRepr)>,
        metadata: Option<(&[u8], ContentHashRepr)>,
        seats: u64,
        positions: u64,
        plan: &[PrecisionRoleRepr],
    ) -> PluginResult<WorkingSetRepr> {
        let function = GroupFunction::PlanWorkingSetBytes;
        self.admit_placement_word(function, device)?;
        shape.admit_placement_shape(function)?;
        crate::plugin::hosting::admit_working_set_artifacts(manifest, metadata, function)?;
        admit_working_set_frame(
            function,
            [artifact_len(manifest), artifact_len(metadata)],
            0,
        )?;
        if seats == 0 || positions == 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        crate::plugin::repr::admit_precision_plan(plan, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::PlanWorkingSetBytes);
        device.encode(&mut encoder);
        shape.encode(&mut encoder);
        encode_working_set_artifact(&mut encoder, manifest);
        encode_working_set_artifact(&mut encoder, metadata);
        encoder.u64(seats);
        encoder.u64(positions);
        encode_precision_list(&mut encoder, plan);
        let report = self.call_with(Opcode::PlanWorkingSetBytes, encoder, |decoder| {
            let report = WorkingSetRepr::decode(decoder)?;
            report.admit()?;
            Ok(report)
        })?;
        self.hold_device_weights(device, &report)?;
        Ok(report)
    }

    fn plan_stage_working_set(
        &mut self,
        device: DeviceHandle,
        shape: &ModelShapeRepr,
        manifest: Option<(&[u8], ContentHashRepr)>,
        metadata: Option<(&[u8], ContentHashRepr)>,
        seats: u64,
        positions: u64,
        plan: &[PrecisionRoleRepr],
        stages: &[crate::plugin::repr::DeviceStageRepr],
    ) -> PluginResult<Vec<WorkingSetRepr>> {
        let function = GroupFunction::PlanStageWorkingSet;
        self.admit_placement_word(function, device)?;
        shape.admit_placement_shape(function)?;
        crate::plugin::hosting::admit_working_set_artifacts(manifest, metadata, function)?;
        admit_working_set_frame(
            function,
            [artifact_len(manifest), artifact_len(metadata)],
            stages.len(),
        )?;
        if seats == 0 || positions == 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        crate::plugin::repr::admit_precision_plan(plan, function)?;
        crate::plugin::repr::admit_stage_working_set_question(
            device,
            shape.layers,
            stages,
            stages.len(),
        )?;
        let mut encoder = Encoder::with_opcode(Opcode::PlanStageWorkingSet);
        device.encode(&mut encoder);
        shape.encode(&mut encoder);
        encode_working_set_artifact(&mut encoder, manifest);
        encode_working_set_artifact(&mut encoder, metadata);
        encoder.u64(seats);
        encoder.u64(positions);
        encode_precision_list(&mut encoder, plan);
        encoder.usize(stages.len());
        for stage in stages {
            stage.device.encode(&mut encoder);
            encoder.u32(stage.layer_end);
        }
        let expected = stages.len();
        let answers = self.call_with(Opcode::PlanStageWorkingSet, encoder, |decoder| {
            let StageWorkingSets(answers) = StageWorkingSets::decode(decoder)?;
            if answers.len() != expected {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            for answer in &answers {
                answer.admit()?;
            }
            Ok(answers)
        })?;
        for (stage, answer) in stages.iter().zip(&answers) {
            self.hold_device_weights(stage.device, answer)?;
        }
        Ok(answers)
    }

    fn tensor_placement(
        &mut self,
        device: DeviceHandle,
        shape: &ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: ContentHashRepr,
        metadata: Option<(&[u8], ContentHashRepr)>,
        query: &crate::plugin::repr::TensorPlacementQueryRepr,
        plan: &[PrecisionRoleRepr],
    ) -> PluginResult<Vec<crate::plugin::repr::TensorPlacementRepr>> {
        let function = GroupFunction::GetTensorPlacement;
        self.admit_placement_word(function, device)?;
        crate::plugin::hosting::admit_tensor_placement_question(
            shape,
            manifest,
            manifest_hash,
            metadata,
            query,
            plan,
        )?;
        admit_working_set_frame(function, [manifest.len(), artifact_len(metadata)], 0)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetTensorPlacement);
        device.encode(&mut encoder);
        shape.encode(&mut encoder);
        manifest_hash.encode(&mut encoder);
        encoder.slice_u8(manifest);
        encode_working_set_artifact(&mut encoder, metadata);
        query.encode(&mut encoder);
        encode_precision_list(&mut encoder, plan);
        let kv_heads = shape.kv_heads;
        // Admitted again on this side, so a worker that answers another group's ranks is a decode
        // failure and retires this incarnation, as an inadmissible placement report does.
        self.call_with(Opcode::GetTensorPlacement, encoder, |decoder| {
            let TensorPlacementMessage(ranks) = TensorPlacementMessage::decode(decoder)?;
            crate::plugin::repr::admit_tensor_placement(query, kv_heads, &ranks)?;
            Ok(ranks)
        })
    }

    fn streaming_window(
        &mut self,
        device: DeviceHandle,
        shape: &ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: ContentHashRepr,
        slots: u64,
    ) -> PluginResult<StreamingWindowRepr> {
        let function = GroupFunction::StreamingWindowBytes;
        // The placement words' preamble, which is generic in its function: the capability and the
        // phase, the handle, and a device this client opened.
        self.admit_placement_word(function, device)?;
        shape.admit_placement_shape(function)?;
        crate::plugin::hosting::admit_window_manifest(manifest, manifest_hash)?;
        if slots == 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::StreamingWindowBytes);
        device.encode(&mut encoder);
        shape.encode(&mut encoder);
        manifest_hash.encode(&mut encoder);
        encoder.slice_u8(manifest);
        encoder.u64(slots);
        let layers = shape.layers;
        // Admitted again on this side, so a worker that sends a window smaller than its slots is a
        // decode failure and retires this incarnation, as an inadmissible placement report does.
        self.call_with(Opcode::StreamingWindowBytes, encoder, |decoder| {
            let report = StreamingWindowRepr::decode(decoder)?;
            report.admit(slots, layers)?;
            Ok(report)
        })
    }

    fn plan_unit_tiers(
        &mut self,
        device: DeviceHandle,
        shape: &ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: ContentHashRepr,
        profile: &[u32],
    ) -> PluginResult<crate::plugin::repr::UnitTierPlanRepr> {
        let function = GroupFunction::PlanUnitTiers;
        self.admit_placement_word(function, device)?;
        crate::plugin::hosting::admit_unit_plan_question(shape, manifest, manifest_hash, profile)?;
        let mut encoder = Encoder::with_opcode(Opcode::PlanUnitTiers);
        device.encode(&mut encoder);
        shape.encode(&mut encoder);
        manifest_hash.encode(&mut encoder);
        encoder.slice_u8(manifest);
        encoder.slice_u32(profile);
        let counts = profile.len();
        // Admitted again on this side, so a worker that answers a plan for another profile is a
        // decode failure and retires this incarnation.
        self.call_with(Opcode::PlanUnitTiers, encoder, |decoder| {
            let report = crate::plugin::repr::UnitTierPlanRepr::decode(decoder)?;
            report.admit(counts)?;
            Ok(report)
        })
    }

    fn create(&mut self, info: BackendCreateInfo) -> PluginResult<BackendHandle> {
        self.admit_local(GroupFunction::Create)?;
        self.event_registry.reserve_backend()?;
        let mut encoder = Encoder::with_opcode(Opcode::Create);
        info.encode(&mut encoder);
        let handle: BackendHandle = self.call(Opcode::Create, encoder)?;
        self.valid_output(GroupFunction::Create, handle.0)?;
        if let Err(error) = self.event_registry.register_backend(handle, info.security) {
            return self.terminal(Err(error));
        }
        Ok(handle)
    }

    fn destroy(&mut self, backend: BackendHandle) -> PluginResult<()> {
        self.fence(backend.0)?;
        self.event_registry.can_destroy_backend(backend)?;
        let mut encoder = Encoder::with_opcode(Opcode::Destroy);
        backend.encode(&mut encoder);
        let _: Unit = self.call(Opcode::Destroy, encoder)?;
        // Only this backend's records go with it: see the in-process arm, which keeps the same
        // records for the same reason.
        let registry = &self.event_registry;
        self.device_contexts
            .retain(|key, _| registry.holds_device(*key));
        self.closing_devices
            .retain(|key| registry.holds_device(*key));
        self.model_loads
            .retain(|_, owner| registry.holds_device(owner.device));
        self.load_workspaces
            .retain(|load, _| self.model_loads.contains_key(load));
        self.disk_ceilings
            .retain(|load, _| self.model_loads.contains_key(load));
        self.unit_homes
            .retain(|load| self.model_loads.contains_key(load));
        self.models
            .retain(|_, owner| registry.holds_device(owner.device));
        self.workspaces
            .retain(|_, owner| registry.holds_device(owner.device));
        self.sealed_loads
            .retain(|_, model| self.models.contains_key(&(model.0.raw, model.0.generation)));
        self.released_models
            .retain(|model| self.models.contains_key(model));
        self.event_registry.remove_backend(backend);
        Ok(())
    }

    fn open_device(
        &mut self,
        backend: BackendHandle,
        physical_device: u64,
        security: SecurityEnvelope,
    ) -> PluginResult<DeviceHandle> {
        self.admit_local(GroupFunction::OpenDevice)?;
        self.fence(backend.0)?;
        self.event_registry.reserve_device(backend)?;
        Self::reserve_record(
            &mut self.device_contexts,
            MAX_HOST_DEVICE_RECORDS,
            GroupFunction::OpenDevice,
        )?;
        let mut encoder = Encoder::with_opcode(Opcode::OpenDevice);
        backend.encode(&mut encoder);
        encoder.u64(physical_device);
        security.encode(&mut encoder);
        let handle: DeviceHandle = self.call(Opcode::OpenDevice, encoder)?;
        self.valid_output(GroupFunction::OpenDevice, handle.0)?;
        let key = (handle.0.raw, handle.0.generation);
        if self.device_contexts.contains_key(&key) {
            return self.terminal(Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::OpenDevice,
            }));
        }
        self.device_contexts.insert(
            key,
            DeviceContext {
                physical_device,
                security,
                predicates: 0,
            },
        );
        if let Err(error) = self
            .event_registry
            .register_device(handle, backend, security)
        {
            return self.terminal(Err(error));
        }
        Ok(handle)
    }

    fn close_device(&mut self, device: DeviceHandle) -> PluginResult<()> {
        self.fence(device.0)?;
        if !self
            .device_contexts
            .contains_key(&(device.0.raw, device.0.generation))
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::CloseDevice,
            });
        }
        let device_key = (device.0.raw, device.0.generation);
        let active_model_load = self.model_loads.iter().any(|(load, owner)| {
            owner.device == device_key
                && self
                    .load_workspaces
                    .get(load)
                    .and_then(|workspace| {
                        self.workspaces
                            .get(&(workspace.0.raw, workspace.0.generation))
                    })
                    .is_some_and(|workspace| !workspace.released && !workspace.aborted)
        });
        let active_model = self.models.iter().any(|(model, owner)| {
            owner.device == device_key && !self.released_models.contains(model)
        });
        let active_workspace = self.workspaces.values().any(|workspace| {
            workspace.device == device_key && !workspace.released && !workspace.aborted
        });
        if active_model_load || active_model || active_workspace {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::CloseDevice,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        self.event_registry.can_close_device(device)?;
        let mut encoder = Encoder::with_opcode(Opcode::CloseDevice);
        device.encode(&mut encoder);
        let key = (device.0.raw, device.0.generation);
        Self::reserve_fence(&mut self.closing_devices, key)?;
        self.closing_devices.insert(key);
        self.call::<Unit>(Opcode::CloseDevice, encoder)?;
        self.device_contexts.remove(&key);
        self.event_registry.remove_device(device);
        self.closing_devices.remove(&key);
        self.model_loads.retain(|_, owner| owner.device != key);
        self.load_workspaces
            .retain(|load, _| self.model_loads.contains_key(load));
        self.disk_ceilings
            .retain(|load, _| self.model_loads.contains_key(load));
        self.unit_homes
            .retain(|load| self.model_loads.contains_key(load));
        self.workspaces.retain(|_, owner| owner.device != key);
        self.models.retain(|_, owner| owner.device != key);
        self.sealed_loads
            .retain(|_, model| self.models.contains_key(&(model.0.raw, model.0.generation)));
        self.released_models
            .retain(|model| self.models.contains_key(model));
        self.speech_patches
            .retain(|model, _| self.models.contains_key(model));
        // A graph's load-kind records go with the device's other records (TF-P02-080 S3): kept
        // until the device closes, then dropped, so a device reopened takes new graph loads.
        self.graph_workspaces
            .retain(|workspace, _| self.workspaces.contains_key(workspace));
        self.graph_models
            .retain(|model| self.models.contains_key(model));
        Ok(())
    }

    fn destroy_queue(&mut self, queue: QueueHandle) -> PluginResult<()> {
        self.validate_cleanup_handle(GroupFunction::DestroyQueue, queue.0)?;
        self.event_registry.can_destroy_queue(queue)?;
        let mut encoder = Encoder::with_opcode(Opcode::DestroyQueue);
        queue.encode(&mut encoder);
        let result = self
            .cleanup_call::<Unit>(Opcode::DestroyQueue, encoder)
            .map(|Unit| ());
        if result.is_ok() {
            self.event_registry.remove_queue(queue);
        }
        result
    }

    fn query_event(&mut self, event: EventHandle) -> PluginResult<u32> {
        if self.terminal {
            return Err(PluginRefusal::WorkerLost {
                incarnation: self.generation,
            });
        }
        self.admit_local(GroupFunction::QueryEvent)?;
        self.validate_cleanup_handle(GroupFunction::QueryEvent, event.0)?;
        if let Some(value) = self
            .event_registry
            .query(event, GroupFunction::QueryEvent)?
        {
            return Ok(value);
        }
        let mut encoder = Encoder::with_opcode(Opcode::QueryEvent);
        event.encode(&mut encoder);
        let value: u32 = match self.cleanup_call(Opcode::QueryEvent, encoder) {
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::QueryEvent,
            }) => {
                self.event_registry.mark_event_uncertain(event);
                return self.terminal(Err(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::QueryEvent,
                }));
            }
            result => result?,
        };
        if value > 1 {
            self.event_registry.mark_event_uncertain(event);
            return self.terminal(Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::QueryEvent,
            }));
        }
        Ok(value)
    }

    fn wait_event(&mut self, event: EventHandle, timeout_nanoseconds: u64) -> PluginResult<()> {
        self.wait_event_with(event, timeout_nanoseconds, WaitRetention::KeepTerminal)
    }

    fn wait_event_retiring_front(
        &mut self,
        event: EventHandle,
        timeout_nanoseconds: u64,
    ) -> PluginResult<()> {
        self.wait_event_with(event, timeout_nanoseconds, WaitRetention::RetireWithFront)
    }

    fn cancel_event(&mut self, event: EventHandle) -> PluginResult<()> {
        if self.terminal {
            return Err(PluginRefusal::WorkerLost {
                incarnation: self.generation,
            });
        }
        self.admit_local(GroupFunction::CancelEvent)?;
        self.validate_cleanup_handle(GroupFunction::CancelEvent, event.0)?;
        if self
            .event_registry
            .query(event, GroupFunction::CancelEvent)?
            .is_some()
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::CancelEvent,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        let mut encoder = Encoder::with_opcode(Opcode::CancelEvent);
        event.encode(&mut encoder);
        let result = self
            .cleanup_call::<Unit>(Opcode::CancelEvent, encoder)
            .map(|Unit| ());
        if result.is_ok() {
            self.event_registry.mark_cancel_requested(event)?;
        } else if matches!(
            result,
            Err(PluginRefusal::Bridged {
                status: crate::plugin::status::Status::PANIC
                    | crate::plugin::status::Status::DEVICE_LOST,
                ..
            } | PluginRefusal::BridgeProtocol { .. }
                | PluginRefusal::WorkerLost { .. })
        ) {
            self.event_registry.mark_event_uncertain(event);
        }
        result
    }

    fn unload_region(&mut self, executable: ExecutableHandle) -> PluginResult<()> {
        self.validate_cleanup_handle(GroupFunction::UnloadRegion, executable.0)?;
        self.event_registry.can_unload(executable)?;
        let mut encoder = Encoder::with_opcode(Opcode::UnloadRegion);
        executable.encode(&mut encoder);
        let result = self
            .cleanup_call::<Unit>(Opcode::UnloadRegion, encoder)
            .map(|Unit| ());
        if result.is_ok() {
            self.event_registry.remove_executable(executable);
        }
        result
    }

    fn release_state(&mut self, state: StateHandle) -> PluginResult<()> {
        self.validate_cleanup_handle(GroupFunction::ReleaseState, state.0)?;
        self.event_registry.can_release_state(state)?;
        let mut encoder = Encoder::with_opcode(Opcode::ReleaseState);
        state.encode(&mut encoder);
        let result = self
            .cleanup_call::<Unit>(Opcode::ReleaseState, encoder)
            .map(|Unit| ());
        if result.is_ok() {
            self.event_registry.remove_state(state);
        }
        result
    }

    fn close_store(&mut self, store: StoreHandle) -> PluginResult<()> {
        self.validate_cleanup_handle(GroupFunction::CloseStore, store.0)?;
        self.event_registry.can_close_store(store)?;
        let mut encoder = Encoder::with_opcode(Opcode::CloseStore);
        store.encode(&mut encoder);
        let result = self
            .cleanup_call::<Unit>(Opcode::CloseStore, encoder)
            .map(|Unit| ());
        if result.is_ok() {
            self.event_registry.remove_store(store);
        }
        result
    }

    fn capabilities(&mut self, device: DeviceHandle) -> PluginResult<CapabilityBlobRepr> {
        self.fence(device.0)?;
        let mut encoder = Encoder::with_opcode(Opcode::Capabilities);
        device.encode(&mut encoder);
        let mut blob: CapabilityBlobRepr = self.call(Opcode::Capabilities, encoder)?;
        use crate::plugin::groups::CapabilityPredicate;
        // a worker-hosted plugin declares the asynchronous transfers absent: a region is the host's own memory (ABI 54);
        // and graph calls in flight: a call's outputs stay on the worker's device until a collect the bridge has no word
        // for (ABI 67); and chained sampled picks: the bridge carries the chained greedy words only (ABI 70); and side
        // rows behind a chained call: the bridge carries no step that waits on the host (ABI 79); and prompt chunk runs: a
        // run's count crosses on a refusal, which a reply frame does not carry (ABI 72); and lent regions: a lent region is
        // a group 44 region, absent over the bridge (ABI 76). Both words are masked (ABI 87).
        let absent = CapabilityPredicate::PrefixTransferAsync.mask()
            | CapabilityPredicate::TensorGraphAsync.mask()
            | CapabilityPredicate::ChainedSampled.mask()
            | CapabilityPredicate::SideRowsBehind.mask()
            | CapabilityPredicate::PromptChunkRun.mask()
            | CapabilityPredicate::RegionLending.mask();
        blob.set_predicate_bits(blob.predicate_bits() & !absent);
        if let Some(context) = self
            .device_contexts
            .get_mut(&(device.0.raw, device.0.generation))
        {
            context.predicates = blob.predicate_bits();
        }
        Ok(blob)
    }

    fn health(&mut self, device: DeviceHandle) -> PluginResult<HealthRepr> {
        self.fence(device.0)?;
        let mut encoder = Encoder::with_opcode(Opcode::Health);
        device.encode(&mut encoder);
        self.call(Opcode::Health, encoder)
    }

    fn wrong_answer_declaration(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<WrongAnswerDeclaration> {
        self.fence(device.0)?;
        let mut encoder = Encoder::with_opcode(Opcode::WrongAnswerProbes);
        device.encode(&mut encoder);
        self.call(Opcode::WrongAnswerProbes, encoder)
    }

    fn alloc(&mut self, device: DeviceHandle, bytes: u64) -> PluginResult<u64> {
        self.admit_local(GroupFunction::Alloc)?;
        self.fence(device.0)?;
        self.event_registry.reserve_allocation(device)?;
        let mut encoder = Encoder::with_opcode(Opcode::Alloc);
        device.encode(&mut encoder);
        encoder.u64(bytes);
        let allocation = self.call(Opcode::Alloc, encoder)?;
        if allocation == 0 {
            return self.terminal(Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Alloc,
            }));
        }
        if let Err(error) = self.event_registry.register_allocation(device, allocation) {
            return self.terminal(Err(error));
        }
        Ok(allocation)
    }

    fn free(&mut self, device: DeviceHandle, allocation: u64) -> PluginResult<()> {
        self.fence(device.0)?;
        self.event_registry.can_free(device, allocation)?;
        let mut encoder = Encoder::with_opcode(Opcode::Free);
        device.encode(&mut encoder);
        encoder.u64(allocation);
        let _: Unit = self.call(Opcode::Free, encoder)?;
        self.event_registry.remove_allocation(device, allocation);
        Ok(())
    }

    /// **The one lifecycle transition that crosses the socket.**
    ///
    /// Chapter 34's draining contract used to be unreachable in worker-process hosting: the four
    /// transitions were host-side calls in each backend's own module and none of them was an ABI
    /// function, so a plugin in a worker was never told it was draining
    /// (`evidence/TF-P02-028/abi-gaps.md` G3). It is told now, over this.
    fn set_lifecycle_phase(
        &mut self,
        backend: BackendHandle,
        phase: LifecyclePhase,
    ) -> PluginResult<()> {
        self.fence(backend.0)?;
        let mut encoder = Encoder::with_opcode(Opcode::SetLifecyclePhase);
        backend.encode(&mut encoder);
        encoder.u32(phase.as_repr());
        let _: Unit = self.call(Opcode::SetLifecyclePhase, encoder)?;
        Ok(())
    }

    fn copy_from_host(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        offset: u64,
        source: &[u8],
    ) -> PluginResult<EventHandle> {
        self.admit_local(GroupFunction::CopyFromHost)?;
        self.fence(device.0)?;
        let key = EventAllocationKey { device, allocation };
        let security = self
            .event_registry
            .security_for_parent(EventParent::Allocation(key))
            .ok_or(PluginRefusal::MalformedBuffer {
                function: GroupFunction::CopyFromHost,
            })?;
        let reservation = self.event_registry.reserve_event(
            EventParent::Allocation(key),
            security,
            AllocationDependencies::Exact(vec![key]),
            None,
            GroupFunction::CopyFromHost,
        )?;
        let mut encoder = Encoder::with_opcode(Opcode::CopyFromHost);
        device.encode(&mut encoder);
        encoder.u64(allocation);
        encoder.u64(offset);
        encoder.slice_u8(source);
        let handle: EventHandle = match self.call(Opcode::CopyFromHost, encoder) {
            Ok(handle) => handle,
            Err(error) => {
                return self.event_error(
                    reservation,
                    error.clone(),
                    self.terminal || Self::event_uncertain(&error),
                );
            }
        };
        if let Err(error) = self.valid_output(GroupFunction::CopyFromHost, handle.0) {
            return self.event_error(reservation, error, true);
        }
        match self.event_registry.complete_event(
            reservation,
            handle,
            None,
            GroupFunction::CopyFromHost,
        ) {
            Ok(EventCompletion::Inserted(event) | EventCompletion::Duplicate(event, _)) => {
                Ok(event)
            }
            Err(error) => self.event_error(reservation, error, true),
        }
    }

    fn copy_to_host(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        offset: u64,
        destination: &mut [u8],
    ) -> PluginResult<EventHandle> {
        self.admit_local(GroupFunction::CopyToHost)?;
        self.fence(device.0)?;
        let key = EventAllocationKey { device, allocation };
        let security = self
            .event_registry
            .security_for_parent(EventParent::Allocation(key))
            .ok_or(PluginRefusal::MalformedBuffer {
                function: GroupFunction::CopyToHost,
            })?;
        let reservation = self.event_registry.reserve_event(
            EventParent::Allocation(key),
            security,
            AllocationDependencies::Exact(vec![key]),
            None,
            GroupFunction::CopyToHost,
        )?;
        let mut encoder = Encoder::with_opcode(Opcode::CopyToHost);
        device.encode(&mut encoder);
        encoder.u64(allocation);
        encoder.u64(offset);
        encoder.usize(destination.len());
        let reply: HostBytes = match self.call(Opcode::CopyToHost, encoder) {
            Ok(reply) => reply,
            Err(error) => {
                return self.event_error(
                    reservation,
                    error.clone(),
                    self.terminal || Self::event_uncertain(&error),
                );
            }
        };
        // The worker cannot write into this process's buffer, so the bytes come back as a payload
        // and are copied here. A short or long answer is a refusal rather than a partial write:
        // the caller lent a buffer of a stated length and has to be told if it was not filled.
        if reply.bytes.len() != destination.len() {
            return self.event_error(
                reservation,
                PluginRefusal::ExecutionCopyOutOfRange {
                    allocation,
                    offset,
                    length: destination.len() as u64,
                    allocation_length: reply.bytes.len() as u64,
                },
                true,
            );
        }
        if let Err(error) = self.valid_output(GroupFunction::CopyToHost, reply.event.0) {
            return self.event_error(reservation, error, true);
        }
        destination.copy_from_slice(&reply.bytes);
        match self.event_registry.complete_event(
            reservation,
            reply.event,
            None,
            GroupFunction::CopyToHost,
        ) {
            Ok(EventCompletion::Inserted(event) | EventCompletion::Duplicate(event, _)) => {
                Ok(event)
            }
            Err(error) => self.event_error(reservation, error, true),
        }
    }

    fn create_queue(&mut self, device: DeviceHandle, kind: u32) -> PluginResult<QueueHandle> {
        self.admit_local(GroupFunction::CreateQueue)?;
        self.fence(device.0)?;
        self.event_registry.reserve_queue(device)?;
        let mut encoder = Encoder::with_opcode(Opcode::CreateQueue);
        device.encode(&mut encoder);
        encoder.u32(kind);
        let handle: QueueHandle = self.call(Opcode::CreateQueue, encoder)?;
        self.valid_output(GroupFunction::CreateQueue, handle.0)?;
        if let Err(error) = self.event_registry.register_queue(handle, device) {
            return self.terminal(Err(error));
        }
        Ok(handle)
    }

    fn submit(
        &mut self,
        queue: QueueHandle,
        identity: &BackendSubmitIdentity,
        state_read_leases: &[u64],
    ) -> PluginResult<EventHandle> {
        self.admit_local(GroupFunction::Submit)?;
        self.fence(queue.0)?;
        let parent = EventParent::Queue(queue);
        let security = self.event_registry.security_for_parent(parent).ok_or(
            PluginRefusal::MalformedBuffer {
                function: GroupFunction::Submit,
            },
        )?;
        let dedupe = DedupeIdentity::Submit(IdentitySnapshot::new(
            identity,
            state_read_leases,
            GroupFunction::Submit,
        )?);
        if identity.security != security {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::Submit,
                status: crate::plugin::status::Status::DENIED,
            });
        }
        if self
            .event_registry
            .terminal_duplicate(parent, security, &dedupe)
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::Submit,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        if let Some((event, _)) = self.event_registry.live_duplicate(parent, &dedupe) {
            return Ok(event);
        }
        let reservation = self.event_registry.reserve_event(
            parent,
            security,
            AllocationDependencies::Device(self.event_registry.device_for_parent(parent).ok_or(
                PluginRefusal::MalformedBuffer {
                    function: GroupFunction::Submit,
                },
            )?),
            Some(dedupe),
            GroupFunction::Submit,
        )?;
        let message = SubmitIdentityMessage::of(identity, state_read_leases);
        let mut encoder = Encoder::with_opcode(Opcode::Submit);
        queue.encode(&mut encoder);
        message.encode(&mut encoder);
        let handle: EventHandle = match self.call(Opcode::Submit, encoder) {
            Ok(handle) => handle,
            Err(error) => {
                let error = operation_refusal(Opcode::Submit, error);
                return self.event_error(
                    reservation,
                    error.clone(),
                    self.terminal || Self::event_uncertain(&error),
                );
            }
        };
        if let Err(error) = self.valid_output(GroupFunction::Submit, handle.0) {
            return self.event_error(reservation, error, true);
        }
        match self
            .event_registry
            .complete_event(reservation, handle, None, GroupFunction::Submit)
        {
            Ok(EventCompletion::Inserted(event) | EventCompletion::Duplicate(event, _)) => {
                Ok(event)
            }
            Err(error) => self.event_error(reservation, error, true),
        }
    }

    fn compile_region(
        &mut self,
        device: DeviceHandle,
        artifact: &ArtifactRepr,
    ) -> PluginResult<ExecutableHandle> {
        self.admit_local(GroupFunction::CompileRegion)?;
        self.fence(device.0)?;
        self.event_registry.reserve_executable(device)?;
        let bytes = ffi::read_artifact_bytes(GroupFunction::CompileRegion, artifact)?;
        let mut encoder = Encoder::with_opcode(Opcode::CompileRegion);
        device.encode(&mut encoder);
        artifact.hash.encode(&mut encoder);
        encoder.slice_u8(bytes);
        let handle: ExecutableHandle = self.call(Opcode::CompileRegion, encoder)?;
        self.valid_output(GroupFunction::CompileRegion, handle.0)?;
        if let Err(error) = self.event_registry.register_executable(handle, device) {
            return self.terminal(Err(error));
        }
        Ok(handle)
    }

    fn bind(
        &mut self,
        executable: ExecutableHandle,
        info: &BindInfoRepr,
        allocations: &[ExecutionBufferRepr],
    ) -> PluginResult<()> {
        self.fence(executable.0)?;
        let mut with_slices = *info;
        with_slices.allocations = SliceRepr::of(allocations);
        // Checked before it is sent. The rule is the core's, and a rule enforced only on the far
        // side of a socket is a rule the far side can decline to enforce.
        crate::plugin::binding::BindRequest::admit(&with_slices)?;
        let message = BindMessage::of(info, allocations);
        let mut encoder = Encoder::with_opcode(Opcode::Bind);
        executable.encode(&mut encoder);
        message.encode(&mut encoder);
        let _: Unit = self.call(Opcode::Bind, encoder)?;
        Ok(())
    }

    fn execute(
        &mut self,
        executable: ExecutableHandle,
        info: &ExecuteInfoRepr,
        preconditions: &[StateRepresentationRequirementRepr],
        publication_contracts: &[ContentHashRepr],
        state_read_leases: &[u64],
        buffers: ExecutionBuffers<'_>,
    ) -> PluginResult<ExecuteResultRepr> {
        self.admit_local(GroupFunction::Execute)?;
        self.fence(executable.0)?;
        let device = self
            .event_registry
            .device_for_parent(EventParent::Executable(executable))
            .ok_or(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Execute,
            })?;
        let mut with_slices = *info;
        with_slices.exact_preconditions = SliceRepr::of(preconditions);
        with_slices.publication_contracts = SliceRepr::of(publication_contracts);
        with_slices.inputs = SliceRepr::of(buffers.inputs);
        with_slices.outputs = SliceRepr::of(buffers.outputs);
        let request = crate::plugin::binding::ExecuteRequest::admit(&with_slices)?;
        let parent = EventParent::Executable(executable);
        let security = self.event_registry.security_for_parent(parent).ok_or(
            PluginRefusal::MalformedBuffer {
                function: GroupFunction::Execute,
            },
        )?;
        if with_slices.identity.security != security {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::Execute,
                status: crate::plugin::status::Status::DENIED,
            });
        }
        let dedupe = DedupeIdentity::execute(
            &with_slices,
            state_read_leases,
            preconditions,
            publication_contracts,
            buffers.inputs,
            buffers.outputs,
        )?;
        if self
            .event_registry
            .terminal_duplicate(parent, security, &dedupe)
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::Execute,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        if let Some((_, Some(result))) = self.event_registry.live_duplicate(parent, &dedupe) {
            return Ok(result);
        }
        let mut allocations = buffers
            .inputs
            .iter()
            .chain(buffers.outputs.iter())
            .map(|buffer| EventAllocationKey {
                device,
                allocation: buffer.allocation,
            })
            .collect::<Vec<_>>();
        allocations.sort_unstable_by_key(|key| key.allocation);
        allocations.dedup();
        let reservation = self.event_registry.reserve_event(
            parent,
            security,
            AllocationDependencies::Exact(allocations),
            Some(dedupe),
            GroupFunction::Execute,
        )?;
        let message = ExecuteMessage {
            struct_size: info.struct_size,
            identity: SubmitIdentityMessage::of(&info.identity, state_read_leases),
            preconditions: Cow::Borrowed(preconditions),
            publication_contracts: Cow::Borrowed(publication_contracts),
            inputs: Cow::Borrowed(buffers.inputs),
            outputs: Cow::Borrowed(buffers.outputs),
        };
        let mut encoder = Encoder::with_opcode(Opcode::Execute);
        executable.encode(&mut encoder);
        message.encode(&mut encoder);
        let result: ExecuteResultRepr = match self.call(Opcode::Execute, encoder) {
            Ok(result) => result,
            Err(error) => {
                return self.event_error(
                    reservation,
                    error.clone(),
                    self.terminal || Self::event_uncertain(&error),
                );
            }
        };
        if let Err(error) = self.valid_output(GroupFunction::Execute, result.event.0) {
            return self.event_error(reservation, error, true);
        }
        // The same comparison the in-process adapter makes, on the same values: invariant 18 does
        // not become weaker because the plugin is on the other side of a socket.
        if let Err(error) =
            self.terminal(info.identity.security.unchanged(result.observed_security))
        {
            return self.event_error(reservation, error, true);
        }
        if let Err(error) =
            self.terminal(request.confirm_outputs(&result, buffers.offered_output_bytes()))
        {
            return self.event_error(reservation, error, true);
        }
        match self.event_registry.complete_event(
            reservation,
            result.event,
            Some(result),
            GroupFunction::Execute,
        ) {
            Ok(EventCompletion::Inserted(_)) => Ok(result),
            Ok(EventCompletion::Duplicate(_, Some(original))) => Ok(original),
            Ok(EventCompletion::Duplicate(_, None)) => Ok(result),
            Err(error) => self.event_error(reservation, error, true),
        }
    }

    fn materialize_state(
        &mut self,
        device: DeviceHandle,
        requirement: StateRepresentationRequirementRepr,
    ) -> PluginResult<StateHandle> {
        self.admit_local(GroupFunction::MaterializeState)?;
        self.fence(device.0)?;
        self.event_registry.reserve_state(device)?;
        let mut encoder = Encoder::with_opcode(Opcode::MaterializeState);
        device.encode(&mut encoder);
        requirement.encode(&mut encoder);
        let handle: StateHandle = self.call(Opcode::MaterializeState, encoder)?;
        self.valid_output(GroupFunction::MaterializeState, handle.0)?;
        if let Err(error) = self.event_registry.register_state(handle, device) {
            return self.terminal(Err(error));
        }
        Ok(handle)
    }

    fn maintenance_commit(
        &mut self,
        state: StateHandle,
        info: &MaintenanceCommitInfoRepr,
        transitions: &[StateTransitionRepr],
    ) -> PluginResult<EventHandle> {
        self.admit_local(GroupFunction::MaintenanceCommit)?;
        self.fence(state.0)?;
        let parent = EventParent::State(state);
        let security = self.event_registry.security_for_parent(parent).ok_or(
            PluginRefusal::MalformedBuffer {
                function: GroupFunction::MaintenanceCommit,
            },
        )?;
        let device = self.event_registry.device_for_parent(parent).ok_or(
            PluginRefusal::MalformedBuffer {
                function: GroupFunction::MaintenanceCommit,
            },
        )?;
        if info.security != security {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::MaintenanceCommit,
                status: crate::plugin::status::Status::DENIED,
            });
        }
        let reservation = self.event_registry.reserve_event(
            parent,
            security,
            AllocationDependencies::Device(device),
            None,
            GroupFunction::MaintenanceCommit,
        )?;
        let message = MaintenanceMessage {
            struct_size: info.struct_size,
            transitions: Cow::Borrowed(transitions),
            safe_point: info.safe_point,
            security: info.security,
        };
        let mut encoder = Encoder::with_opcode(Opcode::MaintenanceCommit);
        state.encode(&mut encoder);
        message.encode(&mut encoder);
        let handle: EventHandle = match self.call(Opcode::MaintenanceCommit, encoder) {
            Ok(handle) => handle,
            Err(error) => {
                return self.event_error(
                    reservation,
                    error.clone(),
                    self.terminal || Self::event_uncertain(&error),
                );
            }
        };
        if let Err(error) = self.valid_output(GroupFunction::MaintenanceCommit, handle.0) {
            return self.event_error(reservation, error, true);
        }
        match self.event_registry.complete_event(
            reservation,
            handle,
            None,
            GroupFunction::MaintenanceCommit,
        ) {
            Ok(EventCompletion::Inserted(event) | EventCompletion::Duplicate(event, _)) => {
                Ok(event)
            }
            Err(error) => self.event_error(reservation, error, true),
        }
    }

    fn prefetch_blocks(
        &mut self,
        state: StateHandle,
        range: BlockRangeRepr,
    ) -> PluginResult<AsyncStateOutcome> {
        self.admit_local(GroupFunction::PrefetchBlocks)?;
        self.fence(state.0)?;
        let parent = EventParent::State(state);
        let security = self.event_registry.security_for_parent(parent).ok_or(
            PluginRefusal::MalformedBuffer {
                function: GroupFunction::PrefetchBlocks,
            },
        )?;
        let device = self.event_registry.device_for_parent(parent).ok_or(
            PluginRefusal::MalformedBuffer {
                function: GroupFunction::PrefetchBlocks,
            },
        )?;
        let reservation = self.event_registry.reserve_event(
            parent,
            security,
            AllocationDependencies::Device(device),
            None,
            GroupFunction::PrefetchBlocks,
        )?;
        let mut encoder = Encoder::with_opcode(Opcode::PrefetchBlocks);
        state.encode(&mut encoder);
        range.encode(&mut encoder);
        let message: AsyncStateMessage = match self.call(Opcode::PrefetchBlocks, encoder) {
            Ok(message) => message,
            Err(error) => {
                return self.event_error(
                    reservation,
                    error.clone(),
                    self.terminal || Self::event_uncertain(&error),
                );
            }
        };
        let outcome = AsyncStateOutcome {
            event: message.event,
            block_replica_leases: message.block_replica_leases,
            representation_generation_lease: message.representation_generation_lease,
        };
        let outcome = match outcome.admit() {
            Ok(outcome) => outcome,
            Err(error) => return self.event_error(reservation, error, true),
        };
        if let Err(error) = self.valid_output(GroupFunction::PrefetchBlocks, outcome.event.0) {
            return self.event_error(reservation, error, true);
        }
        match self.event_registry.complete_event(
            reservation,
            outcome.event,
            None,
            GroupFunction::PrefetchBlocks,
        ) {
            Ok(EventCompletion::Inserted(_) | EventCompletion::Duplicate(_, _)) => Ok(outcome),
            Err(error) => self.event_error(reservation, error, true),
        }
    }

    fn open_store(&mut self, device: DeviceHandle, store: u64) -> PluginResult<StoreHandle> {
        self.admit_local(GroupFunction::OpenStore)?;
        self.fence(device.0)?;
        self.event_registry.reserve_store(device)?;
        let mut encoder = Encoder::with_opcode(Opcode::OpenStore);
        device.encode(&mut encoder);
        encoder.u64(store);
        let handle: StoreHandle = self.call(Opcode::OpenStore, encoder)?;
        self.valid_output(GroupFunction::OpenStore, handle.0)?;
        if let Err(error) = self.event_registry.register_store(handle, device) {
            return self.terminal(Err(error));
        }
        Ok(handle)
    }

    fn durability_proof(
        &mut self,
        store: StoreHandle,
        manifest: ContentHashRepr,
    ) -> PluginResult<DurabilityProofRepr> {
        self.fence(store.0)?;
        let mut encoder = Encoder::with_opcode(Opcode::DurabilityProof);
        store.encode(&mut encoder);
        manifest.encode(&mut encoder);
        let answer: DurabilityProofRepr = self.call(Opcode::DurabilityProof, encoder)?;
        if answer.is_present == 0 {
            return self.terminal(Err(PluginRefusal::DurabilityProofMissing));
        }
        if answer.manifest_hash != manifest {
            return self.terminal(Err(PluginRefusal::DurabilityProofForAnotherManifest));
        }
        Ok(answer)
    }

    fn recovery_position(
        &mut self,
        backend: BackendHandle,
    ) -> PluginResult<RecoveryDomainPositionRepr> {
        self.fence(backend.0)?;
        let mut encoder = Encoder::with_opcode(Opcode::RecoveryPosition);
        backend.encode(&mut encoder);
        let answer: RecoveryDomainPositionRepr = self.call(Opcode::RecoveryPosition, encoder)?;
        if answer.is_attested == 0 {
            return self.terminal(Err(PluginRefusal::ProcessClockAcrossBoundary));
        }
        Ok(answer)
    }

    fn recoverable_incarnations(&mut self, backend: BackendHandle) -> PluginResult<Vec<u64>> {
        self.fence(backend.0)?;
        let mut encoder = Encoder::with_opcode(Opcode::RecoverableIncarnations);
        backend.encode(&mut encoder);
        let list: IncarnationList = self.call(Opcode::RecoverableIncarnations, encoder)?;
        self.terminal(Ok(list.0))
    }

    fn operation_capability(
        &mut self,
        backend: BackendHandle,
        operation_kind: u32,
    ) -> PluginResult<AttemptRecoveryOperationCapabilityRepr> {
        self.fence(backend.0)?;
        let mut encoder = Encoder::with_opcode(Opcode::OperationCapability);
        backend.encode(&mut encoder);
        encoder.u32(operation_kind);
        self.call(Opcode::OperationCapability, encoder)
    }

    fn query_attempt_status(
        &mut self,
        backend: BackendHandle,
        key: &OperationAttemptKeyRepr,
    ) -> PluginResult<BackendAttemptStatusRepr> {
        self.fence(backend.0)?;
        let mut encoder = Encoder::with_opcode(Opcode::QueryAttemptStatus);
        backend.encode(&mut encoder);
        key.encode(&mut encoder);
        let answer: BackendAttemptStatusRepr = self.call(Opcode::QueryAttemptStatus, encoder)?;
        self.terminal(BackendAttemptStatusRepr::admit_tag(answer.tag))?;
        Ok(answer)
    }

    fn dispatch_deduplicated(
        &mut self,
        backend: BackendHandle,
        key: &OperationAttemptKeyRepr,
        identity: &BackendSubmitIdentity,
        state_read_leases: &[u64],
    ) -> PluginResult<EventHandle> {
        self.admit_local(GroupFunction::DispatchDeduplicated)?;
        self.fence(backend.0)?;
        // The same gate the in-process adapter applies, on the same declaration: a rule that held
        // only on one side of the socket would make the two hosting modes different contracts.
        let parent = EventParent::Backend(backend);
        let security = self.event_registry.security_for_parent(parent).ok_or(
            PluginRefusal::MalformedBuffer {
                function: GroupFunction::DispatchDeduplicated,
            },
        )?;
        let dedupe = DedupeIdentity::Dispatch {
            key: *key,
            identity: IdentitySnapshot::new(
                identity,
                state_read_leases,
                GroupFunction::DispatchDeduplicated,
            )?,
        };
        if identity.security != security {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::DispatchDeduplicated,
                status: crate::plugin::status::Status::DENIED,
            });
        }
        if self
            .event_registry
            .terminal_duplicate(parent, security, &dedupe)
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::DispatchDeduplicated,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        if let Some((event, _)) = self.event_registry.live_duplicate(parent, &dedupe) {
            return Ok(event);
        }
        self.admit_dedupe_kind(backend, key.operation_kind)?;
        let reservation = self.event_registry.reserve_event(
            parent,
            security,
            AllocationDependencies::Backend(backend),
            Some(dedupe),
            GroupFunction::DispatchDeduplicated,
        )?;
        let message = SubmitIdentityMessage::of(identity, state_read_leases);
        let mut encoder = Encoder::with_opcode(Opcode::DispatchDeduplicated);
        backend.encode(&mut encoder);
        key.encode(&mut encoder);
        message.encode(&mut encoder);
        let handle: EventHandle = match self.call(Opcode::DispatchDeduplicated, encoder) {
            Ok(handle) => handle,
            Err(error) => {
                return self.event_error(
                    reservation,
                    error.clone(),
                    self.terminal || Self::event_uncertain(&error),
                );
            }
        };
        if let Err(error) = self.valid_output(GroupFunction::DispatchDeduplicated, handle.0) {
            return self.event_error(reservation, error, true);
        }
        match self.event_registry.complete_event(
            reservation,
            handle,
            None,
            GroupFunction::DispatchDeduplicated,
        ) {
            Ok(EventCompletion::Inserted(event) | EventCompletion::Duplicate(event, _)) => {
                Ok(event)
            }
            Err(error) => self.event_error(reservation, error, true),
        }
    }
}

impl<S: Read + Write> TrustedModelTransport for BridgeClient<S> {
    fn install_source_parent(
        &mut self,
        device: DeviceHandle,
        endpoint: &SourceParentEndpoint,
        context: &SourceOperationContext,
        original_reply: &mut Option<SourceParentInstallReply>,
    ) -> PluginResult<()> {
        let function = GroupFunction::InstallSourceParent;
        self.admit_placement_word(function, device)?;
        endpoint.admit_for_installation(context, function)?;
        if original_reply.is_some()
            || self
                .source_installations
                .iter()
                .flatten()
                .any(|original| original.device == device)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        let index = self
            .source_installations
            .iter()
            .position(Option::is_none)
            .ok_or(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::BUSY,
            })?;
        let Some(slot) = self.source_installations.get_mut(index) else {
            return Err(PluginRefusal::StatePoisoned);
        };
        *slot = Some(SourceWorkerInstallation::holding(
            device,
            *context,
            self.generation,
        ));
        let original = slot.as_mut().ok_or(PluginRefusal::StatePoisoned)?;
        if let Err(cause) = original.exchange(&mut self.stream) {
            return Err(self.lost(cause));
        }
        let Some(payload) = original.reply.get(..original.reply_read) else {
            original.first_protocol = Some(BridgeDefect::LengthPastFrame);
            return Err(self.lost(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            }));
        };
        let answer = decode_reply_disposition_with(payload, |decoder| {
            let raw = SourceInstallationAnswer::decode(decoder)?;
            let acknowledged = raw.context;
            let status = crate::plugin::status::Status(raw.status);
            *original_reply = Some(SourceParentInstallReply::Returned(status));
            if acknowledged != original.context {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            acknowledged.admit_installation(function)?;
            let _ = status.name()?;
            Ok(status)
        });
        match answer.result {
            Ok(status) => {
                original.acknowledged = status.is_ok() && !answer.terminal;
                if answer.terminal {
                    self.terminal = true;
                    return Err(PluginRefusal::WorkerLost {
                        incarnation: self.generation,
                    });
                }
                if !status.is_ok() {
                    self.terminal = true;
                }
                Ok(())
            }
            Err(cause) => Err(self.lost(operation_refusal(Opcode::InstallSourceParent, cause))),
        }
    }

    fn get_model_load_capability(
        &mut self,
        device: DeviceHandle,
        profile: ProfileRefRepr,
        source_context: &SourceOperationContext,
    ) -> PluginResult<ModelArtifactLoadCapabilityRepr> {
        self.fence(device.0)?;
        source_context.admit_operation(GroupFunction::GetModelLoadCapability)?;
        profile.admit().map_err(|error| match error {
            PluginRefusal::MalformedBuffer { .. } => PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetModelLoadCapability,
            },
            other => other,
        })?;
        if !self
            .device_contexts
            .contains_key(&(device.0.raw, device.0.generation))
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetModelLoadCapability,
            });
        }
        let mut encoder = Encoder::with_opcode(Opcode::GetModelLoadCapability);
        device.encode(&mut encoder);
        profile.encode(&mut encoder);
        source_context.encode(&mut encoder);
        let answer: ModelArtifactLoadCapabilityRepr =
            self.call(Opcode::GetModelLoadCapability, encoder)?;
        answer
            .validate(&profile)
            .map_err(|error| self.lost(error))?;
        Ok(answer)
    }
    fn begin_model_load(
        &mut self,
        device: DeviceHandle,
        context: &ModelLoadContextRepr,
        manifest_bytes: &[u8],
        artifact_hash: ContentHashRepr,
        snapshot: &ModelSnapshotRepr,
        policy: &WorkspacePolicyRepr,
        original_reply: &mut Option<crate::plugin::hosting::SourceModelBeginReply>,
    ) -> PluginResult<ModelLoadWorkspacePairRepr> {
        self.fence(device.0)?;
        if original_reply.is_some() {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            });
        }
        context.admit(GroupFunction::BeginModelLoad)?;
        snapshot.admit()?;
        policy.admit()?;
        artifact_hash
            .to_hash()
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            })?;
        self.device_owner(device, context.security, GroupFunction::BeginModelLoad)?;
        let device_key = (device.0.raw, device.0.generation);
        let device_context = self.device_contexts.get(&device_key).copied().ok_or(
            PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            },
        )?;
        if self.closing_devices.contains(&device_key) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            });
        }
        if context.device_incarnation != device.0.generation {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            });
        }
        if manifest_bytes.len() > 64 * 1024 * 1024 {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            });
        }
        Self::reserve_fence(&mut self.closing_devices, device_key)?;
        self.make_room(true);
        Self::reserve_record(
            &mut self.model_loads,
            MAX_HOST_MODEL_RECORDS,
            GroupFunction::BeginModelLoad,
        )?;
        Self::reserve_record(
            &mut self.load_workspaces,
            MAX_HOST_MODEL_RECORDS,
            GroupFunction::BeginModelLoad,
        )?;
        Self::reserve_record(
            &mut self.workspaces,
            MAX_HOST_MODEL_RECORDS,
            GroupFunction::BeginModelLoad,
        )?;
        self.closing_devices.insert(device_key);
        let mut encoder = Encoder::with_opcode(Opcode::BeginModelLoad);
        device.encode(&mut encoder);
        context.encode(&mut encoder);
        artifact_hash.encode(&mut encoder);
        encoder.slice_u8(manifest_bytes);
        snapshot.encode(&mut encoder);
        policy.encode(&mut encoder);
        *original_reply = Some(crate::plugin::hosting::SourceModelBeginReply::entered());
        let pair: ModelLoadWorkspacePairRepr =
            match self.call_with(Opcode::BeginModelLoad, encoder, |decoder| {
                let pair = ModelLoadWorkspacePairRepr::decode(decoder)?;
                if let Some(original) = original_reply.as_mut() {
                    original.output = pair;
                    original.completion =
                        crate::plugin::hosting::SourceModelBeginCompletion::Returned(
                            crate::plugin::status::Status::OK,
                        );
                }
                Ok(pair)
            }) {
                Ok(handle) => handle,
                Err(error) => {
                    match &error {
                        PluginRefusal::Bridged { status, .. }
                        | PluginRefusal::PluginRefused { status, .. }
                            if !uncertain_model_load_reply(Opcode::BeginModelLoad, &error) =>
                        {
                            if let Some(original) = original_reply.as_mut() {
                                original.completion =
                                    crate::plugin::hosting::SourceModelBeginCompletion::Returned(
                                        *status,
                                    );
                            }
                        }
                        _ => {}
                    }
                    if !self.terminal {
                        self.closing_devices.remove(&device_key);
                    }
                    return Err(error);
                }
            };
        if pair.admit().is_err()
            || pair.load.0.generation != self.generation
            || pair.workspace.0.generation != self.generation
        {
            return self.terminal(Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            }));
        }
        if self
            .model_loads
            .contains_key(&(pair.load.0.raw, pair.load.0.generation))
            || self
                .load_workspaces
                .contains_key(&(pair.load.0.raw, pair.load.0.generation))
            || self
                .workspaces
                .contains_key(&(pair.workspace.0.raw, pair.workspace.0.generation))
            || self
                .reclaimed
                .contains_key(&(KIND_LOAD, pair.load.0.raw, pair.load.0.generation))
            || self.reclaimed.contains_key(&(
                KIND_WORKSPACE,
                pair.workspace.0.raw,
                pair.workspace.0.generation,
            ))
        {
            return self.terminal(Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            }));
        }
        self.model_loads.insert(
            (pair.load.0.raw, pair.load.0.generation),
            ModelOwner {
                device: (device.0.raw, device.0.generation),
                physical_device: device_context.physical_device,
                security: context.security,
            },
        );
        self.load_workspaces
            .insert((pair.load.0.raw, pair.load.0.generation), pair.workspace);
        self.workspaces.insert(
            (pair.workspace.0.raw, pair.workspace.0.generation),
            WorkspaceOwner {
                model: (0, 0),
                device: (device.0.raw, device.0.generation),
                security: context.security,
                released: false,
                aborted: false,
            },
        );
        self.closing_devices.remove(&device_key);
        Ok(pair)
    }
    fn write_model_chunk(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        component: u32,
        offset: u64,
        bytes: &[u8],
        chunk_hash: ContentHashRepr,
    ) -> PluginResult<()> {
        self.fence(load.0)?;
        context.admit(GroupFunction::WriteModelChunk)?;
        self.load_owner(load, context, GroupFunction::WriteModelChunk)?;
        chunk_hash
            .to_hash()
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::WriteModelChunk,
            })?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::WriteModelChunk,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if bytes.is_empty()
            || bytes.len() > ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES as usize
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::WriteModelChunk,
            });
        }
        // **Staged exactly** (S4d E2), as a graph load's other large frame.
        self.release_frames();
        let mut encoder = Encoder::exact(
            Opcode::WriteModelChunk,
            write_model_chunk_request_bytes(bytes.len() as u64),
        );
        load.encode(&mut encoder);
        context.encode(&mut encoder);
        encoder.u32(component);
        encoder.u64(offset);
        encoder.slice_u8(bytes);
        chunk_hash.encode(&mut encoder);
        let _: Unit = self.call_staged(
            Opcode::WriteModelChunk,
            encoder,
            GRAPH_LOAD_REPLY_BYTES,
            Unit::decode,
        )?;
        Ok(())
    }

    fn set_weight_tiers(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        tiers: &WeightTiersRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::SetWeightTiers;
        self.fence(load.0)?;
        self.admit_local(function)?;
        context.admit(function)?;
        self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        tiers.admit()?;
        let mut encoder = Encoder::with_opcode(Opcode::SetWeightTiers);
        load.encode(&mut encoder);
        context.encode(&mut encoder);
        tiers.encode(&mut encoder);
        let _: Unit = self.call(Opcode::SetWeightTiers, encoder)?;
        // Recorded once the worker answered that the backend took them, as the in-process adapter
        // records them: a refused load streams nothing.
        self.disk_ceilings.insert(load_key, tiers.disk_bytes);
        Ok(())
    }

    fn set_disk_directory(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        directory: &DiskDirectoryRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::SetDiskDirectory;
        self.fence(load.0)?;
        self.admit_local(function)?;
        context.admit(function)?;
        self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        directory.admit()?;
        let mut encoder = Encoder::with_opcode(Opcode::SetDiskDirectory);
        load.encode(&mut encoder);
        context.encode(&mut encoder);
        directory.encode(&mut encoder);
        let _: Unit = self.call(Opcode::SetDiskDirectory, encoder)?;
        Ok(())
    }

    fn set_unit_homes(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        homes: &crate::plugin::repr::UnitHomesRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::SetUnitHomes;
        self.fence(load.0)?;
        self.admit_local(function)?;
        context.admit(function)?;
        self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        homes.admit()?;
        let mut encoder = Encoder::with_opcode(Opcode::SetUnitHomes);
        load.encode(&mut encoder);
        context.encode(&mut encoder);
        homes.encode(&mut encoder);
        let _: Unit = self.call(Opcode::SetUnitHomes, encoder)?;
        // Recorded once the worker answered that the backend took them, as the in-process adapter
        // records them: a refused load places nothing by unit.
        self.unit_homes.insert(load_key);
        Ok(())
    }

    fn span_model(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        stages: &[crate::plugin::repr::DeviceStageRepr],
    ) -> PluginResult<()> {
        let function = GroupFunction::SpanModel;
        self.fence(load.0)?;
        self.admit_local(function)?;
        context.admit(function)?;
        self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        // **Admitted here before a byte is sent**, by the rule the worker's adapter holds it to
        // again: the list, then every stage device as one this caller opened under the envelope.
        crate::plugin::repr::admit_device_span(stages)?;
        for stage in stages {
            self.device_owner(stage.device, context.security, function)?;
        }
        let mut encoder = Encoder::with_opcode(Opcode::SpanModel);
        load.encode(&mut encoder);
        context.encode(&mut encoder);
        encoder.usize(stages.len());
        for stage in stages {
            stage.device.encode(&mut encoder);
            encoder.u32(stage.layer_end);
        }
        let _: Unit = self.call(Opcode::SpanModel, encoder)?;
        Ok(())
    }

    fn share_graph_weights(
        &mut self,
        load: ModelLoadHandle,
        from: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::ShareGraphWeights;
        self.fence(load.0)?;
        self.fence(from.0)?;
        self.admit_local(function)?;
        context.admit(function)?;
        let owner = self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        let model_key = (from.0.raw, from.0.generation);
        let source = self.model_owner(from, context, function)?;
        let workspace = self
            .load_workspaces
            .get(&load_key)
            .copied()
            .ok_or(PluginRefusal::MalformedBuffer { function })?;
        let workspace_key = (workspace.0.raw, workspace.0.generation);
        if self
            .workspaces
            .get(&workspace_key)
            .is_some_and(|workspace| workspace.released || workspace.aborted)
            || self.released_models.contains(&model_key)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        // Both name graph loads of this caller's one device: the plugin checks the span itself.
        if owner.device != source.device
            || !self.graph_workspaces.contains_key(&workspace_key)
            || !self.graph_models.contains(&model_key)
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::ShareGraphWeights);
        load.encode(&mut encoder);
        from.encode(&mut encoder);
        context.encode(&mut encoder);
        let _: Unit = self.call(Opcode::ShareGraphWeights, encoder)?;
        Ok(())
    }

    fn set_precision_plan(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        plan: &[PrecisionRoleRepr],
        answer: &mut [PrecisionRoleRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::SetPrecisionPlan;
        self.fence(load.0)?;
        self.admit_local(function)?;
        context.admit(function)?;
        self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        // **Admitted here before a byte is sent**, by the rule the worker's adapter holds it to
        // again, with a destination of exactly the request's length.
        crate::plugin::repr::admit_precision_plan(plan, function)?;
        if answer.len() != plan.len() {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::SetPrecisionPlan);
        load.encode(&mut encoder);
        context.encode(&mut encoder);
        encode_precision_list(&mut encoder, plan);
        let PrecisionPlanAnswerMessage(answered, arena) =
            self.call(Opcode::SetPrecisionPlan, encoder)?;
        // a graph load's seats, for the arena the answer carries (ABI 69); any other load answers zero
        let graph_seats = self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.graph_workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .map(|record| record.seats);
        if crate::plugin::repr::admit_precision_answer(plan, &answered, function).is_err()
            || crate::plugin::graph::admit_planned_arena(arena, graph_seats, function).is_err()
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        answer.copy_from_slice(&answered);
        Ok(arena)
    }

    fn span_tensor(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        ranks: &[crate::plugin::repr::TensorRankRepr],
    ) -> PluginResult<()> {
        let function = GroupFunction::SpanTensor;
        self.fence(load.0)?;
        self.admit_local(function)?;
        context.admit(function)?;
        self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        // **Admitted here before a byte is sent**, by the rule the worker's adapter holds it to
        // again: the list, then every rank's device as one this caller opened under the envelope.
        crate::plugin::repr::admit_tensor_span(ranks)?;
        for rank in ranks {
            self.device_owner(rank.device, context.security, function)?;
        }
        let mut encoder = Encoder::with_opcode(Opcode::SpanTensor);
        load.encode(&mut encoder);
        context.encode(&mut encoder);
        encode_tensor_list(&mut encoder, ranks);
        let _: Unit = self.call(Opcode::SpanTensor, encoder)?;
        Ok(())
    }
    fn join_tensor_group(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        member: &crate::plugin::repr::TensorMemberRepr,
        ranks: &[crate::plugin::repr::TensorRankRepr],
    ) -> PluginResult<()> {
        let function = GroupFunction::JoinTensorGroup;
        self.fence(load.0)?;
        self.admit_local(function)?;
        context.admit(function)?;
        self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        // **Admitted here before a byte is sent**, by the rule the worker's adapter holds it to
        // again: the member and its list, then every listed device as one this caller opened
        // under the envelope.
        crate::plugin::repr::admit_tensor_member(member, ranks)?;
        for rank in ranks {
            self.device_owner(rank.device, context.security, function)?;
        }
        let mut encoder = Encoder::with_opcode(Opcode::JoinTensorGroup);
        load.encode(&mut encoder);
        context.encode(&mut encoder);
        member.encode(&mut encoder);
        encode_tensor_list(&mut encoder, ranks);
        let _: Unit = self.call(Opcode::JoinTensorGroup, encoder)?;
        Ok(())
    }
    fn seal_model(
        &mut self,
        load: ModelLoadHandle,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<ModelHandle> {
        self.fence(load.0)?;
        context.admit(GroupFunction::SealModel)?;
        let owner = self.load_owner(load, context, GroupFunction::SealModel)?;
        let load_key = (load.0.raw, load.0.generation);
        if self.load_workspaces.get(&load_key).copied() != Some(workspace) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SealModel,
            });
        }
        if self
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .is_some_and(|workspace_owner| workspace_owner.released)
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::SealModel,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .is_some_and(|workspace_owner| workspace_owner.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::SealModel,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self.closing_devices.contains(&owner.device) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SealModel,
            });
        }
        if let Some(model) = self.sealed_loads.get(&load_key).copied() {
            if self
                .released_models
                .contains(&(model.0.raw, model.0.generation))
            {
                return Err(PluginRefusal::PluginRefused {
                    function: GroupFunction::SealModel,
                    status: crate::plugin::status::Status::ALREADY_RELEASED,
                });
            }
            return Ok(model);
        }
        Self::reserve_record(
            &mut self.models,
            MAX_HOST_MODEL_RECORDS,
            GroupFunction::SealModel,
        )?;
        Self::reserve_record(
            &mut self.sealed_loads,
            MAX_HOST_MODEL_RECORDS,
            GroupFunction::SealModel,
        )?;
        let mut encoder = Encoder::with_opcode(Opcode::SealModel);
        load.encode(&mut encoder);
        workspace.encode(&mut encoder);
        context.encode(&mut encoder);
        Self::reserve_fence(&mut self.closing_devices, owner.device)?;
        self.closing_devices.insert(owner.device);
        let handle: ModelHandle = match self.call(Opcode::SealModel, encoder) {
            Ok(handle) => handle,
            Err(error) => {
                if !self.terminal {
                    self.closing_devices.remove(&owner.device);
                }
                return Err(error);
            }
        };
        self.valid_output(GroupFunction::SealModel, handle.0)?;
        if self
            .models
            .contains_key(&(handle.0.raw, handle.0.generation))
            || self
                .reclaimed
                .contains_key(&(KIND_MODEL, handle.0.raw, handle.0.generation))
        {
            return self.terminal(Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SealModel,
            }));
        }
        self.models
            .insert((handle.0.raw, handle.0.generation), owner);
        if let Some(workspace_owner) = self
            .workspaces
            .get_mut(&(workspace.0.raw, workspace.0.generation))
        {
            workspace_owner.model = (handle.0.raw, handle.0.generation);
        }
        if self
            .graph_workspaces
            .contains_key(&(workspace.0.raw, workspace.0.generation))
        {
            self.graph_models
                .insert((handle.0.raw, handle.0.generation));
        }
        self.sealed_loads.insert(load_key, handle);
        self.closing_devices.remove(&owner.device);
        Ok(handle)
    }
    fn abort_model_load(
        &mut self,
        load: ModelLoadHandle,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<()> {
        self.fence(load.0)?;
        context.admit(GroupFunction::AbortModelLoad)?;
        let load_key = (load.0.raw, load.0.generation);
        if !self.model_loads.contains_key(&load_key) {
            // a load whose family was reclaimed, with the workspace it was begun with: an abort that took effect replays `Ok`, any other end of it
            // is released
            let kinded = (KIND_LOAD, load_key.0, load_key.1);
            let workspace_kinded = (KIND_WORKSPACE, workspace.0.raw, workspace.0.generation);
            if !self.reclaimed.contains_key(&workspace_kinded) {
                return Err(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::AbortModelLoad,
                });
            }
            return match self.unknown_handle(kinded, context, GroupFunction::AbortModelLoad) {
                PluginRefusal::PluginRefused { .. }
                    if self.reclaimed.get(&kinded).is_some_and(|held| held.aborted) =>
                {
                    Ok(())
                }
                refusal => Err(refusal),
            };
        }
        self.load_owner(load, context, GroupFunction::AbortModelLoad)?;
        if self
            .load_workspaces
            .get(&(load.0.raw, load.0.generation))
            .copied()
            != Some(workspace)
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::AbortModelLoad,
            });
        }
        if self
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .is_some_and(|workspace_owner| workspace_owner.released)
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::AbortModelLoad,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .is_some_and(|workspace_owner| workspace_owner.aborted)
        {
            return Ok(());
        }
        let mut encoder = Encoder::with_opcode(Opcode::AbortModelLoad);
        load.encode(&mut encoder);
        workspace.encode(&mut encoder);
        context.encode(&mut encoder);
        let _: Unit = self.call(Opcode::AbortModelLoad, encoder)?;
        if let Some(workspace_owner) = self
            .workspaces
            .get_mut(&(workspace.0.raw, workspace.0.generation))
        {
            workspace_owner.aborted = true;
        }
        Ok(())
    }
    fn release_model(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<()> {
        self.fence(model.0)?;
        context.admit(GroupFunction::ReleaseModel)?;
        if !self.models.contains_key(&(model.0.raw, model.0.generation)) {
            return Err(self.unknown_handle(
                (KIND_MODEL, model.0.raw, model.0.generation),
                context,
                GroupFunction::ReleaseModel,
            ));
        }
        self.model_owner(model, context, GroupFunction::ReleaseModel)?;
        let model_key = (model.0.raw, model.0.generation);
        if self
            .workspaces
            .values()
            .any(|workspace| workspace.model == model_key && !workspace.released)
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::ReleaseModel,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        Self::reserve_released_model(&mut self.released_models, model_key)?;
        if self.released_models.contains(&model_key) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::ReleaseModel,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        let mut encoder = Encoder::with_opcode(Opcode::ReleaseModel);
        model.encode(&mut encoder);
        context.encode(&mut encoder);
        match self.call(Opcode::ReleaseModel, encoder) {
            Ok(Unit) => {
                self.released_models.insert(model_key);
                Ok(())
            }
            Err(error) => Err(error),
        }
    }
    fn get_voice(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<crate::plugin::repr::VoiceInfoRepr> {
        let function = GroupFunction::GetVoice;
        if model.0.is_null() {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.fence(model.0)?;
        context.admit(function)?;
        self.model_owner(model, context, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetVoice);
        model.encode(&mut encoder);
        context.encode(&mut encoder);
        let answer: crate::plugin::repr::VoiceInfoRepr = self.call(Opcode::GetVoice, encoder)?;
        // Held to the one rule the in-process adapter holds it to.
        answer.admit().map_err(|error| self.lost(error))?;
        Ok(answer)
    }

    fn synthesize_rows(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        requests: &[crate::plugin::repr::SynthesisInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> PluginResult<Vec<crate::plugin::repr::SynthesisAnswerRepr>> {
        let function = GroupFunction::SynthesizeRows;
        if model.0.is_null() {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.fence(model.0)?;
        context.admit(function)?;
        self.model_owner(model, context, function)?;
        let info = self.get_voice(model, context)?;
        let lengths: Vec<usize> = destinations.iter().map(|d| d.len()).collect();
        let bounds =
            crate::plugin::hosting::admit_synthesize_rows_request(&info, requests, &lengths)?;
        // The reply is bounded against the frame before the request is sent (ADR-0012).
        if !synthesis_rows_reply_fits(&lengths) {
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
        }
        let mut encoder = Encoder::with_opcode(Opcode::SynthesizeRows);
        model.encode(&mut encoder);
        context.encode(&mut encoder);
        encoder.usize(requests.len());
        for (request, length) in requests.iter().zip(&lengths) {
            encoder.slice_u32(request.ids);
            encoder.u32(request.noise_scale.to_bits());
            encoder.u32(request.length_scale.to_bits());
            encoder.u32(request.noise_w.to_bits());
            encoder.u64(request.seed);
            encoder.usize(*length);
        }
        let answer: SynthesisRowsMessage = self.call(Opcode::SynthesizeRows, encoder)?;
        if answer.answers.len() != requests.len() || answer.values.len() != requests.len() {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        for (((row, written), length), bound) in answer
            .answers
            .iter()
            .zip(&answer.values)
            .zip(&lengths)
            .zip(&bounds)
        {
            if row.admit(*length, *bound).is_err() || written.len() as u64 != row.written {
                return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
            }
        }
        for (destination, written) in destinations.iter_mut().zip(&answer.values) {
            if let Some(head) = destination.get_mut(..written.len()) {
                head.copy_from_slice(written);
            }
        }
        Ok(answer.answers)
    }

    fn synthesize(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        request: &crate::plugin::repr::SynthesisInput<'_>,
        samples: &mut [f32],
    ) -> PluginResult<u64> {
        let function = GroupFunction::Synthesize;
        if model.0.is_null() {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.fence(model.0)?;
        context.admit(function)?;
        self.model_owner(model, context, function)?;
        let info = self.get_voice(model, context)?;
        let bound =
            crate::plugin::hosting::admit_synthesize_request(&info, request, samples.len())?;
        // The reply is bounded against the frame before the request is sent (ADR-0012).
        if !verify_rows_reply_fits(1, samples.len()) {
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
        }
        let mut encoder = Encoder::with_opcode(Opcode::Synthesize);
        model.encode(&mut encoder);
        context.encode(&mut encoder);
        encoder.slice_u32(request.ids);
        encoder.u32(request.noise_scale.to_bits());
        encoder.u32(request.length_scale.to_bits());
        encoder.u32(request.noise_w.to_bits());
        encoder.u64(request.seed);
        encoder.usize(samples.len());
        let answer: EncodeMessage = self.call(Opcode::Synthesize, encoder)?;
        let [row] = answer.values.as_slice() else {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        };
        if answer.written == 0
            || answer.written > bound
            || row.len() as u64 != answer.written
            || row.len() > samples.len()
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        if let Some(head) = samples.get_mut(..row.len()) {
            head.copy_from_slice(row);
        }
        Ok(answer.written)
    }

    fn attach_workspace(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        policy: &WorkspacePolicyRepr,
    ) -> PluginResult<WorkspaceHandle> {
        self.fence(model.0)?;
        context.admit(GroupFunction::AttachWorkspace)?;
        policy.admit_for(GroupFunction::AttachWorkspace)?;
        // A graph has exactly the one workspace its load opened (ADR-0045).
        if self
            .graph_models
            .contains(&(model.0.raw, model.0.generation))
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::AttachWorkspace,
            });
        }
        let owner = self.model_owner(model, context, GroupFunction::AttachWorkspace)?;
        let model_key = (model.0.raw, model.0.generation);
        if self.released_models.contains(&model_key) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::AttachWorkspace,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        self.make_room(false);
        Self::reserve_record(
            &mut self.workspaces,
            MAX_HOST_MODEL_RECORDS,
            GroupFunction::AttachWorkspace,
        )?;
        let mut encoder = Encoder::with_opcode(Opcode::AttachWorkspace);
        model.encode(&mut encoder);
        context.encode(&mut encoder);
        policy.encode(&mut encoder);
        let workspace: WorkspaceHandle = self.call(Opcode::AttachWorkspace, encoder)?;
        if workspace.is_null() || workspace.0.generation != self.generation {
            return self.terminal(Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::AttachWorkspace,
            }));
        }
        let key = (workspace.0.raw, workspace.0.generation);
        if self.workspaces.contains_key(&key) {
            return self.terminal(Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::AttachWorkspace,
            }));
        }
        self.workspaces.insert(
            key,
            WorkspaceOwner {
                model: (model.0.raw, model.0.generation),
                device: owner.device,
                security: owner.security,
                released: false,
                aborted: false,
            },
        );
        Ok(workspace)
    }
    fn get_workspace_capacity(
        &mut self,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<WorkspaceCapacityRepr> {
        self.fence(workspace.0)?;
        context.admit(GroupFunction::GetWorkspaceCapacity)?;
        // A graph's workspace has no decoder capacity to report (ADR-0045).
        if self
            .graph_workspaces
            .contains_key(&(workspace.0.raw, workspace.0.generation))
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetWorkspaceCapacity,
            });
        }
        let owner = self
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .copied()
            .ok_or(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetWorkspaceCapacity,
            })?;
        if owner.security != context.security || owner.device.1 != context.device_incarnation {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetWorkspaceCapacity,
            });
        }
        if owner.model == (0, 0) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetWorkspaceCapacity,
            });
        }
        if owner.released {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::GetWorkspaceCapacity,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        let mut encoder = Encoder::with_opcode(Opcode::GetWorkspaceCapacity);
        workspace.encode(&mut encoder);
        context.encode(&mut encoder);
        let answer: WorkspaceCapacityRepr = self.call(Opcode::GetWorkspaceCapacity, encoder)?;
        answer.admit().map_err(|error| self.lost(error))?;
        Ok(answer)
    }
    fn release_workspace(
        &mut self,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<()> {
        self.fence(workspace.0)?;
        context.admit(GroupFunction::ReleaseWorkspace)?;
        let owner = self
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .copied()
            .ok_or_else(|| {
                self.unknown_handle(
                    (KIND_WORKSPACE, workspace.0.raw, workspace.0.generation),
                    context,
                    GroupFunction::ReleaseWorkspace,
                )
            })?;
        if owner.security != context.security || owner.device.1 != context.device_incarnation {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::ReleaseWorkspace,
            });
        }
        if owner.released {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::ReleaseWorkspace,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        let mut encoder = Encoder::with_opcode(Opcode::ReleaseWorkspace);
        workspace.encode(&mut encoder);
        context.encode(&mut encoder);
        let _: Unit = self.cleanup_call(Opcode::ReleaseWorkspace, encoder)?;
        if let Some(workspace_owner) = self
            .workspaces
            .get_mut(&(workspace.0.raw, workspace.0.generation))
        {
            workspace_owner.released = true;
        }
        Ok(())
    }

    // ---- model execution state (ADR-0034 Stage 2, group 15) ------------------------------------

    fn bind_model(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::BindModel;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::BindModel);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        let _: Unit = self.call(Opcode::BindModel, encoder)?;
        Ok(())
    }

    fn reserve_seat(
        &mut self,
        seat: &SeatContextRepr,
        positions: u64,
    ) -> PluginResult<SeatReservationRepr> {
        let function = GroupFunction::ReserveSeat;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::ReserveSeat);
        seat.encode(&mut encoder);
        encoder.u64(positions);
        let answer: SeatReservationRepr = self.call(Opcode::ReserveSeat, encoder)?;
        answer.admit().map_err(|error| self.lost(error))?;
        Ok(answer)
    }

    fn truncate_seat(&mut self, seat: &SeatContextRepr, positions: u64) -> PluginResult<u64> {
        let function = GroupFunction::TruncateSeat;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::TruncateSeat);
        seat.encode(&mut encoder);
        encoder.u64(positions);
        self.call(Opcode::TruncateSeat, encoder)
    }

    fn get_seat_capacity(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<(SeatCapacityRepr, PlacementReportRepr)> {
        let function = GroupFunction::GetSeatCapacity;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetSeatCapacity);
        seat.encode(&mut encoder);
        let answer: SeatCapacityMessage = self.call(Opcode::GetSeatCapacity, encoder)?;
        answer
            .capacity
            .admit()
            .and_then(|()| answer.placement.admit())
            .map_err(|error| self.lost(error))?;
        Ok((answer.capacity, answer.placement))
    }

    fn publish_prefix(
        &mut self,
        share: &crate::plugin::repr::PrefixShareRepr,
    ) -> PluginResult<u32> {
        let function = GroupFunction::PublishPrefix;
        self.admit_local(function)?;
        self.admit_share(share, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::PublishPrefix);
        share.encode(&mut encoder);
        let published: u32 = self.call(Opcode::PublishPrefix, encoder)?;
        crate::plugin::hosting::admit_flag(published, function).map_err(|error| self.lost(error))
    }

    fn attach_prefix(&mut self, share: &crate::plugin::repr::PrefixShareRepr) -> PluginResult<u64> {
        let function = GroupFunction::AttachPrefix;
        self.admit_local(function)?;
        self.admit_share(share, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::AttachPrefix);
        share.encode(&mut encoder);
        let attached: u64 = self.call(Opcode::AttachPrefix, encoder)?;
        // All of what was asked or none, as the in-process adapter holds it: a worker answering
        // another count is a lost incarnation.
        if attached != 0 && attached != share.positions {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        Ok(attached)
    }

    fn drop_prefix(&mut self, share: &crate::plugin::repr::PrefixShareRepr) -> PluginResult<u32> {
        let function = GroupFunction::DropPrefix;
        self.admit_local(function)?;
        self.admit_share(share, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::DropPrefix);
        share.encode(&mut encoder);
        let held: u32 = self.call(Opcode::DropPrefix, encoder)?;
        crate::plugin::hosting::admit_flag(held, function).map_err(|error| self.lost(error))
    }

    fn get_prefix_holding(
        &mut self,
        share: &crate::plugin::repr::PrefixShareRepr,
    ) -> PluginResult<crate::plugin::repr::PrefixHoldingRepr> {
        let function = GroupFunction::GetPrefixHolding;
        self.admit_local(function)?;
        self.admit_share(share, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetPrefixHolding);
        share.encode(&mut encoder);
        let answer: crate::plugin::repr::PrefixHoldingRepr =
            self.call(Opcode::GetPrefixHolding, encoder)?;
        answer.admit().map_err(|error| self.lost(error))?;
        Ok(answer)
    }

    fn spill_prefix(
        &mut self,
        share: &crate::plugin::repr::PrefixShareRepr,
        blocks: u64,
    ) -> PluginResult<u64> {
        let function = GroupFunction::SpillPrefix;
        self.admit_local(function)?;
        self.admit_share(share, function)?;
        if blocks == 0 {
            return Ok(0);
        }
        let mut encoder = Encoder::with_opcode(Opcode::SpillPrefix);
        share.encode(&mut encoder);
        encoder.u64(blocks);
        let planned: u64 = self.call(Opcode::SpillPrefix, encoder)?;
        if planned > blocks {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        Ok(planned)
    }

    fn set_snapshot_budget(&mut self, seat: &SeatContextRepr, bytes: u64) -> PluginResult<()> {
        let function = GroupFunction::SetSnapshotBudget;
        self.admit_local(function)?;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::SetSnapshotBudget);
        seat.encode(&mut encoder);
        encoder.u64(bytes);
        let _: Unit = self.call(Opcode::SetSnapshotBudget, encoder)?;
        Ok(())
    }

    fn get_snapshot_store(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SnapshotStoreRepr> {
        let function = GroupFunction::GetSnapshotStore;
        self.admit_local(function)?;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetSnapshotStore);
        seat.encode(&mut encoder);
        let answer: crate::plugin::repr::SnapshotStoreRepr =
            self.call(Opcode::GetSnapshotStore, encoder)?;
        // Held to the one rule the in-process adapter holds it to: a worker answering a store whose
        // counts contradict each other is a lost incarnation.
        answer.admit().map_err(|error| self.lost(error))?;
        Ok(answer)
    }

    fn export_prefix(
        &mut self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        destination: &mut [u8],
    ) -> PluginResult<u64> {
        let function = GroupFunction::ExportPrefix;
        let window = destination.len();
        self.admit_local(function)?;
        self.admit_transfer(transfer, window, function)?;
        // Bounded before a byte is written, as a parked prefix read is: the reply carries the
        // window, and a window the frame cannot hold is a refusal and never a short read.
        if window > MAX_FRAME_PAYLOAD.saturating_sub(EXPORT_PREFIX_REPLY_OVERHEAD) {
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
        }
        let mut encoder = Encoder::with_opcode(Opcode::ExportPrefix);
        transfer.encode(&mut encoder);
        encoder.usize(window);
        let answer: ParkedPrefixMessage = self.call(Opcode::ExportPrefix, encoder)?;
        // Held to the rule the in-process adapter holds it to: a worker answering another window
        // or another length is a lost incarnation.
        if answer.bytes.len() != window
            || !transfer.answer_in_bounds(function, window, answer.positions)
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        destination.copy_from_slice(&answer.bytes);
        Ok(answer.positions)
    }

    fn import_prefix(
        &mut self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        source: &[u8],
    ) -> PluginResult<u64> {
        let function = GroupFunction::ImportPrefix;
        let window = source.len();
        self.admit_local(function)?;
        self.admit_transfer(transfer, window, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::ImportPrefix);
        transfer.encode(&mut encoder);
        encoder.slice_u8(source);
        let answer: u64 = self.call(Opcode::ImportPrefix, encoder)?;
        if !transfer.answer_in_bounds(function, window, answer) {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        Ok(answer)
    }

    fn export_seat(
        &mut self,
        image: &crate::plugin::repr::SeatImageRepr,
        destination: &mut [u8],
    ) -> PluginResult<u64> {
        let function = GroupFunction::ExportSeat;
        let window = destination.len();
        self.admit_local(function)?;
        self.admit_seat_image(image, window, function)?;
        // Bounded before a byte is written, as group 30's read is: the reply carries the window,
        // and a window the frame cannot hold is a refusal and never a short read.
        if window > MAX_FRAME_PAYLOAD.saturating_sub(EXPORT_PREFIX_REPLY_OVERHEAD) {
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
        }
        let mut encoder = Encoder::with_opcode(Opcode::ExportSeat);
        image.encode(&mut encoder);
        encoder.usize(window);
        let answer: ParkedPrefixMessage = self.call(Opcode::ExportSeat, encoder)?;
        // Held to the rule the in-process adapter holds it to: a worker answering another window
        // or another length is a lost incarnation.
        if answer.bytes.len() != window || !image.export_answer_in_bounds(answer.positions) {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        destination.copy_from_slice(&answer.bytes);
        Ok(answer.positions)
    }

    fn import_seat(
        &mut self,
        image: &crate::plugin::repr::SeatImageRepr,
        source: &[u8],
    ) -> PluginResult<crate::plugin::repr::SeatImageAnswerRepr> {
        let function = GroupFunction::ImportSeat;
        let window = source.len();
        self.admit_local(function)?;
        self.admit_seat_image(image, window, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::ImportSeat);
        image.encode(&mut encoder);
        encoder.slice_u8(source);
        let answer: crate::plugin::repr::SeatImageAnswerRepr =
            self.call(Opcode::ImportSeat, encoder)?;
        if !image.import_answer_in_bounds(window, &answer) {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        Ok(answer)
    }

    fn get_seat_image_limits(
        &mut self,
        workspace: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SeatImageLimitsRepr> {
        let function = GroupFunction::GetSeatImageLimits;
        self.admit_local(function)?;
        self.admit_seat(workspace, function)?;
        if workspace.slot != 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::GetSeatImageLimits);
        workspace.encode(&mut encoder);
        let answer: crate::plugin::repr::SeatImageLimitsRepr =
            self.call(Opcode::GetSeatImageLimits, encoder)?;
        answer.admit().map_err(|error| self.lost(error))?;
        Ok(answer)
    }

    // ---- asynchronous prefix transfers (ABI 54 group 44): a region is the host's own memory, so a worker-hosted
    // plugin declares the group absent and every word is refused by name before anything crosses.

    fn register_region(
        &mut self,
        _workspace: &SeatContextRepr,
        _region: crate::plugin::ffi::TransferRegion,
    ) -> PluginResult<u64> {
        // a lost worker answers as itself, an alive one that the group is absent
        self.admit_local(GroupFunction::RegisterRegion)?;
        Err(transfer_async_absent(GroupFunction::RegisterRegion))
    }

    fn unregister_region(
        &mut self,
        _workspace: &SeatContextRepr,
        _region: u64,
    ) -> PluginResult<()> {
        // a lost worker answers as itself, an alive one that the group is absent
        self.admit_local(GroupFunction::UnregisterRegion)?;
        Err(transfer_async_absent(GroupFunction::UnregisterRegion))
    }

    fn lend_region(&mut self, _workspace: &SeatContextRepr, _bytes: u64) -> PluginResult<u64> {
        // a lost worker answers as itself, an alive one that the group is absent (ABI 76)
        self.admit_local(GroupFunction::LendRegion)?;
        Err(PluginRefusal::CapabilityWithoutFunction {
            group: crate::plugin::groups::FunctionGroup::RegionLending,
            function: GroupFunction::LendRegion,
            capability: "region-lending (never over the worker bridge)",
        })
    }

    fn transfer_region(
        &mut self,
        _workspace: &SeatContextRepr,
        _region: u64,
    ) -> PluginResult<&mut [u8]> {
        // a lost worker answers as itself, an alive one that the group is absent
        self.admit_local(GroupFunction::PollTransfer)?;
        Err(transfer_async_absent(GroupFunction::PollTransfer))
    }

    fn region_writer(
        &mut self,
        _workspace: &SeatContextRepr,
        _region: u64,
    ) -> PluginResult<crate::plugin::ffi::RegionWriter> {
        self.admit_local(GroupFunction::PollTransfer)?;
        Err(transfer_async_absent(GroupFunction::PollTransfer))
    }

    fn share_transfer_region(
        &mut self,
        _workspace: &SeatContextRepr,
        _region: u64,
        _range: (u64, u64),
    ) -> PluginResult<std::sync::Arc<crate::plugin::ffi::RegionPart>> {
        // a lost worker answers as itself, an alive one that the group is absent
        self.admit_local(GroupFunction::PollTransfer)?;
        Err(transfer_async_absent(GroupFunction::PollTransfer))
    }

    fn enqueue_export_prefix(
        &mut self,
        _transfer: &crate::plugin::repr::PrefixTransferRepr,
        _segments: &[crate::plugin::repr::TransferSegmentRepr],
        _ticket: u64,
    ) -> PluginResult<()> {
        // a lost worker answers as itself, an alive one that the group is absent
        self.admit_local(GroupFunction::EnqueueExportPrefix)?;
        Err(transfer_async_absent(GroupFunction::EnqueueExportPrefix))
    }

    fn enqueue_import_prefix(
        &mut self,
        _transfer: &crate::plugin::repr::PrefixTransferRepr,
        _segments: &[crate::plugin::repr::TransferSegmentRepr],
        _ticket: u64,
    ) -> PluginResult<()> {
        // a lost worker answers as itself, an alive one that the group is absent
        self.admit_local(GroupFunction::EnqueueImportPrefix)?;
        Err(transfer_async_absent(GroupFunction::EnqueueImportPrefix))
    }

    fn enqueue_export_seat(
        &mut self,
        _image: &crate::plugin::repr::SeatImageRepr,
        _segments: &[crate::plugin::repr::TransferSegmentRepr],
        _ticket: u64,
    ) -> PluginResult<()> {
        // a lost worker answers as itself, an alive one that the group is absent
        self.admit_local(GroupFunction::EnqueueExportSeat)?;
        Err(transfer_async_absent(GroupFunction::EnqueueExportSeat))
    }

    fn enqueue_import_seat(
        &mut self,
        _image: &crate::plugin::repr::SeatImageRepr,
        _segments: &[crate::plugin::repr::TransferSegmentRepr],
        _ticket: u64,
    ) -> PluginResult<()> {
        // a lost worker answers as itself, an alive one that the group is absent
        self.admit_local(GroupFunction::EnqueueImportSeat)?;
        Err(transfer_async_absent(GroupFunction::EnqueueImportSeat))
    }

    fn poll_transfer(
        &mut self,
        _workspace: &SeatContextRepr,
        _ticket: u64,
    ) -> PluginResult<crate::plugin::repr::TransferStateRepr> {
        // a lost worker answers as itself, an alive one that the group is absent
        self.admit_local(GroupFunction::PollTransfer)?;
        Err(transfer_async_absent(GroupFunction::PollTransfer))
    }

    fn cancel_transfer(&mut self, _workspace: &SeatContextRepr, _ticket: u64) -> PluginResult<()> {
        // a lost worker answers as itself, an alive one that the group is absent
        self.admit_local(GroupFunction::CancelTransfer)?;
        Err(transfer_async_absent(GroupFunction::CancelTransfer))
    }

    fn collect_transfer(
        &mut self,
        _workspace: &SeatContextRepr,
        _ticket: u64,
    ) -> PluginResult<crate::plugin::repr::TransferAnswerRepr> {
        // a lost worker answers as itself, an alive one that the group is absent
        self.admit_local(GroupFunction::CollectTransfer)?;
        Err(transfer_async_absent(GroupFunction::CollectTransfer))
    }

    fn get_transfer_async_limits(
        &mut self,
        _workspace: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::TransferAsyncLimitsRepr> {
        // a lost worker answers as itself, an alive one that the group is absent
        self.admit_local(GroupFunction::GetTransferAsyncLimits)?;
        Err(transfer_async_absent(GroupFunction::GetTransferAsyncLimits))
    }

    fn park_prefix(&mut self, prefix: &PrefixContextRepr) -> PluginResult<u32> {
        let function = GroupFunction::ParkPrefix;
        self.admit_prefix(prefix, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::ParkPrefix);
        prefix.encode(&mut encoder);
        let landed: u32 = self.call(Opcode::ParkPrefix, encoder)?;
        crate::plugin::hosting::admit_flag(landed, function).map_err(|error| self.lost(error))
    }

    fn unpark_prefix(&mut self, prefix: &PrefixContextRepr) -> PluginResult<u64> {
        let function = GroupFunction::UnparkPrefix;
        self.admit_prefix(prefix, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::UnparkPrefix);
        prefix.encode(&mut encoder);
        self.call(Opcode::UnparkPrefix, encoder)
    }

    fn drop_parked_prefix(&mut self, prefix: &PrefixContextRepr) -> PluginResult<u32> {
        let function = GroupFunction::DropParkedPrefix;
        self.admit_prefix(prefix, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::DropParkedPrefix);
        prefix.encode(&mut encoder);
        let held: u32 = self.call(Opcode::DropParkedPrefix, encoder)?;
        crate::plugin::hosting::admit_flag(held, function).map_err(|error| self.lost(error))
    }

    fn read_parked_prefix(
        &mut self,
        prefix: &PrefixContextRepr,
        destination: &mut [u8],
    ) -> PluginResult<u64> {
        let function = GroupFunction::ReadParkedPrefix;
        self.admit_prefix(prefix, function)?;
        // Bounded before a byte is written, for the same reason `CopyToHost` is: the reply carries
        // the bytes, and a destination the frame cannot hold is a refusal and never a short read.
        if destination.len() > MAX_FRAME_PAYLOAD.saturating_sub(PARKED_PREFIX_REPLY_OVERHEAD) {
            return Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            });
        }
        let mut encoder = Encoder::with_opcode(Opcode::ReadParkedPrefix);
        prefix.encode(&mut encoder);
        encoder.usize(destination.len());
        let answer: ParkedPrefixMessage = self.call(Opcode::ReadParkedPrefix, encoder)?;
        if answer.bytes.len() != destination.len() {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        destination.copy_from_slice(&answer.bytes);
        Ok(answer.positions)
    }

    fn admit_parked_prefix(
        &mut self,
        prefix: &PrefixContextRepr,
        bytes: &[u8],
    ) -> PluginResult<u32> {
        let function = GroupFunction::AdmitParkedPrefix;
        self.admit_prefix(prefix, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::AdmitParkedPrefix);
        prefix.encode(&mut encoder);
        encoder.slice_u8(bytes);
        let fitted: u32 = self.call(Opcode::AdmitParkedPrefix, encoder)?;
        crate::plugin::hosting::admit_flag(fitted, function).map_err(|error| self.lost(error))
    }

    fn restore_prefix_bytes(
        &mut self,
        prefix: &PrefixContextRepr,
        bytes: &[u8],
    ) -> PluginResult<u32> {
        let function = GroupFunction::RestorePrefixBytes;
        self.admit_prefix(prefix, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::RestorePrefixBytes);
        prefix.encode(&mut encoder);
        encoder.slice_u8(bytes);
        let written: u32 = self.call(Opcode::RestorePrefixBytes, encoder)?;
        crate::plugin::hosting::admit_flag(written, function).map_err(|error| self.lost(error))
    }

    fn graft_prefix_bytes(
        &mut self,
        prefix: &PrefixContextRepr,
        bytes: &[u8],
    ) -> PluginResult<u32> {
        let function = GroupFunction::GraftPrefixBytes;
        self.admit_prefix(prefix, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::GraftPrefixBytes);
        prefix.encode(&mut encoder);
        encoder.slice_u8(bytes);
        let grafted: u32 = self.call(Opcode::GraftPrefixBytes, encoder)?;
        crate::plugin::hosting::admit_flag(grafted, function).map_err(|error| self.lost(error))
    }

    fn decode_batched(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        let function = GroupFunction::DecodeBatched;
        self.admit_seat(seat, function)?;
        crate::plugin::hosting::admit_batched_request(steps, presence, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::DecodeBatched);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encoder.usize(steps.len());
        for step in steps {
            step.encode(&mut encoder);
        }
        encoder.usize(presence.len());
        let answer: BatchedDecodeMessage = self.call(Opcode::DecodeBatched, encoder)?;
        if answer.presence.len() != presence.len() {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        presence.copy_from_slice(&answer.presence);
        match crate::plugin::hosting::admit_batched_answer(
            answer.rows,
            steps.len(),
            presence,
            function,
        ) {
            Ok(()) => Ok(answer.rows),
            Err(error) => Err(self.lost(error)),
        }
    }

    fn step_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        rows: &mut [&mut [f32]],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        let function = GroupFunction::StepRows;
        self.admit_seat(seat, function)?;
        crate::plugin::hosting::admit_batched_request(steps, presence, function)?;
        crate::plugin::hosting::admit_row_destinations(steps.len(), rows, function)?;
        let width = rows.first().map_or(0, |row| row.len());
        // **Bounded before the call, not after it** (ADR-0012): the reply carries one word per
        // element of every destination *and* the prefix every reply carries, and a reply whose
        // encoding could not fit a frame is refused here rather than after a worker has run the
        // step and cannot deliver it.
        if !step_rows_reply_fits(rows.len(), width) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::StepRows);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encoder.usize(steps.len());
        for step in steps {
            step.encode(&mut encoder);
        }
        encoder.usize(presence.len());
        encoder.usize(width);
        let answer: StepRowsMessage = self.call(Opcode::StepRows, encoder)?;
        if answer.presence.len() != presence.len()
            || answer.values.len() != rows.len()
            || answer.values.iter().any(|row| row.len() != width)
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        presence.copy_from_slice(&answer.presence);
        // **A row nobody asked for is a row nothing writes**, in process and across a socket alike.
        // The in-process arm hands the backend the caller's own storage and an absent step leaves
        // it exactly as it was; the worker fills destinations of its own, so an absent step's row
        // comes back as the zeros it allocated, and copying that in would make the two hosting
        // modes answer differently for the same call. ADR-0012 measures equivalence at
        // `BackendAdapter`, so the presence byte decides here too.
        for ((destination, row), mark) in rows
            .iter_mut()
            .zip(answer.values.iter())
            .zip(presence.iter())
        {
            if *mark == 1 {
                destination.copy_from_slice(row);
            }
        }
        match crate::plugin::hosting::admit_batched_answer(
            answer.rows,
            steps.len(),
            presence,
            function,
        ) {
            Ok(()) => Ok(answer.rows),
            Err(error) => Err(self.lost(error)),
        }
    }

    fn encode(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        inputs: &[EncodeInput<'_>],
        outputs: &mut [&mut [f32]],
    ) -> PluginResult<u64> {
        let function = GroupFunction::Encode;
        self.admit_seat(seat, function)?;
        crate::plugin::hosting::admit_encode_request(inputs, outputs, function)?;
        let widths: Vec<usize> = outputs.iter().map(|output| output.len()).collect();
        // **Bounded before the call, not after it** (ADR-0012), as `step_rows` is: a reply whose
        // encoding could not fit a frame is refused here rather than after a worker has run the
        // forward pass and cannot deliver it.
        if !encode_reply_fits(&widths) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let request = EncodeRequestMessage {
            inputs: inputs
                .iter()
                .map(|input| {
                    (
                        input.output_code(),
                        input.tokens.to_vec(),
                        input.selected().to_vec(),
                    )
                })
                .collect(),
            widths,
        };
        let mut encoder = Encoder::with_opcode(Opcode::Encode);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        request.encode(&mut encoder);
        let answer: EncodeMessage = self.call(Opcode::Encode, encoder)?;
        if answer.values.len() != outputs.len()
            || answer
                .values
                .iter()
                .zip(outputs.iter())
                .any(|(row, output)| row.len() != output.len())
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        if let Err(error) =
            crate::plugin::hosting::admit_encode_answer(answer.written, inputs.len(), function)
        {
            return Err(self.lost(error));
        }
        for (destination, row) in outputs.iter_mut().zip(answer.values.iter()) {
            destination.copy_from_slice(row);
        }
        Ok(answer.written)
    }

    fn verify_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        rows: &mut [&mut [f32]],
    ) -> PluginResult<u64> {
        let function = GroupFunction::VerifyRows;
        self.admit_seat(seat, function)?;
        let total = crate::plugin::hosting::admit_verify_rows_request(
            runs,
            rows,
            crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
            function,
        )?;
        let width = rows.first().map_or(0, |row| row.len());
        // **Bounded before the call, not after it** (ADR-0012), as `step_rows` is: a reply whose
        // encoding could not fit a frame is refused here rather than after a worker has verified
        // the tokens, left the seats pending, and cannot deliver the rows.
        if !verify_rows_reply_fits(total, width) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::VerifyRows);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encoder.usize(runs.len());
        for run in runs {
            encoder.u32(run.slot);
            encoder.u64(run.first_position);
            encoder.slice_u32(run.tokens);
        }
        encoder.usize(width);
        let answer: EncodeMessage = self.call(Opcode::VerifyRows, encoder)?;
        if answer.values.len() != rows.len() || answer.values.iter().any(|row| row.len() != width) {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        if let Err(error) =
            crate::plugin::hosting::admit_counted_answer(answer.written, total, function)
        {
            return Err(self.lost(error));
        }
        for (destination, row) in rows.iter_mut().zip(answer.values.iter()) {
            destination.copy_from_slice(row);
        }
        Ok(answer.written)
    }

    fn prefill_chunk_run(
        &mut self,
        _executable: ExecutableHandle,
        _seat: &SeatContextRepr,
        _chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        _rows: &mut [&mut [f32]],
        completed: &mut u64,
    ) -> PluginResult<u64> {
        *completed = 0;
        // a lost worker answers as itself, an alive one that the group is absent
        self.admit_local(GroupFunction::PrefillChunkRun)?;
        Err(prompt_chunk_run_absent())
    }

    fn prefill_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        rows: &mut [&mut [f32]],
    ) -> PluginResult<u64> {
        let function = GroupFunction::PrefillRows;
        self.admit_seat(seat, function)?;
        let deciding = crate::plugin::hosting::admit_prefill_rows_request(chunks, rows, function)?;
        let width = rows.first().map_or(0, |row| row.len());
        // **Bounded before the call, not after it** (ADR-0012), as `verify_rows` is: a reply whose
        // encoding could not fit a frame is refused here rather than after a worker has written
        // the chunks and cannot deliver the rows.
        if !verify_rows_reply_fits(deciding, width) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::PrefillRows);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encoder.usize(chunks.len());
        for chunk in chunks {
            encoder.u32(chunk.slot);
            encoder.u32(chunk.repr().decides);
            encoder.u64(chunk.first_position);
            encoder.u64(chunk.prompt_end);
            encoder.slice_u32(chunk.tokens);
        }
        encoder.usize(width);
        let answer: EncodeMessage = self.call(Opcode::PrefillRows, encoder)?;
        if answer.values.len() != rows.len() || answer.values.iter().any(|row| row.len() != width) {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        if let Err(error) =
            crate::plugin::hosting::admit_counted_answer(answer.written, deciding, function)
        {
            return Err(self.lost(error));
        }
        for (destination, row) in rows.iter_mut().zip(answer.values.iter()) {
            destination.copy_from_slice(row);
        }
        Ok(answer.written)
    }

    fn encode_features(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        window: &crate::plugin::repr::FeatureWindowInput<'_>,
    ) -> PluginResult<u64> {
        let function = GroupFunction::EncodeFeatures;
        self.admit_seat(seat, function)?;
        crate::plugin::hosting::admit_encode_features_request(window)?;
        let mut encoder = Encoder::with_opcode(Opcode::EncodeFeatures);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        // a worker's tower runs every window whole (ABI 91): each segment would carry the patches over the pipe again
        encode_feature_window(&mut encoder, &window.within(0));
        let answer: u64 = self.call(Opcode::EncodeFeatures, encoder)?;
        // The positions of one window are bounded by the largest region any model declares; the
        // worker's adapter held the answer to the model's own region, and a worker answering
        // outside this bound is lost.
        if answer == 0 || answer > u64::from(crate::plugin::repr::CROSS_REGION_ANY_MAX_POSITIONS) {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        Ok(answer)
    }

    fn enqueue_step_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        let function = GroupFunction::EnqueueStepRows;
        self.admit_seat(seat, function)?;
        crate::plugin::hosting::admit_enqueue_step_rows_request(steps, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::EnqueueStepRows);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encoder.usize(steps.len());
        for step in steps {
            step.encode(&mut encoder);
        }
        encoder.u64(ticket);
        // **A lost reply is never retried** (ADR-0064): `call` fences the session on one.
        let _: Unit = self.call(Opcode::EnqueueStepRows, encoder)?;
        Ok(())
    }

    fn enqueue_step_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[crate::plugin::repr::ChainedStepRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        let function = GroupFunction::EnqueueStepGreedy;
        self.admit_seat(seat, function)?;
        crate::plugin::hosting::admit_enqueue_step_greedy_request(steps, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::EnqueueStepGreedy);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encoder.usize(steps.len());
        for step in steps {
            step.encode(&mut encoder);
        }
        encoder.u64(ticket);
        // **A lost reply is never retried** (ADR-0064): `call` fences the session on one. The
        // worker's adapter holds the per-seat rule (live tickets) for the bridge client.
        let _: Unit = self.call(Opcode::EnqueueStepGreedy, encoder)?;
        Ok(())
    }

    fn enqueue_step_picks(
        &mut self,
        _executable: ExecutableHandle,
        _seat: &SeatContextRepr,
        _steps: &[crate::plugin::repr::ChainedStepRepr],
        _kinds: &[u8],
        _params: &[crate::plugin::repr::SamplingParamsRepr],
        _ticket: u64,
    ) -> PluginResult<()> {
        // a lost worker answers as itself, an alive one that the words are absent
        self.admit_local(GroupFunction::EnqueueStepPicks)?;
        Err(chained_sampled_absent(GroupFunction::EnqueueStepPicks))
    }

    fn collect_step_picks(
        &mut self,
        _executable: ExecutableHandle,
        _ticket: u64,
        _greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        _sampled: &mut [crate::plugin::repr::SampledPickRepr],
    ) -> PluginResult<u64> {
        self.admit_local(GroupFunction::CollectStepPicks)?;
        Err(chained_sampled_absent(GroupFunction::CollectStepPicks))
    }

    fn collect_step_greedy(
        &mut self,
        executable: ExecutableHandle,
        ticket: u64,
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::CollectStepGreedy;
        self.admit_local(function)?;
        if executable.0.is_null() || answers.is_empty() || !chained_picks_reply_fits(answers.len())
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::CollectStepGreedy);
        executable.encode(&mut encoder);
        encoder.u64(ticket);
        encoder.usize(answers.len());
        let answer: ChainedPicksMessage = self.call(Opcode::CollectStepGreedy, encoder)?;
        if answer.picks.len() != answers.len()
            || answer.written != answers.len() as u64
            || answer
                .picks
                .iter()
                .any(|pick| pick.admit(u32::MAX).is_err())
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        answers.copy_from_slice(&answer.picks);
        Ok(answer.written)
    }

    fn enqueue_encode_features(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        window: &crate::plugin::repr::FeatureWindowInput<'_>,
        ticket: u64,
    ) -> PluginResult<()> {
        let function = GroupFunction::EnqueueEncodeFeatures;
        self.admit_seat(seat, function)?;
        crate::plugin::hosting::admit_enqueue_encode_features_request(window)?;
        let mut encoder = Encoder::with_opcode(Opcode::EnqueueEncodeFeatures);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encode_feature_window(&mut encoder, window);
        encoder.u64(ticket);
        let _: Unit = self.call(Opcode::EnqueueEncodeFeatures, encoder)?;
        Ok(())
    }

    fn poll_step(
        &mut self,
        executable: ExecutableHandle,
        ticket: u64,
    ) -> PluginResult<crate::plugin::repr::StepStateRepr> {
        let function = GroupFunction::PollStep;
        self.admit_local(function)?;
        if executable.0.is_null() {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::PollStep);
        executable.encode(&mut encoder);
        encoder.u64(ticket);
        let answer: crate::plugin::repr::StepStateRepr = self.call(Opcode::PollStep, encoder)?;
        // Held to the one rule the in-process adapter holds it to.
        answer.admit().map_err(|error| self.lost(error))?;
        Ok(answer)
    }

    fn collect_step(
        &mut self,
        executable: ExecutableHandle,
        ticket: u64,
        rows: &mut [&mut [f32]],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        let function = GroupFunction::CollectStep;
        self.admit_local(function)?;
        if executable.0.is_null() {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        // The destinations are the ticket's own, so the worker's adapter holds them to the steps
        // the ticket was accepted for; the client holds them to their own shape and bounds the
        // reply against the frame **before the request is sent** (ADR-0012).
        let width = rows.first().map_or(0, |row| row.len());
        if rows.is_empty() {
            if !presence.is_empty() {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
        } else {
            crate::plugin::hosting::admit_row_destinations(presence.len(), rows, function)?;
            if !step_rows_reply_fits(rows.len(), width) {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
        }
        let mut encoder = Encoder::with_opcode(Opcode::CollectStep);
        executable.encode(&mut encoder);
        encoder.u64(ticket);
        encoder.usize(rows.len());
        encoder.usize(presence.len());
        encoder.usize(width);
        let answer: StepRowsMessage = self.call(Opcode::CollectStep, encoder)?;
        if answer.presence.len() != presence.len()
            || answer.values.len() != rows.len()
            || answer.values.iter().any(|row| row.len() != width)
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        presence.copy_from_slice(&answer.presence);
        // As `step_rows`: the presence byte decides which destinations a row reaches, in both
        // hosting modes, so an absent step leaves its destination exactly as it was.
        for ((destination, row), mark) in rows
            .iter_mut()
            .zip(answer.values.iter())
            .zip(presence.iter())
        {
            if *mark == 1 {
                destination.copy_from_slice(row);
            }
        }
        if rows.is_empty() {
            // An encode ticket's answer is its cross positions, bounded as the synchronous word's.
            if answer.rows == 0
                || answer.rows > u64::from(crate::plugin::repr::CROSS_REGION_ANY_MAX_POSITIONS)
            {
                return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
            }
            return Ok(answer.rows);
        }
        match crate::plugin::hosting::admit_batched_answer(
            answer.rows,
            rows.len(),
            presence,
            function,
        ) {
            Ok(()) => Ok(answer.rows),
            Err(error) => Err(self.lost(error)),
        }
    }

    fn attach_tower(
        &mut self,
        text: &SeatContextRepr,
        tower: &SeatContextRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::AttachTower;
        self.admit_seat(text, function)?;
        crate::plugin::hosting::admit_attach_tower_request(text, tower)?;
        if !tower.model.is_null() {
            self.admit_seat(tower, function)?;
        }
        let mut encoder = Encoder::with_opcode(Opcode::AttachTower);
        text.encode(&mut encoder);
        tower.encode(&mut encoder);
        let _: Unit = self.call(Opcode::AttachTower, encoder)?;
        Ok(())
    }

    fn get_cross_region(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::CrossRegionRepr> {
        let function = GroupFunction::GetCrossRegion;
        self.admit_local(function)?;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetCrossRegion);
        seat.encode(&mut encoder);
        let answer: crate::plugin::repr::CrossRegionRepr =
            self.call(Opcode::GetCrossRegion, encoder)?;
        // Held to the one rule the in-process adapter holds it to: a worker answering a region that
        // contradicts itself is a lost incarnation.
        answer.admit().map_err(|error| self.lost(error))?;
        Ok(answer)
    }

    fn drop_cross(&mut self, seat: &SeatContextRepr) -> PluginResult<()> {
        let function = GroupFunction::DropCross;
        self.admit_local(function)?;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::DropCross);
        seat.encode(&mut encoder);
        let _: Unit = self.call(Opcode::DropCross, encoder)?;
        Ok(())
    }

    fn step_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        picks: &[u8],
        rows: &mut [&mut [f32]],
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        let function = GroupFunction::StepGreedy;
        self.admit_seat(seat, function)?;
        let vocabulary = crate::plugin::hosting::admit_step_greedy_request(
            steps, picks, rows, answers, presence, function,
        )?;
        let width = rows.first().map_or(0, |row| row.len());
        // **Bounded before the call, not after it** (ADR-0012), as `step_rows` is: a reply whose
        // encoding could not fit a frame is refused here rather than after a worker has run the
        // steps and cannot deliver them.
        if !greedy_reply_fits(presence.len(), rows.len(), width, answers.len()) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::StepGreedy);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encoder.usize(steps.len());
        for step in steps {
            step.encode(&mut encoder);
        }
        encoder.slice_u8(picks);
        encoder.usize(presence.len());
        encoder.usize(width);
        let answer: GreedyRowsMessage = self.call(Opcode::StepGreedy, encoder)?;
        if answer.presence.len() != presence.len()
            || answer.values.len() != rows.len()
            || answer.values.iter().any(|row| row.len() != width)
            || answer.picks.len() != answers.len()
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        presence.copy_from_slice(&answer.presence);
        // **An entry nobody answered is an entry nothing writes**, as `step_rows` holds its rows:
        // the presence byte decides which row and which record are copied in, so the two hosting
        // modes answer the same for the same call.
        let mut destinations = rows.iter_mut().zip(answer.values.iter());
        let mut records = answers.iter_mut().zip(answer.picks.iter());
        for (flag, mark) in picks.iter().zip(presence.iter()) {
            if *flag == 1 {
                if let Some((destination, record)) = records.next()
                    && *mark == 1
                {
                    *destination = *record;
                }
            } else if let Some((destination, row)) = destinations.next()
                && *mark == 1
            {
                destination.copy_from_slice(row);
            }
        }
        match crate::plugin::hosting::admit_step_greedy_answer(
            answer.answered,
            picks,
            presence,
            answers,
            vocabulary,
            function,
        ) {
            Ok(()) => Ok(answer.answered),
            Err(error) => Err(self.lost(error)),
        }
    }

    fn prefill_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        picks: &[u8],
        rows: &mut [&mut [f32]],
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::PrefillGreedy;
        self.admit_seat(seat, function)?;
        let (deciding, vocabulary) = crate::plugin::hosting::admit_prefill_greedy_request(
            chunks, picks, rows, answers, function,
        )?;
        let width = rows.first().map_or(0, |row| row.len());
        // **Bounded before the call, not after it** (ADR-0012), as `prefill_rows` is.
        if !greedy_reply_fits(0, rows.len(), width, answers.len()) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::PrefillGreedy);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encoder.usize(chunks.len());
        for chunk in chunks {
            encoder.u32(chunk.slot);
            encoder.u32(chunk.repr().decides);
            encoder.u64(chunk.first_position);
            encoder.u64(chunk.prompt_end);
            encoder.slice_u32(chunk.tokens);
        }
        encoder.slice_u8(picks);
        encoder.usize(width);
        let answer: GreedyRowsMessage = self.call(Opcode::PrefillGreedy, encoder)?;
        if !answer.presence.is_empty()
            || answer.values.len() != rows.len()
            || answer.values.iter().any(|row| row.len() != width)
            || answer.picks.len() != answers.len()
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        if let Err(error) = crate::plugin::hosting::admit_prefill_greedy_answer(
            answer.answered,
            deciding,
            &answer.picks,
            vocabulary,
            function,
        ) {
            return Err(self.lost(error));
        }
        for (destination, row) in rows.iter_mut().zip(answer.values.iter()) {
            destination.copy_from_slice(row);
        }
        answers.copy_from_slice(&answer.picks);
        Ok(answer.answered)
    }

    fn verify_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        picks: &[u8],
        rows: &mut [&mut [f32]],
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::VerifyGreedy;
        self.admit_seat(seat, function)?;
        let (total, vocabulary) = crate::plugin::hosting::admit_verify_greedy_request(
            runs,
            picks,
            rows,
            answers,
            crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
            function,
        )?;
        let width = rows.first().map_or(0, |row| row.len());
        // **Bounded before the call, not after it** (ADR-0012), as `verify_rows` is.
        if !greedy_reply_fits(0, rows.len(), width, answers.len()) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::VerifyGreedy);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encoder.usize(runs.len());
        for run in runs {
            encoder.u32(run.slot);
            encoder.u64(run.first_position);
            encoder.slice_u32(run.tokens);
        }
        encoder.slice_u8(picks);
        encoder.usize(width);
        let answer: GreedyRowsMessage = self.call(Opcode::VerifyGreedy, encoder)?;
        if !answer.presence.is_empty()
            || answer.values.len() != rows.len()
            || answer.values.iter().any(|row| row.len() != width)
            || answer.picks.len() != answers.len()
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        if let Err(error) = crate::plugin::hosting::admit_verify_greedy_answer(
            answer.answered,
            total,
            &answer.picks,
            vocabulary,
            function,
        ) {
            return Err(self.lost(error));
        }
        for (destination, row) in rows.iter_mut().zip(answer.values.iter()) {
            destination.copy_from_slice(row);
        }
        answers.copy_from_slice(&answer.picks);
        Ok(answer.answered)
    }

    fn step_sampled(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        use crate::plugin::repr::{SAMPLED_KIND_GREEDY, SAMPLED_KIND_SAMPLED};
        let function = GroupFunction::StepSampled;
        self.admit_seat(seat, function)?;
        let vocabulary = crate::plugin::hosting::admit_step_sampled_request(
            steps,
            kinds,
            params,
            rows,
            greedy,
            sampled,
            presence,
            self.soft_cap_declared(seat.workspace),
            function,
        )?;
        let width = rows.first().map_or(0, |row| row.len());
        // **Bounded before the call, not after it** (ADR-0012), as `step_greedy` is.
        if !sampled_reply_fits(
            presence.len(),
            rows.len(),
            width,
            greedy.len(),
            sampled.len(),
        ) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::StepSampled);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encoder.usize(steps.len());
        for step in steps {
            step.encode(&mut encoder);
        }
        encoder.slice_u8(kinds);
        encoder.usize(params.len());
        for entry in params {
            entry.encode(&mut encoder);
        }
        encoder.usize(presence.len());
        encoder.usize(width);
        let answer: SampledRowsMessage = self.call(Opcode::StepSampled, encoder)?;
        if answer.presence.len() != presence.len()
            || answer.values.len() != rows.len()
            || answer.values.iter().any(|row| row.len() != width)
            || answer.greedy.len() != greedy.len()
            || answer.sampled.len() != sampled.len()
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        presence.copy_from_slice(&answer.presence);
        // **An entry nobody answered is an entry nothing writes**, as `step_greedy` holds its
        // entries: the presence byte decides which row and which record are copied in.
        let mut destinations = rows.iter_mut().zip(answer.values.iter());
        let mut greedy_records = greedy.iter_mut().zip(answer.greedy.iter());
        let mut sampled_records = sampled.iter_mut().zip(answer.sampled.iter());
        for (kind, mark) in kinds.iter().zip(presence.iter()) {
            match *kind {
                SAMPLED_KIND_GREEDY => {
                    if let Some((destination, record)) = greedy_records.next()
                        && *mark == 1
                    {
                        *destination = *record;
                    }
                }
                SAMPLED_KIND_SAMPLED => {
                    if let Some((destination, record)) = sampled_records.next()
                        && *mark == 1
                    {
                        *destination = *record;
                    }
                }
                _ => {
                    if let Some((destination, row)) = destinations.next()
                        && *mark == 1
                    {
                        destination.copy_from_slice(row);
                    }
                }
            }
        }
        match crate::plugin::hosting::admit_step_sampled_answer(
            answer.answered,
            kinds,
            presence,
            greedy,
            sampled,
            vocabulary,
            function,
        ) {
            Ok(()) => Ok(answer.answered),
            Err(error) => Err(self.lost(error)),
        }
    }

    fn verify_sampled(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::VerifySampled;
        self.admit_seat(seat, function)?;
        let (total, vocabulary) = crate::plugin::hosting::admit_verify_sampled_request(
            runs,
            kinds,
            params,
            rows,
            greedy,
            sampled,
            self.soft_cap_declared(seat.workspace),
            crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
            function,
        )?;
        let width = rows.first().map_or(0, |row| row.len());
        // **Bounded before the call, not after it** (ADR-0012), as `verify_greedy` is.
        if !sampled_reply_fits(0, rows.len(), width, greedy.len(), sampled.len()) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::VerifySampled);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encoder.usize(runs.len());
        for run in runs {
            encoder.u32(run.slot);
            encoder.u64(run.first_position);
            encoder.slice_u32(run.tokens);
        }
        encoder.slice_u8(kinds);
        encoder.usize(params.len());
        for entry in params {
            entry.encode(&mut encoder);
        }
        encoder.usize(width);
        let answer: SampledRowsMessage = self.call(Opcode::VerifySampled, encoder)?;
        if !answer.presence.is_empty()
            || answer.values.len() != rows.len()
            || answer.values.iter().any(|row| row.len() != width)
            || answer.greedy.len() != greedy.len()
            || answer.sampled.len() != sampled.len()
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        if let Err(error) = crate::plugin::hosting::admit_verify_sampled_answer(
            answer.answered,
            total,
            &answer.greedy,
            &answer.sampled,
            vocabulary,
            function,
        ) {
            return Err(self.lost(error));
        }
        for (destination, row) in rows.iter_mut().zip(answer.values.iter()) {
            destination.copy_from_slice(row);
        }
        greedy.copy_from_slice(&answer.greedy);
        sampled.copy_from_slice(&answer.sampled);
        Ok(answer.answered)
    }

    fn verify_speculative(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        proposals: &[crate::plugin::repr::DraftProposalRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
        speculative: &mut [crate::plugin::repr::SpeculativePickRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::VerifySpeculative;
        self.admit_seat(seat, function)?;
        let (total, vocabulary) = crate::plugin::hosting::admit_verify_speculative_request(
            runs,
            kinds,
            params,
            proposals,
            rows,
            greedy,
            sampled,
            speculative,
            self.soft_cap_declared(seat.workspace),
            crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
            function,
        )?;
        let width = rows.first().map_or(0, |row| row.len());
        // **Bounded before the call, not after it** (ADR-0012), as `verify_sampled` is.
        if !sampled_reply_fits(
            0,
            rows.len(),
            width,
            greedy.len(),
            sampled.len() + speculative.len() + 1,
        ) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::VerifySpeculative);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encoder.usize(runs.len());
        for run in runs {
            encoder.u32(run.slot);
            encoder.u64(run.first_position);
            encoder.slice_u32(run.tokens);
        }
        encoder.slice_u8(kinds);
        encoder.usize(params.len());
        for entry in params {
            entry.encode(&mut encoder);
        }
        encoder.usize(proposals.len());
        for record in proposals {
            record.encode(&mut encoder);
        }
        encoder.usize(width);
        let answer: SpeculativeRowsMessage = self.call(Opcode::VerifySpeculative, encoder)?;
        if !answer.rows.presence.is_empty()
            || answer.rows.values.len() != rows.len()
            || answer.rows.values.iter().any(|row| row.len() != width)
            || answer.rows.greedy.len() != greedy.len()
            || answer.rows.sampled.len() != sampled.len()
            || answer.speculative.len() != speculative.len()
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        let tokens: Vec<&[u32]> = runs.iter().map(|run| run.tokens).collect();
        let drafts = crate::plugin::repr::speculative_drafts(kinds, &tokens);
        if let Err(error) = crate::plugin::hosting::admit_verify_speculative_answer(
            answer.rows.answered,
            total,
            &answer.rows.greedy,
            &answer.rows.sampled,
            &answer.speculative,
            &drafts,
            vocabulary,
            function,
        ) {
            return Err(self.lost(error));
        }
        for (destination, row) in rows.iter_mut().zip(answer.rows.values.iter()) {
            destination.copy_from_slice(row);
        }
        greedy.copy_from_slice(&answer.rows.greedy);
        sampled.copy_from_slice(&answer.rows.sampled);
        speculative.copy_from_slice(&answer.speculative);
        Ok(answer.rows.answered)
    }

    fn draft_sampled(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        last_token: u32,
        params: &crate::plugin::repr::SamplingParamsRepr,
        proposals: &mut [crate::plugin::repr::DraftProposalRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::DraftSampled;
        self.admit_seat(seat, function)?;
        crate::plugin::repr::admit_draft_sampled(params, proposals.len())?;
        let mut encoder = Encoder::with_opcode(Opcode::DraftSampled);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encoder.u32(last_token);
        params.encode(&mut encoder);
        encoder.usize(proposals.len());
        let answer: DraftSampledMessage = self.call(Opcode::DraftSampled, encoder)?;
        if answer.proposals.len() != proposals.len() {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        if let Err(error) = crate::plugin::repr::admit_draft_sampled_answer(
            answer.written,
            params,
            &answer.proposals,
            u32::MAX,
        ) {
            return Err(self.lost(error));
        }
        let written = usize::try_from(answer.written).unwrap_or(0);
        if let (Some(destination), Some(drawn)) = (
            proposals.get_mut(..written),
            answer.proposals.get(..written),
        ) {
            destination.copy_from_slice(drawn);
        }
        Ok(answer.written)
    }

    fn commit_verified(
        &mut self,
        seat: &SeatContextRepr,
        commits: &[crate::plugin::repr::CommitVerifiedRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::CommitVerified;
        self.admit_seat(seat, function)?;
        crate::plugin::hosting::admit_commit_request(
            commits,
            crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
            function,
        )?;
        let mut encoder = Encoder::with_opcode(Opcode::CommitVerified);
        seat.encode(&mut encoder);
        encoder.usize(commits.len());
        for commit in commits {
            encoder.u32(commit.slot);
            encoder.u64(commit.kept);
        }
        let committed: u64 = self.call(Opcode::CommitVerified, encoder)?;
        if let Err(error) =
            crate::plugin::hosting::admit_counted_answer(committed, commits.len(), function)
        {
            return Err(self.lost(error));
        }
        Ok(committed)
    }

    fn attach_drafter(
        &mut self,
        target: &SeatContextRepr,
        drafter: &SeatContextRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::AttachDrafter;
        self.admit_seat(target, function)?;
        crate::plugin::hosting::admit_drafter_pair(target, drafter, function)?;
        if !drafter.model.is_null() {
            self.admit_seat(drafter, function)?;
        }
        let mut encoder = Encoder::with_opcode(Opcode::AttachDrafter);
        target.encode(&mut encoder);
        drafter.encode(&mut encoder);
        let _: Unit = self.call(Opcode::AttachDrafter, encoder)?;
        Ok(())
    }

    fn draft(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        last_token: u32,
        out: &mut [u32],
    ) -> PluginResult<u64> {
        let function = GroupFunction::Draft;
        self.admit_seat(seat, function)?;
        crate::plugin::hosting::admit_draft_request(out.len(), function)?;
        let mut encoder = Encoder::with_opcode(Opcode::Draft);
        executable.encode(&mut encoder);
        seat.encode(&mut encoder);
        encoder.u32(last_token);
        encoder.usize(out.len());
        let answer: DraftMessage = self.call(Opcode::Draft, encoder)?;
        let Some(written) = usize::try_from(answer.written)
            .ok()
            .filter(|written| *written <= out.len() && answer.tokens.len() == out.len())
        else {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        };
        if let (Some(destination), Some(proposed)) =
            (out.get_mut(..written), answer.tokens.get(..written))
        {
            destination.copy_from_slice(proposed);
        }
        Ok(answer.written)
    }

    /// **The worker's answer, held to the bridge's own bound** (ABI 84): a reply of verify rows is bounded by the frame,
    /// which holds no more than [`crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS`] vocabulary-wide rows, so a
    /// worker-hosted model takes the default whatever its plugin answers. An answer outside the word's bounds is the
    /// worker's broken bound and loses the bridge.
    fn let_go_drafting(&mut self, seat: &SeatContextRepr) -> PluginResult<()> {
        let function = GroupFunction::LetGoDrafting;
        // the worker admits the seat's owner, as `verify_call_rows`'s: a context naming no workspace crosses and is
        // refused there, so the word is held to its declaration over the bridge too (the review of 736e5e318)
        self.admit_local(function)?;
        seat.admit(function)?;
        let mut encoder = Encoder::with_opcode(Opcode::LetGoDrafting);
        seat.encode(&mut encoder);
        let _: Unit = self.call(Opcode::LetGoDrafting, encoder)?;
        Ok(())
    }

    fn hold_drafting(&mut self, seat: &SeatContextRepr, held: bool) -> PluginResult<u64> {
        let function = GroupFunction::HoldDrafting;
        // the worker admits the seat's owner, as `let_go_drafting`'s
        self.admit_local(function)?;
        seat.admit(function)?;
        let mut encoder = Encoder::with_opcode(Opcode::HoldDrafting);
        seat.encode(&mut encoder);
        encoder.u32(u32::from(held));
        self.call(Opcode::HoldDrafting, encoder)
    }

    fn get_speech_patches(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<crate::plugin::repr::SpeechPatchesInfoRepr> {
        let function = GroupFunction::GetSpeechPatches;
        // the worker admits the model's owner, as `let_go_drafting`'s: a model nobody holds crosses and is refused
        // there, so the group is held to its declaration over the bridge too
        self.admit_local(function)?;
        context.admit(function)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetSpeechPatches);
        model.encode(&mut encoder);
        context.encode(&mut encoder);
        let answer: crate::plugin::repr::SpeechPatchesInfoRepr =
            self.call(Opcode::GetSpeechPatches, encoder)?;
        // Held to the one rule the in-process adapter holds it to.
        answer.admit().map_err(|error| self.lost(error))?;
        self.speech_patches
            .insert((model.0.raw, model.0.generation), answer);
        Ok(answer)
    }

    fn encode_reference(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        samples: &[f32],
        latents: &mut [f32],
    ) -> PluginResult<u64> {
        let function = GroupFunction::EncodeReference;
        self.admit_local(function)?;
        context.admit(function)?;
        // the model's answer, asked of the worker, which admits the owner first
        let info = self.get_speech_patches(model, context)?;
        let patches = info.admit_reference(samples.len(), latents.len())?;
        // **Both frames are bounded before the request is sent** (ADR-0012).
        let mut head = Encoder::new();
        model.encode(&mut head);
        context.encode(&mut head);
        if !speech_frame_fits(&[head.bytes.len(), 8, samples.len().saturating_mul(4), 8])
            || !verify_rows_reply_fits(1, latents.len())
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::EncodeReference);
        model.encode(&mut encoder);
        context.encode(&mut encoder);
        encoder.slice_f32(samples);
        encoder.usize(latents.len());
        let answer: EncodeMessage = self.call(Opcode::EncodeReference, encoder)?;
        let [row] = answer.values.as_slice() else {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        };
        let floats = usize::try_from(patches)
            .ok()
            .and_then(|patches| patches.checked_mul(info.patch_floats()));
        if answer.written != patches || Some(row.len()) != floats || row.len() > latents.len() {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        if let Some(head) = latents.get_mut(..row.len()) {
            head.copy_from_slice(row);
        }
        Ok(answer.written)
    }

    fn prefill_speech(
        &mut self,
        executable: ExecutableHandle,
        workspace: &SeatContextRepr,
        rows: &[crate::plugin::repr::SpeechPrefillRowInput<'_>],
    ) -> PluginResult<Vec<crate::plugin::repr::SpeechPrefillAnswerRepr>> {
        let function = GroupFunction::PrefillSpeech;
        self.admit_local(function)?;
        workspace.admit(function)?;
        if let Some(info) = self
            .speech_patches
            .get(&(workspace.model.0.raw, workspace.model.0.generation))
        {
            crate::plugin::repr::admit_speech_prefill_rows(info, rows)?;
        } else if rows.is_empty() || rows.len() > crate::plugin::repr::SPEECH_STEP_MAX_ROWS {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut head = Encoder::new();
        executable.encode(&mut head);
        workspace.encode(&mut head);
        let mut parts = vec![head.bytes.len(), 8];
        for row in rows {
            parts.extend([
                SPEECH_PREFILL_ROW_LEAST_BYTES,
                row.prompt
                    .positions
                    .len()
                    .saturating_mul(SPEECH_POSITION_BYTES),
                row.prompt.latents.len().saturating_mul(4),
                row.prompt.flow.len().saturating_mul(SPEECH_FLOW_STEP_BYTES),
            ]);
        }
        if !speech_frame_fits(&parts) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        // the worker admits the workspace's owner, as `let_go_drafting`'s
        let mut encoder = Encoder::with_opcode(Opcode::PrefillSpeech);
        executable.encode(&mut encoder);
        workspace.encode(&mut encoder);
        encoder.usize(rows.len());
        for row in rows {
            let prompt = &row.prompt;
            encoder.u32(row.slot);
            encoder.usize(prompt.positions.len());
            for position in prompt.positions {
                position.encode(&mut encoder);
            }
            encoder.slice_f32(prompt.latents);
            encoder.usize(prompt.flow.len());
            for step in prompt.flow {
                step.encode(&mut encoder);
            }
            encoder.u32(prompt.cfg.to_bits());
            encoder.u32(prompt.min_patches);
            encoder.u32(prompt.max_patches);
        }
        let answer: SpeechPrefillMessage = self.call(Opcode::PrefillSpeech, encoder)?;
        if crate::plugin::repr::SpeechPrefillAnswerRepr::admit_all(&answer.answers, rows.len())
            .is_err()
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        Ok(answer.answers)
    }

    fn step_speech_rows(
        &mut self,
        executable: ExecutableHandle,
        workspace: &SeatContextRepr,
        rows: &[crate::plugin::repr::SpeechStepInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> PluginResult<Vec<crate::plugin::repr::SpeechStepAnswerRepr>> {
        let function = GroupFunction::StepSpeechRows;
        self.admit_local(function)?;
        workspace.admit(function)?;
        let lengths: Vec<usize> = destinations.iter().map(|d| d.len()).collect();
        let info = self
            .speech_patches
            .get(&(workspace.model.0.raw, workspace.model.0.generation))
            .copied();
        if let Some(info) = info.as_ref() {
            crate::plugin::repr::admit_speech_rows(info, rows, &lengths)?;
        } else if rows.is_empty()
            || rows.len() > crate::plugin::repr::SPEECH_STEP_MAX_ROWS
            || lengths.len() != rows.len()
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        // **Both frames are bounded before the request is sent** (ADR-0012).
        let mut head = Encoder::new();
        executable.encode(&mut head);
        workspace.encode(&mut head);
        let mut parts = vec![head.bytes.len(), 8];
        for row in rows {
            parts.push(SPEECH_ROW_LEAST_BYTES);
            parts.push(row.noise.len().saturating_mul(4));
        }
        if !speech_frame_fits(&parts) || !synthesis_rows_reply_fits(&lengths) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        // the worker admits the workspace's owner, as `let_go_drafting`'s
        let mut encoder = Encoder::with_opcode(Opcode::StepSpeechRows);
        executable.encode(&mut encoder);
        workspace.encode(&mut encoder);
        encoder.usize(rows.len());
        for (row, length) in rows.iter().zip(&lengths) {
            encoder.u32(row.slot);
            encoder.u32(row.patch);
            encoder.slice_f32(row.noise);
            encoder.usize(*length);
        }
        let answer: SpeechRowsMessage = self.call(Opcode::StepSpeechRows, encoder)?;
        if answer.answers.len() != rows.len() || answer.values.len() != rows.len() {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        for ((row, written), length) in answer.answers.iter().zip(&answer.values).zip(&lengths) {
            let sound = info
                .as_ref()
                .is_none_or(|info| row.admit(info, *length).is_ok())
                && written.len() as u64 == row.samples
                && written.len() <= *length;
            if !sound {
                return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
            }
        }
        for (destination, written) in destinations.iter_mut().zip(&answer.values) {
            if let Some(head) = destination.get_mut(..written.len()) {
                head.copy_from_slice(written);
            }
        }
        Ok(answer.answers)
    }

    fn verify_call_rows(&mut self, workspace: &SeatContextRepr) -> PluginResult<u64> {
        let function = GroupFunction::VerifyCallRows;
        self.admit_local(function)?;
        workspace.admit(function)?;
        if workspace.slot != 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::VerifyCallRows);
        workspace.encode(&mut encoder);
        let answer: u64 = self.call(Opcode::VerifyCallRows, encoder)?;
        let Some(rows) = crate::plugin::repr::verify_call_rows_of(answer) else {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        };
        Ok(rows.min(crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS))
    }

    fn begin_graph_load(
        &mut self,
        device: DeviceHandle,
        context: &ModelLoadContextRepr,
        artifact_bytes: &[u8],
        artifact_hash: ContentHashRepr,
        load: &crate::plugin::graph::GraphLoad<'_>,
    ) -> PluginResult<GraphLoadAnswerRepr> {
        let function = GroupFunction::BeginGraphLoad;
        let malformed = || PluginRefusal::MalformedBuffer { function };
        self.fence(device.0)?;
        context.admit(function)?;
        let record = crate::plugin::graph::admit_graph_load(load, function)?;
        artifact_hash.to_hash().map_err(|_| malformed())?;
        if artifact_bytes.is_empty() || artifact_bytes.len() > 64 * 1024 * 1024 {
            return Err(malformed());
        }
        self.device_owner(device, context.security, function)?;
        let device_key = (device.0.raw, device.0.generation);
        let device_context = self
            .device_contexts
            .get(&device_key)
            .copied()
            .ok_or_else(malformed)?;
        if self.closing_devices.contains(&device_key)
            || context.device_incarnation != device.0.generation
        {
            return Err(malformed());
        }
        self.graph_models.try_reserve(1).map_err(|_| malformed())?;
        Self::reserve_fence(&mut self.closing_devices, device_key)?;
        self.make_room(true);
        Self::reserve_record(&mut self.model_loads, MAX_HOST_MODEL_RECORDS, function)?;
        Self::reserve_record(&mut self.load_workspaces, MAX_HOST_MODEL_RECORDS, function)?;
        Self::reserve_record(&mut self.workspaces, MAX_HOST_MODEL_RECORDS, function)?;
        self.graph_workspaces
            .try_reserve(1)
            .map_err(|_| malformed())?;
        self.closing_devices.insert(device_key);
        // **Staged exactly** (S4d E2): one buffer of the frame's exact length, encoded from the
        // borrowed load, released once written.
        self.release_frames();
        let ports = (load.inputs.len() as u64).saturating_add(load.outputs.len() as u64);
        let mut encoder = Encoder::exact(
            Opcode::BeginGraphLoad,
            begin_graph_load_request_bytes(artifact_bytes.len() as u64, ports),
        );
        device.encode(&mut encoder);
        context.encode(&mut encoder);
        artifact_hash.encode(&mut encoder);
        encoder.slice_u8(artifact_bytes);
        encode_graph_load(&mut encoder, load);
        let answer: GraphLoadAnswerRepr = match self.call_staged(
            Opcode::BeginGraphLoad,
            encoder,
            GRAPH_LOAD_REPLY_BYTES,
            GraphLoadAnswerRepr::decode,
        ) {
            Ok(answer) => answer,
            Err(error) => {
                if !self.terminal {
                    self.closing_devices.remove(&device_key);
                }
                return Err(error);
            }
        };
        let load_key = (answer.load.0.raw, answer.load.0.generation);
        let workspace_key = (answer.workspace.0.raw, answer.workspace.0.generation);
        if crate::plugin::graph::admit_graph_load_answer(&answer, record.seats, function).is_err()
            || answer.load.0.generation != self.generation
            || answer.workspace.0.generation != self.generation
            || self.model_loads.contains_key(&load_key)
            || self.load_workspaces.contains_key(&load_key)
            || self.workspaces.contains_key(&workspace_key)
            || self
                .reclaimed
                .contains_key(&(KIND_LOAD, load_key.0, load_key.1))
            || self
                .reclaimed
                .contains_key(&(KIND_WORKSPACE, workspace_key.0, workspace_key.1))
        {
            return self.terminal(Err(malformed()));
        }
        self.model_loads.insert(
            load_key,
            ModelOwner {
                device: device_key,
                physical_device: device_context.physical_device,
                security: context.security,
            },
        );
        self.load_workspaces.insert(load_key, answer.workspace);
        self.workspaces.insert(
            workspace_key,
            WorkspaceOwner {
                model: (0, 0),
                device: device_key,
                security: context.security,
                released: false,
                aborted: false,
            },
        );
        self.graph_workspaces.insert(workspace_key, record);
        self.closing_devices.remove(&device_key);
        Ok(answer)
    }

    fn enqueue_graph(
        &mut self,
        _seat: &SeatContextRepr,
        _requests: &mut [crate::plugin::graph::GraphRequest<'_, '_>],
        _ticket: u64,
    ) -> PluginResult<()> {
        // a lost worker answers as itself, an alive one that the group is absent
        self.admit_local(GroupFunction::EnqueueGraph)?;
        Err(graph_async_absent(GroupFunction::EnqueueGraph))
    }

    fn poll_graph(
        &mut self,
        _seat: &SeatContextRepr,
        _ticket: u64,
    ) -> PluginResult<crate::plugin::repr::StepStateRepr> {
        self.admit_local(GroupFunction::PollGraph)?;
        Err(graph_async_absent(GroupFunction::PollGraph))
    }

    fn collect_graph(
        &mut self,
        _seat: &SeatContextRepr,
        _ticket: u64,
        _requests: &mut [crate::plugin::graph::GraphRequest<'_, '_>],
    ) -> PluginResult<u64> {
        self.admit_local(GroupFunction::CollectGraph)?;
        Err(graph_async_absent(GroupFunction::CollectGraph))
    }

    fn run_graph(
        &mut self,
        seat: &SeatContextRepr,
        requests: &mut [crate::plugin::graph::GraphRequest<'_, '_>],
    ) -> PluginResult<u64> {
        let function = GroupFunction::RunGraph;
        let malformed = || PluginRefusal::MalformedBuffer { function };
        seat.admit(function)?;
        self.admit_owner_of_any_kind(
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
            function,
        )?;
        let record = self
            .graph_workspaces
            .get(&(seat.workspace.0.raw, seat.workspace.0.generation))
            .cloned()
            .ok_or_else(malformed)?;
        if seat.slot >= record.seats {
            return Err(malformed());
        }
        crate::plugin::graph::admit_graph_run(&record, requests, function)?;
        // **Both bounds before the frame is sent** (ADR-0012, ADR-0045): the request with its
        // input bytes, and the reply at the outputs' capacities, so no reply is ever cut short.
        // The same sizes give the request's exact length and the reply's largest (S4d E2).
        let (request_length, reply_limit) = {
            let sizes = crate::plugin::graph::run_graph_sizes(requests);
            crate::plugin::graph::admit_graph_transport(&sizes, function)?;
            (
                run_graph_request_bytes(&sizes),
                run_graph_reply_bytes(&sizes)
                    .and_then(|bytes| usize::try_from(bytes).ok())
                    .ok_or_else(malformed)?,
            )
        };
        // **Staged exactly** (S4d E2): the retained buffers go first, the request is encoded from
        // the caller's borrowed inputs into one buffer of exactly its length, and that buffer is
        // released once written, before the reply is reserved.
        self.release_frames();
        let mut encoder = Encoder::exact(Opcode::RunGraph, request_length);
        seat.encode(&mut encoder);
        encode_run_graph_requests(&mut encoder, requests);
        let expected: &[crate::plugin::graph::GraphRequest<'_, '_>] = requests;
        let reply = self.call_staged(Opcode::RunGraph, encoder, reply_limit, |decoder| {
            decode_run_graph_reply(decoder, expected, function)
        })?;
        // Every answered word passes the host's own checks against its own copy of the load
        // before a byte is copied.
        let capacities: Vec<Vec<u64>> = requests
            .iter()
            .map(|request| {
                request
                    .outputs
                    .iter()
                    .map(|output| output.bytes.len() as u64)
                    .collect()
            })
            .collect();
        let inputs: Vec<&[crate::plugin::graph::GraphTensor<'_>]> =
            requests.iter().map(|request| request.inputs).collect();
        if reply.answered != requests.len() as u64
            || crate::plugin::graph::admit_graph_answer(
                &record,
                &inputs,
                &capacities,
                &reply.answers,
                function,
            )
            .is_err()
        {
            return Err(self.lost(malformed()));
        }
        drop(inputs);
        drop(capacities);
        // **Straight from the received frame into the caller's outputs** (S4d E2): no decoded
        // copy of any row. Every row is found and fits its output before the first is copied
        // (round 3, F6), so a reply that fences leaves no output partly written; a row that
        // cannot be found is refused through `lost` like every other malformed reply.
        let frame = self.receive.payload();
        let row = |start: &usize, written: u64| {
            let length = usize::try_from(written).ok()?;
            frame.get(*start..start.checked_add(length)?)
        };
        let mut rows = reply.rows.iter();
        let found = requests
            .iter()
            .zip(&reply.answers)
            .all(|(request, answers)| {
                request
                    .outputs
                    .iter()
                    .zip(answers)
                    .all(|(output, answered)| {
                        rows.next()
                            .and_then(|start| row(start, answered.written))
                            .is_some_and(|row| row.len() <= output.bytes.len())
                    })
            });
        if !found {
            return Err(self.lost(malformed()));
        }
        let mut rows = reply.rows.iter();
        for (request, answers) in requests.iter_mut().zip(&reply.answers) {
            for (output, answered) in request.outputs.iter_mut().zip(answers) {
                // Found and fitting above; nothing here can refuse.
                if let Some(row) = rows.next().and_then(|start| row(start, answered.written))
                    && let Some(destination) = output.bytes.get_mut(..row.len())
                {
                    destination.copy_from_slice(row);
                }
                output.rank = answered.rank;
                output.shape = answered.shape;
                output.written = answered.written;
            }
        }
        self.receive.release_payload();
        Ok(reply.answered)
    }

    fn release_seat(&mut self, seat: &SeatContextRepr) -> PluginResult<()> {
        let function = GroupFunction::ReleaseSeat;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::ReleaseSeat);
        seat.encode(&mut encoder);
        let _: Unit = self.call(Opcode::ReleaseSeat, encoder)?;
        Ok(())
    }

    // ---- seat lifecycle (ADR-0067, group 38) ----------------------------------------------------

    fn acquire_seat(
        &mut self,
        workspace: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SeatAcquireRepr> {
        let function = GroupFunction::AcquireSeat;
        self.admit_local(function)?;
        self.admit_seat(workspace, function)?;
        if workspace.slot != 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::AcquireSeat);
        workspace.encode(&mut encoder);
        let answer: crate::plugin::repr::SeatAcquireRepr =
            self.call(Opcode::AcquireSeat, encoder)?;
        // The rule the in-process adapter holds the answer to: an id beside a refused pool, or a
        // refused pool beside no code, is a lost incarnation.
        answer.admit().map_err(|error| self.lost(error))?;
        Ok(answer)
    }

    fn retire_seat(&mut self, seat: &SeatContextRepr) -> PluginResult<()> {
        let function = GroupFunction::RetireSeat;
        self.admit_local(function)?;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::RetireSeat);
        seat.encode(&mut encoder);
        let _: Unit = self.call(Opcode::RetireSeat, encoder)?;
        Ok(())
    }

    fn get_seat_supply(
        &mut self,
        workspace: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SeatSupplyRepr> {
        let function = GroupFunction::GetSeatSupply;
        self.admit_local(function)?;
        self.admit_seat(workspace, function)?;
        if workspace.slot != 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::GetSeatSupply);
        workspace.encode(&mut encoder);
        let answer: crate::plugin::repr::SeatSupplyRepr =
            self.call(Opcode::GetSeatSupply, encoder)?;
        answer.admit().map_err(|error| self.lost(error))?;
        Ok(answer)
    }

    fn stage_side_rows_behind(
        &mut self,
        _workspace: &SeatContextRepr,
        _ticket: u64,
        _rows: &crate::plugin::repr::StepSideRows,
    ) -> PluginResult<()> {
        // a lost worker answers as itself, an alive one that the word is absent
        self.admit_local(GroupFunction::StageSideRowsBehind)?;
        Err(PluginRefusal::CapabilityWithoutFunction {
            group: crate::plugin::groups::FunctionGroup::StepSideRows,
            function: GroupFunction::StageSideRowsBehind,
            capability: "side-rows-behind (never over the worker bridge)",
        })
    }

    fn stage_side_rows(
        &mut self,
        workspace: &SeatContextRepr,
        rows: &crate::plugin::repr::StepSideRows,
    ) -> PluginResult<()> {
        let function = GroupFunction::StageSideRows;
        self.admit_local(function)?;
        workspace.admit(function)?;
        if workspace.slot != 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let steps = rows.steps();
        rows.repr(&steps).admit()?;
        // **Bounded before anything is encoded** (ADR-0012): a payload whose frame could not fit is the word's own
        // refusal here, never a frame the worker is sent
        let mut context = Encoder::new();
        workspace.encode(&mut context);
        let frame = [
            4,
            context.bytes.len(),
            8,
            steps.len().saturating_mul(STEP_ENCODED_BYTES),
            8,
            8,
            rows.bytes().len(),
        ]
        .iter()
        .try_fold(0_usize, |sum, part| sum.checked_add(*part));
        if frame.is_none_or(|frame| frame > MAX_FRAME_PAYLOAD) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.admit_seat(workspace, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::StageSideRows);
        workspace.encode(&mut encoder);
        encoder.usize(steps.len());
        for step in &steps {
            step.encode(&mut encoder);
        }
        encoder.u32(rows.heads());
        encoder.u32(rows.row_bytes());
        encoder.slice_u8(rows.bytes());
        let _: Unit = self.call(Opcode::StageSideRows, encoder)?;
        Ok(())
    }

    fn pin_seat(&mut self, seat: &SeatContextRepr, pinned: u32) -> PluginResult<()> {
        let function = GroupFunction::PinSeat;
        self.admit_local(function)?;
        self.admit_seat(seat, function)?;
        if pinned > 1 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let mut encoder = Encoder::with_opcode(Opcode::PinSeat);
        seat.encode(&mut encoder);
        encoder.u32(pinned);
        let _: Unit = self.call(Opcode::PinSeat, encoder)?;
        Ok(())
    }

    fn spill_seat(&mut self, seat: &SeatContextRepr, blocks: u64) -> PluginResult<u64> {
        let function = GroupFunction::SpillSeat;
        self.admit_local(function)?;
        self.admit_seat(seat, function)?;
        if blocks == 0 {
            return Ok(0);
        }
        let mut encoder = Encoder::with_opcode(Opcode::SpillSeat);
        seat.encode(&mut encoder);
        encoder.u64(blocks);
        let moved: u64 = self.call(Opcode::SpillSeat, encoder)?;
        if moved > blocks {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        Ok(moved)
    }

    // ---- serving support (ADR-0037, group 16) ---------------------------------------------------

    fn set_prefix_store_budget(&mut self, seat: &SeatContextRepr, bytes: u64) -> PluginResult<()> {
        let function = GroupFunction::SetPrefixStoreBudget;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::SetPrefixStoreBudget);
        seat.encode(&mut encoder);
        encoder.u64(bytes);
        let _: Unit = self.call(Opcode::SetPrefixStoreBudget, encoder)?;
        Ok(())
    }

    fn get_placement_ledger(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<PlacementLedgerRepr> {
        let function = GroupFunction::GetPlacementLedger;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetPlacementLedger);
        seat.encode(&mut encoder);
        let answer: PlacementLedgerRepr = self.call(Opcode::GetPlacementLedger, encoder)?;
        // **The ledger's one missing figure** (ADR-0040 §4), asked of the worker on its own opcode
        // and held to the disk ceiling this client saw set on the model's load. A worker whose
        // plugin does not declare group 19 answers the host's undeclared refusal, and its models
        // stream nothing: the ledger is then held to the rule it always was, so answering
        // "undeclared" for a model that streams only makes its ledger fail.
        let weights_on_disk = match self.get_weights_on_disk(seat) {
            Ok(report) => report.weights_on_disk,
            Err(
                PluginRefusal::CapabilityWithoutFunction { .. }
                | PluginRefusal::CapabilityWithoutGroup { .. }
                | PluginRefusal::Bridged {
                    code:
                        crate::plugin::error::RefusalCode::CAPABILITY_WITHOUT_FUNCTION
                        | crate::plugin::error::RefusalCode::CAPABILITY_WITHOUT_GROUP,
                    ..
                },
            ) if !self.terminal => 0,
            Err(error) => return Err(crate::plugin::hosting::as_ledger_refusal(error)),
        };
        answer
            .admit(weights_on_disk)
            .map_err(|error| self.lost(error))?;
        Ok(answer)
    }

    fn get_weights_on_disk(&mut self, seat: &SeatContextRepr) -> PluginResult<WeightsOnDiskRepr> {
        let function = GroupFunction::GetWeightsOnDisk;
        self.admit_local(function)?;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetWeightsOnDisk);
        seat.encode(&mut encoder);
        let answer: WeightsOnDiskRepr = self.call(Opcode::GetWeightsOnDisk, encoder)?;
        let ceiling = crate::plugin::hosting::disk_ceiling_of(
            self.sealed_loads.iter(),
            |load| self.disk_ceilings.get(load).copied(),
            seat.model,
        );
        crate::plugin::hosting::admit_weights_on_disk(&answer, ceiling, function)
            .map_err(|error| self.lost(error))?;
        Ok(answer)
    }

    fn get_unit_tiers(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::UnitTierLedgerRepr> {
        let function = GroupFunction::GetUnitTiers;
        self.admit_local(function)?;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetUnitTiers);
        seat.encode(&mut encoder);
        let answer: crate::plugin::repr::UnitTierLedgerRepr =
            self.call(Opcode::GetUnitTiers, encoder)?;
        let ceiling = crate::plugin::hosting::disk_ceiling_of(
            self.sealed_loads.iter(),
            |load| self.disk_ceilings.get(load).copied(),
            seat.model,
        );
        let homes_set = crate::plugin::hosting::disk_ceiling_of(
            self.sealed_loads.iter(),
            |load| self.unit_homes.contains(load).then_some(1),
            seat.model,
        ) != 0;
        crate::plugin::repr::admit_unit_tiers(&answer, ceiling, homes_set)
            .map_err(|error| self.lost(error))?;
        Ok(answer)
    }

    fn get_stage_ledger(
        &mut self,
        seat: &SeatContextRepr,
        stage: u32,
    ) -> PluginResult<PlacementLedgerRepr> {
        let function = GroupFunction::GetStageLedger;
        self.admit_local(function)?;
        self.admit_seat(seat, function)?;
        crate::plugin::hosting::admit_stage_index(stage, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetStageLedger);
        seat.encode(&mut encoder);
        encoder.u32(stage);
        let answer: PlacementLedgerRepr = self.call(Opcode::GetStageLedger, encoder)?;
        let ceiling = crate::plugin::hosting::disk_ceiling_of(
            self.sealed_loads.iter(),
            |load| self.disk_ceilings.get(load).copied(),
            seat.model,
        );
        crate::plugin::hosting::admit_stage_ledger(&answer, ceiling, function)
            .map_err(|error| self.lost(error))?;
        Ok(answer)
    }

    fn get_precision_plan(
        &mut self,
        seat: &SeatContextRepr,
        out: &mut [PrecisionRoleRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::GetPrecisionPlan;
        self.admit_local(function)?;
        self.admit_seat(seat, function)?;
        crate::plugin::hosting::admit_precision_destination(out.len(), function)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetPrecisionPlan);
        seat.encode(&mut encoder);
        encoder.usize(out.len());
        let PrecisionRolesMessage(plan) = self.call(Opcode::GetPrecisionPlan, encoder)?;
        if plan.len() > out.len()
            || crate::plugin::repr::admit_effective_plan(&plan, function).is_err()
        {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        if let Some(destination) = out.get_mut(..plan.len()) {
            destination.copy_from_slice(&plan);
        }
        Ok(plan.len() as u64)
    }

    fn get_tensor_links(
        &mut self,
        seat: &SeatContextRepr,
        out: &mut [crate::plugin::repr::TensorLinkRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::GetTensorLinks;
        self.admit_local(function)?;
        self.admit_seat(seat, function)?;
        crate::plugin::hosting::admit_links_destination(out.len(), function)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetTensorLinks);
        seat.encode(&mut encoder);
        encoder.usize(out.len());
        let TensorLinksMessage(links) = self.call(Opcode::GetTensorLinks, encoder)?;
        if links.len() > out.len() || crate::plugin::repr::admit_tensor_links(&links).is_err() {
            return Err(self.lost(PluginRefusal::MalformedBuffer { function }));
        }
        if let Some(destination) = out.get_mut(..links.len()) {
            destination.copy_from_slice(&links);
        }
        Ok(links.len() as u64)
    }

    fn get_tensor_composition(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::TensorCompositionRepr> {
        let function = GroupFunction::GetTensorComposition;
        self.admit_local(function)?;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::GetTensorComposition);
        seat.encode(&mut encoder);
        let answer: crate::plugin::repr::TensorCompositionRepr =
            self.call(Opcode::GetTensorComposition, encoder)?;
        // Admitted again on this side: a worker that answers no composition the ABI defines is a
        // lost incarnation, as an inadmissible ledger is.
        answer.admit().map_err(|error| self.lost(error))?;
        Ok(answer)
    }

    fn last_step_occupancy(&mut self, seat: &SeatContextRepr) -> PluginResult<u64> {
        let function = GroupFunction::LastStepOccupancy;
        self.admit_seat(seat, function)?;
        let mut encoder = Encoder::with_opcode(Opcode::LastStepOccupancy);
        seat.encode(&mut encoder);
        self.call(Opcode::LastStepOccupancy, encoder)
    }
}

impl<S: Read + Write> BridgeClient<S> {
    /// The records this client's event registry holds (ADR-0036 witnesses). The worker's own
    /// registry is read from the adapter its exit retains.
    #[cfg(any(test, feature = "fixture"))]
    #[must_use]
    pub fn event_record_counts(&self) -> crate::plugin::session::EventRecordCounts {
        self.event_registry.record_counts()
    }

    /// The one wait of both [`BackendAdapter::wait_event`] and
    /// [`BackendAdapter::wait_event_retiring_front`]: each goes out on its own opcode, so the
    /// worker keeps what the client keeps (ADR-0036).
    fn wait_event_with(
        &mut self,
        event: EventHandle,
        timeout_nanoseconds: u64,
        retention: WaitRetention,
    ) -> PluginResult<()> {
        if self.terminal {
            return Err(PluginRefusal::WorkerLost {
                incarnation: self.generation,
            });
        }
        self.admit_local(GroupFunction::WaitEvent)?;
        self.validate_cleanup_handle(GroupFunction::WaitEvent, event.0)?;
        if self
            .event_registry
            .query(event, GroupFunction::WaitEvent)?
            .is_some()
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::WaitEvent,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        let opcode = match retention {
            WaitRetention::KeepTerminal => Opcode::WaitEvent,
            WaitRetention::RetireWithFront => Opcode::WaitEventRetiringFront,
        };
        let mut encoder = Encoder::with_opcode(opcode);
        event.encode(&mut encoder);
        encoder.u64(timeout_nanoseconds);
        let result = self.cleanup_call::<Unit>(opcode, encoder).map(|Unit| ());
        if result.is_ok() {
            self.event_registry.retire_waited(event, retention)?;
        }
        match &result {
            Err(PluginRefusal::Bridged {
                status:
                    crate::plugin::status::Status::PANIC | crate::plugin::status::Status::DEVICE_LOST,
                ..
            })
            | Err(PluginRefusal::BridgeProtocol { .. })
            | Err(PluginRefusal::WorkerLost { .. }) => {
                self.event_registry.mark_event_uncertain(event);
            }
            _ => {}
        }
        result
    }

    /// Refuses a group-15 call whose workspace this client does not hold under this envelope.
    ///
    /// The host's retained record is the same one the nine model functions are checked against, so
    /// a seat naming another tenant's workspace never reaches the socket.
    fn admit_workspace_owner(
        &self,
        model: ModelHandle,
        workspace: WorkspaceHandle,
        security: SecurityEnvelope,
        device_incarnation: u64,
        function: GroupFunction,
    ) -> PluginResult<()> {
        // **No separate fence, deliberately.** The retained record is keyed on the handle *and*
        // its generation, so a handle from a fenced incarnation misses the map and is refused as a
        // workspace this client does not hold — which is exactly what the in-process arm answers.
        // A fence here would make the two hosting modes give two different refusals for one
        // mistake, and equivalence at this seam is a Stage 2 acceptance criterion.
        //
        // **The load kind first** (ADR-0045): a decoder's seat word on a graph's workspace is
        // refused here, as the in-process arm refuses it.
        if self
            .graph_workspaces
            .contains_key(&(workspace.0.raw, workspace.0.generation))
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.admit_owner_of_any_kind(model, workspace, security, device_incarnation, function)
    }

    /// The ownership half of a seat word's preamble, whatever minted the workspace.
    fn admit_owner_of_any_kind(
        &self,
        model: ModelHandle,
        workspace: WorkspaceHandle,
        security: SecurityEnvelope,
        device_incarnation: u64,
        function: GroupFunction,
    ) -> PluginResult<()> {
        let owner = self
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .copied()
            .ok_or(PluginRefusal::MalformedBuffer { function })?;
        if owner.security != security
            || owner.device.1 != device_incarnation
            || owner.model != (model.0.raw, model.0.generation)
            || owner.model == (0, 0)
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        if owner.released {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        Ok(())
    }

    /// **Whether the device a workspace lives on declared `sampled-soft-cap`** (ABI 71), as its `get_capabilities`
    /// answered through this client; a device never asked declared nothing.
    fn soft_cap_declared(&self, workspace: WorkspaceHandle) -> bool {
        self.workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .and_then(|owner| self.device_contexts.get(&owner.device))
            .is_some_and(|context| {
                context.predicates
                    & crate::plugin::groups::CapabilityPredicate::SampledSoftCap.mask()
                    != 0
            })
    }

    fn admit_seat(&self, seat: &SeatContextRepr, function: GroupFunction) -> PluginResult<()> {
        seat.admit(function)?;
        self.admit_workspace_owner(
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
            function,
        )
    }

    /// The client's preamble of a group 28 word (ADR-0052): the share's own admission and the
    /// workspace's owner, before anything is encoded.
    fn admit_share(
        &self,
        share: &crate::plugin::repr::PrefixShareRepr,
        function: GroupFunction,
    ) -> PluginResult<()> {
        share.admit(function)?;
        self.admit_workspace_owner(
            share.model,
            share.workspace,
            share.security,
            share.device_incarnation,
            function,
        )
    }

    /// The client's preamble of a group 43 transfer word (ABI 49): the image word's own admission
    /// with its window and the workspace's owner, before anything is encoded.
    fn admit_seat_image(
        &self,
        image: &crate::plugin::repr::SeatImageRepr,
        window: usize,
        function: GroupFunction,
    ) -> PluginResult<()> {
        image.admit_window(function, window)?;
        self.admit_workspace_owner(
            image.seat.model,
            image.seat.workspace,
            image.seat.security,
            image.seat.device_incarnation,
            function,
        )
    }

    /// The client's preamble of a group 30 word (ADR-0054): the transfer's own admission with its
    /// window and the workspace's owner, before anything is encoded.
    fn admit_transfer(
        &self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        window: usize,
        function: GroupFunction,
    ) -> PluginResult<()> {
        transfer.admit_window(function, window)?;
        self.admit_workspace_owner(
            transfer.share.model,
            transfer.share.workspace,
            transfer.share.security,
            transfer.share.device_incarnation,
            function,
        )
    }

    fn admit_prefix(
        &self,
        prefix: &PrefixContextRepr,
        function: GroupFunction,
    ) -> PluginResult<()> {
        prefix.admit(function)?;
        self.admit_workspace_owner(
            prefix.model,
            prefix.workspace,
            prefix.security,
            prefix.device_incarnation,
            function,
        )
    }
}

impl<S: Read + Write> WorkerTransport for BridgeClient<S> {
    fn worker_owner_state(&self) -> WorkerOwnerState {
        if self.terminal {
            WorkerOwnerState::Terminal
        } else {
            WorkerOwnerState::Clear
        }
    }

    fn prepare_worker_exit(&mut self) -> PluginResult<WorkerOwnerState> {
        Ok(self.worker_owner_state())
    }
}

/// The adapter input already retained by the original worker entry.
#[derive(Debug)]
pub enum WorkerAdapterInput<A> {
    Existing(A),
    Construct,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkerEntryPhase {
    NotEntered,
    Entered,
    Returned,
}

/// The disposition of the original whole worker, independent of financial retirement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerDisposition {
    CleanShutdown,
    PeerClosed,
    Refused,
    Quarantined,
}

/// The initialized physical receive prefixes retained by the original worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerReceiveProgress {
    pub initialized_header_bytes: usize,
    pub initialized_payload_bytes: usize,
}

struct SourceInstallationAnswer {
    context: SourceOperationContext,
    status: u32,
}

wire_struct!(SourceInstallationAnswer {
    context: nested,
    status: u32,
});

struct OriginalWorkerInstallation {
    registration: crate::plugin::source_parent_gate::SourceParentRegistrationLease,
    device: DeviceHandle,
    context: SourceOperationContext,
    endpoint: SourceParentEndpoint,
    reply: Option<SourceParentInstallReply>,
}

struct OriginalWorkerModelBegin {
    operation: SourceOperationContext,
    reply: Option<crate::plugin::hosting::SourceModelBeginReply>,
}

/// Retains the actual worker inputs, construction and transport owners through Closing.
pub struct WorkerServeBody<A, S> {
    adapter: Option<A>,
    stream: S,
    generation: u64,
    constructor_phase: WorkerEntryPhase,
    serve_phase: WorkerEntryPhase,
    constructor_refusal: Option<PluginRefusal>,
    constructor_panic: Option<Box<dyn std::any::Any + Send>>,
    reply: Vec<u8>,
    receive: OriginalFrameIo,
    write: OriginalFrameIo,
    reply_reservation: Option<BridgeReservationCause>,
    dispatch_refusal: Option<PluginRefusal>,
    operation_refusal: Option<PluginRefusal>,
    secondary_refusal: Option<PluginRefusal>,
    dispatch_panic: Option<Box<dyn std::any::Any + Send>>,
    #[expect(
        dead_code,
        reason = "ADR-0035 worker source forwarding (TF-P02-068): the host-side duplex service and the worker-side registration producer are not built, so nothing enters this path yet"
    )]
    source_duplex: Option<OriginalSourceDuplex>,
    model_begin_replies: [Option<OriginalWorkerModelBegin>; MAX_HOST_MODEL_RECORDS],
    source_registration: Option<crate::plugin::source_parent_gate::SourceParentRegistrationLease>,
    source_installations: [Option<OriginalWorkerInstallation>; MAX_HOST_MODEL_RECORDS],
    #[expect(
        dead_code,
        reason = "ADR-0035 worker source forwarding (TF-P02-068): the host-side duplex service and the worker-side registration producer are not built, so nothing enters this path yet"
    )]
    source_callback: std::cell::RefCell<crate::plugin::source_parent_gate::OriginalSourceCallback>,
    preparation_refusal: Option<PluginRefusal>,
    disposition_refusal: Option<PluginRefusal>,
    disposition: Option<WorkerDisposition>,
}

impl<A, S> std::fmt::Debug for WorkerServeBody<A, S> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WorkerServeBody")
            .field("generation", &self.generation)
            .field("constructor_phase", &self.constructor_phase)
            .field("serve_phase", &self.serve_phase)
            .field("constructor_refusal", &self.constructor_refusal)
            .field(
                "constructor_panic_retained",
                &self.constructor_panic.is_some(),
            )
            .field("receive", &self.receive)
            .field("write", &self.write)
            .field("reply_reservation", &self.reply_reservation)
            .field("dispatch_refusal", &self.dispatch_refusal)
            .field("operation_refusal", &self.operation_refusal)
            .field("secondary_refusal", &self.secondary_refusal)
            .field("dispatch_panic_retained", &self.dispatch_panic.is_some())
            .field("preparation_refusal", &self.preparation_refusal)
            .field("disposition_refusal", &self.disposition_refusal)
            .field("disposition", &self.disposition)
            .finish_non_exhaustive()
    }
}

impl<A, S> WorkerServeBody<A, S> {
    #[must_use]
    pub fn holding(adapter: WorkerAdapterInput<A>, stream: S, generation: u64) -> Self {
        let (adapter, constructor_phase) = match adapter {
            WorkerAdapterInput::Existing(adapter) => (Some(adapter), WorkerEntryPhase::Returned),
            WorkerAdapterInput::Construct => (None, WorkerEntryPhase::NotEntered),
        };
        Self {
            adapter,
            stream,
            generation,
            constructor_phase,
            serve_phase: WorkerEntryPhase::NotEntered,
            constructor_refusal: None,
            constructor_panic: None,
            reply: Vec::new(),
            receive: OriginalFrameIo::holding(),
            write: OriginalFrameIo::holding(),
            reply_reservation: None,
            dispatch_refusal: None,
            operation_refusal: None,
            secondary_refusal: None,
            dispatch_panic: None,
            source_duplex: None,
            model_begin_replies: std::array::from_fn(|_| None),
            source_registration: None,
            source_installations: std::array::from_fn(|_| None),
            source_callback: std::cell::RefCell::new(
                crate::plugin::source_parent_gate::OriginalSourceCallback::holding(),
            ),
            preparation_refusal: None,
            disposition_refusal: None,
            disposition: None,
        }
    }

    /// Retains a thread-observed registration for lower-transport fixture conformance.
    #[cfg(feature = "fixture")]
    pub fn associate_fixture_source_registration(
        &mut self,
        context: &SourceOperationContext,
    ) -> Result<(), crate::plugin::source_parent_gate::SourceGateRefusal> {
        use crate::plugin::source_parent_gate::{
            SourceGateRefusal, SourceParentRegistrationLease, SourceThreadObservation,
        };
        context
            .admit_installation(GroupFunction::InstallSourceParent)
            .map_err(|_| SourceGateRefusal::InvalidHeader)?;
        let mut observation = SourceThreadObservation::prepare();
        observation.observe()?;
        let registration = SourceParentRegistrationLease::retain_unpublished(
            context.endpoint_id,
            context.parent_incarnation,
            context.transport_incarnation,
            &observation,
        )?;
        self.associate_source_registration(registration)
    }

    #[cfg_attr(
        not(feature = "fixture"),
        expect(
            dead_code,
            reason = "ADR-0035 worker source forwarding (TF-P02-068): the host-side duplex service and the worker-side registration producer are not built, so nothing enters this path yet"
        )
    )]
    pub(crate) fn associate_source_registration(
        &mut self,
        registration: crate::plugin::source_parent_gate::SourceParentRegistrationLease,
    ) -> Result<(), crate::plugin::source_parent_gate::SourceGateRefusal> {
        use crate::plugin::source_parent_gate::SourceGateRefusal;
        if self.serve_phase != WorkerEntryPhase::NotEntered
            || self.disposition.is_some()
            || self.source_registration.is_some()
        {
            return Err(SourceGateRefusal::Reentrant);
        }
        let context = registration.installation_context()?;
        if context.transport_incarnation != self.generation {
            return Err(SourceGateRefusal::WrongRegistration);
        }
        self.source_registration = Some(registration);
        Ok(())
    }

    pub fn construct<F: FnOnce() -> PluginResult<A>>(&mut self, factory: F) {
        if self.constructor_phase != WorkerEntryPhase::NotEntered
            || self.serve_phase != WorkerEntryPhase::NotEntered
            || self.disposition.is_some()
        {
            return;
        }
        self.constructor_phase = WorkerEntryPhase::Entered;
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(factory)) {
            Ok(Ok(adapter)) => self.adapter = Some(adapter),
            Ok(Err(cause)) => self.constructor_refusal = Some(cause),
            Err(payload) => self.constructor_panic = Some(payload),
        }
        self.constructor_phase = WorkerEntryPhase::Returned;
    }

    pub fn adapter(&self) -> Option<&A> {
        self.adapter.as_ref()
    }

    pub fn stream(&self) -> &S {
        &self.stream
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn receive_progress(&self) -> WorkerReceiveProgress {
        WorkerReceiveProgress {
            initialized_header_bytes: self.receive.header_observed,
            initialized_payload_bytes: self.receive.payload_observed,
        }
    }

    pub fn constructor_refusal(&self) -> Option<&PluginRefusal> {
        self.constructor_refusal.as_ref()
    }

    pub fn panic(&self) -> Option<crate::plugin::RetainedPanicView<'_>> {
        self.constructor_panic
            .as_deref()
            .or(self.dispatch_panic.as_deref())
            .or(self.receive.panic.as_deref())
            .or(self.write.panic.as_deref())
            .map(crate::plugin::RetainedPanicView::new)
    }

    pub fn dispatch_refusal(&self) -> Option<&PluginRefusal> {
        self.dispatch_refusal
            .as_ref()
            .or(self.operation_refusal.as_ref())
            .or(self.preparation_refusal.as_ref())
            .or(self.disposition_refusal.as_ref())
    }

    pub fn io_refusal(&self) -> Option<&std::io::Error> {
        self.receive.io_refusal()
    }

    pub fn reply_write_refusal(&self) -> Option<&std::io::Error> {
        self.write.io_refusal()
    }

    pub fn allocation_refusal(&self) -> Option<&std::collections::TryReserveError> {
        match self.reply_reservation.as_ref() {
            Some(BridgeReservationCause::Allocation(cause)) => Some(cause),
            Some(BridgeReservationCause::Injected) | None => self.receive.allocation_refusal(),
        }
    }

    pub fn preparation_refusal(&self) -> Option<&PluginRefusal> {
        self.preparation_refusal.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn adapter_for_fixture_retirement(&mut self) -> Option<&mut A> {
        self.adapter.as_mut()
    }

    pub fn disposition(&self) -> Option<WorkerDisposition> {
        self.disposition
    }
}

/// A borrowing exit keeps the original worker body available for actual retirement.
pub enum WorkerExit<'body, A, S> {
    CleanShutdown {
        original: std::pin::Pin<&'body mut WorkerServeBody<A, S>>,
    },
    PeerClosed {
        original: std::pin::Pin<&'body mut WorkerServeBody<A, S>>,
    },
    Refused {
        original: std::pin::Pin<&'body mut WorkerServeBody<A, S>>,
    },
    Quarantined {
        original: std::pin::Pin<&'body mut WorkerServeBody<A, S>>,
    },
}

impl<A, S> std::fmt::Debug for WorkerExit<'_, A, S> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WorkerExit")
            .field("original", self.original())
            .finish()
    }
}

impl<A, S> WorkerExit<'_, A, S> {
    pub fn original(&self) -> &WorkerServeBody<A, S> {
        match self {
            Self::CleanShutdown { original }
            | Self::PeerClosed { original }
            | Self::Refused { original }
            | Self::Quarantined { original } => original.as_ref().get_ref(),
        }
    }
}

/// The worker's loop: read a call, make it against the adapter it hosts, write the answer.
///
/// The caller retains the complete pinned body through terminal handling and actual retirement.
pub fn serve<A, S>(original: std::pin::Pin<&mut WorkerServeBody<A, S>>) -> WorkerExit<'_, A, S>
where
    A: WorkerTransport + Unpin,
    S: Read + Write + Unpin,
{
    let body = original.get_mut();
    if body.serve_phase != WorkerEntryPhase::NotEntered {
        return retained_worker_exit(body);
    }
    body.serve_phase = WorkerEntryPhase::Entered;
    if body.constructor_phase != WorkerEntryPhase::Returned
        || body.constructor_refusal.is_some()
        || body.constructor_panic.is_some()
        || body.adapter.is_none()
    {
        // A serve entered before any constructor outcome exists retains its own terminal cause.
        if body.constructor_refusal.is_none()
            && body.constructor_panic.is_none()
            && body.dispatch_refusal.is_none()
        {
            body.dispatch_refusal = Some(PluginRefusal::StatePoisoned);
        }
        body.disposition = Some(WorkerDisposition::Quarantined);
        body.serve_phase = WorkerEntryPhase::Returned;
        return retained_worker_exit(body);
    }
    let Some(adapter) = body.adapter.as_mut() else {
        body.disposition = Some(WorkerDisposition::Quarantined);
        return retained_worker_exit(body);
    };
    let stream = &mut body.stream;
    let reply = &mut body.reply;
    if let Err(cause) = reserve_reply_buffer(reply) {
        body.reply_reservation = Some(cause);
        return finish_exit(
            body,
            Some(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            }),
            false,
            false,
        );
    }
    #[cfg(test)]
    record_reply_buffer(reply);
    loop {
        let outcome = read_frame_outcome(stream, &mut body.receive);
        match outcome {
            FrameReadOutcome::Frame => (),
            FrameReadOutcome::BoundaryEof => {
                return finish_exit(body, None, true, false);
            }
            FrameReadOutcome::PartialHeader | FrameReadOutcome::PartialPayload => {
                return finish_exit(
                    body,
                    Some(PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::ShortFrame,
                    }),
                    false,
                    true,
                );
            }
            FrameReadOutcome::Oversize => {
                return finish_exit(
                    body,
                    Some(PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::LengthPastFrame,
                    }),
                    false,
                    true,
                );
            }
            FrameReadOutcome::TransportError => {
                return finish_exit(
                    body,
                    Some(PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::Closed,
                    }),
                    false,
                    true,
                );
            }
        }
        let payload = body.receive.payload();
        let mut decoder = Decoder::new(payload);
        let opcode = match decoder.u32().and_then(Opcode::from_raw) {
            Ok(opcode) => opcode,
            Err(error) => {
                return finish_exit(body, Some(error), false, false);
            }
        };
        if adapter.terminally_fenced() {
            let refusal = PluginRefusal::WorkerLost {
                incarnation: adapter.generation(),
            };
            if encode_refusal_into(reply, &refusal, true).is_err()
                || write_frame(stream, reply, &mut body.write).is_err()
            {
                return finish_exit(body, Some(refusal), false, true);
            }
            #[cfg(test)]
            record_reply_buffer(reply);
            return finish_exit(body, Some(refusal), false, true);
        }
        let mut validation = Decoder::new(payload);
        if let Err(error) = validation
            .u32()
            .and_then(|_| validate_request(opcode, &mut validation))
        {
            return finish_exit(body, Some(error), false, false);
        }
        if opcode == Opcode::Shutdown {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                adapter.prepare_worker_exit()
            }));
            let state = match outcome {
                Ok(Ok(state)) => state,
                Ok(Err(cause)) => {
                    let cause = body.preparation_refusal.insert(cause);
                    if encode_refusal_into(reply, cause, true).is_ok() {
                        let _ = write_frame(stream, reply, &mut body.write);
                    }
                    return finish_exit(body, None, false, true);
                }
                Err(payload) => {
                    body.dispatch_panic = Some(payload);
                    return finish_exit(body, None, false, true);
                }
            };
            if state == WorkerOwnerState::RetryablePreflight {
                let refusal = PluginRefusal::Bridged {
                    code: RefusalCode::PLUGIN_REFUSED,
                    status: crate::plugin::status::Status::BUSY,
                };
                if encode_refusal_into(reply, &refusal, false).is_err()
                    || write_frame(stream, reply, &mut body.write).is_err()
                {
                    return finish_exit(body, Some(refusal), false, true);
                }
                continue;
            }
            if state != WorkerOwnerState::Clear {
                let refusal = PluginRefusal::WorkerLost {
                    incarnation: adapter.generation(),
                };
                if encode_refusal_into(reply, &refusal, true).is_ok() {
                    let _ = write_frame(stream, reply, &mut body.write);
                }
                return finish_exit(body, Some(refusal), false, true);
            }
            if encode_reply_into(reply, &Unit).is_err()
                || write_frame(stream, reply, &mut body.write).is_err()
            {
                return finish_exit(
                    body,
                    Some(PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::Closed,
                    }),
                    false,
                    true,
                );
            }
            #[cfg(test)]
            record_reply_buffer(reply);
            return finish_exit(body, None, false, false);
        }
        #[cfg(test)]
        record_reply_buffer(reply);
        body.operation_refusal = None;
        let result: PluginResult<()> = if is_cleanup_opcode(opcode) {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                dispatch_cleanup(adapter, opcode, &mut decoder)
            }));
            match outcome {
                Ok(Ok(value)) if !adapter.terminally_fenced() => {
                    encode_cleanup_reply(Ok(value), reply, false)
                }
                Ok(Ok(_)) => {
                    let cause = body.operation_refusal.insert(PluginRefusal::WorkerLost {
                        incarnation: adapter.generation(),
                    });
                    encode_refusal_into(reply, cause, true)
                }
                Ok(Err(cause)) => {
                    let cause = body.operation_refusal.insert(cause);
                    encode_cleanup_reply(Err(cause), reply, adapter.terminally_fenced())
                }
                Err(payload) => {
                    body.dispatch_panic = Some(payload);
                    return finish_exit(body, None, false, true);
                }
            }
        } else {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                dispatch(
                    adapter,
                    opcode,
                    &mut decoder,
                    reply,
                    &mut body.model_begin_replies,
                    body.source_registration.as_ref(),
                    &mut body.source_installations,
                )
            }));
            match outcome {
                Ok(Ok(())) if !adapter.terminally_fenced() => Ok(()),
                Ok(Ok(())) => {
                    let cause = body.operation_refusal.insert(PluginRefusal::WorkerLost {
                        incarnation: adapter.generation(),
                    });
                    encode_refusal_into(reply, cause, true)
                }
                Ok(Err(cause)) => {
                    let length_refusal = matches!(
                        cause,
                        PluginRefusal::BridgeProtocol {
                            defect: BridgeDefect::LengthPastFrame,
                        }
                    );
                    let cause = body.operation_refusal.insert(cause);
                    if length_refusal {
                        return finish_exit(body, None, false, false);
                    }
                    encode_refusal_into(reply, cause, adapter.terminally_fenced())
                }
                Err(payload) => {
                    body.dispatch_panic = Some(payload);
                    return finish_exit(body, None, false, true);
                }
            }
        };
        if let Err(cause) = result {
            let terminal = adapter.terminally_fenced();
            return finish_exit(body, Some(cause), false, terminal);
        }
        #[cfg(test)]
        record_reply_buffer(reply);
        if let Err(cause) = write_frame(stream, reply, &mut body.write) {
            return finish_exit(body, Some(cause), false, true);
        }
        if adapter.terminally_fenced() {
            return finish_exit(body, None, false, true);
        }
        // An ordinary refusal whose reply was delivered whole is that operation's answer, not the
        // worker's exit cause: a later clean boundary, shutdown or malformed frame is finalized by
        // its own cause.
        body.operation_refusal = None;
    }
}

fn retained_worker_exit<A: Unpin, S: Unpin>(
    body: &mut WorkerServeBody<A, S>,
) -> WorkerExit<'_, A, S> {
    let disposition = match body.disposition {
        Some(disposition) => disposition,
        None => {
            body.disposition = Some(WorkerDisposition::Quarantined);
            WorkerDisposition::Quarantined
        }
    };
    match disposition {
        WorkerDisposition::CleanShutdown => WorkerExit::CleanShutdown {
            original: std::pin::Pin::new(body),
        },
        WorkerDisposition::PeerClosed => WorkerExit::PeerClosed {
            original: std::pin::Pin::new(body),
        },
        WorkerDisposition::Refused => WorkerExit::Refused {
            original: std::pin::Pin::new(body),
        },
        WorkerDisposition::Quarantined => WorkerExit::Quarantined {
            original: std::pin::Pin::new(body),
        },
    }
}

fn finish_exit<A: WorkerTransport + Unpin, S: Read + Write + Unpin>(
    body: &mut WorkerServeBody<A, S>,
    primary: Option<PluginRefusal>,
    boundary_eof: bool,
    terminal_transport: bool,
) -> WorkerExit<'_, A, S> {
    if body.dispatch_refusal.is_none() {
        // The exit is finalized by its own cause; the operation refusal that preceded it stays
        // retained in its own destination. Only an exit with no cause of its own takes it.
        if primary.is_some() {
            body.dispatch_refusal = primary;
        } else {
            body.dispatch_refusal = body.operation_refusal.take();
        }
    } else if body.secondary_refusal.is_none() {
        body.secondary_refusal = primary;
    }
    body.serve_phase = WorkerEntryPhase::Returned;
    let Some(adapter) = body.adapter.as_mut() else {
        body.disposition = Some(WorkerDisposition::Quarantined);
        return retained_worker_exit(body);
    };
    if terminal_transport {
        if body.dispatch_refusal.is_none()
            && body.operation_refusal.is_none()
            && body.preparation_refusal.is_none()
            && body.disposition_refusal.is_none()
        {
            body.disposition_refusal = Some(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::Closed,
            });
        }
        body.disposition = Some(WorkerDisposition::Quarantined);
        return retained_worker_exit(body);
    }
    let mut state = adapter.worker_owner_state();
    if state == WorkerOwnerState::RetryablePreflight {
        state = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            adapter.prepare_worker_exit()
        })) {
            Ok(Ok(state)) => state,
            Ok(Err(cause)) => {
                body.preparation_refusal = Some(cause);
                WorkerOwnerState::Terminal
            }
            Err(payload) => {
                body.dispatch_panic = Some(payload);
                WorkerOwnerState::Terminal
            }
        };
    }
    let refused = body.dispatch_refusal.is_some() || body.preparation_refusal.is_some();
    if state != WorkerOwnerState::Clear && !refused {
        body.disposition_refusal = Some(PluginRefusal::WorkerLost {
            incarnation: adapter.generation(),
        });
    }
    body.disposition = Some(match (boundary_eof, state, refused) {
        (true, WorkerOwnerState::Clear, false) => WorkerDisposition::PeerClosed,
        (_, WorkerOwnerState::Clear, true) => WorkerDisposition::Refused,
        (_, WorkerOwnerState::Clear, false) => WorkerDisposition::CleanShutdown,
        _ => WorkerDisposition::Quarantined,
    });
    retained_worker_exit(body)
}

fn validate_request(opcode: Opcode, decoder: &mut Decoder<'_>) -> PluginResult<()> {
    match opcode {
        Opcode::InstallSourceParent => {
            DeviceHandle::decode(decoder)?;
            let context = SourceOperationContext::decode(decoder)?;
            context.admit_installation(GroupFunction::InstallSourceParent)?;
        }
        Opcode::Create => {
            BackendCreateInfo::decode(decoder)?;
        }
        Opcode::Destroy => {
            BackendHandle::decode(decoder)?;
        }
        Opcode::OpenDevice => {
            BackendHandle::decode(decoder)?;
            decoder.u64()?;
            SecurityEnvelope::decode(decoder)?;
        }
        Opcode::ProbeDevices => {
            BackendHandle::decode(decoder)?;
        }
        Opcode::GetDeviceDescriptor
        | Opcode::GetOpenedDeviceIdentity
        | Opcode::GetRefusalReason
        | Opcode::GetPlacementCapabilities
        | Opcode::GetCacheEncodings => {
            DeviceHandle::decode(decoder)?;
        }
        Opcode::GetKvBlockBytes => {
            DeviceHandle::decode(decoder)?;
            ModelShapeRepr::decode(decoder)?;
            decoder.u32()?;
            decoder.u32()?;
        }
        Opcode::WorkingSetBytes => {
            DeviceHandle::decode(decoder)?;
            ModelShapeRepr::decode(decoder)?;
            decoder.u64()?;
            decoder.u64()?;
            decoder.u64()?;
        }
        Opcode::StreamingWindowBytes => {
            DeviceHandle::decode(decoder)?;
            ModelShapeRepr::decode(decoder)?;
            ContentHashRepr::decode(decoder)?;
            decoder.borrowed_slice_u8(64 * 1024 * 1024)?;
            decoder.u64()?;
        }
        Opcode::GetWeightsOnDisk | Opcode::GetUnitTiers => {
            SeatContextRepr::decode(decoder)?;
        }
        Opcode::PlanUnitTiers => {
            DeviceHandle::decode(decoder)?;
            ModelShapeRepr::decode(decoder)?;
            ContentHashRepr::decode(decoder)?;
            decoder.borrowed_slice_u8(64 * 1024 * 1024)?;
            decode_unit_profile(decoder)?;
        }
        Opcode::SpanModel => {
            ModelLoadHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
            decode_stages(decoder)?;
        }
        Opcode::ShareGraphWeights => {
            ModelLoadHandle::decode(decoder)?;
            ModelHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
        }
        Opcode::GetStageLedger => {
            SeatContextRepr::decode(decoder)?;
            decoder.u32()?;
        }
        Opcode::GetPrecisionCapabilities => {
            DeviceHandle::decode(decoder)?;
        }
        Opcode::PlanWorkingSetBytes => {
            DeviceHandle::decode(decoder)?;
            ModelShapeRepr::decode(decoder)?;
            decode_working_set_artifacts(decoder)?;
            decoder.u64()?;
            decoder.u64()?;
            decode_precision_list::<PrecisionRoleRepr>(
                decoder,
                PRECISION_ROLE_WIRE_BYTES,
                GroupFunction::PlanWorkingSetBytes,
            )?;
        }
        Opcode::SetPrecisionPlan => {
            ModelLoadHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
            decode_precision_list::<PrecisionRoleRepr>(
                decoder,
                PRECISION_ROLE_WIRE_BYTES,
                GroupFunction::SetPrecisionPlan,
            )?;
        }
        Opcode::GetPrecisionPlan => {
            SeatContextRepr::decode(decoder)?;
            decoder.usize()?;
        }
        Opcode::SpanTensor => {
            ModelLoadHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
            decode_tensor_ranks(decoder)?;
        }
        Opcode::GetTensorPlacement => {
            DeviceHandle::decode(decoder)?;
            ModelShapeRepr::decode(decoder)?;
            ContentHashRepr::decode(decoder)?;
            decoder.borrowed_slice_u8(64 * 1024 * 1024)?;
            decode_working_set_artifact(
                decoder,
                crate::plugin::hosting::WORKING_SET_METADATA_BYTES,
            )?;
            crate::plugin::repr::TensorPlacementQueryRepr::decode(decoder)?;
            decode_precision_list::<PrecisionRoleRepr>(
                decoder,
                PRECISION_ROLE_WIRE_BYTES,
                GroupFunction::GetTensorPlacement,
            )?;
        }
        Opcode::GetTensorLinks => {
            SeatContextRepr::decode(decoder)?;
            decoder.usize()?;
        }
        Opcode::GetTensorComposition => {
            SeatContextRepr::decode(decoder)?;
        }
        Opcode::JoinTensorGroup => {
            ModelLoadHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
            crate::plugin::repr::TensorMemberRepr::decode(decoder)?;
            decode_member_ranks(decoder)?;
        }
        Opcode::Encode => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            EncodeRequestMessage::decode(decoder)?;
        }
        Opcode::BeginGraphLoad => {
            DeviceHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
            ContentHashRepr::decode(decoder)?;
            decoder.borrowed_slice_u8(64 * 1024 * 1024)?;
            GraphLoadMessage::decode(decoder)?;
        }
        Opcode::VerifyRows => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            decode_verify_runs(decoder, GroupFunction::VerifyRows)?;
            decoder.usize()?;
        }
        Opcode::PrefillRows => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            decode_prefill_chunks(decoder, GroupFunction::PrefillRows)?;
            decoder.usize()?;
        }
        Opcode::EncodeFeatures => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            decode_feature_window(decoder)?;
        }
        Opcode::StepGreedy => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            let count = decoder.usize()?;
            ensure_count_fits(decoder, count, 24)?;
            for _ in 0..count {
                BatchedStepRepr::decode(decoder)?;
            }
            decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
            decoder.usize()?;
            decoder.usize()?;
        }
        Opcode::PrefillGreedy => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            decode_prefill_chunks(decoder, GroupFunction::PrefillGreedy)?;
            decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
            decoder.usize()?;
        }
        Opcode::VerifyGreedy => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            decode_verify_runs(decoder, GroupFunction::VerifyGreedy)?;
            decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
            decoder.usize()?;
        }
        Opcode::StepSampled => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            let count = decoder.usize()?;
            ensure_count_fits(decoder, count, 24)?;
            for _ in 0..count {
                BatchedStepRepr::decode(decoder)?;
            }
            decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
            decode_sampling_params(decoder)?;
            decoder.usize()?;
            decoder.usize()?;
        }
        Opcode::VerifySampled => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            decode_verify_runs(decoder, GroupFunction::VerifySampled)?;
            decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
            decode_sampling_params(decoder)?;
            decoder.usize()?;
        }
        Opcode::VerifySpeculative => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            decode_verify_runs(decoder, GroupFunction::VerifySpeculative)?;
            decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
            decode_sampling_params(decoder)?;
            decode_proposals(decoder)?;
            decoder.usize()?;
        }
        Opcode::DraftSampled => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            decoder.u32()?;
            crate::plugin::repr::SamplingParamsRepr::decode(decoder)?;
            decoder.usize()?;
        }
        Opcode::GetCrossRegion | Opcode::DropCross => {
            SeatContextRepr::decode(decoder)?;
        }
        Opcode::EnqueueStepRows => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            decode_enqueued_steps(decoder)?;
            decoder.u64()?;
        }
        Opcode::EnqueueEncodeFeatures => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            decode_feature_window(decoder)?;
            decoder.u64()?;
        }
        Opcode::EnqueueStepGreedy => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            decode_enqueued_chained_steps(decoder)?;
            decoder.u64()?;
        }
        Opcode::CollectStepGreedy => {
            ExecutableHandle::decode(decoder)?;
            decoder.u64()?;
            let count = decoder.usize()?;
            if count == 0 || !chained_picks_reply_fits(count) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
        }
        Opcode::PollStep => {
            ExecutableHandle::decode(decoder)?;
            decoder.u64()?;
        }
        Opcode::CollectStep => {
            ExecutableHandle::decode(decoder)?;
            decoder.u64()?;
            let rows = decoder.usize()?;
            let presence = decoder.usize()?;
            let width = decoder.usize()?;
            check_collect_shape(rows, presence, width)?;
        }
        Opcode::GetVoice => {
            ModelHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
        }
        Opcode::Synthesize => {
            ModelHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
            decode_synthesis_request(decoder)?;
            decoder.usize()?;
        }
        Opcode::SynthesizeRows => {
            ModelHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
            decode_synthesis_rows(decoder)?;
        }
        Opcode::CommitVerified => {
            SeatContextRepr::decode(decoder)?;
            decode_commits(decoder)?;
        }
        Opcode::AttachDrafter | Opcode::AttachTower => {
            SeatContextRepr::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
        }
        Opcode::Draft => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            decoder.u32()?;
            decoder.usize()?;
        }
        Opcode::VerifyCallRows | Opcode::LetGoDrafting => {
            SeatContextRepr::decode(decoder)?;
        }
        Opcode::HoldDrafting => {
            SeatContextRepr::decode(decoder)?;
            decoder.u32()?;
        }
        Opcode::GetSpeechPatches => {
            ModelHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
        }
        Opcode::EncodeReference => {
            ModelHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
            decoder.slice_f32()?;
            decoder.usize()?;
        }
        Opcode::PrefillSpeech => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            decode_speech_prefill_rows(decoder)?;
        }
        Opcode::StepSpeechRows => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            decode_speech_rows(decoder)?;
        }
        Opcode::RunGraph => {
            SeatContextRepr::decode(decoder)?;
            RunGraphRequestMessage::decode(decoder)?;
        }
        Opcode::SetWeightTiers => {
            ModelLoadHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
            WeightTiersRepr::decode(decoder)?;
        }
        Opcode::SetDiskDirectory => {
            ModelLoadHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
            DiskDirectoryRepr::decode(decoder)?;
        }
        Opcode::SetUnitHomes => {
            ModelLoadHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
            crate::plugin::repr::UnitHomesRepr::decode(decoder)?;
        }
        Opcode::Capabilities | Opcode::Health | Opcode::WrongAnswerProbes => {
            DeviceHandle::decode(decoder)?;
        }
        Opcode::CloseDevice => {
            DeviceHandle::decode(decoder)?;
        }
        Opcode::DestroyQueue => {
            QueueHandle::decode(decoder)?;
        }
        Opcode::QueryEvent | Opcode::CancelEvent => {
            EventHandle::decode(decoder)?;
        }
        Opcode::WaitEvent | Opcode::WaitEventRetiringFront => {
            EventHandle::decode(decoder)?;
            decoder.u64()?;
        }
        Opcode::UnloadRegion => {
            ExecutableHandle::decode(decoder)?;
        }
        Opcode::ReleaseState => {
            StateHandle::decode(decoder)?;
        }
        Opcode::CloseStore => {
            StoreHandle::decode(decoder)?;
        }
        Opcode::CreateQueue => {
            DeviceHandle::decode(decoder)?;
            decoder.u32()?;
        }
        Opcode::Submit => {
            QueueHandle::decode(decoder)?;
            skip_submit_identity(decoder)?;
        }
        Opcode::CompileRegion => {
            DeviceHandle::decode(decoder)?;
            ContentHashRepr::decode(decoder)?;
            decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
        }
        Opcode::Bind => {
            ExecutableHandle::decode(decoder)?;
            skip_bind_message(decoder)?;
        }
        Opcode::Execute => {
            ExecutableHandle::decode(decoder)?;
            skip_execute_message(decoder)?;
        }
        Opcode::MaterializeState => {
            DeviceHandle::decode(decoder)?;
            StateRepresentationRequirementRepr::decode(decoder)?;
        }
        Opcode::MaintenanceCommit => {
            StateHandle::decode(decoder)?;
            skip_maintenance_message(decoder)?;
        }
        Opcode::PrefetchBlocks => {
            StateHandle::decode(decoder)?;
            BlockRangeRepr::decode(decoder)?;
        }
        Opcode::OpenStore => {
            DeviceHandle::decode(decoder)?;
            decoder.u64()?;
        }
        Opcode::DurabilityProof => {
            StoreHandle::decode(decoder)?;
            ContentHashRepr::decode(decoder)?;
        }
        Opcode::RecoveryPosition => {
            BackendHandle::decode(decoder)?;
        }
        Opcode::RecoverableIncarnations => {
            BackendHandle::decode(decoder)?;
        }
        Opcode::OperationCapability => {
            BackendHandle::decode(decoder)?;
            decoder.u32()?;
        }
        Opcode::QueryAttemptStatus => {
            BackendHandle::decode(decoder)?;
            OperationAttemptKeyRepr::decode(decoder)?;
        }
        Opcode::DispatchDeduplicated => {
            BackendHandle::decode(decoder)?;
            OperationAttemptKeyRepr::decode(decoder)?;
            skip_submit_identity(decoder)?;
        }
        Opcode::Alloc => {
            DeviceHandle::decode(decoder)?;
            decoder.u64()?;
        }
        Opcode::Free => {
            DeviceHandle::decode(decoder)?;
            decoder.u64()?;
        }
        Opcode::CopyFromHost => {
            DeviceHandle::decode(decoder)?;
            decoder.u64()?;
            decoder.u64()?;
            decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
        }
        Opcode::CopyToHost => {
            DeviceHandle::decode(decoder)?;
            decoder.u64()?;
            decoder.u64()?;
            let length = decoder.usize()?;
            if length > MAX_FRAME_PAYLOAD.saturating_sub(28) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
        }
        Opcode::SetLifecyclePhase => {
            BackendHandle::decode(decoder)?;
            decoder.u32()?;
        }
        Opcode::GetModelLoadCapability => {
            DeviceHandle::decode(decoder)?;
            ProfileRefRepr::decode(decoder)?;
            SourceOperationContext::decode(decoder)?
                .admit_operation(GroupFunction::GetModelLoadCapability)?;
        }
        Opcode::BeginModelLoad => {
            DeviceHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
            ContentHashRepr::decode(decoder)?;
            decoder.borrowed_slice_u8(64 * 1024 * 1024)?;
            ModelSnapshotRepr::decode(decoder)?;
            WorkspacePolicyRepr::decode(decoder)?;
        }
        Opcode::WriteModelChunk => {
            ModelLoadHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
            decoder.u32()?;
            decoder.u64()?;
            decoder.borrowed_slice_u8(
                ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES as usize,
            )?;
            ContentHashRepr::decode(decoder)?;
        }
        Opcode::SealModel | Opcode::AbortModelLoad => {
            ModelLoadHandle::decode(decoder)?;
            WorkspaceHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
        }
        Opcode::ReleaseModel => {
            ModelHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
        }
        Opcode::AttachWorkspace => {
            ModelHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
            WorkspacePolicyRepr::decode(decoder)?;
        }
        Opcode::GetWorkspaceCapacity => {
            WorkspaceHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
        }
        Opcode::ReleaseWorkspace => {
            WorkspaceHandle::decode(decoder)?;
            ModelLoadContextRepr::decode(decoder)?;
        }
        Opcode::BindModel | Opcode::DecodeBatched | Opcode::StepRows => {
            ExecutableHandle::decode(decoder)?;
            SeatContextRepr::decode(decoder)?;
            if opcode == Opcode::DecodeBatched || opcode == Opcode::StepRows {
                let count = decoder.usize()?;
                ensure_count_fits(decoder, count, 24)?;
                for _ in 0..count {
                    BatchedStepRepr::decode(decoder)?;
                }
                decoder.usize()?;
                if opcode == Opcode::StepRows {
                    decoder.usize()?;
                }
            }
        }
        Opcode::ReserveSeat | Opcode::TruncateSeat => {
            SeatContextRepr::decode(decoder)?;
            decoder.u64()?;
        }
        Opcode::GetSeatCapacity
        | Opcode::ReleaseSeat
        | Opcode::GetPlacementLedger
        | Opcode::LastStepOccupancy => {
            SeatContextRepr::decode(decoder)?;
        }
        Opcode::SetPrefixStoreBudget | Opcode::SetSnapshotBudget => {
            SeatContextRepr::decode(decoder)?;
            decoder.u64()?;
        }
        Opcode::GetSnapshotStore => {
            SeatContextRepr::decode(decoder)?;
        }
        Opcode::AcquireSeat | Opcode::RetireSeat | Opcode::GetSeatSupply => {
            SeatContextRepr::decode(decoder)?;
        }
        Opcode::PinSeat => {
            SeatContextRepr::decode(decoder)?;
            decoder.u32()?;
        }
        Opcode::StageSideRows => {
            SeatContextRepr::decode(decoder)?;
            let count = decoder.usize()?;
            ensure_count_fits(decoder, count, STEP_ENCODED_BYTES)?;
            for _ in 0..count {
                BatchedStepRepr::decode(decoder)?;
            }
            decoder.u32()?;
            decoder.u32()?;
            decoder.borrowed_slice_u8(SIDE_ROWS_MAX_BYTES)?;
        }
        Opcode::SpillSeat => {
            SeatContextRepr::decode(decoder)?;
            decoder.u64()?;
        }
        Opcode::PlanStageWorkingSet => {
            DeviceHandle::decode(decoder)?;
            ModelShapeRepr::decode(decoder)?;
            decode_working_set_artifacts(decoder)?;
            decoder.u64()?;
            decoder.u64()?;
            decode_precision_list::<PrecisionRoleRepr>(
                decoder,
                PRECISION_ROLE_WIRE_BYTES,
                GroupFunction::PlanStageWorkingSet,
            )?;
            decode_stages(decoder)?;
        }
        Opcode::ExportPrefix => {
            crate::plugin::repr::PrefixTransferRepr::decode(decoder)?;
            // The reply carries the window, so its length is bounded here — before the worker
            // allocates one — exactly as a parked prefix read's is.
            let length = decoder.usize()?;
            if length > MAX_FRAME_PAYLOAD.saturating_sub(EXPORT_PREFIX_REPLY_OVERHEAD) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
        }
        Opcode::ImportPrefix => {
            crate::plugin::repr::PrefixTransferRepr::decode(decoder)?;
            decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
        }
        Opcode::ExportSeat => {
            crate::plugin::repr::SeatImageRepr::decode(decoder)?;
            // The reply carries the window, so its length is bounded here — before the worker
            // allocates one — exactly as group 30's read is.
            let length = decoder.usize()?;
            if length > MAX_FRAME_PAYLOAD.saturating_sub(EXPORT_PREFIX_REPLY_OVERHEAD) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
        }
        Opcode::ImportSeat => {
            crate::plugin::repr::SeatImageRepr::decode(decoder)?;
            decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
        }
        Opcode::GetSeatImageLimits => {
            SeatContextRepr::decode(decoder)?;
        }
        Opcode::ParkPrefix | Opcode::UnparkPrefix | Opcode::DropParkedPrefix => {
            PrefixContextRepr::decode(decoder)?;
        }
        Opcode::PublishPrefix
        | Opcode::AttachPrefix
        | Opcode::DropPrefix
        | Opcode::GetPrefixHolding => {
            crate::plugin::repr::PrefixShareRepr::decode(decoder)?;
        }
        Opcode::SpillPrefix => {
            crate::plugin::repr::PrefixShareRepr::decode(decoder)?;
            decoder.u64()?;
        }
        Opcode::ReadParkedPrefix => {
            PrefixContextRepr::decode(decoder)?;
            // The reply carries the bytes, so the destination length is bounded here — before the
            // worker allocates one — exactly as `CopyToHost` is.
            let length = decoder.usize()?;
            if length > MAX_FRAME_PAYLOAD.saturating_sub(PARKED_PREFIX_REPLY_OVERHEAD) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
        }
        Opcode::AdmitParkedPrefix | Opcode::RestorePrefixBytes | Opcode::GraftPrefixBytes => {
            PrefixContextRepr::decode(decoder)?;
            decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
        }
        Opcode::Shutdown => {}
    }
    decoder.expect_end()
}

fn skip_submit_identity(decoder: &mut Decoder<'_>) -> PluginResult<()> {
    decoder.usize()?;
    decoder.u64()?;
    ContentHashRepr::decode(decoder)?;
    OperationAttemptKeyRepr::decode(decoder)?;
    decoder.skip_slice_u64()?;
    SecurityEnvelope::decode(decoder)?;
    Ok(())
}

fn skip_bind_message(decoder: &mut Decoder<'_>) -> PluginResult<()> {
    decoder.usize()?;
    ProfileRefRepr::decode(decoder)?;
    decoder.u32()?;
    SecurityEnvelope::decode(decoder)?;
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, 32)?;
    for _ in 0..count {
        ExecutionBufferRepr::decode(decoder)?;
    }
    Ok(())
}

fn skip_execute_message(decoder: &mut Decoder<'_>) -> PluginResult<()> {
    decoder.usize()?;
    skip_submit_identity(decoder)?;
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, 220)?;
    for _ in 0..count {
        StateRepresentationRequirementRepr::decode(decoder)?;
    }
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, 72)?;
    for _ in 0..count {
        ContentHashRepr::decode(decoder)?;
    }
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, 32)?;
    for _ in 0..count {
        ExecutionBufferRepr::decode(decoder)?;
    }
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, 32)?;
    for _ in 0..count {
        ExecutionBufferRepr::decode(decoder)?;
    }
    Ok(())
}

fn skip_maintenance_message(decoder: &mut Decoder<'_>) -> PluginResult<()> {
    decoder.usize()?;
    let count = decoder.usize()?;
    ensure_count_fits(decoder, count, 520)?;
    for _ in 0..count {
        StateTransitionRepr::decode(decoder)?;
    }
    ContentHashRepr::decode(decoder)?;
    SecurityEnvelope::decode(decoder)?;
    Ok(())
}

/// **The worker's rows for a greedy word**: `rows` zeroed rows of `width` words, each reserved
/// before it is filled, after the reply that carries them was bounded against the frame.
fn greedy_rows_storage(rows: usize, width: usize) -> PluginResult<Vec<Vec<f32>>> {
    let mut values: Vec<Vec<f32>> = Vec::new();
    try_reserve_exact(&mut values, rows).map_err(|_| PluginRefusal::BridgeProtocol {
        defect: BridgeDefect::LengthPastFrame,
    })?;
    for _ in 0..rows {
        let mut row = Vec::new();
        try_reserve_exact(&mut row, width).map_err(|_| PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
        row.resize(width, 0.0);
        values.push(row);
    }
    Ok(values)
}

fn ensure_count_fits(
    decoder: &Decoder<'_>,
    count: usize,
    encoded_item_bytes: usize,
) -> PluginResult<()> {
    let required = count
        .checked_mul(encoded_item_bytes)
        .ok_or(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        })?;
    if required > decoder.remaining() {
        return Err(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        });
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CleanupValue {
    Unit,
    Query(u32),
}

fn is_cleanup_opcode(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::DestroyQueue
            | Opcode::QueryEvent
            | Opcode::WaitEvent
            | Opcode::WaitEventRetiringFront
            | Opcode::CancelEvent
            | Opcode::UnloadRegion
            | Opcode::ReleaseState
            | Opcode::CloseStore
            | Opcode::ReleaseWorkspace
    )
}

fn encode_cleanup_reply(
    result: Result<CleanupValue, &PluginRefusal>,
    bytes: &mut Vec<u8>,
    terminal: bool,
) -> PluginResult<()> {
    bytes.clear();
    match result {
        Ok(CleanupValue::Unit) => bytes.extend_from_slice(&REPLY_OK.to_le_bytes()),
        Ok(CleanupValue::Query(value)) => {
            bytes.extend_from_slice(&REPLY_OK.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        Err(refusal) => {
            bytes.extend_from_slice(
                &(if terminal {
                    REPLY_TERMINAL
                } else {
                    REPLY_REFUSED
                })
                .to_le_bytes(),
            );
            bytes.extend_from_slice(&refusal.code().0.to_le_bytes());
            bytes.extend_from_slice(&refusal.status().0.to_le_bytes());
        }
    }
    Ok(())
}

fn dispatch_cleanup(
    adapter: &mut dyn WorkerTransport,
    opcode: Opcode,
    decoder: &mut Decoder<'_>,
) -> PluginResult<CleanupValue> {
    match opcode {
        Opcode::DestroyQueue => {
            let queue = QueueHandle::decode(decoder)?;
            decoder.expect_end()?;
            adapter.destroy_queue(queue).map(|()| CleanupValue::Unit)
        }
        Opcode::QueryEvent => {
            let event = EventHandle::decode(decoder)?;
            decoder.expect_end()?;
            adapter.query_event(event).map(CleanupValue::Query)
        }
        Opcode::WaitEvent => {
            let event = EventHandle::decode(decoder)?;
            let timeout_nanoseconds = decoder.u64()?;
            decoder.expect_end()?;
            adapter
                .wait_event(event, timeout_nanoseconds)
                .map(|()| CleanupValue::Unit)
        }
        Opcode::WaitEventRetiringFront => {
            let event = EventHandle::decode(decoder)?;
            let timeout_nanoseconds = decoder.u64()?;
            decoder.expect_end()?;
            adapter
                .wait_event_retiring_front(event, timeout_nanoseconds)
                .map(|()| CleanupValue::Unit)
        }
        Opcode::CancelEvent => {
            let event = EventHandle::decode(decoder)?;
            decoder.expect_end()?;
            adapter.cancel_event(event).map(|()| CleanupValue::Unit)
        }
        Opcode::UnloadRegion => {
            let executable = ExecutableHandle::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .unload_region(executable)
                .map(|()| CleanupValue::Unit)
        }
        Opcode::ReleaseState => {
            let state = StateHandle::decode(decoder)?;
            decoder.expect_end()?;
            adapter.release_state(state).map(|()| CleanupValue::Unit)
        }
        Opcode::CloseStore => {
            let store = StoreHandle::decode(decoder)?;
            decoder.expect_end()?;
            adapter.close_store(store).map(|()| CleanupValue::Unit)
        }
        Opcode::ReleaseWorkspace => {
            let workspace = WorkspaceHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .release_workspace(workspace, &context)
                .map(|()| CleanupValue::Unit)
        }
        _ => Err(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::UnknownOpcode,
        }),
    }
}

fn dispatch(
    adapter: &mut dyn WorkerTransport,
    opcode: Opcode,
    decoder: &mut Decoder<'_>,
    reply: &mut Vec<u8>,
    model_begin_replies: &mut [Option<OriginalWorkerModelBegin>; MAX_HOST_MODEL_RECORDS],
    source_registration: Option<&crate::plugin::source_parent_gate::SourceParentRegistrationLease>,
    source_installations: &mut [Option<OriginalWorkerInstallation>; MAX_HOST_MODEL_RECORDS],
) -> PluginResult<()> {
    match opcode {
        Opcode::InstallSourceParent => {
            let device = DeviceHandle::decode(decoder)?;
            let context = SourceOperationContext::decode(decoder)?;
            decoder.expect_end()?;
            let function = GroupFunction::InstallSourceParent;
            context.admit_installation(function)?;
            let registration =
                source_registration.ok_or(PluginRefusal::MalformedBuffer { function })?;
            let expected = registration
                .installation_context()
                .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
            if expected != context
                || source_installations
                    .iter()
                    .flatten()
                    .any(|original| original.device == device)
            {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            let destination = source_installations
                .iter_mut()
                .find(|original| original.is_none())
                .ok_or(PluginRefusal::MalformedBuffer { function })?;
            let endpoint = registration
                .installer_endpoint()
                .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
            let original = destination.insert(OriginalWorkerInstallation {
                registration: registration.clone(),
                device,
                context,
                endpoint,
                reply: None,
            });
            adapter.install_source_parent(
                device,
                &original.endpoint,
                &original.context,
                &mut original.reply,
            )?;
            let status = match original.reply.as_ref() {
                Some(SourceParentInstallReply::Returned(status)) => *status,
                Some(SourceParentInstallReply::Panic(_)) => {
                    return Err(PluginRefusal::PluginPanicked { function });
                }
                None => return Err(PluginRefusal::MissingOutput { function }),
            };
            if !original.registration.matches_endpoint(&original.endpoint) {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            encode_reply_into(
                reply,
                &SourceInstallationAnswer {
                    context: original.context,
                    status: status.0,
                },
            )
        }
        Opcode::Create => {
            let info = BackendCreateInfo::decode(decoder)?;
            adapter
                .create(info)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::Destroy => {
            let backend = BackendHandle::decode(decoder)?;
            adapter
                .destroy(backend)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::OpenDevice => {
            let backend = BackendHandle::decode(decoder)?;
            let physical = decoder.u64()?;
            let security = SecurityEnvelope::decode(decoder)?;
            adapter
                .open_device(backend, physical, security)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::ProbeDevices => {
            let backend = BackendHandle::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .probe(backend)
                .and_then(|value| encode_reply_into(reply, &DeviceListMessage(value)))
        }
        Opcode::GetDeviceDescriptor => {
            let device = DeviceHandle::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .descriptor(device)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::GetOpenedDeviceIdentity => {
            let device = DeviceHandle::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .opened_device_identity(device)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::GetRefusalReason => {
            let device = DeviceHandle::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .refusal_reason(device)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::GetPlacementCapabilities => {
            let device = DeviceHandle::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .placement_capabilities(device)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::GetCacheEncodings => {
            let device = DeviceHandle::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .cache_encodings(device)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::GetKvBlockBytes => {
            let device = DeviceHandle::decode(decoder)?;
            let shape = ModelShapeRepr::decode(decoder)?;
            let key_encoding = decoder.u32()?;
            let value_encoding = decoder.u32()?;
            decoder.expect_end()?;
            adapter
                .kv_block_bytes(device, &shape, key_encoding, value_encoding)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::WorkingSetBytes => {
            let device = DeviceHandle::decode(decoder)?;
            let shape = ModelShapeRepr::decode(decoder)?;
            let seats = decoder.u64()?;
            let positions = decoder.u64()?;
            let chunk_tokens = decoder.u64()?;
            decoder.expect_end()?;
            adapter
                .working_set(device, &shape, seats, positions, chunk_tokens)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::StreamingWindowBytes => {
            let device = DeviceHandle::decode(decoder)?;
            let shape = ModelShapeRepr::decode(decoder)?;
            let hash = ContentHashRepr::decode(decoder)?;
            let manifest = decoder.borrowed_slice_u8(64 * 1024 * 1024)?;
            let slots = decoder.u64()?;
            decoder.expect_end()?;
            adapter
                .streaming_window(device, &shape, manifest, hash, slots)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::GetWeightsOnDisk => {
            let seat = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .get_weights_on_disk(&seat)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::SetWeightTiers => {
            let load = ModelLoadHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            let tiers = WeightTiersRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .set_weight_tiers(load, &context, &tiers)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::SetDiskDirectory => {
            let load = ModelLoadHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            let directory = DiskDirectoryRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .set_disk_directory(load, &context, &directory)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::PlanUnitTiers => {
            let device = DeviceHandle::decode(decoder)?;
            let shape = ModelShapeRepr::decode(decoder)?;
            let hash = ContentHashRepr::decode(decoder)?;
            let manifest = decoder.borrowed_slice_u8(64 * 1024 * 1024)?;
            let profile = decode_unit_profile(decoder)?;
            decoder.expect_end()?;
            adapter
                .plan_unit_tiers(device, &shape, manifest, hash, &profile)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::SetUnitHomes => {
            let load = ModelLoadHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            let homes = crate::plugin::repr::UnitHomesRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .set_unit_homes(load, &context, &homes)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::GetUnitTiers => {
            let seat = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .get_unit_tiers(&seat)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::SpanModel => {
            let load = ModelLoadHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            let stages = decode_stages(decoder)?;
            decoder.expect_end()?;
            adapter
                .span_model(load, &context, &stages)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::ShareGraphWeights => {
            let load = ModelLoadHandle::decode(decoder)?;
            let from = ModelHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .share_graph_weights(load, from, &context)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::GetStageLedger => {
            let seat = SeatContextRepr::decode(decoder)?;
            let stage = decoder.u32()?;
            decoder.expect_end()?;
            adapter
                .get_stage_ledger(&seat, stage)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::GetPrecisionCapabilities => {
            let device = DeviceHandle::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .precision_capabilities(device)
                .and_then(|rows| encode_reply_into(reply, &PrecisionRowsMessage(rows)))
        }
        Opcode::PlanWorkingSetBytes => {
            let device = DeviceHandle::decode(decoder)?;
            let shape = ModelShapeRepr::decode(decoder)?;
            let (manifest, metadata) = decode_working_set_artifacts(decoder)?;
            let seats = decoder.u64()?;
            let positions = decoder.u64()?;
            let plan = decode_precision_list::<PrecisionRoleRepr>(
                decoder,
                PRECISION_ROLE_WIRE_BYTES,
                GroupFunction::PlanWorkingSetBytes,
            )?;
            decoder.expect_end()?;
            adapter
                .plan_working_set(device, &shape, manifest, metadata, seats, positions, &plan)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::SetPrecisionPlan => {
            let load = ModelLoadHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            let plan = decode_precision_list::<PrecisionRoleRepr>(
                decoder,
                PRECISION_ROLE_WIRE_BYTES,
                GroupFunction::SetPrecisionPlan,
            )?;
            decoder.expect_end()?;
            let mut answer = Vec::new();
            try_reserve_exact(&mut answer, plan.len()).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            answer.resize(plan.len(), PrecisionRoleRepr::UNWRITTEN);
            adapter
                .set_precision_plan(load, &context, &plan, &mut answer)
                .and_then(|arena| {
                    encode_reply_into(reply, &PrecisionPlanAnswerMessage(answer, arena))
                })
        }
        Opcode::GetPrecisionPlan => {
            let seat = SeatContextRepr::decode(decoder)?;
            let capacity = decoder.usize()?;
            decoder.expect_end()?;
            // At most 32 entries, refused before the destination is allocated.
            crate::plugin::hosting::admit_precision_destination(
                capacity,
                GroupFunction::GetPrecisionPlan,
            )?;
            let mut out = Vec::new();
            try_reserve_exact(&mut out, capacity).map_err(|_| PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            })?;
            out.resize(capacity, PrecisionRoleRepr::UNWRITTEN);
            adapter
                .get_precision_plan(&seat, &mut out)
                .and_then(|written| {
                    let count = usize::try_from(written)
                        .ok()
                        .filter(|count| *count <= out.len())
                        .ok_or(PluginRefusal::MalformedBuffer {
                            function: GroupFunction::GetPrecisionPlan,
                        })?;
                    out.truncate(count);
                    encode_reply_into(reply, &PrecisionRolesMessage(out))
                })
        }
        Opcode::SpanTensor => {
            let load = ModelLoadHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            let ranks = decode_tensor_ranks(decoder)?;
            decoder.expect_end()?;
            adapter
                .span_tensor(load, &context, &ranks)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::JoinTensorGroup => {
            let load = ModelLoadHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            let member = crate::plugin::repr::TensorMemberRepr::decode(decoder)?;
            let ranks = decode_member_ranks(decoder)?;
            decoder.expect_end()?;
            // The worker's adapter admits the member and its list again before the backend sees
            // them ([`crate::plugin::repr::admit_tensor_member`]).
            adapter
                .join_tensor_group(load, &context, &member, &ranks)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::GetTensorPlacement => {
            let device = DeviceHandle::decode(decoder)?;
            let shape = ModelShapeRepr::decode(decoder)?;
            let hash = ContentHashRepr::decode(decoder)?;
            let manifest = decoder.borrowed_slice_u8(64 * 1024 * 1024)?;
            let metadata = decode_working_set_artifact(
                decoder,
                crate::plugin::hosting::WORKING_SET_METADATA_BYTES,
            )?;
            let query = crate::plugin::repr::TensorPlacementQueryRepr::decode(decoder)?;
            let plan = decode_precision_list::<PrecisionRoleRepr>(
                decoder,
                PRECISION_ROLE_WIRE_BYTES,
                GroupFunction::GetTensorPlacement,
            )?;
            decoder.expect_end()?;
            adapter
                .tensor_placement(device, &shape, manifest, hash, metadata, &query, &plan)
                .and_then(|ranks| encode_reply_into(reply, &TensorPlacementMessage(ranks)))
        }
        Opcode::GetTensorLinks => {
            let seat = SeatContextRepr::decode(decoder)?;
            let capacity = decoder.usize()?;
            decoder.expect_end()?;
            // At most 496 entries, refused before the destination is allocated.
            crate::plugin::hosting::admit_links_destination(
                capacity,
                GroupFunction::GetTensorLinks,
            )?;
            let mut out = Vec::new();
            try_reserve_exact(&mut out, capacity).map_err(|_| PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            })?;
            out.resize(capacity, crate::plugin::repr::TensorLinkRepr::UNWRITTEN);
            adapter
                .get_tensor_links(&seat, &mut out)
                .and_then(|written| {
                    let count = usize::try_from(written)
                        .ok()
                        .filter(|count| *count <= out.len())
                        .ok_or(PluginRefusal::MalformedBuffer {
                            function: GroupFunction::GetTensorLinks,
                        })?;
                    out.truncate(count);
                    encode_reply_into(reply, &TensorLinksMessage(out))
                })
        }
        Opcode::GetTensorComposition => {
            let seat = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .get_tensor_composition(&seat)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::Capabilities => {
            let device = DeviceHandle::decode(decoder)?;
            adapter
                .capabilities(device)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::Health => {
            let device = DeviceHandle::decode(decoder)?;
            adapter
                .health(device)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::WrongAnswerProbes => {
            let device = DeviceHandle::decode(decoder)?;
            adapter
                .wrong_answer_declaration(device)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::CreateQueue => {
            let device = DeviceHandle::decode(decoder)?;
            let kind = decoder.u32()?;
            adapter
                .create_queue(device, kind)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::Submit => {
            let queue = QueueHandle::decode(decoder)?;
            let message = SubmitIdentityMessage::decode(decoder)?;
            let identity = message.identity();
            adapter
                .submit(queue, &identity, &message.state_read_leases)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::CompileRegion => {
            let device = DeviceHandle::decode(decoder)?;
            let hash = ContentHashRepr::decode(decoder)?;
            let bytes = decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
            let artifact = ArtifactRepr::of(hash, bytes);
            adapter
                .compile_region(device, &artifact)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::Alloc => {
            let device = DeviceHandle::decode(decoder)?;
            let bytes = decoder.u64()?;
            adapter
                .alloc(device, bytes)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::SetLifecyclePhase => {
            let backend = BackendHandle::decode(decoder)?;
            // A phase number this build does not define is refused through the mechanism this
            // boundary already has for a closed variant set, not defaulted into `Active`.
            let phase =
                LifecyclePhase::from_repr(decoder.u32()?).ok_or(PluginRefusal::UnknownVariant {
                    subject: crate::plugin::error::VariantSubject::LifecyclePhase,
                })?;
            adapter
                .set_lifecycle_phase(backend, phase)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::CloseDevice => {
            let device = DeviceHandle::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .close_device(device)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::DestroyQueue => {
            let queue = QueueHandle::decode(decoder)?;
            adapter
                .destroy_queue(queue)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::QueryEvent => {
            let event = EventHandle::decode(decoder)?;
            adapter
                .query_event(event)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::WaitEvent => {
            let event = EventHandle::decode(decoder)?;
            let timeout_nanoseconds = decoder.u64()?;
            adapter
                .wait_event(event, timeout_nanoseconds)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::WaitEventRetiringFront => {
            let event = EventHandle::decode(decoder)?;
            let timeout_nanoseconds = decoder.u64()?;
            adapter
                .wait_event_retiring_front(event, timeout_nanoseconds)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::CancelEvent => {
            let event = EventHandle::decode(decoder)?;
            adapter
                .cancel_event(event)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::UnloadRegion => {
            let executable = ExecutableHandle::decode(decoder)?;
            adapter
                .unload_region(executable)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::ReleaseState => {
            let state = StateHandle::decode(decoder)?;
            adapter
                .release_state(state)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::CloseStore => {
            let store = StoreHandle::decode(decoder)?;
            adapter
                .close_store(store)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::GetModelLoadCapability => {
            let device = DeviceHandle::decode(decoder)?;
            let profile = ProfileRefRepr::decode(decoder)?;
            let source_context = SourceOperationContext::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .get_model_load_capability(device, profile, &source_context)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::BeginModelLoad => {
            let device = DeviceHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            let hash = ContentHashRepr::decode(decoder)?;
            let bytes = decoder.borrowed_slice_u8(64 * 1024 * 1024)?;
            let snapshot = ModelSnapshotRepr::decode(decoder)?;
            let policy = WorkspacePolicyRepr::decode(decoder)?;
            decoder.expect_end()?;
            if model_begin_replies
                .iter()
                .flatten()
                .any(|original| original.operation == context.source_operation)
            {
                return Err(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::BeginModelLoad,
                });
            }
            // A free record first; otherwise the first record whose begin returned a status and
            // retains no panic. Its whole answer was already delivered to the host with that
            // operation's reply, so reusing the slot discards no unresolved owner. Entered or
            // panicked records stay retained, and when every record is one, the begin refuses.
            let free = model_begin_replies
                .iter()
                .position(Option::is_none)
                .or_else(|| {
                    model_begin_replies.iter().position(|original| {
                        original.as_ref().is_some_and(|original| {
                            original.reply.as_ref().is_some_and(|reply| {
                                matches!(
                                    reply.completion,
                                    crate::plugin::hosting::SourceModelBeginCompletion::Returned(_)
                                ) && reply.transport_panic.is_none()
                            })
                        })
                    })
                })
                .ok_or(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::BeginModelLoad,
                })?;
            let destination =
                model_begin_replies
                    .get_mut(free)
                    .ok_or(PluginRefusal::MalformedBuffer {
                        function: GroupFunction::BeginModelLoad,
                    })?;
            let original = destination.insert(OriginalWorkerModelBegin {
                operation: context.source_operation,
                reply: None,
            });
            adapter
                .begin_model_load(
                    device,
                    &context,
                    bytes,
                    hash,
                    &snapshot,
                    &policy,
                    &mut original.reply,
                )
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::WriteModelChunk => {
            let load = ModelLoadHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            let component = decoder.u32()?;
            let offset = decoder.u64()?;
            let bytes = decoder.borrowed_slice_u8(
                ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES as usize,
            )?;
            let hash = ContentHashRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .write_model_chunk(load, &context, component, offset, bytes, hash)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::SealModel => {
            let load = ModelLoadHandle::decode(decoder)?;
            let workspace = WorkspaceHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .seal_model(load, workspace, &context)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::AbortModelLoad => {
            let load = ModelLoadHandle::decode(decoder)?;
            let workspace = WorkspaceHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .abort_model_load(load, workspace, &context)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::ReleaseModel => {
            let model = ModelHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .release_model(model, &context)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::AttachWorkspace => {
            let model = ModelHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            let policy = WorkspacePolicyRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .attach_workspace(model, &context, &policy)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::GetWorkspaceCapacity => {
            let workspace = WorkspaceHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .get_workspace_capacity(workspace, &context)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::Free => {
            let device = DeviceHandle::decode(decoder)?;
            let allocation = decoder.u64()?;
            adapter
                .free(device, allocation)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::CopyFromHost => {
            let device = DeviceHandle::decode(decoder)?;
            let allocation = decoder.u64()?;
            let offset = decoder.u64()?;
            let source = decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
            adapter
                .copy_from_host(device, allocation, offset, source)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::CopyToHost => {
            let device = DeviceHandle::decode(decoder)?;
            let allocation = decoder.u64()?;
            let offset = decoder.u64()?;
            let length = decoder.usize()?;
            if length > MAX_FRAME_PAYLOAD.saturating_sub(COPY_TO_HOST_REPLY_OVERHEAD) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let aggregate = length
                .checked_add(COPY_TO_HOST_REPLY_OVERHEAD)
                .and_then(|reply| length.checked_add(reply))
                .ok_or(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                })?;
            if aggregate > MAX_COPY_TO_HOST_AGGREGATE {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let mut destination = Vec::new();
            try_reserve_exact(&mut destination, length).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            destination.resize(length, 0);
            adapter
                .copy_to_host(device, allocation, offset, &mut destination)
                .and_then(|event| {
                    encode_reply_into(
                        reply,
                        &HostBytes {
                            event,
                            bytes: destination,
                        },
                    )
                })
        }
        Opcode::Bind => {
            let executable = ExecutableHandle::decode(decoder)?;
            let message = BindMessage::decode(decoder)?;
            let info = message.info();
            adapter
                .bind(executable, &info, &message.allocations)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::Execute => {
            let executable = ExecutableHandle::decode(decoder)?;
            let message = ExecuteMessage::decode(decoder)?;
            let identity = message.identity.identity();
            let info = ExecuteInfoRepr {
                struct_size: message.struct_size,
                identity,
                exact_preconditions: SliceRepr::of(&message.preconditions),
                publication_contracts: SliceRepr::of(&message.publication_contracts),
                inputs: SliceRepr::of(&message.inputs),
                outputs: SliceRepr::of(&message.outputs),
            };
            adapter
                .execute(
                    executable,
                    &info,
                    &message.preconditions,
                    &message.publication_contracts,
                    &message.identity.state_read_leases,
                    ExecutionBuffers::new(&message.inputs, &message.outputs),
                )
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::MaterializeState => {
            let device = DeviceHandle::decode(decoder)?;
            let requirement = StateRepresentationRequirementRepr::decode(decoder)?;
            adapter
                .materialize_state(device, requirement)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::MaintenanceCommit => {
            let state = StateHandle::decode(decoder)?;
            let message = MaintenanceMessage::decode(decoder)?;
            let info = MaintenanceCommitInfoRepr {
                struct_size: message.struct_size,
                transitions: SliceRepr::of(&message.transitions),
                safe_point: message.safe_point,
                security: message.security,
            };
            adapter
                .maintenance_commit(state, &info, &message.transitions)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::PrefetchBlocks => {
            let state = StateHandle::decode(decoder)?;
            let range = BlockRangeRepr::decode(decoder)?;
            adapter.prefetch_blocks(state, range).and_then(|outcome| {
                encode_reply_into(
                    reply,
                    &AsyncStateMessage {
                        event: outcome.event,
                        block_replica_leases: outcome.block_replica_leases,
                        representation_generation_lease: outcome.representation_generation_lease,
                    },
                )
            })
        }
        Opcode::OpenStore => {
            let device = DeviceHandle::decode(decoder)?;
            let store = decoder.u64()?;
            adapter
                .open_store(device, store)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::DurabilityProof => {
            let store = StoreHandle::decode(decoder)?;
            let manifest = ContentHashRepr::decode(decoder)?;
            adapter
                .durability_proof(store, manifest)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::RecoveryPosition => {
            let backend = BackendHandle::decode(decoder)?;
            adapter
                .recovery_position(backend)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::RecoverableIncarnations => {
            let backend = BackendHandle::decode(decoder)?;
            adapter
                .recoverable_incarnations(backend)
                .and_then(|values| encode_reply_into(reply, &IncarnationList(values)))
        }
        Opcode::OperationCapability => {
            let backend = BackendHandle::decode(decoder)?;
            let kind = decoder.u32()?;
            adapter
                .operation_capability(backend, kind)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::QueryAttemptStatus => {
            let backend = BackendHandle::decode(decoder)?;
            let key = OperationAttemptKeyRepr::decode(decoder)?;
            adapter
                .query_attempt_status(backend, &key)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::DispatchDeduplicated => {
            let backend = BackendHandle::decode(decoder)?;
            let key = OperationAttemptKeyRepr::decode(decoder)?;
            let message = SubmitIdentityMessage::decode(decoder)?;
            let identity = message.identity();
            adapter
                .dispatch_deduplicated(backend, &key, &identity, &message.state_read_leases)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::BindModel => {
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .bind_model(executable, &seat)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::ReserveSeat => {
            let seat = SeatContextRepr::decode(decoder)?;
            let positions = decoder.u64()?;
            decoder.expect_end()?;
            adapter
                .reserve_seat(&seat, positions)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::TruncateSeat => {
            let seat = SeatContextRepr::decode(decoder)?;
            let positions = decoder.u64()?;
            decoder.expect_end()?;
            adapter
                .truncate_seat(&seat, positions)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::GetSeatCapacity => {
            let seat = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .get_seat_capacity(&seat)
                .and_then(|(capacity, placement)| {
                    encode_reply_into(
                        reply,
                        &SeatCapacityMessage {
                            capacity,
                            placement,
                        },
                    )
                })
        }
        Opcode::ParkPrefix => {
            let prefix = PrefixContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .park_prefix(&prefix)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::UnparkPrefix => {
            let prefix = PrefixContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .unpark_prefix(&prefix)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::DropParkedPrefix => {
            let prefix = PrefixContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .drop_parked_prefix(&prefix)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        // ABI 26 group 28 (ADR-0052): the worker's adapter admits the share as the host's did.
        Opcode::PublishPrefix => {
            let share = crate::plugin::repr::PrefixShareRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .publish_prefix(&share)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::AttachPrefix => {
            let share = crate::plugin::repr::PrefixShareRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .attach_prefix(&share)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::DropPrefix => {
            let share = crate::plugin::repr::PrefixShareRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .drop_prefix(&share)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::GetPrefixHolding => {
            let share = crate::plugin::repr::PrefixShareRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .get_prefix_holding(&share)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        // ABI 59: the worker's adapter admits the share, answers zero blocks itself and holds the answer to the ask.
        Opcode::SpillPrefix => {
            let share = crate::plugin::repr::PrefixShareRepr::decode(decoder)?;
            let blocks = decoder.u64()?;
            decoder.expect_end()?;
            adapter
                .spill_prefix(&share, blocks)
                .and_then(|planned| encode_reply_into(reply, &planned))
        }
        // ABI 27 group 29 (ADR-0053): the worker's adapter admits the seat and the answer as the
        // host's did.
        Opcode::SetSnapshotBudget => {
            let seat = SeatContextRepr::decode(decoder)?;
            let bytes = decoder.u64()?;
            decoder.expect_end()?;
            adapter
                .set_snapshot_budget(&seat, bytes)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::GetSnapshotStore => {
            let seat = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .get_snapshot_store(&seat)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        // ABI 41 group 38 (ADR-0067): one seat context each; the worker's adapter admits the word
        // and the answer as the host's did.
        Opcode::AcquireSeat => {
            let workspace = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .acquire_seat(&workspace)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::RetireSeat => {
            let seat = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .retire_seat(&seat)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::GetSeatSupply => {
            let workspace = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .get_seat_supply(&workspace)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::StageSideRows => {
            let function = GroupFunction::StageSideRows;
            let seat = SeatContextRepr::decode(decoder)?;
            let count = decoder.usize()?;
            ensure_count_fits(decoder, count, STEP_ENCODED_BYTES)?;
            if count as u64 > crate::plugin::repr::STEP_SIDE_ROWS_MAX_ROWS {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            let mut steps = Vec::new();
            try_reserve_exact(&mut steps, count).map_err(|_| PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            })?;
            for _ in 0..count {
                steps.push(BatchedStepRepr::decode(decoder)?);
            }
            let heads = decoder.u32()?;
            let row_bytes = decoder.u32()?;
            let bytes = decoder.slice_u8()?;
            decoder.expect_end()?;
            let rows =
                crate::plugin::repr::StepSideRows::from_parts(&steps, heads, row_bytes, bytes)?;
            adapter
                .stage_side_rows(&seat, &rows)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::PinSeat => {
            let seat = SeatContextRepr::decode(decoder)?;
            let pinned = decoder.u32()?;
            decoder.expect_end()?;
            adapter
                .pin_seat(&seat, pinned)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::SpillSeat => {
            let seat = SeatContextRepr::decode(decoder)?;
            let blocks = decoder.u64()?;
            decoder.expect_end()?;
            adapter
                .spill_seat(&seat, blocks)
                .and_then(|moved| encode_reply_into(reply, &moved))
        }
        Opcode::PlanStageWorkingSet => {
            let device = DeviceHandle::decode(decoder)?;
            let shape = ModelShapeRepr::decode(decoder)?;
            let (manifest, metadata) = decode_working_set_artifacts(decoder)?;
            let seats = decoder.u64()?;
            let positions = decoder.u64()?;
            let plan = decode_precision_list::<PrecisionRoleRepr>(
                decoder,
                PRECISION_ROLE_WIRE_BYTES,
                GroupFunction::PlanStageWorkingSet,
            )?;
            let stages = decode_stages(decoder)?;
            decoder.expect_end()?;
            adapter
                .plan_stage_working_set(
                    device, &shape, manifest, metadata, seats, positions, &plan, &stages,
                )
                .and_then(|answers| encode_reply_into(reply, &StageWorkingSets(answers)))
        }
        // ABI 28 group 30 (ADR-0054): the worker's adapter admits the transfer, its window and the
        // answer as the host's did.
        Opcode::ExportPrefix => {
            let transfer = crate::plugin::repr::PrefixTransferRepr::decode(decoder)?;
            let length = decoder.usize()?;
            decoder.expect_end()?;
            if length > MAX_FRAME_PAYLOAD.saturating_sub(EXPORT_PREFIX_REPLY_OVERHEAD) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let mut destination = Vec::new();
            try_reserve_exact(&mut destination, length).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            destination.resize(length, 0);
            adapter
                .export_prefix(&transfer, &mut destination)
                .and_then(|answer| {
                    encode_reply_into(
                        reply,
                        &ParkedPrefixMessage {
                            positions: answer,
                            bytes: destination,
                        },
                    )
                })
        }
        Opcode::ImportPrefix => {
            let transfer = crate::plugin::repr::PrefixTransferRepr::decode(decoder)?;
            let bytes = decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
            decoder.expect_end()?;
            adapter
                .import_prefix(&transfer, bytes)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        // ABI 49 group 43: the worker's adapter admits the image word, its window and the answer as
        // the host's did.
        Opcode::ExportSeat => {
            let image = crate::plugin::repr::SeatImageRepr::decode(decoder)?;
            let length = decoder.usize()?;
            decoder.expect_end()?;
            if length > MAX_FRAME_PAYLOAD.saturating_sub(EXPORT_PREFIX_REPLY_OVERHEAD) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let mut destination = Vec::new();
            try_reserve_exact(&mut destination, length).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            destination.resize(length, 0);
            adapter
                .export_seat(&image, &mut destination)
                .and_then(|answer| {
                    encode_reply_into(
                        reply,
                        &ParkedPrefixMessage {
                            positions: answer,
                            bytes: destination,
                        },
                    )
                })
        }
        Opcode::ImportSeat => {
            let image = crate::plugin::repr::SeatImageRepr::decode(decoder)?;
            let bytes = decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
            decoder.expect_end()?;
            adapter
                .import_seat(&image, bytes)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::GetSeatImageLimits => {
            let workspace = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .get_seat_image_limits(&workspace)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::ReadParkedPrefix => {
            let prefix = PrefixContextRepr::decode(decoder)?;
            let length = decoder.usize()?;
            decoder.expect_end()?;
            if length > MAX_FRAME_PAYLOAD.saturating_sub(PARKED_PREFIX_REPLY_OVERHEAD) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let mut destination = Vec::new();
            try_reserve_exact(&mut destination, length).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            destination.resize(length, 0);
            adapter
                .read_parked_prefix(&prefix, &mut destination)
                .and_then(|positions| {
                    encode_reply_into(
                        reply,
                        &ParkedPrefixMessage {
                            positions,
                            bytes: destination,
                        },
                    )
                })
        }
        Opcode::AdmitParkedPrefix => {
            let prefix = PrefixContextRepr::decode(decoder)?;
            let bytes = decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
            decoder.expect_end()?;
            adapter
                .admit_parked_prefix(&prefix, bytes)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::RestorePrefixBytes => {
            let prefix = PrefixContextRepr::decode(decoder)?;
            let bytes = decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
            decoder.expect_end()?;
            adapter
                .restore_prefix_bytes(&prefix, bytes)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::GraftPrefixBytes => {
            let prefix = PrefixContextRepr::decode(decoder)?;
            let bytes = decoder.borrowed_slice_u8(MAX_FRAME_PAYLOAD)?;
            decoder.expect_end()?;
            adapter
                .graft_prefix_bytes(&prefix, bytes)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::DecodeBatched => {
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let count = decoder.usize()?;
            ensure_count_fits(decoder, count, 24)?;
            let mut steps = Vec::new();
            try_reserve_exact(&mut steps, count).map_err(|_| PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            })?;
            for _ in 0..count {
                steps.push(BatchedStepRepr::decode(decoder)?);
            }
            let presence_len = decoder.usize()?;
            decoder.expect_end()?;
            if presence_len != count {
                return Err(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::DecodeBatched,
                });
            }
            let mut presence = Vec::new();
            try_reserve_exact(&mut presence, presence_len).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            presence.resize(presence_len, 0);
            adapter
                .decode_batched(executable, &seat, &steps, &mut presence)
                .and_then(|rows| encode_reply_into(reply, &BatchedDecodeMessage { rows, presence }))
        }
        Opcode::StepRows => {
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let count = decoder.usize()?;
            ensure_count_fits(decoder, count, 24)?;
            let mut steps = Vec::new();
            try_reserve_exact(&mut steps, count).map_err(|_| PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            })?;
            for _ in 0..count {
                steps.push(BatchedStepRepr::decode(decoder)?);
            }
            let presence_len = decoder.usize()?;
            let width = decoder.usize()?;
            decoder.expect_end()?;
            if presence_len != count || width == 0 {
                return Err(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::StepRows,
                });
            }
            // **The reply is bounded before the rows are allocated**, not after the step has run:
            // the request names how wide a row it wants back, and a reply whose encoding could not
            // fit a frame — its prefix counted, as the client counts it — is refused here
            // (ADR-0012).
            if !step_rows_reply_fits(count, width) {
                return Err(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::StepRows,
                });
            }
            let mut presence = Vec::new();
            try_reserve_exact(&mut presence, presence_len).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            presence.resize(presence_len, 0);
            let mut values: Vec<Vec<f32>> = Vec::new();
            try_reserve_exact(&mut values, count).map_err(|_| PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            })?;
            for _ in 0..count {
                let mut row = Vec::new();
                try_reserve_exact(&mut row, width).map_err(|_| PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                })?;
                row.resize(width, 0.0);
                values.push(row);
            }
            let mut destinations: Vec<&mut [f32]> =
                values.iter_mut().map(Vec::as_mut_slice).collect();
            let answered =
                adapter.step_rows(executable, &seat, &steps, &mut destinations, &mut presence);
            drop(destinations);
            answered.and_then(|rows| {
                encode_reply_into(
                    reply,
                    &StepRowsMessage {
                        rows,
                        presence,
                        values,
                    },
                )
            })
        }
        Opcode::Encode => {
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let request = EncodeRequestMessage::decode(decoder)?;
            decoder.expect_end()?;
            let function = GroupFunction::Encode;
            if request.widths.len() != request.inputs.len() || request.widths.contains(&0) {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            // **The reply is bounded before the destinations are allocated**, not after the
            // forward pass has run (ADR-0012): the request names how wide each answer is.
            // A frame-length defect, not a malformed request: a client that keeps the bound never
            // sends this, so one that did is a broken peer and the channel is retired.
            if !encode_reply_fits(&request.widths) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let inputs = request.borrowed()?;
            let mut values: Vec<Vec<f32>> = Vec::new();
            try_reserve_exact(&mut values, request.widths.len()).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            for width in &request.widths {
                let mut row = Vec::new();
                try_reserve_exact(&mut row, *width).map_err(|_| PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                })?;
                row.resize(*width, 0.0);
                values.push(row);
            }
            let mut destinations: Vec<&mut [f32]> =
                values.iter_mut().map(Vec::as_mut_slice).collect();
            let answered = adapter.encode(executable, &seat, &inputs, &mut destinations);
            drop(destinations);
            answered
                .and_then(|written| encode_reply_into(reply, &EncodeMessage { written, values }))
        }
        Opcode::VerifyRows => {
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let owned = decode_verify_runs(decoder, GroupFunction::VerifyRows)?;
            let width = decoder.usize()?;
            decoder.expect_end()?;
            let function = GroupFunction::VerifyRows;
            let total: usize = owned.iter().map(|(_, _, tokens)| tokens.len()).sum();
            if total == 0
                || total as u64 > crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS
                || width == 0
            {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            // **The reply is bounded before the rows are allocated**, not after the verify has run
            // (ADR-0012), and refused as the frame-length defect a client keeping the bound never
            // sends.
            if !verify_rows_reply_fits(total, width) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let runs: Vec<crate::plugin::repr::VerifyRunInput<'_>> = owned
                .iter()
                .map(
                    |(slot, first_position, tokens)| crate::plugin::repr::VerifyRunInput {
                        slot: *slot,
                        first_position: *first_position,
                        tokens,
                    },
                )
                .collect();
            let mut values: Vec<Vec<f32>> = Vec::new();
            try_reserve_exact(&mut values, total).map_err(|_| PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            })?;
            for _ in 0..total {
                let mut row = Vec::new();
                try_reserve_exact(&mut row, width).map_err(|_| PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                })?;
                row.resize(width, 0.0);
                values.push(row);
            }
            let mut destinations: Vec<&mut [f32]> =
                values.iter_mut().map(Vec::as_mut_slice).collect();
            let answered = adapter.verify_rows(executable, &seat, &runs, &mut destinations);
            drop(destinations);
            answered
                .and_then(|written| encode_reply_into(reply, &EncodeMessage { written, values }))
        }
        Opcode::PrefillRows => {
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let owned = decode_prefill_chunks(decoder, GroupFunction::PrefillRows)?;
            let width = decoder.usize()?;
            decoder.expect_end()?;
            let function = GroupFunction::PrefillRows;
            let deciding = owned
                .iter()
                .filter(|(_, decides, _, _, _, _)| *decides)
                .count();
            if deciding > 0 && width == 0 {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            // **The reply is bounded before the rows are allocated**, not after the chunks have
            // run (ADR-0012), and refused as the frame-length defect a client keeping the bound
            // never sends.
            if !verify_rows_reply_fits(deciding, width) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let chunks: Vec<crate::plugin::repr::PrefillChunkInput<'_>> = owned
                .iter()
                .map(
                    |(slot, decides, decode_row, first_position, prompt_end, tokens)| {
                        crate::plugin::repr::PrefillChunkInput {
                            slot: *slot,
                            decides: *decides,
                            decode_row: *decode_row,
                            first_position: *first_position,
                            tokens,
                            prompt_end: *prompt_end,
                        }
                    },
                )
                .collect();
            let mut values: Vec<Vec<f32>> = Vec::new();
            try_reserve_exact(&mut values, deciding).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            for _ in 0..deciding {
                let mut row = Vec::new();
                try_reserve_exact(&mut row, width).map_err(|_| PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                })?;
                row.resize(width, 0.0);
                values.push(row);
            }
            let mut destinations: Vec<&mut [f32]> =
                values.iter_mut().map(Vec::as_mut_slice).collect();
            let answered = adapter.prefill_rows(executable, &seat, &chunks, &mut destinations);
            drop(destinations);
            answered
                .and_then(|written| encode_reply_into(reply, &EncodeMessage { written, values }))
        }
        Opcode::EncodeFeatures => {
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let window = decode_feature_window(decoder)?;
            decoder.expect_end()?;
            adapter
                .encode_features(executable, &seat, &window.input())
                .and_then(|written| encode_reply_into(reply, &written))
        }
        Opcode::GetCrossRegion => {
            let seat = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .get_cross_region(&seat)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::EnqueueStepRows => {
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let steps = decode_enqueued_steps(decoder)?;
            let ticket = decoder.u64()?;
            decoder.expect_end()?;
            adapter
                .enqueue_step_rows(executable, &seat, &steps, ticket)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::EnqueueStepGreedy => {
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let steps = decode_enqueued_chained_steps(decoder)?;
            let ticket = decoder.u64()?;
            decoder.expect_end()?;
            adapter
                .enqueue_step_greedy(executable, &seat, &steps, ticket)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::CollectStepGreedy => {
            let executable = ExecutableHandle::decode(decoder)?;
            let ticket = decoder.u64()?;
            let count = decoder.usize()?;
            decoder.expect_end()?;
            // **The reply is bounded before the records are allocated** (ADR-0012), by the rule the
            // client applied to the same number.
            if count == 0 || !chained_picks_reply_fits(count) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let mut picks = Vec::new();
            try_reserve_exact(&mut picks, count).map_err(|_| PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            })?;
            picks.resize(count, crate::plugin::repr::GreedyPickRepr::default());
            adapter
                .collect_step_greedy(executable, ticket, &mut picks)
                .and_then(|written| {
                    encode_reply_into(reply, &ChainedPicksMessage { written, picks })
                })
        }
        Opcode::EnqueueEncodeFeatures => {
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let window = decode_feature_window(decoder)?;
            let ticket = decoder.u64()?;
            decoder.expect_end()?;
            adapter
                .enqueue_encode_features(executable, &seat, &window.input(), ticket)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::PollStep => {
            let executable = ExecutableHandle::decode(decoder)?;
            let ticket = decoder.u64()?;
            decoder.expect_end()?;
            adapter
                .poll_step(executable, ticket)
                .and_then(|state| encode_reply_into(reply, &state))
        }
        Opcode::CollectStep => {
            let executable = ExecutableHandle::decode(decoder)?;
            let ticket = decoder.u64()?;
            let count = decoder.usize()?;
            let presence_len = decoder.usize()?;
            let width = decoder.usize()?;
            decoder.expect_end()?;
            // **The reply is bounded before the rows are allocated** (ADR-0012), by the one rule
            // the validator applied to the same three numbers.
            check_collect_shape(count, presence_len, width)?;
            let mut presence = Vec::new();
            try_reserve_exact(&mut presence, presence_len).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            presence.resize(presence_len, 0);
            let mut values: Vec<Vec<f32>> = Vec::new();
            try_reserve_exact(&mut values, count).map_err(|_| PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            })?;
            for _ in 0..count {
                let mut row = Vec::new();
                try_reserve_exact(&mut row, width).map_err(|_| PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                })?;
                row.resize(width, 0.0);
                values.push(row);
            }
            let mut destinations: Vec<&mut [f32]> =
                values.iter_mut().map(Vec::as_mut_slice).collect();
            let answered =
                adapter.collect_step(executable, ticket, &mut destinations, &mut presence);
            drop(destinations);
            answered.and_then(|rows| {
                encode_reply_into(
                    reply,
                    &StepRowsMessage {
                        rows,
                        presence,
                        values,
                    },
                )
            })
        }
        Opcode::GetSpeechPatches => {
            let model = ModelHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .get_speech_patches(model, &context)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::EncodeReference => {
            let function = GroupFunction::EncodeReference;
            let model = ModelHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            let samples = decoder.slice_f32()?;
            let capacity = decoder.usize()?;
            decoder.expect_end()?;
            // **The reply is bounded before the latents are allocated** (ADR-0012).
            if !verify_rows_reply_fits(1, capacity) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let mut latents = Vec::new();
            try_reserve_exact(&mut latents, capacity).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            latents.resize(capacity, 0.0);
            adapter
                .encode_reference(model, &context, &samples, &mut latents)
                .and_then(|patches| {
                    let info = adapter.get_speech_patches(model, &context)?;
                    let used = usize::try_from(patches)
                        .ok()
                        .and_then(|patches| patches.checked_mul(info.patch_floats()))
                        .filter(|used| *used <= latents.len())
                        .ok_or(PluginRefusal::MalformedBuffer { function })?;
                    latents.truncate(used);
                    encode_reply_into(
                        reply,
                        &EncodeMessage {
                            written: patches,
                            values: vec![latents],
                        },
                    )
                })
        }
        Opcode::PrefillSpeech => {
            let executable = ExecutableHandle::decode(decoder)?;
            let workspace = SeatContextRepr::decode(decoder)?;
            let rows = decode_speech_prefill_rows(decoder)?;
            decoder.expect_end()?;
            let inputs: Vec<crate::plugin::repr::SpeechPrefillRowInput<'_>> = rows
                .iter()
                .map(crate::plugin::repr::SpeechPrefillRow::input)
                .collect();
            adapter
                .prefill_speech(executable, &workspace, &inputs)
                .and_then(|answers| encode_reply_into(reply, &SpeechPrefillMessage { answers }))
        }
        Opcode::StepSpeechRows => {
            let function = GroupFunction::StepSpeechRows;
            let executable = ExecutableHandle::decode(decoder)?;
            let workspace = SeatContextRepr::decode(decoder)?;
            let rows = decode_speech_rows(decoder)?;
            decoder.expect_end()?;
            // **The reply is bounded before the samples are allocated** (ADR-0012).
            let capacities: Vec<usize> = rows.iter().map(|(_, capacity)| *capacity).collect();
            if !synthesis_rows_reply_fits(&capacities) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let mut buffers: Vec<Vec<f32>> = Vec::new();
            try_reserve_exact(&mut buffers, rows.len()).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            for capacity in &capacities {
                let mut samples = Vec::new();
                try_reserve_exact(&mut samples, *capacity).map_err(|_| {
                    PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::LengthPastFrame,
                    }
                })?;
                samples.resize(*capacity, 0.0);
                buffers.push(samples);
            }
            let inputs: Vec<crate::plugin::repr::SpeechStepInput<'_>> =
                rows.iter().map(|(row, _)| row.input()).collect();
            let mut destinations: Vec<&mut [f32]> =
                buffers.iter_mut().map(Vec::as_mut_slice).collect();
            let answers =
                adapter.step_speech_rows(executable, &workspace, &inputs, &mut destinations)?;
            drop(destinations);
            if answers.len() != buffers.len() {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            for (buffer, answer) in buffers.iter_mut().zip(&answers) {
                let used = usize::try_from(answer.samples)
                    .ok()
                    .filter(|used| *used <= buffer.len())
                    .ok_or(PluginRefusal::MalformedBuffer { function })?;
                buffer.truncate(used);
            }
            encode_reply_into(
                reply,
                &SpeechRowsMessage {
                    answers,
                    values: buffers,
                },
            )
        }
        Opcode::GetVoice => {
            let model = ModelHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .get_voice(model, &context)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::Synthesize => {
            let model = ModelHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            let (ids, noise_scale, length_scale, noise_w, seed) =
                decode_synthesis_request(decoder)?;
            let capacity = decoder.usize()?;
            decoder.expect_end()?;
            // **The reply is bounded before the samples are allocated** (ADR-0012): a destination
            // the frame could not carry is the frame-length defect a client keeping the bound never
            // sends.
            if !verify_rows_reply_fits(1, capacity) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let mut samples = Vec::new();
            try_reserve_exact(&mut samples, capacity).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            samples.resize(capacity, 0.0);
            let request = crate::plugin::repr::SynthesisInput {
                ids: &ids,
                noise_scale,
                length_scale,
                noise_w,
                seed,
            };
            adapter
                .synthesize(model, &context, &request, &mut samples)
                .and_then(|written| {
                    let used = usize::try_from(written)
                        .ok()
                        .filter(|used| *used <= samples.len())
                        .ok_or(PluginRefusal::MalformedBuffer {
                            function: GroupFunction::Synthesize,
                        })?;
                    samples.truncate(used);
                    encode_reply_into(
                        reply,
                        &EncodeMessage {
                            written,
                            values: vec![samples],
                        },
                    )
                })
        }
        Opcode::SynthesizeRows => {
            let function = GroupFunction::SynthesizeRows;
            let model = ModelHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            let rows = decode_synthesis_rows(decoder)?;
            decoder.expect_end()?;
            // **The reply is bounded before the samples are allocated** (ADR-0012).
            let capacities: Vec<usize> = rows.iter().map(|row| row.5).collect();
            if !synthesis_rows_reply_fits(&capacities) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let mut buffers: Vec<Vec<f32>> = Vec::new();
            try_reserve_exact(&mut buffers, rows.len()).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            for capacity in &capacities {
                let mut samples = Vec::new();
                try_reserve_exact(&mut samples, *capacity).map_err(|_| {
                    PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::LengthPastFrame,
                    }
                })?;
                samples.resize(*capacity, 0.0);
                buffers.push(samples);
            }
            let requests: Vec<crate::plugin::repr::SynthesisInput<'_>> = rows
                .iter()
                .map(|(ids, noise_scale, length_scale, noise_w, seed, _)| {
                    crate::plugin::repr::SynthesisInput {
                        ids,
                        noise_scale: *noise_scale,
                        length_scale: *length_scale,
                        noise_w: *noise_w,
                        seed: *seed,
                    }
                })
                .collect();
            let mut destinations: Vec<&mut [f32]> =
                buffers.iter_mut().map(Vec::as_mut_slice).collect();
            let answers = adapter.synthesize_rows(model, &context, &requests, &mut destinations)?;
            drop(destinations);
            if answers.len() != buffers.len() {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            for (buffer, answer) in buffers.iter_mut().zip(&answers) {
                let used = usize::try_from(answer.written)
                    .ok()
                    .filter(|used| *used <= buffer.len())
                    .ok_or(PluginRefusal::MalformedBuffer { function })?;
                buffer.truncate(used);
            }
            encode_reply_into(
                reply,
                &SynthesisRowsMessage {
                    answers,
                    values: buffers,
                },
            )
        }
        Opcode::DropCross => {
            let seat = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .drop_cross(&seat)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::StepGreedy => {
            let function = GroupFunction::StepGreedy;
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let count = decoder.usize()?;
            ensure_count_fits(decoder, count, 24)?;
            let mut steps = Vec::new();
            try_reserve_exact(&mut steps, count).map_err(|_| PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            })?;
            for _ in 0..count {
                steps.push(BatchedStepRepr::decode(decoder)?);
            }
            let picks = decoder.slice_u8()?;
            let presence_len = decoder.usize()?;
            let width = decoder.usize()?;
            decoder.expect_end()?;
            if presence_len != count || picks.len() != count {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            let records = picks.iter().filter(|flag| **flag == 1).count();
            let unflagged = count - records;
            if unflagged > 0 && width == 0 {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            // **The reply is bounded before the rows are allocated**, not after the steps have run
            // (ADR-0012), and refused as the frame-length defect a client keeping the bound never
            // sends. Every flag past one is the adapter's refusal below, before anything runs.
            if !greedy_reply_fits(presence_len, unflagged, width, records) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let mut presence = Vec::new();
            try_reserve_exact(&mut presence, presence_len).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            presence.resize(presence_len, 0);
            let mut values = greedy_rows_storage(unflagged, width)?;
            let mut answers = Vec::new();
            try_reserve_exact(&mut answers, records).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            answers.resize(records, crate::plugin::repr::GreedyPickRepr::default());
            let mut destinations: Vec<&mut [f32]> =
                values.iter_mut().map(Vec::as_mut_slice).collect();
            let answered = adapter.step_greedy(
                executable,
                &seat,
                &steps,
                &picks,
                &mut destinations,
                &mut answers,
                &mut presence,
            );
            drop(destinations);
            answered.and_then(|answered| {
                encode_reply_into(
                    reply,
                    &GreedyRowsMessage {
                        answered,
                        presence,
                        values,
                        picks: answers,
                    },
                )
            })
        }
        Opcode::PrefillGreedy => {
            let function = GroupFunction::PrefillGreedy;
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let owned = decode_prefill_chunks(decoder, function)?;
            let picks = decoder.slice_u8()?;
            let width = decoder.usize()?;
            decoder.expect_end()?;
            if picks.len() != owned.len() {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            let records = owned
                .iter()
                .zip(&picks)
                .filter(|((_, decides, _, _, _, _), flag)| *decides && **flag == 1)
                .count();
            let unflagged = owned
                .iter()
                .zip(&picks)
                .filter(|((_, decides, _, _, _, _), flag)| *decides && **flag == 0)
                .count();
            if unflagged > 0 && width == 0 {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            // **The reply is bounded before the rows are allocated** (ADR-0012), as
            // `PrefillRows`'s is.
            if !greedy_reply_fits(0, unflagged, width, records) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let chunks: Vec<crate::plugin::repr::PrefillChunkInput<'_>> = owned
                .iter()
                .map(
                    |(slot, decides, decode_row, first_position, prompt_end, tokens)| {
                        crate::plugin::repr::PrefillChunkInput {
                            slot: *slot,
                            decides: *decides,
                            decode_row: *decode_row,
                            first_position: *first_position,
                            tokens,
                            prompt_end: *prompt_end,
                        }
                    },
                )
                .collect();
            let mut values = greedy_rows_storage(unflagged, width)?;
            let mut answers = Vec::new();
            try_reserve_exact(&mut answers, records).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            answers.resize(records, crate::plugin::repr::GreedyPickRepr::default());
            let mut destinations: Vec<&mut [f32]> =
                values.iter_mut().map(Vec::as_mut_slice).collect();
            let answered = adapter.prefill_greedy(
                executable,
                &seat,
                &chunks,
                &picks,
                &mut destinations,
                &mut answers,
            );
            drop(destinations);
            answered.and_then(|answered| {
                encode_reply_into(
                    reply,
                    &GreedyRowsMessage {
                        answered,
                        presence: Vec::new(),
                        values,
                        picks: answers,
                    },
                )
            })
        }
        Opcode::VerifyGreedy => {
            let function = GroupFunction::VerifyGreedy;
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let owned = decode_verify_runs(decoder, function)?;
            let picks = decoder.slice_u8()?;
            let width = decoder.usize()?;
            decoder.expect_end()?;
            if picks.len() != owned.len() {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            let total: usize = owned.iter().map(|(_, _, tokens)| tokens.len()).sum();
            if total == 0 || total as u64 > crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            let records: usize = owned
                .iter()
                .zip(&picks)
                .filter(|(_, flag)| **flag == 1)
                .map(|((_, _, tokens), _)| tokens.len())
                .sum();
            let unflagged = total - records.min(total);
            if unflagged > 0 && width == 0 {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            // **The reply is bounded before the rows are allocated**, not after the verify has run
            // (ADR-0012), and refused as the frame-length defect a client keeping the bound never
            // sends. Every flag past one is the adapter's refusal below, before anything runs.
            if !greedy_reply_fits(0, unflagged, width, records) {
                return Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                });
            }
            let runs: Vec<crate::plugin::repr::VerifyRunInput<'_>> = owned
                .iter()
                .map(
                    |(slot, first_position, tokens)| crate::plugin::repr::VerifyRunInput {
                        slot: *slot,
                        first_position: *first_position,
                        tokens,
                    },
                )
                .collect();
            let mut values = greedy_rows_storage(unflagged, width)?;
            let mut answers = Vec::new();
            try_reserve_exact(&mut answers, records).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            answers.resize(records, crate::plugin::repr::GreedyPickRepr::default());
            let mut destinations: Vec<&mut [f32]> =
                values.iter_mut().map(Vec::as_mut_slice).collect();
            let answered = adapter.verify_greedy(
                executable,
                &seat,
                &runs,
                &picks,
                &mut destinations,
                &mut answers,
            );
            drop(destinations);
            answered.and_then(|answered| {
                encode_reply_into(
                    reply,
                    &GreedyRowsMessage {
                        answered,
                        presence: Vec::new(),
                        values,
                        picks: answers,
                    },
                )
            })
        }
        Opcode::StepSampled => {
            use crate::plugin::repr::{
                SAMPLED_KIND_GREEDY, SAMPLED_KIND_ROW, SAMPLED_KIND_SAMPLED,
            };
            let function = GroupFunction::StepSampled;
            let past_frame = || PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            };
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let count = decoder.usize()?;
            ensure_count_fits(decoder, count, 24)?;
            let mut steps = Vec::new();
            try_reserve_exact(&mut steps, count).map_err(|_| past_frame())?;
            for _ in 0..count {
                steps.push(BatchedStepRepr::decode(decoder)?);
            }
            let kinds = decoder.slice_u8()?;
            let params = decode_sampling_params(decoder)?;
            let presence_len = decoder.usize()?;
            let width = decoder.usize()?;
            decoder.expect_end()?;
            if presence_len != count || kinds.len() != count {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            let counted = |wanted: u8| kinds.iter().filter(|kind| **kind == wanted).count();
            let (rows, greedy, sampled) = (
                counted(SAMPLED_KIND_ROW),
                counted(SAMPLED_KIND_GREEDY),
                counted(SAMPLED_KIND_SAMPLED),
            );
            if rows > 0 && width == 0 {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            // **The reply is bounded before the rows are allocated**, not after the steps have run
            // (ADR-0012), and refused as the frame-length defect a client keeping the bound never
            // sends. A kind past two is the adapter's refusal below, before anything runs.
            if !sampled_reply_fits(presence_len, rows, width, greedy, sampled) {
                return Err(past_frame());
            }
            let mut presence = Vec::new();
            try_reserve_exact(&mut presence, presence_len).map_err(|_| past_frame())?;
            presence.resize(presence_len, 0);
            let mut values = greedy_rows_storage(rows, width)?;
            let mut greedy_answers = Vec::new();
            try_reserve_exact(&mut greedy_answers, greedy).map_err(|_| past_frame())?;
            greedy_answers.resize(greedy, crate::plugin::repr::GreedyPickRepr::default());
            let mut sampled_answers = Vec::new();
            try_reserve_exact(&mut sampled_answers, sampled).map_err(|_| past_frame())?;
            sampled_answers.resize(sampled, crate::plugin::repr::SampledPickRepr::default());
            let mut destinations: Vec<&mut [f32]> =
                values.iter_mut().map(Vec::as_mut_slice).collect();
            let answered = adapter.step_sampled(
                executable,
                &seat,
                &steps,
                &kinds,
                &params,
                &mut destinations,
                &mut greedy_answers,
                &mut sampled_answers,
                &mut presence,
            );
            drop(destinations);
            answered.and_then(|answered| {
                encode_reply_into(
                    reply,
                    &SampledRowsMessage {
                        answered,
                        presence,
                        values,
                        greedy: greedy_answers,
                        sampled: sampled_answers,
                    },
                )
            })
        }
        Opcode::VerifySampled => {
            use crate::plugin::repr::{
                SAMPLED_KIND_GREEDY, SAMPLED_KIND_ROW, SAMPLED_KIND_SAMPLED,
            };
            let function = GroupFunction::VerifySampled;
            let past_frame = || PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            };
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let owned = decode_verify_runs(decoder, function)?;
            let kinds = decoder.slice_u8()?;
            let params = decode_sampling_params(decoder)?;
            let width = decoder.usize()?;
            decoder.expect_end()?;
            if kinds.len() != owned.len() {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            let total: usize = owned.iter().map(|(_, _, tokens)| tokens.len()).sum();
            if total == 0 || total as u64 > crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            let counted = |wanted: u8| -> usize {
                owned
                    .iter()
                    .zip(&kinds)
                    .filter(|(_, kind)| **kind == wanted)
                    .map(|((_, _, tokens), _)| tokens.len())
                    .sum()
            };
            let (rows, greedy, sampled) = (
                counted(SAMPLED_KIND_ROW),
                counted(SAMPLED_KIND_GREEDY),
                counted(SAMPLED_KIND_SAMPLED),
            );
            if rows > 0 && width == 0 {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            // **The reply is bounded before the rows are allocated**, not after the verify has run
            // (ADR-0012). A kind past two is the adapter's refusal below, before anything runs.
            if !sampled_reply_fits(0, rows, width, greedy, sampled) {
                return Err(past_frame());
            }
            let runs: Vec<crate::plugin::repr::VerifyRunInput<'_>> = owned
                .iter()
                .map(
                    |(slot, first_position, tokens)| crate::plugin::repr::VerifyRunInput {
                        slot: *slot,
                        first_position: *first_position,
                        tokens,
                    },
                )
                .collect();
            let mut values = greedy_rows_storage(rows, width)?;
            let mut greedy_answers = Vec::new();
            try_reserve_exact(&mut greedy_answers, greedy).map_err(|_| past_frame())?;
            greedy_answers.resize(greedy, crate::plugin::repr::GreedyPickRepr::default());
            let mut sampled_answers = Vec::new();
            try_reserve_exact(&mut sampled_answers, sampled).map_err(|_| past_frame())?;
            sampled_answers.resize(sampled, crate::plugin::repr::SampledPickRepr::default());
            let mut destinations: Vec<&mut [f32]> =
                values.iter_mut().map(Vec::as_mut_slice).collect();
            let answered = adapter.verify_sampled(
                executable,
                &seat,
                &runs,
                &kinds,
                &params,
                &mut destinations,
                &mut greedy_answers,
                &mut sampled_answers,
            );
            drop(destinations);
            answered.and_then(|answered| {
                encode_reply_into(
                    reply,
                    &SampledRowsMessage {
                        answered,
                        presence: Vec::new(),
                        values,
                        greedy: greedy_answers,
                        sampled: sampled_answers,
                    },
                )
            })
        }
        Opcode::VerifySpeculative => {
            use crate::plugin::repr::{
                SAMPLED_KIND_GREEDY, SAMPLED_KIND_ROW, SAMPLED_KIND_SAMPLED,
                SAMPLED_KIND_SPECULATIVE,
            };
            let function = GroupFunction::VerifySpeculative;
            let past_frame = || PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            };
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let owned = decode_verify_runs(decoder, function)?;
            let kinds = decoder.slice_u8()?;
            let params = decode_sampling_params(decoder)?;
            let proposals = decode_proposals(decoder)?;
            let width = decoder.usize()?;
            decoder.expect_end()?;
            if kinds.len() != owned.len() {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            let total: usize = owned.iter().map(|(_, _, tokens)| tokens.len()).sum();
            if total == 0 || total as u64 > crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            let counted = |wanted: u8| -> usize {
                owned
                    .iter()
                    .zip(&kinds)
                    .filter(|(_, kind)| **kind == wanted)
                    .map(|((_, _, tokens), _)| tokens.len())
                    .sum()
            };
            let (rows, greedy, sampled, speculative) = (
                counted(SAMPLED_KIND_ROW),
                counted(SAMPLED_KIND_GREEDY),
                counted(SAMPLED_KIND_SAMPLED),
                counted(SAMPLED_KIND_SPECULATIVE),
            );
            if rows > 0 && width == 0 {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
            // **The reply is bounded before the rows are allocated** (ADR-0012), as
            // `verify_sampled`'s is; a kind past three is the adapter's refusal below.
            if !sampled_reply_fits(0, rows, width, greedy, sampled + speculative + 1) {
                return Err(past_frame());
            }
            let runs: Vec<crate::plugin::repr::VerifyRunInput<'_>> = owned
                .iter()
                .map(
                    |(slot, first_position, tokens)| crate::plugin::repr::VerifyRunInput {
                        slot: *slot,
                        first_position: *first_position,
                        tokens,
                    },
                )
                .collect();
            let mut values = greedy_rows_storage(rows, width)?;
            let mut greedy_answers = Vec::new();
            try_reserve_exact(&mut greedy_answers, greedy).map_err(|_| past_frame())?;
            greedy_answers.resize(greedy, crate::plugin::repr::GreedyPickRepr::default());
            let mut sampled_answers = Vec::new();
            try_reserve_exact(&mut sampled_answers, sampled).map_err(|_| past_frame())?;
            sampled_answers.resize(sampled, crate::plugin::repr::SampledPickRepr::default());
            let mut speculative_answers = Vec::new();
            try_reserve_exact(&mut speculative_answers, speculative).map_err(|_| past_frame())?;
            speculative_answers.resize(
                speculative,
                crate::plugin::repr::SpeculativePickRepr::default(),
            );
            let mut destinations: Vec<&mut [f32]> =
                values.iter_mut().map(Vec::as_mut_slice).collect();
            let answered = adapter.verify_speculative(
                executable,
                &seat,
                &runs,
                &kinds,
                &params,
                &proposals,
                &mut destinations,
                &mut greedy_answers,
                &mut sampled_answers,
                &mut speculative_answers,
            );
            drop(destinations);
            answered.and_then(|answered| {
                encode_reply_into(
                    reply,
                    &SpeculativeRowsMessage {
                        rows: SampledRowsMessage {
                            answered,
                            presence: Vec::new(),
                            values,
                            greedy: greedy_answers,
                            sampled: sampled_answers,
                        },
                        speculative: speculative_answers,
                    },
                )
            })
        }
        Opcode::DraftSampled => {
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let last_token = decoder.u32()?;
            let params = crate::plugin::repr::SamplingParamsRepr::decode(decoder)?;
            let capacity = decoder.usize()?;
            decoder.expect_end()?;
            // At most 32 records, refused before the destination is allocated.
            crate::plugin::repr::admit_draft_sampled(&params, capacity)?;
            let mut proposals = Vec::new();
            try_reserve_exact(&mut proposals, capacity).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            proposals.resize(capacity, crate::plugin::repr::DraftProposalRepr::default());
            adapter
                .draft_sampled(executable, &seat, last_token, &params, &mut proposals)
                .and_then(|written| {
                    encode_reply_into(reply, &DraftSampledMessage { written, proposals })
                })
        }
        Opcode::CommitVerified => {
            let seat = SeatContextRepr::decode(decoder)?;
            let commits = decode_commits(decoder)?;
            decoder.expect_end()?;
            adapter
                .commit_verified(&seat, &commits)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::AttachDrafter => {
            let target = SeatContextRepr::decode(decoder)?;
            let drafter = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .attach_drafter(&target, &drafter)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::AttachTower => {
            let text = SeatContextRepr::decode(decoder)?;
            let tower = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .attach_tower(&text, &tower)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::Draft => {
            let executable = ExecutableHandle::decode(decoder)?;
            let seat = SeatContextRepr::decode(decoder)?;
            let last_token = decoder.u32()?;
            let capacity = decoder.usize()?;
            decoder.expect_end()?;
            // At most 32 slots, refused before the destination is allocated.
            crate::plugin::hosting::admit_draft_request(capacity, GroupFunction::Draft)?;
            let mut tokens = Vec::new();
            try_reserve_exact(&mut tokens, capacity).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            tokens.resize(capacity, 0_u32);
            adapter
                .draft(executable, &seat, last_token, &mut tokens)
                .and_then(|written| encode_reply_into(reply, &DraftMessage { written, tokens }))
        }
        Opcode::LetGoDrafting => {
            let seat = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .let_go_drafting(&seat)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::HoldDrafting => {
            let seat = SeatContextRepr::decode(decoder)?;
            let held = decoder.u32()?;
            decoder.expect_end()?;
            crate::plugin::hosting::admit_flag(held, GroupFunction::HoldDrafting)?;
            adapter
                .hold_drafting(&seat, held == 1)
                .and_then(|moved| encode_reply_into(reply, &moved))
        }
        Opcode::VerifyCallRows => {
            let workspace = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .verify_call_rows(&workspace)
                .and_then(|rows| encode_reply_into(reply, &rows))
        }
        Opcode::BeginGraphLoad => {
            let device = DeviceHandle::decode(decoder)?;
            let context = ModelLoadContextRepr::decode(decoder)?;
            let hash = ContentHashRepr::decode(decoder)?;
            let bytes = decoder.borrowed_slice_u8(64 * 1024 * 1024)?;
            let load = GraphLoadMessage::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .begin_graph_load(device, &context, bytes, hash, &load.borrowed())
                .and_then(|answer| encode_reply_into(reply, &answer))
        }
        Opcode::RunGraph => {
            let seat = SeatContextRepr::decode(decoder)?;
            let message = RunGraphRequestMessage::decode(decoder)?;
            decoder.expect_end()?;
            let function = GroupFunction::RunGraph;
            // **Both bounds again, before any output storage is allocated** (ADR-0012): the
            // request names every capacity the reply could carry. Refused as the frame-length
            // defect, which the adapter's own refusals never are, so a witness can tell the
            // worker's check from anything behind it.
            crate::plugin::graph::admit_graph_transport(&message.sizes(), function).map_err(
                |_| PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                },
            )?;
            let mut storage: Vec<Vec<crate::plugin::graph::TensorStorage>> = Vec::new();
            try_reserve_exact(&mut storage, message.requests.len()).map_err(|_| {
                PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame,
                }
            })?;
            for request in &message.requests {
                let mut outputs = Vec::new();
                try_reserve_exact(&mut outputs, request.outputs.len()).map_err(|_| {
                    PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::LengthPastFrame,
                    }
                })?;
                for (_, _, capacity) in &request.outputs {
                    let capacity = usize::try_from(*capacity)
                        .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
                    outputs.push(crate::plugin::graph::TensorStorage::zeroed(
                        capacity, function,
                    )?);
                }
                storage.push(outputs);
            }
            let tensors: Vec<Vec<crate::plugin::graph::GraphTensor<'_>>> = message
                .requests
                .iter()
                .map(|request| {
                    request
                        .inputs
                        .iter()
                        .map(|input| crate::plugin::graph::GraphTensor {
                            port: input.port,
                            dtype: input.dtype,
                            rank: input.rank,
                            shape: input.shape,
                            bytes: input.bytes.as_bytes(),
                        })
                        .collect()
                })
                .collect();
            let mut outputs: Vec<Vec<crate::plugin::graph::GraphOutput<'_>>> = message
                .requests
                .iter()
                .zip(storage.iter_mut())
                .map(|(request, buffers)| {
                    request
                        .outputs
                        .iter()
                        .zip(buffers.iter_mut())
                        .map(
                            |((port, dtype, _), buffer)| crate::plugin::graph::GraphOutput {
                                port: *port,
                                dtype: *dtype,
                                bytes: buffer.as_bytes_mut(),
                                rank: 0,
                                shape: [0; 8],
                                written: 0,
                            },
                        )
                        .collect()
                })
                .collect();
            let mut requests: Vec<crate::plugin::graph::GraphRequest<'_, '_>> = tensors
                .iter()
                .zip(outputs.iter_mut())
                .map(|(inputs, outputs)| crate::plugin::graph::GraphRequest { inputs, outputs })
                .collect();
            let answered = adapter.run_graph(&seat, &mut requests);
            drop(requests);
            answered.and_then(|answered| {
                let mut replied = Vec::new();
                try_reserve_exact(&mut replied, outputs.len()).map_err(|_| {
                    PluginRefusal::BridgeProtocol {
                        defect: BridgeDefect::LengthPastFrame,
                    }
                })?;
                for request in &outputs {
                    let mut row = Vec::new();
                    for output in request {
                        // The written bytes only: the adapter checked `written` against the
                        // capacity before answering `Ok`.
                        let written = usize::try_from(output.written)
                            .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
                        let bytes = output
                            .bytes
                            .get(..written)
                            .ok_or(PluginRefusal::MalformedBuffer { function })?;
                        row.push(RunGraphOutputWire {
                            rank: output.rank,
                            shape: output.shape,
                            written: output.written,
                            bytes: bytes.to_vec(),
                        });
                    }
                    replied.push(row);
                }
                encode_reply_into(
                    reply,
                    &RunGraphReplyMessage {
                        answered,
                        requests: replied,
                    },
                )
            })
        }
        Opcode::ReleaseSeat => {
            let seat = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .release_seat(&seat)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::SetPrefixStoreBudget => {
            let seat = SeatContextRepr::decode(decoder)?;
            let bytes = decoder.u64()?;
            decoder.expect_end()?;
            adapter
                .set_prefix_store_budget(&seat, bytes)
                .and_then(|()| encode_reply_into(reply, &Unit))
        }
        Opcode::GetPlacementLedger => {
            let seat = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .get_placement_ledger(&seat)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        Opcode::LastStepOccupancy => {
            let seat = SeatContextRepr::decode(decoder)?;
            decoder.expect_end()?;
            adapter
                .last_step_occupancy(&seat)
                .and_then(|value| encode_reply_into(reply, &value))
        }
        // Cleanup opcodes are handled by the loop before dispatch; an opcode that reaches here is
        // a protocol error rather than a call, and saying so is better than answering it.
        Opcode::ReleaseWorkspace => Err(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::UnknownOpcode,
        }),
        Opcode::Shutdown => Err(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::UnknownOpcode,
        }),
    }
}

#[cfg(test)]
mod source_installation_io_tests {
    use super::*;
    use crate::plugin::hosting::InProcessAdapter;

    #[derive(Debug)]
    struct OriginalIoMarker;

    impl std::fmt::Display for OriginalIoMarker {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("the original physical read failure")
        }
    }

    impl std::error::Error for OriginalIoMarker {}

    struct PrefixStream {
        input: std::io::Cursor<Vec<u8>>,
        output: Vec<u8>,
        reads: usize,
        writes: usize,
        interrupt_read: bool,
        interrupt_write: bool,
        terminal_read: Option<std::io::Error>,
        interrupt_flush: bool,
        flushes: usize,
    }

    impl PrefixStream {
        fn holding(payload: &[u8]) -> Self {
            let mut input = Vec::new();
            input.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            input.extend_from_slice(payload);
            Self {
                input: std::io::Cursor::new(input),
                output: Vec::new(),
                reads: 0,
                writes: 0,
                interrupt_read: false,
                interrupt_write: false,
                terminal_read: None,
                interrupt_flush: false,
                flushes: 0,
            }
        }
    }

    impl Read for PrefixStream {
        fn read(&mut self, target: &mut [u8]) -> std::io::Result<usize> {
            self.reads += 1;
            if self.reads == 2 {
                if let Some(cause) = self.terminal_read.take() {
                    return Err(cause);
                }
                if self.interrupt_read {
                    return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
                }
            }
            let width = target.len().min(2);
            self.input.read(&mut target[..width])
        }
    }

    impl Write for PrefixStream {
        fn write(&mut self, source: &[u8]) -> std::io::Result<usize> {
            self.writes += 1;
            if self.writes == 2 && self.interrupt_write {
                return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
            }
            let width = source.len().min(2);
            self.output.extend_from_slice(&source[..width]);
            Ok(width)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.flushes += 1;
            if self.flushes == 1 && self.interrupt_flush {
                return Err(std::io::ErrorKind::Interrupted.into());
            }
            Ok(())
        }
    }

    fn original() -> SourceWorkerInstallation {
        SourceWorkerInstallation::holding(
            DeviceHandle(OpaqueHandle {
                raw: 17,
                generation: 19,
            }),
            SourceOperationContext {
                struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
                revision: 1,
                reserved: 0,
                endpoint_id: 23,
                parent_incarnation: 29,
                row_id: 0,
                row_incarnation: 0,
                transport_incarnation: 19,
                operation_nonce: 0,
            },
            19,
        )
    }

    #[test]
    fn installation_request_validation_requires_the_original_installation_context() {
        let original = original();
        let payload = &original.request[4..];
        let mut decoder = Decoder::new(payload);
        assert_eq!(decoder.u32().expect("original opcode"), 72);
        validate_request(Opcode::InstallSourceParent, &mut decoder)
            .expect("the original installation request");
        let mut active_row = original.request;
        active_row[56..64].copy_from_slice(&1_u64.to_le_bytes());
        let mut decoder = Decoder::new(&active_row[8..]);
        assert!(matches!(
            validate_request(Opcode::InstallSourceParent, &mut decoder),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::InstallSourceParent,
            })
        ));
        let mut truncated = Decoder::new(&payload[4..payload.len() - 1]);
        assert!(validate_request(Opcode::InstallSourceParent, &mut truncated).is_err());
    }

    #[test]
    fn installation_flush_interruption_retains_request_prefix_without_rewriting() {
        let payload = [5, 7, 11];
        let mut stream = PrefixStream::holding(&payload);
        stream.interrupt_flush = true;
        let mut original = original();
        original.exchange(&mut stream).expect("flush resumes");
        assert_eq!(stream.output.as_slice(), original.request.as_slice());
        assert_eq!(stream.flushes, 2);
        assert_eq!(original.interrupted_count, 1);
        assert_eq!(
            original
                .first_interrupted
                .as_ref()
                .expect("raw interruption")
                .kind(),
            std::io::ErrorKind::Interrupted
        );
        assert!(original.first_io.is_none());
        assert!(original.flush_entered && original.flush_returned);
    }

    #[test]
    fn installation_retains_actual_flush_panic_before_inert_reentry() {
        struct PanickingFlush(PrefixStream);
        impl Read for PanickingFlush {
            fn read(&mut self, target: &mut [u8]) -> std::io::Result<usize> {
                self.0.read(target)
            }
        }
        impl Write for PanickingFlush {
            fn write(&mut self, source: &[u8]) -> std::io::Result<usize> {
                self.0.write(source)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                self.0.flushes += 1;
                std::panic::panic_any(53_u64)
            }
        }
        let mut stream = PanickingFlush(PrefixStream::holding(&[]));
        let mut original = original();
        assert!(original.exchange(&mut stream).is_err());
        let cause = std::ptr::from_ref(
            original
                .panic
                .as_deref()
                .and_then(|cause| cause.downcast_ref::<u64>())
                .expect("original flush panic"),
        );
        assert_eq!(stream.0.output.as_slice(), original.request.as_slice());
        assert!(original.flush_entered);
        assert!(!original.flush_returned);
        assert_eq!(original.reply_header_read, 0);
        assert!(original.exchange(&mut stream).is_err());
        assert_eq!(stream.0.flushes, 1);
        assert_eq!(stream.0.output.as_slice(), original.request.as_slice());
        assert_eq!(
            cause,
            std::ptr::from_ref(
                original
                    .panic
                    .as_deref()
                    .and_then(|cause| cause.downcast_ref::<u64>())
                    .expect("same original panic")
            )
        );
    }

    #[test]
    fn successful_physical_prefixes_resume_after_interrupted_without_rewriting() {
        let payload = [5, 7, 11, 13, 17, 19];
        let mut stream = PrefixStream::holding(&payload);
        stream.interrupt_read = true;
        stream.interrupt_write = true;
        let mut original = original();
        original
            .exchange(&mut stream)
            .expect("the original exchange completes");
        assert_eq!(stream.output.as_slice(), original.request.as_slice());
        assert_eq!(original.request_written, original.request.len());
        assert_eq!(original.reply_header_read, 4);
        assert_eq!(original.reply_length, Some(payload.len()));
        assert_eq!(&original.reply[..original.reply_read], &payload);
        assert_eq!(original.interrupted_count, 2);
        assert_eq!(
            original
                .first_interrupted
                .as_ref()
                .map(std::io::Error::kind),
            Some(std::io::ErrorKind::Interrupted)
        );
        assert!(original.first_io.is_none());
        assert!(original.first_protocol.is_none());
        assert!(!original.acknowledged);
    }

    #[test]
    fn terminal_read_keeps_the_actual_error_and_initialized_header_before_inert_reentry() {
        let mut stream = PrefixStream::holding(&[31, 37]);
        let cause = std::io::Error::other(OriginalIoMarker);
        let marker = std::ptr::from_ref(
            cause
                .get_ref()
                .and_then(|raw| raw.downcast_ref::<OriginalIoMarker>())
                .expect("the actual original marker"),
        );
        stream.terminal_read = Some(cause);
        let mut original = original();
        assert!(original.exchange(&mut stream).is_err());
        assert_eq!(original.reply_header_read, 2);
        assert_eq!(&original.reply_header[..2], &2_u32.to_le_bytes()[..2]);
        assert_eq!(original.reply_read, 0);
        let retained = original
            .first_io
            .as_ref()
            .expect("the actual read error remains owned");
        assert_eq!(
            marker,
            std::ptr::from_ref(
                retained
                    .get_ref()
                    .and_then(|raw| raw.downcast_ref::<OriginalIoMarker>())
                    .expect("the same original marker")
            )
        );
        let counts = (stream.reads, stream.writes);
        assert!(original.exchange(&mut stream).is_err());
        assert_eq!((stream.reads, stream.writes), counts);
        assert_eq!(original.reply_header_read, 2);
        assert!(original.first_interrupted.is_none());
    }

    #[test]
    fn oversized_reply_stops_after_original_header_before_payload_read() {
        let mut stream = PrefixStream::holding(&[41]);
        stream.input = std::io::Cursor::new(113_u32.to_le_bytes().to_vec());
        let mut original = original();
        assert!(original.exchange(&mut stream).is_err());
        assert_eq!(original.reply_header, 113_u32.to_le_bytes());
        assert_eq!(original.reply_header_read, 4);
        assert_eq!(original.reply_length, Some(113));
        assert_eq!(original.reply_read, 0);
        assert_eq!(stream.reads, 2);
        assert_eq!(original.first_protocol, Some(BridgeDefect::LengthPastFrame));
        assert!(original.first_io.is_none());
    }

    #[test]
    fn original_general_frame_resumes_read_write_and_flush_prefixes_after_interrupted() {
        let payload = [5, 7, 11, 13, 17, 19];
        let mut stream = PrefixStream::holding(&payload);
        stream.interrupt_read = true;
        stream.interrupt_write = true;
        stream.interrupt_flush = true;
        let mut receive = OriginalFrameIo::holding();
        let actual = read_frame(&mut stream, &mut receive).expect("the original frame completes");
        assert_eq!(actual, payload);
        assert_eq!(
            receive.initialized_header(),
            &(payload.len() as u32).to_le_bytes()
        );
        assert_eq!(receive.initialized_payload_bytes(), payload.len());
        assert_eq!(receive.interrupted_count, 1);
        assert!(receive.io_refusal().is_none());
        let mut write = OriginalFrameIo::holding();
        write_frame(&mut stream, &payload, &mut write).expect("the original write completes");
        let mut expected = (payload.len() as u32).to_le_bytes().to_vec();
        expected.extend_from_slice(&payload);
        assert_eq!(stream.output, expected);
        assert_eq!(write.header_observed, 4);
        assert_eq!(write.payload_observed, payload.len());
        assert_eq!(write.interrupted_count, 2);
        assert_eq!(stream.flushes, 2);
        assert!(write.complete);
        assert!(write.io_refusal().is_none());
    }

    #[test]
    fn original_general_frame_keeps_terminal_raw_error_and_header_before_inert_reentry() {
        let mut stream = PrefixStream::holding(&[23, 29]);
        let cause = std::io::Error::other(OriginalIoMarker);
        let marker = std::ptr::from_ref(
            cause
                .get_ref()
                .and_then(|cause| cause.downcast_ref::<OriginalIoMarker>())
                .expect("the original marker"),
        );
        stream.terminal_read = Some(cause);
        let mut receive = OriginalFrameIo::holding();
        assert!(read_frame(&mut stream, &mut receive).is_err());
        assert_eq!(receive.initialized_header(), &2_u32.to_le_bytes()[..2]);
        assert_eq!(receive.initialized_payload_bytes(), 0);
        assert_eq!(
            marker,
            std::ptr::from_ref(
                receive
                    .io_refusal()
                    .expect("the actual raw cause")
                    .get_ref()
                    .and_then(|cause| cause.downcast_ref::<OriginalIoMarker>())
                    .expect("the same marker")
            )
        );
        let reads = stream.reads;
        assert!(read_frame(&mut stream, &mut receive).is_err());
        assert_eq!(stream.reads, reads);
        assert_eq!(receive.initialized_header(), &2_u32.to_le_bytes()[..2]);
    }

    #[test]
    fn original_worker_retains_constructor_refusal_and_never_reenters_factory_or_stream() {
        let mut tables = crate::plugin::fixture::conforming_tables();
        tables.struct_size = 0;
        let mut original = WorkerServeBody::holding(
            WorkerAdapterInput::Construct,
            std::io::Cursor::new(vec![1, 2, 3]),
            31,
        );
        original.construct(|| InProcessAdapter::new(tables, 31));
        let cause = std::ptr::from_ref(
            original
                .constructor_refusal()
                .expect("actual table admission refused"),
        );
        let calls = std::cell::Cell::new(0);
        original.construct(|| {
            calls.set(calls.get() + 1);
            InProcessAdapter::new(crate::plugin::fixture::conforming_tables(), 31)
        });
        let exit = serve(std::pin::Pin::new(&mut original));
        assert!(matches!(exit, WorkerExit::Quarantined { .. }));
        assert_eq!(
            cause,
            std::ptr::from_ref(exit.original().constructor_refusal().expect("same refusal"))
        );
        assert!(exit.original().adapter().is_none());
        assert_eq!(exit.original().stream().position(), 0);
        let exit = serve(std::pin::Pin::new(&mut original));
        assert!(matches!(exit, WorkerExit::Quarantined { .. }));
        assert_eq!(
            cause,
            std::ptr::from_ref(exit.original().constructor_refusal().expect("same refusal"))
        );
        assert_eq!(exit.original().stream().position(), 0);
        assert_eq!(calls.get(), 0);
    }

    #[test]
    fn original_worker_never_constructs_after_premature_serve() {
        let mut original: WorkerServeBody<InProcessAdapter, _> = WorkerServeBody::holding(
            WorkerAdapterInput::Construct,
            std::io::Cursor::new(vec![1, 2, 3]),
            31,
        );
        let exit = serve(std::pin::Pin::new(&mut original));
        assert!(matches!(exit, WorkerExit::Quarantined { .. }));
        let disposition = exit.original().disposition();
        let cause = std::ptr::from_ref(
            exit.original()
                .dispatch_refusal()
                .expect("terminal refusal"),
        );
        let progress = exit.original().receive_progress();
        assert_eq!(progress.initialized_header_bytes, 0);
        assert_eq!(progress.initialized_payload_bytes, 0);
        let calls = std::cell::Cell::new(0);
        original.construct(|| {
            calls.set(calls.get() + 1);
            InProcessAdapter::new(crate::plugin::fixture::conforming_tables(), 31)
        });
        assert_eq!(calls.get(), 0);
        assert!(original.adapter().is_none());
        assert_eq!(original.disposition(), disposition);
        assert_eq!(original.receive_progress(), progress);
        assert_eq!(original.stream().position(), 0);
        assert_eq!(
            std::ptr::from_ref(original.dispatch_refusal().expect("same refusal")),
            cause
        );
        let exit = serve(std::pin::Pin::new(&mut original));
        assert!(matches!(exit, WorkerExit::Quarantined { .. }));
        assert_eq!(exit.original().receive_progress(), progress);
        assert_eq!(exit.original().stream().position(), 0);
        assert_eq!(calls.get(), 0);
    }

    #[test]
    fn original_worker_retains_actual_constructor_panic_without_manufacturing_an_adapter() {
        let mut original: WorkerServeBody<InProcessAdapter, _> = WorkerServeBody::holding(
            WorkerAdapterInput::Construct,
            std::io::Cursor::new(vec![1, 2, 3]),
            37,
        );
        original.construct(|| std::panic::panic_any(41_u64));
        let payload = std::ptr::from_ref(
            original
                .panic()
                .and_then(|cause| cause.downcast_ref::<u64>())
                .expect("the actual constructor panic"),
        );
        let calls = std::cell::Cell::new(0);
        original.construct(|| {
            calls.set(calls.get() + 1);
            InProcessAdapter::new(crate::plugin::fixture::conforming_tables(), 37)
        });
        let exit = serve(std::pin::Pin::new(&mut original));
        assert!(matches!(exit, WorkerExit::Quarantined { .. }));
        assert!(exit.original().adapter().is_none());
        assert!(exit.original().constructor_refusal().is_none());
        assert_eq!(
            payload,
            std::ptr::from_ref(
                exit.original()
                    .panic()
                    .and_then(|cause| cause.downcast_ref::<u64>())
                    .expect("the same raw payload")
            )
        );
        assert_eq!(exit.original().stream().position(), 0);
        assert_eq!(calls.get(), 0);
    }

    #[test]
    fn original_reply_backing_survives_capacity_refusal_and_encoder_panic() {
        let mut reply = Vec::with_capacity(4);
        let backing = reply.as_ptr();
        let capacity = reply.capacity();
        assert!(matches!(
            encode_reply_into(&mut reply, &47_u64),
            Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame
            })
        ));
        assert_eq!(reply.as_ptr(), backing);
        assert_eq!(reply.capacity(), capacity);
        assert_eq!(reply.as_slice(), REPLY_OK.to_le_bytes());
        struct PanicValue;
        impl Wire for PanicValue {
            fn encode(&self, _encoder: &mut Encoder) {
                std::panic::panic_any(53_u64);
            }
            fn decode(_decoder: &mut Decoder<'_>) -> PluginResult<Self> {
                unreachable!("encoding-only value");
            }
        }
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            encode_reply_into(&mut reply, &PanicValue)
        }));
        assert_eq!(
            outcome
                .expect_err("the actual encoder panic")
                .downcast_ref::<u64>(),
            Some(&53)
        );
        assert_eq!(reply.as_ptr(), backing);
        assert_eq!(reply.capacity(), capacity);
        assert_eq!(reply.as_slice(), REPLY_OK.to_le_bytes());
    }
}

impl<A: WorkerTransport, S: Read + Write> WorkerServeBody<A, S> {
    #[expect(
        dead_code,
        reason = "ADR-0035 worker source forwarding (TF-P02-068): the host-side duplex service and the worker-side registration producer are not built, so nothing enters this path yet"
    )]
    fn with_source_callback<R>(
        &mut self,
        registration: &crate::plugin::source_parent_gate::SourceParentRegistrationLease,
        operation: &SourceOperationContext,
        sequence: u64,
        native: impl FnOnce(&mut A) -> R,
    ) -> Result<R, crate::plugin::source_parent_gate::SourceGateRefusal> {
        use crate::plugin::source_parent_gate::{
            SourceGateRefusal, SourceOriginBorrow, SourceThreadObservation,
        };
        registration.check_issuance()?;
        if self.serve_phase != WorkerEntryPhase::Entered || self.disposition.is_some() {
            return Err(SourceGateRefusal::StaleLoan);
        }
        if self.source_duplex.is_none() {
            self.source_duplex = Some(OriginalSourceDuplex::holding(*operation, sequence));
        }
        let original = self
            .source_duplex
            .as_mut()
            .ok_or(SourceGateRefusal::NoActiveLoan)?;
        if original.operation != *operation || original.next_sequence != sequence {
            registration.fence();
            return Err(SourceGateRefusal::StaleLoan);
        }
        let adapter = self
            .adapter
            .as_mut()
            .ok_or(SourceGateRefusal::NoActiveLoan)?;
        let actor = OriginalWorkerSourceActor {
            registration,
            operation: *operation,
            transport: std::cell::RefCell::new((&mut self.stream, original)),
        };
        let origin = SourceOriginBorrow::holding(registration, &actor, &self.source_callback);
        let mut observation = SourceThreadObservation::prepare();
        registration.borrow_callback_origin(&origin, &mut observation, || native(adapter))
    }
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "ADR-0035 worker source forwarding (TF-P02-068): the host-side duplex service and the worker-side registration producer are not built, so nothing enters this path yet"
    )
)]
struct OriginalSourceDuplex {
    operation: SourceOperationContext,
    next_sequence: u64,
    request: [u8; 128],
    reply: [u8; 112],
    written: usize,
    read: usize,
    last_write: Option<usize>,
    last_read: Option<usize>,
    flush_entered: bool,
    flush_returned: bool,
    first_interrupted: Option<std::io::Error>,
    interrupted_count: usize,
    first_io: Option<std::io::Error>,
    first_protocol: Option<PluginRefusal>,
    counter_overflow: bool,
    panic: Option<Box<dyn std::any::Any + Send>>,
    returned: Option<crate::plugin::status::Status>,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "ADR-0035 worker source forwarding (TF-P02-068): the host-side duplex service and the worker-side registration producer are not built, so nothing enters this path yet"
    )
)]
impl OriginalSourceDuplex {
    fn holding(operation: SourceOperationContext, next_sequence: u64) -> Self {
        Self {
            operation,
            next_sequence,
            request: [0; 128],
            reply: [0; 112],
            written: 0,
            read: 0,
            last_write: None,
            last_read: None,
            flush_entered: false,
            flush_returned: false,
            first_interrupted: None,
            interrupted_count: 0,
            first_io: None,
            first_protocol: None,
            counter_overflow: false,
            panic: None,
            returned: None,
        }
    }

    fn terminal(&self) -> bool {
        self.first_io.is_some()
            || self.first_protocol.is_some()
            || self.counter_overflow
            || self.panic.is_some()
    }

    fn interrupted(&mut self, cause: std::io::Error) -> bool {
        if self.first_interrupted.is_none() {
            self.first_interrupted = Some(cause);
        }
        match self.interrupted_count.checked_add(1) {
            Some(count) => {
                self.interrupted_count = count;
                true
            }
            None => {
                self.counter_overflow = true;
                false
            }
        }
    }

    fn exchange<S: Read + Write>(
        &mut self,
        stream: &mut S,
        request: &crate::plugin::repr::SourceParentRequest,
        reply: &mut crate::plugin::repr::SourceParentReply,
    ) -> crate::plugin::status::Status {
        use crate::plugin::status::Status;
        if self.terminal() {
            return Status::INVALID;
        }
        let function = GroupFunction::InstallSourceParent;
        if let Err(cause) = request.admit_fields(function) {
            self.first_protocol = Some(cause);
            return Status::INVALID;
        }
        if request.operation != self.operation || request.sequence != self.next_sequence {
            self.first_protocol = Some(PluginRefusal::MalformedBuffer { function });
            return Status::INVALID;
        }
        let Some(next) = self.next_sequence.checked_add(1) else {
            self.counter_overflow = true;
            return Status::INVALID;
        };
        self.request[0..8].copy_from_slice(&request.struct_size.to_le_bytes());
        self.request[8..12].copy_from_slice(&request.revision.to_le_bytes());
        self.request[12..16].copy_from_slice(&request.kind.to_le_bytes());
        self.request[16..24].copy_from_slice(&request.operation.struct_size.to_le_bytes());
        self.request[24..28].copy_from_slice(&request.operation.revision.to_le_bytes());
        self.request[28..32].copy_from_slice(&request.operation.reserved.to_le_bytes());
        for (slot, value) in self.request[32..].as_chunks_mut::<8>().0.iter_mut().zip([
            request.operation.endpoint_id,
            request.operation.parent_incarnation,
            request.operation.row_id,
            request.operation.row_incarnation,
            request.operation.transport_incarnation,
            request.operation.operation_nonce,
            request.sequence,
            request.site,
            request.allocation_nonce,
            request.owner_observation,
            request.native_plan,
            request.receipt,
        ]) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
        self.written = 0;
        self.read = 0;
        self.last_write = None;
        self.last_read = None;
        self.flush_entered = false;
        self.flush_returned = false;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.exchange_entered(stream)
        }));
        match outcome {
            Ok(false) => return Status::INVALID,
            Err(payload) => {
                self.panic = Some(payload);
                return Status::PANIC;
            }
            Ok(true) => {}
        }
        let mut decoder = Decoder::new(&self.reply);
        let decoded = (|| {
            let actual = crate::plugin::repr::SourceParentReply {
                struct_size: decoder.u64()?,
                revision: decoder.u32()?,
                status: decoder.u32()?,
                operation: SourceOperationContext::decode(&mut decoder)?,
                sequence: decoder.u64()?,
                phase: decoder.u32()?,
                outcome: decoder.u32()?,
                receipt: decoder.u64()?,
                reserved: decoder.u64()?,
            };
            decoder.expect_end()?;
            Ok::<_, PluginRefusal>(actual)
        })();
        let actual = match decoded {
            Ok(actual) => actual,
            Err(cause) => {
                self.first_protocol = Some(cause);
                return Status::INVALID;
            }
        };
        *reply = actual;
        let status = Status(actual.status);
        self.returned = Some(status);
        if let Err(cause) = actual.admit_for(request, status, function) {
            self.first_protocol = Some(cause);
            return Status::INVALID;
        }
        if !status.is_ok() {
            self.first_protocol = Some(PluginRefusal::PluginRefused { function, status });
            return status;
        }
        self.next_sequence = next;
        status
    }

    fn exchange_entered<S: Read + Write>(&mut self, stream: &mut S) -> bool {
        while self.written < self.request.len() {
            let Some(pending) = self.request.get(self.written..) else {
                self.first_protocol = Some(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::Closed,
                });
                return false;
            };
            match stream.write(pending) {
                Ok(count) => {
                    self.last_write = Some(count);
                    if count == 0 {
                        self.first_protocol = Some(PluginRefusal::BridgeProtocol {
                            defect: BridgeDefect::Closed,
                        });
                        return false;
                    }
                    if count > self.request.len() - self.written {
                        self.first_protocol = Some(PluginRefusal::BridgeProtocol {
                            defect: BridgeDefect::LengthPastFrame,
                        });
                        return false;
                    }
                    self.written += count;
                }
                Err(cause) if cause.kind() == std::io::ErrorKind::Interrupted => {
                    if !self.interrupted(cause) {
                        return false;
                    }
                }
                Err(cause) => {
                    self.first_io = Some(cause);
                    return false;
                }
            }
        }
        self.flush_entered = true;
        loop {
            match stream.flush() {
                Ok(()) => {
                    self.flush_returned = true;
                    break;
                }
                Err(cause) if cause.kind() == std::io::ErrorKind::Interrupted => {
                    if !self.interrupted(cause) {
                        return false;
                    }
                }
                Err(cause) => {
                    self.first_io = Some(cause);
                    return false;
                }
            }
        }
        while self.read < self.reply.len() {
            let Some(pending) = self.reply.get_mut(self.read..) else {
                self.first_protocol = Some(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::ShortFrame,
                });
                return false;
            };
            match stream.read(pending) {
                Ok(count) => {
                    self.last_read = Some(count);
                    if count == 0 {
                        self.first_protocol = Some(PluginRefusal::BridgeProtocol {
                            defect: BridgeDefect::ShortFrame,
                        });
                        return false;
                    }
                    if count > self.reply.len() - self.read {
                        self.first_protocol = Some(PluginRefusal::BridgeProtocol {
                            defect: BridgeDefect::LengthPastFrame,
                        });
                        return false;
                    }
                    self.read += count;
                }
                Err(cause) if cause.kind() == std::io::ErrorKind::Interrupted => {
                    if !self.interrupted(cause) {
                        return false;
                    }
                }
                Err(cause) => {
                    self.first_io = Some(cause);
                    return false;
                }
            }
        }
        true
    }
}

#[expect(
    dead_code,
    reason = "ADR-0035 worker source forwarding (TF-P02-068): the host-side duplex service and the worker-side registration producer are not built, so nothing enters this path yet"
)]
struct OriginalWorkerSourceActor<'a, S> {
    registration: &'a crate::plugin::source_parent_gate::SourceParentRegistrationLease,
    operation: SourceOperationContext,
    transport: std::cell::RefCell<(&'a mut S, &'a mut OriginalSourceDuplex)>,
}

impl<S: Read + Write> crate::plugin::source_parent_gate::OriginalSourceOperationActor
    for OriginalWorkerSourceActor<'_, S>
{
    fn context(&self) -> &SourceOperationContext {
        &self.operation
    }

    fn validate_original(
        &self,
    ) -> Result<(), crate::plugin::source_parent_gate::SourceGateRefusal> {
        use crate::plugin::source_parent_gate::SourceGateRefusal;
        self.registration.check_issuance()?;
        let original = self
            .transport
            .try_borrow()
            .map_err(|_| SourceGateRefusal::Reentrant)?;
        if original.1.operation != self.operation || original.1.terminal() {
            return Err(SourceGateRefusal::RetainingFirstCause);
        }
        Ok(())
    }

    fn transact(
        &self,
        request: &crate::plugin::repr::SourceParentRequest,
        reply: &mut crate::plugin::repr::SourceParentReply,
    ) -> crate::plugin::status::Status {
        let Ok(mut original) = self.transport.try_borrow_mut() else {
            self.registration.fence();
            return crate::plugin::status::Status::BUSY;
        };
        let (stream, body) = &mut *original;
        let status = body.exchange(*stream, request, reply);
        if body.terminal() {
            self.registration.fence();
        }
        status
    }
}

#[cfg(test)]
mod source_duplex_tests {
    use super::*;
    use crate::plugin::repr::{SourceParentReply, SourceParentRequest};
    use crate::plugin::status::Status;

    struct PartialTransport {
        input: std::io::Cursor<Vec<u8>>,
        output: Vec<u8>,
        read_entries: usize,
        fail_after_prefix: bool,
    }

    impl Read for PartialTransport {
        fn read(&mut self, destination: &mut [u8]) -> std::io::Result<usize> {
            self.read_entries += 1;
            if self.read_entries == 1 {
                return self.input.read(&mut destination[..2]);
            }
            if self.read_entries == 2 {
                return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
            }
            if self.fail_after_prefix {
                return Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied));
            }
            self.input.read(destination)
        }
    }

    impl Write for PartialTransport {
        fn write(&mut self, source: &[u8]) -> std::io::Result<usize> {
            let count = source.len().min(3);
            self.output.extend_from_slice(&source[..count]);
            Ok(count)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn values() -> (SourceParentRequest, SourceParentReply, Vec<u8>) {
        let operation = SourceOperationContext {
            struct_size: 64,
            revision: 1,
            reserved: 0,
            endpoint_id: 23,
            parent_incarnation: 29,
            row_id: 1,
            row_incarnation: 3,
            transport_incarnation: 31,
            operation_nonce: 5,
        };
        let request = SourceParentRequest {
            struct_size: 128,
            revision: 1,
            kind: 2,
            operation,
            sequence: 7,
            site: 11,
            allocation_nonce: 0,
            owner_observation: 0,
            native_plan: 0,
            receipt: 0,
        };
        let reply = SourceParentReply {
            struct_size: 112,
            revision: 1,
            status: Status::OK.0,
            operation,
            sequence: 7,
            phase: 1,
            outcome: 4,
            receipt: 47,
            reserved: 0,
        };
        let mut wire = Encoder::new();
        wire.u64(reply.struct_size);
        wire.u32(reply.revision);
        wire.u32(reply.status);
        reply.operation.encode(&mut wire);
        wire.u64(reply.sequence);
        wire.u32(reply.phase);
        wire.u32(reply.outcome);
        wire.u64(reply.receipt);
        wire.u64(reply.reserved);
        (request, reply, wire.bytes)
    }

    #[test]
    fn fixed_source_duplex_preserves_real_prefix_across_interrupted_read() {
        let (request, expected, wire) = values();
        assert_eq!(wire.len(), 112);
        let mut stream = PartialTransport {
            input: std::io::Cursor::new(wire.clone()),
            output: Vec::new(),
            read_entries: 0,
            fail_after_prefix: false,
        };
        let mut original = OriginalSourceDuplex::holding(request.operation, request.sequence);
        let mut reply = expected;
        reply.receipt = 0;
        assert_eq!(
            original.exchange(&mut stream, &request, &mut reply),
            Status::OK
        );
        assert_eq!(reply, expected);
        assert_eq!(original.reply.as_slice(), wire);
        assert_eq!(original.written, 128);
        assert_eq!(original.read, 112);
        assert_eq!(stream.output, original.request);
        assert_eq!(stream.read_entries, 3);
        assert_eq!(original.interrupted_count, 1);
        assert_eq!(
            original.first_interrupted.as_ref().unwrap().kind(),
            std::io::ErrorKind::Interrupted
        );
        assert!(original.first_io.is_none());
        assert!(original.first_protocol.is_none());
        assert!(original.flush_entered && original.flush_returned);
        assert_eq!(original.returned, Some(Status::OK));
        assert_eq!(original.next_sequence, 8);
        let written = stream.output.len();
        assert_eq!(
            original.exchange(&mut stream, &request, &mut reply),
            Status::INVALID
        );
        assert_eq!(stream.output.len(), written);
        assert_eq!(stream.read_entries, 3);
    }

    #[test]
    fn fixed_source_duplex_retains_io_failure_after_actual_prefix_and_fences_retry() {
        let (request, expected, wire) = values();
        let mut stream = PartialTransport {
            input: std::io::Cursor::new(wire.clone()),
            output: Vec::new(),
            read_entries: 0,
            fail_after_prefix: true,
        };
        let mut original = OriginalSourceDuplex::holding(request.operation, request.sequence);
        let mut reply = expected;
        reply.receipt = 0;
        let untouched = reply;
        assert_eq!(
            original.exchange(&mut stream, &request, &mut reply),
            Status::INVALID
        );
        assert_eq!(reply, untouched);
        assert_eq!(original.read, 2);
        assert_eq!(&original.reply[..2], &wire[..2]);
        assert_eq!(original.next_sequence, 7);
        assert_eq!(original.interrupted_count, 1);
        assert_eq!(
            original.first_io.as_ref().unwrap().kind(),
            std::io::ErrorKind::PermissionDenied
        );
        let raw = std::ptr::from_ref(original.first_io.as_ref().unwrap());
        let written = stream.output.len();
        assert_eq!(
            original.exchange(&mut stream, &request, &mut reply),
            Status::INVALID
        );
        assert!(std::ptr::eq(raw, original.first_io.as_ref().unwrap()));
        assert_eq!(stream.output.len(), written);
        assert_eq!(stream.read_entries, 3);
        assert_eq!(&original.reply[..2], &wire[..2]);
    }
}

#[cfg(test)]
mod run_graph_bound_tests {
    use super::*;
    use crate::plugin::fixture;
    use crate::plugin::graph::{GRAPH_DTYPE_F32, TensorStorage};
    use crate::plugin::hosting::InProcessAdapter;
    use crate::plugin::repr::SecurityEnvelope;

    fn seat() -> SeatContextRepr {
        SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: SecurityEnvelope {
                security_context: 11,
                tenant: 23,
            },
            device_incarnation: 1,
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            reserved: 0,
        }
    }

    fn message(input_bytes: usize, capacity: u64) -> RunGraphRequestMessage {
        RunGraphRequestMessage {
            requests: vec![RunGraphRequestWire {
                inputs: vec![RunGraphInputWire {
                    port: 0,
                    dtype: GRAPH_DTYPE_F32,
                    rank: 1,
                    shape: [input_bytes as u64 / 4, 0, 0, 0, 0, 0, 0, 0],
                    bytes: TensorStorage::zeroed(input_bytes, GroupFunction::RunGraph)
                        .expect("storage"),
                }],
                outputs: vec![(0, GRAPH_DTYPE_F32, capacity), (1, GRAPH_DTYPE_F32, 4)],
            }],
        }
    }

    fn dispatched(message: &RunGraphRequestMessage) -> PluginResult<()> {
        let mut adapter =
            InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted");
        let mut encoder = Encoder::new();
        seat().encode(&mut encoder);
        message.encode(&mut encoder);
        let frame = encoder.finish().expect("the request encodes");
        let mut decoder = Decoder::new(&frame);
        let mut reply = Vec::new();
        let mut begins: [Option<OriginalWorkerModelBegin>; MAX_HOST_MODEL_RECORDS] =
            std::array::from_fn(|_| None);
        let mut installations: [Option<OriginalWorkerInstallation>; MAX_HOST_MODEL_RECORDS] =
            std::array::from_fn(|_| None);
        let answer = dispatch(
            &mut adapter,
            Opcode::RunGraph,
            &mut decoder,
            &mut reply,
            &mut begins,
            None,
            &mut installations,
        );
        assert!(
            answer.is_ok() || reply.is_empty(),
            "a refused run answered something"
        );
        answer
    }

    /// **The worker refuses a run whose reply cannot cross a frame before it reserves an output or
    /// reaches the adapter** (ADR-0012, ADR-0045). The refusal is the frame-length defect; one
    /// byte less and the same request reaches the adapter, which refuses the seat nobody holds —
    /// a different answer, which is what this witness tells apart.
    ///
    /// Mutation: deleting the worker's bound check answers `MalformedBuffer` and fails here.
    #[test]
    fn the_worker_refuses_a_run_graph_reply_past_the_frame_before_the_adapter() {
        let _lock = fixture::behaviour_lock();
        fixture::configure(fixture::Behaviour::conforming());
        let widest = (MAX_FRAME_PAYLOAD
            - RUN_GRAPH_REPLY_PREFIX
            - RUN_GRAPH_REPLY_PER_REQUEST
            - 2 * RUN_GRAPH_REPLY_PER_OUTPUT
            - 4) as u64;
        assert_eq!(
            dispatched(&message(4, widest + 1)),
            Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            })
        );
        assert_eq!(
            dispatched(&message(4, widest)),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::RunGraph
            })
        );
    }

    /// **The request bound is the codec's own length**: a `RunGraph` frame encodes to exactly the
    /// length the named constants give, so the bound the host checks is the frame the worker
    /// reads (ADR-0045, the codec-equality rule `encode_reply_fits` set for group 20).
    #[test]
    fn the_run_graph_frames_are_as_long_as_the_bound_says() {
        let message = message(4096, 1 << 20);
        let mut encoder = Encoder::with_opcode(Opcode::RunGraph);
        seat().encode(&mut encoder);
        message.encode(&mut encoder);
        let frame = encoder.finish().expect("the request encodes");
        assert_eq!(
            frame.len(),
            RUN_GRAPH_REQUEST_PREFIX
                + RUN_GRAPH_REQUEST_PER_REQUEST
                + RUN_GRAPH_REQUEST_PER_INPUT
                + 4096
                + 2 * RUN_GRAPH_REQUEST_PER_OUTPUT
        );
        // A reply at full capacity: every output wrote all it was lent.
        let reply = RunGraphReplyMessage {
            answered: 1,
            requests: vec![vec![
                RunGraphOutputWire {
                    rank: 1,
                    shape: [1 << 18, 0, 0, 0, 0, 0, 0, 0],
                    written: 1 << 20,
                    bytes: vec![0; 1 << 20],
                },
                RunGraphOutputWire {
                    rank: 1,
                    shape: [1, 0, 0, 0, 0, 0, 0, 0],
                    written: 4,
                    bytes: vec![0; 4],
                },
            ]],
        };
        // The worker's reply buffer is one frame, reserved once.
        let mut buffer = Vec::with_capacity(MAX_FRAME_PAYLOAD);
        encode_reply_into(&mut buffer, &reply).expect("the reply encodes");
        assert_eq!(
            buffer.len(),
            RUN_GRAPH_REPLY_PREFIX
                + RUN_GRAPH_REPLY_PER_REQUEST
                + 2 * RUN_GRAPH_REPLY_PER_OUTPUT
                + (1 << 20)
                + 4
        );
        assert!(run_graph_reply_fits(&message.sizes()));
    }

    /// The context words a load frame carries, all zero but their sizes.
    fn load_context() -> ModelLoadContextRepr {
        ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: SecurityEnvelope {
                security_context: 11,
                tenant: 23,
            },
            device_incarnation: 1,
            source_operation: SourceOperationContext {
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
        }
    }

    /// **A staged request whose reservation fails keeps the allocator's cause, for that call
    /// alone** (S4d E2 review; round 3, F3): the encoder reports its own defect,
    /// `RequestReservation`, not a frame defect, and holds the raw cause; the client returns the
    /// same refusal before a byte is written and keeps the raw `TryReserveError` for its caller,
    /// until its next call, which clears it first.
    ///
    /// **Mutation.** Report the failed reservation as `LengthPastFrame`, drop its cause in
    /// `call_framed`, or keep it past the next call: the refusal or the retained cause below
    /// changes.
    #[test]
    fn a_failed_request_reservation_keeps_the_allocator_cause() {
        FAIL_BRIDGE_ALLOCATION.with(|state| state.set(Some(0)));
        let mut injected = Encoder::exact(Opcode::RunGraph, Some(64));
        assert!(matches!(
            injected.take_reservation(),
            Some(BridgeReservationCause::Injected)
        ));
        assert_eq!(
            injected.finish(),
            Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::RequestReservation
            })
        );
        // A real allocator refusal, carried through the client.
        let raw = Vec::<u8>::new()
            .try_reserve_exact(usize::MAX)
            .expect_err("no allocator grants usize::MAX bytes");
        let mut encoder = Encoder::exact(Opcode::RunGraph, Some(64));
        encoder.error = Some(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::RequestReservation,
        });
        encoder.reservation = Some(BridgeReservationCause::Allocation(raw.clone()));
        let mut client = BridgeClient::new(std::io::Cursor::new(Vec::new()), 1);
        assert!(!client.request_reservation_failed());
        let refused: PluginResult<()> =
            client.call_staged(Opcode::RunGraph, encoder, 64, |_| Ok(()));
        assert_eq!(
            refused,
            Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::RequestReservation
            })
        );
        assert!(client.request_reservation_failed());
        assert_eq!(client.request_allocation_refusal(), Some(&raw));
        assert!(client.stream.get_ref().is_empty(), "nothing was written");
        // The next call, refused for another reason, no longer reports the earlier cause.
        let refused: PluginResult<()> = client.call_staged(
            Opcode::RunGraph,
            Encoder::exact(Opcode::RunGraph, None),
            64,
            |_| Ok(()),
        );
        assert_eq!(
            refused,
            Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame
            })
        );
        assert!(!client.request_reservation_failed());
        assert_eq!(client.request_allocation_refusal(), None);
    }

    /// **A staged run request is the owned message's bytes, at exactly its computed length**
    /// (S4d E2): the client encodes from the caller's borrowed requests into one buffer reserved
    /// at [`run_graph_request_bytes`], the wire is unchanged byte for byte, and a length one byte
    /// short or long is refused at `finish` before anything is sent.
    ///
    /// Mutation: `run_graph_request_bytes` one byte off, or the exact encoder growing instead of
    /// refusing, fails here.
    #[test]
    fn a_staged_run_request_is_the_messages_bytes_at_exactly_its_length() {
        use crate::plugin::graph::{GraphOutput, GraphRequest, GraphTensor, run_graph_sizes};
        let message = message(4096, 1 << 20);
        let mut owned = Encoder::with_opcode(Opcode::RunGraph);
        seat().encode(&mut owned);
        message.encode(&mut owned);
        let owned = owned.finish().expect("the owned request encodes");
        let input = &message.requests[0].inputs[0];
        let tensors = [GraphTensor {
            port: input.port,
            dtype: input.dtype,
            rank: input.rank,
            shape: input.shape,
            bytes: input.bytes.as_bytes(),
        }];
        let mut wide = vec![0_u8; 1 << 20];
        let mut narrow = vec![0_u8; 4];
        let mut outputs = [
            GraphOutput {
                port: 0,
                dtype: GRAPH_DTYPE_F32,
                bytes: &mut wide,
                rank: 0,
                shape: [0; 8],
                written: 0,
            },
            GraphOutput {
                port: 1,
                dtype: GRAPH_DTYPE_F32,
                bytes: &mut narrow,
                rank: 0,
                shape: [0; 8],
                written: 0,
            },
        ];
        let requests = [GraphRequest {
            inputs: &tensors,
            outputs: &mut outputs,
        }];
        let length = run_graph_request_bytes(&run_graph_sizes(&requests)).expect("no overflow");
        let staged = |length: Option<u64>| {
            let mut encoder = Encoder::exact(Opcode::RunGraph, length);
            seat().encode(&mut encoder);
            encode_run_graph_requests(&mut encoder, &requests);
            encoder.finish()
        };
        let frame = staged(Some(length)).expect("the exact request encodes");
        assert_eq!(frame, owned, "the wire is the owned message's");
        assert_eq!(frame.len() as u64, length);
        assert_eq!(frame.capacity(), frame.len(), "reserved once, exactly");
        let past = Err(PluginRefusal::BridgeProtocol {
            defect: BridgeDefect::LengthPastFrame,
        });
        assert_eq!(staged(Some(length - 1)), past, "one byte short");
        assert_eq!(staged(Some(length + 1)), past, "one byte long");
        assert_eq!(staged(None), past, "an overflowing length");
        assert_eq!(
            staged(Some(MAX_FRAME_PAYLOAD as u64 + 1)),
            past,
            "past the frame, refused before any reservation"
        );
    }

    /// **The load frames are as long as their staging says** (S4d E2): `BeginGraphLoad` with its
    /// ports and artifact, and `WriteModelChunk` with its chunk, each encoded the way the client
    /// encodes it, come out at [`begin_graph_load_request_bytes`] and
    /// [`write_model_chunk_request_bytes`]; [`graph_load_host_staging`] is the larger.
    #[test]
    fn the_graph_load_frames_are_as_long_as_their_staging_says() {
        let (inputs, outputs) = fixture::canonical_fixture_graph_ports();
        let load = fixture::canonical_fixture_graph_load(&inputs, &outputs, 2, 4);
        let artifact = fixture::canonical_fixture_manifest();
        let hash = fixture::canonical_fixture_hash(&artifact);
        let ports = (inputs.len() + outputs.len()) as u64;
        let mut begin = Encoder::with_opcode(Opcode::BeginGraphLoad);
        DeviceHandle::NULL.encode(&mut begin);
        load_context().encode(&mut begin);
        hash.encode(&mut begin);
        begin.slice_u8(&artifact);
        GraphLoadMessage::of(&load).encode(&mut begin);
        let begin = begin.finish().expect("the begin frame encodes");
        assert_eq!(
            Some(begin.len() as u64),
            begin_graph_load_request_bytes(artifact.len() as u64, ports)
        );
        let chunk = vec![0_u8; 3 * 4096];
        let mut write = Encoder::with_opcode(Opcode::WriteModelChunk);
        ModelLoadHandle::NULL.encode(&mut write);
        load_context().encode(&mut write);
        write.u32(0);
        write.u64(0);
        write.slice_u8(&chunk);
        hash.encode(&mut write);
        let write = write.finish().expect("the write frame encodes");
        assert_eq!(
            Some(write.len() as u64),
            write_model_chunk_request_bytes(chunk.len() as u64)
        );
        assert_eq!(
            graph_load_host_staging(artifact.len() as u64, ports, chunk.len() as u64),
            Some(begin.len().max(write.len()) as u64)
        );
        // A load answer, or any refusal, fits the staged reply bound.
        let mut reply = Vec::with_capacity(MAX_FRAME_PAYLOAD);
        let answer = GraphLoadAnswerRepr {
            struct_size: std::mem::size_of::<GraphLoadAnswerRepr>(),
            load: ModelLoadHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            arena_bytes_per_seat: 4096,
            reserved: 0,
        };
        encode_reply_into(&mut reply, &answer).expect("the answer encodes");
        assert_eq!(reply.len(), GRAPH_LOAD_REPLY_BYTES);
        encode_refusal_into(
            &mut reply,
            &PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginGraphLoad,
            },
            false,
        )
        .expect("the refusal encodes");
        assert!(reply.len() <= GRAPH_LOAD_REPLY_BYTES);
    }

    /// **A run's host staging through a worker is the larger frame plus the client's
    /// bookkeeping** (S4d E2), and nothing in process.
    #[test]
    fn a_run_stages_the_larger_frame_and_its_bookkeeping() {
        use crate::plugin::graph::{RunGraphSizes, run_graph_host_staging};
        use crate::plugin::hosting::HostingMode;
        let sizes = [RunGraphSizes {
            inputs: vec![4096, 8],
            capacities: vec![1 << 20, 4, 12],
        }];
        let request = (RUN_GRAPH_REQUEST_PREFIX
            + RUN_GRAPH_REQUEST_PER_REQUEST
            + 2 * RUN_GRAPH_REQUEST_PER_INPUT
            + 4096
            + 8
            + 3 * RUN_GRAPH_REQUEST_PER_OUTPUT) as u64;
        let reply = (RUN_GRAPH_REPLY_PREFIX
            + RUN_GRAPH_REPLY_PER_REQUEST
            + 3 * RUN_GRAPH_REPLY_PER_OUTPUT
            + (1 << 20)
            + 4
            + 12) as u64;
        assert_eq!(run_graph_request_bytes(&sizes), Some(request));
        assert_eq!(run_graph_reply_bytes(&sizes), Some(reply));
        assert_eq!(RUN_GRAPH_HOST_PER_REQUEST, 24 + 24 + 16);
        assert_eq!(RUN_GRAPH_HOST_PER_OUTPUT, 80 + 8 + 8);
        assert_eq!(
            run_graph_host_staging(HostingMode::WorkerProcess, &sizes),
            Some(reply + RUN_GRAPH_HOST_PER_REQUEST + 3 * RUN_GRAPH_HOST_PER_OUTPUT)
        );
        assert_eq!(
            run_graph_host_staging(HostingMode::InProcess, &sizes),
            Some(0)
        );
        // The adapter's own bookkeeping (S4d E2 review), from the type sizes: a 192 B port row,
        // a 48 B `RunGraphSizes`, a 24 B range, a 40 B request descriptor, 104 B input and 112 B
        // output descriptors, an 80 B answer. Both modes: the record clone (5 ports), five ranges,
        // the sizes and their five entries. In process also four 24 B vector headers, the request
        // descriptor and a 16 B input list per request, an input descriptor per input, and an
        // output descriptor, a capacity and an answer per output.
        use crate::plugin::graph::run_graph_host_bookkeeping;
        let common = 5 * 192 + 5 * 24 + (48 + 5 * 8);
        assert_eq!(
            run_graph_host_bookkeeping(HostingMode::WorkerProcess, 2, 3, &sizes),
            Some(common)
        );
        assert_eq!(
            run_graph_host_bookkeeping(HostingMode::InProcess, 2, 3, &sizes),
            Some(common + (4 * 24 + 40 + 16) + 2 * 104 + 3 * (112 + 8 + 80))
        );
        assert_eq!(
            run_graph_host_bookkeeping(HostingMode::WorkerProcess, usize::MAX / 2, 3, &sizes),
            None
        );
        let overflow = [RunGraphSizes {
            inputs: vec![u64::MAX],
            capacities: vec![],
        }];
        assert_eq!(
            run_graph_host_staging(HostingMode::WorkerProcess, &overflow),
            None
        );
    }
}

#[cfg(test)]
mod working_set_frame_tests {
    use super::*;

    /// **A working-set or placement word whose manifest and metadata together pass one frame is refused at admission
    /// as `MalformedBuffer`** (groups 19 and 25), each artifact admissible alone: the largest manifest beside the
    /// largest metadata, and a stage list past what is left; a pair that fits with the word's fields is admitted.
    ///
    /// **Mutation.** Drop the metadata's bytes from the sum: the 64 MiB manifest beside 4 MiB of metadata is admitted and
    /// would fail only in `write_frame`.
    #[test]
    fn a_working_set_word_past_one_frame_is_refused_at_admission() {
        let function = GroupFunction::GetTensorPlacement;
        let metadata = 4 * 1024 * 1024;
        assert_eq!(
            admit_working_set_frame(function, [WORKING_SET_MANIFEST_BYTES, metadata], 0),
            Err(PluginRefusal::MalformedBuffer { function })
        );
        let room = MAX_FRAME_PAYLOAD - WORKING_SET_WORD_FIELDS;
        assert_eq!(
            admit_working_set_frame(function, [room - metadata, metadata], 0),
            Ok(())
        );
        assert_eq!(
            admit_working_set_frame(function, [room - metadata, metadata], 1),
            Err(PluginRefusal::MalformedBuffer { function })
        );
        assert_eq!(
            admit_working_set_frame(function, [usize::MAX, 1], 0),
            Err(PluginRefusal::MalformedBuffer { function })
        );
    }
}

#[cfg(test)]
mod encode_bound_tests {
    use super::*;
    use crate::plugin::fixture;
    use crate::plugin::hosting::InProcessAdapter;
    use crate::plugin::repr::{ENCODE_OUTPUT_HIDDEN, SecurityEnvelope};

    /// **The worker refuses an encode whose answer cannot cross a frame before it reserves a row or
    /// reaches the adapter** (ADR-0012, ADR-0043; slice 2 review M2). The refusal is the frame-length
    /// defect; without the check the request would reach the adapter, which refuses the seat — a
    /// different answer, which is what this witness tells apart.
    ///
    /// Mutation: deleting the worker's `encode_reply_fits` check answers `MalformedBuffer` and fails
    /// here.
    #[test]
    fn the_worker_refuses_an_encode_reply_past_the_frame_before_the_adapter() {
        let _lock = fixture::behaviour_lock();
        fixture::configure(fixture::Behaviour::conforming());
        let mut adapter =
            InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted");
        let widest = (MAX_FRAME_PAYLOAD - ENCODE_REPLY_OVERHEAD - ENCODE_REPLY_PER_OUTPUT)
            / std::mem::size_of::<f32>();
        let request = EncodeRequestMessage {
            inputs: vec![(ENCODE_OUTPUT_HIDDEN, vec![1, 2, 3], Vec::new())],
            widths: vec![widest + 1],
        };
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: SecurityEnvelope {
                security_context: 11,
                tenant: 23,
            },
            device_incarnation: 1,
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            reserved: 0,
        };
        let mut encoder = Encoder::new();
        ExecutableHandle::NULL.encode(&mut encoder);
        seat.encode(&mut encoder);
        request.encode(&mut encoder);
        let frame = encoder.finish().expect("the request encodes");
        let mut decoder = Decoder::new(&frame);
        let mut reply = Vec::new();
        let mut begins: [Option<OriginalWorkerModelBegin>; MAX_HOST_MODEL_RECORDS] =
            std::array::from_fn(|_| None);
        let mut installations: [Option<OriginalWorkerInstallation>; MAX_HOST_MODEL_RECORDS] =
            std::array::from_fn(|_| None);
        let answer = dispatch(
            &mut adapter,
            Opcode::Encode,
            &mut decoder,
            &mut reply,
            &mut begins,
            None,
            &mut installations,
        );
        assert_eq!(
            answer,
            Err(PluginRefusal::BridgeProtocol {
                defect: BridgeDefect::LengthPastFrame,
            })
        );
        assert!(reply.is_empty(), "nothing was answered");

        // One word narrower fits, and the same request then reaches the adapter, which refuses the
        // seat nobody holds: the bound, not the seat, is what refused the first one.
        let fits = EncodeRequestMessage {
            inputs: request.inputs.clone(),
            widths: vec![widest],
        };
        let mut encoder = Encoder::new();
        ExecutableHandle::NULL.encode(&mut encoder);
        seat.encode(&mut encoder);
        fits.encode(&mut encoder);
        let frame = encoder.finish().expect("the request encodes");
        let mut decoder = Decoder::new(&frame);
        let answer = dispatch(
            &mut adapter,
            Opcode::Encode,
            &mut decoder,
            &mut reply,
            &mut begins,
            None,
            &mut installations,
        );
        assert!(
            !matches!(
                answer,
                Err(PluginRefusal::BridgeProtocol {
                    defect: BridgeDefect::LengthPastFrame
                })
            ),
            "a reply that fits was refused as one that does not: {answer:?}"
        );
    }
}

/// **Group 44 over the bridge** (ABI 54): absent by name, since a registered region is the host process's own memory; the
/// refusal an undeclared word gets.
fn transfer_async_absent(function: GroupFunction) -> PluginRefusal {
    PluginRefusal::CapabilityWithoutFunction {
        group: crate::plugin::groups::FunctionGroup::PrefixTransferAsync,
        function,
        capability: "prefix-transfer-async (never over the worker bridge)",
    }
}

/// **Group 47 over the bridge** (ABI 67): absent by name, as group 44; the refusal an undeclared word gets.
fn graph_async_absent(function: GroupFunction) -> PluginRefusal {
    PluginRefusal::CapabilityWithoutFunction {
        group: crate::plugin::groups::FunctionGroup::TensorGraphAsync,
        function,
        capability: "tensor-graph-async (never over the worker bridge)",
    }
}

/// **Group 48's chunk run over the bridge** (ABI 72): absent by name, as groups 44 and 47; the refusal an undeclared word
/// gets.
fn prompt_chunk_run_absent() -> PluginRefusal {
    PluginRefusal::CapabilityWithoutFunction {
        group: crate::plugin::groups::FunctionGroup::PromptChunkRun,
        function: GroupFunction::PrefillChunkRun,
        capability: "prompt-chunk-run (never over the worker bridge)",
    }
}

/// **Group 41's chained pick words over the bridge** (ABI 70): absent by name, as groups 44 and 47; the refusal an
/// undeclared word gets.
fn chained_sampled_absent(function: GroupFunction) -> PluginRefusal {
    PluginRefusal::CapabilityWithoutFunction {
        group: crate::plugin::groups::FunctionGroup::ChainedGreedy,
        function,
        capability: "chained-sampled (never over the worker bridge)",
    }
}

/// **The decode-row mark crosses the bridge as the flags word it is** (ABI 65): bit 0 and bit 1 of a chunk's `decides`
/// come back as the deciding flag and the mark, the mark only on a deciding chunk of one token, and any other word
/// refused as the malformed call it is, before anything is decoded past it.
#[cfg(test)]
mod decode_row_tests {
    use super::{Decoder, Encoder, GroupFunction, PluginRefusal, decode_prefill_chunks};

    fn chunks(flags: u32, tokens: &[u32]) -> Vec<u8> {
        let mut encoder = Encoder::new();
        encoder.usize(1);
        encoder.u32(3);
        encoder.u32(flags);
        encoder.u64(16);
        encoder.u64(16 + tokens.len() as u64);
        encoder.slice_u32(tokens);
        encoder.finish().expect("encoded")
    }

    #[test]
    fn the_decode_row_mark_crosses_the_bridge_only_on_its_shape() {
        let function = GroupFunction::PrefillRows;
        for (flags, tokens, expected) in [
            (0, &[1_u32, 2][..], Some((false, false))),
            (1, &[1, 2][..], Some((true, false))),
            (1, &[1][..], Some((true, false))),
            (3, &[1][..], Some((true, true))),
            // the mark beside a chunk of two tokens, or on a chunk that does not decide
            (3, &[1, 2][..], None),
            (2, &[1][..], None),
            // any bit past the two
            (4, &[1][..], None),
            (5, &[1][..], None),
            (1 << 31, &[1][..], None),
        ] {
            let bytes = chunks(flags, tokens);
            let decoded = decode_prefill_chunks(&mut Decoder::new(&bytes), function);
            match expected {
                Some((decides, decode_row)) => {
                    let decoded = decoded.expect("admitted");
                    assert_eq!(
                        (decoded[0].1, decoded[0].2),
                        (decides, decode_row),
                        "{flags}"
                    );
                }
                None => assert!(
                    matches!(decoded, Err(PluginRefusal::MalformedBuffer { function: f }) if f == function),
                    "flags {flags} over {} tokens: {decoded:?}",
                    tokens.len()
                ),
            }
        }
    }
}
