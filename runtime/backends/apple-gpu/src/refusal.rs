// =============================================================================
// File: refusal.rs
// Description: Why the plugin refused a call, and the one status each refusal crosses the C
//              boundary as. No arm answers `Unsupported` or `Ok`.
// Example: Err(AppleRefusal::UnknownHandle(AppleHandleKind::Allocation))
// =============================================================================

use crate::error::MetalError;
use std::fmt;
use tenta_device::plugin::error::ActiveResource;
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::refusal::{BackendRefusal, ReasonRule, RefusalClass};
use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
use tenta_device::plugin::status::Status;

/// The kinds of handle this plugin issues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppleHandleKind {
    Backend,
    Device,
    Queue,
    Event,
    Allocation,
    /// A model load in progress, a sealed model or a workspace (ABI group 13).
    Model,
    /// An executable region (ABI group 4).
    Executable,
}

impl AppleHandleKind {
    /// Every kind, so the status table is checked over all of them.
    pub const ALL: [Self; 7] = [
        Self::Backend,
        Self::Device,
        Self::Queue,
        Self::Event,
        Self::Allocation,
        Self::Model,
        Self::Executable,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::Backend => "backend",
            Self::Device => "device",
            Self::Queue => "queue",
            Self::Event => "event",
            Self::Allocation => "allocation",
            Self::Model => "model",
            Self::Executable => "executable",
        }
    }
}

/// What is wrong with a submission's identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppleIdentityDefect {
    /// The declared `struct_size` is not the size this build defines.
    StructSize,
    /// A submission with no intent.
    MissingIntent,
    /// The security context is not the one the device was opened under.
    SecurityContext,
    /// The tenant is not the one the device was opened under.
    Tenant,
}

impl AppleIdentityDefect {
    pub const ALL: [Self; 4] = [
        Self::StructSize,
        Self::MissingIntent,
        Self::SecurityContext,
        Self::Tenant,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::StructSize => "struct size",
            Self::MissingIntent => "missing intent",
            Self::SecurityContext => "security context",
            Self::Tenant => "tenant",
        }
    }
}

/// Everything the plugin refuses. A refusal before an operation has no effect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AppleRefusal {
    UnknownHandle(AppleHandleKind),
    StaleGeneration {
        expected: u64,
        observed: u64,
    },
    Identity(AppleIdentityDefect),
    NotAcceptingWork(LifecyclePhase),
    LifecycleOutOfOrder,
    StillHeld(AppleHandleKind),
    StillHeldResource(ActiveResource),
    MalformedStruct(&'static str),
    /// A byte range outside the allocation it names, or of no bytes.
    OutOfRange,
    /// An allocation of zero bytes.
    EmptyAllocation,
    /// An allocation larger than the device's `maxBufferLength`.
    AllocationTooLarge {
        requested: u64,
        maximum: u64,
    },
    /// An allocation the device's working set has no room for: retryable once memory is freed.
    OutOfDeviceMemory {
        charged: u64,
        free: u64,
    },
    /// **An allocation the device's report has no room for, though the device could give it now** (the rule of
    /// 2026-11-19: an admission is held to the smaller of the live room and the reported free, the figure the host
    /// planned from): `free` is what the report leaves. `BUSY` + `MEMORY`: room the ledger's own holdings give back.
    PastReportedFree {
        charged: u64,
        free: u64,
    },
    /// **The device refused a map the pool's one budget had given** (`OneBudget(P)`, the memory
    /// plan's 3.5: another process took the memory): `P_effective` fell to what the device can give,
    /// `report` is the budget's `pool_shrunk=` line; a shortfall the host resolves, never a loss.
    PoolShrunk {
        asked: u64,
        report: String,
    },
    /// **A step's claim the block table could not give now** (the shared `PoolRefusal::RoomShort`,
    /// `tenta_pool_runtime::seat_pool::mapping_refusal_of`'s `pool_room_short: ... bytes_short=<N>`, AMD's sentence):
    /// nothing was mapped, the seat stands where it stood; a shortfall the host resolves as for any step's room.
    RoomShort(String),
    /// **A record the pool's one budget cannot hold now** (`OneBudget(P)`): `asked` bytes against the
    /// `free` bytes the budget has; a shortfall the host resolves (give back, park, wait).
    BudgetShort {
        asked: u64,
        free: u64,
    },
    /// **A record of `bytes` a step needs that the one budget cannot back now**, named as the host matches it (the whole
    /// sentence `records-short bytes=<N> need=<need>`, group 39 `MEMORY`): a verify's checkpoint (`need=shadow`) whose
    /// room the pool could not make; answered `BUSY` with nothing moved, the host's give rule runs.
    RecordsShort {
        bytes: u64,
        need: &'static str,
    },
    /// **A class of the device's ledger past its cap**: `asked` bytes against the `free` bytes the class has under its
    /// cap; room the class's other holdings give back. The Apple GPU opens no capped class since the ADR-0047 amendment
    /// of 2026-12-01 (its graph account's 4 GiB is retired), so its own ledger answers it nowhere; the refusal keeps its
    /// shape for the ledger's `ShortOf::ClassCap`.
    ClassShort {
        class: &'static str,
        asked: u64,
        free: u64,
    },
    /// The device refused or failed the operation; the error is Metal's.
    Device(MetalError),
    /// Every operation of this backend completes inside its own call, so nothing can be cancelled.
    NothingInFlight,
    /// **A word a group 44 move holds back now** (ABI 54, the shared book's `BUSY`): a seat a move or a chain names, a
    /// handle an export holds, a region a move names, the moves in flight at their bound. `BUSY` with the book's own
    /// sentence, and its group 39 code is `OTHER` by [`ReasonRule::Fixed`]: the collect that ends the move clears it,
    /// never memory coming free.
    TransferPending(String),
    /// **A chained round this model cannot take now** (ABI 44 group 41's `BUSY` fallbacks: a model that does not chain,
    /// a pool that would have to grow or move, a step a live round stands in the way of): `BUSY` with nothing moved,
    /// recorded by the contract's sentence `a step is in flight: <why>` (`OTHER`); the host runs the round unchained.
    ChainWaits(&'static str),
    /// **A prompt pass stopped at a layer's end** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its
    /// layers): the ordinary `BUSY` of a `prefill_rows` carrying a cut budget, nothing committed, recorded `OTHER` by the
    /// whole sentence [`tenta_device::plugin::repr::PROMPT_PASS_CUT`]; the same call goes on with the pass.
    PromptPassCut,
    /// **An image window a tower stopped in at a block's end** (ABI 91, ADR-0013 amendment of 2026-12-23 on a tower pass
    /// cut): the ordinary `BUSY` of an `encode_features` carrying a cut budget, nothing committed, recorded `OTHER` by the
    /// whole sentence [`tenta_device::plugin::repr::TOWER_PASS_CUT`]; the same window goes on with the pass.
    TowerPassCut,
    /// This backend imports no external memory.
    NoExternalMemory,
    /// A figure this backend does not have.
    PlacementUnanswered(&'static str),
    /// A profile, encoding, schedule class or policy no Metal kernel of this backend computes
    /// (ADR-0012 amendment of 2026-10-04): refused by name, never transcoded or guessed.
    NotComputed(String),
    /// **A word refused for the caller's own input** (image rows past the bound of a seat's region). `INVALID`, the
    /// sentence of [`Self::NotComputed`], and its group 39 code is `OTHER` by [`ReasonRule::Fixed`]: such a sentence
    /// may carry "exceed" or "does not fit", which the word rules would read as the room a `BUSY` waits for.
    InputRefused(String),
    /// **A voice refuses a request or a load by its own bounds** (group 34): a request outside the voice's bounds
    /// (its ids, an id outside the alphabet, a scale out of range, a destination below `ids x max_frames_per_id x
    /// hop`), or a device smaller than the working set the voice declares. `INVALID` with its own sentence and a
    /// group 39 code of `OTHER` by [`ReasonRule::Fixed`]: the same at every call, never room to wait for. (A scratch
    /// buffer the device cannot back now is `BUSY` + `MEMORY`, the allocator's.)
    VoiceRefused(String),
    /// A model manifest, chunk or metadata this backend cannot accept, and why.
    ModelManifest(String),
    /// A content address or chunk hash that is not the hash of the bytes it names.
    ArtifactHashMismatch,
    /// A weights or constants leaf that is not the manifest's (ADR-0035), by tensor and leaf.
    ModelChunkMismatch {
        tensor: String,
        leaf: u64,
    },
    /// A load an earlier refusal poisoned: it takes no write and cannot seal.
    ModelLoadPoisoned,
    /// **The model's block table no longer matches its map** (`seats::SeatPool::commit_compacted`: a refused cut whose
    /// put-back of the previous rows was itself refused, so some row names a block the map gives another seat).
    /// `DEVICE_LOST`: the host fences the device (or the adapter), and every later word on one of its seats answers the
    /// same, never a pass over a torn row.
    PoolTorn,
    ModelAlreadyReleased,
    /// The disk tier (ADR-0040) refused: the model does not fit the tiers it was given, the spill
    /// directory refused its file, or a streamed layer could not be staged. Typed, never a lost
    /// device.
    WeightTiers(String),
    /// **The directory a load's own unnamed disk files are made in** (group 46, ADR-0013 amendment of 2026-11-22)
    /// refused: set a second time or after the first write, or a directory where no unnamed file can be made (no
    /// other is tried). `INVALID`, and its group 39 code is `OTHER` by [`ReasonRule::Fixed`]: the system's sentence
    /// may say "space", never a room the host waits for.
    DiskDirectory(String),
    /// **A streamed arena or run handed to an engine that holds every layer in memory** (one of
    /// [`STREAMED_HYBRID_ARENA`], [`STREAMED_HYBRID_RUN`], [`STREAMED_ENCODER`], [`STREAMED_SPEECH`], [`STREAMED_PATCHES`], [`STREAMED_NANO`], [`STREAMED_TOWER`], [`STREAMED_GEMMA4`]). `INVALID`, the disk tier's sentence,
    /// and its group 39 code is `OTHER` by [`ReasonRule::Fixed`]: the sentence says "memory", which the word rules
    /// would read as the room a `BUSY` waits for, and this refusal is the same at every call.
    StreamedEngine(&'static str),
    /// A compute-precision plan (ADR-0050) set out of turn (after a write, or a second time) or
    /// cut for a pass shorter than the workspace policy's own.
    PrecisionRefused(String),
    /// A question only a model engine can answer, and none is cut for what was named.
    NoEngine(&'static str),
    /// An execute that carries no state precondition or no publication contract (ABI group 4).
    ExecuteWithoutPreconditions,
    /// An execute of an executable no `bind` has bound.
    ExecutableNotBound,
    /// A bind that carries an exact state requirement: a bind binds, it does not require.
    BindCarriesExactRequirement,
    /// A step payload or output window that is not the ABI's framing, and which part.
    MalformedStepPayload(&'static str),
    /// A repeat of an execute whose completion was already waited on: never run twice.
    ExecutionAlreadyObserved {
        intent: u64,
    },
}

/// What every plugin operation answers.
pub type AppleResult<T> = Result<T, AppleRefusal>;

/// The hybrid engine handed a streamed arena ([`AppleRefusal::StreamedEngine`]).
pub(crate) const STREAMED_HYBRID_ARENA: &str =
    "the hybrid Metal engine was cut for an arena held in memory";
/// The hybrid engine cut for a streamed run and handed an arena that names none ([`AppleRefusal::StreamedEngine`]).
pub(crate) const STREAMED_HYBRID_RUN: &str =
    "the hybrid Metal engine was cut for a streamed run and the arena names none";
/// The speech engine cut for a streamed run ([`AppleRefusal::StreamedEngine`]).
pub(crate) const STREAMED_SPEECH: &str = "the Metal speech engine holds every layer in memory";
/// VoxCPM2's engine handed a streamed arena ([`AppleRefusal::StreamedEngine`]): it reads its planes in place.
pub(crate) const STREAMED_PATCHES: &str =
    "the Metal VoxCPM2 engine reads every plane in place from memory";
/// NemoChonk Nano's engine handed a streamed arena ([`AppleRefusal::StreamedEngine`]): it reads its planes in place.
pub(crate) const STREAMED_NANO: &str =
    "the Metal NemoChonk Nano engine reads every plane in place from memory";
/// A vision tower handed a streamed arena ([`AppleRefusal::StreamedEngine`]): it reads its planes in place.
pub(crate) const STREAMED_TOWER: &str =
    "a Metal vision tower reads every plane in place from memory";
/// Gemma 4's program of the dense engine cut for a streamed run ([`AppleRefusal::StreamedEngine`]): its walk reads no
/// staging slot yet.
pub(crate) const STREAMED_GEMMA4: &str =
    "Gemma 4's program of the Metal dense engine holds every layer in memory";
/// The encoder cut for a streamed run ([`AppleRefusal::StreamedEngine`]).
pub(crate) const STREAMED_ENCODER: &str = "the Metal encoder holds every layer in memory";

impl AppleRefusal {
    /// The status this refusal crosses the C boundary as: its class's ([`RefusalClass::status`]).
    #[must_use]
    pub const fn status(&self) -> Status {
        self.refusal_class().status()
    }

    /// **The class of this refusal** (the shared refusal layer's, ADR-0069 step 1).
    #[must_use]
    pub const fn refusal_class(&self) -> RefusalClass {
        match self {
            Self::ModelAlreadyReleased => RefusalClass::AlreadyReleased,
            Self::StaleGeneration { .. } => RefusalClass::StaleGeneration,
            Self::Identity(AppleIdentityDefect::SecurityContext | AppleIdentityDefect::Tenant) => {
                RefusalClass::Denied
            }
            Self::NotAcceptingWork(_) => RefusalClass::Draining,
            // Retryable: what stands in the way is something another call can give back. The ABI
            // has no out-of-memory status; `BUSY` is the true one, as on the CPU backend.
            Self::StillHeld(_)
            | Self::StillHeldResource(_)
            | Self::TransferPending(_)
            | Self::ChainWaits(_)
            | Self::PromptPassCut
            | Self::TowerPassCut
            | Self::OutOfDeviceMemory { .. }
            | Self::PastReportedFree { .. }
            | Self::PoolShrunk { .. }
            | Self::BudgetShort { .. }
            | Self::RoomShort(_)
            | Self::RecordsShort { .. }
            | Self::ClassShort { .. }
            | Self::Device(MetalError::AllocationFailed { .. }) => RefusalClass::Busy,
            // A command buffer the device did not complete.
            Self::Device(MetalError::Execution(_)) | Self::PoolTorn => RefusalClass::DeviceLost,
            Self::UnknownHandle(_)
            | Self::Identity(
                AppleIdentityDefect::StructSize | AppleIdentityDefect::MissingIntent,
            )
            | Self::LifecycleOutOfOrder
            | Self::MalformedStruct(_)
            | Self::OutOfRange
            | Self::EmptyAllocation
            | Self::AllocationTooLarge { .. }
            | Self::Device(_)
            | Self::NothingInFlight
            | Self::NoExternalMemory
            | Self::PlacementUnanswered(_)
            | Self::NotComputed(_)
            | Self::InputRefused(_)
            | Self::VoiceRefused(_)
            | Self::ModelManifest(_)
            | Self::ArtifactHashMismatch
            | Self::ModelChunkMismatch { .. }
            | Self::ModelLoadPoisoned
            | Self::WeightTiers(_)
            | Self::DiskDirectory(_)
            | Self::StreamedEngine(_)
            | Self::PrecisionRefused(_)
            | Self::NoEngine(_)
            | Self::ExecuteWithoutPreconditions
            | Self::ExecutableNotBound
            | Self::BindCarriesExactRequirement
            | Self::MalformedStepPayload(_)
            | Self::ExecutionAlreadyObserved { .. } => RefusalClass::Invalid,
        }
    }

    /// **How this refusal's group 39 code is found.** A room shortage names `MEMORY` itself,
    /// whatever its sentence says: the host reads the code after a `BUSY` (memory waits for room,
    /// anything else does not). The self-tests name theirs. A refusal that carries a kernel's, a
    /// manifest's or a plan's sentence is read by the shared word rules; every other device error
    /// is `OTHER` whatever its words (a pipeline's or a compiler's text is Metal's, not a rule).
    /// The caller's errors (a handle, an order, a phase, a struct, a range) record nothing.
    /// Every `BUSY` of this type records: room as `MEMORY`, something still held as `OTHER`.
    #[must_use]
    pub const fn group_39_rule(&self) -> ReasonRule {
        match self {
            Self::Device(
                MetalError::MatrixUnitSelfTest { .. } | MetalError::KernelSelfTest { .. },
            ) => ReasonRule::Fixed(Reason::SELF_TEST),
            Self::OutOfDeviceMemory { .. }
            | Self::PastReportedFree { .. }
            | Self::PoolShrunk { .. }
            | Self::BudgetShort { .. }
            | Self::RoomShort(_)
            | Self::RecordsShort { .. }
            | Self::ClassShort { .. }
            | Self::AllocationTooLarge { .. }
            | Self::Device(
                MetalError::AllocationFailed { .. } | MetalError::BufferTooLarge { .. },
            ) => ReasonRule::Fixed(Reason::MEMORY),
            Self::Device(
                MetalError::InvalidShape { .. } | MetalError::UnsupportedSimdWidth { .. },
            )
            | Self::NoEngine(_)
            | Self::WeightTiers(_)
            | Self::PrecisionRefused(_)
            | Self::ModelManifest(_)
            | Self::NotComputed(_)
            | Self::ArtifactHashMismatch
            | Self::ModelChunkMismatch { .. } => ReasonRule::Worded(Reason::OTHER),
            // **A `BUSY` that is not room says so**: something still held clears by another call, not by memory
            // coming free, and the host reads the code after a `BUSY`, so an earlier word's `MEMORY` record must
            // not stand for it.
            //
            // A figure the backend does not have is never room either, though its sentence may say which memory
            // figure the operating system did not answer.
            Self::Device(_)
            | Self::StillHeld(_)
            | Self::StillHeldResource(_)
            | Self::TransferPending(_)
            | Self::ChainWaits(_)
            | Self::PromptPassCut
            | Self::TowerPassCut
            | Self::InputRefused(_)
            | Self::VoiceRefused(_)
            | Self::StreamedEngine(_)
            | Self::DiskDirectory(_)
            | Self::PlacementUnanswered(_)
            | Self::PoolTorn => ReasonRule::Fixed(Reason::OTHER),
            Self::UnknownHandle(_)
            | Self::StaleGeneration { .. }
            | Self::Identity(_)
            | Self::NotAcceptingWork(_)
            | Self::LifecycleOutOfOrder
            | Self::MalformedStruct(_)
            | Self::OutOfRange
            | Self::EmptyAllocation
            | Self::NothingInFlight
            | Self::NoExternalMemory
            | Self::ModelAlreadyReleased
            | Self::ExecuteWithoutPreconditions
            | Self::ExecutableNotBound
            | Self::BindCarriesExactRequirement
            | Self::MalformedStepPayload(_)
            | Self::ExecutionAlreadyObserved { .. } => ReasonRule::NoRecord,
            // a poisoned load keeps the record of the refusal that poisoned it
            Self::ModelLoadPoisoned => ReasonRule::KeepsStandingRecord,
        }
    }

    /// One of every variant, for the status table's test.
    #[must_use]
    pub fn all_shapes() -> Vec<Self> {
        let mut shapes = Vec::new();
        for kind in AppleHandleKind::ALL {
            shapes.push(Self::UnknownHandle(kind));
            shapes.push(Self::StillHeld(kind));
        }
        shapes.push(Self::StaleGeneration {
            expected: 2,
            observed: 1,
        });
        for defect in AppleIdentityDefect::ALL {
            shapes.push(Self::Identity(defect));
        }
        for phase in [
            LifecyclePhase::Active,
            LifecyclePhase::Draining,
            LifecyclePhase::Quiesced,
            LifecyclePhase::Released,
            LifecyclePhase::Detached,
        ] {
            shapes.push(Self::NotAcceptingWork(phase));
        }
        for resource in [
            ActiveResource::Request,
            ActiveResource::Lease,
            ActiveResource::Callback,
        ] {
            shapes.push(Self::StillHeldResource(resource));
        }
        shapes.push(Self::LifecycleOutOfOrder);
        shapes.push(Self::MalformedStruct("probe"));
        shapes.push(Self::OutOfRange);
        shapes.push(Self::EmptyAllocation);
        shapes.push(Self::AllocationTooLarge {
            requested: 2,
            maximum: 1,
        });
        shapes.push(Self::OutOfDeviceMemory {
            charged: 2,
            free: 1,
        });
        shapes.push(Self::PoolShrunk {
            asked: 2,
            report: "pool_shrunk=1".to_owned(),
        });
        shapes.push(Self::BudgetShort { asked: 2, free: 1 });
        shapes.push(Self::RoomShort(
            "pool_room_short: seat 0's step through 32 needs 1 blocks and the pool lets it map 0 now landing=0 \
             bytes_short=196608"
                .to_owned(),
        ));
        shapes.push(Self::RecordsShort {
            bytes: 2,
            need: "shadow",
        });
        shapes.push(Self::ClassShort {
            class: "graph",
            asked: 2,
            free: 1,
        });
        shapes.push(Self::Device(MetalError::NoDevice));
        shapes.push(Self::Device(MetalError::AllocationFailed { bytes: 1 }));
        shapes.push(Self::Device(MetalError::Execution("probe".to_owned())));
        shapes.push(Self::NothingInFlight);
        shapes.push(Self::NoExternalMemory);
        shapes.push(Self::PlacementUnanswered("probe"));
        shapes.push(Self::NotComputed("probe".to_owned()));
        shapes.push(Self::ModelManifest("probe".to_owned()));
        shapes.push(Self::ArtifactHashMismatch);
        shapes.push(Self::ModelChunkMismatch {
            tensor: "probe".to_owned(),
            leaf: 1,
        });
        shapes.push(Self::ModelLoadPoisoned);
        shapes.push(Self::PoolTorn);
        shapes.push(Self::ModelAlreadyReleased);
        shapes.push(Self::WeightTiers("probe".to_owned()));
        shapes.push(Self::PrecisionRefused("probe".to_owned()));
        shapes.push(Self::NoEngine("probe"));
        shapes.push(Self::ExecuteWithoutPreconditions);
        shapes.push(Self::ExecutableNotBound);
        shapes.push(Self::BindCarriesExactRequirement);
        shapes.push(Self::MalformedStepPayload("probe"));
        shapes.push(Self::ExecutionAlreadyObserved { intent: 1 });
        shapes.push(Self::InputRefused("probe".to_owned()));
        shapes.push(Self::VoiceRefused("probe".to_owned()));
        shapes.push(Self::StreamedEngine(STREAMED_HYBRID_ARENA));
        shapes.push(Self::StreamedEngine(STREAMED_HYBRID_RUN));
        shapes.push(Self::StreamedEngine(STREAMED_ENCODER));
        shapes.push(Self::StreamedEngine(STREAMED_SPEECH));
        shapes.push(Self::StreamedEngine(STREAMED_PATCHES));
        shapes.push(Self::StreamedEngine(STREAMED_NANO));
        shapes.push(Self::StreamedEngine(STREAMED_TOWER));
        shapes.push(Self::PastReportedFree {
            charged: 2,
            free: 1,
        });
        shapes.push(Self::TransferPending("probe".to_owned()));
        shapes.push(Self::ChainWaits("probe"));
        shapes.push(Self::PromptPassCut);
        shapes.push(Self::TowerPassCut);
        shapes.push(Self::DiskDirectory("probe".to_owned()));
        shapes
    }
}

impl From<MetalError> for AppleRefusal {
    fn from(error: MetalError) -> Self {
        Self::Device(error)
    }
}

impl fmt::Display for AppleRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownHandle(kind) => write!(formatter, "unknown {} handle", kind.name()),
            Self::StaleGeneration { expected, observed } => write!(
                formatter,
                "handle of generation {observed}, live generation is {expected}"
            ),
            Self::Identity(defect) => write!(formatter, "submit identity: {}", defect.name()),
            Self::NotAcceptingWork(phase) => write!(formatter, "not accepting work in {phase}"),
            Self::LifecycleOutOfOrder => formatter.write_str("lifecycle transition out of order"),
            Self::StillHeld(kind) => write!(formatter, "a {} is still held", kind.name()),
            Self::StillHeldResource(resource) => {
                write!(formatter, "a {resource:?} is still outstanding")
            }
            Self::MalformedStruct(name) => write!(formatter, "malformed struct: {name}"),
            Self::OutOfRange => formatter.write_str("a byte range outside its allocation"),
            Self::EmptyAllocation => formatter.write_str("an allocation of zero bytes"),
            Self::AllocationTooLarge { requested, maximum } => write!(
                formatter,
                "an allocation of {requested} bytes exceeds the device maximum of {maximum}"
            ),
            Self::OutOfDeviceMemory { charged, free } => write!(
                formatter,
                "an allocation charged {charged} bytes exceeds the {free} bytes the device's \
                 working set has free"
            ),
            Self::PastReportedFree { charged, free } => write!(
                formatter,
                "an allocation charged {charged} bytes exceeds the {free} bytes the device's report \
                 leaves free (the device could give more now; the host planned from the report)"
            ),
            Self::RecordsShort { bytes, need } => {
                write!(formatter, "records-short bytes={bytes} need={need}")
            }
            Self::RoomShort(detail) => formatter.write_str(detail),
            Self::BudgetShort { asked, free } => write!(
                formatter,
                "a record of {asked} bytes does not fit the {free} bytes the pool's budget has free"
            ),
            Self::ClassShort { class, asked, free } => write!(
                formatter,
                "a load of {asked} bytes does not fit the {free} bytes the device's {class} class has under its cap"
            ),
            Self::PoolShrunk { asked, report } => write!(
                formatter,
                "the device refused a map of {asked} bytes the pool's budget had given: {report}"
            ),
            Self::Device(error) => write!(formatter, "the device refused: {error}"),
            Self::NothingInFlight => {
                formatter.write_str("every operation completes inside its call; none is in flight")
            }
            Self::TransferPending(why) => write!(formatter, "a transfer in flight: {why}"),
            Self::ChainWaits(why) => write!(formatter, "a step is in flight: {why}"),
            Self::PromptPassCut => formatter.write_str(tenta_device::plugin::repr::PROMPT_PASS_CUT),
            Self::TowerPassCut => formatter.write_str(tenta_device::plugin::repr::TOWER_PASS_CUT),
            Self::NoExternalMemory => {
                formatter.write_str("this backend imports no external memory")
            }
            Self::PlacementUnanswered(why) => write!(formatter, "no placement figure: {why}"),
            Self::NotComputed(why) | Self::InputRefused(why) => {
                write!(formatter, "not computed by this backend: {why}")
            }
            Self::VoiceRefused(why) => write!(formatter, "the voice refuses: {why}"),
            Self::ModelManifest(why) => write!(formatter, "the model artifact: {why}"),
            Self::ArtifactHashMismatch => {
                formatter.write_str("a hash that is not the hash of the bytes it names")
            }
            Self::ModelChunkMismatch { tensor, leaf } => write!(
                formatter,
                "leaf {leaf} of tensor {tensor} is not the manifest's"
            ),
            Self::PoolTorn => formatter.write_str(
                "the pool's block table no longer matches its map (a refused cut could not put its rows back); the model is fenced",
            ),
            Self::ModelLoadPoisoned => {
                formatter.write_str("the load was poisoned by an earlier refusal")
            }
            Self::ModelAlreadyReleased => {
                formatter.write_str("the model host reference was already released")
            }
            Self::WeightTiers(why) => write!(formatter, "the disk tier: {why}"),
            Self::StreamedEngine(why) => write!(formatter, "the disk tier: {why}"),
            Self::DiskDirectory(why) => write!(formatter, "the disk directory: {why}"),
            Self::PrecisionRefused(why) => write!(formatter, "the precision plan: {why}"),
            Self::NoEngine(why) => write!(formatter, "no model engine: {why}"),
            Self::ExecuteWithoutPreconditions => formatter.write_str(
                "an execute carries at least one precondition and one publication contract",
            ),
            Self::ExecutableNotBound => formatter.write_str("the executable is not bound"),
            Self::BindCarriesExactRequirement => {
                formatter.write_str("a bind carries no exact state requirement")
            }
            Self::MalformedStepPayload(part) => write!(formatter, "malformed step payload: {part}"),
            Self::ExecutionAlreadyObserved { intent } => write!(
                formatter,
                "the execute of intent {intent} was already waited on and is not run again"
            ),
        }
    }
}

impl std::error::Error for AppleRefusal {}

impl BackendRefusal for AppleRefusal {
    fn class(&self) -> RefusalClass {
        self.refusal_class()
    }

    fn reason_rule(&self) -> ReasonRule {
        self.group_39_rule()
    }

    fn write_detail(&self, out: &mut dyn fmt::Write) -> fmt::Result {
        write!(out, "{self}")
    }
}

/// **A working set the shared model cannot price in sixty-four bits** (`tenta_pool_runtime::price`) is a placement this
/// backend cannot answer, by name.
impl From<tenta_pool_runtime::PricedPastSixtyFourBits> for AppleRefusal {
    fn from(_: tenta_pool_runtime::PricedPastSixtyFourBits) -> Self {
        Self::PlacementUnanswered("a working set past sixty-four bits")
    }
}
