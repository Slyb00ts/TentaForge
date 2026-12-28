// =============================================================================
// File: error.rs
// Description: Every way the NVIDIA plugin refuses, and the class (so the status) each one crosses C as, through
//              the shared refusal layer (ADR-0069 step 1); the CUDA driver's errors are read into it here.
// Example: NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Device).status()
// =============================================================================

use crate::driver::DriverError;
use std::fmt;
use tenta_device::plugin::error::ActiveResource;
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::refusal::RefusalClass;
use tenta_device::plugin::status::Status;

/// The kinds of handle this plugin issues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NvidiaHandleKind {
    Backend,
    Device,
    Queue,
    Event,
    Allocation,
    Model,
    Executable,
}

impl NvidiaHandleKind {
    pub(crate) const fn name(self) -> &'static str {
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

/// What is wrong with a submit identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NvidiaIdentityDefect {
    StructSize,
    MissingIntent,
    SecurityContext,
    Tenant,
}

/// Why a PCI identity report cannot be formed from what the driver reported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NvidiaIdentityGap {
    /// The domain does not fit the report's 16 bits; it is never truncated.
    Domain,
    /// The bus does not fit 8 bits.
    Bus,
    /// The device number is not a PCI device number (at most 31).
    Device,
}

/// Every refusal of this plugin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum NvidiaRefusal {
    UnknownHandle(NvidiaHandleKind),
    StaleGeneration {
        expected: u64,
        observed: u64,
    },
    Identity(NvidiaIdentityDefect),
    NotAcceptingWork(LifecyclePhase),
    LifecycleOutOfOrder,
    StillHeld(NvidiaHandleKind),
    StillHeldResource(ActiveResource),
    /// **`close_device` while an allocation the host made on the device is live**: retryable `BUSY`, nothing closed; the
    /// sentence names the first live row (its handle and bytes) and how many there are, so the host can tell which of its
    /// allocations outlives the device.
    DeviceAllocationLive {
        allocation: u64,
        bytes: usize,
        live: usize,
    },
    /// **`release_model` of a drafter a target still holds**: retryable `BUSY`, nothing released; the sentence names the
    /// target model (its raw handle) that lends it, which an `attach_drafter` naming no drafter (or the target's release)
    /// gives back.
    DrafterLent {
        target: u64,
    },
    /// A struct of a size or a version this build does not define: `VERSION_MISMATCH`.
    MalformedStruct(&'static str),
    /// A well-formed call that carries what this backend refuses (a count, a width, a seat in the wrong state, a window
    /// out of order): `INVALID`, the caller's to change.
    InvalidCall(&'static str),
    /// A zero-length request.
    Empty,
    /// A range or size past what the allocation or the card holds.
    TooLarge,
    /// The card has no room now; another allocation is what stands in the way.
    OutOfDeviceMemory,
    /// **A voice's figure past a kernel word** (`piper::KERNEL_WORD_PAST`): the caller's input, `INVALID`, recorded OTHER by
    /// rule (the word rules would read its "does not fit" as room).
    SpeechInputRefused(String),
    /// **An image that will not land in the seat named, for a reason no room cures** (an import's, an unpark's or a seat
    /// image's miss: the image is not this model's layout for its positions, the seat holds image rows or blocks of the
    /// host key/value store, the pool cannot map the image's positions): never crossed, only recorded in group 39 (code OTHER) at the miss's own word, so the
    /// host's reading of the record after a miss never finds an earlier word's sentence there.
    ImportMissed(&'static str),
    /// **The key/value pool cannot give a batch its blocks now** (a step's, a prompt chunk's or a verify's admission):
    /// retryable `BUSY` recorded in group 39 with the bytes the batch lacks (`bytes_short`, never zero), which the host's
    /// room road reads as the blocks a request is short of; also the record a reserve short of blocks leaves.
    PoolBlocksShort {
        bytes_short: u64,
    },
    /// An allocation larger than the card ever holds.
    AllocationBeyondCard,
    /// The card is held by another opener (the driver's per-card lock).
    CardHeldElsewhere,
    /// Every operation of this backend completes inside its own call, so nothing can be cancelled.
    NothingInFlight,
    /// The control rows this plugin keeps are full of live allocations.
    AllocationRowsFull,
    /// The card's PCI address does not fit the identity report.
    IdentityUnrepresentable(NvidiaIdentityGap),
    /// A placement figure the engine cannot state for this shape or card.
    PlacementUnanswered(&'static str),
    /// A resident profile, a destination encoding or a schedule class no kernel of this backend
    /// reads.
    NotComputed(String),
    /// A model artifact (manifest, metadata, chunk) that does not decode or does not agree.
    ModelManifest(String),
    /// A content address or a chunk digest that is not the one the bytes have.
    ArtifactHashMismatch,
    /// A weights or constants leaf that differs from the manifest's, or a write off the leaf grid.
    ModelChunkMismatch {
        tensor: String,
        leaf: u64,
    },
    /// A model load an earlier refusal made unusable.
    ModelLoadPoisoned,
    /// A byte range outside the arena it addresses.
    OutOfRange,
    /// `verify_rows` on a model whose plan named no verify lanes (`verify-lanes` 0): `UNSUPPORTED`.
    VerifyNotPlanned,
    /// `verify_rows` whose runs of more than one token, beside those already pending, outnumber the model's verify
    /// lanes: retryable `BUSY` (a commit or a cancel frees a lane; the host cuts the round smaller).
    VerifyLanesFull {
        lanes: usize,
    },
    /// **A record of `P` a seat needs cannot be had** (the memory contract's C2.3 and C2.4): the streaming rings a batch that
    /// leaves a block in the host store needs find no room in the one byte budget, or a seat's state page. Retryable `BUSY`
    /// from a step, and the record a short reserve or an exhausted acquire leaves, in group 39 (code `MEMORY`) as
    /// `records-short bytes=<N> need=ring|state`, `N` the bytes still short, so the host's room road gives back cached
    /// prefixes and idle seats' records for them and asks again.
    RecordsShort {
        bytes: u64,
        need: &'static str,
    },
    /// An image's rows need more blocks of a vision tower's region pool than are free now: retryable `BUSY`
    /// (`tower-region-exhausted`; a `drop_cross` or release of another seat frees blocks).
    TowerRegionExhausted {
        wanted: usize,
        free: usize,
    },
    /// `verify_rows` while as many passes wait for their commits as the engine keeps saved sets for: retryable `BUSY`
    /// (the commit or cancel of a pass's last run of more than one token frees its set).
    VerifyPassesPending {
        sets: usize,
    },
    /// **A verify run of more than one token on the seat the pool stages from the disk tier** (decision 8 of ADR-0069's
    /// amendment of 2026-11-23): the staged seat verifies no run. Retryable `BUSY`, nothing taken, recorded OTHER (no
    /// record is short, so no host gives a seat for it): the host's round steps plain.
    VerifyStaged {
        seat: usize,
    },
    /// **A verify run of more than one token on a seat promised undrafted** (the coordinator's rule of 2026-12-12, the
    /// series review's H2) or let go by the host's gate (ADR-0013 amendment of 2026-12-26), where every free byte of `P` is
    /// promised: it holds no verify shadow for the seat. Retryable `BUSY`, nothing taken, recorded OTHER (no record is
    /// short, so no host gives a seat for it): the host steps the run's tokens plain.
    VerifyUndrafted {
        seat: usize,
    },
    /// A `prefill_rows` failure after its admission passed and a dispatch began: some seat may have moved. `PARTIAL`.
    PrefillRowsPartial(String),
    /// **A retryable refusal met inside a step's body, after its admission passed**: the seats it named were already
    /// moved (their positions forgotten), so it is not an ordinary `BUSY`, which promises no effect; `PARTIAL`, as a call
    /// that failed after a part of it ran. Its group 39 record is the one the same refusal writes on its own road
    /// ([`AfterEffect`]): a shortage's bytes as the room roads write them, a wait on a slot as the acquire contract's
    /// sentence, any other `BUSY` as `busy-after-effect=busy`.
    BusyAfterEffect(AfterEffect),
    /// ABI 36 group 35 (ADR-0064) and ABI 44 group 41: an `enqueue_*` on a model whose engine already holds the steps it can
    /// (one plain step, or two chained rounds), or a chained enqueue that would make the host wait for the card: retryable
    /// `BUSY`, nothing moved.
    StepInFlight(&'static str),
    /// ABI 70: `enqueue_step_picks` with a sampled step on a model whose engine draws no chained sampled pick: `BUSY`, nothing
    /// moved, the record the contract's whole sentence ([`tenta_device::plugin::repr::CHAINED_PICKS_ABSENT`]), so the host
    /// asks this model no more.
    ChainedPicksAbsent,
    /// **A seat a compaction renamed and could not write to the engine** (its row and the table name different blocks):
    /// every word naming it is refused `INVALID` until it is released, which gives its blocks back.
    SeatPoisoned,
    /// ABI 41 group 38: `acquire_seat` found every id of the workspace's range acquired. Never a word's answer (the
    /// acquire answers `EXHAUSTED_SEAT_IDS` with `OK`): the acquire's group 39 record, so no older word's record stands for
    /// it; a seat that ends gives an id back.
    SeatIdsExhausted,
    /// ABI 41 group 38: every page of the recurrent state pool is held by a seat; `BUSY`, nothing taken, recorded as the
    /// acquire contract's wait on a slot (OTHER): a retire or a finished request gives a page back, and no room cures it.
    StatePagesDry,
    /// **A wait on the staged request** (decision 9; the acquire contract's `staged-request: the staged request holds the
    /// room`): on a pool whose store is the tier, the room a seat's state page lacks is held by the one live tiered request,
    /// whose card blocks and records do not give, and nothing idle could give it. `BUSY`, nothing taken, recorded as a
    /// wait on a slot (OTHER): nothing is given for it, it is asked again, and it lasts as long as that request.
    StagedRequestHolds,
    /// ABI 41 group 38: `retire_seat` named a seat that still holds positions, a verify or a park; `BUSY`, nothing changed.
    SeatInUse(&'static str),
    /// ABI 36 group 35: a ticket whose model was released while it was live (a close with a live ticket collects it
    /// as failed): `CANCELLED`, neither an argument refusal nor a lost device.
    TicketCancelled(&'static str),
    /// `attach_drafter` naming a drafter whose sealed image was given back after its first attach wrote it to the card:
    /// no copy is left to attach from, so a drafter that was detached attaches again only once it is released and
    /// loaded again. `INVALID`, nothing changed.
    DrafterImageGivenBack,
    /// **The shared pool manager's room short now** (ADR-0069, `tenta_pool_runtime::PoolRefusal`: a step's mapping, an import
    /// the card cannot place, an import waiting for spills landing): retryable `BUSY`, nothing moved, the manager's sentence
    /// recorded (code `MEMORY`).
    PoolShort {
        sentence: String,
        /// The bytes a room shortage names the card short now (`PoolRefusal::bytes_short`, `Some(0)` a shortage that
        /// spills in flight cover); `None` for a wait that is no room shortage.
        bytes_short: Option<u64>,
    },
    /// **A claim the shared pool manager's pool can never hold**: `INVALID`, the manager's sentence recorded (code
    /// `MEMORY`).
    PoolNeverHolds(String),
    /// **A load whose staging arena does not fit beside what the load builds**: on a card that shares the host's memory
    /// the arena the chunks are written into is host memory of the same machine, held until the seal has built the
    /// engine from it, so the load needs the arena and, beside it, the weights, the working set and the pool the seal
    /// allocates, at once; a load whose weights stream in holds no arena, and Muse Glimmer's stages its gate|up halves
    /// on the host until both have arrived (`staging`, part of `beside`, named in the sentence where it is not zero).
    /// The ordinary `BUSY` (memory frees), nothing allocated, code `MEMORY`.
    LoadPeakShort {
        arena: u64,
        beside: u64,
        staging: u64,
        room: u64,
    },
    /// **A load's staging arena the host's allocator refused**: host memory was short, whatever the card holds. The
    /// ordinary `BUSY`, nothing allocated, code `MEMORY`.
    HostArenaShort {
        bytes: u64,
    },
    /// **A voice's run needs a scratch buffer of `bytes` the card had no memory for** (`piper::Scratch::ensure`): the
    /// driver's out-of-memory answer to that one allocation. The ordinary `BUSY`, code `MEMORY`; the voice is left
    /// with no scratch and takes one again at its next request.
    ScratchShort {
        /// What the run needs, and what was asked of the card for it (the need and a quarter, within the bound).
        bytes: u64,
        asked: u64,
    },
    /// **A pool the host named holds more blocks than this model's pool can address** (the block table's ids, or the
    /// kernels' 32-bit key offset): `INVALID`, nothing changed. A limit of geometry that no room cures, so its code is
    /// `OTHER`, never memory.
    PoolPastTheAddressable {
        named: &'static str,
        blocks: u64,
        most: u64,
    },
    /// A driver call failed; the card's context can no longer be trusted.
    Driver {
        call: &'static str,
        code: i32,
    },
}

/// CUDA's `CUDA_ERROR_OUT_OF_MEMORY`.
const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;

/// **What a load holds at once while it loads**: its staging arena and what is built beside it. The one sum the
/// load's room check and its refusal's sentence both read.
pub(crate) const fn load_peak(arena_bytes: u64, beside: u64) -> u64 {
    arena_bytes.saturating_add(beside)
}

impl From<DriverError> for NvidiaRefusal {
    fn from(error: DriverError) -> Self {
        match (error.call, error.code) {
            ("card-lock", _) => Self::CardHeldElsewhere,
            (_, CUDA_ERROR_OUT_OF_MEMORY) => Self::OutOfDeviceMemory,
            (call, code) => Self::Driver { call, code },
        }
    }
}

impl NvidiaRefusal {
    /// **A retryable wait the shared pool manager's room road did not count** (a copy in flight over a region, a move to
    /// collect first, the store refusing an import's lead): [`Self::PoolShort`] naming no bytes short.
    pub(crate) fn pool_short(sentence: impl Into<String>) -> Self {
        Self::PoolShort {
            sentence: sentence.into(),
            bytes_short: None,
        }
    }

    /// Whether the card lacked blocks, a record or their memory, or room for them is on its way: it is as it was.
    pub(crate) const fn is_shortage(&self) -> bool {
        matches!(
            self,
            Self::OutOfDeviceMemory
                | Self::PoolBlocksShort { .. }
                | Self::PoolShort { .. }
                | Self::RecordsShort { .. }
                | Self::StatePagesDry
                | Self::StepInFlight(_)
        )
    }

    /// **The class this refusal crosses as** (ADR-0069 step 1, the shared layer's one status map).
    pub(crate) const fn refusal_class(&self) -> RefusalClass {
        match self {
            Self::StaleGeneration { .. } => RefusalClass::StaleGeneration,
            Self::Identity(
                NvidiaIdentityDefect::SecurityContext | NvidiaIdentityDefect::Tenant,
            ) => RefusalClass::Denied,
            Self::NotAcceptingWork(_) => RefusalClass::Draining,
            // Retryable: what stands in the way is held by someone else, not wrong in the request.
            Self::StillHeld(_)
            | Self::StillHeldResource(_)
            | Self::DeviceAllocationLive { .. }
            | Self::DrafterLent { .. }
            | Self::OutOfDeviceMemory
            | Self::LoadPeakShort { .. }
            | Self::HostArenaShort { .. }
            | Self::ScratchShort { .. }
            | Self::PoolBlocksShort { .. }
            | Self::CardHeldElsewhere
            | Self::AllocationRowsFull
            | Self::VerifyLanesFull { .. }
            | Self::RecordsShort { .. }
            | Self::TowerRegionExhausted { .. }
            | Self::VerifyPassesPending { .. }
            | Self::VerifyStaged { .. }
            | Self::VerifyUndrafted { .. }
            | Self::StatePagesDry
            | Self::StagedRequestHolds
            | Self::SeatInUse(_)
            | Self::StepInFlight(_)
            | Self::ChainedPicksAbsent
            | Self::SeatIdsExhausted
            | Self::PoolShort { .. } => RefusalClass::Busy,
            Self::TicketCancelled(_) => RefusalClass::Cancelled,
            Self::VerifyNotPlanned => RefusalClass::Unsupported,
            Self::PrefillRowsPartial(_) | Self::BusyAfterEffect(_) => RefusalClass::Partial,
            Self::Driver { .. } => RefusalClass::DeviceLost,
            // a struct of a size or version this build does not define (AMD's class)
            Self::MalformedStruct(_) => RefusalClass::VersionMismatch,
            Self::UnknownHandle(_)
            | Self::Identity(
                NvidiaIdentityDefect::StructSize | NvidiaIdentityDefect::MissingIntent,
            )
            | Self::LifecycleOutOfOrder
            | Self::InvalidCall(_)
            | Self::Empty
            | Self::TooLarge
            | Self::AllocationBeyondCard
            | Self::SeatPoisoned
            | Self::NothingInFlight
            | Self::PlacementUnanswered(_)
            | Self::IdentityUnrepresentable(_)
            | Self::NotComputed(_)
            | Self::ModelManifest(_)
            | Self::ArtifactHashMismatch
            | Self::ModelChunkMismatch { .. }
            | Self::ModelLoadPoisoned
            | Self::OutOfRange
            | Self::DrafterImageGivenBack
            | Self::SpeechInputRefused(_)
            | Self::ImportMissed(_)
            | Self::PoolNeverHolds(_)
            | Self::PoolPastTheAddressable { .. } => RefusalClass::Invalid,
        }
    }

    /// The status this refusal crosses the boundary as: its class's.
    pub(crate) const fn status(&self) -> Status {
        self.refusal_class().status()
    }
}

impl NvidiaRefusal {
    /// The status this refusal crosses the boundary as, leaving the reason on the device the word resolved
    /// (`get_refusal_reason`).
    pub(crate) fn cross(&self) -> Status {
        crate::plugin::reason::note(self);
        self.status()
    }
}

/// **What a refusal met inside a step's body records** ([`NvidiaRefusal::BusyAfterEffect`], `PARTIAL` whichever): the
/// sentence the same refusal writes on its own road, so the host reads a body's answer as it reads an admission's.
///
/// **What a seat's position reads after a body's `PARTIAL`**, on every road that answers one (`decode_then`, `prefill`,
/// `enqueue_rows`, `enqueue_chained`, `verify_kinds`, and group 31's `prefill_rows` and `prefill_mixed`). On
/// `enqueue_rows` where the step is left on the card, and on `enqueue_chained`, the enqueue word answers `OK` and the
/// `PARTIAL` comes from the collect (`collect_step`, `collect_step_greedy`); the seats read as below when the collect
/// answers. Where `enqueue_rows` runs the step at once (it cannot defer, or the step passes its pass rows), the enqueue
/// word itself answers the `PARTIAL`. A word cut into several passes (a `decode_then` past its pass rows, the lone
/// prompt's chunks, a group 31 group wider than a pass) has run its earlier passes on the card, the drafter following
/// them: the word had effects, and every seat the refused `run` named still reads 0.
/// - every seat the refused `run` named reads position 0: `run` resets each to zero held and drops its image, so the
///   host's next step for it starts at position zero;
/// - nothing of the refused pass ran on the card: a pass takes its state pages and blocks before its launch (the page in
///   `write_rows` through `page_for`, before `launch_pass`, in `engine.rs`; the mixed pass's in `engine/runs.rs` and
///   verify's in `engine/verify.rs`, each ahead of its launch);
/// - group 31 runs its groups in order, one `run` each: the seats of groups that ran before the refused one keep their
///   committed positions, and only the refused group's seats read 0 (a wide group refused at its own prompt admission
///   after an earlier group ran crosses as `PrefillRowsPartial` instead, and its seats keep their old positions);
/// - the state-pages wait ([`AfterEffect::StatePages`]) can meet only a seat's first page take, since a seat keeps its
///   page once taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AfterEffect {
    /// **The room road's record**: `pool_room_short: <what> bytes_short=<N>`, group 39 `MEMORY`, `N` the bytes the source
    /// names short (the blocks short times a block's bytes, the shared manager's sentence's). **Where the engine names no
    /// count** (a card that answered no room, `OutOfDeviceMemory`), `N` is a floor, one block's bytes: what the step lacks
    /// at least.
    Room {
        what: &'static str,
        bytes_short: u64,
    },
    /// **The records road's record**: `records-short bytes=<N> need=<state|ring>`, group 39 `MEMORY`, `N` at least 1, as
    /// [`NvidiaRefusal::RecordsShort`] writes it.
    Records { bytes: u64, need: &'static str },
    /// **A wait on a slot**: every state page held by an acquired seat, the acquire contract's whole sentence
    /// (`state-pages: every slot of the pool is held by an acquired seat`, as [`NvidiaRefusal::StatePagesDry`] writes it),
    /// group 39 `OTHER`: no room cures it, nothing is given for it.
    StatePages,
    /// **A wait on the staged request** met where a step takes a seat's first state page: the room the page lacks is held
    /// by the live tiered request and nothing idle could give it (`staged-request: the staged request holds the room`, as
    /// [`NvidiaRefusal::StagedRequestHolds`] writes it), group 39 `OTHER`: nothing is given for it.
    StagedRequest,
    /// Any other `BUSY` met inside the body: `busy-after-effect=busy: ...`, group 39 `OTHER`.
    Busy,
}

impl fmt::Display for AfterEffect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Room { what, bytes_short } => {
                write!(
                    formatter,
                    "pool_room_short: {what} bytes_short={bytes_short}"
                )
            }
            Self::Records { bytes, need } => {
                fmt::Display::fmt(&NvidiaRefusal::RecordsShort { bytes, need }, formatter)
            }
            Self::StatePages => fmt::Display::fmt(&NvidiaRefusal::StatePagesDry, formatter),
            Self::StagedRequest => fmt::Display::fmt(&NvidiaRefusal::StagedRequestHolds, formatter),
            Self::Busy => formatter
                .write_str("busy-after-effect=busy: a step's seats moved before the refusal"),
        }
    }
}

impl fmt::Display for NvidiaRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownHandle(kind) => write!(formatter, "unknown {} handle", kind.name()),
            Self::StaleGeneration { expected, observed } => write!(
                formatter,
                "handle of generation {observed}, live generation is {expected}"
            ),
            Self::Identity(defect) => write!(formatter, "submit identity: {defect:?}"),
            Self::NotAcceptingWork(phase) => write!(formatter, "not accepting work in {phase}"),
            Self::LifecycleOutOfOrder => formatter.write_str("lifecycle transition out of order"),
            Self::StillHeld(kind) => write!(formatter, "{} is still held", kind.name()),
            Self::DeviceAllocationLive {
                allocation,
                bytes,
                live,
            } => write!(
                formatter,
                "live allocations on the device: {live}; the first is allocation {allocation:#x} of {bytes} bytes"
            ),
            Self::DrafterLent { target } => {
                write!(formatter, "the drafter is lent to target model {target:#x}")
            }
            Self::StillHeldResource(resource) => {
                write!(formatter, "a {resource:?} is still outstanding")
            }
            Self::MalformedStruct(name) => write!(formatter, "malformed struct: {name}"),
            Self::InvalidCall(why) => write!(formatter, "invalid call: {why}"),
            Self::Empty => formatter.write_str("a zero-length request"),
            Self::TooLarge => formatter.write_str("the range is past what the allocation holds"),
            Self::OutOfDeviceMemory => formatter.write_str("the card has no room for it"),
            Self::SpeechInputRefused(sentence) => formatter.write_str(sentence),
            Self::ImportMissed(why) => write!(formatter, "import-missed: {why}"),
            Self::PoolBlocksShort { bytes_short } => {
                write!(formatter, "the card has no room for it: bytes_short={bytes_short}")
            }
            Self::AllocationBeyondCard => {
                formatter.write_str("the allocation is larger than the card holds")
            }
            Self::CardHeldElsewhere => formatter.write_str("the card is held by another opener"),
            Self::NothingInFlight => formatter.write_str("nothing of this backend is in flight"),
            Self::AllocationRowsFull => formatter.write_str("every allocation row is live"),
            Self::IdentityUnrepresentable(gap) => {
                write!(
                    formatter,
                    "the PCI address does not fit the report: {gap:?}"
                )
            }
            Self::PlacementUnanswered(why) => write!(formatter, "no placement figure: {why}"),
            Self::NotComputed(why) => write!(formatter, "not computed by this backend: {why}"),
            Self::VerifyNotPlanned => {
                formatter.write_str("speculative verify was not planned (verify-lanes 0)")
            }
            Self::VerifyLanesFull { lanes } => write!(
                formatter,
                "every one of the {lanes} verify lanes holds a pending run"
            ),
            Self::RecordsShort { bytes, need } => {
                write!(formatter, "records-short bytes={bytes} need={need}")
            }
            Self::TowerRegionExhausted { wanted, free } => write!(
                formatter,
                "tower-region-exhausted: the image needs {wanted} blocks of the region pool and {free} are free"
            ),
            Self::VerifyPassesPending { sets } => write!(
                formatter,
                "{sets} verify passes are waiting for their commits (VERIFY_SAVED_SETS)"
            ),
            Self::ModelManifest(why) => write!(formatter, "the model artifact: {why}"),
            Self::ArtifactHashMismatch => {
                formatter.write_str("a content address or digest does not match its bytes")
            }
            Self::ModelChunkMismatch { tensor, leaf } => {
                write!(
                    formatter,
                    "leaf {leaf} of tensor {tensor} does not match the manifest"
                )
            }
            Self::ModelLoadPoisoned => formatter.write_str("the model load was poisoned"),
            Self::OutOfRange => formatter.write_str("a byte range outside its arena"),
            Self::PrefillRowsPartial(why) => {
                write!(formatter, "a batched prefill failed after it began: {why}")
            }
            Self::BusyAfterEffect(effect) => effect.fmt(formatter),
            Self::VerifyStaged { seat } => write!(
                formatter,
                "the verify word waits: seat {seat} is staged from the disk tier and verifies no run"
            ),
            Self::VerifyUndrafted { seat } => write!(
                formatter,
                "the verify word waits: seat {seat} is promised undrafted and verifies no run"
            ),
            Self::StepInFlight(why) => write!(formatter, "a step is in flight: {why}"),
            Self::ChainedPicksAbsent => {
                formatter.write_str(tenta_device::plugin::repr::CHAINED_PICKS_ABSENT)
            }
            Self::SeatIdsExhausted => formatter.write_str("seat-ids: every id of the range is acquired"),
            Self::SeatPoisoned => formatter.write_str(
                "seat-poisoned: a compaction moved its blocks and its row could not be written; release it",
            ),
            Self::StatePagesDry => {
                formatter.write_str("state-pages: every slot of the pool is held by an acquired seat")
            }
            Self::StagedRequestHolds => formatter.write_str("staged-request: the staged request holds the room"),
            Self::SeatInUse(why) => write!(formatter, "the seat is in use: {why}"),
            Self::TicketCancelled(why) => write!(formatter, "the ticket was cancelled: {why}"),
            Self::DrafterImageGivenBack => formatter.write_str(
                "drafter-image-given-back: the drafter's sealed image was given back after its first attach wrote it \
                 to the card, so no copy is left to attach from; a detached drafter must be released and loaded again \
                 to attach again",
            ),
            Self::PoolShort { sentence, .. } | Self::PoolNeverHolds(sentence) => formatter.write_str(sentence),
            Self::LoadPeakShort {
                arena,
                beside,
                staging: 0,
                room,
            } => write!(
                formatter,
                "load_peak_short: the load's arena of {arena} bytes beside {beside} bytes of weights, working set and \
                 pool needs {} bytes of memory while it loads, and the card has {room} free",
                load_peak(*arena, *beside)
            ),
            Self::LoadPeakShort {
                arena,
                beside,
                staging,
                room,
            } => write!(
                formatter,
                "load_peak_short: the load's arena of {arena} bytes beside {beside} bytes of weights, working set, pool \
                 and gate|up staging ({staging} bytes of the streamed halves held until their partners arrive) needs {} \
                 bytes of memory while it loads, and the card has {room} free",
                load_peak(*arena, *beside)
            ),
            Self::HostArenaShort { bytes } => write!(
                formatter,
                "host_arena_short: the load's arena of {bytes} bytes could not be allocated in host memory"
            ),
            Self::ScratchShort { bytes, asked } => write!(
                formatter,
                "scratch_short: a run's scratch could not be allocated on the card bytes={bytes} asked={asked}"
            ),
            Self::PoolPastTheAddressable {
                named,
                blocks,
                most,
            } => write!(
                formatter,
                "pool_past_the_addressable_blocks: {named} is a pool of {blocks} blocks and this model's pool addresses \
                 at most {most}; a smaller window, fewer seats or a pool cut to what fits holds it"
            ),
            Self::Driver { call, code } => {
                write!(formatter, "{call} failed with CUDA error {code}")
            }
        }
    }
}

impl std::error::Error for NvidiaRefusal {}

pub(crate) type NvidiaResult<T> = Result<T, NvidiaRefusal>;
