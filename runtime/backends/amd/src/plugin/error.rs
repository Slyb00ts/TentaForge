// =============================================================================
// File: error.rs
// Description: Why this backend refused an ABI call, and the status that refusal crosses as.
// Example: AmdPluginRefusal::UnknownHandle(AmdHandleKind::Allocation).status()
// =============================================================================

//! Chapter 34 says a required operation may not answer a generic `Unsupported` once its path has
//! been activated, and chapter 3 says a refusal is structured rather than "probably not". Both are
//! properties of this file: every refusal this backend can produce is a variant here, every variant
//! maps to a status, and [`AmdPluginRefusal::status`] has no arm that can produce
//! [`Status::UNSUPPORTED`].
//!
//! `Unsupported` is not unreachable because nobody wrote it. It is unreachable because the registry
//! refuses a declaration whose group is missing *before* anything is called, so by the time a
//! function of this crate runs, the capability that admits it has already been checked.

use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::refusal::{
    BackendRefusal, PartAnswer, ReasonRule, RefusalClass, built_by_the_engine, out_of_memory,
    verify_error_class,
};
use tenta_device::plugin::status::Status;

/// Which kind of handle a refusal is about.
///
/// Named for its backend rather than `HandleKind`, and that is a decision rather than a spelling.
/// `runtime/backends/cpu` has an enum of the same shape whose members include queues, events,
/// executables and states — handles that backend issues and this one does not. Each is the closed
/// set of *one* backend's handles, so they are two concepts that happen to rhyme, and the duplicate
/// detector (`E137`) is right to refuse one name over both. A single handle-kind vocabulary would
/// have to live in `tenta-device` beside the handles themselves; that is a change to the ABI crate
/// and belongs to `TF-P02-011`/`TF-P02-030`, not to a backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AmdHandleKind {
    Backend,
    Device,
    Allocation,
    Queue,
    Event,
    Executable,
}

impl AmdHandleKind {
    /// The name this kind carries into a refusal.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Backend => "backend",
            Self::Device => "device",
            Self::Allocation => "allocation",
            Self::Queue => "queue",
            Self::Event => "event",
            Self::Executable => "executable",
        }
    }
}

/// What is wrong with a submission's identity.
///
/// Named rather than folded into one refusal, because the three are three different faults: a
/// struct this build cannot read, a submission that names no intent, and a submission belonging to
/// somebody else. A caller that gets one back can tell which of its own inputs to change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmissionDefect {
    /// `BackendSubmitIdentity` crossed with a size this build does not define.
    StructSize,
    /// The submission names no `SubmissionIntentId`, so there is nothing to be idempotent about.
    MissingIntent,
    /// The submission's security context is not the one this device was opened under.
    SecurityContext,
    /// The submission's tenant is not the one this device was opened under.
    Tenant,
}

impl std::fmt::Display for SubmissionDefect {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::StructSize => "its struct size is not this build's",
            Self::MissingIntent => "it names no submission intent",
            Self::SecurityContext => "another security context",
            Self::Tenant => "another tenant",
        })
    }
}

/// Why an open device handle has no opened identity to report (ADR-0031).
///
/// An ordinary definite refusal, crossing as `Status::INVALID`: no fence, no worker retirement, and a
/// later call on the same handle may succeed. It is never evidence about the handle, the context or
/// the hardware; it means only that no report was produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdentityUnavailable {
    /// No native context is retained. The producer reads the retained context only and never opens
    /// one to answer.
    NoRetainedContext,
    /// The retained, validated BDF has a PCI domain wider than the 16 bits report version 1
    /// encodes. It is not truncated.
    DomainNotRepresentable,
}

impl std::fmt::Display for IdentityUnavailable {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::NoRetainedContext => "no native context is retained for this process",
            Self::DomainNotRepresentable => {
                "the retained PCI domain is wider than the version 1 report encodes"
            }
        })
    }
}

/// Which invariant of the retained context an opened identity request found broken (ADR-0031).
///
/// Every one crosses as `Status::DEVICE_LOST`, which fences the host adapter: the context this
/// process holds is not the one it validated at open, so nothing it says about the card is used.
/// The numbers carried are values this process read from the kernel; none is a remembered constant
/// and none is reported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdentityInconsistency {
    /// The retained context's KFD `gpu_id` is not the value recorded when the handle was opened.
    ContextIsNotTheOpenedDevice { opened: u64, context: u64 },
    /// The retained profile does not record its render node as belonging to its BDF.
    RenderNodeNotBdf,
    /// The retained BDF is not a canonical PCI address.
    MalformedRetainedBdf,
    /// The topology's `domain` or `location_id` is not the encoding of the retained BDF.
    TopologyAddressDisagreesWithBdf { domain: u32, location: u32 },
}

impl std::fmt::Display for IdentityInconsistency {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ContextIsNotTheOpenedDevice { opened, context } => write!(
                formatter,
                "the retained context has gpu_id {context}, and the handle was opened on {opened}"
            ),
            Self::RenderNodeNotBdf => {
                formatter.write_str("the retained render node does not belong to its BDF")
            }
            Self::MalformedRetainedBdf => {
                formatter.write_str("the retained BDF is not a canonical PCI address")
            }
            Self::TopologyAddressDisagreesWithBdf { domain, location } => write!(
                formatter,
                "the topology reports domain {domain} and location {location}, which is not the \
                 retained BDF"
            ),
        }
    }
}

/// Why this backend refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AmdPluginRefusal {
    /// The phase does not serve a call of this kind. This is the draining gate.
    NotAcceptingWork(LifecyclePhase),
    /// A struct crossed with a size or a version this build does not define.
    MalformedStruct(&'static str),
    /// The security envelope did not carry a context and a tenant.
    MissingIdentity,
    /// The event names work that is already finished, so there is nothing to stop.
    ///
    /// Not `UNSUPPORTED`: `cancel_event` is a function of a group this backend offers, and chapter
    /// 34 refuses a required operation that answers "unsupported" once its path is live. The
    /// request was well formed and the answer is that it cannot apply to this event.
    NothingToCancel,
    /// A submission's identity is not one this device may run.
    ///
    /// Separate from [`Self::MissingIdentity`], which is about a *device's* envelope: this is about
    /// the envelope a submission carries, compared against the one the device was opened under.
    /// Chapter 34's single-context rule is what makes the comparison an equality rather than a
    /// membership test.
    SubmissionIdentity(SubmissionDefect),
    /// A second security context asked for a device while another one already holds this process.
    ///
    /// This exposure declares `ExecutionIsolationCapabilities::single_context`, and that is not a
    /// formality: KFD gives one address space to the whole process, whichever card is opened, so
    /// two devices opened under two contexts would share every allocation's addressing. Invariant 18
    /// says the context survives every handle resolution; here the only way to keep that true is to
    /// refuse the second context rather than to resolve its handles inside the first one's space.
    CrossContext { open: u64, asked: u64 },
    /// The handle belongs to an incarnation that is gone.
    StaleGeneration { expected: u64, observed: u64 },
    /// No such handle in this incarnation.
    UnknownHandle(AmdHandleKind),
    /// Something of this kind is still outstanding.
    StillHeld(AmdHandleKind),
    /// The lifecycle was asked to move somewhere it cannot move to from here.
    ///
    /// `Status::INVALID`, not `Status::BUSY`, and the difference is what a caller does next. `BUSY`
    /// is the ABI's *something is still live, ask again* — the status an unload with an outstanding
    /// lease lands on — and a caller is meant to wait and retry it. An out-of-order transition never
    /// becomes legal by waiting: the same call fails identically a millisecond or an hour later, and
    /// what is unusable is the phase the call named. That is what `INVALID` says, and `BUSY` stays
    /// where it is true, on [`AmdPluginRefusal::StillHeld`], whose condition does clear.
    LifecycleOutOfOrder,
    /// The caller named a physical device this host does not run work on.
    ///
    /// Not a fallback to the other card. `ADR-0003` records that the first R9700 of this host
    /// faults, and the environment names which of the two is the one work runs on; a call that asks
    /// for the other one is answered with a refusal rather than quietly served by the wrong silicon.
    WrongPhysicalDevice { asked: u64, running: u64 },
    /// The request does not fit the declared limits.
    BeyondDeclaredLimit { asked: u64, limit: u64 },
    /// A range does not lie inside the allocation it names.
    RangeOutsideAllocation { offset: u64, length: u64, size: u64 },
    /// A request kind crossed with a code this build does not define.
    ///
    /// Never a default. Chapter 34 and this card both say an unknown kind is an error, and the one
    /// place a bare integer crosses this backend's ABI surface is `residency`.
    UnknownRequestKind { subject: &'static str, raw: u32 },
    /// A region's artifact hash did not match the artifact payload digest or schema.
    ArtifactHashMismatch,
    /// A bind was asked to carry an exact requirement, which chapter 22 forbids.
    BindCarriesExactRequirement,
    /// An execute was attempted on an executable that has not been bound to a constraint.
    ExecutableNotBound,
    /// An execute was attempted without exact preconditions or publication contracts.
    ExecuteWithoutPreconditions,
    /// An execute repeats a submission whose completion the caller already waited on.
    ///
    /// The replay record of an execution is kept until its event is waited on, and then dropped;
    /// what stays is the highest submission intent observed per incarnation and recovery domain.
    /// A later execute at or below it is this refusal, never a second run: ADR-0018 forbids any
    /// expiry that would let a repeated identity take effect twice. `BUSY`, the status the host
    /// adapter answers for exactly this case — a terminal duplicate — in both hosting modes.
    ExecutionAlreadyObserved { intent: u64 },
    /// The device, the driver or the kernel refused. The message is the one the UAPI produced.
    Device(String),
    /// An open device handle has no opened identity to report (ADR-0031); see
    /// [`IdentityUnavailable`].
    OpenedIdentityUnavailable(IdentityUnavailable),
    /// A placement question this backend has no answer to (ADR-0039): a shape neither engine runs,
    /// a prefill chunk it does not cut, an encoding pair no reader of its reads, or a memory
    /// counter the card does not expose. `INVALID`, unfenced: a figure this backend does not know
    /// is refused, never defaulted.
    PlacementUnanswered(String),
    /// The retained context broke an invariant the opened identity rests on (ADR-0031); see
    /// [`IdentityInconsistency`].
    OpenedIdentityInconsistent(IdentityInconsistency),
    /// A step payload did not carry the framing ADR-0034 fixes.
    ///
    /// Separate from [`Self::MalformedStruct`], which crosses as `VERSION_MISMATCH` because it is
    /// about a struct whose *size or version* this build does not define. A payload with the wrong
    /// magic, a zero token count or a length that is not `16 + 4n` is a well-formed call carrying
    /// bytes this backend cannot read as a step, which is `INVALID`.
    MalformedStepPayload(&'static str),
    /// **A step's run the caller named wrong, refused before any effect** (`kernels::schedule::StepRefused`): one
    /// starting past what its seat holds, or reading a window its rings dropped. `INVALID`: nothing ran and no block
    /// moved, so one bad request never fences the card.
    StepRefused(String),
    /// A step names positions the seat's window does not hold.
    PositionOutsideWindow {
        first: u64,
        count: usize,
        window: u64,
    },
    /// This executable's device holds no model to run the step on, or holds more than one.
    ///
    /// ABI 10 has no way to name a model in a bind or an execute, so Stage 1's rule is that an
    /// execute uses the one resident model of its executable's device and refuses when there is not
    /// exactly one. ADR-0034's Stage 2 adds `bind_model` and this refusal's second arm goes with it.
    NoResidentModel(&'static str),
    /// A truncation asked a seat of a recurrent engine to keep fewer positions than it holds.
    ///
    /// The recurrent state and the convolution window fold every position the seat ever took, so
    /// the positions above `asked` cannot be taken out of them; keeping the cache's first `asked`
    /// positions beside a state that still holds the rest would answer a continuation of text the
    /// caller believes is gone. Truncating to zero, which clears the state, and to what the seat
    /// already holds, which changes nothing, are the two answers that are true.
    RecurrentSeatCannotRewind { seat: u32, asked: u64, holds: u64 },
    /// A model load named a card other than the one the retained context opened (ADR-0034 D-4).
    ///
    /// Two independently produced numbers: `asked` is read out of the device record `open_device`
    /// wrote, and `opened` is the `gpu_id` of the context this backend retained. The PCI address is
    /// printed because that is what an operator reads, and it is **never compared** (ADR-0030).
    ModelOnAnotherCard {
        asked: u64,
        opened: u64,
        opened_bdf: String,
    },
    /// The process's one KFD event page is on a card other than the one this load would run on.
    EventPageOnAnotherCard { page: String, model: String },
    /// A manifest, its metadata or the plan built from it was refused.
    ModelManifest(String),
    /// A load session was poisoned by an earlier semantic refusal and may only be aborted.
    ModelLoadPoisoned,
    /// ADR-0035: one leaf of a weights write is not the leaf the manifest declares for that range,
    /// or the write does not lie on the tensor's leaf grid. Names the tensor and the leaf.
    ModelChunkMismatch { tensor: String, leaf: u64 },
    /// ADR-0040: the model does not fit the tiers a host set on its load, a load's tiers arrived
    /// too late or twice, or the spill directory refused the backend's unnamed file. `INVALID`: the
    /// sentence names every figure, and nothing was placed.
    WeightTiers(String),
    /// ABI 66 group 46: a load's disk directory arrived after its first write or twice, or the
    /// directory refused the backend's unnamed file. `INVALID`: the sentence names the directory
    /// and why, nothing was made, and no other directory is tried.
    DiskDirectory(String),
    /// A load whose engine the card cannot hold: an allocation of its cut, its working set, its
    /// weights or its declared cache pool was answered `ENOMEM` by the driver (a whole pool of more
    /// seats and positions than the card holds beside the weights, for one). `INVALID`: the load
    /// is refused with the sentence naming what did not fit, and nothing on the card is fenced; what
    /// the driver may have taken stays charged with the card's retention owner (ADR-0032).
    LoadDoesNotFit(String),
    /// ADR-0037: the prefix store's budget was asked to change while it holds parked prefixes.
    ///
    /// `BUSY`: the condition clears once the serving core drops or reads back what it parked. The
    /// store is not reopened under it, because reopening drops the bytes of handles whose records
    /// the core still owns.
    PrefixesParked { bytes: u64 },
    /// ABI 27 group 29 (ADR-0053): `set_snapshot_budget` while the snapshot store holds pages of
    /// live prefix handles, whose records the serving core owns. `BUSY`, as
    /// [`Self::PrefixesParked`].
    SnapshotsHeld { pages: usize },
    /// ADR-0043: an `encode` named a seat that holds positions — some request's state, or a
    /// prefix the serving core keeps warm in it.
    ///
    /// `BUSY`, the same retryable class as [`Self::PrefixesParked`] (TF-P02-079 review M2): the
    /// seat is not the caller's scratch right now, another empty seat or the same seat once it is
    /// released serves the word, and nothing was run.
    EncodeSeatHeld { blocks: usize },
    /// ADR-0043 under the one byte budget (ABI 50 `POOL_ONE_BUDGET`): an `encode` whose widest pass
    /// the model's budget could hold but the card cannot back now, because other workspaces on the
    /// card hold the room (`resident::encode_reservation_refusal`; a pass the budget can never
    /// hold is `EncodeRefused`). `BUSY`: asked before any pass runs, so nothing ran, the seat is
    /// given back and nothing is held; a pass elsewhere on the card that ends gives its room back.
    /// The device's group 39 record names it a memory reason, never a held seat.
    EncodeRoomShort(String),
    /// **An import's image the card's room cannot place now** (groups 30 and 44, a host key/value
    /// store): the card cannot hold its keep tail, or the store its leading blocks, beside the card's
    /// other workspaces; nothing is taken, and the detail names `bytes_short`, what the host spills
    /// from the card's other seats before it asks again. A memory reason, never a held seat.
    ImportRoomShort(String),
    /// **An import that missed for a reason no room cures** (groups 28, 30, 43 and 44): an image
    /// whose header is not this model's layout for the positions named, a length that is not that
    /// layout's, a handle the asking scope holds no prefix under, a model or a card that shares no
    /// such image, a card that refused its part, a state pool with no free slot. Only ever recorded
    /// (group 39, the fixed code `OTHER`, so a host never reads it as the room a `BUSY` waits for):
    /// the word answers its miss (`OK` 0, a group 43 answer with no positions, or a group 44 move
    /// `FAILED` with the code `INVALID`, which its class is).
    ImportMissed(String),
    /// **A group 43 query's zero: the seat moves as no image now** (`export_seat` with
    /// `image_bytes` 0 answering length 0): the reason is the card's or the model's
    /// (`holds-store-blocks`, `no-state-page`, `verify-pending`, `rows-not-plain`, `blocks-short`,
    /// `no-positions`, `member`, `cards-past-limit`, `cards-differ`, `range`,
    /// `past-max-image-bytes`). Only ever recorded (group 39, the fixed
    /// code `OTHER`, so the host never reads it as room), so the query leaves its own record and not
    /// an earlier word's; the word answers `OK` 0.
    SeatImageNone(&'static str),
    /// **An import whose image the model can never hold** (groups 30, 43 and 44,
    /// [`crate::kernels::schedule::ImportFit`]): its blocks are more than the card's budget (`P`, or the
    /// model's `@budget` below it) less what the model cannot give, plus every slot of its host store,
    /// could hold with every other holding of the model gone. No wait, spill or export makes room for
    /// it, so it is never a memory reason: recorded with the fixed code `OTHER` (the detail
    /// `import-never-fits: image_blocks=.. can_hold=.. budget=.. fixed=.. store=..`), answered as a
    /// miss by group 30 and group 43 and by group 44 as a move that answers `FAILED` (landed 0, the
    /// record noted at its poll), nothing moved. Its class is `INVALID`, which a `FAILED` move's code
    /// is.
    ImportNeverFits(String),
    /// **An import or an attach into a seat that is not empty** (groups 28, 30, 43 and 44: blocks
    /// held, a verify waiting, a position map that is not plain): the caller's error, `INVALID` and
    /// never fenced, recorded with the fixed code `OTHER`; nothing was taken.
    ImportIntoHeldSeat(String),
    /// **A group 44 word naming a ticket no move of this model answers to now** (ABI 54): an unknown
    /// ticket (`transfer-unknown-ticket: ..`), or an import window collected before its chain's first
    /// (`transfer-window-out-of-order: ..`, a ticket still live); the record lets the host tell the
    /// two apart.
    /// The caller's error, `INVALID`, recorded with the fixed code `OTHER` so the two are told apart;
    /// nothing changed.
    TransferTicket(String),
    /// **A step's mapping the pool cannot hold now** (a host store's card full past what spills
    /// free): nothing mapped, the detail naming `bytes_short`; asked again once room is made. A
    /// memory reason, never the request's fault.
    PoolRoomShort(String),
    /// **A broken invariant of the shared pool manager** (ADR-0069 2b-A, `PoolRefusal::Fault`: a
    /// copy job still pending at a re-cut): the engine's own fault, by name. `INVALID`, as the
    /// closed class set has no internal class and it is no fence (no device was lost), recorded with
    /// the fixed code `OTHER`, so no host road reads it as a pool that can never hold a claim. AMD's
    /// arenas never move, so AMD never answers it.
    PoolFault(String),
    /// **The rows of a verify have room without the drafts of `runs` of its runs** (NemoChonk Nano's pair, whose verifies wait in
    /// memory that the seats leave): `BUSY`, recorded in group 39 (code `MEMORY`) as `records-short bytes=<N> need=shadow
    /// shadows_short=<runs>`. The host offers the round once more with so many runs cut to their first token, a plain round where
    /// that is all of them. `bytes` is what a wider room lacks and seats whose request is over or prefix handles hold: the host
    /// has them give it. Zero says that they do not hold as much, so that nothing they give would help.
    VerifyRowsShort {
        /// The runs of several tokens past the room.
        runs: usize,
        /// The bytes a wider room lacks, over all cards.
        bytes: u64,
    },
    /// **A record of `P` a seat needs could not be had** (the memory contract's C2, NVIDIA's
    /// `RecordsShort`'s format): the one byte budget held no record of `bytes` for it. `BUSY`,
    /// recorded in group 39 (code `MEMORY`) as `records-short bytes=<N> need=<need>`, so the host's
    /// room road reads the bytes short. Today it is only recorded: an `acquire_seat` that answers
    /// `EXHAUSTED_STATE_PAGES` for a state record the budget could not back (`need=state`) leaves it
    /// on its device and answers `OK`.
    RecordsShort {
        /// The record's bytes the budget could not back.
        bytes: u64,
        /// What the record was for (`state`).
        need: &'static str,
    },
    /// ABI 20 `attach_drafter` (TF-P02-021): a drafter attaches while every seat of its target
    /// holds no positions, because a seat's drafter context starts at the seat's position zero.
    /// `BUSY`: the same call succeeds once the seats are released.
    DrafterSeatsHeld,
    /// ABI 20 `attach_drafter` (TF-P02-104, 2026-11-20): a drafter split over a target's tensor group
    /// and detached from it is kept, rank by rank, in that target's cards, so it attaches again to that
    /// target alone. `INVALID`: no wait makes it attach to another target; its owner releases it and
    /// loads it again.
    DrafterSplitStaysWithItsGroup,
    /// ABI 20 `attach_drafter` (TF-P02-104, 2026-11-20): the drafter's image was given back with the
    /// target that held it (a target released while it held the drafter, attached or kept detached).
    /// `INVALID`: the drafter holds nothing to attach until it is released and loaded again.
    DrafterImageGivenBack,
    /// ADR-0043: an `encode` refused before any of its passes reached the card — an input past
    /// what one pass holds, a mean over a prompt longer than one pass, a selection the model's head
    /// cannot answer (TF-P02-079 review MEDIUM-2) — by the plugin's own admission or by the engine.
    ///
    /// `INVALID`, unfenced: the request is the caller's to change, nothing was submitted, and the
    /// card is as it was. An engine refusal crossed as `DEVICE_LOST` until this variant, which a
    /// host treats as a lost device and fences on. The engine marks its refusals with
    /// [`crate::kernels::schedule::PassRefused`]; any other error of the word still crosses as the
    /// device's.
    EncodeRefused(String),
    /// **ABI 54 group 44:** a word named a seat or a handle a transfer in flight holds, a region a
    /// transfer names, or a model with every transfer slot in flight. `BUSY`, nothing changed: the
    /// transfer's collect ends it.
    TransferPending(String),
    /// ABI 20 group 22: a word named a seat whose verify is waiting for its commit.
    ///
    /// `BUSY`: the seat's cache holds positions its state may not keep, and only `commit_verified`
    /// or the seat's release ends that; nothing was run.
    VerifyPending { slot: u32 },
    /// **ABI 41 group 38:** a seat could not take its recurrent state, because every page of the
    /// state pool is held (`state pages`, the seat-lifecycle pool code 3). `BUSY`, nothing taken: a
    /// seat retired, or a request finished elsewhere, gives a page back.
    StatePagesDry(String),
    /// **ABI 41 group 38: an acquire found every slot of the state pool held by an acquired seat**
    /// (the explicit `acquire_seat`, which answers `OK` with `EXHAUSTED_STATE_PAGES` and records it,
    /// and a word's implicit acquire, refused `BUSY` with it). Recorded with the fixed code `OTHER`,
    /// spelled `state-pages: every slot of the pool is held by an acquired seat`: the host sends an
    /// acquire only when no acquired seat of the model is idle, so no room it could give buys a slot,
    /// and it reads the record as a wait.
    StateSlotsHeld,
    /// **ABI 41 group 38: an acquire found every id of the workspace's range acquired** (answered
    /// `OK` with `EXHAUSTED_SEAT_IDS`, and recorded): the fixed code `OTHER`, spelled `seat-ids: every
    /// id of the range is acquired`, NVIDIA's sentence too. `BUSY` where it crosses.
    SeatIdsFull,
    /// **ABI 41 group 38:** `retire_seat` named a seat that still holds blocks, folded positions or
    /// a verify; `BUSY`, nothing changed (the host ends those first).
    SeatInUse(String),
    /// A verify the engine has no room for while other seats' verifies wait for their commits.
    VerifyRoomHeld(String),
    /// **A verify run of more than one token on a seat promised undrafted** (the shared
    /// `SeatPool::store_promise_drafts`, NVIDIA's `VerifyUndrafted`): `P` holds no verify shadow for it. The ordinary
    /// `BUSY`, nothing taken, recorded OTHER (no record is short, so no host gives a seat for it): the host steps the
    /// run's tokens plain.
    VerifyUndrafted { seat: usize },
    /// **The block table refused** (ADR-0052): a write into a shared, frozen block, a truncation
    /// keeping part of one, or a pool with no free block for a step's claim. Nothing reached the
    /// card for the refused claim; it is the caller's state that is wrong, not the device, so it
    /// crosses as `INVALID` and fences nothing.
    CacheRefused(String),
    /// ABI 20 group 22: a verify or a commit refused before anything reached the card — a run the
    /// seat's state cannot continue, a commit with nothing to commit or more positions than were
    /// verified. `INVALID`, unfenced: the call is the caller's to change.
    VerifyRefused(String),
    /// ABI 20 `draft` (TF-P02-021): the drafter's pass did not run on the card. The drafter is
    /// given back to its owner and the target is untouched; its requests take prompt lookup.
    DraftPassFailed(String),
    /// ABI 30 group 31 `prefill_rows` (ADR-0058 amendment): the call failed after one of its
    /// groups or chunks ran, so some seat moved. `PARTIAL`: the host abandons every seat the call
    /// named. A call refused before any of them ran answers its refusal instead (an ordinary `BUSY`
    /// for a room shortfall).
    PrefillRowsPartial(String),
    /// **A prompt word that failed after one of its passes was written** (an `execute` of a prompt
    /// of several passes, or one chunk of a `prefill_rows` call): the seat's cache, state and folds
    /// moved, so whatever the later pass refused with, the word answers `PARTIAL`, never the
    /// ordinary `BUSY` that promises nothing moved; the host abandons the seat
    /// (`kernels::schedule::PromptPassesWritten`). A lost device stays `DEVICE_LOST`.
    PromptPartial(String),
    /// ABI 21 group 23: a `span_model` refused before it changed anything, or a word a spanned
    /// model does not offer in this build (a drafter, a prefix store, an encode). `INVALID`.
    SpanRefused(String),
    /// ABI 21 group 23: a stage of a spanned model failed part way through a word, so the stages
    /// no longer hold one state. **The whole model is fenced**: every later word on it answers
    /// this, `DEVICE_LOST`, until it is released.
    SpannedModelFenced(String),
    /// ABI 22 group 24: a `set_precision_plan` refused before it changed anything — after the
    /// load's first write, or a second plan. `INVALID`. (A required role this backend does not
    /// compute is not this refusal: it crosses as `UNSUPPORTED`, ADR-0050.)
    PrecisionRefused(String),
    /// ABI 31 group 32 (ADR-0060, TF-P02-129): a speech word or a step on a Whisper model refused
    /// before any work — a window of another shape, a seat with no cross region, a word or a road
    /// the Whisper engine has no part for. `INVALID`, unfenced: nothing moved.
    SpeechRefused(String),
    /// A speech or vision word refused for the caller's own input (a voice's id that no kernel
    /// word holds, image rows past the region's bound). `INVALID`, unfenced, and its group 39
    /// code is `OTHER` by [`ReasonRule::Fixed`]: the sentence may carry the words "does not fit"
    /// or "exceed", which the word rules would read as the room a `BUSY` waits for. Same sentence
    /// as [`Self::SpeechRefused`].
    SpeechInputRefused(String),
    /// ABI 31 group 32: `encode_features` on a seat that holds a cross region (the host drops it
    /// first). `BUSY`, unfenced: nothing moved.
    SpeechSeatHeld(String),
    /// ABI 36 group 35 (ADR-0064) and ABI 44 group 41: an `enqueue_*` on a model that already holds
    /// the tickets it can (one plain step, or two chained greedy rounds), or a chained round that
    /// cannot be queued now (an engine that chains none, a seat or a pass that would make the host
    /// wait for the card). `BUSY`, unfenced: nothing moved, and it may be retried after a collect.
    StepInFlight(&'static str),
    /// ABI 44 group 41: a chained greedy round that cannot be queued now, naming the rule that
    /// refused it (and the card of a tensor group that did). `BUSY`, unfenced: nothing moved, the
    /// host runs the round unchained. Recorded as the device's last reason (ABI 42 group 39), so a
    /// refused round names its cause.
    ChainedRoundBusy(String),
    /// ABI 70 group 41: `enqueue_step_picks` with a sampled step on a model whose engine draws no
    /// chained sampled pick. `BUSY`, unfenced: nothing moved. Recorded as the whole sentence
    /// [`tenta_device::plugin::repr::CHAINED_PICKS_ABSENT`], which the host reads once and then
    /// runs this model's sampled rounds unchained without asking again.
    ChainedPicksAbsent,
}

/// **A refusal carried through an engine's `io::Error`** (a tensor group's or a span's word answered
/// inside a seat word whose road is an `io::Result`): [`device_refusal`] answers it as it was, so a
/// group's ordinary `BUSY` is not read as the device's loss.
impl std::error::Error for AmdPluginRefusal {}

impl AmdPluginRefusal {
    /// The status this refusal crosses as: its class's ([`Self::refusal_class`],
    /// `tenta_device::plugin::refusal::RefusalClass::status`, the one status map).
    ///
    /// # The ordinary `BUSY` (ADR-0023) of a step, prefill or verify word
    ///
    /// The contract is the shared class's (`RefusalClass::Busy`: done with no effect, retried bit
    /// for bit). What this backend leaves after one, and keeps from happening before one:
    ///
    /// * **What may stay done after one**, each moving no bit of any row: the earlier words' work
    ///   settled at the word's start (`settle_in_flight`); state pages taken, zeroed, for earlier
    ///   seats of the word before a later one found the pool dry (`StatePagesDry`); the card's room
    ///   made (`card_room_for`: whole key/value extents backed, blocks of the asking and of other
    ///   seats copied to the host store, their copies finished before any table row is rewritten,
    ///   spill jobs started or waited on for at most `STEP_SPILL_WAIT`); blocks mapped through their
    ///   reach for the rows of a batched step or verify mapped before a later row's mapping was
    ///   refused, and for every seat of a pass a tensor group rehearsed (`ScheduleEngine::rehearse`),
    ///   which a retry maps again as nothing new and an image or a park reads past
    ///   (`seat_image_part`, `admit_parked_seat` count the blocks of the positions); verify shadows
    ///   given back with their records kept mapped as spares; drafts run ahead stored
    ///   (`settle_ahead`); a draft's draw overwritten (`set_draw`) and its ask noted
    ///   (`note_draft_asked`, idempotent).
    /// * **What never happens before one**: no key, value or recurrent state is written, no fold is
    ///   settled and no seat's position advances, no drafter ring is taken or appended to, no seat
    ///   is left verify-pending, no chained ticket is minted, and no seat's state is cleared (a pass
    ///   starting a sequence clears it after its last block mapping, `clear_at_submission`).
    /// * **Where a word cannot keep that, it answers otherwise**: a prompt of several passes makes
    ///   its whole reach's room before its first pass, and a failure after a written pass is
    ///   [`Self::PromptPartial`] (`RefusalClass::after_a_written_part`); a `prefill_rows` call after
    ///   a group or chunk ran is [`Self::PrefillRowsPartial`] (`RefusalClass::of_a_word_over_parts`);
    ///   a tensor group rehearses a pass that may take room on every rank before any rank meets
    ///   (`plugin::tensor`), so a shortfall on one rank is the group's `BUSY` (no row moved on any
    ///   rank; the ranks that rehearsed keep their mapped rows, spills and backed extents, so the
    ///   ranks' room figures may differ until the retry), and a failure once the ranks met fences
    ///   the model.
    ///
    /// A terminal `BUSY` (a repeated execution already observed, ADR-0023) is a separate class,
    /// `RefusalClass::TerminalBusy`, and never retried.
    #[must_use]
    pub const fn status(&self) -> Status {
        self.refusal_class().status()
    }

    /// **The class of this refusal**, the fact the shared layer maps to its status.
    ///
    /// Deliberately total and deliberately without an `Unsupported` arm; the structural test
    /// `no_refusal_of_this_backend_crosses_as_unsupported` is what keeps that true when a variant is
    /// added.
    #[must_use]
    pub const fn refusal_class(&self) -> RefusalClass {
        match self {
            Self::NotAcceptingWork(_) => RefusalClass::Draining,
            Self::MalformedStruct(_) => RefusalClass::VersionMismatch,
            Self::MissingIdentity | Self::CrossContext { .. } | Self::SubmissionIdentity(_) => {
                RefusalClass::Denied
            }
            Self::StaleGeneration { .. } => RefusalClass::StaleGeneration,
            Self::UnknownHandle(_)
            | Self::WrongPhysicalDevice { .. }
            | Self::BeyondDeclaredLimit { .. }
            | Self::RangeOutsideAllocation { .. }
            | Self::UnknownRequestKind { .. }
            | Self::NothingToCancel
            | Self::ArtifactHashMismatch
            | Self::BindCarriesExactRequirement
            | Self::ExecutableNotBound
            | Self::ExecuteWithoutPreconditions
            | Self::LifecycleOutOfOrder
            | Self::MalformedStepPayload(_)
            | Self::PositionOutsideWindow { .. }
            | Self::StepRefused(_)
            | Self::NoResidentModel(_)
            | Self::RecurrentSeatCannotRewind { .. }
            | Self::ModelOnAnotherCard { .. }
            | Self::EventPageOnAnotherCard { .. }
            | Self::ModelManifest(_)
            | Self::ModelLoadPoisoned
            | Self::ModelChunkMismatch { .. }
            | Self::WeightTiers(_)
            | Self::DiskDirectory(_)
            | Self::LoadDoesNotFit(_)
            | Self::OpenedIdentityUnavailable(_)
            | Self::PlacementUnanswered(_)
            | Self::EncodeRefused(_)
            | Self::VerifyRefused(_)
            | Self::DraftPassFailed(_)
            | Self::DrafterSplitStaysWithItsGroup
            | Self::DrafterImageGivenBack
            | Self::SpanRefused(_)
            | Self::CacheRefused(_)
            | Self::PoolFault(_)
            | Self::PrecisionRefused(_)
            | Self::SpeechRefused(_)
            | Self::SpeechInputRefused(_)
            | Self::ImportMissed(_)
            | Self::SeatImageNone(_)
            | Self::ImportNeverFits(_)
            | Self::ImportIntoHeldSeat(_)
            | Self::TransferTicket(_) => RefusalClass::Invalid,
            Self::ExecutionAlreadyObserved { .. } => RefusalClass::TerminalBusy,
            Self::StillHeld(_)
            | Self::PrefixesParked { .. }
            | Self::SnapshotsHeld { .. }
            | Self::EncodeSeatHeld { .. }
            | Self::EncodeRoomShort(_)
            | Self::ImportRoomShort(_)
            | Self::PoolRoomShort(_)
            | Self::RecordsShort { .. }
            | Self::VerifyRowsShort { .. }
            | Self::DrafterSeatsHeld
            | Self::VerifyPending { .. }
            | Self::TransferPending(_)
            | Self::StatePagesDry(_)
            | Self::StateSlotsHeld
            | Self::SeatIdsFull
            | Self::SeatInUse(_)
            | Self::VerifyRoomHeld(_)
            | Self::VerifyUndrafted { .. }
            | Self::SpeechSeatHeld(_)
            | Self::StepInFlight(_)
            | Self::ChainedRoundBusy(_)
            | Self::ChainedPicksAbsent => RefusalClass::Busy,
            Self::PrefillRowsPartial(_) | Self::PromptPartial(_) => RefusalClass::Partial,
            Self::Device(_) | Self::OpenedIdentityInconsistent(_) | Self::SpannedModelFenced(_) => {
                RefusalClass::DeviceLost
            }
        }
    }

    /// **How this refusal's group 39 code is found** (ABI 42), the fact the shared record reads:
    /// a caller's error records nothing, a refusal that names its rule a fixed code, one that
    /// carries a sentence the code its words name.
    #[must_use]
    pub const fn reason_rule(&self) -> ReasonRule {
        use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
        match self {
            // The caller's: a handle, an order, a phase, a struct, a seat it still holds.
            Self::NotAcceptingWork(_)
            | Self::MalformedStruct(_)
            | Self::MissingIdentity
            | Self::NothingToCancel
            | Self::SubmissionIdentity(_)
            | Self::CrossContext { .. }
            | Self::StaleGeneration { .. }
            | Self::UnknownHandle(_)
            | Self::StillHeld(_)
            | Self::LifecycleOutOfOrder
            | Self::WrongPhysicalDevice { .. }
            | Self::RangeOutsideAllocation { .. }
            | Self::UnknownRequestKind { .. }
            | Self::BindCarriesExactRequirement
            | Self::ExecutableNotBound
            | Self::ExecuteWithoutPreconditions
            | Self::ExecutionAlreadyObserved { .. }
            | Self::OpenedIdentityUnavailable(_)
            | Self::OpenedIdentityInconsistent(_)
            | Self::MalformedStepPayload(_)
            | Self::PositionOutsideWindow { .. }
            | Self::StepRefused(_)
            | Self::NoResidentModel(_)
            | Self::RecurrentSeatCannotRewind { .. }
            | Self::PrefixesParked { .. }
            | Self::SnapshotsHeld { .. }
            | Self::EncodeSeatHeld { .. }
            | Self::DrafterSeatsHeld
            | Self::VerifyPending { .. }
            | Self::SeatInUse(_)
            | Self::SpeechSeatHeld(_) => ReasonRule::NoRecord,
            // **a wait on a step is the word's own record, its whole sentence** (the contract in `tenta-device`'s
            // doc of `acquire_seat`; NVIDIA's rule since 2026-11-19): with none, a host could not tell a step
            // that waits for a rise or a transfer from a pool run dry, and said the second. Never memory: a host
            // gives nothing for it
            Self::StepInFlight(_) => ReasonRule::Fixed(Reason::OTHER),
            // a poisoned load keeps the record of the refusal that poisoned it
            Self::ModelLoadPoisoned => ReasonRule::KeepsStandingRecord,
            // Memory the device or the pool does not have.
            Self::BeyondDeclaredLimit { .. }
            | Self::StatePagesDry(_)
            | Self::VerifyRoomHeld(_)
            | Self::EncodeRoomShort(_)
            | Self::ImportRoomShort(_)
            | Self::PoolRoomShort(_)
            | Self::RecordsShort { .. }
            | Self::VerifyRowsShort { .. }
            | Self::LoadDoesNotFit(_) => ReasonRule::Fixed(Reason::MEMORY),
            Self::WeightTiers(_) | Self::CacheRefused(_) => ReasonRule::Worded(Reason::MEMORY),
            // a directory's refusal is the system's sentence, never a shortage of the device
            Self::DiskDirectory(_) => ReasonRule::Fixed(Reason::OTHER),
            // a chained round's rule, named in its sentence (ABI 44 group 41)
            Self::ChainedRoundBusy(_) | Self::TransferPending(_) => {
                ReasonRule::Fixed(Reason::OTHER)
            }
            // the model's answer for good, its whole sentence (ABI 70): the host latches it
            Self::ChainedPicksAbsent => ReasonRule::Fixed(Reason::OTHER),
            // the manager's own fault: no room and no request's error, whatever its sentence says
            Self::PoolFault(_) => ReasonRule::Fixed(Reason::OTHER),
            // a pool or a range no room can grow: the host waits on it
            Self::StateSlotsHeld | Self::SeatIdsFull => ReasonRule::Fixed(Reason::OTHER),
            // a seat promised undrafted waits its run out: no record is short, so nothing is given for it
            Self::VerifyUndrafted { .. } => ReasonRule::Fixed(Reason::OTHER),
            // A rule of the manifest, the engine, the card or the call's content: its sentence
            // says which.
            Self::ModelManifest(_)
            | Self::PlacementUnanswered(_)
            | Self::ArtifactHashMismatch
            | Self::ModelChunkMismatch { .. }
            | Self::ModelOnAnotherCard { .. }
            | Self::EventPageOnAnotherCard { .. }
            | Self::Device(_)
            | Self::EncodeRefused(_)
            | Self::VerifyRefused(_)
            | Self::DraftPassFailed(_)
            | Self::PrefillRowsPartial(_)
            | Self::PromptPartial(_)
            | Self::SpanRefused(_)
            | Self::SpannedModelFenced(_)
            | Self::PrecisionRefused(_)
            | Self::SpeechRefused(_) => ReasonRule::Worded(Reason::OTHER),
            // an import's miss and a held seat name no room, whatever their sentences say
            Self::SpeechInputRefused(_)
            | Self::ImportMissed(_)
            | Self::SeatImageNone(_)
            | Self::ImportNeverFits(_)
            | Self::ImportIntoHeldSeat(_)
            | Self::TransferTicket(_) => ReasonRule::Fixed(Reason::OTHER),
            // a drafter's own rule, named by its sentence
            Self::DrafterSplitStaysWithItsGroup | Self::DrafterImageGivenBack => {
                ReasonRule::Fixed(Reason::OTHER)
            }
        }
    }
}

/// **This backend's refusal facts for the shared layer** (ADR-0069 step 1): its class, its group
/// 39 rule and its sentence, which is its `Display`.
impl BackendRefusal for AmdPluginRefusal {
    fn class(&self) -> RefusalClass {
        self.refusal_class()
    }

    fn reason_rule(&self) -> ReasonRule {
        AmdPluginRefusal::reason_rule(self)
    }

    fn write_detail(&self, out: &mut dyn std::fmt::Write) -> std::fmt::Result {
        write!(out, "{self}")
    }
}

impl std::fmt::Display for AmdPluginRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAcceptingWork(phase) => write!(
                formatter,
                "backend is {phase} and takes no work of this kind"
            ),
            Self::MalformedStruct(name) => write!(
                formatter,
                "{name} crossed with a size or version this build does not define"
            ),
            Self::MissingIdentity => {
                formatter.write_str("the security envelope carried no context and no tenant")
            }
            Self::NothingToCancel => formatter
                .write_str("the event names work that finished inside the call that started it"),
            Self::SubmissionIdentity(defect) => write!(
                formatter,
                "the submission's identity is not one this device runs: {defect}"
            ),
            Self::CrossContext { open, asked } => write!(
                formatter,
                "security context {asked} asked for a device this process holds for {open}"
            ),
            Self::StaleGeneration { expected, observed } => write!(
                formatter,
                "handle of generation {observed} is fenced; {expected} is live"
            ),
            Self::UnknownHandle(kind) => write!(
                formatter,
                "no such {} handle in this incarnation",
                kind.name()
            ),
            Self::StillHeld(kind) => write!(formatter, "a {} is still outstanding", kind.name()),
            Self::LifecycleOutOfOrder => {
                formatter.write_str("the lifecycle cannot move there from here")
            }
            Self::WrongPhysicalDevice { asked, running } => write!(
                formatter,
                "physical device {asked} was asked for; this process runs work on {running}"
            ),
            Self::BeyondDeclaredLimit { asked, limit } => {
                write!(formatter, "{asked} bytes asked for, {limit} declared")
            }
            Self::RangeOutsideAllocation {
                offset,
                length,
                size,
            } => write!(
                formatter,
                "range {offset}..+{length} does not lie inside {size} bytes"
            ),
            Self::UnknownRequestKind { subject, raw } => {
                write!(formatter, "{subject} does not define the code {raw}")
            }
            Self::ArtifactHashMismatch => formatter
                .write_str("the artifact digest or schema does not match the content address"),
            Self::BindCarriesExactRequirement => {
                formatter.write_str("a bind may not carry an exact requirement")
            }
            Self::ExecutableNotBound => {
                formatter.write_str("the executable has not been bound to a constraint")
            }
            Self::ExecuteWithoutPreconditions => formatter
                .write_str("an execute requires exact preconditions and publication contracts"),
            Self::ExecutionAlreadyObserved { intent } => write!(
                formatter,
                "submission intent {intent} is at or below one whose completion was already \
                 waited on, so it would run a second time"
            ),
            Self::Device(message) => write!(formatter, "device refused: {message}"),
            Self::OpenedIdentityUnavailable(cause) => {
                write!(formatter, "no opened identity to report: {cause}")
            }
            Self::PlacementUnanswered(why) => write!(formatter, "no placement figure: {why}"),
            Self::OpenedIdentityInconsistent(cause) => {
                write!(formatter, "the retained context is inconsistent: {cause}")
            }
            Self::MalformedStepPayload(subject) => write!(
                formatter,
                "the step payload's {subject} is not the framing this ABI names"
            ),
            Self::StepRefused(detail) => write!(formatter, "the step was refused: {detail}"),
            Self::PositionOutsideWindow {
                first,
                count,
                window,
            } => write!(
                formatter,
                "a step of {count} tokens at position {first} reaches past the {window}-position \
                 window this model was cut for"
            ),
            Self::NoResidentModel(detail) => {
                write!(formatter, "no model to run this step on: {detail}")
            }
            Self::RecurrentSeatCannotRewind { seat, asked, holds } => write!(
                formatter,
                "seat {seat} of a recurrent model holds {holds} positions and cannot be truncated                  to {asked}: its recurrent state folds the positions above it; truncate to zero or                  to {holds}"
            ),
            Self::ModelOnAnotherCard {
                asked,
                opened,
                opened_bdf,
            } => write!(
                formatter,
                "the load names card {asked} and the retained context opened card {opened} \
                 ({opened_bdf})"
            ),
            Self::EventPageOnAnotherCard { page, model } => write!(
                formatter,
                "this process's KFD event page is on {page} and could not be mapped into {model}, where \
                 the model would run"
            ),
            Self::ModelManifest(detail) => write!(formatter, "the model manifest: {detail}"),
            Self::WeightTiers(why) => write!(formatter, "weight tiers: {why}"),
            Self::DiskDirectory(why) => write!(formatter, "the disk directory: {why}"),
            Self::LoadDoesNotFit(why) => {
                write!(formatter, "the load does not fit the card: {why}")
            }
            Self::ModelChunkMismatch { tensor, leaf } => write!(
                formatter,
                "weights leaf {leaf} of tensor {tensor} does not match the manifest"
            ),
            Self::EncodeRefused(reason) => {
                write!(formatter, "the encode was refused before it ran: {reason}")
            }
            Self::VerifyRoomHeld(reason) => write!(formatter, "the verify word waits: {reason}"),
            Self::VerifyUndrafted { seat } => write!(
                formatter,
                "the verify word waits: seat {seat} is promised undrafted and verifies no run"
            ),
            Self::EncodeRoomShort(reason) => write!(formatter, "the encode word waits: {reason}"),
            Self::ImportRoomShort(reason) => write!(formatter, "the import waits: {reason}"),
            Self::ImportMissed(reason) => write!(formatter, "the import missed: {reason}"),
            Self::ImportNeverFits(figures) => write!(formatter, "import-never-fits: {figures}"),
            Self::SeatImageNone(reason) => write!(formatter, "seat-image-none: {reason}"),
            Self::ImportIntoHeldSeat(reason) => {
                write!(formatter, "the import was refused: {reason}")
            }
            Self::TransferTicket(sentence) => formatter.write_str(sentence),
            Self::PoolRoomShort(reason) => write!(formatter, "the step waits: {reason}"),
            Self::PoolFault(reason) => write!(formatter, "the pool manager's fault: {reason}"),
            Self::VerifyRowsShort { runs, bytes } => write!(
                formatter,
                "records-short bytes={bytes} need=shadow shadows_short={runs}"
            ),
            Self::RecordsShort { bytes, need } => {
                write!(formatter, "records-short bytes={bytes} need={need}")
            }
            Self::CacheRefused(reason) => write!(formatter, "the block table refused: {reason}"),
            Self::VerifyPending { slot } => write!(
                formatter,
                "slot {slot} has a verify waiting for its commit; only commit_verified or its \
                 release names it until then"
            ),
            Self::StatePagesDry(reason) => write!(formatter, "state pages: {reason}"),
            Self::StateSlotsHeld => write!(
                formatter,
                "state-pages: every slot of the pool is held by an acquired seat"
            ),
            Self::SeatIdsFull => write!(formatter, "seat-ids: every id of the range is acquired"),
            Self::TransferPending(reason) => write!(formatter, "a transfer in flight: {reason}"),
            Self::SeatInUse(reason) => write!(formatter, "the seat is in use: {reason}"),
            Self::VerifyRefused(reason) => write!(formatter, "the verify word refused: {reason}"),
            Self::SpanRefused(reason) => write!(formatter, "the device span refused: {reason}"),
            Self::PrecisionRefused(reason) => {
                write!(formatter, "the precision plan refused: {reason}")
            }
            Self::SpeechRefused(reason) | Self::SpeechInputRefused(reason) => {
                write!(formatter, "the speech word refused: {reason}")
            }
            Self::SpeechSeatHeld(reason) => {
                write!(formatter, "the speech seat is held: {reason}")
            }
            Self::StepInFlight(reason) => write!(formatter, "a step is in flight: {reason}"),
            Self::ChainedRoundBusy(reason) => {
                write!(
                    formatter,
                    "a chained greedy round cannot be queued now: {reason}"
                )
            }
            Self::ChainedPicksAbsent => {
                formatter.write_str(tenta_device::plugin::repr::CHAINED_PICKS_ABSENT)
            }
            Self::SpannedModelFenced(cause) => write!(
                formatter,
                "a stage of this spanned model failed part way through a word and the model is \
                 fenced: {cause}"
            ),
            Self::PrefillRowsPartial(reason) => write!(
                formatter,
                "a batched prefill failed after it began to run and its seats are abandoned: {reason}"
            ),
            Self::PromptPartial(reason) => write!(
                formatter,
                "a prompt failed after a pass of it was written and its seat is abandoned: {reason}"
            ),
            Self::DraftPassFailed(reason) => {
                write!(
                    formatter,
                    "the drafter's pass failed and the drafter was given back: {reason}"
                )
            }
            Self::DrafterSeatsHeld => write!(
                formatter,
                "a drafter attaches while every seat of its target holds no positions"
            ),
            Self::DrafterSplitStaysWithItsGroup => formatter.write_str(
                "drafter-split-stays-with-its-group: the drafter was split over the cards of the \
                 target it was detached from and is kept there; it attaches again to that target \
                 alone",
            ),
            Self::DrafterImageGivenBack => formatter.write_str(
                "drafter-image-given-back: the drafter's image was given back with the target that \
                 held it; release the drafter and load it again to attach it",
            ),
            Self::EncodeSeatHeld { blocks } => write!(
                formatter,
                "the encode word's seat holds {blocks} blocks of positions; it runs on an empty \
                 seat only"
            ),
            Self::SnapshotsHeld { pages } => write!(
                formatter,
                "the snapshot store holds {pages} pages of live prefix handles; its budget \
                 changes only while it is empty"
            ),
            Self::PrefixesParked { bytes } => write!(
                formatter,
                "the prefix store holds {bytes} parked bytes; its budget changes only while it is \
                 empty"
            ),
            Self::ModelLoadPoisoned => {
                formatter.write_str("this load session was refused earlier and can only be aborted")
            }
        }
    }
}

/// What every function of this backend answers with.
pub type AmdPluginResult<T> = Result<T, AmdPluginRefusal>;

/// **A verify or commit the engine refused before anything reached the card** crosses as
/// `INVALID`, naming why; any other engine error crosses as the device's.
pub fn verify_refusal(error: &std::io::Error) -> AmdPluginRefusal {
    // The kinds are the shared rule's; room another seat's waiting verify holds is the ordinary
    // `BUSY`, gone once that seat commits.
    if let Some(undrafted) = error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<crate::kernels::schedule::VerifyUndrafted>())
    {
        return AmdPluginRefusal::VerifyUndrafted {
            seat: undrafted.seat,
        };
    }
    match verify_error_class(error) {
        Some(RefusalClass::Invalid) => AmdPluginRefusal::VerifyRefused(error.to_string()),
        Some(_) => AmdPluginRefusal::VerifyRoomHeld(error.to_string()),
        None => device_refusal(error),
    }
}

/// Turns a UAPI error into the refusal it crosses as, without losing what the kernel said.
pub fn device_refusal(error: &std::io::Error) -> AmdPluginRefusal {
    // **Two typed refusals travel inside an `io::Error`** (ADR-0040): a streamed leaf that does not
    // match the manifest crosses as ADR-0035's `ModelChunkMismatch`, naming its tensor and leaf,
    // and a model the tiers a host set cannot hold crosses as a tiering refusal. Neither is a lost
    // device, and a host must not fence on either as if it were.
    if let Some(inner) = error.get_ref() {
        if let Some(mismatch) = inner.downcast_ref::<tenta_spill::StagedLeafMismatch>() {
            return AmdPluginRefusal::ModelChunkMismatch {
                tensor: mismatch.tensor.clone(),
                leaf: mismatch.leaf,
            };
        }
        if let Some(refusal) = inner.downcast_ref::<tenta_placement::TierRefusal>() {
            return AmdPluginRefusal::WeightTiers(refusal.to_string());
        }
        if let Some(refusal) = inner.downcast_ref::<tenta_spill::StreamingRefused>() {
            return AmdPluginRefusal::WeightTiers(refusal.to_string());
        }
        // **A block table's refusal is not a lost device** (ADR-0052): a frozen block, a partial
        // truncation into one, or a pool with no block for a claim is refused before the claim
        // reaches the card.
        if let Some(refusal) = inner.downcast_ref::<tenta_cache::CapacityRefusal>() {
            return AmdPluginRefusal::CacheRefused(refusal.to_string());
        }
        // **An import the card's room cannot place now waits** (groups 30 and 44): nothing taken,
        // the bytes the host spills named
        if let Some(short) = inner.downcast_ref::<crate::kernels::schedule::ImportRoomShort>() {
            return AmdPluginRefusal::ImportRoomShort(short.detail.clone());
        }
        // **a seat image the seat cannot take is the caller's** (groups 43 and 44: a seat that is not
        // empty, an image of no positions): it crossed as a lost device and fenced the card
        if let Some(refused) =
            inner.downcast_ref::<crate::kernels::schedule::seat_image::SeatImageRefusal>()
        {
            return if refused.held {
                AmdPluginRefusal::ImportIntoHeldSeat(refused.detail.clone())
            } else {
                AmdPluginRefusal::ImportMissed(refused.detail.clone())
            };
        }
        // **a step the pool cannot hold now waits** (retryable), never the request's 400
        if let Some(short) = inner.downcast_ref::<crate::kernels::schedule::PoolRoomShort>() {
            return AmdPluginRefusal::PoolRoomShort(short.detail.clone());
        }
        // **a step's run the caller named wrong is refused before any effect**: the request's error, never the card's
        if let Some(refused) = inner.downcast_ref::<crate::kernels::schedule::StepRefused>() {
            return AmdPluginRefusal::StepRefused(refused.detail.clone());
        }
        // **a claim the pool can never hold is the caller's**, worded, never a wait
        if let Some(never) = inner.downcast_ref::<crate::kernels::schedule::PoolNeverHolds>() {
            return AmdPluginRefusal::CacheRefused(never.detail.clone());
        }
        // **a refusal a group or a span answered**, carried through a seat word's `io::Result`,
        // crosses as it was (a group's ordinary `BUSY` read as a lost device fenced the host)
        if let Some(refusal) = inner.downcast_ref::<AmdPluginRefusal>() {
            return refusal.clone();
        }
        // **a prompt that failed after a pass of it was written moved its seat**: never the
        // ordinary `BUSY` (nor any refusal that promises nothing moved); a lost device stays one
        if let Some(written) = inner.downcast_ref::<crate::kernels::schedule::PromptPassesWritten>()
        {
            let cause = device_refusal(&written.cause);
            return match cause.refusal_class().after_a_written_part() {
                PartAnswer::AsRefused => cause,
                PartAnswer::Partial => AmdPluginRefusal::PromptPartial(written.to_string()),
            };
        }
        // **A Whisper engine's refusal is the caller's, not the device's** (TF-P02-129): a seat
        // with no cross region, a window of another shape, a road the engine has no part for.
        if let Some(refusal) = inner.downcast_ref::<crate::kernels::whisper::SpeechRefusal>() {
            return if refusal.busy {
                AmdPluginRefusal::SpeechSeatHeld(refusal.reason.clone())
            } else {
                AmdPluginRefusal::SpeechRefused(refusal.reason.clone())
            };
        }
    }
    AmdPluginRefusal::Device(error.to_string())
}

/// **What an engine refuses a load with, while the load is cut, written and sealed** (TF-P02-077
/// second review, LOW 2). A cut checks a plan against what its programs are written for before it
/// opens the device — an attention geometry, a query projection's width, the recurrence widths of a
/// shape with none — and a write or a seal checks offsets and layouts against the plan; those
/// refusals are `io::Error`s the engine builds itself, of kind invalid-input, invalid-data or
/// unsupported, with no operating-system error behind them. They are the load's refusal, named and
/// not fencing, as a manifest's is. Everything else — what the kernel driver answered, an exhausted
/// card, a streamed leaf or a tier refusal ([`device_refusal`]'s typed cases) — crosses as it did.
pub fn load_refusal(error: &std::io::Error) -> AmdPluginRefusal {
    // The typed refusals first: a disk-tier refusal is an invalid-input error too, and stays the
    // tier refusal it is.
    let typed = device_refusal(error);
    if !matches!(typed, AmdPluginRefusal::Device(_)) {
        return typed;
    }
    // **A load the card cannot hold is the load's refusal, not a lost device.** The driver's
    // `ENOMEM` for an allocation of the cut is a definite answer about memory, not a fault: it
    // crossed as `DEVICE_LOST`, which fences the device and every other model on it, for a
    // configuration an operator can write (a whole pool of 1,024 seats of 256 positions beside a
    // 27B's weights).
    if out_of_memory(error) {
        return AmdPluginRefusal::LoadDoesNotFit(error.to_string());
    }
    if built_by_the_engine(error) {
        AmdPluginRefusal::ModelManifest(format!("the engine refused this load: {error}"))
    } else {
        typed
    }
}

/// **What the prefix words that write the caller's bytes refuse with** (TF-P02-077 third review,
/// LOW 2): `admit_parked_prefix` and `restore_prefix_bytes` hand the host's bytes to the engine,
/// which refuses bytes that are not the size a prefix of those positions is before it copies
/// anything — an `io::Error` it builds itself ([`built_by_the_engine`]). That is the call's
/// malformed input, `INVALID` and unfenced; it crossed as `DEVICE_LOST` and fenced the backend.
/// What the driver answered, and the typed refusals, cross as [`device_refusal`] maps them. Whether
/// the engine built an error, and whether it is "no memory", are the shared layer's rules
/// (`tenta_device::plugin::refusal::{built_by_the_engine, out_of_memory}`).
pub fn prefix_bytes_refusal(error: &std::io::Error) -> AmdPluginRefusal {
    let typed = device_refusal(error);
    if matches!(typed, AmdPluginRefusal::Device(_)) && built_by_the_engine(error) {
        AmdPluginRefusal::MalformedStepPayload(
            "prefix bytes the engine refuses: not the size a prefix of these positions is",
        )
    } else {
        typed
    }
}

/// The refusal a failed ABI allocation crosses as, when `held` bytes are already outstanding and
/// `bytes` more were asked for.
///
/// **A host that cannot pin more memory is at a limit, not a lost device.** ABI allocations are
/// pinned host memory (`MemoryKind::HostData`), bounded by `AMD_TOTAL_MEMORY_BYTES` but also by
/// what the host lets KFD pin, and a KFD `ENOMEM` for one crossed as `DEVICE_LOST`, which the host
/// treats as uncertain and fences on. It is [`AmdPluginRefusal::BeyondDeclaredLimit`] instead, the
/// named limit refusal the declared-total check already answers, with the outstanding bytes as the
/// limit the host actually held. No handle is created, and whatever the driver may have taken stays
/// charged with the card's retention owner (ADR-0032), so nothing reaches the host. Every other
/// error is still [`device_refusal`].
pub fn allocation_refusal(error: &std::io::Error, held: u64, bytes: u64) -> AmdPluginRefusal {
    if out_of_memory(error) {
        AmdPluginRefusal::BeyondDeclaredLimit {
            asked: held.saturating_add(bytes),
            limit: held,
        }
    } else {
        device_refusal(error)
    }
}

#[cfg(test)]
mod cache_refusal_tests {
    use super::{AmdPluginRefusal, device_refusal};
    use tenta_cache::CapacityRefusal;
    use tenta_device::plugin::status::Status;

    /// **A block table's refusal crosses as `INVALID`, never as a lost device** (ADR-0052): a write
    /// into a frozen block, a truncation keeping part of one, and a pool with no block for a step's
    /// claim are refused before the claim reaches the card, so nothing may fence on them. Any other
    /// engine error still crosses as the device's.
    ///
    /// **Mutation.** Drop the `CapacityRefusal` downcast from `device_refusal`: every row answers
    /// `DEVICE_LOST`.
    #[test]
    fn a_block_table_refusal_is_not_a_lost_device() {
        for refusal in [
            CapacityRefusal::FrozenBlock {
                region: 0,
                block: 56,
            },
            CapacityRefusal::PoolExhausted { wanted: 2, free: 0 },
            CapacityRefusal::RegionHoldsBlocks { region: 1, held: 3 },
        ] {
            let answered = device_refusal(&std::io::Error::other(refusal));
            assert!(
                matches!(answered, AmdPluginRefusal::CacheRefused(_)),
                "{answered:?}"
            );
            assert_eq!(answered.status(), Status::INVALID);
        }
        let device = device_refusal(&std::io::Error::other("a queue fault"));
        assert_eq!(device.status(), Status::DEVICE_LOST);
    }

    /// **A step's run the caller named wrong crosses as `INVALID`, never as a lost device** (the review of AMD's ring
    /// switch): a Gemma 4 run starting past what its seat holds, refused before any effect, crossed as `DEVICE_LOST` and
    /// fenced the card for one bad request. Wrapped as a prompt pass's cause, it answers as refused: nothing moved.
    ///
    /// **Mutation.** Drop the `StepRefused` downcast from `device_refusal`: the run answers `DEVICE_LOST`.
    #[test]
    fn a_step_refused_before_any_effect_is_not_a_lost_device() {
        let refused = device_refusal(&crate::kernels::schedule::step_refused(
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "a Gemma 4 run starting past what its seat holds",
            ),
        ));
        assert_eq!(refused.status(), Status::INVALID);
        assert!(
            refused
                .to_string()
                .contains("a Gemma 4 run starting past what its seat holds"),
            "{refused}"
        );
        assert!(matches!(refused.reason_rule(), super::ReasonRule::NoRecord));
    }

    /// **A batched prefill that failed after it began to run crosses as `PARTIAL`, and the refusal
    /// it wraps does not decide the status** (ADR-0058 amendment): a block table's refusal inside
    /// a dispatch would otherwise answer `INVALID`, which the host reads as "nothing moved".
    ///
    /// **Mutation.** Map `PrefillRowsPartial` to `INVALID` or to the status of the refusal it wraps:
    /// this fails.
    #[test]
    fn a_prefill_rows_failure_after_it_began_crosses_as_partial() {
        let wrapped = device_refusal(&std::io::Error::other(CapacityRefusal::PoolExhausted {
            wanted: 2,
            free: 0,
        }));
        assert_eq!(wrapped.status(), Status::INVALID);
        let answered = AmdPluginRefusal::PrefillRowsPartial(wrapped.to_string());
        assert_eq!(answered.status(), Status::PARTIAL);
    }

    /// **A Whisper engine's refusal crosses as the speech refusal it is** (TF-P02-129): a seat that
    /// holds a cross region as `BUSY`, every other rule as `INVALID`, and only the card's own error
    /// as a lost device.
    ///
    /// **Mutation.** Drop the `SpeechRefusal` downcast in `device_refusal`, or map `SpeechSeatHeld`
    /// to `INVALID`: this fails.
    #[test]
    fn a_whisper_refusal_is_the_callers_and_never_a_lost_device() {
        use crate::kernels::whisper::AmdWhisperRefusal;
        let busy =
            device_refusal(&AmdWhisperRefusal::Busy("a seat that holds a cross region").into_io());
        assert!(
            matches!(busy, AmdPluginRefusal::SpeechSeatHeld(_)),
            "{busy:?}"
        );
        assert_eq!(busy.status(), Status::BUSY);
        for refusal in [
            AmdWhisperRefusal::Invalid("a window of another shape than the model's"),
            AmdWhisperRefusal::Unsupported("a Whisper model has no span".to_owned()),
        ] {
            let answered = device_refusal(&refusal.into_io());
            assert!(
                matches!(answered, AmdPluginRefusal::SpeechRefused(_)),
                "{answered:?}"
            );
            assert_eq!(answered.status(), Status::INVALID);
        }
        let lost = device_refusal(
            &AmdWhisperRefusal::Device(std::io::Error::other("a queue fault")).into_io(),
        );
        assert_eq!(lost.status(), Status::DEVICE_LOST);
    }
}

#[cfg(test)]
mod seat_lifecycle_refusal_tests {
    use super::AmdPluginRefusal;
    use tenta_device::plugin::status::Status;

    /// **A dry state pool and a seat in use are `BUSY` and say which pool** (ABI 41 group 38): the
    /// host reports the refusal by name and retries after a retire; neither is a lost device.
    ///
    /// **Mutation.** Move `StatePagesDry` out of the `BUSY` arm: it crosses as the device's fault.
    #[test]
    fn a_dry_state_pool_and_a_seat_in_use_are_busy_and_named() {
        let dry = AmdPluginRefusal::StatePagesDry("every page is held".to_owned());
        assert_eq!(dry.status(), Status::BUSY);
        assert!(dry.to_string().starts_with("state pages:"), "{dry}");
        let held = AmdPluginRefusal::SeatInUse("slot 5 still holds 3 blocks".to_owned());
        assert_eq!(held.status(), Status::BUSY);
        assert!(held.to_string().contains("slot 5"), "{held}");
    }

    /// **An encoder pass the one byte budget cannot back now waits, by name** (ABI 50): `BUSY`, the
    /// device's group 39 record a memory reason, never a lost device or the request's own fault.
    ///
    /// **Mutation.** Move `EncodeRoomShort` to the `INVALID` arm or out of the memory reasons.
    #[test]
    fn an_encoder_pass_short_of_the_budget_is_busy_and_a_memory_reason() {
        let short = AmdPluginRefusal::EncodeRoomShort("24 blocks asked, 3 free".to_owned());
        assert_eq!(short.status(), Status::BUSY);
        assert!(
            short.to_string().starts_with("the encode word waits:"),
            "{short}"
        );
        assert_eq!(
            super::super::reason::record_of(&short).map(|record| record.code),
            Some(tenta_device::plugin::repr::RefusalReasonRepr::MEMORY)
        );
    }
}

/// **The ordinary `BUSY` contract's classification** ([`AmdPluginRefusal::status`]).
#[cfg(test)]
mod ordinary_busy_tests {
    use super::{AmdPluginRefusal, device_refusal};
    use crate::kernels::schedule::{PoolRoomShort, PromptPassesWritten};
    use std::io;
    use tenta_device::plugin::status::Status;

    fn room_short() -> io::Error {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            PoolRoomShort {
                detail: "pool_room_short: seat 3's step needs 4 blocks bytes_short=1024".to_owned(),
            },
        )
    }

    /// **A room shortfall is the ordinary `BUSY`, named with its bytes; after a written pass it is
    /// `PARTIAL`, and a lost device stays one**: the prompt word that wrote a pass before the
    /// shortfall moved its seat, so it never answers the `BUSY` that promises nothing moved.
    ///
    /// **Mutation.** Drop the `PromptPassesWritten` arm of `device_refusal`: the written prompt's
    /// shortfall crosses as the device's loss (`Device`), and the first assertion past the plain
    /// shortfall fails; answer the cause's own refusal there instead: it crosses as `BUSY`.
    #[test]
    fn a_shortfall_is_busy_alone_and_partial_after_a_written_pass() {
        let plain = device_refusal(&room_short());
        assert_eq!(plain.status(), Status::BUSY);
        assert!(plain.to_string().contains("bytes_short=1024"), "{plain}");
        let written = io::Error::other(PromptPassesWritten {
            passes: 1,
            cause: room_short(),
        });
        let answered = device_refusal(&written);
        assert_eq!(answered.status(), Status::PARTIAL, "{answered}");
        assert!(
            matches!(answered, AmdPluginRefusal::PromptPartial(_)),
            "{answered:?}"
        );
        assert!(
            answered.to_string().contains("after 1 passes"),
            "{answered}"
        );
        let lost = io::Error::other(PromptPassesWritten {
            passes: 2,
            cause: io::Error::from_raw_os_error(5),
        });
        assert_eq!(device_refusal(&lost).status(), Status::DEVICE_LOST);
    }

    /// **A refusal carried through an engine's `io::Error` crosses as it was**: a tensor group's
    /// ordinary `BUSY` answered inside a seat word's `io::Result` is not read as a lost device.
    ///
    /// **Mutation.** Drop the `AmdPluginRefusal` arm of `device_refusal`: the carried refusal
    /// crosses as `Device`, `DEVICE_LOST`.
    #[test]
    fn a_carried_refusal_crosses_as_it_was() {
        for refusal in [
            AmdPluginRefusal::PoolRoomShort("bytes_short=7".to_owned()),
            AmdPluginRefusal::StatePagesDry("every page is held".to_owned()),
            AmdPluginRefusal::SpannedModelFenced("rank 1 broke".to_owned()),
        ] {
            let carried = io::Error::other(refusal.clone());
            assert_eq!(device_refusal(&carried), refusal);
        }
    }
}
