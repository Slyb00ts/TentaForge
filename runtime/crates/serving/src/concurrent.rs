// =============================================================================
// File: concurrent.rs
// Description: More than one request at a time: the device-side slot pool, the isolation gate the
//              seats pass, and the scheduler that decides which seated request steps next.
// Example: let mut serving = ConcurrentServing::over(entry, &runtime)?;
// =============================================================================

//! **What this module is, in one sentence: the place where `tenta-scheduler` decides something.**
//!
//! Until 2026-08-26 the engine served one request. Not because a limit was set to one —
//! `max-concurrent-requests` was a compiled `1` that printed with `status=unchecked` and that no
//! line of code read — but because [`crate::entry::ServingEntry::serve`] ran steps 7 to 26 inside a
//! single call, so a request occupied the entry from admission to finalization and there was no
//! moment at which a second one could exist. `tenta-scheduler` was ten thousand lines with no edge
//! into the binary's manifest, and `ports.rs` deferred to it by name in a comment.
//!
//! Four things had to be true together, and each of them is a separate piece of this file.
//!
//! 1. **Two flows have to be able to exist at once.** [`crate::entry::InFlightGeneration`] is the
//!    admitted request as a value rather than as a stack frame; this module holds several.
//! 2. **The backend has to be able to hold two sequences.** `ModelStepExecutor::decode` now takes
//!    a [`RequestSlotId`], and `ExecutionConcurrencyCapabilities::request_slots` is the backend's
//!    own statement of how many it has. A backend that declares one gets one seat here, and the
//!    second request is **refused**, not squeezed in beside the first.
//! 3. **Two requests must not be allowed to share what they must not share.** The seat gate is
//!    `tenta_scheduler::ContinuousBatch`, which calls `tenta_security::admit_isolation`, which is
//!    where the rule that `SingleSecurityContext` carries one `SecurityContextId` actually lives.
//!    This module restates none of it.
//! 4. **Something has to choose.** [`ConcurrentServing::advance`] builds one
//!    `SchedulingCandidate` per runnable seat and calls `OnlineScheduler::grant`. Exactly one seat
//!    takes a step per turn, and which one is the scheduler's answer — objective, fairness floor
//!    and priority band included.
//!
//! ## What this module does not claim
//!
//! **Every seat carries the caller's own transport, since 2026-08-28.** A `CollectingTransport` was
//! hard-coded here, which quietly made this driver unable to serve a streaming client: an event
//! stream writes each fragment to a socket the instant the core releases it, and a collector holds
//! them until the run ends. Two interleaving requests have two sockets, so the transport belongs to
//! the seat and this driver does not know which kind it is.
//!
//! **It interleaves; it does not fuse.** One `advance` runs one step of one request. Two requests
//! are in flight together — both admitted, both holding a slot, both with an open flow and a
//! partial answer — and they take turns on the device, which is what continuous batching's
//! *interleaving* half means. Running both requests' tokens through *one* kernel dispatch is the
//! other half, and it needs a `ModelStepExecutor` method that takes a batch of slots; there is no
//! such method and this file does not pretend there is one. `tenta_scheduler::ContinuousBatch::co_batchable`
//! answers which seats *could* be fused, and [`ConcurrentServing::co_batchable`] carries the answer
//! out, so the day a backend offers a batched dispatch the grouping is already decided.
//!
//! **The flow's own slot registry is not this one, and that is a defect one floor up.**
//! `tenta_request_runtime::FlowSetup` takes a `SlotRegistry` **by value** and `SlotRegistry` is not
//! `Clone`, so every `RequestFlow` owns a whole registry and two flows cannot share a slot range.
//! The registry here is the *device sequence pool*: it is what grants slot 1 to the second request
//! and what proves the bytes were overwritten before slot 1 is handed to a third. Making the flow
//! take a `RequestSlotLease` instead of a registry would collapse the two into one, and it is the
//! next thing to do rather than something this file has done.

mod tower_windows;

use crate::auth::AuthenticationGate;
use crate::entry::{InFlightGeneration, ServingAnswer, ServingEntry, StepProgress};
use crate::error::{ServingRefusal, ServingResult};
use crate::execute::BatchedStep;
use crate::measure::EmissionTimeline;
use crate::ports::{ChunkRoom, FlowRuntime, InstalledPorts, SwapIn};
use crate::request::{ServiceClass, ServingRequest, ServingTrace};
use std::collections::BTreeSet;
use std::time::Instant;
use tenta_core_types::{ContentHash, DeviceId, PlanEpoch, RequestId, SchemaId, SecureClock};
use tenta_device::isolation::ExecutionIsolationMode;
use tenta_device::state::{StateEncodingPhase, StateLayoutClass};
use tenta_executor::batch::{
    BatchIndex, BatchIndexBinding, BatchIndexEntry, OccupiedBatchIndexEntry, RequestSlotIndex,
    VacantBatchIndexEntry, ZeroedSlotBinding,
};
use tenta_executor::identity::OperationAttemptId;
use tenta_executor::mutation::BatchMutationProtocol;
use tenta_executor::recovery::OperationIdempotencyKey;
use tenta_executor::slot::{RequestSlotId, RequestSlotLease, SlotRegistry};
use tenta_ir::RegionId;
use tenta_memory::EventId;
use tenta_plan::CostUnits;
use tenta_quant::element::{ElementType, FloatType};
use tenta_quant::registry::{
    RegisteredSemanticId, SemanticName, SemanticNamespace, SemanticVersion,
};
use tenta_request_runtime::dispatch::OutputTransport;
use tenta_schedule::pool_turns::{TurnCopy, Writer};
use tenta_scheduler::batch::{BatchMember, ContinuousBatch, WorkPhase};
use tenta_scheduler::cost::LoadShare;
use tenta_scheduler::fairness::{FairnessLedger, FairnessPolicy};
use tenta_scheduler::grouping::{GroupingKey, GroupingKeyDraft, StateSemanticsKey};
use tenta_scheduler::objective::{
    ObjectiveDimension, ObjectiveFunction, ObjectiveWeights, ObjectiveWeightsVersion, PartialMerits,
};
use tenta_scheduler::reservation::{BudgetLedger, BudgetRequest};
use tenta_scheduler::scheduler::{
    DeviceInstance, OnlineScheduler, SchedulingCandidate, SchedulingContext,
};
use tenta_scheduler::work::{LatencyClass, PlacementConstraints, Priority, WorkId, WorkItem};
use tenta_security::{
    AdmissionRequest, AdmissionSubject, AuditSink, AuthorizedOperationKind, CrossTenantBatching,
    SecurityContext,
};
use tenta_state::StateKind;

/// The one device this composition addresses.
///
/// A single instance because the AMD MVP is one card, and a list the caller could pass would be a
/// placement decision taken outside the scheduler. When there are two cards this becomes an
/// argument; inventing the plural before the second card exists would be a contract nothing tests.
const SOLE_DEVICE: u64 = 1;

/// How much free memory the sole device is reported to have.
///
/// `SchedulingContext::bind` refuses a candidate whose memory reservation exceeds it, and that
/// refusal is a `HardConstraint` rather than a weight — which is the behaviour under test in
/// `a_seat_whose_memory_the_device_cannot_hold_is_not_granted`. The number is the pool this
/// serving composition declares, not a reading of the card: reading a card is
/// `tenta-backend-amd`'s and there is no port for it here yet.
const DECLARED_FREE_MEMORY: u64 = 1 << 34;

/// **A seat refused, and the transport it was handed** ([`ConcurrentServing::seat_or_hand_back`]),
/// so a request refused for room it may get later can wait on the same connection.
pub struct SeatRefused {
    /// Why the request was not seated.
    pub refusal: ServingRefusal,
    /// The transport the request's output would have gone to, unused.
    pub transport: Box<dyn OutputTransport>,
}

/// **A request admitted up to its seat** ([`ConcurrentServing::admit_to_a_seat`]): everything a
/// [`Seat`] holds but the transport, which the caller keeps until the seat is taken.
struct AdmittedSeat<R: FlowRuntime> {
    identifier: RequestId,
    work: WorkItem,
    lease: RequestSlotLease,
    flight: InFlightGeneration<R>,
    context: SecurityContext,
    prompt: Vec<u32>,
    splitter: crate::reasoning::AnswerSplitter,
}

/// One seated request: its slot, its lease, its flow and everything the scheduler scores it on.
///
/// Not `Clone`, and it holds the [`WorkItem`] by value. `WorkItem` owns an `AdmissionBinding`,
/// which `TF-P02-018` made linear precisely so that two copies of one admission cannot exist —
/// a seat that could be cloned would be a second request spending one token.
struct Seat<R: FlowRuntime> {
    work: WorkItem,
    lease: RequestSlotLease,
    flight: InFlightGeneration<R>,
    timeline: EmissionTimeline,
    /// **Where this seat's fragments go, and it is the caller's.**
    ///
    /// A `CollectingTransport` stood here until 2026-08-28, which made this driver unable to serve a
    /// streaming client: an event stream writes each fragment to a socket at the instant the core
    /// releases it, and a collector holds them until the run ends. Two requests interleaving on one
    /// composition have two sockets, so the transport has to belong to the seat rather than to the
    /// driver, and the driver must not know which kind it is.
    ///
    /// Boxed rather than borrowed because a seat outlives the call that created it: the caller hands
    /// the transport over at [`ConcurrentServing::seat`] and the driver drops it when the seat
    /// closes. Nothing has to be handed back — [`ServingAnswer::text`] is computed from the flow's
    /// own committed output, not from the transport, so a caller that wanted the whole answer never
    /// needed the collector for it.
    transport: Box<dyn OutputTransport>,
    /// The security context this seat was admitted under, kept beside the flow because
    /// `SchedulingCandidate::for_work` and `ContinuousBatch` both read it and neither can borrow it
    /// out of the work item's admission token.
    context: SecurityContext,
    /// How many turns the scheduler has granted this seat. Diagnostic, and the thing an
    /// interleaving assertion reads.
    granted_turns: usize,
    /// The prompt this seat prefilled, kept for the residency record it will leave behind.
    ///
    /// `ADR-0009`: what a seat's region holds when a request finishes is that request's prompt
    /// followed by the tokens it generated, and the answer carries only the second half. The first
    /// half is here because this is the one place that holds it for the life of the seat — the
    /// flight moves into `finish_generation`, and reading it back out afterwards would be reading
    /// from a value that is gone.
    prompt: Vec<u32>,
    /// **The division of this seat's answer as it is delivered.** Without it the concurrent driver, which is the
    /// road `tenta serve` takes, delivered a thinking model's thinking and reply as one field
    /// (found live on 2026-10-20: the single-request `generate` split, this driver did not).
    split: Option<crate::transport::SplitState>,
    /// The same division before its first piece, for the finished answer.
    splitter: crate::reasoning::AnswerSplitter,
    /// **How many prefill slices went to requests that arrived after this one since it last had one**, while
    /// its prompt is still being written: the starvation guard of
    /// [`ConcurrentServing::prefill_choice`].
    prefill_passed_over: usize,
    /// When its request arrived. A request whose pictures were read off the loop is seated behind texts that arrived
    /// with it (TF-P02-142: 32 clients at once), and is not a later one for it.
    arrived: Instant,
    /// **When this seat was swapped out to host memory, while it is** (ADR-0055): its flow is open
    /// and its turn waits for [`ConcurrentServing::advance`] to bring it back.
    swapped_at: Option<Instant>,
    /// The position it stood at when it last came back from a swap.
    returned_at: Option<u64>,
    /// For how long its answer has been written, by which one that stands outside takes a place ([`Self`]'s turn).
    writing: crate::turns::TurnWriting,
    /// It went out for an answer that did not come back for it: it is the first to return.
    out_for_nothing: bool,
    /// Since when a step or a transfer of the device keeps its copy from coming back while nobody else is seated
    /// ([`SwapIn::Waits`]).
    kept_out: Option<Instant>,
    /// **While its prompt is out for others** ([`GIVES_WAY_WITHIN`]): the requests that held blocks then, and whether each
    /// was writing its prompt. It stays out until one of them is done ([`ConcurrentServing::stays_out`]). Empty for one that
    /// gave way to an answer that grows: it comes back once there is room.
    gave_way_to: Vec<(RequestId, bool)>,
    /// How often its prompt gave way ([`GIVES_WAY_AT_MOST`], [`GIVES_WAY_TO_GROWTH_AT_MOST`]).
    gave_way: u32,
    /// **While this seat's step waits after the backend refused it with no effect** ([`StepBusy`]).
    step_busy: Option<StepBusy>,
    /// **When this seat last committed a step or a prompt chunk** (its seating before any): a seat that committed
    /// within [`LONE_BUSY_PATIENCE`] is live for another seat's wait, whatever it waits on at that instant.
    progressed: Instant,
    /// **Since when this seat is held at the boundary for another model's give** (the idle-before-live order): its
    /// top-up is short past its margin and another model of the device gave room for it that is still on its way, so
    /// no live request is swapped out for it meanwhile ([`ConcurrentServing::keep_promises`]). It takes no turn while
    /// held; the next boundary asks its top-up again.
    room_wait: Option<Instant>,
    /// **A hold of this seat ran out its patience in this phase** (`Some(prefilling)`: whether the seat was writing its
    /// prompt): no further hold is made in that phase (the review of 686098155, its M1: a hold renewed by every give had
    /// no bound), and the live give is made as before. A top-up that succeeds clears it.
    room_wait_spent: Option<bool>,
    /// An extension that takes priority over a new admission until the
    /// reservation is made, the seat goes out or the writer ends.
    waiting_for_release: Option<Release>,
    /// **Its pictures wait for room that other requests' hold in the vision tower's pool** ([`FlowRuntime::images_wait`],
    /// asked at every boundary): its prompt is not one in progress, so no draft, chunk run or chained round rests for it.
    tower_wait: bool,
}

/// A pending copy can still own the blocks it will return. Unlike a pool
/// shortage it gives no count of steps the writer may safely take.
#[derive(Clone, Copy)]
enum Release {
    Pool(crate::ports::CapacityShort),
    Copy {
        wanted_blocks: usize,
        coming_blocks: usize,
    },
}

impl Release {
    fn holds_writer(self) -> bool {
        match self {
            Self::Pool(short) => short.tokens_left == 0,
            Self::Copy { .. } => true,
        }
    }

    fn refusal(self) -> ServingRefusal {
        match self {
            Self::Pool(short) => ServingRefusal::KvPoolExhausted {
                wanted_blocks: short.wanted_blocks,
                room_blocks: short.room_blocks,
            },
            Self::Copy {
                wanted_blocks,
                coming_blocks,
            } => ServingRefusal::TierRoomComing {
                wanted_blocks,
                coming_blocks,
            },
        }
    }
}

/// **The least and the most a decoding seat whose step the backend refused with no effect waits before it is asked
/// again** (an ordinary `BUSY`, ADR-0023): doubled from the least at each refusal, so the room roads of the boundaries
/// between run before it is.
const STEP_BUSY_RETRY_LEAST: std::time::Duration = std::time::Duration::from_millis(10);
const STEP_BUSY_RETRY_MOST: std::time::Duration = std::time::Duration::from_millis(500);

/// **How long a seat waits on a `BUSY` that nothing the host knows of can lift** (the 3090's two-model cell of
/// 2026-11-19: one seated request, its step refused for the pool's room, told to wait for a request in flight when none
/// was, and the round's idle handler answered it `500`): no other request seated on its model, no swap made, and the
/// runtime answering that no room may come ([`FlowRuntime::room_for_a_busy_step`]). Two seconds, the room moves' own
/// patience: long enough for a refusal that was not about room to clear at its retries, and far under the drain's hard
/// bound, which stays the limit of a wait something may still lift. Past it the seat ends as at that bound, by name.
///
/// **Spent by the seat's own waits, one after another with nothing to lift them, and not by the clock**
/// ([`StepBusy::alone`]): where the host itself stood still (asleep, stopped, short of a processor), every seat looks as old
/// as that pause at once, and a request no device was late for ended.
pub const LONE_BUSY_PATIENCE: std::time::Duration = std::time::Duration::from_secs(2);

/// **How many times that patience a wait only another model of the device could lift has** ([`crate::ports::BusyRoom::Offered`]):
/// ten seconds, in which the want is said to it ten times and its boundaries pass, begun again whenever it commits
/// something. Four prompts of a small model stood for three minutes behind the idle contexts of a large one on one RTX
/// 3090 (2026-12-27): the offers stayed, nothing was given for them any more, and "room may come" had no end but the
/// drain's hard bound of 900 seconds.
const OFFERED_PATIENCES: u32 = 5;

/// **The part of its patience after which a prompt that waits gives way**: every seated request of its model waits, each
/// holding blocks the others need, and the most recently admitted of them goes out to host memory and comes back when
/// another has got on. Before, it was refused (`429`, 2 of 192 requests of one RTX 3090's bursts of 2K prompts,
/// 2026-12-27). A quarter of a second: past the retries that clear a refusal not about room.
const GIVES_WAY_WITHIN: u32 = 8;

/// **How often one prompt gives way**: past it another waiting prompt does, and where every one has, the last admitted is
/// refused as before. It comes back only behind a prompt written whole or a request that ended, one prompt at a time, so
/// each time is paid for by one that is done.
const GIVES_WAY_AT_MOST: u32 = 3;

/// **How often a prompt gives way to an answer that grows**, counted with the times above: one time fewer, so that prompts
/// which all wait on each other later still find one that can go, and none is refused for it.
const GIVES_WAY_TO_GROWTH_AT_MOST: u32 = GIVES_WAY_AT_MOST - 1;

/// At how many boundaries in a row a turn waits for a round that runs ahead before it is left for a period: the round told of it starts
/// none behind it, so the next boundary finds none but where no round was gathered between the two.
const TURN_WAITS_AT_MOST: u8 = 4;

/// **How long seated requests stand still before the log says so** (Qwen4-35B-A3B on one NVIDIA card, 2026-12-25: 32
/// clients waited for ever and nothing was written): a driver none of whose seats committed anything for this long says
/// what each waits on ([`ConcurrentServing::note_standstill`]), and a loop that has not come round for this long is said
/// from outside. Longer than any pass of a card, and than a room move's patience.
pub const STANDSTILL: std::time::Duration = std::time::Duration::from_secs(10);

/// What a seat that commits nothing stands on, in the order the driver looks at them.
struct Standing {
    /// How long it has been out in host memory.
    swapped: Option<std::time::Duration>,
    /// Its pictures wait for room in the vision tower's pool.
    tower: bool,
    /// How long another model's give for it has been on its way.
    give: Option<std::time::Duration>,
    /// Since when its step is refused with no effect, and whether something may still lift that.
    refused: Option<(std::time::Duration, bool)>,
}

impl Standing {
    fn of<R: FlowRuntime>(seat: &Seat<R>, now: Instant) -> Self {
        let since = |at: Instant| now.saturating_duration_since(at);
        Self {
            swapped: seat.swapped_at.map(since),
            tower: seat.tower_wait,
            give: seat.room_wait.map(since),
            refused: seat
                .step_busy
                .map(|busy| (since(busy.since), busy.liftable)),
        }
    }

    fn words(&self) -> String {
        if let Some(out) = self.swapped {
            return format!("its-return-from-host-memory for_ms={}", out.as_millis());
        }
        if self.tower {
            return "room-in-the-vision-towers-pool".to_owned();
        }
        if let Some(asked) = self.give {
            return format!("another-models-give for_ms={}", asked.as_millis());
        }
        match self.refused {
            Some((refused, liftable)) => format!(
                "a-step-refused-with-no-effect for_ms={} room_may_come={liftable}",
                refused.as_millis()
            ),
            // it could be stepped, and no turn of its brought anything
            None => "a-turn".to_owned(),
        }
    }
}

/// **What a driver still has to do for its seats when a turn stepped nothing** ([`ConcurrentServing::idle_business`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdleBusiness {
    /// Nothing: no seat of this driver can produce an outcome any more.
    Nothing,
    /// A turn taken now does something: a seat's flow has ended and its answer is closed at the next turn.
    Again,
    /// A seat waits and is asked again at this time: its retry after a `BUSY` that moved nothing, or its return from
    /// the swap store.
    Until(Instant),
}

/// **A decoding seat waiting after its step was refused with no effect**: since when, when it is asked again, and the wait
/// that put it there.
#[derive(Clone, Copy, Debug)]
struct StepBusy {
    since: Instant,
    retry_at: Instant,
    wait: std::time::Duration,
    /// **What the seat has spent of [`LONE_BUSY_PATIENCE`]**: the waits it waited out since nothing could lift them, each as
    /// long as it was meant to be, however late the retry came. None while something may lift this one.
    alone: Option<std::time::Duration>,
    /// The same waits since every other seat of its model stood too, for [`GIVES_WAY_WITHIN`]: a seat that waits itself
    /// counts as standing once it committed nothing for that part of the patience, not only for all of it.
    stood: Option<std::time::Duration>,
    /// What the device's other models had committed when it was last refused ([`FlowRuntime::others_progress`]).
    others: u64,
    /// **Whether the room road said this wait can still be lifted** when the seat was last refused (anything but
    /// [`crate::ports::BusyRoom::Nothing`]: a refusal not for room, or room on its way): such a seat is still a drain
    /// for another seat's wait, though it commits nothing while it waits, for as long as it keeps asking (its retry
    /// not overdue by the patience; a seat swapped out is asked nothing). Another seat beside it then waits to its
    /// own hard bound at most, as it does beside a seat that commits.
    liftable: bool,
}

/// **A batched decode the device refused**: a refused offer is spaced as a refused step is.
#[derive(Debug)]
struct OfferRefused {
    /// When it may be sent again, and the wait that set this.
    retry_at: Instant,
    wait: std::time::Duration,
    seats: Vec<RequestSlotId>,
    /// Whether the pool had no room for it.
    for_room: bool,
    /// The seats the last round over the others left out ([`ConcurrentServing::offer_within_blocks`]).
    left_out: Vec<RequestSlotId>,
}

/// **How many committed tokens a request's first text is waited for** ([`FlowRuntime::note_first_texts`]): a model
/// that reasons opens with a marker that is no text (one token, or a marker and a line's end), and its text starts right
/// behind it. A request that gives none past them (a tool call read whole) holds no other request's drafts any longer.
const FIRST_TEXT_TOKENS: usize = 4;

impl<R: FlowRuntime> Seat<R> {
    /// Whether this seat may take a decode turn: its flow still generates, **its whole prompt is
    /// written** and it is not swapped out. A seat whose prompt is part-way through its slices is
    /// neither a candidate nor a row of a batched pass, and it is not finished either.
    fn ready(&self) -> bool {
        self.flight.is_generating()
            && self.flight.prefill_remaining() == 0
            && self.swapped_at.is_none()
            && !self.waits_busy()
            && self.room_wait.is_none()
            && !self.waiting_for_release.is_some_and(Release::holds_writer)
    }

    /// **Whether this seat waits after a step or chunk its backend refused with no effect** ([`StepBusy`]), its retry
    /// not yet due, or is out in host memory.
    fn waits_busy(&self) -> bool {
        self.swapped_at.is_some()
            || self
                .step_busy
                .is_some_and(|busy| Instant::now() < busy.retry_at)
    }

    /// Whether this seat's next turn commits its **first** token: it may take a decode turn, it has
    /// committed nothing, and its next step asks the device for nothing (the token is the prompt's
    /// deciding row's, already answered by its last prefill chunk).
    fn awaits_first_token(&self) -> bool {
        self.ready()
            && self.flight.committed_tokens() == 0
            && self.flight.pending_decode().is_none()
    }

    /// Whether this seat's client still waits for its first text: its prompt is being written, or it is written, no text
    /// was given ([`crate::transport::SplitState::has_given_text`]) and fewer than [`FIRST_TEXT_TOKENS`] tokens are
    /// committed. A seat that waits itself, for room or after a `BUSY`, holds nobody.
    fn awaits_first_text(&self) -> bool {
        self.flight.is_generating()
            && self.swapped_at.is_none()
            && !self.waits_busy()
            && self.room_wait.is_none()
            && !self.waiting_for_release.is_some_and(Release::holds_writer)
            && !self.tower_wait
            && self.flight.committed_tokens() < FIRST_TEXT_TOKENS
            && self
                .split
                .as_ref()
                .is_some_and(|split| !split.has_given_text())
    }

    /// Whether this seat holds blocks of the pool now, or will as its prompt is written: it is in
    /// flight and not swapped out.
    fn holds_blocks(&self) -> bool {
        self.flight.is_generating() && self.swapped_at.is_none()
    }

    /// **Whether it came back from a swap and has written less than one top-up since**: the last to be swapped out, so no
    /// answer goes out and in for a few tokens while others can take its turn.
    fn just_returned(&self) -> bool {
        self.returned_at
            .zip(self.flight.pending_decode())
            .is_some_and(|(at, next)| next.position < at + crate::execute::TOP_UP_QUANTUM as u64)
    }
}

/// **How many requests the driver swapped out and brought back** (ADR-0055), and how many it had
/// to end by the capacity stop instead.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PreemptionCounts {
    /// Requests swapped out at a committed safe point.
    pub preempted: u64,
    /// Requests brought back and resumed.
    pub resumed: u64,
    /// Requests ended `length` with the capacity stop because no request could be swapped out, or
    /// a swapped one could not come back.
    pub capacity_stops: u64,
    /// The longest a request waited swapped out, in milliseconds.
    pub longest_wait_ms: u64,
    /// Answers that took a place from outside, others going out for them.
    pub turns: u64,
    /// Turns for which somebody went out and that brought nobody in, the store or the pool being short of something else.
    pub turns_lost: u64,
    /// How often a turn waited a boundary for a round that ran ahead, which the round before it then did without.
    pub turns_waited: u64,
    /// The time that those brought back waited, all together, in milliseconds.
    pub stood_ms: u64,
}

/// **How many slices a seat still prefilling may be passed over before it goes first.** A slice
/// goes first to the seat with the fewest prompt tokens left, so a stream of later, shorter
/// prompts could hold a long one back for ever; a seat that slices passed over this many times for
/// later seats takes the next one first, so a long prompt is written in at least one slice in
/// `PREFILL_STARVATION_SLICES + 1`. Since seating writes nothing (phase 2) every slice is counted.
pub const PREFILL_STARVATION_SLICES: usize = 3;

/// **Mixed rounds** (TF-P02-128, ADR-0062 slice S2): the planner's ([`tenta_schedule::planner::MixedRounds`]),
/// one of a backend's [`BackendRules`].
pub use tenta_schedule::DELTA_GROUP_TOKENS;
// a piece of a prompt is never as short as a decode run
const _: () = assert!(tenta_schedule::planner::DECODE_RUN_ROWS == tenta_pool_runtime::RING_CHAIN);
pub use tenta_schedule::planner::{
    BackendRules, CHUNK_RUN_MOST_TOKENS, CUT_PROMPT_PAST, CUT_SHARE_PERCENT, DRAFTER_VERIFY_TABLE,
    DraftBreakEven, MixedRounds, PRICED_DRAFTS, PackedCut, PackedRuns, Piece, TailBalance,
};

/// **What mixed rounds did** ([`ConcurrentServing::mixed_round_counts`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MixedRoundCounts {
    /// Rounds whose first prefill call carried decode rows.
    pub rounds: u64,
    /// Decode rows that rode those calls.
    pub rows: u64,
    /// Prompt chunks those rounds wrote, in the mixed call and the calls after it.
    pub chunks: u64,
    /// `prefill_rows` calls those rounds made, the mixed one included.
    pub calls: u64,
    /// Boundaries with decode rows and a prompt to write that ran today's round instead, all
    /// reasons together; each reason is counted below as well.
    pub declined: u64,
    /// ... because a seat drafted (no verify run rides).
    pub declined_drafts: u64,
    /// ... because the decode rows and one prompt chunk are more chunks than one call carries.
    pub declined_rows: u64,
    /// ... because the head of the order's chunk and the decode rows do not fit one pass.
    pub declined_narrow: u64,
    /// ... because the decode gap holds less than the least piece beside the decode rows
    /// ([`Piece::floor`]), so the prompt's call ran on its own.
    pub declined_gap: u64,
    /// ... because the executor prepared nothing for the call (a refusal, nothing moved).
    pub declined_refused: u64,
}

impl MixedRoundCounts {
    fn decline(&mut self, reason: fn(&mut Self) -> &mut u64) {
        self.declined = self.declined.saturating_add(1);
        let counter = reason(self);
        *counter = counter.saturating_add(1);
    }
}

/// **One prefill slice in progress**, packed or lone: its budget, when it started, what its calls cost, the seats it
/// wrote and the last of them (`ConcurrentServing::run_packed_slice`, `ConcurrentServing::prefill_turn`). **A slice
/// paused for a decode round** (ADR-0062 amendment of 2026-12-05, [`tenta_schedule::planner::decode_round_due`]) keeps
/// all of it, the seat it was writing and when it paused, and goes on at the next boundary with its hold moved by the
/// pause ([`ConcurrentServing::slice_for_turn`]): a slice is closed, and its passed-over seats counted, only where it
/// ends. A packed slice with no decoder waiting pauses after each call whose prompt goes on, so the server seats arrivals into
/// its next.
struct PromptSlice {
    hold: tenta_schedule::planner::Slice,
    price: tenta_schedule::planner::ObservedCost,
    written: Vec<RequestSlotId>,
    last: Option<Turn>,
    calls: usize,
    chunks: usize,
    /// The seat whose prompt the slice was writing when it paused, which it goes on with.
    carrying: Option<RequestSlotId>,
    /// When the slice paused, by the slice clock; `None` while it runs.
    paused_at: Option<Instant>,
    /// **The call the slice runs leads a burst** ([`ConcurrentServing::leads_the_burst`]): its head, once written, ends
    /// the slice, so its first token goes out before the burst's first packed call.
    leading: bool,
}

impl PromptSlice {
    fn open(budget: std::time::Duration, started: Instant) -> Self {
        Self {
            hold: tenta_schedule::planner::Slice::open(budget, started),
            price: tenta_schedule::planner::ObservedCost::default(),
            written: Vec::new(),
            last: None,
            calls: 0,
            chunks: 0,
            carrying: None,
            paused_at: None,
            leading: false,
        }
    }

    /// The next slice in this one's place, in the same turn: what its calls cost and the turn's last answer stay.
    fn reopen(&mut self, budget: std::time::Duration, now: Instant) {
        let next = Self::open(budget, now);
        *self = Self {
            price: std::mem::take(&mut self.price),
            last: self.last.take(),
            ..next
        };
    }
}

/// **The decode gap one slice segment keeps** (ADR-0062 amendment of 2026-12-05): the backend's gap, when the last
/// decode round's offer began, when the segment began and the driver's figure of a round's cost. Built only where
/// decoders wait ([`ConcurrentServing::gap_clock`]).
#[derive(Clone, Copy, Debug)]
struct GapClock {
    gap: std::time::Duration,
    offer: Instant,
    segment: Instant,
    round_cost: std::time::Duration,
    /// The least a prompt gets of a round ([`BackendRules::cut_share_percent`]).
    percent: u32,
    /// What prompts have run since the last round ([`ConcurrentServing::gap_written`]).
    written: std::time::Duration,
    /// What the gap before left of its share ([`ConcurrentServing::gap_owed`]).
    owed: std::time::Duration,
}

impl GapClock {
    /// The gap once prompts have run `written` of it: a slice reads its clock once and runs several calls.
    fn after(self, written: std::time::Duration) -> Self {
        Self { written, ..self }
    }

    fn share(&self) -> tenta_schedule::planner::GapShare {
        tenta_schedule::planner::GapShare {
            gap: self.gap,
            round_cost: self.round_cost,
            percent: self.percent,
            written: self.written,
            owed: self.owed,
        }
    }

    /// **What a packed call is offered at `now`** ([`tenta_schedule::planner::GapShare::budget`]), `start` what its first
    /// segment runs past its budget.
    fn prompt_budget(&self, now: Instant, start: std::time::Duration) -> u16 {
        let since = now.saturating_duration_since(self.offer);
        self.share().budget(since, start)
    }

    /// **Whether a call behind another in this gap waits for the decoders' round**
    /// ([`tenta_schedule::planner::GapShare::is_spent`]).
    fn share_is_spent(&self, now: Instant, start: std::time::Duration) -> bool {
        let since = now.saturating_duration_since(self.offer);
        self.share().is_spent(since, start)
    }

    /// Whether the slice pauses at `now` for a decode round before a call priced `next_call`
    /// ([`tenta_schedule::planner::decode_round_due`]).
    fn due(&self, now: Instant, next_call: std::time::Duration) -> bool {
        tenta_schedule::planner::decode_round_due(
            self.gap,
            now.saturating_duration_since(self.offer),
            next_call,
            now.saturating_duration_since(self.segment),
            self.round_cost,
        )
    }

    /// **Whether a packed call yields to a decode round first at `now`** (ABI 82, a backend that states a packed cut):
    /// where the gap leaves it no more than the share it gets whatever is left ([`tenta_schedule::planner::cut_share`]),
    /// and only where a round would leave the call more. The gap runs from offer to offer, so right after a round the call
    /// is left the gap less that round's cost: where that is the share or less (a round of 80 ms beside a gap of 125 ms) no
    /// round helps, and the call goes now, as a call that cannot be cut goes. Yielding there, with a yield cleared by every
    /// round, wrote no prompt until the decoders ended (Muse Glimmer on the GB10, TF-P02-141: seven 1K clients waited 22 s
    /// beside an eighth's 256 tokens). Near that line the time since the offer decides, which holds the host's work between
    /// the round's turns where `round_cost` does not, so a call yields once and then goes ([`ConcurrentServing::gap_yielded`]).
    /// Behind another call it yields as well where that one spent the gap's share ([`Self::share_is_spent`], `start` as
    /// there): a round leaves it a share again, however long the round is.
    fn yields_a_round(&self, now: Instant, start: std::time::Duration) -> bool {
        let share = tenta_schedule::planner::cut_share(self.gap, self.round_cost, self.percent);
        let left = self
            .gap
            .saturating_sub(now.saturating_duration_since(self.offer));
        self.share_is_spent(now, start)
            || left <= share && self.gap.saturating_sub(self.round_cost) > share
    }

    /// **Whether a picture's window that would begin at `now` yields to a decode round first**: where a quarter or more of
    /// what a round leaves of the gap is spent, on the request's own admission for one. A window's first segment is its
    /// patches' way in and one block at the least, whatever it is offered: 78 ms for 12,100 patches on the GB10, which
    /// begun with 37 ms of a gap of 125 left kept eight readers waiting 170 ms (TF-P02-142).
    fn yields_a_beginning(&self, now: Instant) -> bool {
        let left = self
            .gap
            .saturating_sub(now.saturating_duration_since(self.offer));
        left < self.gap.saturating_sub(self.round_cost) * 3 / 4
    }
}

/// The wall clock in milliseconds since the Unix epoch, for a diagnostic line a client's own clock can be read beside.
fn unix_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_millis())
}

/// The positions that a seat which stands at `position` holds.
fn positions_of(position: u64) -> usize {
    usize::try_from(position).unwrap_or(usize::MAX)
}

/// **Now, by the clock the slice is timed by**: the runtime's device clock where it keeps one (a test fixture's virtual
/// time), else the wall clock.
fn slice_now<R: FlowRuntime>(runtime: &R) -> Instant {
    runtime.slice_clock().unwrap_or_else(Instant::now)
}

/// **A mixed round's first call**: its prompt chunks, then its riding decode rows with their marks.
type MixedCall = (
    Vec<(RequestSlotId, crate::execute::PrefillChunk)>,
    Vec<crate::execute::MixedStep>,
);

/// **A prompt chunk run that the backend stopped** (ABI 93, [`BackendRules::run_segment`]): its seat and request, its first
/// position and its chunks as they were offered. `owed` says that another prompt's call went ahead of it since its last segment.
#[derive(Clone, Debug)]
struct HeldRun {
    slot: RequestSlotId,
    request: RequestId,
    first: u64,
    chunks: Vec<crate::execute::PrefillChunk>,
    /// The time its segments took so far.
    spent: std::time::Duration,
    owed: bool,
}

/// What came of offering a prompt chunk run ([`ConcurrentServing::offer_run`]).
enum RunStep {
    /// The executor ran none of it.
    Nothing,
    /// The backend stopped it, and the turn of its request.
    Stopped(Option<Turn>),
    /// Its chunks are taken.
    Taken(SliceStep),
}

/// A pending chunk of the prompt on `slot` as a call carries it.
fn chunk_on(
    slot: RequestSlotId,
    pending: tenta_request_runtime::stub::PendingPrefill,
) -> (RequestSlotId, crate::execute::PrefillChunk) {
    let chunk = crate::execute::PrefillChunk {
        slot,
        first_position: pending.first_position,
        tokens: pending.tokens,
        decides: pending.decides,
        prompt_end: pending.prompt_end,
    };
    (slot, chunk)
}

/// The position behind `chunk`'s last row.
fn end_of(chunk: &crate::execute::PrefillChunk) -> usize {
    usize::try_from(chunk.first_position)
        .unwrap_or(usize::MAX)
        .saturating_add(chunk.tokens.len())
}

/// **A seat's next prompt chunks**, at most `most`, each its prompt's own pinned chunk.
fn run_chunks<R: FlowRuntime>(
    seat: &Seat<R>,
    most: usize,
) -> Vec<(RequestSlotId, crate::execute::PrefillChunk)> {
    let slot = seat.flight.slot();
    let run = seat.flight.pending_prefill_run(most);
    run.into_iter()
        .map(|pending| chunk_on(slot, pending))
        .collect()
}

/// **A seat's next chunk, and those behind it up to `count`** ([`run_chunks`]): the next one alone where the seat runs no
/// run, as a prompt with a picture does.
fn next_chunks<R: FlowRuntime>(
    seat: &Seat<R>,
    count: usize,
) -> Vec<(RequestSlotId, crate::execute::PrefillChunk)> {
    if count > 1 {
        let run = run_chunks(seat, count);
        if !run.is_empty() {
            return run;
        }
    }
    let next = seat.flight.pending_prefill();
    next.map(|pending| chunk_on(seat.flight.slot(), pending))
        .into_iter()
        .collect()
}

/// What a packed slice does after one of its calls.
enum SliceStep {
    /// A seat of the call was refused and abandoned: the turn names it.
    Failed(Turn),
    /// The slice is over.
    Stop,
    /// The next call, carrying this seat's prompt first where one is named.
    Carry(Option<RequestSlotId>),
    /// **A decode round first** ([`GapClock::due`]): the slice pauses, carrying this seat's prompt when it goes on.
    Pause(Option<RequestSlotId>),
}

/// **The seats a swap is asked of, in the order it asks them** (ADR-0055): the decoding seats
/// (`ready`, in admission order) at `from` or after it, the most recently admitted first.
///
/// (A seat held at the boundary for another model's give, `Seat::room_wait`, is not ready, so it is never a victim
/// while it is held: its blocks stay with it until its hold ends, by the room landing or by its patience.)
/// **What the lone-busy rule reads of a neighbour seat** ([`neighbour_live`]).
#[derive(Clone, Copy, Debug, Default)]
struct NeighbourStanding {
    /// Its flow still generates.
    generating: bool,
    /// It committed a step or a chunk within the patience.
    progressed: bool,
    /// Its own wait can be lifted, and it still asks within the patience.
    liftable: bool,
    /// Its prompt is still being written.
    writing_prompt: bool,
    /// It waits on a refused step itself.
    waiting: bool,
}

/// **Whether a neighbour keeps a waiting seat's room liftable** (the lone-busy rule of `wait_after_busy`): a generating
/// seat that progressed within the patience, whose own liftable wait still asks, or whose prompt is still being written
/// while it does not wait itself (a prompt pass in flight, which commits nothing until it lands).
const fn neighbour_live(seat: NeighbourStanding) -> bool {
    seat.generating && (seat.progressed || seat.liftable || (seat.writing_prompt && !seat.waiting))
}

/// **Whom a shortage swaps out**: the decoding seats from the short one on, youngest first, those that have just come back
/// from a swap last.
pub(crate) fn victim_order(ready: &[bool], returned: &[bool], from: usize) -> Vec<usize> {
    let is = |of: &[bool], index: usize| of.get(index).copied().unwrap_or(false);
    let mut order: Vec<usize> = (from..ready.len())
        .rev()
        .filter(|index| is(ready, *index))
        .collect();
    order.sort_by_key(|index| is(returned, *index));
    order
}

/// **What a shortage of a growing answer finds in a seat admitted behind it** ([`ConcurrentServing::swap_out_youngest`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PromptBehind {
    /// It writes its answer, is out, or gave way as often as it may.
    No,
    /// It is at its prompt and nobody has read a word of it: it can go.
    Goes,
    /// The same, but a pass of its prompt has begun and not ended.
    InAPass,
}

/// **Which prompts give way to the answer at `short`**: those admitted behind it, the latest first.
pub(crate) fn prompts_behind(seats: &[PromptBehind], short: usize) -> Vec<usize> {
    (short.saturating_add(1)..seats.len())
        .rev()
        .filter(|index| seats.get(*index) == Some(&PromptBehind::Goes))
        .collect()
}

/// What [`ConcurrentServing::swap_out_youngest`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Preempted {
    /// The seat at this index was swapped out.
    Out(usize),
    /// The seat at this index refused its swap and was abandoned (it is no longer seated).
    Abandoned(usize),
    /// No seat could be swapped out.
    Nobody,
}

/// One seated request's counters ([`ConcurrentServing::seat_progress`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeatProgress {
    pub request: RequestId,
    /// The seat this request runs on, which names its blocks.
    pub slot: RequestSlotId,
    /// The prompt as admitted, in tokens.
    pub prompt_tokens: u64,
    /// The tokens committed so far.
    pub generated_tokens: u64,
    /// The most tokens it may generate.
    pub max_tokens: u64,
    /// Whether its prompt is still being written, slice by slice.
    pub prefilling: bool,
    /// Whether it is swapped out to host memory, waiting for blocks (ADR-0055).
    pub swapped: bool,
}

/// What one turn of [`ConcurrentServing::advance`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    /// The scheduler granted this request the turn and it committed a token.
    Stepped {
        request: RequestId,
        slot: RequestSlotId,
    },
    /// The scheduler granted this request the turn and its run ended on it. Its answer is now
    /// available from [`ConcurrentServing::take_answers`] and its slot has been released.
    Finished {
        request: RequestId,
        slot: RequestSlotId,
    },
    /// The scheduler granted this request the turn and **its step refused** — or its run ended and
    /// **its close refused**, which the live re-check at finalization can.
    ///
    /// The seat is gone and its slot has been released through the same lifecycle a finished seat's
    /// is, but no answer was produced: a run that stopped part-way is not an answer, and
    /// `finish_generation` is not called for one. The refusal itself is in
    /// [`ConcurrentServing::take_failures`], paired with the request it belongs to.
    ///
    /// **This variant exists because a driver holding several seats cannot answer with `Err`.** A
    /// refusal that came back out of `advance` said only *that* a step failed; with one seat in
    /// flight the caller knew whose it was, and with two it would have had to guess — and the guess
    /// would have written one client's failure onto another client's socket.
    Failed {
        request: RequestId,
        slot: RequestSlotId,
    },
    /// **No seat could step, and this one's prompt took a prefill slice** (the last seat the slice
    /// wrote). Its prompt is not yet all written: a seat whose prompt the slice finished steps in
    /// the same turn, and the turn names that step.
    Prefilled {
        request: RequestId,
        slot: RequestSlotId,
    },
    /// Nothing was seated that could take a turn.
    Idle,
}

impl Turn {
    /// Which request took the turn, where one did.
    #[must_use]
    pub const fn request(self) -> Option<RequestId> {
        match self {
            Self::Stepped { request, .. }
            | Self::Finished { request, .. }
            | Self::Failed { request, .. }
            | Self::Prefilled { request, .. } => Some(request),
            Self::Idle => None,
        }
    }

    /// Which slot the turn ran on, where one did.
    #[must_use]
    pub const fn slot(self) -> Option<RequestSlotId> {
        match self {
            Self::Stepped { slot, .. }
            | Self::Finished { slot, .. }
            | Self::Failed { slot, .. }
            | Self::Prefilled { slot, .. } => Some(slot),
            Self::Idle => None,
        }
    }
}

/// Several requests in flight at once, over one backend, with `tenta-scheduler` choosing between
/// them.
pub struct ConcurrentServing<R: FlowRuntime> {
    entry: ServingEntry,
    scheduler: OnlineScheduler,
    batch: Option<ContinuousBatch>,
    /// The device sequence pool. Its capacity is the backend's declared `request_slots` upper
    /// bound, never a constant.
    slots: SlotRegistry,
    seated: Vec<Seat<R>>,
    /// Whether the standstill the seats are in has been said ([`Self::note_standstill`]).
    standstill_said: bool,
    finished: Vec<ServingAnswer>,
    /// The requests whose step refused, with the refusal each one refused with.
    ///
    /// The mirror of `finished`, and separate from it for the reason that variant is separate: a
    /// failed run has no answer, so it cannot be carried in a list of answers, and a caller that
    /// writes answers to sockets has to be able to tell the two apart without inspecting one.
    failures: Vec<(RequestId, ServingRefusal)>,
    /// The isolation mode the backend declared, kept so a refusal can name it.
    isolation: ExecutionIsolationMode,
    seats: u32,
    /// **Whether the backend hands seats out on demand** (ABI 41 group 38, ADR-0067), read once
    /// from the runtime. `false` is the fixed model: every id below `seats` was provisioned at load.
    dynamic: bool,
    /// **The seat ids the backend has handed out and not taken back**, seated or idle. Always empty
    /// in the fixed model.
    acquired: BTreeSet<u32>,
    /// **The acquired seats an encoder group borrows** (ADR-0067): an encode word runs on a seat that
    /// holds no positions before or after it, so the seat keeps nothing worth giving back and stays
    /// acquired between groups. Without this a burst of encoder requests acquired and retired its
    /// seats every round and ran one request to a pass (the lent list held the one idle seat).
    /// [`Self::retire_cold_seats`] leaves these alone.
    encoder_kept: BTreeSet<u32>,
    /// The free seats the last `get_seat_supply` counted that no acquire has spent yet.
    supply_credit: u64,
    next_work: u64,
    next_attempt: u64,
    /// Regions the plan has published. One, because one plan variant is what
    /// `FlowRuntime::plan_variants` offers on this path.
    published_regions: BTreeSet<RegionId>,
    settled_events: BTreeSet<EventId>,
    instances: Vec<DeviceInstance>,
    /// **The seats of the last batched pass — decode or verify — that have not taken their turn
    /// yet, and those that have** (TF-P02-021 phase 2). While the pass has unclaimed rows, a seat
    /// that already took its turn is not granted another, so every row of the pass is claimed
    /// before the next pass forms; the scheduler still chooses among the rest of the pass, and a
    /// seat outside it waits for the next one. Without it a seat that commits several tokens a turn falls behind on
    /// fairness, and its prepared rows wait while the others step alone.
    round_waiting: Vec<RequestSlotId>,
    round_stepped: Vec<RequestSlotId>,
    /// The last batched decode the device refused ([`Self::offer_batched_decode`]), until one is prepared.
    offer_refused: std::cell::RefCell<Option<OfferRefused>>,
    /// How long one prefill slice runs at most ([`tenta_schedule::planner::HOLD`]).
    prefill_slice: std::time::Duration,
    /// **The requests queued for this driver and not seated yet** ([`Self::note_queued`]): a prompt chunk run (ABI 72)
    /// is planned only with none.
    queued: usize,
    /// [`LONE_BUSY_PATIENCE`], or a test's.
    lone_busy_patience: std::time::Duration,
    /// **The backend's pass rules** ([`Self::set_rules`]): the rows one batched prefill call may carry (at most one
    /// chunk's width when zero or smaller) and the mixed-round declaration (`None`, the default, keeps today's round
    /// exactly), which the planner composes each call's word by.
    rules: BackendRules,
    /// **Whether every prompt call prints its stated cost against what it took** ([`Self::set_pass_cost_lines`],
    /// `--diagnostics pass-cost`): off by default, and nothing prints where the backend states no row.
    pass_cost_lines: bool,
    /// **Whether every packed prompt call prints a line** ([`Self::set_packed_call_lines`], `tenta --diagnostics
    /// packed-calls`, ABI 82): its chunks, rows, whether decoders waited, the budget offered and what the backend did.
    packed_call_lines: bool,
    /// What preemption by swap has done so far ([`Self::preemption_counts`]).
    preemption: PreemptionCounts,
    /// The lengths of the last answers and the price of a turn.
    turns: crate::turns::Turns,
    /// Whether copies were made at this boundary for an answer to take another's place, whatever came of it: they stand in the
    /// decoders' gap where a prompt's piece would.
    turned: bool,
    /// The same of the boundary before: two in a row would leave a prompt that is being written no piece.
    turned_before: bool,
    /// At how many boundaries in a row a turn waited for the rounds that ran ahead ([`Self::takes_a_turn`]): the next one starts none
    /// behind it.
    turn_waits: u8,
    /// How many times a seat was held at the boundary for another model's give ([`Self::room_waits`]).
    room_waits: u64,
    /// What mixed rounds did so far ([`Self::mixed_round_counts`]).
    mixed_counts: MixedRoundCounts,
    /// **The slice paused for a decode round** (ADR-0062 amendment of 2026-12-05), which the next boundary's prompt
    /// calls go on with ([`Self::slice_for_turn`]).
    open_slice: Option<PromptSlice>,
    /// When the last decode round's offer began, by the slice clock: what a slice's decode gap is measured from.
    last_offer: Option<Instant>,
    /// **The offer before [`Self::last_offer`]**, which the gap is measured from again where the round that offer opened
    /// ran no device pass ([`Self::note_round_turn`]).
    offer_before: Option<Instant>,
    /// **A packed slice gave its boundary to a decode round** ([`Self::prefill_turn_packed`]), not again until one of its
    /// calls has gone: neither a decoder that cannot step nor rounds a little longer than their price starve the prompts.
    gap_yielded: bool,
    /// **What packed calls that the backend cuts have run since the last round that stepped a decoder** (TF-P02-142): a gap
    /// holds one share of a round for prompts ([`tenta_schedule::planner::GapShare`]), whichever calls run it.
    gap_written: std::time::Duration,
    /// What the gap before left of that share, because a segment ends with a layer ([`tenta_schedule::planner::GapShare::owes`]).
    gap_owed: std::time::Duration,
    /// **The seats of the burst the last lead was written ahead of** ([`Self::leads_the_burst`]): while one of them is
    /// seated with its prompt left, no decode gap is kept ([`Self::gap_clock`]), so the burst's packed calls run whole
    /// and the lead's decode rounds go between them, never cutting them.
    led_burst: Vec<RequestId>,
    /// **The request the last lead was written for** ([`Self::leads_the_burst`]): it goes on leading, by request, until
    /// its prompt is written, wherever its run or a room or snapshot cut stops it first.
    burst_leader: Option<RequestId>,
    /// **The requests seated before a seat a slice's call refused and abandoned** (the review of ead4ee887, its H1): the
    /// abandoned seat has left `seated` by the slice's end, so the starvation guard counts these as passed over by it,
    /// as it would have had the seat survived ([`Self::count_passed_over_slots`]).
    passed_by_refused: Vec<RequestId>,
    /// **What the last packed call's first cut segment ran past its budget** (ABI 82): the pass's start, taken off the
    /// next call's first budget ([`tenta_schedule::planner::GapShare`]).
    cut_start_overrun: std::time::Duration,
    /// **What one decode round costs, as this driver saw it**: the time of each round's own offer and claims, on the
    /// slice clock and inside this driver's turns only (never the boundary's other work, nor another model's turns on
    /// the loop), decayed by a quarter a round. `None` before a round was seen.
    round_cost: Option<std::time::Duration>,
    /// **What a round costs in which nobody's drafts are checked**, by the same clock and rule: what the rounds beside a
    /// prompt cost where all of them are plain ([`Self::cost_beside_a_prompt`]).
    plain_cost: Option<std::time::Duration>,
    /// What those rounds cost by their rows.
    plain_prices: tenta_schedule::planner::RowPrices,
    /// Whether the open round checks drafts ([`Self::offer_batched_decode`]).
    round_checks: std::cell::Cell<bool>,
    /// What a round costs by its rows, by the same clock ([`Self::room_for_rows`]).
    row_prices: tenta_schedule::planner::RowPrices,
    /// What a prompt row costs beside a round: what the next round's piece is sized by ([`Self::mixed_call`]).
    piece_cost: tenta_schedule::planner::PieceCost,
    /// The rows of the open round, and of the last one that ran a device pass.
    round_rows: [usize; 2],
    /// Whether the round of all follows the open one in the same gap: it steps one client ahead of others' first tokens
    /// ([`Self::steps_before_first_tokens`]), or left seats out for want of room ([`Self::offer_within_blocks`]).
    round_leads: bool,
    /// Whether the round now claimed is of first tokens alone and the round of all follows it, before any prompt's call of its
    /// own ([`Self::firsts_go_first`]).
    firsts_lead: bool,
    /// Whether the device took several steps in one round yet.
    rounds_batch: bool,
    /// When the last round that stepped a decoder was claimed whole: its texts are out.
    last_texts: Option<Instant>,
    /// When the last round ended, if it was over when it was asked for and its time no price ([`Self::note_round_turn`]).
    round_was_over: Option<Instant>,
    /// Whether a prompt's call ran since the last round.
    a_prompt_ran: bool,
    /// The time the open round's own turns have taken so far ([`Self::round_cost`]); `None` outside a round.
    round_spent: Option<std::time::Duration>,
    /// **The runtime's device passes when the open round began** ([`crate::ports::FlowRuntime::device_passes`]): a
    /// round whose turns ran more than two was walked seat by seat ([`round_was_walked`]), and its time is not taken
    /// into [`Self::round_cost`].
    round_passes: u64,
    /// The rounds that have stepped a decoder so far ([`Self::rounds_stepped`]).
    rounds_stepped: u64,
    /// The slices opened, the pauses taken and the prompt passes cut so far ([`Self::decode_gap_counts`]).
    gap_counts: (u64, u64, u64),
    /// **The prompt call the backend cut and holds** (ABI 80; a packed call's, ABI 82): each chunk as it was offered beside
    /// its request, in call order, of the call the backend answered [`crate::execute::PrefillCut::Cut`] for. Until
    /// that call is written, it is the next call, re-issued exactly (the same chunks in the same order, nothing packed
    /// beside it, never the first of a chunk run), and it always carries a budget
    /// ([`tenta_schedule::planner::HELD_CUT_BUDGET_MS`] where no decoder waits), so the backend goes on from the layer it
    /// left: a call with no budget, a chunk run or another chunk beside it would run the pass again from its first layer
    /// (six cuts given up so on the Apple GPU's served 4 and 8 x 8.3K prompts of 2026-12-10,
    /// `evidence/TF-P02-140/apple-qwen4-8k-concurrency-20261210.md`). A call one of whose chunks its seat no longer has
    /// next (written, its seat released, cancelled, refused, swapped or held for room, its slot taken by a later request)
    /// cannot be re-issued, so the record lapses by itself and the call's other seats are packed afresh; the backend gives
    /// the cut up on the word that moved the seat (a release, a park, a spill), or on the first segment of the next call
    /// it cuts, and runs that call from its first layer ([`Self::held_call`]).
    held_cut: Option<Vec<(RequestId, crate::execute::PrefillChunk)>>,
    /// The time its segments took so far.
    held_cut_spent: std::time::Duration,
    /// The rows and the time of the last call that carried a run of chunks and ended.
    last_run_call: Option<(usize, std::time::Duration)>,
    /// **The run of a lone prompt that stands between two of its segments** (ABI 93). Other seats' words run in between: a
    /// prompt that arrived behind the run goes ahead of it with one call, and then the run has a segment before the next
    /// prompt has its call. Its own seat is held out of every other call, which would give up what it has run. The record
    /// lapses as a held cut's does ([`Self::held_run_chunks`]).
    held_run: Option<HeldRun>,
    /// The request and the first position of the last run given up for a boundary inside it ([`Self::settle_held_run`]).
    run_given_up: Option<(RequestId, u64)>,
    /// **The request whose picture the tower stopped in** (ABI 91): its window goes before any other window, which would
    /// give up what it has run. A request that has left names no seat, so the record lapses by itself.
    stopped_window: Option<RequestId>,
    /// **The seats whose decode row rode the last mixed call and has not been claimed yet**: they
    /// form the round that follows, so the next round boundary — where a seat may be swapped out —
    /// comes only once each has taken the row its device already computed.
    mixed_riding: Vec<RequestSlotId>,
}

impl<R: FlowRuntime> ConcurrentServing<R> {
    /// How many bytes one device slot's zeroization covers.
    ///
    /// The same figure `ExecutorFlowRuntime` uses for the flow's own registry, because it is the
    /// same slot seen from the other side. It is a *witness* size, not a cache size: what the
    /// registry overwrites and hashes is the buffer it owns, and a device's key and value cache is
    /// released by the backend that allocated it.
    const SLOT_BYTES: usize = 4096;

    /// Builds the concurrent driver over an entry and the runtime whose backend will serve it.
    ///
    /// **The seat count comes off the backend and nothing else.** A runtime that declares nothing
    /// is refused here rather than given one seat by default: an unstated capability is not a
    /// capability, and the whole point of this round is that the number of requests this engine
    /// serves is a fact somebody stated and not a literal somebody typed.
    pub fn over(entry: ServingEntry, runtime: &R) -> ServingResult<Self> {
        let declarations =
            runtime
                .declarations()
                .ok_or(ServingRefusal::ConcurrencyNotDeclared {
                    admitted: 0,
                    asked: 1,
                })?;
        let defects = declarations.concurrency.inconsistencies();
        if !defects.is_empty() {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "the concurrency declaration",
                reason: defects
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", "),
            });
        }
        let seats = *declarations.concurrency.request_slots.end();
        let slots = SlotRegistry::new(seats, Self::SLOT_BYTES).map_err(|error| {
            ServingRefusal::ExecutorRefused {
                subject: "the device slot pool",
                reason: format!("{error}"),
            }
        })?;
        // **A second seat needs an active mask, and this is where that is checked.**
        //
        // Requests arrive at different times, so putting a second one beside a first is a change to
        // a running batch's composition — `BatchMutationKind::Join` — and
        // `BatchMutationProtocol::admits` reads that off `BatchMutationCapabilities::active_mask`.
        // A backend that declares two seats and no active mask can only run two sequences that
        // *started together*, which is what `Session::serve_batch` does and why it insists every
        // prompt in the batch is the same length. That is a batch API, not a serving path, so the
        // pair is refused here rather than discovered on the second request.
        let protocol = BatchMutationProtocol::new(declarations.batch_mutation.clone());
        if seats > 1 && !protocol.admits(tenta_executor::mutation::BatchMutationKind::Join) {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "the concurrency declaration",
                reason: format!(
                    "declares room for {seats} requests and no active mask, so a second request                      could never join a batch that is already running"
                ),
            });
        }
        // No batch below two seats, and that is a statement rather than an optimisation. A batch is
        // a thing whose *composition* can change; one request is not a composition, the grouping
        // predicate has nothing to compare it with, and the isolation question — may these two sit
        // together? — has no second party. A `ContinuousBatch` of cardinality one would answer
        // every question vacuously and look like a check.
        //
        // Cross-tenant batching is `Absent` and it is not an oversight either. `CLAUDE.md` requires
        // a capability *and* a policy; the capability is the backend's `cross_tenant_batching` and
        // the policy is a deployment's, and no policy source is installed here. Declaring it from
        // the capability alone would be the serving core writing the policy it is supposed to be
        // asking.
        let batch = if seats > 1 {
            Some(
                ContinuousBatch::open(
                    declarations.isolation,
                    protocol,
                    CrossTenantBatching::Absent,
                    seats,
                )
                .map_err(|error| ServingRefusal::SchedulerRefused {
                    subject: "the continuous batch",
                    reason: format!("{error:?}"),
                })?,
            )
        } else {
            None
        };
        let fairness = FairnessLedger::under(fairness_policy(&entry)?);
        Ok(Self {
            entry,
            scheduler: OnlineScheduler::new(ObjectiveFunction::new(default_weights()?), fairness),
            batch,
            slots,
            seated: Vec::new(),
            standstill_said: false,
            round_waiting: Vec::new(),
            round_stepped: Vec::new(),
            queued: 0,
            offer_refused: std::cell::RefCell::new(None),
            prefill_slice: tenta_schedule::planner::HOLD,
            lone_busy_patience: LONE_BUSY_PATIENCE,
            rules: BackendRules::UNBATCHED,
            pass_cost_lines: false,
            packed_call_lines: false,
            preemption: PreemptionCounts::default(),
            turns: crate::turns::Turns::default(),
            turned: false,
            turned_before: false,
            turn_waits: 0,
            room_waits: 0,
            mixed_counts: MixedRoundCounts::default(),
            mixed_riding: Vec::new(),
            open_slice: None,
            last_offer: None,
            offer_before: None,
            gap_yielded: false,
            gap_written: std::time::Duration::ZERO,
            gap_owed: std::time::Duration::ZERO,
            led_burst: Vec::new(),
            burst_leader: None,
            passed_by_refused: Vec::new(),
            cut_start_overrun: std::time::Duration::ZERO,
            round_cost: None,
            plain_cost: None,
            plain_prices: tenta_schedule::planner::RowPrices::default(),
            round_checks: std::cell::Cell::new(false),
            row_prices: tenta_schedule::planner::RowPrices::default(),
            piece_cost: tenta_schedule::planner::PieceCost::default(),
            round_rows: [0; 2],
            round_leads: false,
            firsts_lead: false,
            rounds_batch: false,
            last_texts: None,
            round_was_over: None,
            a_prompt_ran: false,
            round_spent: None,
            round_passes: 0,
            rounds_stepped: 0,
            gap_counts: (0, 0, 0),
            held_cut: None,
            held_cut_spent: std::time::Duration::ZERO,
            last_run_call: None,
            held_run: None,
            run_given_up: None,
            stopped_window: None,
            finished: Vec::new(),
            failures: Vec::new(),
            isolation: declarations.isolation.mode,
            seats,
            dynamic: runtime.dynamic_seats(),
            acquired: runtime
                .held_seats()
                .into_iter()
                .map(RequestSlotId::get)
                .collect(),
            encoder_kept: BTreeSet::new(),
            supply_credit: 0,
            next_work: 1,
            next_attempt: 1,
            published_regions: BTreeSet::from([RegionId::new(0)]),
            settled_events: BTreeSet::new(),
            instances: vec![DeviceInstance::with_free_memory(
                device_identity()?,
                DECLARED_FREE_MEMORY,
            )],
        })
    }

    /// **Prefill slices of at most `slice`** from now on, in place of [`tenta_schedule::planner::HOLD`]. A zero
    /// slice runs exactly one chunk per slice, which is how a test pins the interleaving.
    pub const fn set_prefill_slice(&mut self, slice: std::time::Duration) {
        self.prefill_slice = slice;
    }

    /// **How many requests wait to be seated on this driver**, told by the serving loop before each turn: a prompt chunk
    /// run (ABI 72, [`tenta_schedule::planner::plan_chunk_run`]) is planned only where none waits, so a request queued
    /// during a run is not held behind it.
    pub const fn note_queued(&mut self, queued: usize) {
        self.queued = queued;
    }

    /// [`LONE_BUSY_PATIENCE`] from now on, for a test of the wait nothing can lift.
    pub const fn set_lone_busy_patience(&mut self, patience: std::time::Duration) {
        self.lone_busy_patience = patience;
    }

    /// **What this driver still has to do for its seats when a turn stepped nothing** (the review of c7cb7cf4b: the
    /// round took an idle turn with no `BUSY` retry due for a dead model, and two live states look exactly so): a seat
    /// whose flow has ended is closed and answered at the next turn ([`IdleBusiness::Again`], a seat the capacity stop
    /// just ended among them); a seat swapped out waits to come back and a seat refused with no effect for its retry
    /// ([`IdleBusiness::Until`], the earliest); only a driver with none of these has nothing left
    /// ([`IdleBusiness::Nothing`]).
    #[must_use]
    pub fn idle_business(&self) -> IdleBusiness {
        if self.seated.iter().any(|seat| !seat.flight.is_generating()) {
            return IdleBusiness::Again;
        }
        let now = Instant::now();
        let waits = self.seated.iter().filter_map(|seat| {
            match (seat.step_busy, seat.swapped_at) {
                // asked to come back at every boundary: looked at again after the least wait; a seat held for another
                // model's give the same
                (_, Some(_)) => Some(now + STEP_BUSY_RETRY_LEAST),
                (Some(busy), None) => Some(busy.retry_at),
                (None, None) if matches!(seat.waiting_for_release, Some(Release::Copy { .. })) => {
                    Some(now + STEP_BUSY_RETRY_LEAST)
                }
                (None, None) => seat.room_wait.map(|_| now + STEP_BUSY_RETRY_LEAST),
            }
        });
        waits
            .min()
            .map_or(IdleBusiness::Nothing, IdleBusiness::Until)
    }

    /// **Ends a seated request the caller can no longer serve** (the serve round's request whose driver can produce
    /// no outcome for it): its seat is closed and released, its promise, blocks and records given back, exactly as a
    /// refused step's are ([`Self::abandon_seat`]). **The caller answers it**: the refusal is not left in
    /// [`Self::take_failures`]. `false` for a request this driver does not hold.
    pub fn abandon(
        &mut self,
        request: RequestId,
        refusal: ServingRefusal,
        runtime: &R,
    ) -> ServingResult<bool> {
        let Some(index) = self.index_of(request) else {
            return Ok(false);
        };
        self.abandon_seat(index, request, refusal, runtime)?;
        self.failures.retain(|(gone, _)| *gone != request);
        Ok(true)
    }

    /// **The backend's pass rules from now on** (ADR-0069 step 6, slice S6-1a: one row built by `tenta`'s
    /// `backend::pass_rules`), of which the driver reads two facts:
    /// - **batched prefill calls of up to `prefill_call_rows` rows**: the chunks of several seats, each of its prompt's
    ///   own pinned width, ride in one call while their widths add up to it (a backend bound by the weights it streams
    ///   reads them once for all of them); zero, or less than a chunk, keeps one chunk's width a call;
    /// - **mixed rounds, or none** (TF-P02-128): `Some` only for a backend declared to answer a one-token prefill
    ///   chunk with its decode step's bits ([`MixedRounds`]); `None`, the default, keeps today's round exactly.
    pub const fn set_rules(&mut self, rules: &BackendRules) {
        self.rules = *rules;
    }

    /// **Whether every prompt call prints its stated cost against what it took from now on** (ADR-0069 step 6, slice
    /// S6-1d, the coordinator's D4: the observed cost stays the check beside a stated row): one `tenta serve pass_cost`
    /// line a call ([`pass_cost_line`]), only where the backend states a row ([`BackendRules::pass_cost`]).
    pub const fn set_pass_cost_lines(&mut self, on: bool) {
        self.pass_cost_lines = on;
    }

    /// **Prints a line for every packed prompt call** (`tenta --diagnostics packed-calls`, ABI 82): its chunks and rows,
    /// whether decoders waited, the cut budget offered, whether it re-issued a held cut and whether the backend cut it.
    pub const fn set_packed_call_lines(&mut self, on: bool) {
        self.packed_call_lines = on;
    }

    /// **The decode gap this driver's slices keep** ([`BackendRules::decode_gap`]), `None` for whole slices.
    #[must_use]
    pub const fn decode_gap(&self) -> Option<std::time::Duration> {
        self.rules.decode_gap
    }

    /// **What the decode gap did so far** (ADR-0062 amendment of 2026-12-05), for the per-round report line: the
    /// prompt slices opened, the pauses they took for a decode round, and the driver's figure of a round's cost
    /// ([`Self::round_cost`]). A prompt written with no decoder waiting pauses nothing.
    #[must_use]
    pub const fn decode_gap_counts(&self) -> (u64, u64, Option<std::time::Duration>) {
        (self.gap_counts.0, self.gap_counts.1, self.round_cost)
    }

    /// **The prompt passes the backend cut for a decode round so far** (ABI 80, [`BackendRules::prompt_cut`]).
    #[must_use]
    pub const fn prompt_cuts(&self) -> u64 {
        self.gap_counts.2
    }

    /// **What mixed rounds did so far** (TF-P02-128), for the per-round report line.
    #[must_use]
    pub const fn mixed_round_counts(&self) -> MixedRoundCounts {
        self.mixed_counts
    }

    /// Whether rounds mix ([`Self::set_rules`]).
    #[must_use]
    pub const fn mixed_rounds(&self) -> Option<MixedRounds> {
        self.rules.mixed
    }

    /// How long an answer stays out before it takes a place, whatever the copies take, for a test that does not last seconds.
    #[cfg(test)]
    pub(crate) fn set_turn(&mut self, turn: std::time::Duration) {
        self.turns.turn = turn;
        self.turns.share = 0;
    }

    /// How many times what a turn's copies took go by before the next one, for the same.
    #[cfg(test)]
    pub(crate) const fn set_turn_share(&mut self, share: u32) {
        self.turns.share = share;
    }

    /// Each seat's starvation count, in seating order, for a test of the guard's arithmetic.
    #[cfg(test)]
    pub(crate) fn prefill_passed_over(&self) -> Vec<usize> {
        self.seated
            .iter()
            .map(|seat| seat.prefill_passed_over)
            .collect()
    }

    /// How many requests the backend declared it can hold at once.
    #[must_use]
    pub const fn seats(&self) -> u32 {
        self.seats
    }

    /// Whether the backend hands seats out on demand (ABI 41 group 38) and this driver takes and
    /// gives them back; `false` is the fixed model.
    #[must_use]
    pub const fn hands_seats_out(&self) -> bool {
        self.dynamic
    }

    /// How many seats the backend has handed out and not taken back, seated or idle.
    #[must_use]
    pub fn acquired_seats(&self) -> usize {
        self.acquired.len()
    }

    /// How many requests are in flight right now, swapped-out ones included.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.seated.len()
    }

    /// How many of the requests in flight are swapped out now (ADR-0055).
    #[must_use]
    pub fn swapped_out(&self) -> usize {
        self.seated
            .iter()
            .filter(|seat| seat.swapped_at.is_some())
            .count()
    }

    /// **What preemption by swap has done so far** (ADR-0055).
    #[must_use]
    pub const fn preemption_counts(&self) -> PreemptionCounts {
        self.preemption
    }

    /// **How many holds were made for another model's give** (the idle-before-live order, one a `room_wait` line): a seat
    /// whose top-up was short past its margin waited at the boundary for a give named for its model's want instead of a
    /// live request being swapped out.
    #[must_use]
    pub const fn room_waits(&self) -> u64 {
        self.room_waits
    }

    /// The security contexts of the requests in flight right now.
    ///
    /// What the isolation gate admitted, read back. Under `SingleSecurityContext` every entry of
    /// this list is the same identifier and `two_contexts_cannot_share_a_single_context_backend`
    /// is what says so; under `PerSlot` they may differ, and then the four guarantees are what
    /// `tenta_security::admit_isolation` checked before any of them was seated.
    #[must_use]
    pub fn in_flight_contexts(&self) -> Vec<tenta_core_types::SecurityContextId> {
        self.seated.iter().map(|seat| seat.context.id()).collect()
    }

    /// The requests in flight right now, with the slot each holds.
    #[must_use]
    pub fn in_flight_slots(&self) -> Vec<(RequestId, RequestSlotId)> {
        self.seated
            .iter()
            .map(|seat| (seat.flight.request(), seat.flight.slot()))
            .collect()
    }

    /// **Whether the last turn closed a round** (TF-P02-117): no row of the last batched pass is
    /// still waiting to be claimed, so the next turn starts a round — a prefill slice, the swaps,
    /// the next batched offer. A driver that offered no batch is at a boundary after every turn.
    #[must_use]
    pub fn at_round_boundary(&self) -> bool {
        self.round_waiting.is_empty() && self.mixed_riding.is_empty()
    }

    /// **Says what every seat waits on, once a standstill**: no seat of this driver has committed a step or a prompt chunk
    /// for [`STANDSTILL`]. A report and nothing else; the bounds that end a wait are theirs. Asked once a turn.
    pub fn note_standstill(&mut self, now: Instant) {
        for line in self.standstill_lines(now) {
            eprintln!("{line}");
        }
    }

    pub(crate) fn standstill_lines(&mut self, now: Instant) -> Vec<String> {
        let stands = self
            .seated
            .iter()
            .map(|seat| now.saturating_duration_since(seat.progressed))
            .min()
            .filter(|waited| *waited >= STANDSTILL);
        let Some(waited) = stands else {
            self.standstill_said = false;
            return Vec::new();
        };
        if std::mem::replace(&mut self.standstill_said, true) {
            return Vec::new();
        }
        self.seated
            .iter()
            .map(|seat| {
                format!(
                    "tenta serve standstill request={} seat={} nothing_committed_ms={} prompt_left={} generated={} waits_on={}",
                    seat.flight.request().get(),
                    seat.flight.slot().get(),
                    waited.as_millis(),
                    seat.flight.prefill_remaining(),
                    seat.flight.committed_tokens(),
                    Standing::of(seat, now).words()
                )
            })
            .collect()
    }

    /// **What each seated request has done so far**, for the statistics report: counters the seats
    /// already hold, read without stepping anything.
    #[must_use]
    pub fn seat_progress(&self) -> Vec<SeatProgress> {
        self.seated
            .iter()
            .map(|seat| SeatProgress {
                request: seat.flight.request(),
                slot: seat.flight.slot(),
                prompt_tokens: seat.prompt.len() as u64,
                generated_tokens: seat.flight.committed_tokens() as u64,
                max_tokens: seat.flight.token_budget() as u64,
                prefilling: seat.flight.prefill_remaining() > 0,
                swapped: seat.swapped_at.is_some(),
            })
            .collect()
    }

    /// **The prompt positions the seated requests have written**, summed, a swapped-out seat left
    /// out: what `drain::DrainWatch::prompts_written` is told every pass a request waits for
    /// blocks. A sum, so reading it allocates nothing.
    #[must_use]
    pub fn prompt_positions_written(&self) -> u64 {
        self.seated
            .iter()
            .filter(|seat| seat.swapped_at.is_none())
            .map(|seat| {
                seat.prompt
                    .len()
                    .saturating_sub(seat.flight.prefill_remaining()) as u64
            })
            .sum()
    }

    /// The rounds that have stepped a decoder so far, each counted once its last row is claimed. A round of first tokens
    /// alone, which asks the device for nothing, is none.
    #[must_use]
    pub const fn rounds_stepped(&self) -> u64 {
        self.rounds_stepped
    }

    /// **Whether the prompts seated here fill the next prompt call**: a request seated behind them is written no sooner
    /// for being seated now. A call that stopped at a layer's end ([`Self::held_call`]) keeps its own rows: they are written
    /// with it and leave the call behind it empty.
    #[must_use]
    pub fn prompts_fill_a_call(&self) -> bool {
        let (mut left, mut call) = (0_usize, self.rules.prefill_call_rows);
        for seat in self.seated.iter().filter(|seat| seat.swapped_at.is_none()) {
            let prompt = seat.flight.prefill_remaining();
            if prompt > 0 {
                left += prompt;
                call = call.max(seat.flight.prefill_chunk_tokens());
            }
        }
        let held: usize = self
            .held_call()
            .iter()
            .flatten()
            .map(|(_, chunk)| chunk.tokens.len())
            .sum();
        left > 0 && left >= call + held
    }

    /// The entry these seats are admitted through.
    #[must_use]
    pub const fn entry(&self) -> &ServingEntry {
        &self.entry
    }

    /// **The seats no flow holds, for an encoder request to borrow**, highest-numbered first
    /// (TF-P02-079): seating takes the lowest free seats first, so a seat a generation would take
    /// next is the last one lent. Refused when every seat is in flight.
    ///
    /// A free seat may still hold a prefix the runtime keeps warm; the encode word answers such a
    /// seat `BUSY` without running anything, and the encoder port moves on to the next one in this
    /// list (review M2).
    pub fn free_encoder_seats(&self) -> ServingResult<Vec<RequestSlotId>> {
        let free: Vec<RequestSlotId> = self
            .candidate_seats()
            .into_iter()
            .rev()
            .map(RequestSlotId::new)
            .filter(|identity| {
                !self
                    .seated
                    .iter()
                    .any(|seat| seat.flight.slot() == *identity)
            })
            .collect();
        if free.is_empty() {
            return Err(ServingRefusal::ConcurrencyNotDeclared {
                admitted: self.seats,
                asked: self.seats.saturating_add(1),
            });
        }
        Ok(free)
    }

    /// **Makes sure `wanted` seats an encoder group may borrow exist** (ADR-0067): a no-op in the
    /// fixed model; on a backend that hands seats out on demand, acquired seats are added until
    /// `wanted` are idle, and the ones added stay acquired between groups (an encode word leaves a
    /// seat holding nothing, so there is nothing to give back). Once the idle seats cover the group
    /// no seat word is sent at all. A pool that cannot give another seat is not an error while one is
    /// idle: the group is cut to the seats there are. Called before [`Self::free_encoder_seats`].
    ///
    /// # Errors
    /// [`ServingRefusal::SeatPoolExhausted`] when not one seat is idle and none can be taken.
    pub fn ensure_encoder_seats(&mut self, runtime: &R, wanted: usize) -> ServingResult<()> {
        if !self.dynamic {
            return Ok(());
        }
        loop {
            let idle = self
                .candidate_seats()
                .into_iter()
                .filter(|id| {
                    !self
                        .seated
                        .iter()
                        .any(|seat| seat.flight.slot() == RequestSlotId::new(*id))
                })
                .count();
            if idle >= wanted {
                return Ok(());
            }
            let before = self.acquired.clone();
            match self.ensure_new_seat(runtime) {
                Ok(()) => {
                    self.encoder_kept
                        .extend(self.acquired.difference(&before).copied());
                }
                Err(refusal) if idle == 0 => return Err(refusal),
                Err(_) => return Ok(()),
            }
        }
    }

    /// **Serves one embedding or reranking request to completion, through the same entry.**
    ///
    /// Chapter 38.2's flow opens no generation and holds no seat between turns, so it is not seated
    /// beside the generations: it runs whole, between two turns — steps 1 to 6 through the entry's
    /// own `prepare`, as [`Self::seat`] runs them, with the same governor and audit, then the
    /// entry's encoder flow — and its answer comes back here rather than through
    /// [`Self::take_answers`]. A generation request is refused: it belongs to [`Self::seat`].
    pub fn serve_encoder<E: crate::ports::EncoderModel, C: crate::ports::EmbeddingResultCache>(
        &mut self,
        request: &ServingRequest,
        ports: &InstalledPorts<'_>,
        encoder: &mut E,
        results: &mut C,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<crate::entry::ServingOutcome> {
        let staged = self.stage_encoder(request, ports, &*encoder, results, clock, audit)?;
        let mut round = crate::entry::EncodeRound::new(vec![staged]);
        self.finish_next_encoder(&mut round, encoder, results, clock, audit)
            .unwrap_or(Err(ServingRefusal::PortNotInstalled {
                port: "an answer the encoder flow produced",
            }))
    }

    /// **Steps 1 to 7 of one embedding or reranking request** (TF-P02-105): authentication, quota,
    /// tokenization and the result-cache lookups, with nothing run on the device. The staged
    /// request is answered by [`Self::finish_next_encoder`] in an [`crate::entry::EncodeRound`], alone
    /// or with the others the host staged for its model. A generation or tensor-graph request is refused.
    pub fn stage_encoder<
        'r,
        E: crate::ports::EncoderModel,
        C: crate::ports::EmbeddingResultCache,
    >(
        &mut self,
        request: &'r ServingRequest,
        ports: &InstalledPorts<'_>,
        encoder: &E,
        results: &mut C,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<crate::entry::StagedEncode<'r>> {
        match request.service() {
            ServiceClass::Embedding | ServiceClass::Reranking => {}
            ServiceClass::Generation => {
                return Err(ServingRefusal::NotAnEncoderRequest {
                    subject: "a generation request, which is seated rather than served whole",
                });
            }
            // A graph takes no encoder seat and no KV/prefix seat; its run is not this driver's.
            ServiceClass::TensorGraph => {
                return Err(ServingRefusal::NotAnEncoderRequest {
                    subject: "a tensor-graph request, which is not an encoder request",
                });
            }
        }
        let timeline = EmissionTimeline::opened(Instant::now());
        let mut trace = ServingTrace::new();
        let prepared = self
            .entry
            .prepare(request, ports, clock, audit, &mut trace, &|_| false)?;
        self.entry.stage_encode(
            crate::entry::EncodeJob {
                request,
                prepared,
                trace,
                timeline,
            },
            encoder,
            results,
        )
    }

    /// **The next answer of a round of staged requests of one model, their forward passes shared**
    /// (TF-P02-105): the answer of [`Self::serve_encoder`], bit for bit, of the round's next request
    /// in the staged order; `None` once the round is answered. A request is answered as soon as the
    /// call holding its missed inputs has run, so the caller writes each answer before it asks for
    /// the next (see [`crate::entry::ServingEntry::finish_next_encode`] for how calls are cut).
    pub fn finish_next_encoder<
        E: crate::ports::EncoderModel,
        C: crate::ports::EmbeddingResultCache,
    >(
        &mut self,
        round: &mut crate::entry::EncodeRound<'_>,
        encoder: &mut E,
        results: &mut C,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> Option<ServingResult<crate::entry::ServingOutcome>> {
        self.entry
            .finish_next_encode(round, encoder, results, clock, audit)
            .map(|answer| {
                answer.map(|answer| crate::entry::ServingOutcome::Encoded(Box::new(answer)))
            })
    }

    /// **The tenant `presented` authenticates as**, by the entry's full check that opens nothing
    /// ([`crate::entry::ServingEntry::credential_tenant`]): a text server keeps an answered
    /// connection idle under that tenant's cap (keep-alive, K4). A refusal closes the connection.
    ///
    /// # Errors
    /// No verifier installed, or the gate's refusal of the credential.
    pub fn credential_tenant(
        &self,
        presented: &crate::auth::PresentedCredential,
        ports: &InstalledPorts<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<tenta_core_types::TenantId> {
        self.entry.credential_tenant(presented, ports, clock, audit)
    }

    /// [`ServingEntry::check_model_visible`] on this driver's entry: whether the caller may name
    /// the model, a name it may not use being the same refusal as a name nobody serves.
    ///
    /// # Errors
    /// As [`ServingEntry::check_model_visible`].
    pub fn check_model_visible(
        &self,
        presented: &crate::auth::PresentedCredential,
        model: &str,
        ports: &InstalledPorts<'_>,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<()> {
        self.entry
            .check_model_visible(presented, model, ports, clock, audit)
    }

    /// The authentication gate, for a caller that has to open a security context.
    #[must_use]
    pub const fn gate(&self) -> &AuthenticationGate {
        self.entry.gate()
    }

    /// Seats one request: steps 1 to 10, with a slot leased from the device pool. Steps 11 and 12,
    /// the prompt's chunks, are written by the driver's shared slices ([`Self::advance`]).
    ///
    /// The order is the contract. The seat is refused **before** the request is admitted when the
    /// backend has no room or the isolation mode forbids the company, so a refused second request
    /// has taken no reservation, spent no quota and left no slot half-acquired.
    pub fn seat(
        &mut self,
        request: &ServingRequest,
        ports: &InstalledPorts<'_>,
        runtime: &mut R,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
        transport: Box<dyn OutputTransport>,
    ) -> ServingResult<RequestId> {
        self.seat_or_hand_back(request, ports, runtime, clock, audit, transport)
            .map_err(|refused| refused.refusal)
    }

    /// **[`Self::seat`], handing the transport back with a refusal** (TF-P02-026, dynamic pool
    /// phase 1): a request refused because the pool cannot promise it its blocks *now*
    /// ([`ServingRefusal::KvPoolExhausted`]) can wait for a request in flight to finish and be
    /// seated then, on the same connection, rather than be answered `429`. A refused seat has
    /// taken nothing — its lease and its blocks went back before the refusal — so seating the same
    /// request again later is seating it for the first time.
    ///
    /// # Errors
    ///
    /// Every refusal [`Self::seat`] answers, with the transport it was handed.
    pub fn seat_or_hand_back(
        &mut self,
        request: &ServingRequest,
        ports: &InstalledPorts<'_>,
        runtime: &mut R,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
        transport: Box<dyn OutputTransport>,
    ) -> Result<RequestId, SeatRefused> {
        // **The seat's timeline opens when the request is handed to the driver**, before its
        // tokenization, admission, prefix attach and prefill, so its time to first token is what a
        // client of `serve` waits from its request's seating to its first fragment, and `run`,
        // `bench` and `gate` read that one definition. Until 2026-11-12 it was reopened when the
        // prompt was written, so the "time to first token" of every seated request covered the
        // first decode round alone.
        let handed_over = Instant::now();
        let mut admitted = self.admit_to_a_seat(request, ports, runtime, clock, audit);
        // **A request the pool refused while idle seats held its records is asked once more once they are retired** (the
        // 4090's cell of 2026-11-17): the runtime took those seats back for it, their records come back only at their
        // retire, so the driver retires them now and seats the request again, rather than answer it 429 with nothing in
        // flight to wait for
        // (one seat an ask may give, so once more for each seat there is)
        for _ in 0..self.acquired_seats().max(1) {
            if !matches!(admitted, Err(ServingRefusal::KvPoolExhausted { .. })) {
                break;
            }
            match runtime.give_records_back() {
                Ok(true) => {
                    self.retire_cold_seats(runtime);
                    admitted = self.admit_to_a_seat(request, ports, runtime, clock, audit);
                }
                Ok(false) => break,
                // a lost device is the request's answer, never a capacity stop (the review of 1b9daa525)
                Err(refusal) => admitted = Err(refusal),
            }
        }
        match admitted {
            Ok(admitted) => {
                let AdmittedSeat {
                    identifier,
                    work,
                    lease,
                    flight,
                    context,
                    prompt,
                    splitter,
                } = admitted;
                let split = crate::transport::SplitState::new(splitter.clone());
                self.seated.push(Seat {
                    work,
                    lease,
                    flight,
                    timeline: EmissionTimeline::opened(handed_over),
                    transport,
                    context,
                    granted_turns: 0,
                    prompt,
                    split: Some(split),
                    splitter,
                    prefill_passed_over: 0,
                    arrived: request.arrived(),
                    swapped_at: None,
                    returned_at: None,
                    writing: crate::turns::TurnWriting::default(),
                    out_for_nothing: false,
                    kept_out: None,
                    gave_way_to: Vec::new(),
                    gave_way: 0,
                    step_busy: None,
                    room_wait: None,
                    room_wait_spent: None,
                    waiting_for_release: None,
                    tower_wait: false,
                    progressed: Instant::now(),
                });
                Ok(identifier)
            }
            Err(refusal) => Err(SeatRefused { refusal, transport }),
        }
    }

    /// Steps 1 to 10 of [`Self::seat`], up to the seat itself.
    fn admit_to_a_seat(
        &mut self,
        request: &ServingRequest,
        ports: &InstalledPorts<'_>,
        runtime: &mut R,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<AdmittedSeat<R>> {
        if request.service() != ServiceClass::Generation {
            return Err(ServingRefusal::NotAnEncoderRequest {
                subject: "a seat of the concurrent driver, which serves generation requests only",
            });
        }
        // The capacity check first, and it is deliberately not the *choice*: a request that cannot
        // be seated at all is refused before it is prepared, so it spends no quota and takes no
        // reservation. Which seat it takes is decided below, once there is a prompt to decide it
        // from.
        // ... unless a tier move holds a seat: the request may be the one waiting for that import, which has its seat
        // already (AMD's combined cell of 2026-11-17), so it is prepared and asked below before the refusal stands
        // A close and the next extension are separate turns. Keep this refusal
        // through preparation when a move holds a seat. Only the matching
        // request can then wait on its import instead of this reservation.
        let seat_ready = match self.seated.iter().find_map(|seat| seat.waiting_for_release) {
            Some(wait) => Err(wait.refusal()),
            None => self.ensure_idle_seat(runtime),
        };
        let moving = self
            .candidate_seats()
            .into_iter()
            .any(|id| runtime.seat_moving(RequestSlotId::new(id)));
        if !moving {
            seat_ready.clone()?;
        }
        let mut trace = ServingTrace::new();
        let prepared = self
            .entry
            .prepare(request, ports, clock, audit, &mut trace, &|chunk| {
                runtime.reads_stable_prefix(chunk)
            })?;
        let context = prepared.context().clone();
        if let Some(positions) = runtime.import_pending_for(context.id(), prepared.tokens()) {
            return Err(ServingRefusal::PrefixPrefetching { positions });
        }
        seat_ready?;
        // **`ADR-0009`: the seat is chosen by what it already holds.** Among the free seats, the one
        // whose region holds the longest usable prefix of this prompt, written by this security
        // context; the lowest free seat when none holds anything, which is what every request got
        // before this existed and what every runtime with no residency record still gets.
        // **a request that reuses no seat's context takes a free seat that holds none, or reuses an idle one** (the 3090's
        // and AMD's bisects of 2026-11-18: one more seat for it, 6fa9b8e78's rule, put every new session past the drafter's
        // rings and filled `P` with idle contexts: 1-client decode 88 -> 50 tok/s, verifies busy); never one more seat
        let slot = self.warmest_slot(
            runtime,
            context.tenant(),
            context.id(),
            prepared.tokens(),
            prepared.prefill_chunk_tokens()?,
        )?;

        // The isolation gate, before anything is reserved. `ContinuousBatch::would_admit_context`
        // asks `tenta_security::admit_isolation`, which is where the rule lives; a refusal here
        // means this request cannot sit *beside* the ones already seated, not that it is bad.
        if let Some(batch) = &self.batch {
            batch.would_admit_context(&context).map_err(|error| {
                ServingRefusal::IsolationRefusedTheSeat {
                    reason: format!("{} declared, {error:?}", self.isolation),
                }
            })?;
        }

        let identifier = self.entry.take_request_id()?;
        let lease = self
            .slots
            .acquire(
                slot,
                PlanEpoch::initial(),
                identifier,
                context.tenant(),
                context.id(),
            )
            .map_err(|error| ServingRefusal::ExecutorRefused {
                subject: "the device slot pool",
                reason: format!("{error}"),
            })?;

        // **From here to the push below, a refusal has to give the lease back.**
        //
        // The lease is a *resource*, and every `?` between its acquisition and the seat it belongs
        // to is a road on which it is dropped and the slot stays `Active` forever. That is not a
        // hypothetical: on 2026-08-28 a server with one seat answered `400` to one prompt past its
        // context window and then `500 slot 0 is active and is not free` to **every request after
        // it**, for the life of the process — the twin, one floor down, of the admission hold that
        // leaked the same day. The hold is now released by `Drop`; a `RequestSlotLease` cannot be,
        // because giving it back is a six-step lifecycle through a registry it does not hold a
        // handle to. So the refusals are caught here instead, and the lease goes back the same way
        // a finished seat's does.
        let splitter = self.entry.splitter_of(&prepared);
        let seated = self.seat_admitted(
            request, prepared, runtime, trace, identifier, slot, clock, &context,
        );
        let (work, flight, prompt) = match seated {
            Ok(seated) => seated,
            Err(refusal) => {
                // Best effort, and the original refusal is what comes back: a failure to give a
                // slot back is a second fault, and reporting it instead of the first would tell the
                // client about the registry rather than about their request.
                // **And whatever the refused request's region holds goes back to the pool.** A
                // request refused here may hold blocks — the card's first refusal under a small pool
                // did, sixteen of them, when the prefill still ran inside admission, and they stayed
                // on the seat until it was next opened; an `open` refused after its promise can too.
                // Best effort for the same reason as the lease: the refusal the client is owed is
                // the first fault, not this one.
                let _gave_back = runtime.seat_abandoned(slot);
                let _images_back = runtime.release_images(slot);
                let _released = self.release_lease(&lease, slot);
                self.retire_cold_seats(runtime);
                return Err(refusal);
            }
        };
        Ok(AdmittedSeat {
            identifier,
            work,
            lease,
            flight,
            context,
            prompt,
            splitter,
        })
    }

    /// Everything between the slot lease and the seat: the work item, the batch and steps 7 to 10.
    ///
    /// A separate function so [`Self::seat`] has exactly **one** place to catch a refusal and give
    /// the lease back, rather than one `?` per step to remember.
    #[allow(clippy::too_many_arguments)]
    fn seat_admitted(
        &mut self,
        request: &ServingRequest,
        prepared: crate::entry::PreparedRequest,
        runtime: &mut R,
        trace: ServingTrace,
        identifier: RequestId,
        slot: RequestSlotId,
        clock: &dyn SecureClock,
        context: &SecurityContext,
    ) -> ServingResult<(WorkItem, InFlightGeneration<R>, Vec<u32>)> {
        let work = self.work_item(context, identifier, clock)?;
        if let Some(batch) = &mut self.batch {
            let member = BatchMember::new(
                work.id(),
                identifier,
                WorkPhase::Decode,
                context.clone(),
                grouping_key()?,
            );
            batch
                .join(member)
                .map_err(|error| ServingRefusal::SchedulerRefused {
                    subject: "a seat joining the batch",
                    reason: format!("{error:?}"),
                })?;
        }
        let prompt = prepared.tokens().to_vec();
        // **Admission writes none of the prompt** (TF-P02-026, dynamic pool phase 2). It opens the
        // flow — the request is admitted, its blocks promised and its plan chosen — and every chunk
        // is written by the shared prefill slice at a round boundary ([`Self::advance`]). Seating
        // ran one slice here until 2026-10-24, so a burst seated during a decode round put one
        // slice per seating into that round's gap (measured 2.5 s with seven 2k prompts on the
        // pair); now a decoding client's gap is one slice and one round however many are seated.
        // A refusal of the prefill is the seat's own failure at its turn ([`Turn::Failed`]), with
        // the same status, since no byte of its answer was written yet; the pool's promise is
        // still made here, so a request short of blocks still waits for them.
        let flight = self
            .entry
            .open_generation(request, prepared, runtime, trace, identifier, slot);
        let flight = match flight {
            Ok(flight) => flight,
            Err(refusal) => {
                // The batch was joined above and this request is not going to sit in it.
                if let Some(batch) = &mut self.batch {
                    let _left = batch.leave(work.id());
                }
                return Err(refusal);
            }
        };
        Ok((work, flight, prompt))
    }

    /// Gives one slot lease back through the whole `Revoking → Draining → Zeroizing → Released`
    /// lifecycle.
    ///
    /// One copy, used by every road a slot leaves a request on: a seat that finished, a seat whose
    /// step refused, and a request that was never seated at all. The registry refuses the order
    /// itself, so what this contributes is that there is exactly one order to check.
    fn release_lease(
        &mut self,
        lease: &RequestSlotLease,
        slot: RequestSlotId,
    ) -> ServingResult<()> {
        let refuse = |subject: &'static str| {
            move |error: tenta_executor::error::ExecutorRefusal| ServingRefusal::ExecutorRefused {
                subject,
                reason: format!("{error}"),
            }
        };
        self.slots
            .revoke(lease)
            .map_err(refuse("revoking a request slot"))?;
        self.slots
            .begin_drain(slot)
            .map_err(refuse("draining a request slot"))?;
        self.slots
            .observe_fence(slot)
            .map_err(refuse("fencing a request slot"))?;
        self.slots
            .begin_zeroization(slot)
            .map_err(refuse("zeroizing a request slot"))?;
        self.slots
            .zeroize(slot)
            .map_err(refuse("zeroizing a request slot"))?;
        self.slots
            .release(slot)
            .map_err(refuse("releasing a request slot"))?;
        Ok(())
    }

    /// One turn: the scheduler picks a seat, and exactly that seat takes one step.
    ///
    /// **This is the method the whole card is about.** Every runnable seat becomes a
    /// `SchedulingCandidate` against the same tick's facts, `OnlineScheduler::grant` answers with
    /// one `Granted`, and the seat that steps is the one it named. Nothing here breaks a tie, falls
    /// back to arrival order, or steps a second seat "while it is here".
    pub fn advance(
        &mut self,
        runtime: &R,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<Turn> {
        let whole = tenta_device::hot_trace::Span::start();
        let thread = tenta_device::hot_trace::ThreadSample::take();
        let turn = self.advance_once(runtime, clock, audit);
        if let Some(thread) = thread {
            thread.stop();
        }
        whole.stop(tenta_device::hot_trace::Point::DriverAdvance);
        turn
    }

    fn advance_once(
        &mut self,
        runtime: &R,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<Turn> {
        // **A client that has gone is not generated for, and not prefilled for either.** Streaming
        // transports know from a failed write, plain ones from a probe of the connection; either way
        // the request is ended (a seat part-way through its prompt included, before it can take
        // another prefill slice), its blocks returned, and the other seats do not notice. First, so
        // the round bookkeeping below never names a seat that has left.
        self.cancel_departed(runtime)?;
        // A pass's seat that stopped generating has no row to claim; once none waits, the round
        // is over.
        let generating: Vec<RequestSlotId> = self
            .seated
            .iter()
            .filter(|seat| seat.ready())
            .map(|seat| seat.flight.slot())
            .collect();
        self.round_waiting.retain(|slot| generating.contains(slot));
        self.mixed_riding.retain(|slot| generating.contains(slot));
        // **The seats that ended in a round are closed behind it, a turn each**, and before anything new begins. To close
        // one may bring in the round in flight, which a seat that cannot rewind already has a step in, and it gives the
        // seat's memory back. The round's other tokens stood ready behind each of them (32 clients of a model over three
        // cards, 16 of which ended at once: a round and then 2.6 ms a seat).
        if self.round_waiting.is_empty() {
            let closed = self.close_completed(runtime, clock, audit)?;
            if closed != Turn::Idle {
                return Ok(closed);
            }
        }
        // **Between two decode rounds, one prefill slice**, shared by the seats whose prompts are
        // not yet written. Never inside a round, whose rows are prepared and waiting to be
        // claimed. See [`tenta_schedule::planner::HOLD`] for the bound this gives a decoding client.
        let mut prefilled = None;
        // **A round boundary is the committed safe point a seat is swapped at** (ADR-0055): every
        // row of the last pass has been claimed and committed, so no seat waits for a verify's
        // commit and every seat's region holds exactly what its flow says. A seat whose decode row
        // rode a mixed call and is not claimed yet stands a position ahead of its flow on the
        // device, so no boundary comes before it has claimed it.
        let boundary = self.round_waiting.is_empty() && self.mixed_riding.is_empty();
        // Whether this boundary's prefill call carried the decode rows (TF-P02-128): their seats'
        // promises were kept before it, and nothing may be swapped until they claim their rows.
        let mut rode = false;
        // (the round of first tokens is claimed: the one of all is next)
        let firsts_led = boundary && std::mem::take(&mut self.firsts_lead);
        if boundary {
            self.round_stepped.clear();
            // **Another model of the device short of room takes this one's oldest idle context** (the memory plan's A12,
            // point 2), at the same safe point
            let rules = tenta_device::hot_trace::Span::start();
            runtime.note_live_order(&self.live_by_last_use());
            runtime.give_device_room()?;
            // **A backend short of records gets them back from the least recently used warm idle seat** (the memory
            // contract's C2), retired at once so its records go back before the round asks for a shadow again
            if runtime.give_records_back()? {
                self.retire_cold_seats(runtime);
            }
            rules.stop(tenta_device::hot_trace::Point::DriverRules);
            let tiers = tenta_device::hot_trace::Span::start();
            // **The tier moves in flight are collected and the watermark's demotions enqueued** (ABI 54, H1): nothing
            // waits for a move, so this is every boundary's; the demotions nothing waits for start none while a prompt
            // is being written
            runtime.note_prompts_writing(self.a_prompt_is_being_written());
            runtime.note_gap_left(self.gap_left());
            runtime.move_tiers()?;
            // **Swapped requests come back first, the longest out first**, before any prompt takes a slice:
            // they were admitted before every seat still prefilling.
            self.resume_swapped(runtime)?;
            // (no prompt is written in the gap that a turn's copies stand in)
            let turned = std::mem::take(&mut self.turned);
            self.turned_before = turned;
            let firsts_led = turned || firsts_led;
            // **a prompt chunk the card cannot hold waits for another model's give on its way** (road B), before the
            // slice chooses its seats
            self.release_held_chunks(runtime);
            tiers.stop(tenta_device::hot_trace::Point::DriverTiers);
            let slice = tenta_device::hot_trace::Span::start();
            // **A picture's window where one is due** (ABI 91): the first part of its seat's prompt, it takes the
            // boundary's slice. Else **a mixed round where the backend is declared for one** (TF-P02-128); declined, the
            // round is today's prefill slice.
            let window = if firsts_led {
                None
            } else {
                self.window_turn(runtime)?
            };
            let turn = if let Some(turn) = window {
                turn
            } else if turned {
                runtime.note_round_rides(false);
                None
            } else if let Some(turn) = self.mixed_turn(runtime)? {
                rode = true;
                turn
            } else if firsts_led {
                None
            } else {
                self.prefill_turn(runtime)?
            };
            self.a_prompt_ran |= turn.is_some();
            if turn.is_some() {
                slice.stop(tenta_device::hot_trace::Point::DriverPrefill);
            }
            match turn {
                Some(failed @ Turn::Failed { .. }) => {
                    // the failed seat is gone: what was said before its slice no longer stands
                    runtime.note_prompts_writing(self.a_prompt_is_being_written());
                    return Ok(failed);
                }
                other => prefilled = other,
            }
        } else {
            // **an import coming back in windows moves on at every turn** (ABI 60, AMD's 226K disk restore of 2026-11-18:
            // moved once a boundary, each of 29 windows waited a round of the other clients'), not only at a boundary
            runtime.move_imports()?;
        }
        let schedule = tenta_device::hot_trace::Span::start();
        // **Every growing seat's promise is kept before anything is scheduled.** Every request is
        // admitted on what it needs now and is topped up here, ahead of the step that would write
        // past it, whether that step is a single one, a row of a batch or a verify pass. When the
        // pool cannot cover it, at a round boundary the most recently admitted request is swapped
        // out to host memory and the promise is asked again (ADR-0055); only when no request can
        // be swapped is that request ended cleanly (`length`, with the reason on its answer).
        self.keep_promises(runtime, boundary && !rode)?;
        let now = Instant::now();
        let facts = SchedulingContext::at(
            now,
            &self.published_regions,
            &self.settled_events,
            &self.instances,
        );
        // **While a pass has unclaimed rows, only its seats are candidates.** A seat that became
        // ready mid-round — a newcomer whose prompt was just written — joins the next pass. It used
        // to be a candidate at once, and with the fewest committed tokens it won every grant and
        // stepped alone until it caught up, while the pass's seats waited with their rows prepared:
        // measured on the real pair, seven decoding clients stalled for the whole of a newcomer's
        // 300-token answer (`evidence/TF-P02-026/prefill-scheduling-20261023/`).
        let mut candidates = Vec::with_capacity(self.seated.len());
        for seat in self.seated.iter().filter(|seat| {
            let slot = seat.flight.slot();
            seat.ready()
                && !self.round_stepped.contains(&slot)
                && (self.round_waiting.is_empty() || self.round_waiting.contains(&slot))
        }) {
            candidates.push(
                SchedulingCandidate::for_work(&seat.work, facts, merits_of(seat)?).map_err(
                    |error| ServingRefusal::SchedulerRefused {
                        subject: "a scheduling candidate",
                        reason: format!("{error:?}"),
                    },
                )?,
            );
        }
        if candidates.is_empty() {
            // Nothing can step. Anything seated and not generating has finished its loop and is
            // waiting to be closed, which is what the drain below does. A seat still prefilling is
            // neither: when nothing was closed, the turn is the slice it took.
            let closed = self.close_completed(runtime, clock, audit)?;
            // an idle loop still collects the moves in flight (ABI 54, H1)
            runtime.note_prompts_writing(self.a_prompt_is_being_written());
            runtime.note_gap_left(self.gap_left());
            runtime.move_tiers()?;
            if self.seated.is_empty() {
                runtime.note_live_order(&self.live_by_last_use());
                runtime.give_device_room()?;
                // an idle server retires the seats a refused request took back, so their records go back before it asks again
                if runtime.give_records_back()? {
                    self.retire_cold_seats(runtime);
                }
            }
            return Ok(match (closed, prefilled) {
                (Turn::Idle, Some(slice)) => slice,
                (closed, _) => closed,
            });
        }
        // **Every seat that can step, offered to the device as one dispatch.**
        //
        // A decode step is bound by reading the model's weights, so running two of them separately
        // reads the weights twice — measured, two concurrent requests cost exactly twice one. This
        // asks the backend to take the whole ready set in one pass, *before* any of them is granted
        // its turn, and the turns that follow then take the rows it prepared.
        //
        // It is offered on every turn and not only the first of a round, because the ready set
        // changes as seats finish and arrive. A backend that already holds a row for a step it is
        // asked about again is free to keep it; one that holds none prepares what it can; and a
        // backend with no batched step answers zero and nothing below changes.
        //
        // **Nothing here depends on the offer being right.** The hint says what a step *would* ask
        // for, and the step that follows still asks for itself: a row prepared for another token or
        // another position is not the row that step is handed. So a seat cancelled between this line
        // and its grant costs one wasted dispatch, not a wrong answer.
        // A backend answers a batch it still holds as prepared too; only a new one opens a round.
        schedule.stop(tenta_device::hot_trace::Point::DriverSchedule);
        let offer = tenta_device::hot_trace::Span::start();
        // a round's own turns are what its cost is learned from: the offer below and each claim's step
        let turn_began = slice_now(runtime);
        // **Offered only between rounds** (TF-P02-021, eight clients): while a pass is still being
        // claimed the backend holds its rows and dispatches nothing, so a gather then only asked
        // each seat that had just committed for its next draft — one drafter pass a seat instead
        // of one for every seat once the round is over.
        if self.round_waiting.is_empty() {
            self.offer_before = self.last_offer;
            self.last_offer = Some(slice_now(runtime));
            // a round opens here: of the seats offered, or of this turn's one step where none was
            self.round_spent = Some(std::time::Duration::ZERO);
            self.round_passes = runtime.device_passes();
            self.round_checks.set(false);
            // **The rows a mixed call computed form this round** (TF-P02-128): every riding seat
            // takes the row held for its step, so nothing is gathered or dispatched again.
            let riding = std::mem::take(&mut self.mixed_riding);
            let whole = !self.leaves_seats_out(&[]);
            let mut round = if !riding.is_empty() {
                riding
            } else if !firsts_led && self.firsts_go_first(slice_now(runtime)) {
                self.firsts_lead = true;
                Vec::new()
            } else {
                self.offer_batched_decode(runtime)?.unwrap_or_default()
            };
            self.rounds_batch |= round.len() > 1;
            if self.firsts_lead {
                // (the first tokens alone, below)
            } else if round.is_empty() {
                round.extend(self.steps_before_first_tokens());
                self.round_leads = !round.is_empty();
            } else {
                // a seat left out has waited a gap by now: the round of all follows in the same one, once
                self.round_leads = whole && self.leaves_seats_out(&round);
            }
            self.round_rows[0] = round.len();
            // **Every prompt written by the last slice claims its first token in this round**
            // (TF-P02-116). A seat that has committed nothing commits the token its prompt's
            // deciding row already answered: no device step, so it is in no batched pass, and
            // before this it was a candidate only on a boundary turn — one first token a slice,
            // so of 32 equal prompts the last 22 answered their first token only once every prompt
            // was written. Each such seat takes its one turn before the next slice; nothing is
            // dispatched for it and no row of the pass waits longer than that turn.
            for seat in &self.seated {
                let slot = seat.flight.slot();
                if seat.awaits_first_token() {
                    // The prompt is written, so the tower's rows are read: they go back to the
                    // tower's shared pool now, not when the request ends.
                    runtime.images_consumed(slot)?;
                    if !round.contains(&slot) {
                        round.push(slot);
                    }
                }
            }
            if round.is_empty() {
                // this turn's one step
                self.round_rows[0] = 1;
            } else {
                self.round_waiting = round;
                self.round_stepped.clear();
            }
        }
        offer.stop(tenta_device::hot_trace::Point::DriverOffer);
        let grant = tenta_device::hot_trace::Span::start();
        let granted = self.scheduler.grant(&candidates).map_err(|error| {
            ServingRefusal::SchedulerRefused {
                subject: "the grant",
                reason: format!("{error:?}"),
            }
        })?;
        let chosen = self
            .seated
            .iter()
            .position(|seat| seat.work.id() == granted.work())
            .ok_or(ServingRefusal::SchedulerRefused {
                subject: "the grant",
                reason: "named a work item that is not seated".to_owned(),
            })?;

        let (request, slot, progress) = {
            let seat = self
                .seated
                .get_mut(chosen)
                .ok_or(ServingRefusal::SchedulerRefused {
                    subject: "the grant",
                    reason: "named a seat that left between the grant and the step".to_owned(),
                })?;
            seat.granted_turns += 1;
            let granted_slot = seat.flight.slot();
            if let Some(index) = self
                .round_waiting
                .iter()
                .position(|slot| *slot == granted_slot)
            {
                self.round_waiting.swap_remove(index);
                self.round_stepped.push(granted_slot);
            }
            seat.flight.begin_generation();
            grant.stop(tenta_device::hot_trace::Point::DriverGrant);
            // The transport is moved out for the call and put back, because `decode_step` takes it
            // as `&mut dyn OutputTransport` and the seat that holds it is borrowed for the same
            // call.
            let step = tenta_device::hot_trace::Span::start();
            let state = seat
                .split
                .take()
                .unwrap_or_else(|| crate::transport::SplitState::new(seat.splitter.clone()));
            let mut split =
                crate::transport::SplittingTransport::resuming(seat.transport.as_mut(), state);
            // **Every fragment is stamped on the seat's timeline** as the entry's own loop stamps it
            // (`MeasuringTransport` nearest the flow): until 2026-11-12 this driver wrapped no
            // measuring transport, so a seated request's timeline held no emission, and its time to
            // first token and inter-token intervals were never measured (`bench` read the prefill
            // span instead, which missed a batched call's chunks).
            let progress = {
                let mut measured =
                    crate::transport::MeasuringTransport::around(&mut split, &mut seat.timeline);
                seat.flight.decode_step(&mut TimedTransport(&mut measured))
            };
            seat.split = Some(split.suspend());
            step.stop(tenta_device::hot_trace::Point::DriverStep);
            (seat.flight.request(), seat.flight.slot(), progress)
        };
        let ended = slice_now(runtime);
        self.note_round_turn(
            ended.saturating_duration_since(turn_began),
            runtime.device_passes(),
        );
        if self.round_waiting.is_empty() && !self.firsts_lead {
            self.last_texts = Some(ended);
        }
        // **A step that refused belongs to the seat that took it.** The refusal is recorded against
        // this request, the seat is abandoned rather than finished, and the turn names it — so a
        // caller holding this client's socket and three others writes the status on the right one.
        let end = tenta_device::hot_trace::Span::start();
        let progress = match progress {
            Ok(progress) => {
                if let Some(seat) = self.seated.get_mut(chosen) {
                    seat.step_busy = None;
                    seat.progressed = Instant::now();
                    runtime.note_progress();
                }
                // a seat left out found its block, so the whole batch is offered again
                self.offer_refused
                    .get_mut()
                    .take_if(|refused| refused.left_out.contains(&slot));
                progress
            }
            // **a decoding seat's step the backend refused with no effect waits seated** (an ordinary `BUSY`, ADR-0023; the
            // 3090's 12-client run of 2026-11-18: a step short of the pool's room had ended its request): the flow closed
            // the step, so the seat is swapped out where a swap can be made (ADR-0055) and otherwise asked again after a
            // wait while the boundaries' room roads give idle room back; past the drain's bound it ends with the capacity
            // stop, never a client's error
            Err(ServingRefusal::Flow(
                tenta_request_runtime::error::StepCommitRefusal::ExecutorBusy { refusal },
            )) => {
                self.wait_after_busy(chosen, request, runtime, &refusal)?;
                return Ok(Turn::Idle);
            }
            Err(refusal) => {
                self.abandon_seat(chosen, request, refusal, runtime)?;
                return Ok(Turn::Failed { request, slot });
            }
        };
        let ended = progress == StepProgress::Ended
            || !self
                .seated
                .get(chosen)
                .is_some_and(|seat| seat.flight.is_generating());
        if ended {
            if !self.round_waiting.is_empty() {
                return Ok(Turn::Stepped { request, slot });
            }
            return self.close_completed(runtime, clock, audit);
        }
        end.stop(tenta_device::hot_trace::Point::DriverSeatEnd);
        Ok(Turn::Stepped { request, slot })
    }

    /// **Asks the seats held for another model's give again, at the boundary** (the idle-before-live order, road B, the
    /// coordinator's conditions of 2026-11-21): a held seat whose next chunk is answered anything but [`ChunkRoom::Hold`],
    /// or whose hold ran out its patience ([`note_room_answer`]), takes its chunk again as before. Only held seats are
    /// asked here: a seat says its want only when its chunk is about to run (the review of 686098155, its M2).
    fn release_held_chunks(&mut self, runtime: &R) {
        let room_waits = &mut self.room_waits;
        for seat in &mut self.seated {
            if seat.room_wait.is_none() || seat.flight.prefill_remaining() == 0 {
                continue;
            }
            let answer = chunk_room_of(runtime, &seat.flight, 0, (false, true));
            let _ = note_room_answer(seat, answer, room_waits);
        }
    }

    /// **Asks the seats of a chosen call what their chunks do about the card's room** ([`chunk_room_of`], the idle-before-live
    /// order, road B): answers whether a seat of the call is now held (the call is chosen again without it) and whether a
    /// want was said a chunk early ([`ChunkRoom::EndSlice`]: the slice ends after this call). Only the call's seats say a
    /// want (the review of 686098155, its M2: every queued prompt said one before every call).
    fn rooms_of_the_call(
        &mut self,
        runtime: &R,
        call: &[(RequestSlotId, crate::execute::PrefillChunk)],
        say: bool,
    ) -> (bool, bool) {
        let room_waits = &mut self.room_waits;
        let (mut held, mut end) = (false, false);
        // (a prompt's run asks once, for all of its chunks)
        for run in call.chunk_by(|(one, _), (other, _)| one == other) {
            let Some((slot, last)) = run.last() else {
                continue;
            };
            let Some(seat) = self
                .seated
                .iter_mut()
                .find(|seat| seat.flight.slot() == *slot)
            else {
                continue;
            };
            let was_held = seat.room_wait.is_some();
            match note_room_answer(
                seat,
                chunk_room_of(runtime, &seat.flight, end_of(last), (say, was_held)),
                room_waits,
            ) {
                ChunkRoom::Hold => held = true,
                ChunkRoom::EndSlice => end = true,
                ChunkRoom::Go => {}
            }
        }
        (held, end)
    }

    /// **Keeps every seat's promise, swapping a request out where the pool runs dry** (ADR-0055).
    ///
    /// Seats are asked in admission order. A seat the pool cannot top up is covered, at a round
    /// boundary, by swapping out the most recently admitted request that is still at its prompt, or where
    /// there is none the most recently admitted that is decoding — itself, when it is the youngest — and
    /// asking again ([`Self::swap_out_youngest`]); a request admitted earlier is never swapped out
    /// for a later one. Between the rows of a pass nothing is swapped: those seats hold rows or a
    /// verify waiting for its commit. When no swap can cover a temporary shortage, end one
    /// exhausted writer and let the others retry after its close. A request larger than
    /// the entire pool still ends at its own capacity limit.
    fn keep_promises(&mut self, runtime: &R, boundary: bool) -> ServingResult<()> {
        let mut index = 0;
        let mut exhausted = None;
        // Each swap takes one seat out of the candidates, so this many retries is a bound.
        let mut swaps_left = self.seated.len();
        while index < self.seated.len() {
            if boundary && let Some(seat) = self.seated.get_mut(index) {
                seat.waiting_for_release = None;
            }
            let asked = self.seated.get(index).and_then(|seat| {
                if seat.swapped_at.is_some() {
                    return None;
                }
                seat.flight
                    .pending_decode()
                    .map(|pending| (seat.flight.slot(), pending.position))
            });
            let Some((slot, position)) = asked else {
                index += 1;
                continue;
            };
            if let Some(seat) = self.seated.get_mut(index) {
                seat.writing.goes_on(Instant::now());
            }
            // A refusal that is not the pool being short is left to the step itself, which refuses
            // by name for that seat alone.
            // **Between the rows of a pass only the pass's seats step before the next boundary**:
            // a seat outside it — a prompt just written — is asked at that boundary, where it can
            // be covered by a swap, and is never held to the capacity stop here for a step it
            // cannot take yet.
            if !boundary && !self.round_waiting.contains(&slot) {
                index += 1;
                continue;
            }
            let result = runtime.keep_promise(slot, position);
            if let Err(ServingRefusal::TierRoomComing {
                wanted_blocks,
                coming_blocks,
            }) = result
            {
                // This copy has not returned the blocks yet. Wait for the
                // next boundary, where the normal tier poll runs first.
                // Between rows the pass already owns the step it was
                // offered. Keep its earlier claim and let it commit.
                if boundary && let Some(seat) = self.seated.get_mut(index) {
                    seat.waiting_for_release = Some(Release::Copy {
                        wanted_blocks,
                        coming_blocks,
                    });
                }
                index += 1;
                continue;
            }
            let Some(short) = result.unwrap_or(None) else {
                if let Some(seat) = self.seated.get_mut(index) {
                    seat.waiting_for_release = None;
                    seat.flight.lift_capacity_cap();
                    // the room landed: a hold for another model's give is over, and a spent one forgotten
                    seat.room_wait = None;
                    seat.room_wait_spent = None;
                }
                index += 1;
                continue;
            };
            // **An idle seat of another model is asked before a live request of this one is swapped out** (the
            // coordinator's ruling of 2026-11-20 on the cross-model roads, "asked first, not always first"): the
            // refused reservation says this shortfall to the device's room at every short reading, and while the seat is
            // still within its margin and another model offers an idle context nothing is swapped: that model
            // gives at its own next boundary by the ladder it has for another model's want, and this seat steps
            // on meanwhile at no cost. Once the margin is gone the swap is made exactly as before, whatever is
            // offered: the wait is bounded in positions, by the margin, and by nothing else. The same early want
            // is what puts another model's idle seat before a backend's own spill of this model's live seat
            // inside a step (no host word is asked there); a prompt chunk that runs the budget dry with no top-up
            // before it, or a give slower than the margin, still meets the live spill or the swap.
            if short.within_margin && short.idle_offered {
                if let Some(seat) = self.seated.get_mut(index) {
                    seat.waiting_for_release = Some(Release::Pool(short));
                }
                index += 1;
                continue;
            }
            // **Past the margin, another model's give on its way before a live give of this one** (the idle-before-live
            // order, the coordinator's conditions of 2026-11-21: the own model's cache arm and idle seats were asked by
            // the top-up's reservation, the device's other models by the want it said; only a give NAMED for that want and
            // still within `ROOM_MOVE_PATIENCE` holds the seat, so no hold is ever made on a guess): the seat takes no turn
            // and the next boundary asks its top-up again; a give that answers nothing, or its patience spent, ends the
            // hold and the swap below is made as before. Said once a hold (`room_wait`).
            let asked =
                if boundary && !short.within_margin && short.give_on_its_way && !short.never_fits {
                    ChunkRoom::Hold
                } else {
                    ChunkRoom::Go
                };
            if let Some(seat) = self.seated.get_mut(index)
                && note_room_answer(seat, asked, &mut self.room_waits) == ChunkRoom::Hold
            {
                seat.waiting_for_release = Some(Release::Pool(short));
                index += 1;
                continue;
            }
            if boundary && !short.never_fits && swaps_left > 0 {
                swaps_left -= 1;
                match self.swap_out_youngest(runtime, index, short.within_margin)? {
                    Preempted::Out(victim) => {
                        // The seat itself went out: it waits, and the next seat is asked.
                        if victim == index {
                            index += 1;
                        }
                        continue;
                    }
                    Preempted::Abandoned(gone) => {
                        if gone < index {
                            index -= 1;
                        }
                        continue;
                    }
                    Preempted::Nobody => {}
                }
            }
            // Even a writer still inside its margin has first claim on a release.
            // It can take steps while it waits. A promise that can never fit
            // alone has no such claim, whatever room its neighbours might return.
            if let Some(seat) = self.seated.get_mut(index) {
                if short.never_fits {
                    if !short.within_margin {
                        cap_the_seat(seat, short);
                    }
                } else if !boundary && short.tokens_left == 0 {
                    cap_the_seat(seat, short);
                } else {
                    // A positive remainder already excludes the widest verify.
                    // The next step fits. Recheck after its commit. A token
                    // budget here could end many writers in the same round.
                    if short.tokens_left == 0 {
                        exhausted = Some(slot);
                    }
                    seat.waiting_for_release = Some(Release::Pool(short));
                }
            }
            index += 1;
        }
        // A single closed writer can fund many top-ups. End the youngest
        // exhausted writer first, then retry after its blocks have returned.
        // A mixed offer may check twice before the same close.
        if boundary
            && let Some(slot) = exhausted
            && self.seated.iter().all(|seat| seat.flight.is_generating())
            && let Some(seat) = self
                .seated
                .iter_mut()
                .find(|seat| seat.flight.slot() == slot)
            && let Some(Release::Pool(short)) = seat.waiting_for_release.take()
        {
            cap_the_seat(seat, short);
        }
        Ok(())
    }

    /// **A step or chunk's refusal, as its seat takes it**: one the backend gave with no effect
    /// (`StepCommitRefusal::ExecutorBusy`) makes the seat wait ([`Self::wait_after_busy`]); any other abandons it. Answers
    /// whether the seat was abandoned.
    fn refused_or_waits(
        &mut self,
        index: usize,
        request: RequestId,
        refusal: ServingRefusal,
        runtime: &R,
    ) -> ServingResult<bool> {
        match refusal {
            ServingRefusal::Flow(
                tenta_request_runtime::error::StepCommitRefusal::ExecutorBusy { refusal },
            ) => self.wait_after_busy(index, request, runtime, &refusal),
            refusal => {
                self.abandon_seat(index, request, refusal, runtime)?;
                Ok(true)
            }
        }
    }

    /// **A seat whose step or prompt chunk was refused with no effect waits** ([`StepBusy`]): a decoding seat is swapped
    /// out at once where a swap can be made; any is asked again after a doubling wait. Once it has waited the drain's
    /// hard bound a decoding seat ends with the capacity stop and what it wrote, and a seat still writing its prompt is
    /// refused as the pool's shortfall (`429`). Answers whether the seat was abandoned.
    fn wait_after_busy(
        &mut self,
        index: usize,
        request: RequestId,
        runtime: &R,
        refusal: &str,
    ) -> ServingResult<bool> {
        let now = Instant::now();
        let Some(seat) = self.seated.get(index) else {
            return Ok(false);
        };
        let slot = seat.flight.slot();
        let prefilling = seat.flight.prefill_remaining() > 0;
        let before = seat.step_busy;
        let since = before.map_or(now, |busy| busy.since);
        // **a wait nothing can lift ends at its own patience** ([`LONE_BUSY_PATIENCE`]): the room road is asked first
        // (the want said to the device, an idle seat of the model taken back). The rule is the device's: room may come
        // while any other seat of this model still steps or writes, or the runtime says so (a move, a spill or an import
        // on its way, another model of the device with a request in flight or an idle context). Seats that all wait
        // are each unliftable, and the most recently admitted ends first, as the swap rule picks its victim.
        // **A seat is live while it commits** (the 3090's rerun of 2026-11-19: the rule fired beside a seat that was
        // decoding, refused and asked again like this one, so at the instant of this refusal it stood inside its own
        // backoff and was counted as waiting): any other seat that committed a step or a chunk within the patience.
        // **And a seat is live while its own wait can be lifted** (AMD's served runs of 2026-11-24: a request staged
        // from the disk tier waits for its own sink, 2.9 s once; a second request queued behind it for its blocks,
        // admitted after it, would have been ended beside it): a seat the room road answered anything but `Nothing`
        // when it was last refused, whose own wait the drain's hard bound ends. **Only while that seat still asks**
        // (the review of this rule, High: a decoding seat refused with room on its way is swapped out at once and
        // keeps its last answer for as long as it is out, nothing asking it again; a prompt seat beside it, which
        // no swap takes, would have waited the drain's hard bound for it instead of the patience): its next retry
        // not overdue by the patience, which a seat swapped out or held off its retries soon is.
        // **And a seat is live while its prompt is still being written and it does not wait itself** (the coordinator's
        // rule of 2026-12-12, CLAUDE.md's "a seated prompt still being written is a drain"): one wide prompt pass
        // commits nothing for longer than the patience (an 8K prompt's chunk run on the 3090), and a seat waiting beside
        // it for blocks was refused `429` though the pass in flight would free or publish room
        let any_live = |waiting_lives_for: std::time::Duration| {
            self.seated.iter().enumerate().any(|(other, seat)| {
                let lives_for = if seat.step_busy.is_some() {
                    waiting_lives_for
                } else {
                    self.lone_busy_patience
                };
                other != index
                    && neighbour_live(NeighbourStanding {
                        generating: seat.flight.is_generating(),
                        progressed: now.saturating_duration_since(seat.progressed) < lives_for,
                        liftable: seat.step_busy.is_some_and(|busy| {
                            busy.liftable
                                && now.saturating_duration_since(busy.retry_at)
                                    < self.lone_busy_patience
                        }),
                        // (one that is out holds nothing and writes nothing)
                        writing_prompt: seat.flight.prefill_remaining() > 0
                            && seat.swapped_at.is_none(),
                        waiting: seat.step_busy.is_some() || seat.tower_wait,
                    })
            })
        };
        let others_live = any_live(self.lone_busy_patience);
        let others_stand = !any_live(self.lone_busy_patience / GIVES_WAY_WITHIN);
        let youngest_waiting = !self.seated.iter().enumerate().any(|(other, seat)| {
            // (one out in host memory asks nothing and holds nothing)
            other > index && seat.step_busy.is_some() && seat.swapped_at.is_none()
        });
        let room = runtime.room_for_a_busy_step(slot);
        let others = runtime.others_progress();
        // **what another model only offers has an end too** ([`OFFERED_PATIENCES`]), begun again whenever that model gets on
        let patience = match room {
            crate::ports::BusyRoom::Nothing => Some(self.lone_busy_patience),
            crate::ports::BusyRoom::Offered if before.is_some_and(|busy| busy.others == others) => {
                Some(self.lone_busy_patience * OFFERED_PATIENCES)
            }
            _ => None,
        };
        let lone = !others_live && youngest_waiting && patience.is_some();
        let waited = since.elapsed();
        let alone = lone.then(|| {
            let spent = before.and_then(|busy| Some(busy.alone? + busy.wait));
            spent.unwrap_or_default()
        });
        let stood = (others_stand && youngest_waiting && patience.is_some()).then(|| {
            let spent = before.and_then(|busy| Some(busy.stood? + busy.wait));
            spent.unwrap_or_default()
        });
        let past = |spent: Option<std::time::Duration>, limit: Option<std::time::Duration>| {
            spent
                .zip(limit)
                .is_some_and(|(spent, limit)| spent >= limit)
        };
        // **every seated request waits and holds blocks: the last admitted prompt gives way** ([`GIVES_WAY_WITHIN`])
        if past(stood, patience.map(|patience| patience / GIVES_WAY_WITHIN))
            && self.a_prompt_gives_way(runtime, now, refusal)
        {
            // (this seat gave way itself, or is asked again at once)
            return Ok(false);
        }
        let Some(seat) = self.seated.get(index) else {
            return Ok(false);
        };
        let lone_ended = past(alone, patience);
        if waited >= crate::drain::limits().hard || lone_ended {
            eprintln!(
                "tenta serve request={} step_busy=ended reason={} waited_ms={}{} refusal=\"{refusal}\"",
                request.get(),
                if !lone_ended {
                    "capacity"
                } else if room == crate::ports::BusyRoom::Offered {
                    "capacity-offered-and-not-given"
                } else {
                    "capacity-nothing-can-free-room"
                },
                waited.as_millis(),
                // (who said there was room and gave none, by name)
                match runtime.others_offering() {
                    others if others.is_empty() => String::new(),
                    others => format!(" offered_by=\"{others}\""),
                }
            );
            if prefilling && lone_ended {
                // not "fits when a request in flight finishes": none is in flight
                self.abandon_seat(
                    index,
                    request,
                    ServingRefusal::KvPoolDrainBound {
                        waited_secs: waited.as_secs(),
                        expected_secs: None,
                    },
                    runtime,
                )?;
                return Ok(true);
            }
            if prefilling {
                self.abandon_seat(
                    index,
                    request,
                    ServingRefusal::KvPoolExhausted {
                        wanted_blocks: 0,
                        room_blocks: 0,
                    },
                    runtime,
                )?;
                return Ok(true);
            }
            if let Some(seat) = self.seated.get_mut(index) {
                seat.step_busy = None;
                cap_the_seat(
                    seat,
                    crate::ports::CapacityShort {
                        tokens_left: 0,
                        wanted_blocks: 0,
                        room_blocks: 0,
                        never_fits: false,
                        within_margin: false,
                        idle_offered: false,
                        give_on_its_way: false,
                    },
                );
            }
            return Ok(false);
        }
        let position = (!prefilling)
            .then(|| seat.flight.pending_decode().map(|pending| pending.position))
            .flatten();
        let began = Instant::now();
        let swapped = position
            .is_some_and(|position| matches!(runtime.swap_out(slot, position, true), Ok(true)));
        if swapped {
            self.went_out(index, position.unwrap_or(0), began);
        }
        let Some(seat) = self.seated.get_mut(index) else {
            return Ok(false);
        };
        let wait = seat.step_busy.map_or(STEP_BUSY_RETRY_LEAST, |busy| {
            (busy.wait * 2).min(STEP_BUSY_RETRY_MOST)
        });
        seat.step_busy = Some(StepBusy {
            since,
            retry_at: now + wait,
            wait,
            alone,
            stood,
            others,
            liftable: patience.is_none(),
        });
        // (the room road's answer beside it: whether anything this host knows of can still free a block)
        eprintln!(
            "tenta serve request={} step_busy=waits prefilling={prefilling} swapped={swapped} wait_ms={} room={} refusal=\"{refusal}\"",
            request.get(),
            wait.as_millis(),
            match room {
                crate::ports::BusyRoom::NotForRoom => "not-for-room",
                crate::ports::BusyRoom::MayCome => "may-come",
                crate::ports::BusyRoom::Offered => "offered",
                crate::ports::BusyRoom::Nothing => "nothing",
            }
        );
        Ok(false)
    }

    /// **The waiting prompt admitted last goes out to host memory for the others** ([`GIVES_WAY_WITHIN`]), the next older
    /// where its copy is refused or it went out [`GIVES_WAY_AT_MOST`] times; each request that stays is asked again at once,
    /// with its whole patience. Answers whether one did: none does where no other request holds a block, or where this
    /// server has no store for a seat that goes out.
    fn a_prompt_gives_way(&mut self, runtime: &R, now: Instant, refusal: &str) -> bool {
        let holding: Vec<(RequestId, bool)> = self
            .seated
            .iter()
            .filter(|seat| seat.holds_blocks())
            .map(|seat| (seat.flight.request(), seat.flight.prefill_remaining() > 0))
            .collect();
        if holding.len() < 2 {
            return false;
        }
        let mut began = Instant::now();
        let gone = self
            .seated
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, seat)| {
                if !seat.holds_blocks()
                    || seat.step_busy.is_none()
                    || seat.gave_way >= GIVES_WAY_AT_MOST
                {
                    return None;
                }
                let written = seat.flight.pending_prefill()?.first_position;
                began = Instant::now();
                matches!(
                    runtime.swap_out(seat.flight.slot(), written, true),
                    Ok(true)
                )
                .then_some((index, written))
            });
        let Some((gone, written)) = gone else {
            return false;
        };
        self.went_out(gone, written, began);
        for (other, seat) in self.seated.iter_mut().enumerate() {
            if other == gone {
                let request = seat.flight.request();
                seat.gave_way += 1;
                seat.gave_way_to = holding
                    .iter()
                    .copied()
                    .filter(|(held, _)| *held != request)
                    .collect();
                eprintln!(
                    "tenta serve request={} step_busy=gives-way times={} positions={written} refusal=\"{refusal}\"",
                    request.get(),
                    seat.gave_way
                );
            } else if let Some(busy) = &mut seat.step_busy {
                busy.retry_at = now;
                busy.wait = STEP_BUSY_RETRY_LEAST;
                busy.alone = None;
                busy.stood = None;
            }
        }
        true
    }

    /// The seat at `index` went out at `position` by a copy that `began` then: its time of writing stops, and the copy prices the
    /// next ones. Answers what it took.
    fn went_out(&mut self, index: usize, position: u64, began: Instant) -> std::time::Duration {
        let now = Instant::now();
        let took = now.saturating_duration_since(began);
        self.turns
            .copies
            .note(TurnCopy::Out, positions_of(position), took);
        if let Some(seat) = self.seated.get_mut(index) {
            seat.swapped_at = Some(now);
            seat.waiting_for_release = None;
            seat.writing.stops(began);
        }
        self.preemption.preempted = self.preemption.preempted.saturating_add(1);
        took
    }

    /// **Whether the prompt of `request`, which gave way, stays out**: none of the requests it gave way to has written its
    /// prompt whole or ended since, and one still holds blocks, so it would only stand among them again.
    fn stays_out(&self, request: RequestId) -> bool {
        let Some(out) = self
            .index_of(request)
            .and_then(|index| self.seated.get(index))
        else {
            return false;
        };
        let done = |&(held, wrote_prompt): &(RequestId, bool)| {
            self.index_of(held)
                .and_then(|index| self.seated.get(index))
                .is_none_or(|seat| wrote_prompt && seat.flight.prefill_remaining() == 0)
        };
        !out.gave_way_to.is_empty()
            && self.seated.iter().any(Seat::holds_blocks)
            && !out.gave_way_to.iter().any(done)
    }

    /// **The prompts still out wait for one more to be done** once one of them came back: they come back one at a time. One
    /// that gave way to an answer that grows waits for room alone.
    fn the_others_stay_out(&mut self) {
        let holding: Vec<(RequestId, bool)> = self
            .seated
            .iter()
            .filter(|seat| seat.holds_blocks())
            .map(|seat| (seat.flight.request(), seat.flight.prefill_remaining() > 0))
            .collect();
        for seat in &mut self.seated {
            if seat.swapped_at.is_some()
                && seat.flight.prefill_remaining() > 0
                && !seat.gave_way_to.is_empty()
            {
                seat.gave_way_to.clone_from(&holding);
            }
        }
    }

    /// What a growing answer finds in each seat behind it ([`PromptBehind`]). A pass of a prompt has begun and not ended where
    /// the backend stopped its call at a layer or its run between two segments ([`Self::held_cut`], [`Self::held_run`]): going
    /// out would give up what it has run. A prompt whose picture is not read yet has no chunk to name its place by.
    fn prompts_for_growth(&self) -> Vec<PromptBehind> {
        let run = self.held_run_seat().map(|seat| seat.flight.request());
        let cut = self.held_call().is_some();
        self.seated
            .iter()
            .map(|seat| {
                let request = seat.flight.request();
                if !seat.holds_blocks()
                    || seat.gave_way >= GIVES_WAY_TO_GROWTH_AT_MOST
                    || seat.flight.pending_prefill().is_none()
                {
                    return PromptBehind::No;
                }
                let in_the_cut = cut
                    && self
                        .held_cut
                        .iter()
                        .flatten()
                        .any(|(held, _)| *held == request);
                if in_the_cut || run == Some(request) {
                    PromptBehind::InAPass
                } else {
                    PromptBehind::Goes
                }
            })
            .collect()
    }

    /// **Swaps one request out for the answer at `short`, which grows and lacks blocks.**
    ///
    /// **First a request admitted behind it that is still at its prompt**, the latest first ([`prompts_behind`]): nobody has
    /// read a word of it, where an answer that stops is seen to stop (two R9700s, 32 clients at 8K, 2026-12-28: an answer
    /// stood for 7.5 s, others for 12.0 and 13.4 s, while a later prompt kept its blocks). It goes out at the positions it has
    /// written and comes back behind the answers that are out, before anybody new is seated.
    ///
    /// **Then the most recently admitted that is decoding**, the next older one in turn when a swap is refused for want of room
    /// in the store (a shorter seat may fit), down to `short` and no further ([`victim_order`]): a request admitted before the
    /// one short of room is never swapped out for it. **A seat swaps itself out only once its margin is gone** (review L):
    /// `within_margin`, the next boundary may cover it at no cost, so only younger seats are asked for it now, and nobody
    /// where a later prompt could go once its pass has ended.
    ///
    /// A request whose swap the backend refused outright is abandoned: its region is in no state anything can describe.
    fn swap_out_youngest(
        &mut self,
        runtime: &R,
        short: usize,
        within_margin: bool,
    ) -> ServingResult<Preempted> {
        let behind = self.prompts_for_growth();
        for index in prompts_behind(&behind, short) {
            let written = self
                .seated
                .get(index)
                .and_then(|seat| seat.flight.pending_prefill())
                .map(|pending| pending.first_position);
            let Some(written) = written else {
                continue;
            };
            let gone = self.swap_one_out(runtime, index, written, true)?;
            if let Preempted::Out(index) = gone
                && let Some(seat) = self.seated.get_mut(index)
            {
                seat.gave_way += 1;
                seat.gave_way_to.clear();
            }
            if gone != Preempted::Nobody {
                return Ok(gone);
            }
        }
        if within_margin
            && behind
                .iter()
                .skip(short + 1)
                .any(|seat| *seat == PromptBehind::InAPass)
        {
            return Ok(Preempted::Nobody);
        }
        let ready: Vec<bool> = self.seated.iter().map(Seat::ready).collect();
        let returned: Vec<bool> = self.seated.iter().map(Seat::just_returned).collect();
        for index in victim_order(&ready, &returned, short + usize::from(within_margin)) {
            let pending = self
                .seated
                .get(index)
                .and_then(|seat| seat.flight.pending_decode());
            let Some(pending) = pending else {
                continue;
            };
            let gone = self.swap_one_out(runtime, index, pending.position, true)?;
            if gone != Preempted::Nobody {
                return Ok(gone);
            }
        }
        Ok(Preempted::Nobody)
    }

    /// Swaps the seat at `index` out at `position`, the positions it holds: `Nobody` where the store takes no copy of it,
    /// `gives` as in [`FlowRuntime::swap_out`].
    fn swap_one_out(
        &mut self,
        runtime: &R,
        index: usize,
        position: u64,
        gives: bool,
    ) -> ServingResult<Preempted> {
        let Some(seat) = self.seated.get(index) else {
            return Ok(Preempted::Nobody);
        };
        let (slot, request) = (seat.flight.slot(), seat.flight.request());
        let prompt = seat.flight.prefill_remaining() > 0;
        let began = Instant::now();
        match runtime.swap_out(slot, position, gives) {
            Ok(true) => {
                let took = self.went_out(index, position, began);
                eprintln!(
                    "tenta serve request={} preempted=swap positions={position} prompt={prompt} out_us={} swapped_now={}",
                    request.get(),
                    took.as_micros(),
                    self.swapped_out()
                );
                Ok(Preempted::Out(index))
            }
            Ok(false) => Ok(Preempted::Nobody),
            Err(refusal) => {
                eprintln!(
                    "tenta serve request={} preempted=refused reason=\"{refusal}\"",
                    request.get()
                );
                self.abandon_seat(index, request, refusal, runtime)?;
                Ok(Preempted::Abandoned(index))
            }
        }
    }

    /// **Brings swapped requests back while the pool can promise them their blocks, the one that went out first before the
    /// others** (ADR-0055, amendment of 2026-12-26): nobody is overtaken while a request runs that will free room. With
    /// nothing running the next one is tried, so the device never stands idle for the first; it stays out and is asked again.
    /// Where none comes back with nothing else holding a block, each ends by the capacity stop, as one does whose saved copy is
    /// gone; one whose return the backend refused is abandoned.
    ///
    /// **An answer that has been out for a turn's time takes the place of the one written longest** ([`Self::takes_a_turn`]), one
    /// a boundary and none behind another's return: the copies of one turn are all that the others wait for in this gap. An answer
    /// that went out for one that then did not come back is the first to return, into the room it gave.
    fn resume_swapped(&mut self, runtime: &R) -> ServingResult<()> {
        let turn_waits = std::mem::take(&mut self.turn_waits);
        let mut out: Vec<(u8, Instant, Instant, RequestId)> = self
            .seated
            .iter()
            .filter_map(|seat| {
                // (a prompt that gave way comes behind the answers begun, the one that arrived first before the others:
                // the last admitted went out first)
                let since = seat.swapped_at?;
                let prompt = seat.flight.prefill_remaining() > 0;
                let (class, turn) = match (prompt, seat.out_for_nothing) {
                    (true, _) => (2, seat.arrived),
                    (false, nothing) => (u8::from(!nothing), since),
                };
                Some((class, turn, since, seat.flight.request()))
            })
            .collect();
        // (stable: two of one instant by admission)
        out.sort_by_key(|(class, turn, ..)| (*class, *turn));
        let mut unfit = Vec::new();
        let mut came_back = false;
        for (class, _, since, request) in out {
            let prompt = class == 2;
            if prompt && self.stays_out(request) {
                break;
            }
            let Some(index) = self.index_of(request) else {
                continue;
            };
            let Some(seat) = self.seated.get(index) else {
                continue;
            };
            let slot = seat.flight.slot();
            let beside = self
                .seated
                .iter()
                .filter(|seat| seat.holds_blocks())
                .count();
            // (one that went out for nothing takes back the room it gave: what the others top up with is not asked beside it)
            let tops_up = if class == 0 { 0 } else { beside };
            let mut asked = Instant::now();
            let mut back = runtime.swap_in(slot, tops_up);
            if tops_up < beside && matches!(back, Ok(SwapIn::NoRoom(Some(_)))) {
                // (that room is taken: it waits as any other, and what it lacks is counted as a turn asks it)
                back = runtime.swap_in(slot, beside);
            }
            let mut turn = false;
            if let Ok(SwapIn::NoRoom(Some(lacks))) = back
                && !prompt
                && beside > 0
            {
                if came_back {
                    return Ok(());
                }
                let asks = (request, slot, turn_waits);
                let Some(took) = self.takes_a_turn(runtime, asks, since, lacks)? else {
                    return Ok(());
                };
                (asked, back) = took;
                turn = true;
            }
            // (one that went out for it may have been abandoned, and every seat behind that one moved up)
            let Some(index) = self.index_of(request) else {
                continue;
            };
            if !matches!(back, Ok(SwapIn::Waits))
                && let Some(seat) = self.seated.get_mut(index)
            {
                seat.kept_out = None;
            }
            match back {
                Ok(SwapIn::Restored) => {
                    let took = asked.elapsed();
                    came_back = true;
                    let waited = u64::try_from(since.elapsed().as_millis()).unwrap_or(u64::MAX);
                    let at = self.seated.get(index).map_or(0, |seat| {
                        let decode = seat.flight.pending_decode().map(|next| next.position);
                        let prompt = seat
                            .flight
                            .pending_prefill()
                            .map(|next| next.first_position);
                        decode.or(prompt).map_or(0, positions_of)
                    });
                    self.turns.copies.note(TurnCopy::Back, at, took);
                    if let Some(seat) = self.seated.get_mut(index) {
                        seat.swapped_at = None;
                        seat.out_for_nothing = false;
                        seat.returned_at = seat.flight.pending_decode().map(|next| next.position);
                        if prompt {
                            // (another request was done since: its wait begins afresh)
                            seat.step_busy = None;
                        }
                        // **live from its return** (the review of 18293af49: resumed after more than the patience it
                        // was not live until its first commit, and a seat waiting beside it could be ended at once)
                        seat.progressed = Instant::now();
                    }
                    // (the backend gave its run up when the seat went out, so the next begins anew)
                    self.held_run = self.held_run.take().filter(|held| held.request != request);
                    let mut cut = self.held_cut.iter().flatten();
                    if cut.any(|(of, _)| *of == request) {
                        self.held_cut_spent = std::time::Duration::ZERO;
                    }
                    if prompt {
                        self.the_others_stay_out();
                    }
                    self.preemption.resumed = self.preemption.resumed.saturating_add(1);
                    self.preemption.longest_wait_ms = self.preemption.longest_wait_ms.max(waited);
                    self.preemption.stood_ms = self.preemption.stood_ms.saturating_add(waited);
                    eprintln!(
                        "tenta serve request={} resumed=swap waited_ms={waited} prompt={prompt} turn={turn} back_us={} since_offer_ms={} swapped_now={}",
                        request.get(),
                        took.as_micros(),
                        self.since_offer(runtime).as_millis(),
                        self.swapped_out()
                    );
                    if turn {
                        self.preemption.turns = self.preemption.turns.saturating_add(1);
                        return Ok(());
                    }
                }
                Ok(SwapIn::NoRoom(_)) if beside > 0 => return Ok(()),
                Ok(SwapIn::NoRoom(_)) => unfit.push(request),
                // **a step or a transfer in the way ends by itself**: whoever is seated writes on meanwhile. With nobody seated the
                // next one is tried, and one kept out for all of that time ends as one that finds no room
                Ok(SwapIn::Waits) if beside > 0 => {
                    if let Some(seat) = self.seated.get_mut(index) {
                        seat.kept_out = None;
                    }
                    return Ok(());
                }
                Ok(SwapIn::Waits) => {
                    let now = Instant::now();
                    let since = self
                        .seated
                        .get_mut(index)
                        .map_or(now, |seat| *seat.kept_out.get_or_insert(now));
                    // (as long as for room that another model only offers: a large transfer takes longer than a step)
                    let patience = self.lone_busy_patience * OFFERED_PATIENCES;
                    if now.saturating_duration_since(since) >= patience {
                        unfit.push(request);
                    }
                }
                Ok(SwapIn::Lost) => self.end_a_swapped(request, runtime)?,
                // **room is on its way** (an idle seat's image leaving on a demotion in flight): the seat waits swapped
                // and asks again next round. Answered as a refusal, it ended a Gemma 4 request of the 32-client cell of
                // 2026-12-07 with a 429 once a seat promised from the card alone was swapped out
                Err(ServingRefusal::TierRoomComing { .. }) => return Ok(()),
                Err(refusal) => {
                    self.abandon_seat(index, request, refusal, runtime)?;
                }
            }
        }
        // Nothing in flight will free a block for them.
        if !self.seated.iter().any(Seat::holds_blocks) {
            for request in unfit {
                self.end_a_swapped(request, runtime)?;
            }
        }
        Ok(())
    }

    /// **The answer of `request`, outside since `since`, takes a place** where its turn is due ([`crate::turns::Turns::next`]) and
    /// the turn's copies end within the decode gap: the answers written longest without a stop go out for the blocks it `lacks`, one
    /// after the other until the pool has them. Answers when it was asked in the last time, and what the pool said; `None` where
    /// nobody went out.
    ///
    /// The store must take each copy as it is, with nothing in it given up for a turn; where the device states what the store holds,
    /// it holds all of them before the first goes ([`FlowRuntime::store_holds`]). It asks again only a period later.
    ///
    /// **Nobody is copied beside a round that runs ahead** ([`FlowRuntime::runs_ahead`]): the copy would wait for that round and
    /// might throw it away, which no price here counts. The turn waits a boundary and the round before it starts none behind it
    /// ([`Self::next_call`]), for [`TURN_WAITS_AT_MOST`] boundaries, then a period as after any other.
    ///
    /// **Once somebody went out the gap is spent**, whoever came back, and those who went out for one that did not are the first to
    /// return. Only blocks that the pool lacks are taken from others, so the first shortage of another kind ends it.
    fn takes_a_turn(
        &mut self,
        runtime: &R,
        (request, slot, waited): (RequestId, RequestSlotId, u8),
        since: Instant,
        lacks: usize,
    ) -> ServingResult<Option<(Instant, ServingResult<SwapIn>)>> {
        let now = Instant::now();
        let Some(positions) = self
            .index_of(request)
            .and_then(|index| self.seated.get(index))
            .filter(|seat| seat.writing.may_turn(now, self.turns.turn))
            .and_then(|seat| seat.flight.pending_decode())
            .map(|next| positions_of(next.position))
        else {
            return Ok(None);
        };
        let waiting = crate::turns::Outside {
            out_for: now.saturating_duration_since(since),
            positions,
            lacks: lacks.max(1),
        };
        if !self.turns.is_due(waiting.out_for, now)
            || runtime.turns_rest(now)
            || (self.turned_before && self.a_prompt_is_being_written())
        {
            return Ok(None);
        }
        let (mut writers, mut seats) = (Vec::new(), Vec::new());
        for (index, seat) in self.seated.iter().enumerate() {
            // (a seat with rows of a pass in flight, or held by a round, stays: it could not go out here)
            let Some(next) = seat.flight.pending_decode().filter(|_| seat.ready()) else {
                continue;
            };
            let others = self.seated.iter().enumerate();
            let others = others.filter(|(other, seat)| *other != index && seat.holds_blocks());
            let shared = others.map(|(_, other)| crate::turns::alike(&seat.prompt, &other.prompt));
            let tokens = (seat.flight.committed_tokens(), seat.flight.token_budget());
            writers.push(Writer {
                written_for: seat.writing.without_a_stop(now),
                positions: positions_of(next.position),
                blocks: runtime.blocks_given(seat.flight.slot(), shared.max().unwrap_or(0)),
                ends_in: self.turns.ends_in(tokens, seat.writing.whole(now)),
            });
            seats.push((seat.flight.request(), next.position));
        }
        let gap = self.rules.decode_gap;
        let left = gap.map(|gap| gap.saturating_sub(self.since_offer(runtime)));
        let turn = self.turns.next(&writers, waiting, now);
        let turn = turn.filter(|turn| left.is_none_or(|left| turn.copies <= left));
        let turn = turn.filter(|turn| {
            turn.going.len() == 1 || runtime.store_holds(turn.going.len()) != Some(false)
        });
        let Some(turn) = turn else {
            return Ok(None);
        };
        let ahead = runtime.runs_ahead();
        if ahead && waited < TURN_WAITS_AT_MOST {
            self.turn_waits = waited + 1;
            self.preemption.turns_waited = self.preemption.turns_waited.saturating_add(1);
            return Ok(None);
        }
        if let Some(seat) = self
            .index_of(request)
            .and_then(|index| self.seated.get_mut(index))
        {
            seat.writing.turns(now);
        }
        if ahead {
            return Ok(None);
        }
        let (mut last, mut gone_out, began) = (None, Vec::new(), Instant::now());
        for (gone, position) in turn.going.iter().filter_map(|own| seats.get(*own)) {
            let Some(index) = self.index_of(*gone) else {
                continue;
            };
            match self.swap_one_out(runtime, index, *position, false)? {
                Preempted::Nobody => break,
                Preempted::Out(_) => gone_out.push(*gone),
                Preempted::Abandoned(_) => {}
            }
            let beside = self.seated.iter().filter(|seat| seat.holds_blocks());
            let beside = beside.count();
            let asked = Instant::now();
            let back = runtime.swap_in(slot, beside);
            let short = matches!(back, Ok(SwapIn::NoRoom(Some(_))));
            last = Some((asked, back));
            if !short {
                break;
            }
        }
        // (a refused copy took its time as well)
        self.turned = true;
        if let Some(until) = self.turns.taken(began.elapsed(), Instant::now()) {
            runtime.note_turn(until);
        }
        if !matches!(last, Some((_, Ok(SwapIn::Restored)))) && !gone_out.is_empty() {
            self.preemption.turns_lost = self.preemption.turns_lost.saturating_add(1);
            eprintln!(
                "tenta serve request={} turn=lost out={} of={}",
                request.get(),
                gone_out.len(),
                turn.going.len()
            );
            for seat in &mut self.seated {
                seat.out_for_nothing |= gone_out.contains(&seat.flight.request());
            }
        }
        Ok(last)
    }

    /// Where `request` is seated.
    fn index_of(&self, request: RequestId) -> Option<usize> {
        self.seated
            .iter()
            .position(|seat| seat.flight.request() == request)
    }

    /// Ends a request that cannot come back from its swap with what it wrote, `length`, the reason named; one whose prompt
    /// is not written has nothing to answer and is refused.
    fn end_a_swapped(&mut self, request: RequestId, runtime: &R) -> ServingResult<()> {
        let index = self.index_of(request);
        if let Some(index) = index
            && let Some(seat) = self.seated.get(index)
            && seat.flight.prefill_remaining() > 0
        {
            let out = seat.swapped_at.map_or(0, |since| since.elapsed().as_secs());
            let refusal = ServingRefusal::KvPoolDrainBound {
                waited_secs: out,
                expected_secs: None,
            };
            return self.abandon_seat(index, request, refusal, runtime);
        }
        if let Some(seat) = index.and_then(|index| self.seated.get_mut(index)) {
            seat.swapped_at = None;
            cap_the_seat(
                seat,
                crate::ports::CapacityShort {
                    tokens_left: 0,
                    wanted_blocks: 0,
                    room_blocks: 0,
                    never_fits: false,
                    within_margin: false,
                    idle_offered: false,
                    give_on_its_way: false,
                },
            );
        }
        eprintln!(
            "tenta serve request={} resumed=refused reason=capacity",
            request.get()
        );
        Ok(())
    }

    /// **Gathers what each generating seat's next step would ask for, and offers the set.**
    ///
    /// A refusal from the offer is **not** a refusal of the round: the batched dispatch is an
    /// optimisation, and a driver that failed a request because a speed-up could not be prepared
    /// would be trading correctness for throughput in the wrong direction. What a failure costs is
    /// the speed-up.
    /// **The seated requests still writing their prompts**: each waits for the next round, so a
    /// verify round's extra time is theirs too ([`FlowRuntime::note_prompts_waiting`]).
    fn prompts_waiting(&self) -> usize {
        self.seated
            .iter()
            .filter(|seat| {
                seat.flight.is_generating()
                    && seat.flight.prefill_remaining() > 0
                    && seat.swapped_at.is_none()
                    && !seat.tower_wait
            })
            .count()
    }

    /// **Whether a prompt whose passes are cut for the decoders waits** ([`FlowRuntime::note_cut_prompt_waits`]): the
    /// backend cuts prompt passes and keeps a decode gap, the runtime writes prompt calls (the cut road's), and a seated
    /// prompt still being written is past the cut line ([`tenta_schedule::planner::prompt_is_cut`]). Beside such a prompt
    /// no round verifies: a verify round costs the prompt the time it adds over a plain step between every two of its
    /// segments, so the prompt keeps the share of the card it has beside plain decoders.
    fn cut_prompt_waits(&self, runtime: &R) -> bool {
        self.rules.decode_gap.is_some() && runtime.prefills_rows() && self.a_cut_prompt_is_written()
    }

    /// Whether a seated prompt past the cut line is still being written ([`tenta_schedule::planner::prompt_is_cut`]).
    fn a_cut_prompt_is_written(&self) -> bool {
        self.rules.prompt_cut.is_some()
            && self.seated.iter().any(|seat| {
                seat.flight.is_generating()
                    && seat.flight.prefill_remaining() > 0
                    && seat.swapped_at.is_none()
                    && !seat.tower_wait
                    && tenta_schedule::planner::prompt_is_cut(&self.rules, seat.prompt.len())
            })
    }

    /// **Whether a prompt waits beside the decoding seats on a driver that mixes**: rounds mix, the backend writes
    /// batched prefills and a seat is still writing its prompt ([`Self::mixed_round`]'s own condition).
    fn mixes_beside_a_prompt(&self, runtime: &R) -> bool {
        self.rules.mixed.is_some() && runtime.prefills_rows() && self.prefill_choice().is_some()
    }

    /// **What the call after the round gathered now is** (ADR-0062 amendments of 2026-12-06,
    /// [`tenta_schedule::planner::NextCall`], stated by [`FlowRuntime::note_next_call`]):
    /// - `Grows` where an answer goes out at the next boundary for one that waits ([`Self::takes_a_turn`]);
    /// - `Decode` where no prompt waits to be written, `Grows` where one of these seats' promises is topped up before the
    ///   next round ([`FlowRuntime::promise_grows_at`]): the round then starts no step ahead for that reservation to settle;
    /// - `Rides` where a prompt waits beside the seats on a driver that mixes ([`Self::mixes_beside_a_prompt`]) and the
    ///   planner composes a call for these seats' steps as it stands ([`Self::mixed_call`]; a riding step drafts nothing,
    ///   ADR-0062 amendment of 2026-12-05): such a round chains no step ahead;
    /// - `Prompt` where a prompt waits and the seats' next steps do not ride its call (a driver that does not mix, or a
    ///   round the planner would decline): the prompt's call comes first, and the round chains only where the executor
    ///   keeps the chained step beside the prompt's chunk.
    fn next_call(
        &self,
        runtime: &R,
        round: &[(&Seat<R>, tenta_request_runtime::stub::PendingDecode)],
    ) -> tenta_schedule::planner::NextCall {
        use tenta_schedule::planner::NextCall;
        if self.turn_waits > 0 {
            return NextCall::Grows;
        }
        if !self.a_prompt_is_being_written() {
            let grows = round.iter().any(|(seat, pending)| {
                runtime.promise_grows_at(seat.flight.slot(), pending.position.saturating_add(1))
            });
            return if grows {
                NextCall::Grows
            } else {
                NextCall::Decode
            };
        }
        if !self.mixes_beside_a_prompt(runtime) {
            return NextCall::Prompt;
        }
        let ready: Vec<_> = round
            .iter()
            .map(|(seat, pending)| tenta_schedule::planner::StepReady {
                seat: seat.flight.slot(),
                token: pending.token,
                position: pending.position,
                drafts: false,
            })
            .collect();
        if matches!(self.mixed_call(&ready), Ok(Some(_))) {
            NextCall::Rides
        } else {
            NextCall::Prompt
        }
    }

    fn offer_batched_decode(&self, runtime: &R) -> ServingResult<Option<Vec<RequestSlotId>>> {
        let gather = tenta_device::hot_trace::Span::start();
        let mut steps = Vec::with_capacity(self.seated.len());
        let mut runs = Vec::with_capacity(self.seated.len());
        let mut drafts = false;
        // The seats whose run is their next token alone, by run index (TF-P02-124).
        let mut plain = Vec::new();
        // **The round is decided as a whole first** (TF-P02-130): the runtime is told which seats
        // it carries, so a plain step or a verify round — and each seat's draft in it — is chosen
        // by what each serves at this many seats, before any seat is asked for its draft.
        let round: Vec<_> = self
            .seated
            .iter()
            .filter(|seat| seat.ready())
            .filter_map(|seat| Some((seat, seat.flight.pending_decode()?)))
            .collect();
        let slots: Vec<_> = round.iter().map(|(seat, _)| seat.flight.slot()).collect();
        // The requests still writing their prompts wait for this round: a verify round's extra time
        // is theirs too.
        runtime.note_prompts_waiting(self.prompts_waiting());
        runtime.note_cut_prompt_waits(self.cut_prompt_waits(runtime));
        // (without the row a request holds the others until its first text is out, with it only while its prompt is written)
        let lead = self.rules.first_texts_lead;
        let firsts = || self.seated.iter().filter(|seat| seat.awaits_first_text());
        let led = firsts().filter(|_| lead).map(|seat| seat.flight.slot());
        runtime.note_first_texts(
            firsts().any(|seat| !lead || seat.flight.prefill_remaining() > 0),
            &led.collect::<Vec<_>>(),
            self.texts_waited(slice_now(runtime)),
        );
        runtime.note_next_call(self.next_call(runtime, &round));
        // (what each seat's own text proposes is known before the round is decided: a copy is part of its price)
        for (seat, _) in &round {
            seat.flight.note_own_text();
        }
        runtime.gate_round(Some(&slots));
        for (seat, pending) in round {
            steps.push(BatchedStep {
                slot: seat.flight.slot(),
                token: pending.token,
                position: pending.position,
            });
            // **And what the step would draft** (TF-P02-021 phase 2): a round in which any seat
            // drafts verifies every seat's run in one pass, the plain seats as runs of one.
            let draft = seat.flight.pending_draft();
            drafts |= !draft.is_empty();
            if draft.is_empty() {
                plain.push((runs.len(), seat));
            }
            let mut tokens = Vec::with_capacity(draft.len() + 1);
            tokens.push(pending.token);
            tokens.extend(draft);
            runs.push(crate::execute::DraftRun {
                slot: seat.flight.slot(),
                position: pending.position,
                tokens,
            });
        }
        // **A round another seat's draft made a verify pass is asked again** (TF-P02-124): its
        // fixed price is paid whatever the seats that declined do, so each of them is asked for
        // its draft once more at the price of its own rows alone. A seat whose draft does not pay
        // even so stays a run of one row; nothing that is committed changes.
        if drafts && steps.len() > 1 && !plain.is_empty() {
            runtime.gather_beside_verify(Some(&runs));
            for (index, seat) in plain {
                if let Some(run) = runs.get_mut(index) {
                    run.tokens.extend(seat.flight.pending_draft());
                }
            }
            runtime.gather_beside_verify(None);
        }
        runtime.gate_round(None);
        self.round_checks.set(drafts);
        gather.stop(tenta_device::hot_trace::Point::DriverGather);
        if steps.len() < tenta_schedule::planner::BATCH_LEAST_ROWS {
            return Ok(None);
        }
        if drafts {
            // **A seat that drafts is never stepped by a plain batch**: the batch would fold its
            // token, and its own verify starts from the position before it. Nor is a plain batch
            // formed while a verify pass is still being claimed: it would start a new round over
            // the seats that have not claimed theirs.
            if runtime.prepare_verify_batch(&runs).unwrap_or(0) > 0 {
                return Ok(Some(runs.iter().map(|run| run.slot).collect()));
            }
            // **a round short of records steps plain as one batch** (the review of d62617c82: its seats walked
            // alone, a row a step): the runtime dropped every seat's draft for the round, so no seat's verify starts
            // from the position before its token and the plain batch below is the round
            // **A verify the device takes nothing of, and says nothing about, is a round of every seat's own step**: whoever has
            // a row held takes it. A round of one step went to the seat with the fewest tokens, the newest one every time, and
            // the others stood until it had caught up.
            if !runtime.round_steps_plain() {
                return Ok(Some(steps.iter().map(|step| step.slot).collect()));
            }
            self.round_checks.set(false);
        }
        // **A refused offer is not a refused round.** With a pool of a declared size the batched
        // dispatch can find no block for one stream's next position. This was a `?`, so that
        // refusal left `advance` naming no seat, and the server told every open client and ended
        // the round with their seats still seated — a critic traced it to the server stopping.
        // Nothing was prepared, so each seat's own step runs singly and, if its block cannot be
        // had, refuses for that seat alone.
        //
        // **A refused offer is spaced as a refused step is** (the 3090's trace of 2026-11-20: one batched decode of
        // four seats refused for room was offered again every round, 16 refused words in 0.36 s, since each seat's own
        // doubling wait keeps only that seat out of the next offer): the offer waits [`STEP_BUSY_RETRY_LEAST`] doubled
        // to [`STEP_BUSY_RETRY_MOST`] before it is sent again, the seats stepping singly with their own waits
        // meanwhile, and an offer that prepares rows ends the wait.
        // **The wait stands where the refused offer is a part of this one** (every seat of it is offered again, so
        // this one cannot fit either); an offer a refused seat has left is another offer and is sent at once. A fresh
        // refusal continues the doubling whatever its set (the reviews of d6b376e93 and ce8c968ee: compared as an
        // ordered list the doubling reset every other round; held for any shared seat it was a blind 500 ms backoff).
        // **the planner composes the batch** ([`tenta_schedule::planner::plan_steps`]): every step of the round, or none
        // while a refused offer stands against it
        let now = Instant::now();
        let ready: Vec<tenta_schedule::planner::StepReady<RequestSlotId>> = steps
            .iter()
            .zip(&runs)
            .map(|(step, run)| tenta_schedule::planner::StepReady {
                seat: step.slot,
                token: step.token,
                position: step.position,
                drafts: run.tokens.len() > 1,
            })
            .collect();
        let word = {
            let refused = self.offer_refused.borrow();
            let offer = refused
                .as_ref()
                .map(|refused| tenta_schedule::planner::RefusedOffer {
                    retry_at: refused.retry_at,
                    seats: refused.seats.as_slice(),
                });
            let ready = tenta_schedule::planner::Ready {
                steps: &ready,
                prompts: &[],
                held: &[],
            };
            tenta_schedule::planner::plan_steps(&ready, offer, now)
        };
        let Some(tenta_schedule::planner::Word::Steps { seats: offered }) = word else {
            return Ok(self.offer_within_blocks(runtime, &steps));
        };
        match runtime.prepare_batched_decode(&steps) {
            Ok(prepared) => {
                *self.offer_refused.borrow_mut() = None;
                if prepared > 0 {
                    return Ok(Some(offered));
                }
            }
            Err(refusal) => {
                let last = self.offer_refused.take();
                let for_room = matches!(refusal, ServingRefusal::KvPoolExhausted { .. });
                // **the room is asked for while the refusal says what is short**: where the cache gives it at once nobody is
                // left out of the round. Once a shortfall: a refusal behind another waits for what that one asked for
                let room = for_room && last.is_none() && self.room_for_a_batch(runtime, &steps);
                if room && matches!(runtime.prepare_batched_decode(&steps), Ok(rows) if rows > 0) {
                    return Ok(Some(offered));
                }
                let wait = last.as_ref().map_or(STEP_BUSY_RETRY_LEAST, |last| {
                    (last.wait * 2).min(STEP_BUSY_RETRY_MOST)
                });
                *self.offer_refused.borrow_mut() = Some(OfferRefused {
                    retry_at: now + wait,
                    wait,
                    seats: offered,
                    for_room,
                    left_out: last.map(|last| last.left_out).unwrap_or_default(),
                });
                return Ok(self.offer_within_blocks(runtime, &steps));
            }
        }
        Ok(None)
    }

    /// Whether an offer refused for room left seats out ([`Self::offer_within_blocks`]) that have not stepped since and
    /// are not in `round` either.
    fn leaves_seats_out(&self, round: &[RequestSlotId]) -> bool {
        let refused = self.offer_refused.borrow();
        refused
            .as_ref()
            .is_some_and(|refused| refused.left_out.iter().any(|slot| !round.contains(slot)))
    }

    /// **Asks for the room a batch was just refused for**, as a lone step's refusal does ([`FlowRuntime::room_for_a_busy_step`]),
    /// in the name of its first row that begins a block. Answers whether room may have come.
    fn room_for_a_batch(&self, runtime: &R, steps: &[BatchedStep]) -> bool {
        let block = runtime.pool_block_positions() as u64;
        let begins = steps.iter().find(|step| {
            block != 0 && !tenta_schedule::planner::step_begins_no_block(step.position, block)
        });
        begins.is_some_and(|step| {
            runtime.room_for_a_busy_step(step.slot) == crate::ports::BusyRoom::MayCome
        })
    }

    /// **The rows of a batch refused for room that begin no block step at once, as one batch.** A pool that runs dry is
    /// short of the few blocks the round's rows begin, and most rows begin none: refused whole, every seat of the batch
    /// lost a round and more (Gemma 4 31B on one R9700, 32 seats beside a 12.6K prompt: a wait of 175 ms at the prompt's
    /// end, for 6 blocks). A seat left out is offered again in the next round, where room may have come. Left out twice
    /// it takes its own step in the round, whose refusal swaps it out or ends it ([`Self::wait_after_busy`]).
    ///
    /// **Where no two rows go without a block, the round is every seat's own step**: clients whose prompts are equally long
    /// begin their blocks together. A round of one step gave each of them a gap of its own beside a prompt, so three
    /// waited 630 ms where the gap is 125.
    ///
    /// Answers the seats of the round, or `None` for an offer refused for another reason than room.
    fn offer_within_blocks(
        &self,
        runtime: &R,
        steps: &[BatchedStep],
    ) -> Option<Vec<RequestSlotId>> {
        let mut refused = self.offer_refused.borrow_mut();
        let refused = refused.as_mut().filter(|refused| refused.for_room)?;
        let block = runtime.pool_block_positions() as u64;
        let (within, left): (Vec<_>, Vec<_>) = steps
            .iter()
            .copied()
            .partition(|step| tenta_schedule::planner::step_begins_no_block(step.position, block));
        let left = left.iter().map(|step| step.slot).collect::<Vec<_>>();
        let before = std::mem::replace(&mut refused.left_out, left.clone());
        let batched = !left.is_empty()
            && within.len() >= tenta_schedule::planner::BATCH_LEAST_ROWS
            && matches!(runtime.prepare_batched_decode(&within), Ok(prepared) if prepared > 0);
        if !batched {
            return Some(steps.iter().map(|step| step.slot).collect());
        }
        let again = left.into_iter().filter(|slot| before.contains(slot));
        Some(within.iter().map(|step| step.slot).chain(again).collect())
    }

    /// **One prefill slice, shared by the seats still prefilling**, or `None` when every seated
    /// prompt is written (TF-P02-026, dynamic pool phase 2).
    ///
    /// The slice is the round's prefill budget: [`Self::prefill_slice`] of wall time, spent in the
    /// prompts' own whole chunks. The seat [`Self::prefill_choice`] names takes chunks until its
    /// prompt is written or the budget is spent. **A prompt written with budget left hands the rest
    /// on**: the next seat's chunks run in the same slice when its whole remaining prompt fits what
    /// is left at what the slice's chunks so far cost ([`tenta_schedule::planner::ObservedCost::fits`]), so a burst of short
    /// prompts is written several to a slice and they join the next decode round together, while a
    /// prompt that would only be started is left for the next slice and keeps no finished seat from
    /// its first token. Which chunks run is all a slice chooses: every prompt is still cut at its
    /// own pinned boundaries (the plan's chunk from position zero, or from its reusable prefix), so
    /// what a row computes is a function of its prompt alone — the condition the FP8 cache's
    /// prompt attention needs (`evidence/TF-P02-026/fp8-cache-invariance-20261024/`).
    ///
    /// A chunk that refuses abandons its seat, exactly as a refused decode step does, ends the
    /// slice and answers [`Turn::Failed`]. Otherwise the turn names the last seat written.
    fn prefill_turn(&mut self, runtime: &R) -> ServingResult<Option<Turn>> {
        // **Where the runtime writes several seats' chunks in one call** (TF-P02-100, ADR-0058),
        // the slice packs them; every chunk is still its prompt's own. A seat whose next chunk
        // the flow cannot name takes the lone road, whose own chunk answers for it (the review's
        // M3): a seat is never left seated with its prompt unwritten.
        // A run that stands between two of its segments is the packed road's, though no call names its seat.
        self.settle_held_run();
        if runtime.prefills_rows()
            && (self.held_run_chunks().is_some()
                || !self
                    .packed_call(runtime, None, self.rules.prefill_call_rows, false)
                    .is_empty())
        {
            return self.prefill_turn_packed(runtime);
        }
        let Some(mut chosen) = self.prefill_choice() else {
            self.close_open_slice();
            return Ok(None);
        };
        let mut slice = self.slice_for_turn(slice_now(runtime));
        // a paused slice goes on with the prompt it was writing
        if let Some(carried) = slice.carrying.take()
            && let Some(index) = self.prefill_order().into_iter().find(|index| {
                self.seated
                    .get(*index)
                    .is_some_and(|seat| seat.flight.slot() == carried && seat.room_wait.is_none())
            })
        {
            chosen = index;
        }
        let gap = self.gap_clock(runtime, slice_now(runtime));
        let mut previous: Option<Turn> = None;
        let last = loop {
            let seat = self
                .seated
                .get_mut(chosen)
                .ok_or(ServingRefusal::SchedulerRefused {
                    subject: "a prefill slice",
                    reason: "chose a seat that is not seated".to_owned(),
                })?;
            let request = seat.flight.request();
            let slot = seat.flight.slot();
            slice.written.push(slot);
            let lines = self
                .pass_cost_lines
                .then_some(self.rules.pass_cost.as_ref())
                .flatten();
            let (committed, written, paused) = prefill_for(
                runtime,
                seat,
                &mut self.room_waits,
                (slice.hold, gap),
                &mut slice.price,
                lines,
            );
            // **a seat held before its first chunk hands the slice on** (the review of 71f5e223e, its L1): it wrote nothing,
            // so it is not counted as written (its starvation count stands) and the next prompt takes the slice
            if committed == 0 && written.is_ok() && seat.room_wait.is_some() {
                slice.written.pop();
                // (the slice's own rule for the next prompt: one whose whole remainder fits what is left, the review of
                // e7fe3ec14, its L3)
                let left = slice.hold.left(slice_now(runtime));
                let next = self.prefill_choice().filter(|next| {
                    previous.is_none()
                        || self.seated.get(*next).is_some_and(|seat| {
                            tenta_schedule::planner::prompt_fits(
                                self.rules.pass_cost.as_ref(),
                                &slice.price,
                                prompt_left(seat),
                                left,
                            )
                        })
                });
                match next {
                    Some(next) => {
                        chosen = next;
                        continue;
                    }
                    None => match previous {
                        Some(turn) => break turn,
                        None => {
                            self.count_passed_over_slots(&slice.written);
                            return Ok(None);
                        }
                    },
                }
            }
            previous = Some(Turn::Prefilled { request, slot });
            // a chunk that committed ends the seat's wait, as a step does: **the chunks before a refused one too** (the
            // review of 18293af49: the refusal's return skipped both, so the seat looked stale and its wait kept its
            // old beginning)
            if committed > 0 {
                seat.step_busy = None;
                seat.progressed = Instant::now();
                runtime.note_progress();
            }
            let remaining = match written {
                Ok(remaining) => remaining,
                Err(refusal) => {
                    self.count_passed_over_slots(&slice.written);
                    if self.refused_or_waits(chosen, request, refusal, runtime)? {
                        return Ok(Some(Turn::Failed { request, slot }));
                    }
                    break Turn::Prefilled { request, slot };
                }
            };
            if paused {
                self.pause_slice(slice, Some(slot), slice_now(runtime));
                return Ok(Some(Turn::Prefilled { request, slot }));
            }
            if remaining > 0 {
                break Turn::Prefilled { request, slot };
            }
            let now = slice_now(runtime);
            let left = slice.hold.left(now);
            let next = self.prefill_choice().filter(|next| {
                self.seated.get(*next).is_some_and(|seat| {
                    tenta_schedule::planner::prompt_fits(
                        self.rules.pass_cost.as_ref(),
                        &slice.price,
                        prompt_left(seat),
                        left,
                    )
                })
            });
            match next {
                // the next prompt is handed the slice after a decode round where one is due
                Some(_) if gap.is_some_and(|gap| gap.due(now, slice.price.longest())) => {
                    self.pause_slice(slice, None, now);
                    return Ok(Some(Turn::Prefilled { request, slot }));
                }
                Some(next) => chosen = next,
                None => break Turn::Prefilled { request, slot },
            }
        };
        self.count_passed_over_slots(&slice.written);
        Ok(Some(last))
    }

    /// **The slice this boundary's prompt calls run in**: the slice paused for the decode round just taken, its hold
    /// moved by the pause, or a new slice of [`Self::set_prefill_slice`]'s hold opened at `now`.
    fn slice_for_turn(&mut self, now: Instant) -> PromptSlice {
        let Some(mut slice) = self.open_slice.take() else {
            self.gap_counts.0 = self.gap_counts.0.saturating_add(1);
            return PromptSlice::open(self.prefill_slice, now);
        };
        if let Some(paused_at) = slice.paused_at.take() {
            slice.hold.resume(now.saturating_duration_since(paused_at));
        }
        slice.last = None;
        slice
    }

    /// **The decode gap the slice segment starting at `segment` keeps**: `None`, the slice run whole as before, unless
    /// the backend's rules state a gap ([`BackendRules::decode_gap`]), a decode round's offer has been made, and a seat
    /// waits to decode (its prompt written and its next step pending). **A prompt with no decoder beside it never
    /// pauses for a decode round** (a packed call with none hands the turn back, `after_call`).
    fn gap_clock(&self, runtime: &R, segment: Instant) -> Option<GapClock> {
        // a led burst's prompts run whole: the lead decodes between their calls
        self.rules
            .decode_gap
            .filter(|_| !self.a_led_member_rides(runtime))
            .and_then(|_| self.decoders_gap(segment))
    }

    /// [`Self::gap_clock`] whatever prompt is written beside the decoders.
    fn decoders_gap(&self, segment: Instant) -> Option<GapClock> {
        let gap = self.rules.decode_gap?;
        let offer = self.last_offer?;
        self.a_decoder_waits().then(|| GapClock {
            gap: gap.saturating_sub(self.room_for_rows()),
            offer,
            segment,
            round_cost: self.cost_beside_a_prompt().unwrap_or_default(),
            percent: self.rules.cut_share_percent,
            written: self.gap_written,
            owed: self.gap_owed,
        })
    }

    /// **What the round behind a prompt's segment costs**: a plain one's price where the runtime holds every round plain beside
    /// the prompts being written ([`Self::rounds_are_plain`]), else that of the rounds before. A segment is a share of the
    /// round that comes. Sized by the checks before it, it ran twice its share: on one GB10 NemoChonk Nano's clients waited
    /// 175 to 193 ms behind checks of 120 to 160, where a segment and a plain round are 120 (2026-12-27).
    /// Where no plain round was seen yet there is no share, and a segment gets what the gap leaves.
    fn cost_beside_a_prompt(&self) -> Option<std::time::Duration> {
        if self.rounds_are_plain() {
            self.plain_cost
        } else {
            self.round_cost
        }
    }

    /// **How much sooner than a plain round one ended that took under half as long**; `None` for a round that checked drafts
    /// and before a plain one was seen.
    fn sooner_than_a_plain_round(&self, round: std::time::Duration) -> Option<std::time::Duration> {
        let cost = self.plain_cost.filter(|_| !self.round_checks.get())?;
        (round < cost / 2).then(|| cost.saturating_sub(round))
    }

    /// **Whether a round that was over when it was asked for, and `ended` now, says that rounds no longer cost `price`**: the
    /// one before it was over as well. Not where that one ended about a round ago and no prompt's call ran since: the device
    /// had the time that a round takes, and the driver came late to both. Four RTX 3090s with 29 writers of NemoChonk Nano,
    /// whose rounds are queued ahead: the driver seated prompts for 27 ms between two rounds of 30, and the prompts behind
    /// them had 73 ms where 51 were left, so the writers waited 129 to 133 (TF-P02-142). Two such rounds with a prompt's call
    /// between them are still taken for a price that fell, and so are any two where the backend has no row for this
    /// ([`BackendRules::late_rounds_keep_price`]).
    fn price_fell(&self, ended: Option<Instant>, price: std::time::Duration) -> bool {
        let Some(before) = self.round_was_over else {
            return false;
        };
        let since = ended.map(|ended| ended.saturating_duration_since(before));
        !self.rules.late_rounds_keep_price
            || self.a_prompt_ran
            || since.is_none_or(|since| since < price * 3 / 4)
    }

    /// **Whether no round checks drafts now, for a prompt is being written**: its passes are cut for the decoders
    /// ([`Self::a_cut_prompt_is_written`]), or each token of a draft costs the drafter a pass
    /// ([`FlowRuntime::note_first_texts`]).
    fn rounds_are_plain(&self) -> bool {
        self.a_cut_prompt_is_written()
            || self.rules.draft_pass_a_token && self.seated.iter().any(Seat::awaits_first_text)
    }

    /// How long ago the last round was offered, the time of its own included.
    fn since_offer(&self, runtime: &R) -> std::time::Duration {
        self.last_offer.map_or(std::time::Duration::ZERO, |offer| {
            slice_now(runtime).saturating_duration_since(offer)
        })
    }

    /// **What the decode gap leaves beside a round** ([`FlowRuntime::note_gap_left`]): `None` with nobody waiting to decode.
    fn gap_left(&self) -> Option<std::time::Duration> {
        let gap = self.rules.decode_gap.filter(|_| self.a_decoder_waits())?;
        Some(gap.saturating_sub(self.round_cost.unwrap_or_default()))
    }

    /// **The seats that wait to decode**: their prompts written and their next steps pending.
    fn decoders(&self) -> impl Iterator<Item = &Seat<R>> {
        self.seated
            .iter()
            .filter(|seat| seat.ready() && seat.flight.pending_decode().is_some())
    }

    /// Whether anyone waits to decode: a seat whose prompt is written and whose next step is pending.
    #[must_use]
    pub fn a_decoder_waits(&self) -> bool {
        self.decoders().next().is_some()
    }

    /// **What the next round's new rows cost**, which the prompts before it leave it where the backend asks for that
    /// ([`BackendRules::leaves_room_for_rows`]).
    fn room_for_rows(&self) -> std::time::Duration {
        if !self.rules.leaves_room_for_rows {
            return std::time::Duration::ZERO;
        }
        self.row_prices
            .growth(self.round_rows[1], self.decoders().count())
    }

    /// How long the clients that read have waited since the last round's texts went out, where the backend's rounds behind a
    /// prompt are led by its first texts ([`BackendRules::first_texts_lead`]).
    fn texts_waited(&self, now: Instant) -> std::time::Duration {
        let told = self.rules.first_texts_lead && self.a_decoder_waits();
        let last = self.last_texts.filter(|_| told);
        last.map_or(std::time::Duration::ZERO, |last| {
            now.saturating_duration_since(last)
        })
    }

    /// **Whether the first tokens of prompts just written go out before the round beside them is gathered.** They ask the device for
    /// nothing. Claimed inside that round, their seats' own steps missed it and ran one round later: two plain rounds stood
    /// behind every prompt where one does (NemoChonk Nano on two R9700s, 17 and 22 ms at 16 clients, TF-P02-142). Not where the
    /// round of all of them would then end past the decode gap, nor on a device that takes one step at a time.
    fn firsts_go_first(&self, now: Instant) -> bool {
        let firsts = self.seated.iter().filter(|seat| seat.awaits_first_token());
        let (firsts, decoders) = (firsts.count(), self.decoders().count());
        let rows = firsts + decoders;
        // (a plain one: whether checks fit too is the gate's to say)
        let plain = self.plain_prices.of(rows);
        let round = plain.or_else(|| self.row_prices.of(rows));
        let round = round.or(self.round_cost).unwrap_or_default();
        self.rules.first_texts_lead
            && self.rounds_batch
            && firsts > 0
            && decoders > 0
            && self
                .rules
                .decode_gap
                .is_none_or(|gap| self.texts_waited(now) + round <= gap)
    }

    /// **The one client that decodes, where others get their first tokens and the round of all of them would end past the
    /// gap.** No batch carries a step alone, so its step waits for that round, which takes longer for every new row: 38 to 40
    /// ms where its own takes 28 on one GB10 (TF-P02-142). It then steps ahead, and the round of all follows in the same gap,
    /// before a prompt's next call. Where that round ends in time nobody steps ahead, and the new clients read their second
    /// token that much sooner.
    fn steps_before_first_tokens(&self) -> Option<RequestSlotId> {
        let mut decoders = self.decoders();
        let alone = decoders.next().filter(|_| decoders.next().is_none())?;
        let firsts = self.seated.iter().filter(|seat| seat.awaits_first_token());
        let firsts = firsts.count();
        let since = self
            .last_offer?
            .saturating_duration_since(self.offer_before?);
        let longer = self.row_prices.growth(self.round_rows[1], 1 + firsts);
        let late = firsts > 0 && since + longer > self.rules.decode_gap?;
        late.then(|| alone.flight.slot())
    }

    /// **A turn of the open round took `took`** (its offer, its claim's step), the runtime's device passes standing at
    /// `passes` after it: once the round's last seat has claimed, the round's own time is taken into
    /// [`Self::round_cost`], decayed by a quarter a round, **unless the round was walked seat by seat**
    /// ([`round_was_walked`]): such a round costs what its seats' passes cost one after another, the price of no round
    /// a prompt slice should wait for (the Gemma 4 31B pair at 32 clients, 2026-12-08: walked rounds of 300 to 550 ms
    /// let every slice run its whole hold, and a token waited 1.2 s).
    fn note_round_turn(&mut self, took: std::time::Duration, passes: u64) {
        let Some(spent) = self.round_spent.as_mut() else {
            return;
        };
        *spent = spent.saturating_add(took);
        if self.round_waiting.is_empty() {
            let round = *spent;
            self.round_spent = None;
            if self.packed_call_lines {
                eprintln!(
                    "tenta decode_round end_unix_ms={} took_us={} passes={} rows={}",
                    unix_ms(),
                    round.as_micros(),
                    passes.wrapping_sub(self.round_passes),
                    self.round_rows[0],
                );
            }
            // **a round that ran no device pass stepped no decoder** (the first tokens of prompts just written, read
            // off their prompt rows: the served burst of 2026-12-11, where such a round restarted the gap and the
            // lead client waited a whole tail segment and a fresh call's first segment): the gap goes on from the
            // offer before it, or from its own where no round came before (a runtime that counts no passes, zero, says
            // nothing of it), what prompts ran of it stands,
            // and its time is no round's price: next to nothing, it took a quarter off the price and off the prompts' share
            if self.firsts_lead || (passes > 0 && passes == self.round_passes) {
                self.last_offer = self.offer_before.or(self.last_offer);
                return;
            }
            self.rounds_stepped += 1;
            self.round_rows[1] = self.round_rows[0];
            // the new clients' round is of the same gap, where one of them reads on
            if std::mem::take(&mut self.round_leads) && self.decoders().count() > 1 {
                self.row_prices.told(self.round_rows[0], round);
                self.last_offer = self.offer_before;
                return;
            }
            // **A client counts from text to text, the gap from offer to offer.** The text of a round that was over when it was
            // asked for comes with the offer, so the gap to the next text began a round sooner, and the round's time is no price
            // (32 writers of Gemma 4 31B beside a 12.6K prompt on one R9700: 2 ms of a round of 48 left the prompts the whole
            // gap, and the next text came 171 ms behind it, TF-P02-142). Two such rounds in a row are a price that fell
            // ([`Self::price_fell`]).
            // **Nor is a plain round half as long as they are**: the seats whose step had run on were answered with the offer, and
            // the pass was that of one that had just joined. NemoChonk Nano on one GB10: 25 ms of a round of 59 left the prompt
            // 99, and the other fourteen waited 150 (2026-12-27).
            let over = { self.row_prices.over_before(self.round_rows[0], round) }
                .or_else(|| self.sooner_than_a_plain_round(round));
            let ended = self.last_offer.and_then(|offer| offer.checked_add(round));
            let over = over.filter(|sooner| !self.price_fell(ended, *sooner + round));
            self.round_was_over = ended.filter(|_| over.is_some());
            self.a_prompt_ran = false;
            if let Some(sooner) = over {
                self.last_offer = self.last_offer.and_then(|offer| offer.checked_sub(sooner));
            }
            let share =
                self.rules
                    .decode_gap
                    .zip(self.cost_beside_a_prompt())
                    .map(|(gap, cost)| tenta_schedule::planner::GapShare {
                        gap,
                        round_cost: cost,
                        percent: self.rules.cut_share_percent,
                        written: self.gap_written,
                        owed: self.gap_owed,
                    });
            self.gap_owed = share.map_or(std::time::Duration::ZERO, |share| share.owes());
            self.gap_written = std::time::Duration::ZERO;
            if over.is_some() || round_was_walked(passes.wrapping_sub(self.round_passes)) {
                return;
            }
            let told = |cost: Option<std::time::Duration>| {
                cost.map_or(round, |cost| (cost.saturating_mul(3) + round) / 4)
            };
            self.round_cost = Some(told(self.round_cost));
            if !self.round_checks.get() {
                self.plain_cost = Some(told(self.plain_cost));
                self.plain_prices.told(self.round_rows[0], round);
            }
            self.row_prices.told(self.round_rows[0], round);
        }
    }

    /// **Pauses `slice` for a decode round at `now`**, to go on with `carrying`'s prompt at the next boundary.
    fn pause_slice(
        &mut self,
        mut slice: PromptSlice,
        carrying: Option<RequestSlotId>,
        now: Instant,
    ) {
        slice.carrying = carrying;
        slice.paused_at = Some(now);
        // a packed slice that hands the turn back with no decoder waiting (so requests that arrived meanwhile are seated
        // into its next call) is no pause for a decode round
        if self.a_decoder_waits() {
            self.gap_counts.1 = self.gap_counts.1.saturating_add(1);
        }
        self.open_slice = Some(slice);
    }

    /// **Closes a paused slice no prompt is left to go on with**: its passed-over seats are counted, as at any slice's
    /// end.
    fn close_open_slice(&mut self) {
        if let Some(slice) = self.open_slice.take() {
            self.count_passed_over_slots(&slice.written);
        }
    }

    /// **One prefill slice whose calls each carry the next chunks of several seats** (TF-P02-100,
    /// ADR-0058), or `None` when every seated prompt is written.
    ///
    /// The same slice as [`Self::prefill_turn`] — its budget, its order (the fewest prompt tokens
    /// left first, behind [`PREFILL_STARVATION_SLICES`]'s guard), its rule that a seat written with
    /// budget left hands the slice on only to a prompt whose whole remainder fits what is left —
    /// with one difference: each call is **one packed pass** ([`Self::packed_call`]). The seat the
    /// order names first takes its next chunk, and the seats after it in that order whose next
    /// chunks fit beside it in one pass of the prompt's own chunk width
    /// ([`tenta_schedule::planner::packed_width`]) ride in the same call. A full chunk fills its
    /// pass alone, so a long prompt is written exactly as before; what packs is the chunks
    /// narrower than a pass — a prompt's last chunk and a short prompt's only one — which a pass
    /// costs almost as much as a full one (`evidence/TF-P02-100/`).
    ///
    /// Every chunk is cut where its prompt cuts it (the call takes each seat's own next pinned
    /// chunk, never part of one), so what a row computes stays a function of its prompt alone.
    /// The call is advisory: each seat then takes its chunk through its flow as always, from the
    /// call's result, or on its own when the call was refused.
    fn prefill_turn_packed(&mut self, runtime: &R) -> ServingResult<Option<Turn>> {
        if self.prefill_choice().is_none() {
            self.close_open_slice();
            return Ok(None);
        }
        let now = slice_now(runtime);
        let gap = self.gap_clock(runtime, now);
        // **a decode round first where the gap is spent** (ABI 82, the served burst of 2026-12-11): on a backend that
        // cuts packed calls, a call the gap leaves no more than the floor would hold the decoders a whole first segment
        // past it (a held call's last segment, then a round of first tokens alone, ran no decoder: the lead client
        // waited both); the slice stays open and goes on after the round
        if self.rules.packed_cut.is_some()
            && !self.gap_yielded
            && gap.is_some_and(|gap| gap.yields_a_round(now, self.cut_start_overrun))
        {
            self.gap_yielded = true;
            return Ok(None);
        }
        let mut slice = self.slice_for_turn(now);
        let carrying = slice.carrying.take();
        let (turn, paused) = self.run_packed_slice(runtime, &mut slice, carrying, gap)?;
        if let Some(carrying) = paused {
            self.pause_slice(slice, carrying, slice_now(runtime));
        }
        Ok(turn)
    }

    /// **The calls of a packed slice from `carrying` on** ([`Self::prefill_turn_packed`]'s loop):
    /// each call is one packed pass ([`Self::packed_call`]), taken by its seats, until the slice's
    /// budget is spent, the next prompt would only be started, or a decode round is due under `gap`
    /// ([`Self::after_call`]). Answers the turn and, for a slice that pauses, the seat it goes on with
    /// (`Some`); the caller keeps a paused slice.
    #[allow(clippy::type_complexity)]
    fn run_packed_slice(
        &mut self,
        runtime: &R,
        slice: &mut PromptSlice,
        mut carrying: Option<RequestSlotId>,
        gap: Option<GapClock>,
    ) -> ServingResult<(Option<Turn>, Option<Option<RequestSlotId>>)> {
        loop {
            // **the card's room of the call's seats, once the call is chosen** (the idle-before-live order, road B, the
            // review of 686098155, its M2): a seat now held leaves the call, which is chosen again without it (each pass
            // holds one more seat, so this ends); a want said a chunk early ends the slice after this call
            let mut end_after = false;
            // **while decoders wait, a packed call carries what the cut budget writes, or one chunk of every waiting seat
            // where the backend cuts it** (the planner's `packed_rows_while_decoders_wait`, ABI 82): a call run whole holds
            // them no longer than a cut pass, and a cut call is cut
            let rows = gap.map_or(self.rules.prefill_call_rows, |gap| {
                tenta_schedule::planner::packed_rows_while_decoders_wait(
                    &self.rules,
                    &slice.price,
                    (gap.gap, gap.round_cost),
                    self.last_run_call,
                )
            });
            self.lapse_a_cut_without_room(runtime);
            // **a held cut goes on alone** (ABI 80; a packed call's whole, ABI 82): its call, exactly, while it can be
            let mut call = self
                .held_call()
                .unwrap_or_else(|| self.packed_call_beside(runtime, carrying, rows, gap.is_some()));
            for round in 0..=2 * self.seated.len() {
                // the holds while the call is chosen; the wants and the slice's end on the call that stands
                let say = round % 2 == 1;
                let (held, end) = self.rooms_of_the_call(runtime, &call, say);
                if !held && say {
                    end_after = end;
                    break;
                }
                if !held {
                    continue;
                }
                if carrying.is_some_and(|slot| {
                    self.seated
                        .iter()
                        .any(|seat| seat.flight.slot() == slot && seat.room_wait.is_some())
                }) {
                    carrying = None;
                }
                call = self.held_call().unwrap_or_else(|| {
                    self.packed_call_beside(runtime, carrying, rows, gap.is_some())
                });
            }
            // **a segment of the run that stands** (ABI 93): where no other prompt that comes before it has a call to make,
            // or one went ahead of it
            if (call.is_empty() || self.a_run_is_owed() || self.a_run_comes_before(&call))
                && self.held_call().is_none()
                && let Some(run) = self.held_run_chunks()
            {
                match self.offer_run(runtime, slice, &run, &[], gap)? {
                    // the run starts anew, or its first chunk runs on the packed road
                    RunStep::Nothing => continue,
                    RunStep::Stopped(turn) => return Ok((slice.last.or(turn), Some(None))),
                    RunStep::Taken(step) => match step {
                        SliceStep::Failed(turn) => return Ok((Some(turn), None)),
                        SliceStep::Stop => break,
                        SliceStep::Carry(next) => carrying = next,
                        SliceStep::Pause(next) => return Ok((slice.last, Some(next))),
                    },
                }
                continue;
            }
            if call.is_empty() {
                break;
            }
            // **a call that carries a seat of the led burst runs whole** ([`Self::led_burst`], the review of ead4ee887, its
            // M2): the slice's gap was read for its first call, so a later call of the burst's seats is chosen again
            // without it; a call of later arrivals only keeps the gap, and a held cut goes on as it is
            let gap = match gap {
                Some(_)
                    if self.held_call().as_ref() != Some(&call)
                        && self.carries_a_led_member(&call) =>
                {
                    call = self.packed_call(runtime, carrying, self.rules.prefill_call_rows, false);
                    None
                }
                gap => gap,
            };
            if call.is_empty() {
                break;
            }
            // the call goes, so the next one may give its boundary to a round again
            self.gap_yielded = false;
            // **a held cut goes on alone** (ABI 80, ABI 82): the call is the held call, never a run's first nor beside
            // another chunk
            let held = self.held_cut.is_some() && self.held_call().as_ref() == Some(&call);
            // **a call that leads a burst** ([`Self::leads_the_burst`], read before its chunks are taken): the burst's
            // other seats are remembered, and the head's first token ends the slice
            slice.leading = !held
                && matches!(call.as_slice(), [(slot, _)] if self.leads_the_burst(&[*slot]).is_some());
            if slice.leading
                && let Some(head) = call.first().and_then(|(slot, _)| {
                    self.seated.iter().find(|seat| seat.flight.slot() == *slot)
                })
                && self.burst_leader != Some(head.flight.request())
            {
                // a lead begins: the burst is the seats seated beside it now
                let leader = head.flight.request();
                self.burst_leader = Some(leader);
                self.led_burst = self
                    .seated
                    .iter()
                    .map(|seat| seat.flight.request())
                    .filter(|request| *request != leader)
                    .collect();
            }
            // **One seat's next chunks as one word where the planner runs them so** (ABI 72, group 48): the call's
            // head alone, nothing else live; each chunk is still taken through its flow below, one commit a chunk.
            let (run, after) = if held {
                (Vec::new(), Vec::new())
            } else {
                self.chunk_run_of(runtime, &call, slice)
            };
            if run.len() > 1 {
                match self.offer_run(runtime, slice, &run, &after, gap)? {
                    // A refused run is not a refused slice: the head's chunk then runs on the packed road below.
                    RunStep::Nothing => {}
                    RunStep::Stopped(turn) => return Ok((slice.last.or(turn), Some(None))),
                    RunStep::Taken(step) => {
                        match step {
                            SliceStep::Failed(turn) => return Ok((Some(turn), None)),
                            SliceStep::Stop => break,
                            SliceStep::Carry(_) | SliceStep::Pause(_) if end_after => break,
                            SliceStep::Carry(next) => carrying = next,
                            SliceStep::Pause(next) => return Ok((slice.last, Some(next))),
                        }
                        continue;
                    }
                }
            }
            // The call's price includes the offer: the device runs the chunks there, and each
            // seat below only takes its held result (the review's M1).
            let call_started = slice_now(runtime);
            let offered = tenta_device::hot_trace::Span::start();
            let chunks: Vec<crate::execute::PrefillChunk> =
                call.iter().map(|(_, chunk)| chunk.clone()).collect();
            // **A pass cut by its layers while decoders wait** (ABI 80, ADR-0013 amendment of 2026-12-10): a long
            // prompt's call ([`tenta_schedule::planner::prompt_is_cut`]) is offered a budget of the last round's cost;
            // a pass the backend stopped at a layer's end committed nothing, so the slice pauses for the decode round and
            // offers the same call again after it, which goes on with the pass. A pass run whole is held as the batched
            // road holds it.
            let head_prompt = call
                .first()
                .and_then(|(slot, _)| self.prompt_tokens_of(*slot));
            // on a backend that cuts packed calls (ABI 82) a call is offered what the gap leaves whatever its prompts'
            // lengths: one of several seats' chunks was packed past what the round's share writes on that promise, and a
            // short prompt's lone chunk (a burst's tail) is cut only where it would overrun the gap; a long prompt's lone
            // chunk keeps ABI 80's share of the round
            let packed_cut = self.rules.packed_cut.is_some()
                && (call.len() > 1
                    || !head_prompt.is_some_and(|tokens| {
                        tenta_schedule::planner::prompt_is_cut(&self.rules, tokens)
                    }));
            let budget = match gap.filter(|_| {
                packed_cut
                    || head_prompt.is_some_and(|tokens| {
                        tenta_schedule::planner::prompt_is_cut(&self.rules, tokens)
                    })
            }) {
                // a packed call is offered what the gap leaves; a long prompt's lone chunk a share of the round
                Some(gap) if packed_cut => {
                    let start = if held {
                        std::time::Duration::ZERO
                    } else {
                        self.cut_start_overrun
                    };
                    Some(
                        gap.after(self.gap_written)
                            .prompt_budget(call_started, start),
                    )
                }
                Some(gap) => Some(tenta_schedule::planner::cut_budget(gap.gap, gap.round_cost)),
                // the held cut's chunk with no decoder waiting: the pass goes on from its cut to its end
                None if held => Some(tenta_schedule::planner::HELD_CUT_BUDGET_MS),
                None => None,
            };
            let cut = match budget {
                Some(budget) => runtime.prepare_cut_prefill(&chunks, budget),
                // A refused offer is not a refused slice: each seat below runs its own chunk.
                None => runtime
                    .prepare_batched_prefill(&chunks)
                    .map(crate::execute::PrefillCut::Held),
            };
            let took = slice_now(runtime).saturating_duration_since(call_started);
            if packed_cut && gap.is_some() {
                self.gap_written = self.gap_written.saturating_add(took);
            }
            // a first segment's overrun is the pass's start: the backend sized its layers to the budget offered, so
            // what it ran past that is what the next fresh call's budget leaves room for
            if packed_cut
                && !held
                && gap.is_some()
                && let (Some(budget), Ok(crate::execute::PrefillCut::Cut)) = (budget, &cut)
            {
                self.cut_start_overrun =
                    took.saturating_sub(std::time::Duration::from_millis(u64::from(budget)));
            }
            if self.packed_call_lines {
                eprintln!(
                    "tenta packed_call end_unix_ms={} took_us={} chunks={} rows={} most_rows={rows} seats={} beside={} \
                     budget_ms={} held={} answer={}",
                    unix_ms(),
                    took.as_micros(),
                    chunks.len(),
                    chunks.iter().map(|chunk| chunk.tokens.len()).sum::<usize>(),
                    call_seats(&chunks),
                    gap.is_some(),
                    budget.map_or_else(|| "none".to_owned(), |budget| budget.to_string()),
                    held,
                    match &cut {
                        Ok(crate::execute::PrefillCut::Cut) => "cut",
                        Ok(crate::execute::PrefillCut::Held(_)) => "whole",
                        Err(_) => "refused",
                    },
                );
            }
            let spent = if held {
                self.held_cut_spent.saturating_add(took)
            } else {
                took
            };
            self.held_cut_spent = spent;
            if matches!(&cut, Ok(crate::execute::PrefillCut::Held(ran)) if *ran >= chunks.len()) {
                self.note_run_call(&chunks, spent);
            }
            self.held_cut = match &cut {
                Ok(crate::execute::PrefillCut::Cut) => call
                    .iter()
                    .map(|(slot, chunk)| self.request_of(*slot).map(|own| (own, chunk.clone())))
                    .collect(),
                _ => None,
            };
            offered.stop(tenta_device::hot_trace::Point::DriverPrefillOffer);
            if matches!(cut, Ok(crate::execute::PrefillCut::Cut)) {
                self.open_prefill_spans(&call, call_started);
                self.gap_counts.2 = self.gap_counts.2.saturating_add(1);
                // a segment went ahead of the run that stands as a whole call does: the call goes on first while it is held,
                // and one whose client leaves gives the run its turn, not the next prompt
                self.a_prompt_went_ahead();
                let head = call.first().map(|(slot, _)| *slot);
                let turn = slice.last.or_else(|| {
                    self.seated
                        .iter()
                        .find(|seat| Some(seat.flight.slot()) == head)
                        .map(|seat| Turn::Prefilled {
                            request: seat.flight.request(),
                            slot: seat.flight.slot(),
                        })
                });
                return Ok((turn, Some(head)));
            }
            // The call ran the chunks: each seat's prefill span opens where the call began, not at
            // the take below (a take of a held chunk costs microseconds).
            self.open_prefill_spans(&call, call_started);
            // **a call of runs that prepared nothing runs its chunks one by one, and beside decoders each asks the gap**: a
            // refused call of sixteen chunks of 1,024 rows held every decoder for all of them
            let prepared =
                matches!(&cut, Ok(crate::execute::PrefillCut::Held(chunks)) if *chunks > 0);
            let alone = gap.filter(|_| self.rules.packed_runs.is_some() && !prepared);
            let mut claimed = self.claim_call(runtime, &call, &mut slice.written, alone)?;
            claimed.segment = held;
            self.a_prompt_went_ahead();
            match self.after_call(
                slice,
                call.get(..claimed.taken).unwrap_or(&call),
                claimed,
                (call_started, slice_now(runtime)),
                gap,
            ) {
                SliceStep::Failed(turn) => return Ok((Some(turn), None)),
                SliceStep::Stop => break,
                SliceStep::Carry(_) | SliceStep::Pause(_) if end_after => break,
                SliceStep::Carry(next) => carrying = next,
                SliceStep::Pause(next) => return Ok((slice.last, Some(next))),
            }
        }
        self.count_passed_over_slots(&slice.written);
        Ok((slice.last, None))
    }

    /// **Offers one seat's consecutive chunks as one word** (ABI 72, group 48) and has its flow take what ran, one commit a
    /// chunk. On a backend that stops a run ([`BackendRules::run_segment`], ABI 93) the run gets one segment: what the gap
    /// leaves beside decoders, that long with none waiting. A run that stopped stands ([`Self::held_run`]).
    fn offer_run(
        &mut self,
        runtime: &R,
        slice: &mut PromptSlice,
        run: &[(RequestSlotId, crate::execute::PrefillChunk)],
        after: &[crate::execute::PrefillChunk],
        gap: Option<GapClock>,
    ) -> ServingResult<RunStep> {
        let Some((slot, first)) = run
            .first()
            .map(|(slot, chunk)| (*slot, chunk.first_position))
        else {
            return Ok(RunStep::Nothing);
        };
        let held = self.held_run.take().filter(|held| {
            held.slot == slot
                && held.chunks.iter().eq(run.iter().map(|(_, chunk)| chunk))
                && self.request_of(slot) == Some(held.request)
        });
        let stood = held.is_some();
        let call_started = slice_now(runtime);
        let offered = tenta_device::hot_trace::Span::start();
        let chunks: Vec<crate::execute::PrefillChunk> =
            run.iter().map(|(_, chunk)| chunk.clone()).collect();
        let budget = self.rules.run_segment.map(|segment| {
            gap.map_or_else(
                || u16::try_from(segment.as_millis()).unwrap_or(u16::MAX),
                |gap| {
                    let start = if stood {
                        std::time::Duration::ZERO
                    } else {
                        self.cut_start_overrun
                    };
                    gap.after(self.gap_written)
                        .prompt_budget(call_started, start)
                },
            )
        });
        let ran = match budget {
            Some(budget) => runtime.prepare_cut_chunk_run(&chunks, after, budget),
            None => runtime
                .prepare_chunk_run(&chunks, after)
                .map(crate::execute::PrefillCut::Held),
        }
        // A refused run is not a refused slice: its first chunk then runs on the packed road.
        .unwrap_or(crate::execute::PrefillCut::Held(0));
        offered.stop(tenta_device::hot_trace::Point::DriverPrefillOffer);
        let took = slice_now(runtime).saturating_duration_since(call_started);
        let spent = held.map_or(took, |held| held.spent.saturating_add(took));
        let rows = chunks.iter().map(|chunk| chunk.tokens.len()).sum::<usize>();
        if budget.is_some() && gap.is_some() {
            self.gap_written = self.gap_written.saturating_add(took);
        }
        if self.packed_call_lines {
            eprintln!(
                "tenta prompt_run end_unix_ms={} took_us={} chunks={} ran={} rows={} seats={}",
                unix_ms(),
                took.as_micros(),
                chunks.len(),
                match ran {
                    crate::execute::PrefillCut::Held(ran) => ran.to_string(),
                    crate::execute::PrefillCut::Cut => "cut".to_owned(),
                },
                rows,
                call_seats(&chunks),
            );
        }
        let ran = match ran {
            crate::execute::PrefillCut::Held(ran) => ran,
            crate::execute::PrefillCut::Cut => {
                self.open_prefill_spans(run, call_started);
                self.gap_counts.2 = self.gap_counts.2.saturating_add(1);
                let request = self.request_of(slot);
                // a segment is a slice of its prompt: prompts that go ahead between two segments pass nobody over
                let mut seats = self.seated.iter_mut();
                if let Some(seat) = seats.find(|seat| seat.flight.slot() == slot) {
                    seat.prefill_passed_over = 0;
                }
                self.held_run = request.map(|request| HeldRun {
                    slot,
                    request,
                    first,
                    chunks,
                    spent,
                    owed: false,
                });
                return Ok(RunStep::Stopped(
                    request.map(|request| Turn::Prefilled { request, slot }),
                ));
            }
        };
        // never more than the run: an executor's count past it holds nothing more to take
        let Some(taken) = run
            .get(..ran.min(run.len()))
            .filter(|taken| !taken.is_empty())
        else {
            return Ok(RunStep::Nothing);
        };
        if taken.len() == chunks.len() {
            self.note_run_call(&chunks, spent);
        }
        self.open_prefill_spans(taken, call_started);
        let mut claimed = self.claim_call(runtime, taken, &mut slice.written, None)?;
        claimed.segment = stood;
        let step = self.after_call(
            slice,
            taken,
            claimed,
            (call_started, slice_now(runtime)),
            gap,
        );
        Ok(RunStep::Taken(step))
    }

    /// **A held cut whose run the card no longer holds lapses** ([`Self::held_cut`]): the room was asked when the call was
    /// packed, and another seat may have taken it between two segments. The call is packed afresh, its runs as long as the
    /// card holds them; a lone chunk stands, and meets the backend's spill as it always did.
    fn lapse_a_cut_without_room(&mut self, runtime: &R) {
        let short = self.held_cut.as_ref().is_some_and(|held| {
            held.chunk_by(|(_, one), (_, other)| one.slot == other.slot)
                .filter(|run| run.len() > 1)
                .filter_map(<[_]>::last)
                .any(|(_, last)| !runtime.chunk_run_room(last.slot, end_of(last)))
        });
        if short {
            self.held_cut = None;
        }
    }

    /// **The held cut's call, re-issued exactly** (ABI 80, ABI 82; [`Self::held_cut`]): the chunks as they were offered,
    /// where every seat still holds the request it held and stands at its first chunk, seated, not swapped, not waiting on
    /// a refused chunk and not held for the card's room. **They are cut anew only where somebody waits**: a prompt that
    /// arrived between two segments may like a snapshot inside a run, which would end there and lose what the pass has done,
    /// so the point is written past and not published; a request that was told to wait for the point gets it
    /// ([`Self::cut_for_a_waiting_request`]). `None` where no cut is held or any of its chunks can no longer be re-issued: the
    /// record lapses, and the call's other seats are packed afresh (the backend runs them from their first layer).
    fn held_call(&self) -> Option<Vec<(RequestSlotId, crate::execute::PrefillChunk)>> {
        let held = self.held_cut.as_ref()?;
        let stands = |(request, first): &(RequestId, crate::execute::PrefillChunk)| {
            self.seated.iter().any(|seat| {
                seat.flight.slot() == first.slot
                    && seat.flight.request() == *request
                    && seat.swapped_at.is_none()
                    && seat.room_wait.is_none()
                    && !seat.waits_busy()
                    && seat.flight.pending_prefill().is_some_and(|next| {
                        next.first_position == first.first_position
                            && next.tokens.len() == first.tokens.len()
                    })
            })
        };
        let every = held
            .chunk_by(|(_, one), (_, other)| one.slot == other.slot)
            .all(|run| {
                let mut chunks = run.iter().map(|(_, chunk)| chunk);
                run.first().is_some_and(stands)
                    && !self.cut_for_a_waiting_request(&mut chunks, self.held_cut_spent)
            });
        every.then(|| {
            held.iter()
                .map(|(_, chunk)| (chunk.slot, chunk.clone()))
                .collect()
        })
    }

    /// **Whether `run` ends at a point inside it, though the device has worked on its call for `spent`**: a request was told
    /// to wait for the handle published there, and gains more than is lost ([`tenta_schedule::planner::cutting_anew_pays`]).
    /// Otherwise the run is written past the point and the request is asked again
    /// ([`crate::prefix_cache::SharedPrefixes::publication_passed`]). A point ends a run once: the run then stops there.
    fn cut_for_a_waiting_request(
        &self,
        run: &mut dyn Iterator<Item = &crate::execute::PrefillChunk>,
        spent: std::time::Duration,
    ) -> bool {
        let Some(first) = run.next() else {
            return false;
        };
        let through = run.last().map_or_else(|| end_of(first), end_of) as u64;
        let mut seats = self.seated.iter();
        let gain = seats
            .find(|seat| seat.flight.slot() == first.slot)
            .map_or(0, |seat| {
                seat.flight.waited_for_inside(first.first_position, through)
            });
        let last = self.last_run_call;
        let anew = tenta_schedule::planner::cutting_anew_pays(spent, gain, last);
        if gain > 0 && self.packed_call_lines {
            let (rows, took) = last.unwrap_or_default();
            eprintln!(
                "tenta point_waited_for end_unix_ms={} slot={} gain={gain} spent_us={} last_rows={rows} last_us={} \
                 cut_anew={anew}",
                unix_ms(),
                first.slot.get(),
                spent.as_micros(),
                took.as_micros(),
            );
        }
        anew
    }

    /// **A call that carried a run of chunks, or a whole one, ended**: its rows and all its time, for
    /// [`Self::cut_for_a_waiting_request`] and for the rows of the next call beside decoders. A call kept to one chunk tells
    /// its speed too, or one slow call would keep all the next ones as short. The last few tokens of a prompt tell none.
    fn note_run_call(
        &mut self,
        chunks: &[crate::execute::PrefillChunk],
        took: std::time::Duration,
    ) {
        let run = || {
            let mut pairs = chunks.iter().zip(chunks.iter().skip(1));
            pairs.any(|(one, other)| one.slot == other.slot)
        };
        let whole = chunks.iter().any(|chunk| {
            let mut seats = self.seated.iter().map(|seat| &seat.flight);
            let own = seats.find(|flight| flight.slot() == chunk.slot);
            own.is_some_and(|flight| chunk.tokens.len() >= flight.prefill_chunk_tokens())
        });
        if whole || run() {
            let rows = chunks.iter().map(|chunk| chunk.tokens.len()).sum();
            self.last_run_call = Some((rows, took));
        }
    }

    /// **The prompt tokens of the request seated on `slot`**, `None` where none is.
    fn prompt_tokens_of(&self, slot: RequestSlotId) -> Option<usize> {
        self.seated
            .iter()
            .find(|seat| seat.flight.slot() == slot)
            .map(|seat| seat.prompt.len())
    }

    /// **The request seated on `slot`**, `None` where none is: a held cut names its request too, so a slot a later
    /// request took is never taken for it.
    fn request_of(&self, slot: RequestSlotId) -> Option<RequestId> {
        self.seated
            .iter()
            .find(|seat| seat.flight.slot() == slot)
            .map(|seat| seat.flight.request())
    }

    /// **The chunks of one prompt chunk run** (ABI 72, group 48; [`tenta_schedule::planner::plan_chunk_run`]): where
    /// `call` carries one seat's chunks alone and no other seat is seated, that seat's next chunks up to the planner's
    /// count, each its prompt's own pinned chunk ([`InFlightGeneration::pending_prefill_run`]), the run cut back to
    /// the chunks the card holds through ([`FlowRuntime::chunk_run_room`]). Empty, or one chunk, where the call runs as
    /// it is. Beside the run, the seat's chunks after it, as many as the run's count at most: the executor reads their
    /// side rows ahead while the run is on the device ([`FlowRuntime::prepare_chunk_run`]).
    #[allow(clippy::type_complexity)]
    fn chunk_run_of(
        &self,
        runtime: &R,
        call: &[(RequestSlotId, crate::execute::PrefillChunk)],
        slice: &PromptSlice,
    ) -> (
        Vec<(RequestSlotId, crate::execute::PrefillChunk)>,
        Vec<crate::execute::PrefillChunk>,
    ) {
        let Some((slot, _)) = call
            .first()
            .filter(|(head, _)| call.iter().all(|(slot, _)| slot == head))
        else {
            return (Vec::new(), Vec::new());
        };
        let Some(seat) = self.seated.iter().find(|seat| seat.flight.slot() == *slot) else {
            return (Vec::new(), Vec::new());
        };
        // another seat seated, or a request queued for a seat: either would wait behind the run; **except a burst's
        // head written ahead of it with no decoder waiting** ([`Self::leads_the_burst`]): the burst waits for the head's
        // prompt whatever crosses, and no decode step waits, so its prompt crosses as one run where it would cross as a
        // pass a chunk
        let beside = self.others_wait_for_a_run_of(*slot)
            && !(self.leads_the_burst(&[*slot]).is_some() && !self.a_decoder_waits());
        let most = tenta_schedule::planner::plan_chunk_run(
            &self.rules,
            prompt_left(seat),
            (true, beside),
            self.rules.pass_cost.as_ref(),
            &slice.price,
            slice.hold.left(slice_now(runtime)),
        );
        if most < 2 {
            return (Vec::new(), Vec::new());
        }
        // the run, and as many chunks after it: what the executor may read ahead while the run is on the device
        let mut run = run_chunks(seat, most.saturating_mul(2));
        let mut after: std::collections::VecDeque<crate::execute::PrefillChunk> = run
            .split_off(most.min(run.len()))
            .into_iter()
            .map(|(_, chunk)| chunk)
            .collect();
        // the run's end on the card: cut back to the longest prefix the card holds
        while run.len() > 1
            && run.last().is_some_and(|(_, last)| {
                let through = usize::try_from(last.first_position)
                    .unwrap_or(usize::MAX)
                    .saturating_add(last.tokens.len());
                !runtime.chunk_run_room(*slot, through)
            })
        {
            if let Some((_, cut)) = run.pop() {
                after.push_front(cut);
            }
        }
        (run, after.into())
    }

    /// **Opens the prefill span of every seat of a call at the instant the call began**
    /// ([`InFlightGeneration::open_prefill_span`]): the call ran their chunks on the device, so
    /// their spans must cover it.
    fn open_prefill_spans(
        &mut self,
        call: &[(RequestSlotId, crate::execute::PrefillChunk)],
        call_began: Instant,
    ) {
        for seat in &mut self.seated {
            if call.iter().any(|(slot, _)| *slot == seat.flight.slot()) {
                seat.flight.open_prefill_span(call_began);
            }
        }
    }

    /// **What a packed slice does after a call its seats have taken**: a refused seat ends the slice
    /// (its turn names it, the starvation counts taken); a spent budget ends it; a head whose
    /// prompt has chunks left is carried into the next call; a head written hands the slice on
    /// only to a prompt whose whole remainder fits what is left ([`tenta_schedule::planner::prompt_fits`]: the backend's
    /// stated row where it states one, else [`tenta_schedule::planner::ObservedCost::fits`]). **Where `gap` is kept and
    /// a decode round is due before a call like this one** ([`GapClock::due`]), a slice that would carry on pauses
    /// instead, to go on after the round with the same seat; a slice that has spent its hold ends, but for one that has
    /// some of the gap's share left.
    fn after_call(
        &mut self,
        slice: &mut PromptSlice,
        call: &[(RequestSlotId, crate::execute::PrefillChunk)],
        claimed: ClaimedCall,
        (call_started, now): (Instant, Instant),
        gap: Option<GapClock>,
    ) -> SliceStep {
        slice.calls += 1;
        slice.chunks += call.len();
        if claimed.last.is_some() {
            slice.last = claimed.last;
        }
        if let Some(turn) = claimed.failed {
            self.count_passed_over_slots(&slice.written);
            return SliceStep::Failed(turn);
        }
        let took = now.saturating_duration_since(call_started);
        if !claimed.segment && claimed.tokens > 0 {
            let piece = self.rules.mixed.and_then(|mixed| mixed.piece);
            if let Some(piece) = piece.filter(|_| !self.mixed_riding.is_empty()) {
                let riders = self.mixed_riding.len();
                let ends = call.iter().map(|(_, chunk)| {
                    usize::try_from(chunk.first_position)
                        .unwrap_or(usize::MAX)
                        .saturating_add(chunk.tokens.len())
                });
                self.piece_cost.told(
                    piece,
                    (claimed.tokens + riders, ends.max().unwrap_or_default()),
                    took.saturating_sub(self.round_cost.unwrap_or_default()),
                );
            }
        }
        // **a prompt chunk run is priced a chunk at a time** (ABI 72): its time shared by its chunks' tokens, so the next
        // run is cut by what one chunk costs, not by the run's whole time
        let run_tokens: usize = call.iter().map(|(_, chunk)| chunk.tokens.len()).sum();
        if claimed.segment {
            // what a stopped call's last segment took is not what its chunks cost
        } else if call.len() > 1
            && call
                .iter()
                .all(|(slot, _)| Some(slot) == call.first().map(|(head, _)| head))
            && run_tokens > 0
        {
            for (_, chunk) in call {
                let share =
                    took.as_nanos().saturating_mul(chunk.tokens.len() as u128) / run_tokens as u128;
                slice.price.observe(
                    chunk.tokens.len(),
                    std::time::Duration::from_nanos(u64::try_from(share).unwrap_or(u64::MAX)),
                );
            }
        } else {
            slice.price.observe(claimed.tokens, took);
        }
        if let Some(row) = self
            .rules
            .pass_cost
            .as_ref()
            .filter(|_| self.pass_cost_lines)
        {
            let chunks = call.iter().map(|(_, chunk)| {
                (
                    chunk.tokens.len(),
                    chunk.first_position + chunk.tokens.len() as u64,
                )
            });
            if let Some(line) = pass_cost_line("packed", chunks, row, took) {
                eprintln!("{line}");
            }
        }
        let head = call.first().map(|(slot, _)| *slot);
        let due = gap.is_some_and(|gap| self.round_is_due(gap, now, took));
        // **beside decoders the gap's share ends a slice of calls that the backend cuts, not the hold nor a written head**
        // (ADR-0013 amendment of 2026-12-24): a pass that ends inside the share leaves the rest of it to the next call. A
        // pass of 2,048 rows of NemoChonk Nano on the GB10 runs longer than the hold, so every one ended its slice and
        // left up to 80 ms of its share unused. The lead of a burst still answers at once, and a backend where the rounds
        // are worth more ends the slice with its hold ([`BackendRules::share_outlasts_hold`]).
        let shares = gap.is_some()
            && self.rules.packed_cut.is_some()
            && self.rules.share_outlasts_hold
            && !due
            && !slice.leading;
        if slice.hold.spent(now) {
            if !shares {
                return SliceStep::Stop;
            }
            // **the share outlasts the hold, the prompt's turn does not**: the next slice opens inside the gap and the order
            // chooses its prompt. Passes that all ended inside the share kept their prompt to its end, and a prompt of
            // 1,052 tokens waited 3.1 s behind one of 29,217 (2026-12-25)
            self.count_passed_over_slots(&slice.written);
            self.gap_counts.0 = self.gap_counts.0.saturating_add(1);
            slice.reopen(self.prefill_slice, now);
            return SliceStep::Carry(None);
        }
        // **with no decoder waiting, a packed call whose prompt goes on hands the turn back** (the first burst after a
        // start, 2026-12-11): the server seats only between turns, so requests that arrive while a slice runs would wait
        // for its every call and then start beside the slice's first finished prompts as decoders, one chunk a call;
        // handed back, they are seated into the next call and packed with the prompts already running
        let hand_back = !self.a_decoder_waits();
        // **a run's slice ends rather than run one chunk alone** (ABI 72, [`tenta_schedule::planner::run_ends_the_slice`]):
        // where what is left of the hold plans no second run, the next slice's run starts with that chunk
        let ran_a_run = call.len() > 1 && call.iter().all(|(slot, _)| Some(*slot) == head);
        if ran_a_run
            && hand_back
            && claimed
                .head_remaining
                .is_some_and(|remaining| remaining > 0)
            && head
                .and_then(|slot| self.seated.iter().find(|seat| seat.flight.slot() == slot))
                .is_some_and(|seat| {
                    tenta_schedule::planner::run_ends_the_slice(
                        &self.rules,
                        prompt_left(seat),
                        self.others_wait_for_a_run_of(seat.flight.slot()),
                        self.rules.pass_cost.as_ref(),
                        &slice.price,
                        slice.hold.left(now),
                    )
                })
        {
            return SliceStep::Stop;
        }
        match claimed.head_remaining {
            // The head's prompt has chunks left: the slice keeps writing it, after a decode round where one is due.
            Some(remaining) if remaining > 0 && (due || hand_back) => SliceStep::Pause(head),
            Some(remaining) if remaining > 0 => SliceStep::Carry(head),
            _ if shares => SliceStep::Carry(None),
            // Written: the slice hands on only to a prompt whose whole remainder fits.
            _ => {
                // a written prompt's first token waits for the slice's end: where decode rows ride the next prompt's
                // call, hand on only to a prompt no longer than what the slice has run
                let left = tenta_schedule::planner::hand_on_hold(
                    self.rules.mixed.is_some(),
                    slice.hold.left(now),
                    slice.hold.elapsed(now),
                );
                let fits = self.prefill_choice().is_some_and(|next| {
                    self.seated.get(next).is_some_and(|seat| {
                        tenta_schedule::planner::prompt_fits(
                            self.rules.pass_cost.as_ref(),
                            &slice.price,
                            prompt_left(seat),
                            left,
                        )
                    })
                });
                match (fits, due) {
                    // a burst's lead answers at once: the burst's calls are the next slice's
                    _ if slice.leading => SliceStep::Stop,
                    (true, true) => SliceStep::Pause(None),
                    (true, false) => SliceStep::Carry(None),
                    (false, _) => SliceStep::Stop,
                }
            }
        }
    }

    /// **Whether a decode round goes before a call like the one that took `took`** ([`GapClock::due`]); a call that spent the
    /// gap's share ends it as well ([`GapClock::share_is_spent`]), and the next one goes after a round.
    fn round_is_due(&self, gap: GapClock, now: Instant, took: std::time::Duration) -> bool {
        gap.due(now, took)
            || self.rules.packed_cut.is_some()
                && gap
                    .after(self.gap_written)
                    .share_is_spent(now, self.cut_start_overrun)
    }

    /// **Each seat of a batched prefill call takes its held chunk through its own flow**
    /// (ADR-0058): the seats of `call` in call order, every one of them, a refused one abandoned.
    /// The call's other seats still take their held chunks: the device already wrote them, and a
    /// seat left holding one would stand a chunk ahead of its request until its next slice. **Of a call of runs that prepared
    /// nothing beside decoders (`alone`) each chunk runs here by itself**, so the claim ends where a decode round is due before the
    /// next one ([`Self::round_is_due`]): the chunks behind it are packed again after the round.
    fn claim_call(
        &mut self,
        runtime: &R,
        call: &[(RequestSlotId, crate::execute::PrefillChunk)],
        written: &mut Vec<RequestSlotId>,
        alone: Option<GapClock>,
    ) -> ServingResult<ClaimedCall> {
        let mut claimed = ClaimedCall {
            taken: call.len(),
            ..ClaimedCall::default()
        };
        // a seat refused once takes no later chunk of the call (a prompt chunk run's, ABI 72): its next prefill decides
        let mut refused: Vec<RequestSlotId> = Vec::new();
        for (position, (slot, chunk)) in call.iter().enumerate() {
            if refused.contains(slot) {
                continue;
            }
            let Some(index) = self
                .seated
                .iter()
                .position(|seat| seat.flight.slot() == *slot)
            else {
                continue;
            };
            let Some(seat) = self.seated.get_mut(index) else {
                continue;
            };
            let request = seat.flight.request();
            if !written.contains(slot) {
                written.push(*slot);
            }
            let span = tenta_device::hot_trace::Span::start();
            let began = slice_now(runtime);
            let remaining = seat.flight.prefill_slice(1);
            span.stop(tenta_device::hot_trace::Point::DriverPrefillChunk);
            let remaining = match remaining {
                Ok(remaining) => {
                    seat.step_busy = None;
                    seat.progressed = Instant::now();
                    runtime.note_progress();
                    remaining
                }
                Err(refusal) => {
                    refused.push(*slot);
                    // the seats seated before it were passed over for it, whether it survives the refusal or not
                    let before: Vec<RequestId> = self
                        .seated
                        .iter()
                        .take(index)
                        .map(|seat| seat.flight.request())
                        .collect();
                    self.passed_by_refused.extend(before);
                    if self.refused_or_waits(index, request, refusal, runtime)? {
                        claimed.failed.get_or_insert(Turn::Failed {
                            request,
                            slot: *slot,
                        });
                    }
                    continue;
                }
            };
            claimed.tokens += chunk.tokens.len();
            // the head's last chunk of the call answers (a prompt chunk run carries several of the head's, ABI 72)
            if position == 0 || call.first().is_some_and(|(head, _)| head == slot) {
                claimed.head_remaining = Some(remaining);
            }
            claimed.last = Some(Turn::Prefilled {
                request,
                slot: *slot,
            });
            if let Some(gap) = alone {
                let now = slice_now(runtime);
                let took = now.saturating_duration_since(began);
                if self.rules.packed_cut.is_some() {
                    self.gap_written = self.gap_written.saturating_add(took);
                }
                if self.round_is_due(gap, now, took) {
                    claimed.taken = position + 1;
                    break;
                }
            }
        }
        Ok(claimed)
    }

    /// **One mixed round** (TF-P02-128, ADR-0062 slice S2), or `None` when this boundary does not
    /// mix and today's prefill slice runs instead.
    ///
    /// It mixes only with [`MixedRounds`] declared, on a runtime that writes several seats' chunks
    /// in one call, with a prompt to write and at least one seat decoding. Every growing seat's
    /// promise is kept first (each riding row writes its position in the first call, ADR-0055),
    /// then **every ready decode row rides the round's first call**: each seat's next step as a
    /// one-token deciding chunk. A round in which any seat drafts keeps the verify road (no verify
    /// run rides), and so does one with more decode rows than one call carries beside a chunk.
    ///
    /// **The first call fills one pass of the backend** ([`Self::mixed_call`]): the prompt chunks
    /// in [`Self::prefill_order`] — the starved first, then the fewest prompt tokens left, ties to
    /// the seat seated first — each its prompt's own next pinned chunk, never cut, while their
    /// tokens and the decode rows fit [`MixedRounds::pass_rows`]. The head of the order always
    /// rides it; when the head and the decode rows do not fit one pass the round does not mix
    /// (`declined_narrow`), so the backend never splits the call behind the host's back.
    ///
    /// **Then the round goes on as a slice** (TF-P02-128b): the calls after the first carry prompt
    /// chunks alone, exactly as [`Self::prefill_turn_packed`]'s do — carrying the head's prompt,
    /// handing on to a prompt whose remainder fits — until the slice's wall time
    /// ([`Self::set_prefill_slice`], measured from the round's start, the first call included) is
    /// spent. A round so writes as many chunks as an ordinary slice, and the decode rows cost one
    /// pass's riders instead of a round of their own.
    ///
    /// The riding seats form the round that follows ([`Self::advance`]), which claims their held
    /// rows and dispatches nothing. A first call the executor prepared nothing for runs today's
    /// round, with nothing moved (`declined_refused`).
    ///
    /// **The seats gathered for the call step undrafted** (ADR-0062 amendment of 2026-12-05,
    /// [`FlowRuntime::note_round_rides`]): the word stands from the gather until the next boundary's
    /// round, the riders' rows claimed; a round that makes no call withdraws it here, before the lone
    /// road gathers the seats again, so a round declined, held for room or refused, and every round
    /// once no prompt waits, keep their drafts.
    fn mixed_turn(&mut self, runtime: &R) -> ServingResult<Option<Option<Turn>>> {
        let turn = self.mixed_round(runtime);
        if !matches!(turn, Ok(Some(_))) {
            runtime.note_round_rides(false);
        }
        turn
    }

    /// [`Self::mixed_turn`]'s round: `Ok(None)` where it makes no call.
    fn mixed_round(&mut self, runtime: &R) -> ServingResult<Option<Option<Turn>>> {
        let decoding = |seats: &[Seat<R>]| {
            seats
                .iter()
                .any(|seat| seat.ready() && seat.flight.pending_decode().is_some())
        };
        if !self.mixes_beside_a_prompt(runtime) || !decoding(&self.seated) {
            return Ok(None);
        }
        // a round that carries a piece is its one call, so the decode rows wait for no other prompt pass; a call the
        // backend stopped at a layer goes on before any piece, or its walk is lost
        let pieces = self.rules.mixed.is_some_and(|mixed| mixed.piece.is_some());
        if pieces && self.held_call().is_some() {
            return Ok(None);
        }
        // a run that a prompt went ahead of has its segment before the next piece does
        if self.a_run_is_owed() {
            return Ok(None);
        }
        let started = slice_now(runtime);
        // **Promises first**: a riding row writes its seat's next position in the call itself.
        self.keep_promises(runtime, true)?;
        let mut ready = Vec::with_capacity(self.seated.len());
        // The drafts below are priced against the prompts waiting now.
        runtime.note_prompts_waiting(self.prompts_waiting());
        runtime.note_cut_prompt_waits(self.cut_prompt_waits(runtime));
        // the steps gathered here ride the round's call undrafted: a draft would decline it
        runtime.note_round_rides(true);
        for seat in self.seated.iter().filter(|seat| seat.ready()) {
            let Some(pending) = seat.flight.pending_decode() else {
                continue;
            };
            ready.push(tenta_schedule::planner::StepReady {
                seat: seat.flight.slot(),
                token: pending.token,
                position: pending.position,
                drafts: !seat.flight.pending_draft().is_empty(),
            });
        }
        // **the planner composes the round's first call** ([`tenta_schedule::planner::plan_prompt_call`]): no step
        // ready, or nothing to write that a call can name, is the lone road's slice; a counted decline is today's round
        let (mut call, mut steps) = match self.mixed_call(&ready) {
            Ok(Some(word)) => word,
            Ok(None) => return Ok(None),
            Err(declined) => {
                let reason: fn(&mut MixedRoundCounts) -> &mut u64 = match declined {
                    tenta_schedule::planner::Declined::Drafts => {
                        |counts| &mut counts.declined_drafts
                    }
                    tenta_schedule::planner::Declined::Rows => |counts| &mut counts.declined_rows,
                    tenta_schedule::planner::Declined::Narrow => {
                        |counts| &mut counts.declined_narrow
                    }
                    tenta_schedule::planner::Declined::Gap => {
                        self.piece_cost.passed_over();
                        |counts| &mut counts.declined_gap
                    }
                };
                self.mixed_counts.decline(reason);
                return Ok(None);
            }
        };
        // **the card's room of the call's seats** (the idle-before-live order, road B), as a packed call's: a seat now held
        // leaves the call, which is chosen again without it; a want said a chunk early ends the round after this call
        let mut end_after = false;
        for round in 0..=2 * self.seated.len() {
            // the holds while the call is chosen; the wants and the round's end on the call that stands
            let say = round % 2 == 1;
            let (held, end) = self.rooms_of_the_call(runtime, &call, say);
            if !held && say {
                end_after = end;
                break;
            }
            if !held {
                continue;
            }
            // the planner again, the held seats now out of it
            match self.mixed_call(&ready) {
                Ok(Some((again, riding))) => (call, steps) = (again, riding),
                // every chunk the round could name is held: the round is declined, counted
                _ => {
                    self.mixed_counts
                        .decline(|counts| &mut counts.declined_narrow);
                    return Ok(None);
                }
            }
        }
        end_after |= pieces;
        let span = tenta_device::hot_trace::Span::start();
        let chunks: Vec<crate::execute::PrefillChunk> =
            call.iter().map(|(_, chunk)| chunk.clone()).collect();
        let call_began = slice_now(runtime);
        // the seats that this call leaves inside their chunk: no slice of theirs is written yet
        let inside: Vec<RequestSlotId> = call
            .iter()
            .filter(|(slot, chunk)| self.ends_inside_its_chunk(*slot, chunk.tokens.len()))
            .map(|(slot, _)| *slot)
            .collect();
        // A refused call moved nothing: today's round runs instead.
        self.pieces_of_the_call(&call, true);
        if runtime.prepare_mixed_prefill(&chunks, &steps).unwrap_or(0) == 0 {
            self.pieces_of_the_call(&call, false);
            self.mixed_counts
                .decline(|counts| &mut counts.declined_refused);
            return Ok(None);
        }
        if self.packed_call_lines {
            eprintln!(
                "tenta mixed_call end_unix_ms={} took_us={} riding={} chunks={} rows={} seats={}",
                unix_ms(),
                slice_now(runtime)
                    .saturating_duration_since(started)
                    .as_micros(),
                steps.len(),
                chunks.len(),
                chunks.iter().map(|chunk| chunk.tokens.len()).sum::<usize>(),
                call_seats(&chunks),
            );
        }
        self.open_prefill_spans(&call, call_began);
        self.mixed_riding = steps.iter().map(|riding| riding.step.slot).collect();
        let mut slice = self.slice_for_turn(started);
        // a paused slice's head is this call's head or rides beside it; the slice goes on as the call leaves it
        slice.carrying = None;
        let (calls, chunks) = (slice.calls, slice.chunks);
        // the decode rows rode this round's first call: the gap is measured from it
        let gap = self.gap_clock(runtime, started).map(|gap| GapClock {
            offer: started,
            ..gap
        });
        let mut written = Vec::with_capacity(call.len());
        let claimed = self.claim_call(runtime, &call, &mut written, None)?;
        self.a_prompt_went_ahead();
        // **the starvation guard counts chunks, not pieces**: counted by its pieces, a prompt that takes four rounds a
        // chunk is passed over for the others after three, and equal prompts are written in turns
        slice
            .written
            .extend(written.into_iter().filter(|slot| !inside.contains(slot)));
        span.stop(tenta_device::hot_trace::Point::DriverMixedRound);
        let (turn, paused) = match self.after_call(
            &mut slice,
            &call,
            claimed,
            (started, slice_now(runtime)),
            gap,
        ) {
            SliceStep::Failed(turn) => (Some(turn), None),
            SliceStep::Stop | SliceStep::Carry(_) | SliceStep::Pause(_) if end_after => {
                self.count_passed_over_slots(&slice.written);
                (slice.last, None)
            }
            SliceStep::Stop => {
                self.count_passed_over_slots(&slice.written);
                (slice.last, None)
            }
            SliceStep::Pause(next) => (slice.last, Some(next)),
            SliceStep::Carry(next) => self.run_packed_slice(runtime, &mut slice, next, gap)?,
        };
        self.mixed_counts.rounds = self.mixed_counts.rounds.saturating_add(1);
        self.mixed_counts.rows = self.mixed_counts.rows.saturating_add(steps.len() as u64);
        self.mixed_counts.chunks = self
            .mixed_counts
            .chunks
            .saturating_add(slice.chunks.saturating_sub(chunks) as u64);
        self.mixed_counts.calls = self
            .mixed_counts
            .calls
            .saturating_add(slice.calls.saturating_sub(calls) as u64);
        if let Some(carrying) = paused {
            self.pause_slice(slice, carrying, slice_now(runtime));
        }
        Ok(Some(turn))
    }

    /// **A mixed round's first call** ([`tenta_schedule::planner::plan_prompt_call`]'s mixed road over `steps`, the
    /// prompts in [`Self::prefill_order`] and the seats the card's room holds): the chunks, each the seat's own next pinned
    /// chunk, the head of the order first and every later one of the head's grid whose tokens still fit the pass's rows
    /// the decode rows leave, and the decode rows riding after them, each crossing with the mark the planner's word gives
    /// it. `Ok(None)` where no step is ready or no seat's next chunk can be named; a counted decline otherwise.
    ///
    /// Rows are counted in tokens, as the pass holds them (a mixed pass packs runs of any length back to back), not in
    /// the padded widths of [`tenta_schedule::planner::packed_width`].
    fn mixed_call(
        &self,
        steps: &[tenta_schedule::planner::StepReady<RequestSlotId>],
    ) -> Result<Option<MixedCall>, tenta_schedule::planner::Declined> {
        let order = self.prefill_order();
        let held = self.held_seats();
        let prompts = self.prompts_ready(&order, &held, None, false);
        let ready = tenta_schedule::planner::Ready {
            steps,
            prompts: &prompts,
            held: &held,
        };
        // the round's piece: what the gap holds now, the backend's least at the least
        let (mut rules, mut held_back) = (self.rules, false);
        if let Some(mixed) = rules.mixed.as_mut()
            && let Some(piece) = mixed.piece.as_mut()
        {
            let riders = ready.stepping().count();
            let head = order.first().and_then(|index| self.seated.get(*index));
            let at = head
                .and_then(|seat| seat.flight.pending_prefill())
                .map_or(0, |pending| {
                    usize::try_from(pending.first_position).unwrap_or(usize::MAX / 2)
                });
            let rows = self.piece_cost.piece(
                *piece,
                mixed.pass_rows,
                (riders, at),
                self.rules.decode_gap,
                self.round_cost.unwrap_or_default(),
            );
            held_back = rows.is_none();
            piece.least = rows.unwrap_or(piece.least);
        }
        let word = tenta_schedule::planner::plan_prompt_call(
            &ready,
            &rules,
            tenta_schedule::planner::Road::Mixed,
            crate::execute::PREFILL_CALL_MOST_CHUNKS,
        )?;
        let Some(tenta_schedule::planner::Word::Mixed { chunks, steps }) = word else {
            return Ok(None);
        };
        if held_back {
            return Err(tenta_schedule::planner::Declined::Gap);
        }
        let riding = steps
            .iter()
            .map(|row| crate::execute::MixedStep {
                step: BatchedStep {
                    slot: row.seat,
                    token: row.token,
                    position: row.position,
                },
                decode_row: row.decode_row,
            })
            .collect();
        Ok(Some((self.chunks_of(&chunks), riding)))
    }

    /// **The next packed call**, `beside` decoders that wait: of `rows` ([`Self::packed_call`]), except where the backend's calls
    /// pack runs. There it is a full one, and only one with a prompt longer than a whole call is held to `rows`
    /// ([`tenta_schedule::planner::kept_beside_a_long_prompt`]).
    fn packed_call_beside(
        &self,
        runtime: &R,
        carrying: Option<RequestSlotId>,
        rows: usize,
        beside: bool,
    ) -> Vec<(RequestSlotId, crate::execute::PrefillChunk)> {
        let full = self.rules.prefill_call_rows;
        if self.rules.packed_runs.is_none() || rows >= full {
            return self.packed_call(runtime, carrying, rows, beside);
        }
        let mut call = self.packed_call(runtime, carrying, full, beside);
        let mut last = None;
        let chunks: Vec<_> = call
            .iter()
            .map(|(slot, chunk)| {
                let long = self
                    .prompt_tokens_of(*slot)
                    .is_some_and(|tokens| tokens > full);
                (chunk.tokens.len(), long, last.replace(*slot) == Some(*slot))
            })
            .collect();
        let mut stays =
            tenta_schedule::planner::kept_beside_a_long_prompt(&chunks, rows).into_iter();
        call.retain(|_| stays.next().unwrap_or(false));
        call
    }

    /// **The chunks one packed call carries** ([`tenta_schedule::planner::plan_prompt_call`]'s packed road): the seat the
    /// slice is carrying, or else the one the order names first ([`Self::prefill_order`]), then every later seat in that
    /// order whose next chunk fits beside the ones taken in one pass of the head's own chunk width, at most
    /// [`crate::execute::PREFILL_CALL_MOST_CHUNKS`] of them, no seat the card's room holds among them. Each is the seat's
    /// own next pinned chunk ([`InFlightGeneration::pending_prefill`]), and where the backend's calls pack runs
    /// ([`BackendRules::packed_runs`]) the chunks behind it as far as they fit, seat after seat in the order's own turn. While decoders wait (`beside`) the call is
    /// packed within the backend's packed cut ([`BackendRules::packed_cut`], ABI 82), so it is never one the backend runs
    /// whole.
    fn packed_call(
        &self,
        runtime: &R,
        carrying: Option<RequestSlotId>,
        rows: usize,
        beside: bool,
    ) -> Vec<(RequestSlotId, crate::execute::PrefillChunk)> {
        let mut order = self.prefill_order();
        // (a call that packs runs takes the order as it stands: a carried prompt of 200K would fill every call of its slice)
        if let Some(slot) = carrying.filter(|_| self.rules.packed_runs.is_none())
            && let Some(at) = order.iter().position(|index| {
                self.seated
                    .get(*index)
                    .is_some_and(|seat| seat.flight.slot() == slot)
            })
        {
            let head = order.remove(at);
            order.insert(0, head);
        }
        let runs = self.rules.packed_runs.map(|runs| (runtime, rows, runs));
        let held = self.held_seats();
        let mut prompts = self.prompts_ready(&order, &held, runs, beside);
        // **a burst's head is written ahead of it** (the backend's row, [`tenta_schedule::planner::burst_lead`]): the
        // call carries the head's chunk alone, the head as `leads_the_burst` reads it among the seats with a chunk to
        // name that the card's room does not hold (a seat is named by its first chunk: a lone prompt's run is no burst)
        let waiting: Vec<RequestSlotId> = prompts
            .iter()
            .filter(|prompt| {
                prompt.chunk.is_some_and(|chunk| !chunk.follows) && !held.contains(&prompt.seat)
            })
            .map(|prompt| prompt.seat)
            .collect();
        if let Some(head) = self.leads_the_burst(&waiting) {
            prompts.retain(|prompt| {
                prompt.seat == head && prompt.chunk.is_some_and(|chunk| !chunk.follows)
            });
        }
        let ready = tenta_schedule::planner::Ready {
            steps: &[],
            prompts: &prompts,
            held: &held,
        };
        let rules = BackendRules {
            prefill_call_rows: rows,
            packed_cut: self.rules.packed_cut.filter(|_| beside),
            ..self.rules
        };
        match tenta_schedule::planner::plan_prompt_call(
            &ready,
            &rules,
            tenta_schedule::planner::Road::Packed,
            crate::execute::PREFILL_CALL_MOST_CHUNKS,
        ) {
            Ok(Some(tenta_schedule::planner::Word::Prompts { chunks })) => self.chunks_of(&chunks),
            _ => Vec::new(),
        }
    }

    /// **The seat of `waiting` (seats with a chunk to name) written ahead of a burst, if one is**
    /// ([`tenta_schedule::planner::burst_lead`] over the backend's row, the seats waiting beside it, whether any other
    /// seat seated has written a chunk or decoded (a burst is led once, at its start, so its later seats are not led one
    /// by one, and a lead ends at once where another seat writes or decodes), and the head's prompt left). The head is the
    /// first of `waiting` in the slices' own order ([`Self::prefill_order`]: the starved, then the fewest tokens left),
    /// never the carried seat a call promotes (the review of 7438bef29, its M1), except that a seat that has written
    /// alone keeps the head where its rest is no more than one call's rows longer than that seat's: a newcomer much
    /// shorter takes the head (and, the started seat beside it, nothing leads), a near-tie leaves the started seat
    /// leading. A call of one seat counts every seat with a prompt left as waiting beside it.
    fn leads_the_burst(&self, waiting: &[RequestSlotId]) -> Option<RequestSlotId> {
        let mut order = self
            .prefill_order()
            .into_iter()
            .filter_map(|index| self.seated.get(index))
            .filter(|seat| waiting.contains(&seat.flight.slot()));
        let first = order.next()?;
        // a seat that has written alone keeps the head over a seat that is shorter by no more than one call's rows: its
        // first token is then at most one call later than the shorter one's (eight own 64K prompts within 330 tokens of
        // each other, the first started alone, 2026-12-15)
        let head = std::iter::once(first)
            .chain(order)
            .find(|seat| {
                seat.flight.prompt_started()
                    && seat.flight.prefill_remaining()
                        <= first.flight.prefill_remaining() + self.rules.prefill_call_rows
            })
            .unwrap_or(first);
        let prompts = self
            .seated
            .iter()
            .filter(|seat| seat.flight.prefill_remaining() > 0 && !seat.tower_wait)
            .count();
        tenta_schedule::planner::burst_lead(
            self.rules.packed_cut,
            waiting.len().max(prompts),
            // any other seat seated that has written a chunk, its prompt written or not (a decoder too): a burst is led
            // once, at its start, and a lead never survives another seat's chunk or decode (the review of 7438bef29, its
            // H); the head's own chunks, written alone before the burst seated beside it or as its lead, start nothing
            self.seated.iter().any(|seat| {
                seat.flight.slot() != head.flight.slot() && seat.flight.prompt_started()
            }),
            head.flight.prefill_remaining(),
        )
        .then(|| head.flight.slot())
    }

    /// **Whether the call the slice would make next carries a member of the last led burst** ([`Self::led_burst`]): the
    /// call a whole slice makes from the paused slice's seat on ([`Self::packed_call`], no gap), its seats those the
    /// card's room holds left out. A member held for room, or a call of new arrivals only, keeps the gap (the review of
    /// ead4ee887, its M2).
    fn a_led_member_rides(&self, runtime: &R) -> bool {
        if self.led_burst.is_empty() {
            return false;
        }
        let carrying = self.open_slice.as_ref().and_then(|slice| slice.carrying);
        self.carries_a_led_member(&self.packed_call(
            runtime,
            carrying,
            self.rules.prefill_call_rows,
            false,
        ))
    }

    /// **The prompt tokens the seated members of the last led burst have left** ([`Self::led_burst`]).
    fn led_burst_rest(&self) -> usize {
        self.seated
            .iter()
            .filter(|seat| self.led_burst.contains(&seat.flight.request()))
            .map(|seat| seat.flight.prefill_remaining())
            .sum()
    }

    /// **Whether `call` carries a seat of the last led burst** ([`Self::led_burst`]).
    /// A burst whose seats have more prompt tokens left than the backend's row
    /// ([`tenta_schedule::planner::led_burst_rides_whole`]) carries none: its calls keep the gap and are cut beside the lead.
    fn carries_a_led_member(&self, call: &[(RequestSlotId, crate::execute::PrefillChunk)]) -> bool {
        !self.led_burst.is_empty()
            && tenta_schedule::planner::led_burst_rides_whole(
                self.rules.packed_cut,
                self.led_burst_rest(),
            )
            && call.iter().any(|(slot, _)| {
                self.seated.iter().any(|seat| {
                    seat.flight.slot() == *slot && self.led_burst.contains(&seat.flight.request())
                })
            })
    }

    /// **What the planner reads of the seats of `order`**: each seat's slot and its next prompt chunk (its tokens and
    /// its prompt's pinned grid), `None` where the seat has none to name. For a call that packs runs (`runs`, the rows it
    /// holds; [`BackendRules::packed_runs`]) the chunks behind it too, seat after seat until the call is full, as far as the
    /// card, one entry of the word and, beside decoders (`beside`), the backend's pass hold them
    /// ([`tenta_schedule::planner::PackedRuns::holds`]). The seats of `held` ride in no call and take none of its rows.
    fn prompts_ready(
        &self,
        order: &[usize],
        held: &[RequestSlotId],
        runs: Option<(&R, usize, PackedRuns)>,
        beside: bool,
    ) -> Vec<tenta_schedule::planner::PromptReady<RequestSlotId>> {
        let mut prompts = Vec::with_capacity(order.len());
        // the planner's own account, so that a chunk that does not ride keeps none of the later prompts' out
        let least = self.rules.packed_cut.filter(|_| beside);
        let mut room = runs.map(|(_, rows, _)| {
            tenta_schedule::planner::CallRoom::of(rows, least.map_or(0, |cut| cut.least))
        });
        for seat in order.iter().filter_map(|index| self.seated.get(*index)) {
            let slot = seat.flight.slot();
            let grid = seat.flight.prefill_chunk_tokens();
            let rides = !held.contains(&slot);
            let count = room.filter(|_| rides).map_or(1, |room| room.chunks(grid));
            let chunks = next_chunks(seat, count);
            if chunks.is_empty() {
                prompts.push(tenta_schedule::planner::PromptReady {
                    seat: slot,
                    chunk: None,
                });
            }
            let from = chunks.first().map_or(0, |(_, chunk)| {
                usize::try_from(chunk.first_position).unwrap_or(usize::MAX)
            });
            for (nth, (_, chunk)) in chunks.iter().enumerate() {
                let through = end_of(chunk);
                let follows = |(runtime, _, runs): (&R, usize, PackedRuns)| {
                    let entry = runs.entry.min(crate::execute::PREFILL_ENTRY_MOST_TOKENS);
                    PackedRuns { entry, ..runs }.holds(from, through, beside)
                        && runtime.chunk_run_room(slot, through)
                };
                if nth > 0 && !runs.is_some_and(follows) {
                    break;
                }
                let ready = tenta_schedule::planner::ChunkReady {
                    tokens: chunk.tokens.len(),
                    grid,
                    follows: nth > 0,
                };
                prompts.push(tenta_schedule::planner::PromptReady {
                    seat: slot,
                    chunk: Some(ready),
                });
                if let Some(room) = room.as_mut().filter(|_| rides)
                    && !room.take(ready)
                {
                    break;
                }
            }
        }
        prompts
    }

    /// **The seats the host holds out of every call**: those whose chunk the card's room holds (road B), until their
    /// hold is released, and the seat of a run that stands between two of its segments ([`Self::held_run`]).
    fn held_seats(&self) -> Vec<RequestSlotId> {
        let run = self.held_run_seat().map(|seat| seat.flight.slot());
        self.seated
            .iter()
            .filter(|seat| seat.room_wait.is_some())
            .map(|seat| seat.flight.slot())
            .chain(run)
            .collect()
    }

    /// **The seat of the run that stands between two of its segments**, `None` where none does or its seat no longer
    /// stands where the run began ([`Self::held_run`]).
    fn held_run_seat(&self) -> Option<&Seat<R>> {
        let held = self.held_run.as_ref()?;
        self.seated.iter().find(|seat| {
            seat.flight.slot() == held.slot
                && seat.flight.request() == held.request
                && seat.swapped_at.is_none()
                && seat.room_wait.is_none()
                && !seat.waits_busy()
                && seat
                    .flight
                    .pending_prefill()
                    .is_some_and(|pending| pending.first_position == held.first)
        })
    }

    /// **The chunks of the run that stands between two of its segments**, as they were offered: also those behind a boundary
    /// wanted since. Its seat is held out of every call, so while it stands it always has a segment to be offered.
    fn held_run_chunks(&self) -> Option<Vec<(RequestSlotId, crate::execute::PrefillChunk)>> {
        let held = self.held_run.as_ref()?;
        self.held_run_seat()?;
        Some((held.chunks.iter().map(|chunk| (held.slot, chunk.clone()))).collect())
    }

    /// **Gives up the run that stands where a request waits for a point inside it** and gains more than is lost
    /// ([`Self::cut_for_a_waiting_request`]). It has committed nothing (ABI 93), so the next plan from its first position ends
    /// at that point.
    ///
    /// Behind one that was given up at the same position it goes on as it is, so points that keep changing cost a prompt one
    /// beginning. The point it writes past is then published by nobody, and who waits for it is seated without. It goes on as
    /// well where a prompt shares its beginning and waits for nothing: one that saves too little by it has its seat and writes
    /// that part itself (one GB10, 2026-12-28: seven of eight runs were given up for such a prompt, which attached nothing).
    ///
    /// The record of a run whose seat was swapped out goes when the seat comes back ([`Self::resume_swapped`]): the backend
    /// keeps nothing of it.
    fn settle_held_run(&mut self) {
        let Some(held) = self.held_run.as_ref() else {
            return;
        };
        let start = Some((held.request, held.first));
        let gives_up = self.run_given_up != start
            && self.held_run_seat().is_some()
            && self.cut_for_a_waiting_request(&mut held.chunks.iter(), held.spent);
        if gives_up {
            self.run_given_up = start;
            if let Some(held) = self.held_run.take().filter(|_| self.packed_call_lines) {
                eprintln!(
                    "tenta prompt_run_given_up end_unix_ms={} request={} seat={} first={} rows={} spent_us={}",
                    unix_ms(),
                    held.request.get(),
                    held.slot.get(),
                    held.first,
                    held.chunks
                        .iter()
                        .map(|chunk| chunk.tokens.len())
                        .sum::<usize>(),
                    held.spent.as_micros(),
                );
            }
        }
    }

    /// **Whether a run of `slot`'s chunks would hold others up**: any other seat or a queued request, for a run that is
    /// written whole. A run that stops between two segments ([`BackendRules::run_segment`]) lets a prompt ahead after the
    /// first of them, where its chunk alone is a pass that nothing stops: only a decoder keeps such a run from starting, and
    /// another run that stands.
    fn others_wait_for_a_run_of(&self, slot: RequestSlotId) -> bool {
        if self.rules.run_segment.is_some() {
            self.a_decoder_waits() || self.held_run_seat().is_some()
        } else {
            self.others_beside(slot)
        }
    }

    /// **Whether the run that stands comes before `call`** in the order of the prompts ([`Self::prefill_order`]): a prompt
    /// with more left than the run's, or as much and a later arrival, waits for it as it waits for any shorter prompt.
    fn a_run_comes_before(&self, call: &[(RequestSlotId, crate::execute::PrefillChunk)]) -> bool {
        let Some(run) = self.held_run_seat().map(|seat| seat.flight.slot()) else {
            return false;
        };
        let order = self.prefill_order();
        let seats = order.iter().filter_map(|index| self.seated.get(*index));
        let mut slots = seats.map(|seat| seat.flight.slot());
        slots.find(|slot| *slot == run || call.iter().any(|(of, _)| of == slot)) == Some(run)
    }

    /// **Whether a prompt's call went ahead of the run that stands** since its last segment, so the next is its own.
    fn a_run_is_owed(&self) -> bool {
        self.held_run.as_ref().is_some_and(|held| held.owed) && self.held_run_seat().is_some()
    }

    /// **A prompt's call was taken beside the run that stands**, or a segment of one: the run's segment comes next, behind
    /// the rest of a call that is held.
    fn a_prompt_went_ahead(&mut self) {
        if let Some(held) = &mut self.held_run {
            held.owed = true;
        }
    }

    /// **The chunks the planner took**: each its seat's own next pinned chunks in order ([`next_chunks`]), or the first rows
    /// of one the planner's word carries (a piece, which decides nothing).
    fn chunks_of(
        &self,
        taken: &[tenta_schedule::planner::Chunk<RequestSlotId>],
    ) -> Vec<(RequestSlotId, crate::execute::PrefillChunk)> {
        let mut call = Vec::with_capacity(taken.len());
        for of_seat in taken.chunk_by(|one, other| one.seat == other.seat) {
            let Some(seat) = of_seat.first().and_then(|taken| {
                self.seated
                    .iter()
                    .find(|seat| seat.flight.slot() == taken.seat)
            }) else {
                continue;
            };
            let chunks = next_chunks(seat, of_seat.len());
            for ((slot, mut chunk), taken) in chunks.into_iter().zip(of_seat) {
                chunk.decides &= chunk.tokens.len() <= taken.rows;
                chunk.tokens.truncate(taken.rows);
                call.push((slot, chunk));
            }
        }
        call
    }

    /// Whether `rows` of the next chunk of the seat on `slot` leave a rest of that chunk.
    fn ends_inside_its_chunk(&self, slot: RequestSlotId, rows: usize) -> bool {
        self.seated
            .iter()
            .find(|seat| seat.flight.slot() == slot)
            .and_then(|seat| seat.flight.pending_prefill())
            .is_some_and(|pending| rows < pending.tokens.len())
    }

    /// **Each chunk of a mixed round's call as its seat's flow is to run it**: the rows the call carries of it, or, once
    /// the call moved nothing (`rides` false), its pinned end again.
    fn pieces_of_the_call(
        &mut self,
        call: &[(RequestSlotId, crate::execute::PrefillChunk)],
        rides: bool,
    ) {
        for (slot, chunk) in call {
            if let Some(seat) = self
                .seated
                .iter_mut()
                .find(|seat| seat.flight.slot() == *slot)
            {
                seat.flight
                    .cut_next_chunk(rides.then_some(chunk.tokens.len()));
            }
        }
    }

    /// **Every seat still prefilling, in the order slices take them**: the most passed-over seat first when one has been
    /// passed over [`PREFILL_STARVATION_SLICES`] times, then the fewest prompt tokens left, so a short newcomer is not
    /// queued behind a long prompt (where calls pack runs the size of the whole prompt), ties to the seat seated first. A seat whose chunk the card's room holds keeps its place here and is held out by the planner
    /// ([`Self::held_seats`]); a seat waiting after a refused chunk ([`Seat::waits_busy`]) is not in the order, nor is one
    /// a picture of whose prompt the tower has not read ([`Self::window_turn`]).
    fn prefill_order(&self) -> Vec<usize> {
        self.slice_order(|seat| !seat.waits_for_a_picture())
    }

    /// [`Self::prefill_order`]'s rule over the seats still prefilling that `takes` names.
    fn slice_order(&self, takes: impl Fn(&Seat<R>) -> bool) -> Vec<usize> {
        let mut prefilling: Vec<(usize, usize, (usize, Instant))> = self
            .seated
            .iter()
            .enumerate()
            .filter(|(_, seat)| {
                seat.flight.is_generating()
                    && seat.flight.prefill_remaining() > 0
                    && !seat.waits_busy()
                    && takes(seat)
            })
            .map(|(index, seat)| {
                (
                    index,
                    seat.prefill_passed_over,
                    (
                        if self.rules.packed_runs.is_some() {
                            tenta_schedule::planner::prompt_size_class(seat.prompt.len()) as usize
                        } else {
                            seat.flight.prefill_remaining()
                        },
                        seat.arrived,
                    ),
                )
            })
            .collect();
        // the starved first, most passed over first, ties to the request that arrived first; then the
        // fewest prompt tokens left, or the size of the prompt where calls pack runs
        // ([`tenta_schedule::planner::prompt_size_class`]), ties to the request that arrived first
        prefilling.sort_by_key(|(index, passed_over, (remaining, arrived))| {
            if *passed_over >= PREFILL_STARVATION_SLICES {
                (0, std::cmp::Reverse(*passed_over), 0, *arrived, *index)
            } else {
                (1, std::cmp::Reverse(0), *remaining, *arrived, *index)
            }
        });
        prefilling.into_iter().map(|(index, _, _)| index).collect()
    }

    /// [`Self::count_passed_over`] for the seats a packed slice wrote, named by slot (a seat the
    /// slice abandoned has left `seated`, so its index no longer names it).
    fn count_passed_over_slots(&mut self, written: &[RequestSlotId]) {
        let indices: Vec<usize> = self
            .seated
            .iter()
            .enumerate()
            .filter(|(_, seat)| written.contains(&seat.flight.slot()))
            .map(|(index, _)| index)
            .collect();
        let passed = std::mem::take(&mut self.passed_by_refused);
        self.count_passed_over(&indices, &passed);
    }

    /// **The starvation guard's count after a slice that wrote the seats at `written`** (indices
    /// into `seated`): a seat still prefilling that the slice passed over for a
    /// request that arrived later counts one more, and every seat the slice wrote starts again from zero.
    ///
    /// Only a request that arrived **before** one the slice wrote counts it as passed over: the guard is
    /// against later, shorter arrivals holding an earlier prompt back. Prompts that wait together
    /// behind the one being written are not starved by it, and counting them made the guard share
    /// slices round-robin among equal prompts, which put every first token at the end (measured:
    /// seven simultaneous 2k prompts' mean time to first token 3.6 s -> 5.8 s).
    ///
    /// **And a seat seated before one the slice's call refused and abandoned** (`passed`, by request): the abandoned seat
    /// was written over it as much as a surviving one, so a stream of refused short arrivals never holds an earlier
    /// prompt back for good (the review of ead4ee887, its H1).
    fn count_passed_over(&mut self, written: &[usize], passed: &[RequestId]) {
        let came = |&index: &usize| Some((self.seated.get(index)?.arrived, index));
        let latest = written.iter().filter_map(came).max();
        if latest.is_none() && passed.is_empty() {
            return;
        }
        for (index, seat) in self.seated.iter_mut().enumerate() {
            if written.contains(&index) {
                seat.prefill_passed_over = 0;
            } else if (latest.is_some_and(|latest| (seat.arrived, index) < latest)
                || passed.contains(&seat.flight.request()))
                && seat.flight.prefill_remaining() > 0
            {
                seat.prefill_passed_over += 1;
            }
        }
    }

    /// **Which seat still prefilling takes the next slice, and which one a slice is handed on to**: the first of
    /// [`Self::slice_order`] that the card's room does not hold, so that what is priced here is what the next call begins
    /// with. `None` when no seat is prefilling; a seat with a picture left takes no chunk.
    fn prefill_choice(&self) -> Option<usize> {
        self.slice_order(|seat| seat.room_wait.is_none() && !seat.waits_for_a_picture())
            .into_iter()
            .next()
    }

    /// Swaps the prompt on `slot` out as one that gives way does ([`Self::a_prompt_gives_way`]), for a test of what else
    /// stands on it; answers whether it went.
    #[cfg(test)]
    pub(crate) fn swap_a_prompt_out_for_test(&mut self, runtime: &R, slot: u32) -> bool {
        let mut seats = self.seated.iter_mut();
        let Some(seat) = seats.find(|seat| seat.flight.slot().get() == slot) else {
            return false;
        };
        let written = seat.flight.pending_prefill().map(|own| own.first_position);
        let gone = written
            .is_some_and(|at| matches!(runtime.swap_out(seat.flight.slot(), at, true), Ok(true)));
        if gone {
            seat.swapped_at = Some(Instant::now());
        }
        gone
    }

    /// Moves every hold for another model's give `by` into the past, for a test of a hold that runs out its patience.
    #[cfg(test)]
    pub(crate) fn age_room_waits_for_test(&mut self, by: std::time::Duration) {
        for seat in &mut self.seated {
            if let Some(since) = seat.room_wait {
                seat.room_wait = Some(since.checked_sub(by).unwrap_or(since));
            }
        }
    }

    /// The next `most` chunks of the prompt the next slice begins with, as they would be offered now, for a test.
    #[cfg(test)]
    pub(crate) fn prompt_run_for_test(&self, most: usize) -> Vec<crate::execute::PrefillChunk> {
        let seat = self
            .prefill_choice()
            .and_then(|index| self.seated.get(index));
        let chunks = seat.map(|seat| next_chunks(seat, most)).unwrap_or_default();
        chunks.into_iter().map(|(_, chunk)| chunk).collect()
    }

    /// Whether a seat is held for another model's give now, for a test.
    #[cfg(test)]
    pub(crate) fn holds_a_seat_for_test(&self) -> bool {
        self.seated.iter().any(|seat| seat.room_wait.is_some())
    }

    /// When the earliest wait of a seat refused with no effect began, for a test of what begins a wait anew.
    #[cfg(test)]
    pub(crate) fn busy_since_for_test(&self) -> Option<Instant> {
        self.seated
            .iter()
            .filter_map(|seat| seat.step_busy.map(|busy| busy.since))
            .min()
    }

    /// **When the first seat waiting after a step the backend refused with no effect is asked again**, `None` while none
    /// waits: a caller that turns until its requests are answered sleeps to it on an idle turn rather than stopping.
    #[must_use]
    pub fn next_busy_retry(&self) -> Option<Instant> {
        self.seated
            .iter()
            .filter(|seat| seat.swapped_at.is_none())
            .filter_map(|seat| seat.step_busy.map(|busy| busy.retry_at))
            .min()
    }

    /// Turns until every seated request has its answer.
    ///
    /// A bound rather than a `loop`: a runtime whose flow never stops generating would otherwise
    /// spin here forever, and a serving core that can be made to spin by a backend is a serving
    /// core with a liveness bug rather than a backend with one. The bound is generous — it is not
    /// a token budget, which the flow already enforces — and crossing it is a refusal that names
    /// itself.
    pub fn run_to_completion(
        &mut self,
        runtime: &R,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<Vec<Turn>> {
        let mut turns = Vec::new();
        let ceiling = MAX_TURNS;
        while !self.seated.is_empty() {
            if turns.len() >= ceiling {
                return Err(ServingRefusal::SchedulerRefused {
                    subject: "the turn loop",
                    reason: format!("took {ceiling} turns without draining the seats"),
                });
            }
            let turn = self.advance(runtime, clock, audit)?;
            if turn == Turn::Idle {
                // a seat waiting after a step refused with no effect is asked again at its time, and one that is swapped out
                // after the least wait: its return may wait for a step of the device with nobody else seated
                let outside = self.swapped_out() > 0;
                let outside = outside.then(|| Instant::now() + STEP_BUSY_RETRY_LEAST);
                match self.next_busy_retry().or(outside) {
                    Some(at) => {
                        std::thread::sleep(at.saturating_duration_since(Instant::now()));
                        continue;
                    }
                    None => break,
                }
            }
            turns.push(turn);
        }
        Ok(turns)
    }

    /// The answers of every request that has finished, taken out of the driver.
    pub fn take_answers(&mut self) -> Vec<ServingAnswer> {
        std::mem::take(&mut self.finished)
    }

    /// The refusals of every request whose step failed, taken out of the driver.
    ///
    /// Each is paired with the request it belongs to, because that is the whole point of it being
    /// here rather than coming back from [`Self::advance`] as an `Err`: a caller holding several
    /// sockets has to write each refusal to the one client it is about.
    pub fn take_failures(&mut self) -> Vec<(RequestId, ServingRefusal)> {
        std::mem::take(&mut self.failures)
    }

    /// Which seats could share one kernel dispatch, as the grouping predicate answers.
    ///
    /// Carried out rather than acted on: this driver interleaves and does not fuse, and the
    /// grouping is the half of continuous batching that is decided even so. See this module's
    /// header for what fusing would need that does not exist.
    pub fn co_batchable(&self) -> ServingResult<Vec<Vec<WorkId>>> {
        let Some(batch) = &self.batch else {
            // One seat is not a batch, so there is nothing to group. An empty answer rather than a
            // group of one: "these could share a dispatch" is a claim about two things.
            return Ok(Vec::new());
        };
        batch
            .co_batchable()
            .map_err(|error| ServingRefusal::SchedulerRefused {
                subject: "the co-batching groups",
                reason: format!("{error:?}"),
            })
    }

    /// The active mask: one `Occupied` entry per request in flight, one `Vacant` per free slot.
    ///
    /// **This is the proof, not the report.** `BatchIndexBinding::build` validates every occupied
    /// entry against a live lease in the registry and every vacant one against a zeroization proof
    /// the registry actually holds, so a mask with two `Occupied` entries cannot be built unless
    /// two leases really are live on two different slots. A slot that has never been occupied has
    /// no proof on file and the binding refuses — which is why this answers a `ServingResult` and
    /// not an `Option`: "there is no proof yet" and "the mask is empty" are different sentences.
    pub fn active_mask(&self) -> ServingResult<BatchIndexBinding> {
        let mut entries = Vec::with_capacity(self.seats as usize);
        let mut occupied_index = 0u32;
        for slot in 0..self.seats {
            let identity = RequestSlotId::new(slot);
            let logical = BatchIndex::new(slot);
            let physical = BatchIndex::new(slot);
            match self
                .seated
                .iter()
                .find(|seat| seat.flight.slot() == identity)
            {
                Some(seat) => {
                    entries.push(BatchIndexEntry::Occupied(OccupiedBatchIndexEntry::of(
                        logical,
                        physical,
                        RequestSlotIndex::new(occupied_index),
                        &seat.lease,
                    )));
                    occupied_index += 1;
                }
                None => {
                    let generation = self.slots.generation_of(identity).map_err(|error| {
                        ServingRefusal::ExecutorRefused {
                            subject: "a slot's generation",
                            reason: format!("{error}"),
                        }
                    })?;
                    let proof = self
                        .slots
                        .zeroization_proof(identity)
                        .map_err(|error| ServingRefusal::ExecutorRefused {
                            subject: "a slot's zeroization proof",
                            reason: format!("{error}"),
                        })?
                        .cloned()
                        .ok_or(ServingRefusal::ExecutorRefused {
                            subject: "a slot's zeroization proof",
                            reason: format!(
                                "slot {slot} has never been occupied, so nothing has been \
                                 overwritten and there is no proof to present"
                            ),
                        })?;
                    entries.push(BatchIndexEntry::Vacant(VacantBatchIndexEntry::new(
                        logical,
                        physical,
                        ZeroedSlotBinding::new(identity, generation, proof),
                    )));
                }
            }
        }
        BatchIndexBinding::build(entries, &self.slots).map_err(|error| {
            ServingRefusal::ExecutorRefused {
                subject: "the batch index binding",
                reason: format!("{error}"),
            }
        })
    }

    /// The free seat that already holds the longest usable prefix of this prompt.
    ///
    /// **This is the whole of the choice `ADR-0009` adds, and its default is the old behaviour.**
    /// `FlowRuntime::reusable_prefix` answers zero unless the runtime keeps a residency record, the
    /// record was written by this same security context, and the shared prefix is at least one
    /// whole prefill chunk — so a stack with no residency picks the lowest free seat, exactly as
    /// [`Self::free_slot`] always did.
    ///
    /// Ties go to the lower seat, which keeps the choice a function of the prompt and the records
    /// rather than of the order the seats happened to be scanned in.
    fn warmest_slot(
        &self,
        runtime: &R,
        tenant: tenta_core_types::TenantId,
        context: tenta_core_types::SecurityContextId,
        tokens: &[u32],
        chunk_tokens: usize,
    ) -> ServingResult<RequestSlotId> {
        // **a request whose own import is in flight waits for it**, never seated elsewhere nor refused for the seat the
        // move holds (AMD's combined cell of 2026-11-17)
        if let Some(positions) = runtime.import_pending_for(context, tokens) {
            return Err(ServingRefusal::PrefixPrefetching { positions });
        }
        let mut best: Option<(RequestSlotId, usize, bool)> = None;
        for index in self.candidate_seats() {
            let identity = RequestSlotId::new(index);
            // a seat a tier move holds is the request's that asked for the move, once it lands
            if runtime.seat_moving(identity)
                || self
                    .seated
                    .iter()
                    .any(|seat| seat.flight.slot() == identity)
            {
                continue;
            }
            let reusable = runtime.reusable_prefix(identity, tenant, context, tokens, chunk_tokens);
            // **on a tie, a seat that holds no context** (AMD's rerun of 2026-11-17: a request that reused nothing was
            // put on the lowest seat, the 155K context it held parked synchronously, 19 s): another session's context
            // stays where it is
            let cold = !runtime.seat_holds_residency(identity);
            let better = match best {
                None => true,
                Some((_, held, held_cold)) => {
                    reusable > held || (reusable == held && cold && !held_cold)
                }
            };
            if better {
                best = Some((identity, reusable, cold));
            }
        }
        best.map(|(slot, ..)| slot)
            .ok_or(ServingRefusal::ConcurrencyNotDeclared {
                admitted: self.seats,
                asked: self.seats,
            })
    }

    /// **The seat ids a request may be put on**: every id below the declared count in the fixed
    /// model, the acquired ids on a backend that hands seats out on demand, in ascending order.
    fn candidate_seats(&self) -> Vec<u32> {
        if self.dynamic {
            self.acquired.iter().copied().collect()
        } else {
            (0..self.seats).collect()
        }
    }

    /// **Makes sure a seat nobody holds exists for the request about to be admitted.** The fixed
    /// model checks one is free. A backend that hands seats out on demand is asked for one when no
    /// acquired seat is idle (a seat that holds nothing goes back when its request ends), and its refusal —
    /// [`ServingRefusal::SeatPoolExhausted`] — is raised **before** the request is prepared, so a
    /// request that waits for a seat spends no quota while it waits.
    fn ensure_idle_seat(&mut self, runtime: &R) -> ServingResult<()> {
        if !self.dynamic {
            return self.free_slot(runtime).map(|_| ());
        }
        if self.free_slot(runtime).is_ok() {
            return Ok(());
        }
        self.ensure_new_seat(runtime)
    }

    /// **Takes one more seat from the backend** and adds it to the acquired set: the part of
    /// [`Self::ensure_idle_seat`] that sends words.
    fn ensure_new_seat(&mut self, runtime: &R) -> ServingResult<()> {
        // **The supply paces the supply words; it never refuses a seat** (AMD's two-model cell of 2026-11-20, the
        // coordinator's ruling: the figure is advisory by its contract). A zero supply used to be answered here as the
        // id range spent, with no `acquire_seat` sent: under one byte budget a zero supply is BYTES (the 27B held 5 of
        // 128 ids), the room road is not taken for ids, and a request waited 21 s on the pool's drain with room standing
        // on the card. So the word is always sent, and its own answer names the pool that is short (ids, state pages,
        // blocks), which is what the room road reads. One read covers the seats it counts: each acquire spends one of
        // the credit and the supply is read again when the credit is spent or a seat has gone back, so a burst of
        // eight sends one supply word, not eight; a zero supply is credit for the one word that asks.
        if self.supply_credit == 0 {
            self.supply_credit = runtime
                .seat_supply()
                .map_or(u64::MAX, |supply| supply.free_seats.max(1));
        }
        self.supply_credit = self.supply_credit.saturating_sub(1);
        let slot = runtime.acquire_seat()?;
        if slot.get() >= self.seats {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "acquiring a seat",
                reason: format!(
                    "the backend handed out seat {} beside an id range of {}",
                    slot.get(),
                    self.seats
                ),
            });
        }
        self.acquired.insert(slot.get());
        Ok(())
    }

    /// **Gives back every acquired seat nobody holds that keeps nothing worth reusing** (ADR-0067):
    /// an idle server holds no seat, and a hybrid model's state pages go back to the pool. A seat
    /// the backend refuses to retire (it still holds blocks) stays acquired and is asked again.
    /// **[`Self::retire_cold_seats`] for a model with nothing seated** (the review of 6c96e1b6e: an idle seat given back
    /// for another model's want is cut, not retired, and its state page stayed until this model's driver took a turn,
    /// which an idle model never does): the serve round calls it after an idle model gave room, so the records of the
    /// seats it emptied go back to the device's budget at once.
    pub fn retire_idle_seats(&mut self, runtime: &R) {
        self.retire_cold_seats(runtime);
    }

    fn retire_cold_seats(&mut self, runtime: &R) {
        if !self.dynamic {
            return;
        }
        let cold: Vec<u32> = self
            .acquired
            .iter()
            .copied()
            .filter(|id| {
                let identity = RequestSlotId::new(*id);
                !self.encoder_kept.contains(id)
                    && !runtime.seat_moving(identity)
                    && !self
                        .seated
                        .iter()
                        .any(|seat| seat.flight.slot() == identity)
                    && !runtime.seat_holds_residency(identity)
            })
            .collect();
        for id in cold {
            if runtime.retire_seat(RequestSlotId::new(id)).is_ok() {
                self.supply_credit = 0;
                self.acquired.remove(&id);
            }
        }
    }

    /// **The seated requests' seats, the one whose request last emitted longest ago first** (AMD's order of 2026-11-17: a
    /// spill for another model takes the least recently used live seat, never the long request decoding now).
    fn live_by_last_use(&self) -> Vec<RequestSlotId> {
        let mut seats: Vec<(Instant, RequestSlotId)> = self
            .seated
            .iter()
            .map(|seat| (seat.timeline.last_emitted_at(), seat.flight.slot()))
            .collect();
        seats.sort();
        seats.into_iter().map(|(_, slot)| slot).collect()
    }

    /// The lowest slot nothing holds, or the refusal that names what the backend declared.
    fn free_slot(&self, runtime: &R) -> ServingResult<RequestSlotId> {
        for index in self.candidate_seats() {
            let identity = RequestSlotId::new(index);
            // a seat a tier move holds is not free: it is the request's that asked for the move, once it lands
            if !runtime.seat_moving(identity)
                && !self
                    .seated
                    .iter()
                    .any(|seat| seat.flight.slot() == identity)
            {
                return Ok(identity);
            }
        }
        Err(ServingRefusal::ConcurrencyNotDeclared {
            admitted: self.seats,
            asked: self.seats,
        })
    }

    /// Closes every seat whose flow has stopped generating, one turn's worth.
    fn close_completed(
        &mut self,
        runtime: &R,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<Turn> {
        let Some(index) = self
            .seated
            .iter()
            .position(|seat| !seat.flight.is_generating())
        else {
            return Ok(Turn::Idle);
        };
        let Some(seat) = self.seated.get(index) else {
            return Ok(Turn::Idle);
        };
        let request = seat.flight.request();
        let slot = seat.flight.slot();
        let close = tenta_device::hot_trace::Span::start();
        let answered = self.close_seat(index, runtime, clock, audit);
        close.stop(tenta_device::hot_trace::Point::DriverClose);
        Ok(if answered? {
            Turn::Finished { request, slot }
        } else {
            Turn::Failed { request, slot }
        })
    }

    /// Finalizes one seat and gives its slot back through the whole lifecycle.
    ///
    /// `Revoking → Draining → Zeroizing → Released`, in that order and with no shortcut. The
    /// registry refuses the order itself — `release` will not move the generation on without the
    /// proof on file — so what this function contributes is the *drain*: the flow is finished and
    /// the answer is taken before the slot is revoked, which is what makes the completion fence
    /// true rather than asserted.
    ///
    /// **Answers whether the run was answered.** A close that refuses — the generation cannot be
    /// closed, or the live re-check at finalization refuses — is the request's failure and not the
    /// driver's: it goes to `failures`, the seat leaves the batch, its blocks and its promise go back
    /// and its slot goes through the whole lifecycle, exactly as [`Self::abandon_seat`] does. The
    /// version before returned the refusal as the driver's `Err` with the lease still held, and every
    /// later request placed on that slot was refused for the life of the process — a critic worked
    /// it out.
    fn close_seat(
        &mut self,
        index: usize,
        runtime: &R,
        clock: &dyn SecureClock,
        audit: &mut dyn AuditSink,
    ) -> ServingResult<bool> {
        if index >= self.seated.len() {
            return Err(ServingRefusal::SchedulerRefused {
                subject: "closing a seat",
                reason: "was given a seat index that is not seated".to_owned(),
            });
        }
        let mut seat = self.seated.remove(index);
        let request = seat.flight.request();
        let slot = seat.flight.slot();
        let work = seat.work.id();
        let mut timeline = seat.timeline.clone();
        let tenant = seat.context.tenant();
        let context = seat.context.id();
        let finished = match seat.flight.close_generation() {
            Ok(()) => self
                .entry
                .finish_generation(seat.flight, runtime, clock, audit, &mut timeline)
                .map(|mut answer| {
                    ServingEntry::divide_answer(&mut answer, seat.splitter);
                    answer
                }),
            Err(refusal) => Err(refusal),
        };
        let answer = match finished {
            Ok(answer) => answer,
            Err(refusal) => {
                // **A run that fails at its close is abandoned, not left open** — its seat and its
                // slot both. The same road as a refused step, in the same order.
                //
                // **The lease goes back whatever else refuses.** Leaving the batch can refuse, and
                // returning on it leaves the slot `Active` — which is the defect this arm exists to
                // fix. So the batch's refusal is held, the seat and the slot are given back, and it
                // is raised after.
                let left = self
                    .batch
                    .as_mut()
                    .map_or(Ok(()), |batch| batch.leave(work).map(|_| ()));
                let _gave_back = runtime.seat_abandoned(slot);
                let _images_back = runtime.release_images(slot);
                self.release_lease(&seat.lease, slot)?;
                self.retire_cold_seats(runtime);
                // **And the record goes in only once nothing else can refuse.** It used to be
                // pushed above, before two `?`: a slot that could not be released returned `Err`
                // to this request *and* left its refusal in `failures`, where the next request —
                // which this driver holds no connection for — drained it as its own. One outcome
                // per run, and it is decided here.
                //
                // A critic found the batch's held refusal still raised *after* the push, three
                // lines under this comment: the same double outcome, in the arm the fix was
                // written for. It is raised first now, and the record is the last thing that
                // happens on either road.
                left.map_err(|error| ServingRefusal::SchedulerRefused {
                    subject: "a seat whose close refused leaving the batch",
                    reason: format!("{error:?}"),
                })?;
                self.failures.push((request, refusal));
                return Ok(false);
            }
        };
        // **The residency, written here and only here.** `ADR-0009` point 2: a seat's region is
        // described only after a run finished cleanly, because a run that stopped part-way left it
        // in a state nothing can describe — and `FlowRuntime::open` has already forgotten whatever
        // this seat held before, so a request that never reaches this line leaves the seat cold.
        //
        // What the region holds is the prompt and what the run committed, **as far as the device wrote
        // it** — the runtime clamps this to the count the backend kept of its own writes. A run that
        // ends on `max_tokens` never feeds its last token and one that ends on the end of the sequence
        // does, so neither "every token" nor "every token but the last" is right for both; step
        // eighteen wrote the second here and a critic showed it one short on every end-of-sequence
        // run. The count is the backend's, the one place that sees every write.
        let mut held = seat.prompt;
        held.extend_from_slice(answer.committed_tokens());
        let wrote = seat.writing.whole(Instant::now());
        self.turns
            .ended
            .note(answer.committed_tokens().len(), wrote);
        runtime.note_seat_residency(slot, tenant, context, held);
        if answer.capacity_stop().is_some() {
            self.preemption.capacity_stops = self.preemption.capacity_stops.saturating_add(1);
        }

        // Held rather than raised, for the reason the failed close above holds it: a refusal here
        // used to return with the answer already published and the slot never released.
        let left = self
            .batch
            .as_mut()
            .map_or(Ok(()), |batch| batch.leave(work).map(|_| ()));

        // The lifecycle, in the order `CLAUDE.md` writes it. The lease is presented to `revoke`
        // rather than the slot identity, which is what stops a stale holder driving a *new*
        // occupant into `Revoking`. The images' cross region goes back first, best effort.
        let _images_back = runtime.release_images(slot);
        self.release_lease(&seat.lease, slot)?;
        self.retire_cold_seats(runtime);
        left.map_err(|error| ServingRefusal::SchedulerRefused {
            subject: "a seat leaving the batch",
            reason: format!("{error:?}"),
        })?;
        // **Published last, for the same reason the failure above is recorded last.** The answer
        // stood on `finished` before both `?` above: a slot that failed to release returned `Err`
        // for this request and left its answer in the list, and the next request through this
        // driver took it — somebody else's completion, handed over as an answer.
        self.finished.push(answer);
        Ok(true)
    }

    /// **Ends every seated request whose client has gone**, through the same lifecycle a refused
    /// step takes, and says so in the log.
    ///
    /// A request that refused part-way leaves its region in a state nothing can describe, so its
    /// seat is released and no prefix is kept (`ADR-0009`). The refusal recorded for it is
    /// [`ServingRefusal::ClientDeparted`], which the serving loop writes to nobody.
    fn cancel_departed(&mut self, runtime: &R) -> ServingResult<()> {
        let mut index = 0;
        while index < self.seated.len() {
            let gone = self
                .seated
                .get_mut(index)
                .is_some_and(|seat| seat.flight.is_generating() && seat.transport.peer_gone());
            if !gone {
                index += 1;
                continue;
            }
            let (request, generated) = self
                .seated
                .get(index)
                .map(|seat| (seat.flight.request(), seat.flight.committed_tokens()))
                .ok_or(ServingRefusal::SchedulerRefused {
                    subject: "cancelling a departed client",
                    reason: "named a seat that left".to_owned(),
                })?;
            eprintln!(
                "tenta serve request={} cancelled=client_disconnected generated_tokens={generated}",
                request.get()
            );
            self.abandon_seat(
                index,
                request,
                ServingRefusal::ClientDeparted {
                    during: "before the answer was done",
                },
                runtime,
            )?;
        }
        Ok(())
    }

    /// Gives up one seat whose step refused, and gives its slot back through the whole lifecycle.
    ///
    /// The difference from [`Self::close_seat`] is the whole of why it is a second function: no
    /// `finish_generation`. Steps 24 to 26 turn a completed run into an answer, and a run that
    /// stopped part-way through a step did not complete — pushing one onto `finished` would put a
    /// value that reads like an answer in the list a caller writes answers out of.
    ///
    /// `close_generation` is still attempted, because the flow is holding a generation open and the
    /// registry underneath it should not be left thinking otherwise; its own refusal is discarded
    /// rather than returned, because the refusal that matters is the one the step gave and a second
    /// one raised while tidying up would hide it. The slot lifecycle is **not** best-effort: a slot
    /// that cannot be drained, fenced, zeroized and released is a registry this driver can no longer
    /// tell the truth about, and that is an `Err` for the driver rather than a refusal for a client.
    fn abandon_seat(
        &mut self,
        index: usize,
        request: RequestId,
        refusal: ServingRefusal,
        runtime: &R,
    ) -> ServingResult<()> {
        if index >= self.seated.len() {
            return Err(ServingRefusal::SchedulerRefused {
                subject: "abandoning a seat",
                reason: "was given a seat index that is not seated".to_owned(),
            });
        }
        let mut seat = self.seated.remove(index);
        let _ended = seat.flight.close_generation();
        let slot = seat.flight.slot();
        let work = seat.work.id();

        // Held for the same reason as the two closes: the slot goes back before anything else may
        // refuse.
        let left = self
            .batch
            .as_mut()
            .map_or(Ok(()), |batch| batch.leave(work).map(|_| ()));

        // Before the lease goes, so the slot is not handed to another request while its region
        // still holds this one's blocks — and **best effort**: a give-back that fails is a second
        // fault, and propagating it here, before `release_lease`, left the slot `Active` for the
        // life of the process. The request has already failed and says so.
        let _gave_back = runtime.seat_abandoned(slot);
        let _images_back = runtime.release_images(slot);
        self.release_lease(&seat.lease, slot)?;
        self.retire_cold_seats(runtime);
        // Recorded once the lifecycle is done **and the batch's own refusal has been raised**, so
        // neither a slot that cannot be released nor a batch that cannot be left strands this
        // request's refusal for the next one to drain as its own.
        left.map_err(|error| ServingRefusal::SchedulerRefused {
            subject: "a failed seat leaving the batch",
            reason: format!("{error:?}"),
        })?;
        seat.flight.let_go();
        self.failures.push((request, refusal));
        Ok(())
    }

    /// The `WorkItem` of chapter 23, field for field, for one seated request.
    fn work_item(
        &mut self,
        context: &SecurityContext,
        request: RequestId,
        clock: &dyn SecureClock,
    ) -> ServingResult<WorkItem> {
        let identity =
            WorkId::new(self.next_work).map_err(|error| ServingRefusal::SchedulerRefused {
                subject: "a work identity",
                reason: format!("{error:?}"),
            })?;
        self.next_work = self.next_work.saturating_add(1);
        let attempt = self.next_attempt;
        self.next_attempt = self.next_attempt.saturating_add(1);

        let Some(now) = clock.now() else {
            return Err(ServingRefusal::PolicySourceUnreachable {
                subject: "secure time",
            });
        };
        let authority = self.entry.gate().authority_for(context.id())?;
        let admission = authority
            .admit(
                clock,
                AdmissionRequest {
                    context: context.id(),
                    operation: AuthorizedOperationKind::StepCommit,
                    subject: AdmissionSubject::Request {
                        request,
                        tenant: context.tenant(),
                        security_context: context.id(),
                    },
                    attempt: OperationAttemptId::new(attempt).map_err(|error| {
                        ServingRefusal::ExecutorRefused {
                            subject: "an operation attempt identity",
                            reason: format!("{error}"),
                        }
                    })?,
                    idempotency_key: OperationIdempotencyKey::new(digest(
                        "scheduler-admission",
                        attempt,
                    )?),
                    payload_hash: digest("scheduler-work", attempt)?,
                    expires_at: now,
                },
            )
            .map_err(ServingRefusal::from)?;

        let placement =
            PlacementConstraints::on(BTreeSet::from([device_identity()?])).map_err(|error| {
                ServingRefusal::SchedulerRefused {
                    subject: "the placement",
                    reason: format!("{error:?}"),
                }
            })?;
        let reservation = {
            let entries: Vec<(tenta_request_runtime::reservation::ReservationKind, u64)> =
                tenta_request_runtime::reservation::ReservationKind::ALL
                    .iter()
                    .map(|kind| (*kind, RESERVED_UNITS))
                    .collect();
            let mut ledger = BudgetLedger::declared(&entries).map_err(|error| {
                ServingRefusal::SchedulerRefused {
                    subject: "the budget ledger",
                    reason: format!("{error:?}"),
                }
            })?;
            let asked =
                BudgetRequest::of(&entries).map_err(|error| ServingRefusal::SchedulerRefused {
                    subject: "the budget request",
                    reason: format!("{error:?}"),
                })?;
            ledger
                .reserve(&asked)
                .map_err(|error| ServingRefusal::SchedulerRefused {
                    subject: "the reservation",
                    reason: format!("{error:?}"),
                })?
        };
        Ok(WorkItem::admitted(
            identity,
            admission,
            RegionId::new(0),
            Vec::new(),
            LatencyClass::Interactive,
            None,
            Priority::new(1),
            placement,
            reservation,
        ))
    }
}

/// How many units of every reservation kind a seat asks for.
///
/// One ledger per seat and the same amount on every kind, because this composition has no cost
/// model yet: `TF-P02-020`'s `CostEstimate` is a distribution over thirteen axes and filling it
/// with numbers nobody measured would be worse than filling it with one number that is visibly a
/// placeholder. What the amount *does* decide is real — `SchedulingContext::bind` compares the
/// memory kind against the device's free memory — so it is deliberately far below
/// [`DECLARED_FREE_MEMORY`].
const RESERVED_UNITS: u64 = 1 << 20;

/// The ceiling on turns in [`ConcurrentServing::run_to_completion`].
const MAX_TURNS: usize = 1 << 20;

/// **What `flight`'s next prompt chunk does about the card's room** ([`FlowRuntime::prompt_chunk_room`]): asked with the
/// chunk's end, or the end of the run it leads (`run_end`), and the end of the chunk after it, so the want is said a chunk
/// early. [`ChunkRoom::Go`] once the prompt is written.
fn chunk_room_of<R: FlowRuntime>(
    runtime: &R,
    flight: &InFlightGeneration<R>,
    run_end: usize,
    (say, held): (bool, bool),
) -> ChunkRoom {
    let Some(pending) = flight.pending_prefill() else {
        return ChunkRoom::Go;
    };
    let through = usize::try_from(pending.first_position)
        .unwrap_or(usize::MAX)
        .saturating_add(pending.tokens.len())
        .max(run_end);
    let end = usize::try_from(pending.prompt_end)
        .unwrap_or(usize::MAX)
        .max(through);
    let ahead = through
        .saturating_add(flight.prefill_chunk_tokens())
        .min(end);
    runtime.prompt_chunk_room(flight.slot(), through, ahead, (say, held))
}

/// **What a seat does with its chunk's answer about the card's room** (the idle-before-live order, the coordinator's
/// conditions of 2026-11-21, both roads: `answer` is [`ChunkRoom::Hold`] where a give named for its model's want is on its
/// way): a hold is made once (said once, `room_wait what=swap|prompt-chunk road=cross-model`, counted in `room_waits`)
/// and lasts at most [`crate::execute::ROOM_MOVE_PATIENCE`] from its own start (the review of 686098155, its M1: a hold
/// renewed by every give had no bound); a hold that ran out its patience is spent for the seat's phase, and the seat
/// gives as before ([`ChunkRoom::Go`]): by design one hold a phase, so a prompt whose hold ran out is not held again
/// while it writes, nor a decoding seat until its top-up succeeds (the review of 71f5e223e, its L2). Any other answer ends a
/// hold. Answers what the seat does.
fn note_room_answer<R: FlowRuntime>(
    seat: &mut Seat<R>,
    answer: ChunkRoom,
    room_waits: &mut u64,
) -> ChunkRoom {
    let prefilling = seat.flight.prefill_remaining() > 0;
    if answer != ChunkRoom::Hold {
        seat.room_wait = None;
        return answer;
    }
    if seat.room_wait_spent == Some(prefilling) {
        return ChunkRoom::Go;
    }
    match seat.room_wait {
        None => {
            seat.room_wait = Some(Instant::now());
            *room_waits = room_waits.saturating_add(1);
            eprintln!(
                "tenta serve room_wait what={} road=cross-model slot={}",
                if prefilling { "prompt-chunk" } else { "swap" },
                seat.flight.slot().get()
            );
            ChunkRoom::Hold
        }
        Some(since) if since.elapsed() >= crate::execute::ROOM_MOVE_PATIENCE => {
            seat.room_wait = None;
            seat.room_wait_spent = Some(prefilling);
            ChunkRoom::Go
        }
        Some(_) => ChunkRoom::Hold,
    }
}

/// **`seat`'s share of a slice**: chunk after chunk, at least one unless its first is held, until the prompt is written
/// or the slice's `hold` is spent ([`tenta_schedule::planner::Slice::spent`], by the wall clock as before). `price` records every chunk it runs, which
/// [`tenta_schedule::planner::ObservedCost::fits`] prices the next prompt by. Before every chunk, the first included, the card's room is asked
/// ([`chunk_room_of`], the idle-before-live order, road B): a chunk held for another model's give waits at the
/// boundary, and a want said a chunk early ends the seat's slice after this chunk. **Where `gap` is kept and a decode
/// round is due before a chunk like the last one** ([`GapClock::due`]), the seat's share pauses. Answers the chunks it
/// committed, the prompt tokens left and whether it paused.
fn prefill_for<R: FlowRuntime>(
    runtime: &R,
    seat: &mut Seat<R>,
    room_waits: &mut u64,
    (hold, gap): (tenta_schedule::planner::Slice, Option<GapClock>),
    price: &mut tenta_schedule::planner::ObservedCost,
    lines: Option<&tenta_execution_artifact::pass_cost::PassCostRow>,
) -> (usize, ServingResult<usize>, bool) {
    let mut committed = 0_usize;
    loop {
        let held = seat.room_wait.is_some();
        let room = note_room_answer(
            seat,
            chunk_room_of(runtime, &seat.flight, 0, (true, held)),
            room_waits,
        );
        if room == ChunkRoom::Hold {
            return (committed, Ok(seat.flight.prefill_remaining()), false);
        }
        let flight = &mut seat.flight;
        // **the chunk is timed by the clock the slice is timed by** (a fixture's virtual time where it keeps one): read
        // off the wall clock, a slice opened on the virtual clock priced its chunks and its end by the host's load
        let chunk = slice_now(runtime);
        let before = flight.prefill_remaining();
        let remaining = match flight.prefill_slice(1) {
            Ok(remaining) => remaining,
            Err(refusal) => return (committed, Err(refusal), false),
        };
        committed += 1;
        let took = slice_now(runtime).saturating_duration_since(chunk);
        let rows = before.saturating_sub(remaining);
        price.observe(rows, took);
        if let Some(row) = lines {
            let end = (seat.prompt.len() as u64).saturating_sub(remaining as u64);
            if let Some(line) = pass_cost_line("lone", [(rows, end)], row, took) {
                eprintln!("{line}");
            }
        }
        let now = slice_now(runtime);
        if remaining == 0 || hold.spent(now) || room == ChunkRoom::EndSlice {
            return (committed, Ok(remaining), false);
        }
        if gap.is_some_and(|gap| gap.due(now, took)) {
            return (committed, Ok(remaining), true);
        }
    }
}

/// **What is left of `seat`'s prompt, as the hold prices it** ([`tenta_schedule::planner::prompt_fits`], S6-1d): its
/// pinned chunks and tokens still to write, its chunk grid and its end.
fn prompt_left<R: FlowRuntime>(seat: &Seat<R>) -> tenta_schedule::planner::PromptLeft {
    tenta_schedule::planner::PromptLeft {
        chunks: seat.flight.prefill_chunks_remaining(),
        tokens: seat.flight.prefill_remaining(),
        grid: seat.flight.prefill_chunk_tokens(),
        end: seat.prompt.len() as u64,
    }
}

/// **The seats of a prompt call as the `packed-calls` diagnostic prints them**: each chunk's slot, its first position and
/// its rows, `slot@position+rows`, comma-separated in call order.
fn call_seats(chunks: &[crate::execute::PrefillChunk]) -> String {
    chunks
        .iter()
        .map(|chunk| {
            format!(
                "{}@{}+{}",
                chunk.slot.get(),
                chunk.first_position,
                chunk.tokens.len()
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// **The `pass_cost` line of one prompt call** (ADR-0069 step 6, slice S6-1d, the coordinator's D4: the observed cost
/// stays the check beside a stated row): its chunks (each its rows and the position one past its last row), what the
/// backend's row states the call costs ([`tenta_execution_artifact::pass_cost::PassCostRow::prompt_call`]) and what it took, and
/// `off_pct`, the stated figure's distance from what ran (a row more than 25 % off is the backend's to fix, said,
/// never re-fitted here). `None` for no chunks or a row that prices nothing.
pub(crate) fn pass_cost_line(
    road: &str,
    chunks: impl IntoIterator<Item = (usize, u64)>,
    row: &tenta_execution_artifact::pass_cost::PassCostRow,
    took: std::time::Duration,
) -> Option<String> {
    let chunks: Vec<(usize, u64)> = chunks.into_iter().collect();
    let stated = row.prompt_call(chunks.iter().copied())?;
    let rows: usize = chunks.iter().map(|(rows, _)| rows).sum();
    let context = chunks.iter().map(|(_, end)| *end).max().unwrap_or(0);
    let (stated_ms, took_ms) = (stated.as_secs_f64() * 1000.0, took.as_secs_f64() * 1000.0);
    let off_pct = if took_ms > 0.0 {
        (stated_ms - took_ms) / took_ms * 100.0
    } else {
        0.0
    };
    Some(format!(
        "tenta serve pass_cost word=prompt road={road} chunks={} rows={rows} context={context} stated_ms={stated_ms:.3} \
         took_ms={took_ms:.3} off_pct={off_pct:.1}",
        chunks.len()
    ))
}

/// **What the seats of one batched prefill call did when they took their chunks**
/// ([`ConcurrentServing::claim_call`]).
#[derive(Default)]
struct ClaimedCall {
    /// The prompt tokens the seats that took their chunks wrote.
    tokens: usize,
    /// The prompt tokens the call's head seat has left, when it took its chunk.
    head_remaining: Option<usize>,
    /// The last seat that took its chunk.
    last: Option<Turn>,
    /// The first seat whose own prefill was refused, abandoned.
    failed: Option<Turn>,
    /// **The call was the last segment of a held cut** (ABI 80, ABI 82): its time is that segment's, not its chunks',
    /// so it prices nothing ([`ConcurrentServing::after_call`]). Priced, a 512-row chunk's last segment of a few layers
    /// read as a chunk a fraction of its cost, and the rows a packed call carries beside decoders
    /// (`packed_rows_while_decoders_wait`) grew past one chunk on a backend that runs such a call whole.
    segment: bool,
    /// How many of the call's chunks were asked for: all of them, but where a decode round came first
    /// ([`ConcurrentServing::claim_call`]).
    taken: usize,
}

/// The share policy the scheduler judges seats under, declared from the tenants this deployment
/// actually serves.
///
/// **The tenant list comes from the governor and not from a constant**, for the same reason the
/// seat count comes from the backend: `TenantGovernor::admit` already refuses a tenant with no
/// policy record, so the set of tenants that can hold a seat is a set this deployment has already
/// written down. A second list here would be a second place to keep in agreement by hand, and the
/// disagreement would show up as `SchedulerRefusal::UnknownTenant` on a request that was otherwise
/// perfectly admissible.
///
/// The floor is `LoadShare::NONE`, and that is a statement rather than an omission: a floor is what
/// makes a tenant *starved* and therefore untouchable by a higher-priority neighbour, and a
/// deployment that has not decided how much of the device each tenant is guaranteed has not decided
/// it. Every tenant is weighted one, so the deficit still moves grants between them — which is what
/// makes the alternation in `two_requests_are_in_flight_at_once_and_the_scheduler_alternates_them`
/// a fairness answer as well as an objective one.
fn fairness_policy(entry: &ServingEntry) -> ServingResult<FairnessPolicy> {
    let weights: Vec<(tenta_core_types::TenantId, u32)> = entry
        .governor()
        .tenants()
        .into_iter()
        .map(|tenant| (tenant, 1))
        .collect();
    FairnessPolicy::declared(&weights, LoadShare::NONE).map_err(|error| {
        ServingRefusal::SchedulerRefused {
            subject: "the fairness policy",
            reason: format!("{error:?}"),
        }
    })
}

/// The objective every seat of this composition is scored under.
///
/// Ten weights, all declared, because `ObjectiveWeights::declared` refuses a partial set: a
/// dimension nobody weighted would be weighted zero by omission, and a dimension weighted zero by
/// omission is a dimension that silently stopped mattering. They are equal at one for the same
/// reason [`RESERVED_UNITS`] is one number: this composition measures none of the ten yet, and a
/// weighting invented to look considered would be a claim about a tuning that never happened.
fn default_weights() -> ServingResult<ObjectiveWeights> {
    let entries: Vec<(ObjectiveDimension, u32)> = ObjectiveDimension::ALL
        .iter()
        .map(|dimension| (*dimension, 1))
        .collect();
    ObjectiveWeights::declared(ObjectiveWeightsVersion::new(1), &entries).map_err(|error| {
        ServingRefusal::SchedulerRefused {
            subject: "the objective weights",
            reason: format!("{error:?}"),
        }
    })
}

/// What one seat is worth on the nine dimensions the caller fills.
///
/// The tenth, `Fairness`, is refused here and filled by `OnlineScheduler::grant` from its own
/// ledger — a caller that could write its own fairness merit could write itself to the front of
/// the queue.
///
/// `Throughput` falls as a request generates, so a seat that has committed fewer tokens scores
/// higher and the grant alternates rather than starving the newcomer. That is a **policy**, stated
/// here in one line rather than emerging from an accident of ordering, and it is what
/// `two_requests_are_in_flight_at_once_and_the_scheduler_alternates_them` reads.
fn merits_of<R: FlowRuntime>(seat: &Seat<R>) -> ServingResult<PartialMerits> {
    let committed = u64::try_from(seat.flight.committed_tokens()).unwrap_or(u64::MAX);
    let throughput =
        CostUnits::new(u64::from(u16::MAX).saturating_sub(committed.min(u64::from(u16::MAX))));
    let entries = [
        (ObjectiveDimension::Throughput, throughput),
        (ObjectiveDimension::TimeToFirstToken, CostUnits::new(0)),
        (ObjectiveDimension::InterTokenLatency, CostUnits::new(0)),
        (ObjectiveDimension::Deadline, CostUnits::new(0)),
        (ObjectiveDimension::Memory, CostUnits::new(0)),
        (ObjectiveDimension::Energy, CostUnits::new(0)),
        (ObjectiveDimension::Device, CostUnits::new(0)),
        (ObjectiveDimension::Network, CostUnits::new(0)),
        (ObjectiveDimension::CacheLocality, CostUnits::new(0)),
    ];
    PartialMerits::measured(&entries).map_err(|error| ServingRefusal::SchedulerRefused {
        subject: "a candidate's merits",
        reason: format!("{error:?}"),
    })
}

/// The five dimensions two requests must agree on before one batch may hold both.
///
/// One key for every seat of this composition, and that is a true statement about it rather than a
/// shortcut: one resident model, one element type, no adapters, one state semantics and one
/// numerical plan is exactly what `ExecutorFlowRuntime` offers — `plan_variants` answers with a
/// single `PlanEpoch::initial()`. The moment a second variant exists this has to be read off the
/// flow's chosen plan, and `grouping_key_is_read_off_one_resident_plan` is the test that says so.
fn grouping_key() -> ServingResult<GroupingKey> {
    let layout = tenta_state::StateLayout::new(StateLayoutClass::Paged, 16).map_err(|error| {
        ServingRefusal::SchedulerRefused {
            subject: "the state layout of the grouping key",
            reason: format!("{error:?}"),
        }
    })?;
    Ok(GroupingKey::assembled(GroupingKeyDraft {
        model_version: digest("resident-model", 1)?,
        element_type: ElementType::Float(FloatType::new(RegisteredSemanticId::new(
            SemanticNamespace::new("tenta-serving").map_err(quant_refusal)?,
            SemanticName::new("resident-element").map_err(quant_refusal)?,
            SemanticVersion::new(1),
            digest("element-schema", 1)?,
        ))),
        adapter_set: digest("adapter-set", 0)?,
        state_semantics: StateSemanticsKey::of(
            StateKind::KvCache,
            StateEncodingPhase::InUse,
            layout,
        ),
        numerical_plan: digest("numerical-plan", 1)?,
    }))
}

/// One element-type refusal in this crate's vocabulary.
fn quant_refusal<E: std::fmt::Debug>(error: E) -> ServingRefusal {
    ServingRefusal::SchedulerRefused {
        subject: "the element type of the grouping key",
        reason: format!("{error:?}"),
    }
}

/// The one device this composition places work on.
fn device_identity() -> ServingResult<DeviceId> {
    DeviceId::new(SOLE_DEVICE).map_err(|error| ServingRefusal::SchedulerRefused {
        subject: "the device identity",
        reason: format!("{error:?}"),
    })
}

/// A content hash in a named domain, over one number.
///
/// Not a cryptographic commitment to anything: these are the *identities* the scheduler compares
/// for equality — an idempotency key, an adapter set that is empty, a numerical plan there is one
/// of. Where a hash has to commit to bytes somebody could change, the crate that owns those bytes
/// produces it; nothing here is that.
fn digest(domain: &str, value: u64) -> ServingResult<ContentHash> {
    let schema = SchemaId::new(domain, 1).map_err(|error| ServingRefusal::SchedulerRefused {
        subject: "a schema identity",
        reason: format!("{error:?}"),
    })?;
    let mut bytes = [0_u8; 32];
    bytes[..8].copy_from_slice(&value.to_be_bytes());
    Ok(ContentHash::new(schema, bytes))
}

/// **A seat's capacity cap, through the seat's own transport** (the review of 93be22159, its Medium): a cap that ends
/// the request commits what its stream still held in a flush, and that record goes to the client through the same
/// splitting transport its steps' records take, the reasoning split resumed and suspended as a step's is.
fn cap_the_seat<R: FlowRuntime>(seat: &mut Seat<R>, short: crate::ports::CapacityShort) {
    let state = seat
        .split
        .take()
        .unwrap_or_else(|| crate::transport::SplitState::new(seat.splitter.clone()));
    let mut split = crate::transport::SplittingTransport::resuming(seat.transport.as_mut(), state);
    {
        // stamped on the seat's timeline and timed as a step's fragments are (the review of 00a63877a, its Low 5)
        let mut measured =
            crate::transport::MeasuringTransport::around(&mut split, &mut seat.timeline);
        seat.flight
            .cap_for_capacity(short, &mut TimedTransport(&mut measured));
    }
    seat.split = Some(split.suspend());
}

/// **A transport that times what it sends**, for the diagnostic critical-path trace
/// (`tenta_device::hot_trace`, off unless asked for): the fragments a turn writes to its client.
struct TimedTransport<'a>(&'a mut dyn OutputTransport);

impl OutputTransport for TimedTransport<'_> {
    fn send(
        &mut self,
        delivery: &tenta_request_runtime::dispatch::Delivery,
    ) -> tenta_request_runtime::dispatch::DeliveryOutcome {
        let span = tenta_device::hot_trace::Span::start();
        let outcome = self.0.send(delivery);
        span.stop(tenta_device::hot_trace::Point::DriverTransport);
        outcome
    }
}

/// **Whether a decode round that ran `passes` device passes was walked seat by seat** (ADR-0062 amendment of
/// 2026-12-08): a round is one pass (its batch, its chained or verify round, one seat's own step) and at most one more
/// for a seat its batch did not carry; a round of more ran its seats' passes one after another.
const fn round_was_walked(passes: u64) -> bool {
    passes > 2
}

#[cfg(test)]
mod gap_yield_tests {
    use super::GapClock;
    use std::time::{Duration, Instant};

    /// **A packed call yields to a decode round only where the round leaves it more than its share** (TF-P02-141): a
    /// 125 ms gap beside rounds of 30 ms yields once the gap is spent (the Apple GPU's served burst of 2026-12-11), and
    /// not before; beside rounds of 68 ms (the GB10's Muse Glimmer decoder) a round leaves 57 ms and the share is 41, so
    /// it yields late in the gap and not right after a round; beside rounds of 79 ms it never yields.
    ///
    /// **Mutation.** Drop the second clause: the 79 ms case yields and fails. Take the round off what is left again: the
    /// 68 ms case yields right after a round.
    #[test]
    fn a_packed_call_yields_only_where_a_round_leaves_it_room() {
        let offer = Instant::now();
        let clock = |round_ms| GapClock {
            gap: Duration::from_millis(125),
            offer,
            segment: offer,
            round_cost: Duration::from_millis(round_ms),
            percent: tenta_schedule::planner::CUT_SHARE_PERCENT,
            written: Duration::ZERO,
            owed: Duration::ZERO,
        };
        let at = |ms| offer + Duration::from_millis(ms);
        assert!(
            !clock(30).yields_a_round(at(30), Duration::ZERO),
            "the gap leaves 95 ms"
        );
        assert!(
            !clock(30).yields_a_round(at(80), Duration::ZERO),
            "the gap leaves 45 ms"
        );
        assert!(
            clock(30).yields_a_round(at(105), Duration::ZERO),
            "the gap leaves 20 ms"
        );
        assert!(
            !clock(68).yields_a_round(at(68), Duration::ZERO),
            "the gap leaves 57 ms"
        );
        assert!(
            clock(68).yields_a_round(at(90), Duration::ZERO),
            "the gap leaves 35 ms"
        );
        // a round of 78 ms leaves the call 47 ms and its share is 46.8; one of 79 ms leaves 46 and the share is 47.4
        assert!(
            clock(78).yields_a_round(at(81), Duration::ZERO),
            "the gap leaves 44 ms"
        );
        assert!(
            !clock(79).yields_a_round(at(82), Duration::ZERO),
            "the share is more"
        );
    }
}

#[cfg(test)]
mod neighbour_tests {
    use super::{NeighbourStanding, neighbour_live};

    /// **A neighbour whose prompt pass is in flight keeps a waiting seat from the lone refusal** (the coordinator's rule
    /// of 2026-12-12): a prompt still being written by a seat that does not wait itself is live though it committed
    /// nothing within the patience; the same prompt seat waiting on its own refusal is not, nor is a seat that
    /// generates no more; a seat that progressed or whose wait is liftable is live as before.
    ///
    /// **Mutation.** Drop the prompt clause, or let a waiting prompt seat count: this fails.
    #[test]
    fn a_neighbours_prompt_pass_in_flight_keeps_a_waiting_seat_live() {
        let writing = NeighbourStanding {
            generating: true,
            writing_prompt: true,
            ..NeighbourStanding::default()
        };
        assert!(neighbour_live(writing), "a prompt pass in flight");
        assert!(
            !neighbour_live(NeighbourStanding {
                waiting: true,
                ..writing
            }),
            "a prompt seat that waits itself frees nothing"
        );
        assert!(!neighbour_live(NeighbourStanding {
            generating: false,
            ..writing
        }));
        let decoding = NeighbourStanding {
            generating: true,
            ..NeighbourStanding::default()
        };
        assert!(
            !neighbour_live(decoding),
            "a quiet decoder past the patience"
        );
        assert!(neighbour_live(NeighbourStanding {
            progressed: true,
            ..decoding
        }));
        assert!(neighbour_live(NeighbourStanding {
            liftable: true,
            waiting: true,
            ..decoding
        }));
    }
}
