// =============================================================================
// File: error.rs
// Description: Every refusal of the step-commit transaction.
// Example: store.commit(verified)? // Err(StepCommitRefusal::AnchorIsNotHead { .. })
// =============================================================================

use crate::identity::{OutputSequence, StatefulWorkloadKind, StepCommitId};
use crate::outbox::OutputAckCursor;
use crate::payload::{ListSubject, PayloadVariant, StepPositionAdvance};
use crate::resume::CheckpointKind;
use std::error::Error;
use std::fmt;
use tenta_core_types::{CoreError, RequestId, StateVersion, StepDurabilityClass, StepId};
use tenta_state::identity::StateId;

/// Every refusal this crate can produce.
///
/// There is no variant that means "probably fine". A transaction either verified or it did not, and
/// the one that did not says which of the checks it failed, because "the commit was rejected" is
/// not something an operator can act on.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StepCommitRefusal {
    Core(CoreError),
    State(Box<tenta_state::StateRefusal>),
    /// The authorization layer refused. Carried rather than flattened: whether a token was stale,
    /// revoked or for another body is `tenta-security`'s answer to give.
    Authorization(tenta_security::SecurityRefusal),

    /// An identity of zero. Zero is the vacant slot everywhere in this tree.
    ZeroIdentity {
        subject: &'static str,
    },
    /// A counter that has no successor.
    SequenceExhausted,

    // ---- envelope well-formedness ----
    /// A checkpoint of the wrong kind in a slot.
    CheckpointKindMismatch {
        expected: CheckpointKind,
        found: CheckpointKind,
    },
    /// A resume descriptor whose checkpoints belong to another workload than it declares.
    ResumeWorkloadMismatch {
        declared: StatefulWorkloadKind,
        checkpoints: StatefulWorkloadKind,
    },
    /// A maintenance payload with no transitions. Maintenance that changes nothing is not a step.
    MaintenanceWithoutTransitions,
    /// One state named twice in a list that is keyed by state.
    DuplicateStateInList {
        list: ListSubject,
        state: StateId,
    },
    /// An outbox record holding nothing. A step without emission says so with `output: None`.
    EmptyOutboxRecord,
    /// An outbox record that does not continue where the previous one stopped.
    OutboxSequenceGap {
        expected: OutputSequence,
        found: OutputSequence,
    },
    /// A replay descriptor with an input nobody filled in.
    ReplayDescriptorIncomplete {
        field: &'static str,
    },

    // ---- anchors ----
    /// A request nobody opened.
    UnknownRequest {
        request: RequestId,
    },
    /// A genesis anchor for a request that already has a head.
    GenesisWithExistingHead {
        head: StepCommitId,
    },
    /// A genesis anchor whose hash is not the request's immutable genesis record.
    GenesisHashMismatch,
    /// A genesis anchor naming another request.
    GenesisForAnotherRequest {
        expected: RequestId,
        found: RequestId,
    },
    /// A previous-commit anchor for a request with no head.
    PreviousAnchorWithoutHead,
    /// A previous-commit anchor naming a commit that is not the head.
    AnchorIsNotHead {
        expected: StepCommitId,
        found: StepCommitId,
    },
    /// A previous-commit anchor naming the head by identifier with the wrong hash.
    ///
    /// The one the card singles out: an identifier that matches is not an anchor, because the body
    /// behind an identifier can be a different body.
    AnchorHashMismatch {
        commit: StepCommitId,
    },
    /// A commit after a flush: a flush is a request's last commit (owner decision of 2026-11-20).
    CommitAfterFlush {
        flush: StepCommitId,
    },

    // ---- the conflict table ----
    /// A payload whose position advance is not the one its row of the table declares.
    PositionAdvanceMismatch {
        variant: PayloadVariant,
        expected: StepPositionAdvance,
        found: StepPositionAdvance,
    },
    /// A payload carrying a list its row forbids.
    ListForbidden {
        variant: PayloadVariant,
        list: ListSubject,
    },
    /// A maintenance payload with no transitions, seen at verification.
    ListRequired {
        variant: PayloadVariant,
        list: ListSubject,
    },
    /// A payload carrying output its row forbids.
    OutputForbidden {
        variant: PayloadVariant,
    },

    // ---- publications ----
    /// The commit's expected list is not what the durable submission intent recorded.
    ExpectedPublicationsDoNotMatchIntent,
    /// A request with no durable submission intent for this step.
    NoSubmissionIntent {
        request: RequestId,
        step: StepId,
    },
    /// A contract with no result.
    MissingPublicationResult {
        state: StateId,
    },
    /// A result with no contract.
    UnexpectedPublicationResult {
        state: StateId,
    },
    /// A result for a state other than the contract's.
    PublicationForAnotherState {
        expected: StateId,
        found: StateId,
    },
    /// A result whose expected version, writer epoch or error contract is not the contract's.
    PublicationDoesNotMatchContract {
        state: StateId,
    },
    /// A publication that did not move the version.
    PublicationDidNotAdvance {
        state: StateId,
        expected: StateVersion,
        published: StateVersion,
    },
    /// A published state with no recovery record.
    MissingRecoveryRecord {
        state: StateId,
    },

    // ---- safe point ----
    /// A safe point belonging to another request or another step.
    SafePointIsForAnotherStep {
        commit_request: RequestId,
        commit_step: StepId,
        point_request: RequestId,
        point_step: StepId,
    },
    /// A safe point whose workload is not the payload's.
    SafePointWorkloadMismatch {
        payload: StatefulWorkloadKind,
        point: StatefulWorkloadKind,
    },
    /// A safe point whose position advance is not the payload's.
    SafePointPositionMismatch {
        payload: StepPositionAdvance,
        point: StepPositionAdvance,
    },
    /// A safe point naming a version other than the one the commit published.
    SafePointVersionMismatch {
        state: StateId,
        published: StateVersion,
        point: StateVersion,
    },
    /// A safe point naming a lineage root other than the one the commit published.
    SafePointLineageMismatch {
        state: StateId,
    },
    /// A safe point naming a state the commit did not touch, or missing one it did.
    SafePointStateSetMismatch {
        state: StateId,
    },
    /// A safe point whose state set is a different length from the commit's.
    ///
    /// Separate from [`Self::SafePointStateSetMismatch`] because it must be returnable when no
    /// state can be named at all — a safe point with lineage roots and no publications is exactly
    /// that case, and a refusal that needs a `StateId` cannot be raised for it.
    SafePointStateSetSizeMismatch {
        subject: &'static str,
        expected: usize,
        found: usize,
    },
    /// A commit written under an epoch other than the one its durable intent was resolved under.
    CommitPlanEpochDoesNotMatchIntent {
        request: RequestId,
        step: StepId,
        intent: tenta_core_types::PlanEpoch,
        commit: tenta_core_types::PlanEpoch,
    },
    /// A safe point whose numerical fingerprint is not the one the commit's contents produce.
    SafePointFingerprintMismatch,
    /// A safe point pointing at a resume descriptor that is not the commit's.
    SafePointResumeMismatch,

    // ---- maintenance ----
    /// A transition prepared against a representation version the store no longer holds active.
    MaintenanceSourceNotActive {
        state: StateId,
        expected: tenta_core_types::StateVersion,
        active: Option<tenta_core_types::StateVersion>,
    },
    /// A transition prepared under a writer epoch an append has since moved past.
    MaintenanceSourceWriterEpochMoved {
        state: StateId,
        expected: tenta_core_types::WriterEpoch,
        active: tenta_core_types::WriterEpoch,
    },
    /// A transition whose source commit is not the commit's anchor and the head.
    MaintenanceSourceCommitMismatch {
        state: StateId,
    },
    /// A maintenance descriptor that does not defer to exactly the previous head's descriptor.
    ResumeChainBroken,
    /// A maintenance commit while a writer is in flight for one of the states it touches.
    MaintenanceWriterInFlight {
        state: StateId,
    },
    /// A maintenance commit whose payload and resume descriptor disagree about what it defers to.
    MaintenanceResumePayloadMismatch,

    // ---- durability ----
    /// A commit declaring a class other than the one pinned at admission.
    DurabilityClassMismatch {
        pinned: StepDurabilityClass,
        declared: StepDurabilityClass,
    },
    /// A resume that asks for a different class than the one pinned when the request was admitted.
    ///
    /// The class is pinned at admission and moves only through a `DurabilityTransitionCommit`.
    /// Reading the pinned value and continuing would hand a caller that asked for replication a
    /// weaker guarantee than it asked for, without a word — which is the one failure mode this
    /// refusal exists to make impossible. It is separate from [`Self::DurabilityClassMismatch`]
    /// because that one is about a *commit* declaring a class and this one is about *admission*.
    ResumeDurabilityClassMismatch {
        pinned: StepDurabilityClass,
        requested: StepDurabilityClass,
    },
    /// A transition whose direction is not strict against the class in the request record.
    DurabilityTransitionNotStrict {
        source: StepDurabilityClass,
        target: StepDurabilityClass,
    },
    /// An upgrade whose checkpoint is not durable in the class being upgraded to.
    UpgradeCheckpointNotDurableInTarget {
        target: StepDurabilityClass,
        durable_in: StepDurabilityClass,
    },
    /// An upgrade whose checkpoint belongs to another request or another head.
    UpgradeCheckpointDoesNotMatchRequest,
    /// A downgrade whose consent is for another request.
    ConsentForAnotherRequest {
        expected: RequestId,
        found: RequestId,
    },
    /// A downgrade whose consent was given under another service-level agreement version.
    ConsentSlaMismatch,
    /// A downgrade whose acknowledgement does not cover the whole committed outbox.
    DowngradeOutboxNotFullyAcknowledged {
        acknowledged: OutputAckCursor,
        committed_through: Option<OutputSequence>,
    },
    /// A `DurableReplicated` acknowledgement without a quorum. The replicated machine is
    /// `TF-P02-027`'s; what exists here is the refusal that stops a local store from claiming it.
    QuorumUnavailable,

    // ---- outbox ----
    /// An acknowledgement that goes backwards.
    AckCursorRetreated {
        from: OutputAckCursor,
        to: OutputAckCursor,
    },
    /// An acknowledgement of output that was never committed.
    AckBeyondCommittedOutput {
        acknowledged: OutputSequence,
        committed: Option<OutputSequence>,
    },

    // ---- store ----
    /// The same commit identifier with a different body.
    CommitConflict {
        id: StepCommitId,
    },
    /// A request opened twice.
    DuplicateRequest {
        request: RequestId,
    },
    /// The medium stopped here. The harness's fault injection, and what a dead process looks like
    /// from the caller's side.
    StoreInterrupted {
        after: usize,
    },
    /// A record whose checksum does not match its body.
    ChecksumMismatch,
    /// A record that stops before it ends.
    RecordTruncated {
        needed: usize,
        present: usize,
    },
    /// A record naming a variant this build does not know.
    UnknownVariant {
        subject: VariantSubject,
        code: u32,
    },
    // ---- consuming the admission token (TF-P02-018, realised in TF-P02-019) ----
    /// A step commit store that cannot say where the consumption of a token would be written.
    ///
    /// Fail-closed at the flow's first step rather than at its first crash: a flow over such a
    /// store would mint tokens it could never spend, which is exactly the defect the consumption
    /// path was built to close.
    ConsumptionHasNowhereToGo {
        store: String,
    },
    /// A token whose operation belongs to an authoritative store this flow does not own.
    ///
    /// Never spent somewhere else instead: a token consumed in the wrong ledger is a token
    /// recovery cannot find.
    ConsumptionHasNoStore {
        operation: tenta_security::AuthorizedOperationKind,
        store: &'static str,
    },

    // ---- submission intents and the resolver (TF-P02-017) ----
    /// An admission token offered for a second attempt.
    ///
    /// Kept as this crate's own sentence for a caller that reads the journal's history. The
    /// one-shot rule itself is `tenta_security::OperationStore`'s since 2026-08-25 and arrives as
    /// [`Self::Authorization`] carrying `SecurityRefusal::AdmissionAlreadyConsumed`.
    AdmissionAlreadyConsumed {
        intent: u64,
    },
    /// An attempt the journal does not have.
    UnknownIntent {
        intent: u64,
    },
    /// A transition that is not on the intent table.
    IllegalIntentTransition {
        intent: u64,
        from: crate::submission::IntentState,
        to: crate::submission::IntentState,
    },
    /// `Prepared` asked for without the snapshot it is defined by.
    PreparedWithoutSnapshot {
        intent: u64,
    },
    /// A snapshot short of a pin for a precondition.
    SnapshotMissingPin {
        state: u64,
    },
    /// An allocation the journal does not have.
    UnknownAllocation {
        intent: u64,
        ordinal: u32,
    },
    /// A key whose hash matches an entry whose fields do not.
    AllocationKeyCollision {
        intent: u64,
        ordinal: u32,
    },
    /// A transition that is not on the allocation table.
    IllegalAllocationTransition {
        intent: u64,
        ordinal: u32,
        from: crate::submission::AllocationState,
        to: crate::submission::AllocationState,
    },
    /// A tombstone offered for an allocation that is not being released.
    AllocationNotReleasing {
        intent: u64,
        ordinal: u32,
        state: crate::submission::AllocationState,
    },
    /// A release finished while an entry has no tombstone.
    AllocationWithoutTombstone {
        intent: u64,
        ordinal: u32,
    },
    /// An orphan release for an attempt that may have been dispatched.
    IntentMayHaveDispatched {
        intent: u64,
        state: crate::submission::IntentState,
    },
    /// A no-dispatch proof for another attempt.
    NoDispatchProofForAnotherAttempt {
        intent: u64,
    },
    /// The journal stopped here. The harness's fault injection.
    JournalInterrupted {
        after: usize,
        step: crate::submission::ResolverStep,
    },
    /// The journal's medium refused a write, so its maps and its bytes may no longer agree.
    ///
    /// Every later call is refused rather than answered: a record whose `publish` landed and whose
    /// `barrier` did not leaves a journal that would come back from the medium *ahead* of what this
    /// process believes, and answering from the process's copy would be answering from the half
    /// that is not authoritative.
    JournalMediumRefused {
        at: u64,
        medium: String,
    },

    /// A commit whose declared class needs a medium this store does not have.
    StoreCannotHoldClass {
        store: &'static str,
        class: StepDurabilityClass,
    },

    // ---- TF-P02-019: the flow that composes the three contracts above ----
    /// A named resource the request's context does not own or has no scope for.
    ResourceNotOwned {
        kind: &'static str,
        name: String,
    },
    /// Text the detokenizer released at the end of a run with no commit to carry it.
    HeldTextWithoutCommit {
        bytes: usize,
    },
    /// A refusal from `TF-P02-017`'s executor contracts.
    ///
    /// Carried as the refusal's own rendered text rather than as the value: `ExecutorRefusal` is
    /// `PartialEq` and not `Eq`, and this enum is `Eq`. Restating the executor's rules here so the
    /// value could be typed would be the duplication this tree keeps paying for, so what crosses
    /// the boundary is the executor's own sentence.
    Executor {
        refusal: String,
    },
    /// The executor's device or backend is lost or fenced (a plugin `DEVICE_LOST`, a lost worker or
    /// a poisoned lifecycle). Carried apart from [`Self::Executor`] so the HTTP layer can answer a
    /// server-side failure with a `5xx` instead of the client-error class a flow refusal gets
    /// (TF-P02-113). The text is the executor's own sentence, as for [`Self::Executor`].
    ExecutorDeviceLost {
        refusal: String,
    },
    /// **The executor refused the step with no effect** (an ordinary `BUSY`, ADR-0023: the backend answered it before
    /// anything of the step was written, the room the step needs short now): the flow closes the step's device work as
    /// done and abandons its attempt, so the same step may be asked again (the 3090's 12-client run of 2026-11-18: a
    /// decoding seat's step short of the pool's room had ended its request). The text is the executor's own sentence, as
    /// for [`Self::Executor`].
    ExecutorBusy {
        refusal: String,
    },
    /// **The executor cut the step short for want of room after it began** (a backend's `PARTIAL` whose reason record
    /// names a shortage or a wait for room): the seats the word named hold nothing of their requests any more, so the
    /// request is over, and asking it again is asking it for the first time. Carried apart from [`Self::Executor`] so
    /// the HTTP layer answers "not now" and never the client-error class a flow refusal gets. The text is the
    /// executor's own sentence, as for [`Self::Executor`].
    ExecutorCutForRoom {
        refusal: String,
    },
    /// A recovery that would redispatch an operation the backend's declaration does not allow to
    /// be replayed.
    RecoveryRedispatchNotPermitted {
        operation: tenta_executor::recovery::BackendOperationKind,
        decision: tenta_executor::recovery::RecoveryDecision,
    },
    /// A step name the flow table does not hold.
    UnknownFlowStep,
    /// A step the chapter numbers and this flow does not perform.
    FlowStepNotThisFlows {
        step: crate::step::FlowStep,
    },
    /// A step entered before one the chapter puts ahead of it.
    FlowStepOutOfOrder {
        step: crate::step::FlowStep,
        after: Option<crate::step::FlowStep>,
    },
    /// A request finishing with a step of this card's scope never entered.
    FlowStepMissing {
        step: crate::step::FlowStep,
    },
    /// A generation parameter outside the range the model's contract allows.
    GenerationParameterRefused {
        parameter: &'static str,
        reason: &'static str,
    },
    /// A prompt of no tokens, or one longer than the pinned context window.
    PromptLengthRefused {
        tokens: usize,
        limit: usize,
    },
    /// A version read after pinning that is not the version pinned.
    /// A prompt window policy the crate names and does not implement.
    ///
    /// A refusal rather than a quiet fallback onto a neighbouring policy: two policies sharing one
    /// arm answer a caller under a name that is not what happened.
    PromptWindowPolicyUnimplemented {
        policy: crate::intake::PromptWindowPolicy,
    },
    PinnedVersionChanged {
        subject: &'static str,
    },
    /// The durability class being chosen by step code rather than at admission.
    DurabilityIsPinnedAtAdmission,
    /// A reservation the flow needs and does not hold.
    ReservationMissing {
        kind: crate::reservation::ReservationKind,
    },
    /// A reservation taken twice.
    ReservationAlreadyHeld {
        kind: crate::reservation::ReservationKind,
    },
    /// A proposal that verification rejected reaching the commit.
    UnverifiedTokenReachedCommit {
        token: u64,
    },
    /// Text offered to the client for a sequence whose commit is not in the store.
    EmissionBeforeCommit {
        sequence: u64,
    },
    /// A rerun of a collection offering different evidence from the one already on file.
    TombstoneEvidenceConflict {
        intent: u64,
        ordinal: u32,
        recorded: crate::submission::LeaseReleaseEvidence,
        offered: crate::submission::LeaseReleaseEvidence,
    },
    /// A no-dispatch proof taken at or before a journal write that could have recorded a dispatch.
    NoDispatchProofIsStale {
        intent: u64,
        proof_position: u64,
        journal_position: u64,
    },
    /// A cursor that says the client took output the store cannot account for.
    AmbiguousAckCursor {
        request: RequestId,
        reported: u64,
    },
    /// Collecting an outbox record the class's acknowledgement has not made durable.
    OutboxGcBeforeDurableAck {
        sequence: u64,
        class: StepDurabilityClass,
    },
    /// Resuming from anything other than the last committed safe point.
    ResumeNotFromLastSafePoint {
        expected: u64,
        found: u64,
    },
    /// A recovered chain whose prompt commits do not fit the reopened flow's prefill geometry: the reusable
    /// prefix the reopen read (today's cache) cuts the prompt into other chunks than the run before the restart
    /// committed, so the chain cannot be resumed under it (the review of 3e6ef7a08, its Medium).
    RecoveredChainDisagrees {
        /// The prompt commits the chain holds.
        prefill_commits: usize,
        /// The commits past the prompt the chain holds.
        later_commits: usize,
        /// The chunks the reopened flow cuts the prompt into.
        expected_chunks: usize,
    },
    /// A prompt geometry pinned for a request whose chain already holds a commit cut under another one: the commits are
    /// positions under the geometry they were cut by, so it does not move.
    PromptGeometryPinned {
        request: RequestId,
    },
    /// A plan change published outside a committed safe point.
    PlanChangeOutsideSafePoint,
    /// Device work asked for against a slot lease taken under a plan epoch that has been superseded.
    ///
    /// A lease is not "slot seven", it is "slot seven at this generation for this request under
    /// **this plan epoch**". `CLAUDE.md` makes a new `PlanEpoch` a full rebind, so a lease minted
    /// under the previous one is not this request's lease any more — and running work on it would
    /// be running under a claim nothing re-established.
    SlotLeaseUnderSupersededPlanEpoch {
        lease: u64,
        plan: u64,
    },
    /// Work planned after the request was cancelled.
    CancelledFlowPlansNoNewWork,
    /// A pin released on something the contract does not accept as evidence.
    LeaseReleaseWithoutEvidence {
        event: &'static str,
    },
    /// The flow was asked to continue after it finished.
    FlowAlreadyFinished,
    /// A backend answer the flow cannot read.
    BackendAnswerRefused {
        reason: &'static str,
    },

    // ---- TF-P02-034: step 19, the ordered output transforms on the flow ----
    /// An answer from the step-19 transform layer the flow cannot act on.
    OutputTransformAnswerRefused {
        reason: &'static str,
    },
    /// A refusal from the step-19 transform layer, in its own words.
    ///
    /// Carried as text for the same reason [`Self::Executor`] is: the layer that produced it is
    /// not a dependency of this crate — it depends on this crate — so its error type has no name
    /// here, and restating its rules so that one could be typed would be the duplication this tree
    /// keeps paying for.
    OutputTransformRefused {
        refusal: String,
    },
    /// A token every transform of step 19 suppressed reaching the selection.
    ///
    /// Negative infinity is how a suppressed token is spelled, and a stage that wrote it said the
    /// token must not be produced. Committing it because a selection named it would publish the
    /// one answer the request's own constraints ruled out.
    SuppressedTokenSelected {
        token: u32,
    },
    /// A secure time earlier than the one the request has already decided against.
    ///
    /// The wall-clock budget and the expiry checks both read this clock. A clock that goes
    /// backwards would let an expired context become live again and a spent time budget become
    /// unspent, so it is refused rather than accepted as the newer reading.
    SecureClockWentBackwards {
        from: u64,
        to: u64,
    },

    // ---- TF-P02-019 round 4: the drain ----
    /// A drain that cannot reach its completion fence because the device still holds work.
    ///
    /// The count is the registry's, not a number this crate keeps beside it: it comes back from
    /// `SlotRegistry::observe_fence`, which is the call that refuses. A cancellation or a finish
    /// that reported a drained slot here would be claiming a fence nobody observed.
    DrainStillInFlight {
        in_flight: usize,
    },
    /// A completion reported for work this request never put in flight.
    ///
    /// The device's completion callback is the only thing that closes an opened piece of work, and
    /// one that arrives for nothing would drive the outstanding count below what the registry
    /// holds — after which a fence would be observed over work still running.
    NoWorkInFlight,
    /// A cancellation that reached the fence with attempts whose answer is still ambiguous.
    ///
    /// Ambiguous means the store cannot say whether the attempt ran. `TF-P02-016`'s journal
    /// refuses to release such an attempt's pins on any evidence at all, and this names the
    /// consequence rather than dropping it: the slot is drained, and those pins stay.
    AmbiguousAttemptsHoldTheirPins {
        attempts: usize,
    },
}

/// Which closed variant set was asked to read something it does not know.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VariantSubject {
    PayloadVariant,
    DurabilityClass,
    WorkloadKind,
    RecoveryRecord,
    PositionAdvance,
    CheckpointKind,
    AnchorKind,
    RecordKind,
}

impl VariantSubject {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PayloadVariant => "a payload variant",
            Self::DurabilityClass => "a durability class",
            Self::WorkloadKind => "a workload kind",
            Self::RecoveryRecord => "a recovery record",
            Self::PositionAdvance => "a position advance",
            Self::CheckpointKind => "a checkpoint kind",
            Self::AnchorKind => "an anchor kind",
            Self::RecordKind => "a record kind",
        }
    }
}

impl fmt::Display for VariantSubject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The result every fallible entry point of this crate returns.
pub type StepCommitResult<T> = Result<T, StepCommitRefusal>;

impl From<CoreError> for StepCommitRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl From<tenta_security::SecurityRefusal> for StepCommitRefusal {
    fn from(error: tenta_security::SecurityRefusal) -> Self {
        Self::Authorization(error)
    }
}

impl From<tenta_state::StateRefusal> for StepCommitRefusal {
    fn from(error: tenta_state::StateRefusal) -> Self {
        Self::State(Box::new(error))
    }
}

impl fmt::Display for StepCommitRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(error) => write!(formatter, "{error}"),
            Self::State(error) => write!(formatter, "{error}"),
            Self::Authorization(error) => write!(formatter, "{error}"),
            Self::ZeroIdentity { subject } => write!(formatter, "a {subject} of zero"),
            Self::SequenceExhausted => formatter.write_str("the sequence has no successor"),
            Self::CheckpointKindMismatch { expected, found } => write!(
                formatter,
                "the {expected} slot holds a {found} checkpoint"
            ),
            Self::ResumeWorkloadMismatch {
                declared,
                checkpoints,
            } => write!(
                formatter,
                "the descriptor declares {declared} and its checkpoints are {checkpoints}'"
            ),
            Self::MaintenanceWithoutTransitions => {
                formatter.write_str("maintenance that changes no representation is not a step")
            }
            Self::DuplicateStateInList { list, state } => write!(
                formatter,
                "{list} name state {} twice",
                state.get()
            ),
            Self::EmptyOutboxRecord => formatter
                .write_str("an empty outbox record; a step without emission carries no record"),
            Self::OutboxSequenceGap { expected, found } => write!(
                formatter,
                "the outbox continues at {} and {} was offered",
                expected.get(),
                found.get()
            ),
            Self::ReplayDescriptorIncomplete { field } => write!(
                formatter,
                "the replay descriptor has no {field}, so it does not describe a replay"
            ),
            Self::UnknownRequest { request } => {
                write!(formatter, "request {} was never opened", request.get())
            }
            Self::GenesisWithExistingHead { head } => write!(
                formatter,
                "a genesis anchor for a request whose head is commit {}",
                head.get()
            ),
            Self::GenesisHashMismatch => formatter
                .write_str("the genesis hash is not the one the request was admitted under"),
            Self::GenesisForAnotherRequest { expected, found } => write!(
                formatter,
                "a genesis of request {} on request {}",
                found.get(),
                expected.get()
            ),
            Self::PreviousAnchorWithoutHead => {
                formatter.write_str("an anchor to a previous commit on a request with no head")
            }
            Self::AnchorIsNotHead { expected, found } => write!(
                formatter,
                "the head is commit {} and the anchor names {}",
                expected.get(),
                found.get()
            ),
            Self::AnchorHashMismatch { commit } => write!(
                formatter,
                "the anchor names commit {} with a hash that is not that commit's",
                commit.get()
            ),
            Self::CommitAfterFlush { flush } => write!(
                formatter,
                "commit {} is a flush, a request's last commit, and nothing may follow it",
                flush.get()
            ),
            Self::PositionAdvanceMismatch {
                variant,
                expected,
                found,
            } => write!(
                formatter,
                "a {variant} payload is {expected} and this one is {found}"
            ),
            Self::ListForbidden { variant, list } => {
                write!(formatter, "a {variant} payload does not carry {list}")
            }
            Self::ListRequired { variant, list } => {
                write!(formatter, "a {variant} payload needs {list}")
            }
            Self::OutputForbidden { variant } => {
                write!(formatter, "a {variant} payload never carries output")
            }
            Self::ExpectedPublicationsDoNotMatchIntent => formatter.write_str(
                "the commit's expected publications are not the ones the submission intent recorded",
            ),
            Self::NoSubmissionIntent { request, step } => write!(
                formatter,
                "request {} step {} recorded no submission intent",
                request.get(),
                step.get()
            ),
            Self::MissingPublicationResult { state } => write!(
                formatter,
                "state {} was promised and not published",
                state.get()
            ),
            Self::UnexpectedPublicationResult { state } => write!(
                formatter,
                "state {} was published and not promised",
                state.get()
            ),
            Self::PublicationForAnotherState { expected, found } => write!(
                formatter,
                "a result for state {} where state {}'s belongs",
                found.get(),
                expected.get()
            ),
            Self::PublicationDoesNotMatchContract { state } => write!(
                formatter,
                "state {}'s result does not match the contract it answers",
                state.get()
            ),
            Self::PublicationDidNotAdvance {
                state,
                expected,
                published,
            } => write!(
                formatter,
                "state {} was at version {} and was published at {}",
                state.get(),
                expected.get(),
                published.get()
            ),
            Self::MissingRecoveryRecord { state } => write!(
                formatter,
                "state {} was published with no way to recover it",
                state.get()
            ),
            Self::SafePointIsForAnotherStep {
                commit_request,
                commit_step,
                point_request,
                point_step,
            } => write!(
                formatter,
                "a safe point of request {} step {} on a commit of request {} step {}",
                point_request.get(),
                point_step.get(),
                commit_request.get(),
                commit_step.get()
            ),
            Self::SafePointWorkloadMismatch { payload, point } => write!(
                formatter,
                "a {payload} payload under a {point} safe point"
            ),
            Self::SafePointPositionMismatch { payload, point } => write!(
                formatter,
                "the payload is {payload} and the safe point says {point}"
            ),
            Self::SafePointVersionMismatch {
                state,
                published,
                point,
            } => write!(
                formatter,
                "state {} was published at version {} and the safe point says {}",
                state.get(),
                published.get(),
                point.get()
            ),
            Self::SafePointLineageMismatch { state } => write!(
                formatter,
                "the safe point's lineage root for state {} is not the published one",
                state.get()
            ),
            Self::SafePointStateSetMismatch { state } => write!(
                formatter,
                "the safe point and the commit disagree about state {}",
                state.get()
            ),
            Self::SafePointStateSetSizeMismatch {
                subject,
                expected,
                found,
            } => write!(
                formatter,
                "the safe point lists {found} {subject} where the commit implies {expected}"
            ),
            Self::CommitPlanEpochDoesNotMatchIntent {
                request,
                step,
                intent,
                commit,
            } => write!(
                formatter,
                "request {} step {} was resolved under plan epoch {} and the commit names {}",
                request.get(),
                step.get(),
                intent.get(),
                commit.get()
            ),
            Self::SafePointFingerprintMismatch => formatter
                .write_str("the safe point's numerical fingerprint is not the commit's"),
            Self::SafePointResumeMismatch => {
                formatter.write_str("the safe point points at another resume descriptor")
            }
            Self::MaintenanceSourceNotActive {
                state,
                expected,
                active,
            } => write!(
                formatter,
                "state {} has active representation version {} and the transition was prepared \
                 against {}, so the maintenance aborts",
                state.get(),
                active.map_or_else(|| "none".to_owned(), |version| version.get().to_string()),
                expected.get()
            ),
            Self::MaintenanceSourceWriterEpochMoved {
                state,
                expected,
                active,
            } => write!(
                formatter,
                "state {} is on writer epoch {} and the transition was prepared under {}",
                state.get(),
                active.get(),
                expected.get()
            ),
            Self::MaintenanceSourceCommitMismatch { state } => write!(
                formatter,
                "state {}'s transition was prepared against another commit than the head",
                state.get()
            ),
            Self::ResumeChainBroken => formatter.write_str(
                "the maintenance descriptor does not defer to the descriptor of the head it left",
            ),
            Self::MaintenanceWriterInFlight { state } => write!(
                formatter,
                "state {} has a writer in flight, so this is not a gap between steps",
                state.get()
            ),
            Self::MaintenanceResumePayloadMismatch => formatter.write_str(
                "the maintenance payload and its resume descriptor defer to different descriptors",
            ),
            Self::DurabilityClassMismatch { pinned, declared } => write!(
                formatter,
                "the request is {pinned} and the commit declares {declared}"
            ),
            Self::ResumeDurabilityClassMismatch { pinned, requested } => write!(
                formatter,
                "the request was admitted as {pinned} and this resume asks for {requested}; only \
                 a durability transition commit moves the class"
            ),
            Self::DurabilityTransitionNotStrict { source, target } => write!(
                formatter,
                "a transition from {source} to {target} is not strict"
            ),
            Self::UpgradeCheckpointNotDurableInTarget { target, durable_in } => write!(
                formatter,
                "the upgrade targets {target} and its checkpoint is durable in {durable_in}"
            ),
            Self::UpgradeCheckpointDoesNotMatchRequest => formatter
                .write_str("the upgrade's checkpoint is not this request's at its current head"),
            Self::ConsentForAnotherRequest { expected, found } => write!(
                formatter,
                "consent for request {} on request {}",
                found.get(),
                expected.get()
            ),
            Self::ConsentSlaMismatch => {
                formatter.write_str("the consent was given under another sla version")
            }
            Self::DowngradeOutboxNotFullyAcknowledged {
                acknowledged,
                committed_through,
            } => match committed_through {
                Some(last) => write!(
                    formatter,
                    "the outbox is committed through {} and the client is {acknowledged}",
                    last.get()
                ),
                None => write!(
                    formatter,
                    "the outbox is empty and the client is {acknowledged}"
                ),
            },
            Self::QuorumUnavailable => formatter
                .write_str("a replicated acknowledgement needs a quorum and there is none here"),
            Self::AckCursorRetreated { from, to } => {
                write!(formatter, "the cursor is {from} and {to} was offered")
            }
            Self::AckBeyondCommittedOutput {
                acknowledged,
                committed,
            } => match committed {
                Some(last) => write!(
                    formatter,
                    "sequence {} was acknowledged and the outbox holds through {}",
                    acknowledged.get(),
                    last.get()
                ),
                None => write!(
                    formatter,
                    "sequence {} was acknowledged and the outbox is empty",
                    acknowledged.get()
                ),
            },
            Self::CommitConflict { id } => write!(
                formatter,
                "commit {} already exists with a different body",
                id.get()
            ),
            Self::DuplicateRequest { request } => {
                write!(formatter, "request {} is already open", request.get())
            }
            Self::StoreInterrupted { after } => {
                write!(formatter, "the medium stopped after {after} operations")
            }
            Self::ChecksumMismatch => {
                formatter.write_str("the record's checksum does not match its body")
            }
            Self::RecordTruncated { needed, present } => write!(
                formatter,
                "the record needs {needed} bytes and {present} are there"
            ),
            Self::UnknownVariant { subject, code } => {
                write!(formatter, "{code} does not name {subject} of this build")
            }
            Self::ConsumptionHasNowhereToGo { store } => write!(
                formatter,
                "{store} has no consumption journal, so a token spent here would not survive it"
            ),
            Self::ConsumptionHasNoStore { operation, store } => write!(
                formatter,
                "a {operation} token belongs in {store}, which this flow does not own"
            ),
            Self::AdmissionAlreadyConsumed { intent } => write!(
                formatter,
                "that admission was already consumed by attempt {intent}"
            ),
            Self::UnknownIntent { intent } => {
                write!(formatter, "attempt {intent} is not in the journal")
            }
            Self::IllegalIntentTransition { intent, from, to } => write!(
                formatter,
                "attempt {intent} is {from} and {to} is not on the table from there"
            ),
            Self::PreparedWithoutSnapshot { intent } => write!(
                formatter,
                "attempt {intent} cannot become prepared without the snapshot that defines it"
            ),
            Self::SnapshotMissingPin { state } => write!(
                formatter,
                "the snapshot has no pin for state {state}, so it is not a snapshot"
            ),
            Self::UnknownAllocation { intent, ordinal } => write!(
                formatter,
                "attempt {intent} has no allocation {ordinal}"
            ),
            Self::AllocationKeyCollision { intent, ordinal } => write!(
                formatter,
                "attempt {intent}'s allocation {ordinal} is on file for another requirement"
            ),
            Self::IllegalAllocationTransition {
                intent,
                ordinal,
                from,
                to,
            } => write!(
                formatter,
                "attempt {intent}'s allocation {ordinal} is {from} and {to} is not on the table"
            ),
            Self::AllocationNotReleasing {
                intent,
                ordinal,
                state,
            } => write!(
                formatter,
                "attempt {intent}'s allocation {ordinal} is {state} and a tombstone belongs to a \
                 releasing one"
            ),
            Self::AllocationWithoutTombstone { intent, ordinal } => write!(
                formatter,
                "attempt {intent}'s allocation {ordinal} has no verified tombstone"
            ),
            Self::IntentMayHaveDispatched { intent, state } => write!(
                formatter,
                "attempt {intent} is {state}, so it may have been dispatched"
            ),
            Self::NoDispatchProofForAnotherAttempt { intent } => write!(
                formatter,
                "the proof offered for attempt {intent} is about another attempt"
            ),
            Self::JournalInterrupted { after, step } => write!(
                formatter,
                "the journal stopped after {after} writes, at {step}"
            ),
            Self::JournalMediumRefused { at, medium } => write!(
                formatter,
                "the journal's medium refused the write after position {at} ({medium}), so the \
                 journal can no longer describe what is on it"
            ),
            Self::StoreCannotHoldClass { store, class } => {
                write!(formatter, "{store} cannot acknowledge {class}")
            }
            Self::ResourceNotOwned { kind, name } => write!(
                formatter,
                "the request's context does not own the {kind} named {name}"
            ),
            Self::HeldTextWithoutCommit { bytes } => write!(
                formatter,
                "the run ended holding {bytes} bytes of text with no committed step to emit them \
                 from, and text is never dropped silently"
            ),
            Self::Executor { refusal }
            | Self::ExecutorDeviceLost { refusal }
            | Self::ExecutorBusy { refusal }
            | Self::ExecutorCutForRoom { refusal } => {
                formatter.write_str(refusal)
            }
            Self::RecoveryRedispatchNotPermitted {
                operation,
                decision,
            } => write!(
                formatter,
                "recovery would replay {operation:?}, which the backend's declaration answers with \
                 {decision:?} rather than a permitted replay"
            ),
            Self::UnknownFlowStep => {
                formatter.write_str("the flow table holds no step by that name")
            }
            Self::FlowStepNotThisFlows { step } => write!(
                formatter,
                "step {step} is {} and this flow does not perform it",
                step.scope()
            ),
            Self::FlowStepOutOfOrder { step, after } => match after {
                Some(previous) => write!(
                    formatter,
                    "`{step}` was entered after `{previous}`, and chapter 38.1 puts it before"
                ),
                None => write!(formatter, "`{step}` was entered before the flow began"),
            },
            Self::FlowStepMissing { step } => write!(
                formatter,
                "the request finished without `{step}`, which this flow is responsible for"
            ),
            Self::GenerationParameterRefused { parameter, reason } => {
                write!(formatter, "`{parameter}` {reason}")
            }
            Self::PromptLengthRefused { tokens, limit } => write!(
                formatter,
                "a prompt of {tokens} tokens against a pinned window of {limit}"
            ),
            Self::PromptWindowPolicyUnimplemented { policy } => write!(
                formatter,
                "the {policy} prompt window policy has no behaviour in this crate, and answering \
                 it with another policy's would be a different policy under its name"
            ),
            Self::PinnedVersionChanged { subject } => write!(
                formatter,
                "the {subject} version changed after it was pinned, so the request is not the \
                 request that was admitted"
            ),
            Self::DurabilityIsPinnedAtAdmission => formatter.write_str(
                "the durability class is pinned when the request is admitted and a step does not \
                 choose one",
            ),
            Self::ReservationMissing { kind } => {
                write!(formatter, "the request holds no {kind} reservation")
            }
            Self::ReservationAlreadyHeld { kind } => {
                write!(formatter, "the request already holds a {kind} reservation")
            }
            Self::UnverifiedTokenReachedCommit { token } => write!(
                formatter,
                "token {token} was proposed and not verified, so it does not reach a commit"
            ),
            Self::EmissionBeforeCommit { sequence } => write!(
                formatter,
                "sequence {sequence} has no committed outbox record, so none of it is emitted"
            ),
            Self::TombstoneEvidenceConflict {
                intent,
                ordinal,
                recorded,
                offered,
            } => write!(
                formatter,
                "allocation {ordinal} of intent {intent} was released on {recorded} and the rerun \
                 offers {offered}"
            ),
            Self::NoDispatchProofIsStale {
                intent,
                proof_position,
                journal_position,
            } => write!(
                formatter,
                "the no-dispatch proof for intent {intent} was taken at position \
                 {proof_position} and the journal is at {journal_position}, so it rules out \
                 nothing that happened since"
            ),
            Self::AmbiguousAckCursor { request, reported } => write!(
                formatter,
                "request {} reports an acknowledgement through {reported} that the outbox cannot \
                 account for, and the flow does not guess where to resume",
                request.get()
            ),
            Self::OutboxGcBeforeDurableAck { sequence, class } => write!(
                formatter,
                "sequence {sequence} is not collectable: {class} needs its acknowledgement durable \
                 first"
            ),
            Self::ResumeNotFromLastSafePoint { expected, found } => write!(
                formatter,
                "recovery resumes from commit {expected} and was given {found}"
            ),
            Self::RecoveredChainDisagrees {
                prefill_commits,
                later_commits,
                expected_chunks,
            } => write!(
                formatter,
                "the recovered chain holds {prefill_commits} prompt commits and {later_commits} after them, and the reopened flow cuts the prompt into {expected_chunks} chunks"
            ),
            Self::PromptGeometryPinned { request } => write!(
                formatter,
                "request {request} holds commits cut under its pinned prompt geometry, so another one is refused"
            ),
            Self::SlotLeaseUnderSupersededPlanEpoch { lease, plan } => write!(
                formatter,
                "the slot lease was taken under plan epoch {lease} and the request is at {plan}"
            ),
            Self::PlanChangeOutsideSafePoint => formatter
                .write_str("a plan epoch is published at a committed safe point and nowhere else"),
            Self::CancelledFlowPlansNoNewWork => {
                formatter.write_str("the request was cancelled, so no new work is planned")
            }
            Self::LeaseReleaseWithoutEvidence { event } => write!(
                formatter,
                "{event} is not evidence a pin may go: nobody knows whether the device is still \
                 reading"
            ),
            Self::FlowAlreadyFinished => {
                formatter.write_str("the request finished, and a finished request has no next step")
            }
            Self::BackendAnswerRefused { reason } => {
                write!(formatter, "the backend's answer {reason}")
            }
            Self::OutputTransformAnswerRefused { reason } => {
                write!(formatter, "the output transform step {reason}")
            }
            Self::OutputTransformRefused { refusal } => formatter.write_str(refusal),
            Self::SuppressedTokenSelected { token } => write!(
                formatter,
                "token {token} was suppressed by a transform of step 19 and selected anyway, and a \
                 suppressed token does not reach a commit"
            ),
            Self::SecureClockWentBackwards { from, to } => write!(
                formatter,
                "the secure clock read {to}s after it read {from}s, and a request does not decide \
                 expiry or a time budget against time that went backwards"
            ),
            Self::DrainStillInFlight { in_flight } => write!(
                formatter,
                "the drain cannot fence: the device still holds {in_flight} pieces of this \
                 request's work"
            ),
            Self::NoWorkInFlight => formatter
                .write_str("a completion was reported for work this request never put in flight"),
            Self::AmbiguousAttemptsHoldTheirPins { attempts } => write!(
                formatter,
                "{attempts} attempts of this request have an ambiguous answer, so their pins stay \
                 where they are"
            ),
        }
    }
}

impl Error for StepCommitRefusal {}
