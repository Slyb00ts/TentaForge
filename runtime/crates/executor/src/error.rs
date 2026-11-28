// =============================================================================
// File: error.rs
// Description: The executor's refusal type. Every refusal carries its reason as data, there is no
//              catch-all variant, and nothing here is a sentence a caller has to parse.
// Example: port.submit(&plan, request)  // Err(EpochNotPublished { published, submitted })
// =============================================================================

use crate::identity::{
    AttemptRecoveryDomainId, BackendIncarnationId, ExecutorIdentityKind, StateReadLeaseId,
    SubmissionIntentId,
};
use crate::site::{EdgeClass, ExecutionSite};
use crate::visibility::FenceKind;
use std::error::Error;
use std::fmt;
use std::time::Duration;
use tenta_core_types::{CoreError, DeviceId, PlanEpoch};
use tenta_memory::{EventId, MemoryRefusal, RepresentationId};
use tenta_plan::PlanRefusal;

/// The result every fallible entry point of this crate returns.
pub type ExecutorResult<T> = Result<T, ExecutorRefusal>;

/// Which closed set a value failed to decode into.
///
/// An unknown variant is always a refusal naming the set. It is never a default and never a
/// wildcard arm folding into a neighbour.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum VariantSubject {
    BackendOperationKind,
    AttemptRecoveryLevel,
    BackendAttemptStatus,
    AttemptTakeoverSemantics,
    EventStatus,
    EventOutcome,
    EdgeClass,
    FenceKind,
    FenceSide,
    ReplaySafety,
    SlotState,
    BatchIndexEntry,
    IntentState,
    AllocationState,
}

impl VariantSubject {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BackendOperationKind => "backend operation kind",
            Self::AttemptRecoveryLevel => "attempt recovery level",
            Self::BackendAttemptStatus => "backend attempt status",
            Self::AttemptTakeoverSemantics => "attempt takeover semantics",
            Self::EventStatus => "event status",
            Self::EventOutcome => "event outcome",
            Self::EdgeClass => "dependency edge class",
            Self::FenceKind => "fence kind",
            Self::FenceSide => "fence side",
            Self::ReplaySafety => "replay safety",
            Self::SlotState => "slot lease state",
            Self::BatchIndexEntry => "batch index entry",
            Self::IntentState => "submission intent state",
            Self::AllocationState => "resolver allocation state",
        }
    }
}

impl fmt::Display for VariantSubject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which duration of a recovery capability is at fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum DurationField {
    InFlightLease,
    MaxResolutionTime,
    StatusRetention,
}

impl DurationField {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InFlightLease => "in-flight lease",
            Self::MaxResolutionTime => "max resolution time",
            Self::StatusRetention => "status retention",
        }
    }
}

impl fmt::Display for DurationField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// How an access mode reads in a refusal. Exhaustive, so a fourth mode is a compilation error
/// rather than a sentence that quietly names the wrong one.
const fn access_mode_name(mode: tenta_tensor::AccessMode) -> &'static str {
    match mode {
        tenta_tensor::AccessMode::ReadOnly => "read-only",
        tenta_tensor::AccessMode::ReadWrite => "read-write",
        tenta_tensor::AccessMode::WriteOnly => "write-only",
    }
}

/// Every refusal this crate can produce.
///
/// `#[non_exhaustive]`, and deliberately without `Other`, `Unknown` or `Default`: a refusal nobody
/// has named yet must not decode as one somebody already handles.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ExecutorRefusal {
    /// A refusal from the core: an identity, a counter, a hash domain.
    Core(CoreError),
    /// A refusal from the memory runtime. Leases, events and buffers are its ledger's to decide,
    /// not this crate's, so its answer is carried rather than restated.
    Memory(MemoryRefusal),
    /// A refusal from the plan. The epoch comparison lives there.
    Plan(PlanRefusal),
    /// A refusal from the logical state owner while validating a binding association.
    State(tenta_state::StateRefusal),

    /// Zero is the vacant slot.
    ZeroIdentity { kind: ExecutorIdentityKind },
    /// A value outside a closed set. The input is not echoed back.
    UnknownVariant { subject: VariantSubject },

    // ---- request slots (TF-P02-017) ----
    /// A slot the registry does not have.
    UnknownSlot { slot: u32 },
    /// A slot transition that is not on the table.
    IllegalSlotTransition {
        slot: u32,
        from: crate::slot::SlotLeaseState,
        to: crate::slot::SlotLeaseState,
    },
    /// Work presented against a generation that is no longer the slot's. The ABA refusal.
    StaleSlotGeneration {
        slot: u32,
        current: u64,
        presented: u64,
        kind: crate::slot::SlotWorkKind,
    },
    /// Work presented against a lease the slot is no longer holding.
    SlotLeaseNotActive {
        slot: u32,
        kind: crate::slot::SlotWorkKind,
    },
    /// Work offered to a slot that has begun revocation.
    SlotIsRevoking {
        slot: u32,
        state: crate::slot::SlotLeaseState,
        kind: crate::slot::SlotWorkKind,
    },
    /// A slot asked for while it is still occupied.
    SlotNotReleased {
        slot: u32,
        state: crate::slot::SlotLeaseState,
    },
    /// A slot with work still in flight.
    SlotStillDraining { slot: u32, in_flight: usize },
    /// A slot whose completion fence has not been observed.
    SlotNotFenced { slot: u32 },
    /// A slot whose bytes were not overwritten.
    SlotNotZeroized { slot: u32 },
    /// Zeroization asked for outside the state it belongs to.
    SlotNotZeroizing {
        slot: u32,
        state: crate::slot::SlotLeaseState,
    },
    /// A zeroization proof taken for another slot or another occupancy.
    ZeroizationProofForAnotherOccupancy {
        slot: u32,
        expected: u64,
        found: u64,
    },
    /// A slot generation that has no successor.
    SlotGenerationExhausted { slot: u64 },
    /// A write past the end of a slot's buffer.
    SlotWriteOutOfBounds { slot: u32 },
    /// An entry whose claims are not the lease's.
    SlotClaimsDoNotMatchLease { slot: u32 },
    /// A batch index whose entry count is not the declared cardinality.
    BatchCardinalityMismatch { declared: usize, entries: usize },
    /// One index used twice. `physical` says which of the two bijections broke.
    DuplicateBatchIndex { index: u32, physical: bool },
    /// An index outside the range it has to cover.
    BatchIndexOutsideRange {
        index: u32,
        cardinality: usize,
        physical: bool,
    },
    /// One request-slot index used twice.
    DuplicateRequestSlotIndex { index: u32 },
    /// A request-slot index past the number of occupied entries.
    RequestSlotIndexOutsideRange { index: u32, occupied: usize },
    /// Two occupied entries naming one request slot.
    ///
    /// The three index bijections do not catch it: two entries can hold distinct logical, physical
    /// and request-slot indices and still name the same slot, and then one request runs at two
    /// batch positions and the admission count — which is per slot — covers both with one token.
    SlotOccupiesTwoBatchPositions { slot: u32 },
    /// A vacant entry naming a slot that is not free.
    VacantSlotNotReleased {
        slot: u32,
        state: crate::slot::SlotLeaseState,
    },
    /// A per-slot field offered among the shared ones: a resource with no owner.
    ResourceWithoutOwner { field: String },
    /// A shared field bound writable. A writable shared field is a field two requests write.
    WritableSharedField { field: String },
    /// A shared field offered inside a slot.
    SharedFieldInSlot { field: String, slot: u32 },
    /// A field bound in an access mode the schema does not declare for it.
    ///
    /// Exact equality, not a lattice: the mode is sealed into the schema's canonical hash, so a
    /// mode that differs from the sealed one describes a contract nobody signed. Narrowing is
    /// refused with widening, because "narrower is safe" is a judgement this crate would be making
    /// about a field whose meaning belongs to the schema.
    FieldAccessDoesNotMatchSchema {
        field: String,
        declared: tenta_tensor::AccessMode,
        bound: tenta_tensor::AccessMode,
    },
    /// A logical state named by two request slots. One state, two security contexts.
    LogicalStateOwnedByTwoSlots { state: u64, first: u32, second: u32 },
    /// A logical state whose declared tenant is not the tenant of the slot binding it.
    StateOwnerIsNotTheSlotOwner {
        slot: u32,
        state: u64,
        expected: u64,
        declared: u64,
    },
    /// One request slot naming logical states in two security scopes.
    SlotStatesSpanTwoScopes { slot: u32, first: u64, second: u64 },
    /// The number of slot bindings is not the number of occupied entries.
    RequestSlotCountMismatch { occupied: usize, bindings: usize },
    /// Two slots naming overlapping memory where one of them writes.
    CrossSlotAliasing { first: String, second: String },
    /// A pair the schema requires to alias and does not.
    RequiredAliasingAbsent { first: String, second: String },
    /// A pair that aliases and the schema does not permit to.
    AliasingNotPermitted { first: String, second: String },
    /// An admission token for a position that holds nobody.
    AdmissionForVacantSlot { slot: u32 },
    /// Two admission tokens for one slot.
    DuplicateAdmissionForSlot { slot: u32 },
    /// An occupied slot with no admission token.
    AdmissionMissingForSlot { slot: u32 },
    /// An admission token whose claims are not the slot's.
    AdmissionClaimsDoNotMatchSlot { slot: u32 },
    /// An admission token for another operation than the vector it was offered in is for.
    ///
    /// `ARCHITECTURE.md:2763` and `:2771` give the bind vector and the submit vector separate
    /// clauses and separate operation kinds. Before the token carried a kind the two vectors were
    /// the same value, so this refusal had nothing to fire on.
    AdmissionForAnotherOperation {
        slot: u32,
        expected: crate::authorization::SlotOperationKind,
        found: crate::authorization::SlotOperationKind,
    },
    /// A token whose operation is not one of the four chapter 33 scopes to a slot.
    AdmissionIsNotASlotOperation { admission: u64 },
    /// A token whose subject names no slot, offered where a slot token is required.
    AdmissionSubjectIsNotASlot { admission: u64 },

    /// Two submit preconditions for one logical state.
    DuplicateSubmitPrecondition { state: u64 },
    /// A resolver answered about a state nothing asked about.
    ResolutionAnsweredAnUnaskedState { state: u64 },
    /// A resolver answered twice about one state.
    DuplicateResolutionForState { state: u64 },
    /// A pin resolved against a representation requirement other than the one required.
    ResolutionDoesNotMatchRequirement { state: u64 },
    /// A pin at a state version other than the exact one required.
    ResolutionVersionMoved {
        state: u64,
        expected: u64,
        resolved: u64,
    },
    /// A pin at a writer epoch other than the exact one required.
    ResolutionWriterEpochMoved {
        state: u64,
        expected: u64,
        resolved: u64,
    },
    /// A pin behind a commit anchor other than the exact one required.
    ResolutionAnchorMoved { state: u64 },
    /// A precondition the resolution left unanswered.
    PreconditionNotResolved { state: u64 },
    /// A resolution for a different submission intent than the one being authorized.
    ResolutionForAnotherIntent {
        expected: SubmissionIntentId,
        resolved: SubmissionIntentId,
    },
    /// A resolution whose snapshot identity is not the hash of its own contents.
    ResolutionSnapshotIsNotItsContents { intent: u64 },
    /// A resolved state that no request slot in this batch owns.
    ResolvedStateHasNoOwner { state: u64 },
    /// A bound logical state the submit did not resolve.
    BoundStateNotResolved { state: u64 },
    /// A submit that declares no expected publication contracts.
    PublicationContractsNotDeclared,
    /// A callback that came back with a different intent, attempt or snapshot than it was given.
    CallbackDoesNotMatchSubmission { intent: SubmissionIntentId },

    /// Bindings for a phase other than the region's.
    RegionPhaseMismatch {
        declared: crate::bindings::ExecutionPhase,
        bound: crate::bindings::ExecutionPhase,
    },
    /// Bindings over a batch of a different size than the region has slots for.
    RegionCardinalityMismatch { declared: usize, bound: usize },
    /// An authorized context built against bindings other than the executable's own.
    ContextBindsAnotherExecutable,

    /// A ragged range of no tokens. An occupied entry holds a request, and a request has tokens.
    RaggedRangeIsEmpty { slot: u32 },
    /// A ragged range whose end does not fit in the index it is expressed in.
    RaggedRangeOverflows { slot: u32 },
    /// Two occupied entries whose ragged ranges name the same packed positions.
    RaggedRangesOverlap { first: u32, second: u32 },
    /// One entry naming a cache block twice.
    BlockNamedTwiceBySlot { slot: u32, block: u32 },
    /// Two occupied entries naming one cache block.
    BlockNamedByTwoSlots { block: u32, first: u32, second: u32 },
    /// A candidate whose generation is not the successor of the published one.
    RebindGenerationNotSuccessor { base: u64, candidate: u64 },
    /// A compare-and-swap that lost. The loser's temporaries are released before this is returned.
    LostRebindRace { expected: u64, published: u64 },
    /// A preparation nobody registered.
    UnknownPreparation { preparation: u64 },
    /// A preparation asked to publish that is not preparing.
    PreparationNotPreparing {
        preparation: u64,
        state: crate::rebind::PreparationState,
    },
    /// The adapter snapshot a binding reads has moved.
    AdapterSnapshotMoved,
    /// A mutation of a kind the backend did not declare.
    MutationNotAdmitted {
        kind: crate::mutation::BatchMutationKind,
    },
    /// A backend declaring that it admits no change per step.
    MutationLimitIsZero,
    /// An epoch publication that names no committed safe point.
    ///
    /// The all-zero digest: the shape a caller with no commit to stand on produces. It is refused
    /// by [`crate::mutation::CommittedSafePointRef::attested_by`] before the authority is asked,
    /// because it is not a question about any store.
    SafePointNotAttested,
    /// A committed safe point the authoritative store does not stand on.
    ///
    /// Raised by the [`crate::mutation::CommittedSafePointAuthority`], which lives in the layer
    /// that holds the commits. The hash may name a commit that genuinely happened — a replayed old
    /// head is exactly that — and it is still not the safe point the request is at now.
    SafePointNotCommitted {
        /// What answered.
        authority: String,
        /// Why it refused, in its own words.
        reason: String,
    },

    /// Work was submitted against a plan whose epoch is not the published one. Invariant 26.
    EpochNotPublished {
        published: PlanEpoch,
        submitted: PlanEpoch,
    },
    /// A backend built against a different version of this execution contract.
    ContractVersionMismatch { expected: u32, declared: u32 },

    /// Nothing is registered under that device.
    BackendNotRegistered { device: DeviceId },
    /// A second backend for one device. The first is not silently replaced.
    BackendAlreadyRegistered { device: DeviceId },
    /// A site the dependency graph does not know.
    SiteNotRegistered { site: ExecutionSite },
    /// A second registration of one site.
    SiteAlreadyRegistered { site: ExecutionSite },
    /// A queue registered against a device other than the one its identity names.
    SiteDeviceMismatch {
        site: ExecutionSite,
        device: DeviceId,
    },
    /// More queues than the device's `ExecutionConcurrencyCapabilities` declares.
    QueueLimitExceeded { device: DeviceId, declared: u32 },
    /// More executions in flight than the device's `ExecutionConcurrencyCapabilities` declares.
    /// A declaration that is not enforced is a comment.
    InFlightLimitExceeded {
        device: DeviceId,
        declared: u32,
        in_flight: u32,
    },
    /// The declared concurrency contradicts itself, so nothing may be planned against it.
    ConcurrencyDeclarationInconsistent { device: DeviceId },

    /// A dependency on an event nothing opened.
    DependencyOnUnknownEvent { event: EventId },
    /// The dependency would close a cycle, so no happens-before order exists.
    DependencyCycle { from: EventId, to: EventId },
    /// The visibility model does not cover this edge class. A missing declaration is not "no
    /// fence": it is a model that cannot be planned against.
    VisibilityModelIncomplete { edge: EdgeClass },
    /// A fence was requested that the backend's declared model does not contain.
    FenceNotDeclared { edge: EdgeClass, fence: FenceKind },

    /// A deadline passed while waiting on an event.
    WaitDeadlineExceeded { event: EventId },
    /// The event has already settled, and settling it twice would retire another lease's
    /// protection with one signal.
    EventAlreadySettled { event: EventId },
    /// Nothing of that ticket is registered.
    TicketUnknown { intent: SubmissionIntentId },
    /// An event that no ticket names. Every operation of this executor has a ticket, so this is a
    /// completion for work the executor never created.
    EventWithoutTicket { event: EventId },
    /// A plan epoch was published while work admitted at the previous one was still held back. A
    /// plan change happens at a safe point, and held-back work is not one.
    PlanEpochChangeWithPendingWork { pending: usize },

    /// The representation is pinned by a state read lease and cannot be invalidated.
    RepresentationPinned {
        representation: RepresentationId,
        lease: StateReadLeaseId,
    },
    /// Nothing of that representation is registered.
    RepresentationUnknown { representation: RepresentationId },
    /// Nothing of that state read lease is registered.
    StateReadLeaseUnknown { lease: StateReadLeaseId },

    /// The state of the runtime was left poisoned by a panicking caller. Refused rather than
    /// absorbed: a panic between the ledger update and the event settle leaves a lease protected
    /// by an event nothing will signal.
    StatePoisoned,

    /// A durable recovery level declared without one of the durations it needs.
    RecoveryDurationMissing {
        field: DurationField,
        level: &'static str,
    },
    /// A duration of zero where zero is not a duration.
    RecoveryDurationNotPositive { field: DurationField },
    /// A duration longer than the retention that is supposed to guarantee it.
    RecoveryDurationExceedsRetention {
        field: DurationField,
        value: Duration,
        retention: Duration,
    },
    /// The same operation kind declared twice in one capability set.
    DuplicateOperationCapability,
    /// A dispatch that no content-addressed start record precedes.
    StartRecordMissing,
    /// The start record found under a key is not the one the caller presented.
    StartRecordMismatch,
    /// A declaration naming an incarnation the domain's own store cannot answer for. The store is
    /// the authority on what survived; a declaration the store contradicts is a promise of
    /// durability made by the party with no way to know it.
    RecoverableIncarnationUnbacked { incarnation: BackendIncarnationId },
    /// `dispatch_deduplicated` for an operation kind that is not at the dedupe level.
    DedupeWithoutDedupeLevel { declared: &'static str },
    /// A recorded dispatch for an operation kind that is not at the durable-query level. The
    /// dedupe level has its own entry point, and a level with no durability has no start record to
    /// write.
    RecordedDispatchWithoutQueryLevel { declared: &'static str },
    /// A recorded dispatch of a key the recovery domain already has a start record for. At the
    /// query level nothing deduplicates, so a second dispatch under one key would leave two
    /// backend effects behind one queryable record.
    AttemptAlreadyStarted,
    /// An attempt sequence too large to cross the ABI without losing its identity. Refused rather
    /// than clamped: two attempts that collapse to one wire value are two effects one dedupe
    /// cannot tell apart.
    AttemptSequenceNotRepresentable { attempt: u64 },
    /// `InFlight` presented without a valid lease.
    InFlightWithoutLease,
    /// An in-flight lease belonging to another recovery domain or another incarnation.
    AttemptLeaseForeign {
        domain: AttemptRecoveryDomainId,
        incarnation: BackendIncarnationId,
    },
    /// A status that is not terminal was asked for its terminal answer.
    AttemptNotTerminal { status: &'static str },
    /// A deduplicated dispatch of a key whose effect the recovery domain has already resolved.
    AttemptAlreadyResolved,
    /// A caller asked what an `Unknown` status resolves to. It resolves to nothing: not success,
    /// not failure, not a dedupe decision — before the retention window and after it alike.
    UnknownStatusNotResolvable,
    /// A retry of an operation whose replay is not safe, at a level with no dedupe.
    RetryWithoutDedupe { operation: &'static str },
    /// The recovery domain of the key is not the provider's own, and no takeover proof exists.
    RecoveryDomainForeign {
        expected: AttemptRecoveryDomainId,
        found: AttemptRecoveryDomainId,
    },
    /// A durable recovery capability was declared for an operation whose level requires a query
    /// function the provider does not offer.
    RecoveryFunctionMissing { function: &'static str },
    /// A sequence or a timestamp arrived from a domain other than the one that must have issued it.
    RecoveryCertificateForeign {
        expected: AttemptRecoveryDomainId,
        found: AttemptRecoveryDomainId,
    },
    /// A monotonic recovery-domain sequence reached its maximum.
    RecoverySequenceExhausted { at: u64 },
    /// Domain time overflowed while a deadline was being derived from an immutable start record.
    RecoveryDeadlineOverflow,
}

impl From<CoreError> for ExecutorRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl From<MemoryRefusal> for ExecutorRefusal {
    fn from(error: MemoryRefusal) -> Self {
        Self::Memory(error)
    }
}

impl From<PlanRefusal> for ExecutorRefusal {
    fn from(error: PlanRefusal) -> Self {
        Self::Plan(error)
    }
}

impl From<tenta_state::StateRefusal> for ExecutorRefusal {
    fn from(error: tenta_state::StateRefusal) -> Self {
        Self::State(error)
    }
}

impl fmt::Display for ExecutorRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(error) => write!(formatter, "{error}"),
            Self::Memory(error) => write!(formatter, "{error}"),
            Self::Plan(error) => write!(formatter, "{error}"),
            Self::State(error) => write!(formatter, "{error}"),
            Self::ZeroIdentity { kind } => write!(formatter, "a {kind} identity of zero"),
            Self::UnknownVariant { subject } => write!(formatter, "an unknown {subject}"),
            Self::UnknownSlot { slot } => write!(formatter, "there is no slot {slot}"),
            Self::IllegalSlotTransition { slot, from, to } => write!(
                formatter,
                "slot {slot} is {from} and {to} is not on the table from there"
            ),
            Self::StaleSlotGeneration {
                slot,
                current,
                presented,
                kind,
            } => write!(
                formatter,
                "{kind} for slot {slot} at generation {presented} arrived at generation {current}"
            ),
            Self::SlotLeaseNotActive { slot, kind } => write!(
                formatter,
                "{kind} for slot {slot} under a lease it is not holding"
            ),
            Self::SlotIsRevoking { slot, state, kind } => {
                write!(formatter, "slot {slot} is {state} and will not take {kind}")
            }
            Self::SlotNotReleased { slot, state } => {
                write!(formatter, "slot {slot} is {state} and is not free")
            }
            Self::SlotStillDraining { slot, in_flight } => write!(
                formatter,
                "slot {slot} still has {in_flight} pieces of work in flight"
            ),
            Self::SlotNotFenced { slot } => write!(
                formatter,
                "slot {slot}'s completion fence has not been observed"
            ),
            Self::SlotNotZeroized { slot } => {
                write!(formatter, "slot {slot}'s bytes were not overwritten")
            }
            Self::SlotNotZeroizing { slot, state } => write!(
                formatter,
                "slot {slot} is {state} and zeroization belongs to the zeroizing state"
            ),
            Self::ZeroizationProofForAnotherOccupancy {
                slot,
                expected,
                found,
            } => write!(
                formatter,
                "slot {slot} is vacating generation {expected} and the proof is for {found}"
            ),
            Self::SlotGenerationExhausted { slot } => {
                write!(formatter, "slot {slot} has no further generation")
            }
            Self::SlotWriteOutOfBounds { slot } => {
                write!(formatter, "a write past the end of slot {slot}")
            }
            Self::BatchCardinalityMismatch { declared, entries } => write!(
                formatter,
                "the batch holds {declared} positions and {entries} entries were offered"
            ),
            Self::DuplicateBatchIndex { index, physical } => write!(
                formatter,
                "{} index {index} appears twice",
                if *physical { "physical" } else { "logical" }
            ),
            Self::BatchIndexOutsideRange {
                index,
                cardinality,
                physical,
            } => write!(
                formatter,
                "{} index {index} is outside a batch of {cardinality}",
                if *physical { "physical" } else { "logical" }
            ),
            Self::DuplicateRequestSlotIndex { index } => {
                write!(formatter, "request slot index {index} appears twice")
            }
            Self::RequestSlotIndexOutsideRange { index, occupied } => write!(
                formatter,
                "request slot index {index} is outside the {occupied} occupied entries"
            ),
            Self::RebindGenerationNotSuccessor { base, candidate } => write!(
                formatter,
                "the published generation is {base} and the candidate is {candidate}"
            ),
            Self::LostRebindRace {
                expected,
                published,
            } => write!(
                formatter,
                "the candidate was prepared against generation {expected} and {published} is published"
            ),
            Self::UnknownPreparation { preparation } => {
                write!(formatter, "preparation {preparation} was never registered")
            }
            Self::PreparationNotPreparing { preparation, state } => {
                write!(formatter, "preparation {preparation} is {state}")
            }
            Self::MutationNotAdmitted { kind } => {
                write!(formatter, "the backend does not admit a {kind}")
            }
            Self::MutationLimitIsZero => {
                formatter.write_str("a backend that admits no change per step admits no batching")
            }
            Self::AdapterSnapshotMoved => {
                formatter.write_str("the adapter snapshot this binding reads has moved")
            }
            Self::ResourceWithoutOwner { field } => write!(
                formatter,
                "the field {field} belongs to a request and was offered as shared"
            ),
            Self::WritableSharedField { field } => write!(
                formatter,
                "the shared field {field} is writable, so two requests would write it"
            ),
            Self::SharedFieldInSlot { field, slot } => write!(
                formatter,
                "the field {field} is shared and was offered inside slot {slot}"
            ),
            Self::FieldAccessDoesNotMatchSchema {
                field,
                declared,
                bound,
            } => write!(
                formatter,
                "the schema declares {field} {} and it was bound {}",
                access_mode_name(*declared),
                access_mode_name(*bound)
            ),
            Self::LogicalStateOwnedByTwoSlots {
                state,
                first,
                second,
            } => write!(
                formatter,
                "logical state {state} is bound by slot {first} and by slot {second}"
            ),
            Self::StateOwnerIsNotTheSlotOwner {
                slot,
                state,
                expected,
                declared,
            } => write!(
                formatter,
                "slot {slot} belongs to tenant {expected} and binds logical state {state} declared \
                 for tenant {declared}"
            ),
            Self::SlotStatesSpanTwoScopes {
                slot,
                first,
                second,
            } => write!(
                formatter,
                "slot {slot} binds logical state in security scope {first} and in scope {second}"
            ),
            Self::SlotOccupiesTwoBatchPositions { slot } => write!(
                formatter,
                "slot {slot} is named by two occupied batch positions"
            ),
            Self::RequestSlotCountMismatch { occupied, bindings } => write!(
                formatter,
                "{occupied} positions hold a request and {bindings} slot bindings were offered"
            ),
            Self::CrossSlotAliasing { first, second } => write!(
                formatter,
                "{first} and {second} belong to different slots and name the same memory"
            ),
            Self::RequiredAliasingAbsent { first, second } => write!(
                formatter,
                "the schema requires {first} and {second} to alias and they do not"
            ),
            Self::AliasingNotPermitted { first, second } => write!(
                formatter,
                "{first} and {second} alias and the schema does not permit it"
            ),
            Self::AdmissionForVacantSlot { slot } => {
                write!(
                    formatter,
                    "an admission for slot {slot}, which holds nobody"
                )
            }
            Self::DuplicateAdmissionForSlot { slot } => {
                write!(formatter, "two admissions for slot {slot}")
            }
            Self::AdmissionMissingForSlot { slot } => {
                write!(
                    formatter,
                    "slot {slot} holds a request and has no admission"
                )
            }
            Self::AdmissionClaimsDoNotMatchSlot { slot } => write!(
                formatter,
                "the admission for slot {slot} claims another request, tenant or context"
            ),
            Self::AdmissionForAnotherOperation {
                slot,
                expected,
                found,
            } => write!(
                formatter,
                "slot {slot} was offered a {found} admission where a {expected} admission is required"
            ),
            Self::AdmissionIsNotASlotOperation { admission } => write!(
                formatter,
                "admission {admission} authorises an operation that is not scoped to a slot"
            ),
            Self::AdmissionSubjectIsNotASlot { admission } => write!(
                formatter,
                "admission {admission} names a subject that is not a request slot"
            ),
            Self::DuplicateSubmitPrecondition { state } => write!(
                formatter,
                "two submit preconditions for logical state {state}"
            ),
            Self::ResolutionAnsweredAnUnaskedState { state } => write!(
                formatter,
                "the resolver pinned logical state {state}, which no precondition asked about"
            ),
            Self::DuplicateResolutionForState { state } => {
                write!(formatter, "the resolver pinned logical state {state} twice")
            }
            Self::ResolutionDoesNotMatchRequirement { state } => write!(
                formatter,
                "logical state {state} was resolved against another representation requirement"
            ),
            Self::ResolutionVersionMoved {
                state,
                expected,
                resolved,
            } => write!(
                formatter,
                "logical state {state} was required at version {expected} and resolved at {resolved}"
            ),
            Self::ResolutionWriterEpochMoved {
                state,
                expected,
                resolved,
            } => write!(
                formatter,
                "logical state {state} was required at writer epoch {expected} and resolved at {resolved}"
            ),
            Self::ResolutionAnchorMoved { state } => write!(
                formatter,
                "logical state {state} was resolved behind another commit anchor"
            ),
            Self::PreconditionNotResolved { state } => write!(
                formatter,
                "the precondition on logical state {state} was left unresolved"
            ),
            Self::ResolutionForAnotherIntent { expected, resolved } => write!(
                formatter,
                "a resolution for {resolved} was offered to {expected}"
            ),
            Self::ResolutionSnapshotIsNotItsContents { intent } => write!(
                formatter,
                "the resolution of intent {intent} carries a snapshot that is not the hash of its pins"
            ),
            Self::ResolvedStateHasNoOwner { state } => write!(
                formatter,
                "logical state {state} was resolved and no request slot in this batch owns it"
            ),
            Self::BoundStateNotResolved { state } => write!(
                formatter,
                "logical state {state} is bound and this submit resolved no exact requirement for it"
            ),
            Self::PublicationContractsNotDeclared => formatter
                .write_str("a submit was authorized without declaring its publication contracts"),
            Self::CallbackDoesNotMatchSubmission { intent } => write!(
                formatter,
                "a callback for {intent} returned another intent, attempt key or snapshot hash"
            ),
            Self::RegionPhaseMismatch { declared, bound } => write!(
                formatter,
                "a {declared} region was offered {bound} bindings"
            ),
            Self::RegionCardinalityMismatch { declared, bound } => write!(
                formatter,
                "a region with {declared} batch slots was offered bindings over {bound}"
            ),
            Self::ContextBindsAnotherExecutable => formatter
                .write_str("an execution context was built against another executable's bindings"),
            Self::RaggedRangeIsEmpty { slot } => write!(
                formatter,
                "slot {slot} holds a request and its ragged range covers no tokens"
            ),
            Self::RaggedRangeOverflows { slot } => write!(
                formatter,
                "slot {slot}'s ragged range ends past the end of the index it is expressed in"
            ),
            Self::RaggedRangesOverlap { first, second } => write!(
                formatter,
                "slots {first} and {second} name overlapping ranges of the packed batch"
            ),
            Self::BlockNamedTwiceBySlot { slot, block } => {
                write!(formatter, "slot {slot} names cache block {block} twice")
            }
            Self::BlockNamedByTwoSlots {
                block,
                first,
                second,
            } => write!(
                formatter,
                "cache block {block} is named by slots {first} and {second}"
            ),
            Self::VacantSlotNotReleased { slot, state } => write!(
                formatter,
                "a vacant entry names slot {slot}, which is {state}"
            ),
            Self::SlotClaimsDoNotMatchLease { slot } => write!(
                formatter,
                "slot {slot}'s entry claims a request, tenant or context the lease does not"
            ),
            Self::SafePointNotAttested => formatter
                .write_str("an epoch was published against a safe point that attests to no commit"),
            Self::SafePointNotCommitted { authority, reason } => write!(
                formatter,
                "{authority} does not stand on that committed safe point: {reason}"
            ),
            Self::EpochNotPublished {
                published,
                submitted,
            } => write!(
                formatter,
                "plan epoch {submitted} was submitted while {published} is published"
            ),
            Self::ContractVersionMismatch { expected, declared } => write!(
                formatter,
                "the backend declares execution contract {declared} against {expected}"
            ),
            Self::BackendNotRegistered { device } => {
                write!(formatter, "no backend is registered for {device}")
            }
            Self::BackendAlreadyRegistered { device } => {
                write!(formatter, "a backend is already registered for {device}")
            }
            Self::SiteNotRegistered { site } => write!(formatter, "{site} is not registered"),
            Self::SiteAlreadyRegistered { site } => {
                write!(formatter, "{site} is already registered")
            }
            Self::SiteDeviceMismatch { site, device } => {
                write!(formatter, "{site} was registered against {device}")
            }
            Self::QueueLimitExceeded { device, declared } => write!(
                formatter,
                "{device} declares room for {declared} queues and a further one was registered"
            ),
            Self::InFlightLimitExceeded {
                device,
                declared,
                in_flight,
            } => write!(
                formatter,
                "{device} declares {declared} executions in flight and {in_flight} are outstanding"
            ),
            Self::ConcurrencyDeclarationInconsistent { device } => write!(
                formatter,
                "the concurrency {device} declares contradicts itself"
            ),
            Self::DependencyOnUnknownEvent { event } => {
                write!(formatter, "a dependency on unknown {event}")
            }
            Self::DependencyCycle { from, to } => {
                write!(formatter, "a dependency from {from} to {to} closes a cycle")
            }
            Self::VisibilityModelIncomplete { edge } => write!(
                formatter,
                "the declared visibility model does not cover the {edge} edge"
            ),
            Self::FenceNotDeclared { edge, fence } => write!(
                formatter,
                "a {fence} fence on the {edge} edge is not in the declared model"
            ),
            Self::WaitDeadlineExceeded { event } => {
                write!(formatter, "the deadline passed while waiting on {event}")
            }
            Self::EventAlreadySettled { event } => write!(formatter, "{event} has already settled"),
            Self::TicketUnknown { intent } => write!(formatter, "no ticket for {intent}"),
            Self::EventWithoutTicket { event } => write!(formatter, "no ticket names {event}"),
            Self::PlanEpochChangeWithPendingWork { pending } => write!(
                formatter,
                "a plan epoch was published while {pending} operations were held back"
            ),
            Self::RepresentationPinned {
                representation,
                lease,
            } => write!(formatter, "{representation} is pinned by {lease}"),
            Self::RepresentationUnknown { representation } => {
                write!(formatter, "{representation} is not registered")
            }
            Self::StateReadLeaseUnknown { lease } => {
                write!(formatter, "{lease} is not registered")
            }
            Self::StatePoisoned => formatter.write_str("the executor state is poisoned"),
            Self::RecoveryDurationMissing { field, level } => write!(
                formatter,
                "level {level} was declared without a {field} duration"
            ),
            Self::RecoveryDurationNotPositive { field } => {
                write!(formatter, "a {field} duration of zero")
            }
            Self::RecoveryDurationExceedsRetention {
                field,
                value,
                retention,
            } => write!(
                formatter,
                "a {field} of {value:?} exceeds the {retention:?} status retention"
            ),
            Self::DuplicateOperationCapability => {
                formatter.write_str("one operation kind declared twice")
            }
            Self::StartRecordMissing => {
                formatter.write_str("a dispatch with no durable start record before it")
            }
            Self::StartRecordMismatch => {
                formatter.write_str("the durable start record is not the one presented")
            }
            Self::RecoverableIncarnationUnbacked { incarnation } => write!(
                formatter,
                "the declaration names {incarnation} and the domain store cannot answer for it"
            ),
            Self::DedupeWithoutDedupeLevel { declared } => write!(
                formatter,
                "a deduplicated dispatch for an operation declared at level {declared}"
            ),
            Self::RecordedDispatchWithoutQueryLevel { declared } => write!(
                formatter,
                "a recorded dispatch for an operation declared at level {declared}"
            ),
            Self::AttemptAlreadyStarted => {
                formatter.write_str("the recovery domain already has a start record for this key")
            }
            Self::AttemptSequenceNotRepresentable { attempt } => write!(
                formatter,
                "attempt sequence {attempt} does not fit the wire field without losing its identity"
            ),
            Self::InFlightWithoutLease => {
                formatter.write_str("an in-flight status with no valid lease")
            }
            Self::AttemptLeaseForeign {
                domain,
                incarnation,
            } => write!(
                formatter,
                "an in-flight lease of {domain} and {incarnation} belongs to neither"
            ),
            Self::AttemptNotTerminal { status } => {
                write!(formatter, "the {status} status has no terminal answer")
            }
            Self::AttemptAlreadyResolved => {
                formatter.write_str("the recovery domain has already resolved this attempt")
            }
            Self::UnknownStatusNotResolvable => {
                formatter.write_str("an unknown attempt status resolves to nothing")
            }
            Self::RetryWithoutDedupe { operation } => write!(
                formatter,
                "a retry of {operation}, whose replay is not safe, with no dedupe level"
            ),
            Self::RecoveryDomainForeign { expected, found } => write!(
                formatter,
                "an attempt of {found} presented to the provider of {expected}"
            ),
            Self::RecoveryFunctionMissing { function } => {
                write!(formatter, "the declared level requires {function}")
            }
            Self::RecoveryCertificateForeign { expected, found } => write!(
                formatter,
                "a certificate of {found} presented for {expected}"
            ),
            Self::RecoverySequenceExhausted { at } => {
                write!(
                    formatter,
                    "the recovery-domain sequence is exhausted at {at}"
                )
            }
            Self::RecoveryDeadlineOverflow => {
                formatter.write_str("domain time overflowed while deriving a deadline")
            }
        }
    }
}

impl Error for ExecutorRefusal {}
