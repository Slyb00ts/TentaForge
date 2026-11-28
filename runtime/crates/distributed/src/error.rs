// =============================================================================
// File: error.rs
// Description: What a handoff refuses, and the three declarations chapter 30 asks of every refusal.
// Example: return Err(HandoffError::new(HandoffErrorKind::QuiescingIsNotProofOfNoWriters));
// =============================================================================

//! One closed list of refusals, no `Other`, no `Unknown`, no `Default`. An unknown epoch state, an
//! unknown operation kind and an unknown wire tag are each a named variant rather than a value that
//! falls through to something permissive.
//!
//! ## Why there is no `ErrorClass` here
//!
//! Chapter 30 specifies a seven-arm cross-layer `ErrorClass` and it exists nowhere in this
//! workspace. `TF-P02-025` measured that and declined to write a private copy; `TF-P02-026`
//! declined for the same reason. A third private copy would be the duplicate both of them avoided,
//! so this crate declares the three questions chapter 30 requires of a refusal — retryability,
//! scope and resource invalidation — using [`Retryability`], [`FailureScope`] and
//! [`ResourceInvalidation`], which are `tenta-transport`'s and are already shared with
//! `tenta-collectives`. Creating the cross-layer enum stays routed and unowned.
//!
//! ## The cause chain is not optional
//!
//! Chapter 30: a layer does not map another layer's failure onto its own class without keeping the
//! original. Every `From` here attaches the original, and [`HandoffError::source`] hands it back.

use std::error::Error;
use std::fmt;
use tenta_collectives::CollectiveError;
use tenta_core_types::CoreError;
use tenta_executor::error::ExecutorRefusal;
use tenta_request_runtime::StepCommitRefusal;
use tenta_security::SecurityRefusal;
use tenta_state::StateId;
use tenta_state::StateRefusal;
use tenta_transport::error::{FailureScope, ResourceInvalidation, Retryability};
use tenta_transport::{TransportError, TransportErrorKind};

pub type HandoffResult<T> = Result<T, HandoffError>;

/// Which field of a [`crate::versions::StateVersionSetEntry`] disagreed.
///
/// Named rather than a string: chapter 29 lists exactly these, and a mismatch report that could
/// name a field nobody checks would be a report about nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VersionSetField {
    Version,
    WriterEpoch,
    StateHash,
    NumericalLineageRoot,
    ErrorContract,
    EncodingMapRoot,
}

impl VersionSetField {
    pub const ALL: [Self; 6] = [
        Self::Version,
        Self::WriterEpoch,
        Self::StateHash,
        Self::NumericalLineageRoot,
        Self::ErrorContract,
        Self::EncodingMapRoot,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Version => "version",
            Self::WriterEpoch => "writer epoch",
            Self::StateHash => "state hash",
            Self::NumericalLineageRoot => "numerical lineage root",
            Self::ErrorContract => "error contract",
            Self::EncodingMapRoot => "encoding map root",
        }
    }
}

impl fmt::Display for VersionSetField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which field of a [`crate::versions::StateRepresentationActivationEntry`] disagreed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ActivationField {
    Placement,
    StateKind,
    RepresentationGeneration,
    BlockReplicaSetRoot,
    RepresentationManifestHash,
}

impl ActivationField {
    pub const ALL: [Self; 5] = [
        Self::Placement,
        Self::StateKind,
        Self::RepresentationGeneration,
        Self::BlockReplicaSetRoot,
        Self::RepresentationManifestHash,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Placement => "target placement",
            Self::StateKind => "state kind",
            Self::RepresentationGeneration => "representation generation",
            Self::BlockReplicaSetRoot => "block replica set root",
            Self::RepresentationManifestHash => "representation manifest hash",
        }
    }
}

impl fmt::Display for ActivationField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which projection of the safe point disagreed with the version set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProjectionField {
    LogicalStateVersions,
    NumericalLineages,
}

impl ProjectionField {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LogicalStateVersions => "logical state versions",
            Self::NumericalLineages => "numerical lineages",
        }
    }
}

impl fmt::Display for ProjectionField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which clause of a published owner record the compare-and-swap found different.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OwnerField {
    HandoffEpoch,
    StateVersionSet,
    ActivationSet,
    ImportCommit,
    ImportBodyHash,
    DurabilityProof,
    BackendIncarnation,
    SecurityClaims,
    StateFingerprint,
}

impl OwnerField {
    pub const ALL: [Self; 9] = [
        Self::HandoffEpoch,
        Self::StateVersionSet,
        Self::ActivationSet,
        Self::ImportCommit,
        Self::ImportBodyHash,
        Self::DurabilityProof,
        Self::BackendIncarnation,
        Self::SecurityClaims,
        Self::StateFingerprint,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HandoffEpoch => "handoff epoch",
            Self::StateVersionSet => "state version set",
            Self::ActivationSet => "target representation activation set",
            Self::ImportCommit => "import commit",
            Self::ImportBodyHash => "import body hash",
            Self::DurabilityProof => "durability proof",
            Self::BackendIncarnation => "target backend incarnation",
            Self::SecurityClaims => "security claims",
            Self::StateFingerprint => "state numerical fingerprint",
        }
    }
}

impl fmt::Display for OwnerField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which member of the imported head did not match the verified body bit for bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImportedHeadField {
    StateVersions,
    TargetRepresentationActivations,
    PendingOutbox,
    SourceHead,
    SafePoint,
    ResumeDescriptor,
    BodyHash,
    DurabilityProof,
}

impl ImportedHeadField {
    pub const ALL: [Self; 8] = [
        Self::StateVersions,
        Self::TargetRepresentationActivations,
        Self::PendingOutbox,
        Self::SourceHead,
        Self::SafePoint,
        Self::ResumeDescriptor,
        Self::BodyHash,
        Self::DurabilityProof,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StateVersions => "state versions",
            Self::TargetRepresentationActivations => "target representation activations",
            Self::PendingOutbox => "pending outbox",
            Self::SourceHead => "source head",
            Self::SafePoint => "imported safe point",
            Self::ResumeDescriptor => "imported resume descriptor",
            Self::BodyHash => "body hash",
            Self::DurabilityProof => "durability proof",
        }
    }
}

impl fmt::Display for ImportedHeadField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which component of a handoff was absent.
///
/// Chapter 29 names seven, and the card asks for one refusal per component. They are an enum rather
/// than seven variants so that `handoff_component_table_is_complete` can walk them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HandoffComponent {
    CanonicalSourceHead,
    CommittedSafePoint,
    ResumeDescriptor,
    StateVersionSet,
    PendingOutbox,
    ImmutableClaims,
    StateImportAuthorization,
    HandoffPublishAuthorization,
}

impl HandoffComponent {
    /// Every component a handoff is refused without. Both authorizations are here, separately,
    /// because one token covering both operations is the defect chapter 33 names by hand.
    pub const ALL: [Self; 8] = [
        Self::CanonicalSourceHead,
        Self::CommittedSafePoint,
        Self::ResumeDescriptor,
        Self::StateVersionSet,
        Self::PendingOutbox,
        Self::ImmutableClaims,
        Self::StateImportAuthorization,
        Self::HandoffPublishAuthorization,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CanonicalSourceHead => "canonical source head",
            Self::CommittedSafePoint => "committed safe point",
            Self::ResumeDescriptor => "canonical resume descriptor",
            Self::StateVersionSet => "state version set",
            Self::PendingOutbox => "pending unacknowledged outbox",
            Self::ImmutableClaims => "immutable handoff claims",
            Self::StateImportAuthorization => "state import authorization",
            Self::HandoffPublishAuthorization => "handoff publish authorization",
        }
    }
}

impl fmt::Display for HandoffComponent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Everything this crate refuses. Closed; there is no catch-all arm.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HandoffErrorKind {
    // ---- epoch state machine -----------------------------------------------
    /// A durable record named an epoch state this build does not know. Never a default.
    UnknownEpochState {
        code: u32,
    },
    /// A transition the table does not hold.
    IllegalEpochTransition {
        from: &'static str,
        to: &'static str,
    },
    /// `Quiescing` refuses new steps.
    NewStepRefusedWhileQuiescing,
    /// A final commit that was not admitted before the switch to `Quiescing`.
    FinalCommitNotAdmittedBeforeQuiescing,
    /// `Quiescing` was offered as evidence that no writer remains. It is not.
    QuiescingIsNotProofOfNoWriters,
    /// A write from an epoch the control plane has fenced.
    WriteFromFencedEpoch,
    /// A commit from an epoch the control plane has fenced.
    CommitFromFencedEpoch,
    /// A callback from an epoch the control plane has fenced.
    CallbackFromFencedEpoch,
    /// The final delta was closed before the fence was durable.
    FinalDeltaBeforeDurableFence,
    /// A cancellation offered after the fence. After `Fenced` the old writer is never reactivated.
    CancellationAfterFence,
    /// The old writer's re-check failed, so the last previously committed set stands.
    FinalCommitNotAuthorized,

    // ---- components --------------------------------------------------------
    /// A handoff arrived without one of the components chapter 29 requires.
    MissingComponent {
        component: HandoffComponent,
    },
    /// One admission was offered for both operations.
    SingleAdmissionForBothOperations,
    /// The token's own payload hash is not the hash of the body it was presented with.
    ///
    /// Distinct from [`Self::OwnerRecordMismatch`] and from
    /// [`Self::ImportedHeadDiffersFromBody`]: neither of those is a statement about the
    /// authority-issued payload hash, and reporting all three as one refusal made a
    /// whole-record mismatch indistinguishable from a difference in the import body hash.
    AuthorizationPayloadMismatch {
        admission: u64,
    },
    /// The import commit named an import identity or a proof identity other than the staged one.
    ImportCommitIdentityMismatch {
        expected: u64,
        found: u64,
    },
    /// The body names a set of immutable claims other than the one verification established.
    ImmutableClaimsMismatch,
    /// The body's handoff epoch is not the epoch the verification was carried out for.
    HandoffEpochMismatch {
        body: u64,
        verified: u64,
    },

    // ---- state version set -------------------------------------------------
    EmptyStateVersionSet,
    DuplicateStateInVersionSet {
        state: StateId,
    },
    StateVersionSetEntryMissing {
        state: StateId,
    },
    StateVersionSetEntryUnexpected {
        state: StateId,
    },
    StateVersionSetEntryMismatch {
        state: StateId,
        field: VersionSetField,
    },
    StateVersionSetHashMismatch,
    /// The set carried more entries than this build will read from an untrusted peer.
    StateVersionSetTooLarge {
        count: u64,
        limit: u64,
    },

    // ---- activation set ----------------------------------------------------
    DuplicateStateInActivationSet {
        state: StateId,
    },
    ActivationSetEntryMissing {
        state: StateId,
    },
    ActivationSetEntryUnexpected {
        state: StateId,
    },
    ActivationSetEntryMismatch {
        state: StateId,
        field: ActivationField,
    },
    ActivationSetRootMismatch,

    // ---- source head, safe point, resume -----------------------------------
    SourceHeadHashMismatch,
    SourceHeadForAnotherRequest,
    ResumeDescriptorHashMismatch,
    /// A maintenance link pointed at a descriptor the store does not hold.
    ResumeChainBroken,
    /// A maintenance link moved the workload position, which maintenance may never do.
    ResumeChainMovesPosition,
    /// The chain of maintenance links did not terminate inside the declared bound.
    ResumeChainTooLong {
        limit: u64,
    },
    SafePointProjectionMismatch {
        field: ProjectionField,
    },
    SafePointForAnotherRequest,

    // ---- exactness ---------------------------------------------------------
    /// The import changed the numerical quality of a state. Only exact relocation or repack is
    /// legal before the owner compare-and-swap.
    LossyTransformationDuringImport {
        state: StateId,
    },
    /// The transferred fingerprint is not the one the source committed.
    FingerprintChangedDuringImport,

    // ---- body, proof, payloads --------------------------------------------
    /// The proof attests a body other than the one presented.
    ProofBodyHashMismatch,
    /// The proof's payload set is not the transitive set reachable from the body.
    ProofPayloadSetMismatch,
    /// The proof's class is not the class pinned for the request.
    ProofDurabilityClassMismatch,
    /// `DurableReplicated` without a quorum certificate.
    QuorumRequiredButAbsent,
    /// A quorum certificate that does not reach its own declared threshold.
    QuorumBelowThreshold {
        acknowledged: u64,
        required: u64,
    },
    /// A payload the body names is not on the medium.
    PayloadNotDurable {
        name: String,
    },
    /// The body carries its own hash or its proof, which would close a cycle.
    HandoffReferenceGraphHasCycle,

    // ---- pending outbox ----------------------------------------------------
    PendingOutboxFirstUnackedNotCursorSuccessor {
        expected: u64,
        found: u64,
    },
    PendingOutboxGap {
        expected: u64,
        found: u64,
    },
    PendingOutboxDuplicateRange {
        sequence: u64,
    },
    PendingOutboxEndsDisagree,
    PendingOutboxChecksumMismatch {
        sequence: u64,
    },
    PendingOutboxRecordEmpty,
    PendingOutboxPayloadSetMismatch,
    PendingOutboxTooLarge {
        count: u64,
        limit: u64,
    },
    /// A resume that cannot establish the cursor unambiguously ends the request.
    AmbiguousAckCursor,

    // ---- import transaction -----------------------------------------------
    ImportedHeadDiffersFromBody {
        field: ImportedHeadField,
    },
    ImportAlreadyInstalled {
        import: u64,
    },
    ImportNotInstalled {
        import: u64,
    },
    ImportIsOrphan {
        import: u64,
    },
    /// The medium stopped part-way through the sequence.
    StoreInterrupted {
        after: usize,
    },
    /// A record the store expected is not on the medium.
    RecordNotFound {
        name: String,
    },
    /// A record on the medium did not decode.
    RecordCorrupt {
        name: String,
    },

    // ---- ownership ---------------------------------------------------------
    OwnerAlreadyPublished {
        request: u64,
        owner: u64,
    },
    OwnerRecordMismatch {
        field: OwnerField,
    },
    /// The proposed owner is not a member of the communicator at the applied epoch.
    OwnerNotAMember {
        node: u64,
    },
    NoOwnerPublished {
        request: u64,
    },
    /// The first commit of a new owner anchored at a genesis rather than at the imported head.
    FirstCommitMustAnchorToImportedHead,
    /// The first commit of a new owner named a head other than the locally installed one.
    FirstCommitAnchorMismatch,

    // ---- garbage collection ------------------------------------------------
    PayloadCoveredByActiveProof {
        name: String,
    },
    PayloadStillReferenced {
        name: String,
        holders: usize,
    },

    // ---- wire --------------------------------------------------------------
    WireTruncated {
        needed: usize,
        available: usize,
    },
    WireUnknownVersion {
        version: u32,
    },
    WireCountTooLarge {
        count: u64,
        limit: u64,
    },
    WireUnknownTag {
        tag: u8,
    },
    WireTrailingBytes {
        remaining: usize,
    },
    WireArithmeticOverflow,
    WireMalformedText,
    /// An identity read back as zero. Zero is the vacant slot everywhere in this tree.
    ZeroIdentity {
        subject: &'static str,
    },
    /// A fragment kind this build does not know. `StepOutputFragment` is `non_exhaustive` and
    /// belongs to another crate, so the wildcard arm is required — and it is a refusal.
    UnknownOutboxFragmentKind,
    /// A recovery record whose payloads this build cannot enumerate. A proof cannot honestly cover
    /// a payload set it could not walk, so this refuses rather than reporting an empty one.
    UnknownRecoveryRecordKind,

    // ---- mapped from another layer, original kept in the cause chain -------
    Core,
    Executor,
    Security,
    StepCommit,
    State,
    Transport,
    Collective,
}

/// One refusal: what happened, and — when this layer mapped somebody else's failure — the original.
#[derive(Debug)]
pub struct HandoffError {
    kind: HandoffErrorKind,
    cause: Option<Box<dyn Error + Send + Sync + 'static>>,
}

impl HandoffError {
    #[must_use]
    pub const fn new(kind: HandoffErrorKind) -> Self {
        Self { kind, cause: None }
    }

    /// Attaches the original failure this one was mapped from.
    #[must_use]
    pub fn with_cause<E>(mut self, cause: E) -> Self
    where
        E: Error + Send + Sync + 'static,
    {
        self.cause = Some(Box::new(cause));
        self
    }

    #[must_use]
    pub const fn kind(&self) -> &HandoffErrorKind {
        &self.kind
    }

    /// Whether a retry could change the answer.
    #[must_use]
    pub fn retryability(&self) -> Retryability {
        self.declare().0
    }

    /// How far the failure reaches.
    #[must_use]
    pub fn scope(&self) -> FailureScope {
        self.declare().1
    }

    /// What the failure kills.
    #[must_use]
    pub fn invalidation(&self) -> ResourceInvalidation {
        self.declare().2
    }

    /// The three declarations, decided in one exhaustive match with no wildcard arm.
    ///
    /// Three separate matches over seventy variants drift the moment somebody adds a variant to two
    /// of them; one cannot. A new variant does not compile until it has been classified.
    fn declare(&self) -> (Retryability, FailureScope, ResourceInvalidation) {
        use HandoffErrorKind as Kind;
        match &self.kind {
            // The old writer is dead and the epoch is spent. Asking again does not un-fence it.
            Kind::UnknownEpochState { .. }
            | Kind::IllegalEpochTransition { .. }
            | Kind::WriteFromFencedEpoch
            | Kind::CommitFromFencedEpoch
            | Kind::CallbackFromFencedEpoch
            | Kind::CancellationAfterFence
            | Kind::QuiescingIsNotProofOfNoWriters
            | Kind::FinalDeltaBeforeDurableFence
            | Kind::OwnerAlreadyPublished { .. }
            | Kind::OwnerRecordMismatch { .. }
            | Kind::OwnerNotAMember { .. }
            | Kind::NoOwnerPublished { .. } => (
                Retryability::Never,
                FailureScope::Transfer,
                ResourceInvalidation::Lease,
            ),

            // A step that arrived at the wrong moment. The handoff itself is intact, and the step
            // belongs to the new owner once the publication lands.
            Kind::NewStepRefusedWhileQuiescing
            | Kind::FinalCommitNotAdmittedBeforeQuiescing
            | Kind::FinalCommitNotAuthorized
            | Kind::ImportAlreadyInstalled { .. }
            | Kind::ImportNotInstalled { .. }
            | Kind::ImportIsOrphan { .. } => (
                Retryability::AfterBackoff,
                FailureScope::Request,
                ResourceInvalidation::None,
            ),

            // The medium stopped, or a record is not where it should be. Recovery reopens and
            // reads; the transfer that was in flight is not resumable as it stands.
            Kind::StoreInterrupted { .. }
            | Kind::RecordNotFound { .. }
            | Kind::RecordCorrupt { .. }
            | Kind::PayloadNotDurable { .. } => (
                Retryability::IfIdempotent,
                FailureScope::Transfer,
                ResourceInvalidation::None,
            ),

            // Everything the target checked and found wrong. A second copy of the same bytes is
            // the same wrong bytes, and what is invalidated is the transfer.
            Kind::MissingComponent { .. }
            | Kind::SingleAdmissionForBothOperations
            | Kind::AuthorizationPayloadMismatch { .. }
            | Kind::ImportCommitIdentityMismatch { .. }
            | Kind::ImmutableClaimsMismatch
            | Kind::HandoffEpochMismatch { .. }
            | Kind::EmptyStateVersionSet
            | Kind::DuplicateStateInVersionSet { .. }
            | Kind::StateVersionSetEntryMissing { .. }
            | Kind::StateVersionSetEntryUnexpected { .. }
            | Kind::StateVersionSetEntryMismatch { .. }
            | Kind::StateVersionSetHashMismatch
            | Kind::StateVersionSetTooLarge { .. }
            | Kind::DuplicateStateInActivationSet { .. }
            | Kind::ActivationSetEntryMissing { .. }
            | Kind::ActivationSetEntryUnexpected { .. }
            | Kind::ActivationSetEntryMismatch { .. }
            | Kind::ActivationSetRootMismatch
            | Kind::SourceHeadHashMismatch
            | Kind::SourceHeadForAnotherRequest
            | Kind::ResumeDescriptorHashMismatch
            | Kind::ResumeChainBroken
            | Kind::ResumeChainMovesPosition
            | Kind::ResumeChainTooLong { .. }
            | Kind::SafePointProjectionMismatch { .. }
            | Kind::SafePointForAnotherRequest
            | Kind::LossyTransformationDuringImport { .. }
            | Kind::FingerprintChangedDuringImport
            | Kind::ProofBodyHashMismatch
            | Kind::ProofPayloadSetMismatch
            | Kind::ProofDurabilityClassMismatch
            | Kind::QuorumRequiredButAbsent
            | Kind::QuorumBelowThreshold { .. }
            | Kind::HandoffReferenceGraphHasCycle
            | Kind::PendingOutboxFirstUnackedNotCursorSuccessor { .. }
            | Kind::PendingOutboxGap { .. }
            | Kind::PendingOutboxDuplicateRange { .. }
            | Kind::PendingOutboxEndsDisagree
            | Kind::PendingOutboxChecksumMismatch { .. }
            | Kind::PendingOutboxRecordEmpty
            | Kind::PendingOutboxPayloadSetMismatch
            | Kind::PendingOutboxTooLarge { .. }
            | Kind::ImportedHeadDiffersFromBody { .. }
            | Kind::FirstCommitMustAnchorToImportedHead
            | Kind::FirstCommitAnchorMismatch
            | Kind::WireTruncated { .. }
            | Kind::WireUnknownVersion { .. }
            | Kind::WireCountTooLarge { .. }
            | Kind::WireUnknownTag { .. }
            | Kind::WireTrailingBytes { .. }
            | Kind::WireArithmeticOverflow
            | Kind::WireMalformedText
            | Kind::ZeroIdentity { .. }
            | Kind::UnknownOutboxFragmentKind
            | Kind::UnknownRecoveryRecordKind => (
                Retryability::Never,
                FailureScope::Transfer,
                ResourceInvalidation::None,
            ),

            // An ambiguous cursor ends the request rather than promising exactly-once, and a
            // collector that would have freed live bytes is a bug in the caller's accounting.
            Kind::AmbiguousAckCursor
            | Kind::PayloadCoveredByActiveProof { .. }
            | Kind::PayloadStillReferenced { .. } => (
                Retryability::Never,
                FailureScope::Request,
                ResourceInvalidation::None,
            ),

            // Mapped from another layer. The declaration is this layer's answer about a handoff;
            // the original is in the cause chain and keeps its own.
            Kind::Core | Kind::Executor | Kind::StepCommit | Kind::State | Kind::Security => (
                Retryability::Never,
                FailureScope::Request,
                ResourceInvalidation::None,
            ),
            Kind::Transport | Kind::Collective => (
                Retryability::IfIdempotent,
                FailureScope::Transfer,
                ResourceInvalidation::None,
            ),
        }
    }
}

impl fmt::Display for HandoffError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?}", self.kind)
    }
}

impl Error for HandoffError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.cause
            .as_ref()
            .map(|cause| cause.as_ref() as &(dyn Error + 'static))
    }
}

impl PartialEq for HandoffError {
    /// The kind, and not the cause chain. Two refusals are the same refusal or they are not; which
    /// original a mapping happened to carry is evidence, not identity.
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
    }
}

impl Eq for HandoffError {}

impl From<CoreError> for HandoffError {
    fn from(error: CoreError) -> Self {
        Self::new(HandoffErrorKind::Core).with_cause(error)
    }
}

impl From<ExecutorRefusal> for HandoffError {
    fn from(error: ExecutorRefusal) -> Self {
        Self::new(HandoffErrorKind::Executor).with_cause(error)
    }
}

impl From<SecurityRefusal> for HandoffError {
    fn from(error: SecurityRefusal) -> Self {
        Self::new(HandoffErrorKind::Security).with_cause(error)
    }
}

impl From<StepCommitRefusal> for HandoffError {
    fn from(error: StepCommitRefusal) -> Self {
        Self::new(HandoffErrorKind::StepCommit).with_cause(error)
    }
}

impl From<StateRefusal> for HandoffError {
    fn from(error: StateRefusal) -> Self {
        Self::new(HandoffErrorKind::State).with_cause(error)
    }
}

impl From<TransportError> for HandoffError {
    fn from(error: TransportError) -> Self {
        // A fenced epoch is not a generic transport failure: it is the one answer this layer acts
        // on differently, so it keeps its own kind — with the original still in the chain.
        let kind = if matches!(error.kind(), TransportErrorKind::FencedEpoch { .. }) {
            HandoffErrorKind::WriteFromFencedEpoch
        } else {
            HandoffErrorKind::Transport
        };
        Self::new(kind).with_cause(error)
    }
}

impl From<CollectiveError> for HandoffError {
    fn from(error: CollectiveError) -> Self {
        Self::new(HandoffErrorKind::Collective).with_cause(error)
    }
}
