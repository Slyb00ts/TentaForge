// =============================================================================
// File: error.rs
// Description: Every refusal of the state runtime. A stale version, a fenced writer and a lost CAS
//              are values a caller must handle, never a write that reconciles itself.
// Example: runtime.append(...)? // Err(StateRefusal::StaleVersion { .. })
// =============================================================================

use crate::identity::{SecurityScopeId, StateId, StateTypeId};
use std::error::Error;
use std::fmt;
use tenta_core_types::{BindingGeneration, CoreError, StateVersion, TenantId, WriterEpoch};
use tenta_memory::MemoryRefusal;

/// Every refusal this crate can produce.
///
/// `#[non_exhaustive]`, no `Other`, no `Unknown`, no `Default`. Two of these — [`Self::StaleVersion`]
/// and [`Self::LostPublicationRace`] — are the ones the card is really about: a write that lost is
/// not a write that needs reconciling, and a CAS that failed is never a success.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StateRefusal {
    Core(CoreError),
    Memory(Box<MemoryRefusal>),
    Device(Box<tenta_device::DeviceError>),
    Numeric(Box<tenta_quant::NumericError>),

    AssociationOwnerMismatch,
    AssociationOwnerShared,
    AssociationOwnerGone,
    AssociationUnknown {
        reservation: u64,
    },
    AssociationNotReserved {
        reservation: u64,
    },
    AssociationAlreadyConfirmed {
        reservation: u64,
    },
    AssociationGenerationMismatch {
        expected: BindingGeneration,
        observed: BindingGeneration,
    },
    AssociationClaimMismatch,
    AssociationLimitExceeded {
        limit: usize,
    },
    AssociationAllocationFailed,
    AssociationPlanIdentityFailed,

    /// An append or a publish against a version that is no longer the published one. Both versions
    /// are carried: a caller that only knows it lost cannot tell a retry from a bug.
    StaleVersion {
        expected: StateVersion,
        published: StateVersion,
    },
    /// A writer whose epoch was fenced. It is refused even when its `expected_version` is right,
    /// because the version being right is exactly what a fenced writer would still believe.
    FencedWriter {
        held: WriterEpoch,
        current: WriterEpoch,
    },
    /// A writer lease that is not the live one, or one that was already released.
    WriterLeaseNotActive,
    /// Two writers for one logical state. Single-writer is not advice.
    WriterAlreadyLeased {
        holder: WriterEpoch,
    },
    /// A compare-and-swap that another publication won. The prepared target is invalidated and the
    /// published state is the previous one, whole.
    LostPublicationRace {
        expected: StateVersion,
        published: StateVersion,
    },
    /// One of this crate's identities constructed from zero, named by which one.
    ///
    /// `tenta-core-types`' `IdentityKind` has no variant for a logical state, a state semantic, a
    /// security scope, a model version or a safe point, so reusing `CoreError::ZeroIdentity` here
    /// meant every one of the five reported a zero *tensor* identity — a type that was not
    /// involved. The subject is the identity's own name instead, the way `tenta-request-runtime`
    /// already does it.
    ZeroIdentity {
        subject: &'static str,
    },

    /// A fork of a version that was never published.
    ForkOfUncommittedVersion {
        requested: StateVersion,
    },
    /// A fork asked for outside a committed safe point.
    ForkOutsideSafePoint,
    /// A checkpoint asked for at a safe point the backend did not declare it allows.
    SafePointNotAllowedByBackend {
        safe_point: crate::identity::SafePointId,
    },
    /// A safe point that names a version other than the published one.
    SafePointVersionMismatch {
        at: StateVersion,
        published: StateVersion,
    },
    /// A write to a range that was frozen by a fork.
    FrozenPrefix {
        at: u64,
    },

    /// A logical state nobody created.
    UnknownState {
        id: StateId,
    },
    /// A representation nobody registered for this state.
    UnknownRepresentation {
        id: StateId,
    },
    /// A representation registered twice under one canonical description.
    DuplicateRepresentation {
        id: StateId,
    },
    /// A lookup whose digest matched an entry whose fields do not. A finding, not a substitution.
    RepresentationDigestCollision {
        id: StateId,
    },
    /// A second operation on a description whose first one has not finished.
    ///
    /// The registry decides a registration or a release *before* the physical half of it runs, and
    /// holds the decision — a claim — until the backend answers. While a claim stands the
    /// description is not registrable, not relocatable and not resolvable, which is exactly what it
    /// was under the single lock scope this replaced; the difference is that a backend refusal
    /// gives the description back rather than leaving it named by nothing.
    RepresentationClaimInFlight {
        id: StateId,
    },

    /// A resolution from another tenant or another security scope.
    CrossScopeResolution {
        expected: (TenantId, SecurityScopeId),
        observed: (TenantId, SecurityScopeId),
    },

    /// A release or a generation change of something a lease still protects.
    GenerationProtectedByLease {
        active: usize,
    },
    /// A read lease that is not live.
    ReadLeaseNotActive,

    /// A `Custom` kind whose semantic nobody registered.
    UnregisteredSemantic {
        id: StateTypeId,
    },
    /// A semantic registered twice.
    DuplicateSemantic {
        id: StateTypeId,
    },
    /// A semantic name outside the canonical charset. The name is what a manifest matches on, so a
    /// spelling nobody can reproduce is not a name.
    MalformedSemanticName,

    /// A range that ends before it starts.
    InvertedRange {
        start: u64,
        end: u64,
    },
    /// A range that would run past the end of the number line.
    RangeOverflow {
        at: u64,
    },
    /// A position outside the state's own range. Truncation is not decided here: the state runtime
    /// says the range does not cover it and leaves the policy above.
    OutsideRange {
        position: u64,
    },

    /// A window operation that would leave the window inconsistent with its policy.
    WindowPolicyViolated {
        subject: WindowSubject,
    },
    /// A window shift asked for on a policy that has no window.
    NoWindowToShift,
    /// An eviction of positions a layer of this state still attends to.
    ///
    /// Chapter 17.1 makes eviction "of blocks outside the window" an operation of the runtime, so
    /// the window is what decides what is outside. `attended_from` is the first position any layer
    /// still reads: an eviction may take everything below it and nothing at or above it.
    EvictionInsideWindow {
        position: u64,
        attended_from: u64,
    },

    /// A transcode path that does not exist in the declared graph.
    NoTranscodePath,
    /// A transcode edge whose declared cost or determinism this build does not know.
    UnknownTranscodeEdge,

    /// A backend that was asked for an operation it did not declare. Undeclared is "no", never a
    /// silent emulation.
    OperationNotDeclared {
        operation: BackendOperation,
    },
    /// A backend that declared block-addressable state and answered with one opaque checkpoint.
    OpaqueCheckpointIsNotBlockAddressable,
    /// A backend answer that does not describe the state it was asked about.
    BackendAnswerMismatch {
        operation: BackendOperation,
    },

    /// A migration step taken out of order.
    MigrationOutOfOrder {
        from: MigrationPhase,
        to: MigrationPhase,
    },
    /// A migration whose target failed verification. Nothing is published.
    MigrationVerificationFailed {
        subject: VerificationSubject,
    },

    /// A profile nobody registered under that name.
    ProfileNotFound {
        name: String,
    },
    /// Two profiles agreeing on a name and differing where the identity says they may not. The
    /// field is named because a version skew and a body that moved under a stable version are two
    /// different operational problems.
    ProfileConflict {
        name: String,
        field: crate::encoding::profile::ProfileField,
    },
    /// A profile using a numeric code its schema does not admit.
    CodeNotAdmittedBySchema {
        code: crate::encoding::schema::CodeKind,
    },
    /// A writeback step taken out of order.
    WritebackOutOfOrder {
        from: crate::tiering::writeback::WritebackPhase,
        to: crate::tiering::writeback::WritebackPhase,
    },
    /// A writeback whose source generation moved while it ran. Its bytes are correct and describe
    /// something that is gone.
    WritebackStale {
        expected: tenta_memory::ReplicaSetGeneration,
        observed: tenta_memory::ReplicaSetGeneration,
    },
    /// A writeback that was cancelled before it published.
    WritebackCancelled,
    /// A volatile tier asked for a durability proof. It has nothing to prove and answering with one
    /// would be answering with a claim.
    VolatileTierHasNoProof,
    /// A write-ahead record that stops before it ends.
    WalRecordTruncated,
    /// A key whose material this implementation does not hold.
    ///
    /// Not a state: an absence. It is what a destroyed key looks like below the key ring, and it is
    /// how "there is nothing to open with" is distinguished from "a flag says no".
    KeyMaterialAbsent {
        key: crate::tiering::aead::KeyId,
        version: crate::tiering::aead::KeyVersion,
    },
    /// A write-ahead record whose checksum does not match its contents.
    WalChecksumMismatch,
    /// A publication that crossed a different number of barriers than the sequence declares.
    ///
    /// The durability proof carries the count the run actually took. If it disagrees with
    /// `WalStep::BARRIERS`, the proof describes a sequence that did not happen and no proof is
    /// issued at all.
    WalBarrierCountMismatch {
        crossed: usize,
        declared: usize,
    },
    /// A manifest body that is not a manifest body.
    ManifestTruncated,
    /// A WAL intent record with a refcount per prepared object missing, spare, or zero.
    WalRefcountMismatch {
        objects: usize,
        refcounts: usize,
    },
    /// A published manifest body whose refcount table does not count its own logical names.
    ManifestRefcountMismatch {
        objects: usize,
        refcounts: usize,
    },
    /// A block the medium does not hold.
    BlockNotOnMedium,
    /// A block called clean without the sealed identity that would make it so.
    CleanWithoutSealedIdentity,
    /// A block called clean without a durability proof.
    CleanWithoutDurabilityProof,
    /// A content hash or checksum that does not match the bytes.
    ChecksumMismatch,
    /// A durability proof for another manifest or another payload set.
    DurabilityProofForAnotherPayload,
    /// The store stopped. What a process that died looks like from this side.
    StoreInterrupted {
        after: usize,
    },
    /// The medium refused. The kind is kept; the path is not, because a path from a configuration
    /// tree is still input.
    StoreIo {
        kind: std::io::ErrorKind,
    },
    /// A manifest naming one block twice.
    DuplicateManifestBlock {
        block: tenta_memory::LogicalStateBlockId,
    },
    /// A manifest that does not name the block a change was asked for.
    UnknownManifestBlock {
        block: tenta_memory::LogicalStateBlockId,
    },
    /// Two manifests whose replica-set roots agree and whose leaves do not, or the reverse. A
    /// finding: a root is a lookup key and a lookup key is never a proof.
    ReplicaRootCollision,
    /// An object set the collector does not know about.
    UnknownObjectSet,
    /// An object set something still references, and which class.
    ObjectSetStillReferenced {
        class: crate::tiering::gc::ReferenceClass,
    },
    /// The associated data does not match what the envelope was sealed under. Refused before any
    /// plaintext exists.
    AeadAadMismatch,
    /// The authentication tag does not verify. `Corrupt`, and no plaintext.
    AeadTagMismatch,
    /// A field name that is not a field of the associated data.
    UnknownAadField {
        field: String,
    },
    /// A key nobody installed.
    UnknownKey {
        key: crate::tiering::aead::KeyId,
        version: crate::tiering::aead::KeyVersion,
    },
    /// A key installed twice.
    DuplicateKey {
        key: crate::tiering::aead::KeyId,
        version: crate::tiering::aead::KeyVersion,
    },
    /// A key whose state does not admit what was asked of it.
    KeyStateForbids {
        key: crate::tiering::aead::KeyId,
        version: crate::tiering::aead::KeyVersion,
        state: crate::tiering::aead::KeyState,
    },
    /// A key lifecycle move backwards. There is no way back from destroyed.
    KeyLifecycleOutOfOrder {
        from: crate::tiering::aead::KeyState,
        to: crate::tiering::aead::KeyState,
    },
    /// A key something still depends on. Destroying it would make live data unreadable.
    KeyStillHeld {
        key: crate::tiering::aead::KeyId,
        hold: crate::tiering::aead::KeyHold,
    },
    /// The nonce space of a key is exhausted. Refused rather than wrapped: a wrapped nonce is a
    /// reused nonce.
    NonceSpaceExhausted {
        key: crate::tiering::aead::KeyId,
        version: crate::tiering::aead::KeyVersion,
    },
    /// An exact transcode whose new map is not exact. It would be a lossy change published without
    /// a maintenance commit.
    ExactTranscodeIsNotExact,
    /// A plan over a lossy edge whose error contract nobody pinned.
    LossyEdgeWithoutContract {
        contract: crate::encoding::error_contract::StateErrorContractId,
    },
    /// A plan over a lossy edge whose contract names no quality profile. There is nothing to
    /// conform against, so there is no legal plan.
    LossyEdgeWithoutQualityProfile {
        contract: crate::encoding::error_contract::StateErrorContractId,
    },
    /// A transition whose target version is not the one its source expects.
    TransitionVersionMismatch {
        source: StateVersion,
        target: StateVersion,
    },
    /// A transition nobody prepared, or one that was already activated or collected.
    UnknownTransition {
        id: u64,
    },
    /// Exact backing evidence for another state.
    ExactBackingForAnotherState,
    /// Exact backing evidence for another version.
    ExactBackingForAnotherVersion {
        expected: StateVersion,
        observed: StateVersion,
    },
    /// Exact backing evidence that does not cover the range being restored. Evidence for half a
    /// state restores half a state.
    ExactBackingDoesNotCover {
        requested: crate::identity::StateRange,
        covered: crate::identity::StateRange,
    },
    /// Exact backing evidence whose own lineage root is not the root of an exact lineage. A lossy
    /// representation is not exact backing for another one.
    ExactBackingIsNotExact {
        lineage_root: String,
    },
    /// Exact backing evidence naming a manifest other than the one the caller holds.
    ExactBackingNamesAnotherManifest {
        expected: String,
        evidence: String,
    },
    /// Exact backing evidence whose content hash is not the content the caller holds.
    ExactBackingContentMismatch {
        expected: String,
        evidence: String,
    },
    /// An encoding map published for a range other than the range the state publishes. Complete
    /// over the map's own range is not complete over the representation.
    EncodingMapRangeMismatch {
        map: crate::identity::StateRange,
        published: crate::identity::StateRange,
    },
    /// A maintenance commit that another maintenance commit beat to the generation.
    LostMaintenanceRace {
        expected: u64,
        published: u64,
    },
    /// A maintenance commit that moved the logical version. It is an append wearing another name.
    MaintenanceChangedVersion {
        expected: StateVersion,
        observed: StateVersion,
    },
    /// The object set is missing something its manifest declares. A primary without its full set
    /// is not published: it would decode to numbers rather than to an error.
    ObjectSetMissingMember,
    /// The object set carries something its manifest does not declare.
    ObjectSetExtraMember,
    /// The object set carries one object twice.
    ObjectSetDuplicate {
        kind: crate::encoding::manifest::StateObjectKind,
    },
    /// An object belonging to another instance or another range. The dangerous one: a sidecar from
    /// the neighbouring range decodes to wrong numbers rather than to a failure.
    ObjectSetForeignMember {
        kind: crate::encoding::manifest::StateObjectKind,
    },
    /// A rule selecting on something its schema does not admit.
    SelectorNotAdmittedBySchema {
        selector: crate::encoding::schema::SelectorKind,
    },
    /// A context no rule matches. There is no default profile: a default is a silent decision
    /// about somebody's numbers.
    NoPolicyRuleMatches,
    /// Two rules of equal priority both matched and the tie-break does not settle it.
    PolicyTie {
        priority: u32,
    },
    /// A span covering no position.
    EmptyEncodingSpan {
        at: u64,
    },
    /// A position the encoding map does not cover. Not "unencoded" — a position nothing can decode.
    EncodingMapGap {
        at: u64,
    },
    /// A position two spans both claim. Nothing says which instance decodes those bytes.
    EncodingMapOverlap {
        at: u64,
    },
    /// Spans that tile the range in a non-canonical order. The order is part of the root.
    EncodingMapDisordered,
    /// A span naming an instance nobody resolved.
    EncodingSpanInstanceMissing,
    /// An algorithmic profile whose registry entry is missing, of another version, or not an
    /// algorithmic semantic at all. A name is not a capability.
    UnregisteredAlgorithm {
        name: String,
        version: u32,
    },
    /// An instance whose identity is not the digest of its own contents.
    InstanceIdentityMismatch,
    /// A schema whose grammar admits no code or no selector. It could never admit a profile.
    EmptySchemaGrammar,
    /// Two error budgets in different units. They are not added: a relative error and a
    /// distribution divergence measure different things, and their sum bounds neither.
    ErrorUnitsDiffer {
        left: crate::encoding::error_contract::ErrorUnit,
        right: crate::encoding::error_contract::ErrorUnit,
    },
    /// The accumulated error is past the contract's limit. This is what makes a plan illegal.
    ErrorBudgetExceeded {
        accumulated: crate::encoding::error_contract::ErrorBudget,
        limit: crate::encoding::error_contract::ErrorBudget,
    },
    /// A Merkle fold that produced no root. Structurally impossible; refused rather than indexed.
    /// The shared Merkle fold produced no root, named by which fold it was.
    ///
    /// It replaces three uses of a single `LineageFoldDefect`, two of which were not lineage folds
    /// at all: one error identity was standing for three different failure concepts because the
    /// fold body — error path included — had been copy-pasted rather than shared.
    MerkleFoldDefect {
        fold: String,
    },

    /// Text or a discriminant naming a variant this build does not know.
    UnknownVariant {
        subject: VariantSubject,
    },

    /// A policy rule that resolved to a profile where a resolved map needed an instance.
    PolicyTargetIsNotAnInstance {
        profile: String,
    },
    /// A map produced under a policy other than the one required.
    EncodingMapPolicyMismatch {
        cited: String,
        expected: String,
    },
    /// A representation bound for kernel access in a phase the access profile does not name.
    ///
    /// Reading `AtRest` as `InUse` is the implicit transcode chapter 8 forbids: it is a conversion
    /// nobody planned, nobody priced and nobody recorded in the lineage.
    AccessPhaseMismatch {
        representation: String,
        required: String,
    },
    /// A representation bound for kernel access in a layout class the access profile does not name.
    AccessLayoutMismatch {
        representation: String,
        required: String,
    },
    /// A profile the device's `StateEncodingCapabilities` do not declare.
    ProfileNotDeclaredByDevice {
        profile: String,
    },
    /// A microscaled or algorithmic profile with no error contract. There is no default promise.
    MicroscaledWithoutErrorContract {
        profile: String,
    },
    /// A conformance profile the contract names and the device does not declare.
    ConformanceProfileNotDeclaredByDevice {
        profile: String,
    },
    /// An exact transcode whose backing evidence does not decode to the published content.
    ExactTranscodeIsNotNeutral {
        published: String,
        evidence: String,
    },
    /// A block found corrupt with neither a verified replica nor a recompute rule behind it.
    NoRecoverySource,
    /// A name that is already installed on the medium. The install was lost, not broken: nothing
    /// was written, and the holder that got there first is another process, not this one.
    NameAlreadyHeld {
        name: String,
    },
    /// Another holder of the medium installed this journal generation first. Nothing was written,
    /// nothing was handed out, and a caller that re-opens starts from the winner's state.
    JournalGenerationRaceLost {
        journal: &'static str,
        generation: u64,
    },
    /// A journal whose highest generation kept disappearing between the listing and the read.
    /// Refused rather than read at a lower generation, which would be a stale journal.
    JournalGenerationUnstable {
        journal: &'static str,
    },
    /// A journal that has run out of generations. There is no wrap-around: a reused generation is a
    /// reused name, and the exclusion is the name being free.
    JournalGenerationExhausted {
        journal: &'static str,
    },
    /// An envelope handed to a cipher that is not the primitive it was sealed under.
    AeadAlgorithmMismatch {
        envelope: String,
        cipher: String,
    },
    /// A tier capability handed to a writeback for a different tier.
    TierCapabilityForAnotherTier {
        declared: tenta_device::state::StateTierKind,
        requested: tenta_device::state::StateTierKind,
    },
}

/// Which of a window's parts was violated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WindowSubject {
    Window,
    Sinks,
    Compression,
    Shift,
}

impl WindowSubject {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Window => "size",
            Self::Sinks => "sinks",
            Self::Compression => "compression specification",
            Self::Shift => "movement",
        }
    }
}

impl fmt::Display for WindowSubject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One operation of the backend contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum BackendOperation {
    Materialize,
    Bind,
    ForkRepresentation,
    Append,
    CheckpointRepresentation,
    ExportRepresentation,
    ImportInto,
    ReleaseRepresentation,
}

impl BackendOperation {
    /// Every operation of chapter 17.2, in the order it declares them.
    pub const ALL: [Self; 8] = [
        Self::Materialize,
        Self::Bind,
        Self::ForkRepresentation,
        Self::Append,
        Self::CheckpointRepresentation,
        Self::ExportRepresentation,
        Self::ImportInto,
        Self::ReleaseRepresentation,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Materialize => "materialize",
            Self::Bind => "bind",
            Self::ForkRepresentation => "fork_representation",
            Self::Append => "append",
            Self::CheckpointRepresentation => "checkpoint_representation",
            Self::ExportRepresentation => "export_representation",
            Self::ImportInto => "import_into",
            Self::ReleaseRepresentation => "release_representation",
        }
    }
}

impl fmt::Display for BackendOperation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Where a migration is. The order is the protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum MigrationPhase {
    SafePoint,
    Fenced,
    Snapshotted,
    TargetReserved,
    Transferred,
    Verified,
    Published,
    SourceReleased,
}

impl MigrationPhase {
    /// The eight phases of chapter 17's protocol, in order.
    pub const ALL: [Self; 8] = [
        Self::SafePoint,
        Self::Fenced,
        Self::Snapshotted,
        Self::TargetReserved,
        Self::Transferred,
        Self::Verified,
        Self::Published,
        Self::SourceReleased,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SafePoint => "safe-point",
            Self::Fenced => "fenced",
            Self::Snapshotted => "snapshotted",
            Self::TargetReserved => "target-reserved",
            Self::Transferred => "transferred",
            Self::Verified => "verified",
            Self::Published => "published",
            Self::SourceReleased => "source-released",
        }
    }

    /// The phase that follows this one.
    #[must_use]
    pub const fn next(self) -> Option<Self> {
        match self {
            Self::SafePoint => Some(Self::Fenced),
            Self::Fenced => Some(Self::Snapshotted),
            Self::Snapshotted => Some(Self::TargetReserved),
            Self::TargetReserved => Some(Self::Transferred),
            Self::Transferred => Some(Self::Verified),
            Self::Verified => Some(Self::Published),
            Self::Published => Some(Self::SourceReleased),
            Self::SourceReleased => None,
        }
    }
}

impl fmt::Display for MigrationPhase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a migration's verification found wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VerificationSubject {
    Completeness,
    Checksum,
    Encoding,
    Lineage,
    ErrorContract,
}

/// Which closed variant set was asked to read something it does not know.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VariantSubject {
    StateKind,
    StateLayout,
    ContextWindowPolicy,
    TranscodeEdgeKind,
    MigrationPhase,
    BackendOperation,
    /// The component half of an encoding span's key: which part of the state a span covers.
    EncodingComponent,
    /// A key lifecycle state read back from a persisted ring.
    KeyState,
}

/// The result every fallible entry point of this crate returns.
pub type StateResult<T> = Result<T, StateRefusal>;

impl From<CoreError> for StateRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl From<tenta_device::DeviceError> for StateRefusal {
    fn from(error: tenta_device::DeviceError) -> Self {
        Self::Device(Box::new(error))
    }
}

impl From<tenta_quant::NumericError> for StateRefusal {
    fn from(error: tenta_quant::NumericError) -> Self {
        Self::Numeric(Box::new(error))
    }
}

impl From<MemoryRefusal> for StateRefusal {
    fn from(error: MemoryRefusal) -> Self {
        Self::Memory(Box::new(error))
    }
}

impl fmt::Display for StateRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(error) => write!(formatter, "{error}"),
            Self::Memory(error) => write!(formatter, "{error}"),
            Self::Device(error) => write!(formatter, "{error}"),
            Self::Numeric(error) => write!(formatter, "{error}"),
            Self::AssociationOwnerMismatch => {
                formatter.write_str("the state handle belongs to another runtime owner")
            }
            Self::AssociationOwnerShared => {
                formatter.write_str("the binding association holder is shared")
            }
            Self::AssociationOwnerGone => {
                formatter.write_str("the state runtime owner is no longer available")
            }
            Self::AssociationUnknown { reservation } => {
                write!(formatter, "association reservation {reservation} is unknown")
            }
            Self::AssociationNotReserved { reservation } => {
                write!(formatter, "association reservation {reservation} is not reserved")
            }
            Self::AssociationAlreadyConfirmed { reservation } => {
                write!(formatter, "association reservation {reservation} was already confirmed")
            }
            Self::AssociationGenerationMismatch { expected, observed } => write!(
                formatter,
                "association generation {observed} does not match {expected}"
            ),
            Self::AssociationClaimMismatch => {
                formatter.write_str("the binding association claim does not match")
            }
            Self::AssociationLimitExceeded { limit } => {
                write!(formatter, "the binding association limit of {limit} was exceeded")
            }
            Self::AssociationAllocationFailed => {
                formatter.write_str("allocating binding association storage failed")
            }
            Self::AssociationPlanIdentityFailed => {
                formatter.write_str("the state constraint identity could not be produced")
            }
            Self::StaleVersion {
                expected,
                published,
            } => write!(
                formatter,
                "the append expected version {expected} and {published} is published"
            ),
            Self::FencedWriter { held, current } => write!(
                formatter,
                "writer epoch {held} was fenced; the live epoch is {current}"
            ),
            Self::WriterLeaseNotActive => formatter.write_str("the writer lease is not active"),
            Self::WriterAlreadyLeased { holder } => {
                write!(formatter, "epoch {holder} already holds the writer lease")
            }
            Self::LostPublicationRace {
                expected,
                published,
            } => write!(
                formatter,
                "the publication of {expected} lost to {published}; the target is invalidated"
            ),
            Self::ZeroIdentity { subject } => write!(
                formatter,
                "a {subject} of zero is a vacant slot, not an identity"
            ),
            Self::ForkOfUncommittedVersion { requested } => {
                write!(formatter, "version {requested} was never published")
            }
            Self::ForkOutsideSafePoint => {
                formatter.write_str("a fork needs a committed safe point")
            }
            Self::SafePointNotAllowedByBackend { safe_point } => write!(
                formatter,
                "the backend does not declare safe point {} as one it allows",
                safe_point.get()
            ),
            Self::SafePointVersionMismatch { at, published } => write!(
                formatter,
                "the safe point names version {at} and {published} is published"
            ),
            Self::FrozenPrefix { at } => {
                write!(formatter, "position {at} is inside a frozen prefix")
            }
            Self::UnknownState { id } => write!(formatter, "{id} was never created"),
            Self::UnknownRepresentation { id } => {
                write!(formatter, "{id} has no registered representation")
            }
            Self::DuplicateRepresentation { id } => {
                write!(formatter, "{id} already has this representation")
            }
            Self::RepresentationDigestCollision { id } => write!(
                formatter,
                "a representation digest of {id} holds another description"
            ),
            Self::RepresentationClaimInFlight { id } => write!(
                formatter,
                "a representation of {id} has an operation in flight against it"
            ),
            Self::CrossScopeResolution { expected, observed } => write!(
                formatter,
                "the handle belongs to tenant {} scope {} and was resolved as tenant {} scope {}",
                expected.0, expected.1, observed.0, observed.1
            ),
            Self::GenerationProtectedByLease { active } => write!(
                formatter,
                "this generation is protected by {active} live read {}",
                if *active == 1 { "lease" } else { "leases" }
            ),
            Self::ReadLeaseNotActive => formatter.write_str("the read lease is not active"),
            Self::UnregisteredSemantic { id } => {
                write!(formatter, "{id} names no registered semantic")
            }
            Self::DuplicateSemantic { id } => write!(formatter, "{id} is registered twice"),
            Self::MalformedSemanticName => {
                formatter.write_str("the semantic name is outside the canonical charset")
            }
            Self::InvertedRange { start, end } => {
                write!(
                    formatter,
                    "the range [{start}, {end}) ends before it starts"
                )
            }
            Self::RangeOverflow { at } => write!(formatter, "the range would run past {at}"),
            Self::OutsideRange { position } => {
                write!(
                    formatter,
                    "position {position} is outside the state's range"
                )
            }
            Self::WindowPolicyViolated { subject } => {
                write!(formatter, "the window's {subject} is not a window")
            }
            Self::NoWindowToShift => formatter.write_str("this policy has no window to shift"),
            Self::EvictionInsideWindow {
                position,
                attended_from,
            } => write!(
                formatter,
                "position {position} is still attended: eviction may not pass {attended_from}"
            ),
            Self::NoTranscodePath => {
                formatter.write_str("the transcode graph has no path between these nodes")
            }
            Self::UnknownTranscodeEdge => formatter.write_str("the transcode edge is not declared"),
            Self::OperationNotDeclared { operation } => {
                write!(formatter, "the backend does not declare {operation}")
            }
            Self::OpaqueCheckpointIsNotBlockAddressable => formatter
                .write_str("an opaque whole-context checkpoint is not block-addressable state"),
            Self::BackendAnswerMismatch { operation } => {
                write!(formatter, "{operation} answered about another state")
            }
            Self::MigrationOutOfOrder { from, to } => {
                write!(formatter, "a migration does not go from {from} to {to}")
            }
            Self::MigrationVerificationFailed { subject } => {
                write!(formatter, "the migration's {subject:?} did not verify")
            }
            Self::ProfileNotFound { name } => {
                write!(formatter, "no profile is registered as {name}")
            }
            Self::ProfileConflict { name, field } => {
                write!(formatter, "{name} is registered with another {field}")
            }
            Self::CodeNotAdmittedBySchema { code } => {
                write!(formatter, "the schema does not admit a {code} code")
            }
            Self::WritebackOutOfOrder { from, to } => {
                write!(formatter, "a writeback does not go from {from} to {to}")
            }
            Self::WritebackStale { expected, observed } => write!(
                formatter,
                "the writeback was sealed at set generation {expected} and {observed} is current"
            ),
            Self::WritebackCancelled => formatter.write_str("the writeback was cancelled"),
            Self::VolatileTierHasNoProof => {
                formatter.write_str("a volatile tier has no durability to prove")
            }
            Self::WalRecordTruncated => formatter.write_str("the write-ahead record is truncated"),
            Self::KeyMaterialAbsent { key, version } => write!(
                formatter,
                "no key material is held for key {key} version {}",
                version.0
            ),
            Self::WalChecksumMismatch => {
                formatter.write_str("the write-ahead record's checksum does not match")
            }
            Self::WalBarrierCountMismatch { crossed, declared } => write!(
                formatter,
                "the publication crossed {crossed} barriers and the sequence declares {declared}"
            ),
            Self::ManifestTruncated => formatter.write_str("the manifest body is not one"),
            Self::WalRefcountMismatch {
                objects,
                refcounts,
            } => write!(
                formatter,
                "the intent record prepares {objects} objects and carries {refcounts} usable \
                 refcounts"
            ),
            Self::ManifestRefcountMismatch {
                objects,
                refcounts,
            } => write!(
                formatter,
                "the manifest body binds {objects} physical objects and its refcount table has \
                 {refcounts} entries"
            ),
            Self::BlockNotOnMedium => formatter.write_str("the medium does not hold that block"),
            Self::CleanWithoutSealedIdentity => formatter
                .write_str("a block is not clean without its sealed content hash and checksum"),
            Self::CleanWithoutDurabilityProof => {
                formatter.write_str("a block is not clean without a durability proof")
            }
            Self::ChecksumMismatch => formatter.write_str("the bytes are not what was sealed"),
            Self::DurabilityProofForAnotherPayload => {
                formatter.write_str("the durability proof is for another manifest or payload set")
            }
            Self::StoreInterrupted { after } => {
                write!(formatter, "the store stopped after {after} operations")
            }
            Self::StoreIo { kind } => write!(formatter, "the medium refused: {kind:?}"),
            Self::DuplicateManifestBlock { block } => {
                write!(formatter, "the manifest names {block} twice")
            }
            Self::UnknownManifestBlock { block } => {
                write!(formatter, "the manifest does not name {block}")
            }
            Self::ReplicaRootCollision => formatter
                .write_str("two replica-set roots agree and their leaves do not, or the reverse"),
            Self::UnknownObjectSet => {
                formatter.write_str("the collector does not know that object set")
            }
            Self::ObjectSetStillReferenced { class } => {
                write!(
                    formatter,
                    "the object set is still held by a {class} reference"
                )
            }
            Self::AeadAadMismatch => formatter
                .write_str("the associated data is not what this envelope was sealed under"),
            Self::AeadTagMismatch => formatter.write_str("the authentication tag does not verify"),
            Self::UnknownAadField { field } => {
                write!(formatter, "{field} is not a field of the associated data")
            }
            Self::UnknownKey { key, version } => {
                write!(formatter, "{key} version {} is not installed", version.0)
            }
            Self::DuplicateKey { key, version } => {
                write!(formatter, "{key} version {} is installed twice", version.0)
            }
            Self::KeyStateForbids {
                key,
                version,
                state,
            } => write!(
                formatter,
                "{key} version {} is {state} and that does not admit this",
                version.0
            ),
            Self::KeyLifecycleOutOfOrder { from, to } => {
                write!(formatter, "a key does not go from {from} back to {to}")
            }
            Self::KeyStillHeld { key, hold } => {
                write!(formatter, "{key} is still held by a {hold:?}")
            }
            Self::NonceSpaceExhausted { key, version } => write!(
                formatter,
                "{key} version {} has no nonce left, and a wrapped nonce is a reused one",
                version.0
            ),
            Self::ExactTranscodeIsNotExact => {
                formatter.write_str("an exact transcode may not publish a lossy map")
            }
            Self::LossyEdgeWithoutContract { contract } => write!(
                formatter,
                "the lossy edge names {contract} and nothing pinned it"
            ),
            Self::LossyEdgeWithoutQualityProfile { contract } => write!(
                formatter,
                "{contract} names no quality profile, so there is nothing to conform against"
            ),
            Self::TransitionVersionMismatch { source, target } => write!(
                formatter,
                "the transition targets version {target} and its source expects {source}"
            ),
            Self::UnknownTransition { id } => {
                write!(formatter, "transition {id} was never prepared, or is gone")
            }
            Self::ExactBackingForAnotherState => {
                formatter.write_str("the exact backing evidence names another state")
            }
            Self::ExactBackingForAnotherVersion { expected, observed } => write!(
                formatter,
                "the exact backing evidence is for version {observed} and this is {expected}"
            ),
            Self::ExactBackingDoesNotCover { requested, covered } => write!(
                formatter,
                "the exact backing evidence covers {covered} and {requested} was asked for"
            ),
            Self::ExactBackingIsNotExact { lineage_root } => write!(
                formatter,
                "the exact backing evidence names lineage root {lineage_root}, which is not an \
                 exact lineage: a lossy representation backs nothing"
            ),
            Self::ExactBackingNamesAnotherManifest { expected, evidence } => write!(
                formatter,
                "the exact backing evidence names manifest {evidence} and the backing held here \
                 is {expected}"
            ),
            Self::ExactBackingContentMismatch { expected, evidence } => write!(
                formatter,
                "the exact backing evidence decodes to {evidence} and the backing held here is \
                 {expected}"
            ),
            Self::EncodingMapRangeMismatch { map, published } => write!(
                formatter,
                "the encoding map covers {map} and the representation published is {published}"
            ),
            Self::LostMaintenanceRace {
                expected,
                published,
            } => write!(
                formatter,
                "the maintenance commit expected generation {expected} and {published} is published"
            ),
            Self::MaintenanceChangedVersion { expected, observed } => write!(
                formatter,
                "a maintenance commit may not move version {expected} to {observed}"
            ),
            Self::ObjectSetMissingMember => {
                formatter.write_str("the object set is missing something its manifest declares")
            }
            Self::ObjectSetExtraMember => formatter
                .write_str("the object set carries something its manifest does not declare"),
            Self::ObjectSetDuplicate { kind } => {
                write!(formatter, "the object set carries {kind} twice")
            }
            Self::ObjectSetForeignMember { kind } => write!(
                formatter,
                "the object set carries a {kind} of another instance or another range"
            ),
            Self::SelectorNotAdmittedBySchema { selector } => {
                write!(formatter, "the schema does not admit a {selector} selector")
            }
            Self::NoPolicyRuleMatches => {
                formatter.write_str("no rule matches and there is no default profile")
            }
            Self::PolicyTie { priority } => write!(
                formatter,
                "two rules at priority {priority} match and the tie-break does not settle it"
            ),
            Self::EmptyEncodingSpan { at } => {
                write!(formatter, "the span at {at} covers no position")
            }
            Self::EncodingMapGap { at } => {
                write!(formatter, "position {at} is covered by no encoding")
            }
            Self::EncodingMapOverlap { at } => {
                write!(formatter, "position {at} is covered by two encodings")
            }
            Self::EncodingMapDisordered => {
                formatter.write_str("the encoding spans are not in canonical order")
            }
            Self::EncodingSpanInstanceMissing => {
                formatter.write_str("a span names an instance nobody resolved")
            }
            Self::UnregisteredAlgorithm { name, version } => write!(
                formatter,
                "{name}/v{version} is not a registered algorithmic semantic"
            ),
            Self::InstanceIdentityMismatch => {
                formatter.write_str("the instance's identity is not the digest of its contents")
            }
            Self::EmptySchemaGrammar => {
                formatter.write_str("a schema that admits no code or no selector admits no profile")
            }
            Self::ErrorUnitsDiffer { left, right } => {
                write!(formatter, "{left} and {right} do not add")
            }
            Self::ErrorBudgetExceeded { accumulated, limit } => {
                write!(formatter, "{accumulated} is past the limit of {limit}")
            }
            Self::MerkleFoldDefect { fold } => {
                write!(formatter, "the {fold} fold produced no root")
            }
            Self::PolicyTargetIsNotAnInstance { profile } => write!(
                formatter,
                "profile {profile} has to be instantiated before it can cover a span"
            ),
            Self::EncodingMapPolicyMismatch { cited, expected } => write!(
                formatter,
                "the map cites {cited} and {expected} is required"
            ),
            Self::AccessPhaseMismatch {
                representation,
                required,
            } => write!(
                formatter,
                "the representation is {representation} and the kernel reads {required}: an \
                 implicit transcode is not a bind"
            ),
            Self::AccessLayoutMismatch {
                representation,
                required,
            } => write!(
                formatter,
                "the representation is laid out {representation} and the kernel reads {required}"
            ),
            Self::ProfileNotDeclaredByDevice { profile } => write!(
                formatter,
                "the device declares no state encoding profile {profile}"
            ),
            Self::MicroscaledWithoutErrorContract { profile } => write!(
                formatter,
                "profile {profile} promises nothing: a microscaled or algorithmic code needs an \
                 error contract"
            ),
            Self::ConformanceProfileNotDeclaredByDevice { profile } => write!(
                formatter,
                "the device declares no conformance profile {profile}"
            ),
            Self::ExactTranscodeIsNotNeutral {
                published,
                evidence,
            } => write!(
                formatter,
                "the published content is {published} and the evidence decodes to {evidence}: \
                 that is not an exact transcode"
            ),
            Self::NoRecoverySource => formatter.write_str(
                "the block is corrupt and nothing can rebuild it: no verified replica, no recompute",
            ),
            Self::NameAlreadyHeld { name } => {
                write!(formatter, "{name} is already installed on the medium")
            }
            Self::JournalGenerationRaceLost {
                journal,
                generation,
            } => write!(
                formatter,
                "another holder of the medium installed {journal}.{generation} first"
            ),
            Self::JournalGenerationUnstable { journal } => write!(
                formatter,
                "the highest generation of {journal} kept being swept between the listing and the \
                 read"
            ),
            Self::JournalGenerationExhausted { journal } => {
                write!(formatter, "{journal} has no generation left")
            }
            Self::AeadAlgorithmMismatch { envelope, cipher } => write!(
                formatter,
                "the envelope was sealed under {envelope} and the cipher is {cipher}"
            ),
            Self::TierCapabilityForAnotherTier {
                declared,
                requested,
            } => write!(
                formatter,
                "the capability declares {declared:?} and the writeback is to {requested:?}"
            ),
            Self::UnknownVariant { subject } => {
                write!(
                    formatter,
                    "{subject:?} does not name a variant of this build"
                )
            }
        }
    }
}

impl Error for StateRefusal {}
