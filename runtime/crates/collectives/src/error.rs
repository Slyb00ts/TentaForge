// =============================================================================
// File: error.rs
// Description: Every way a collective refuses, the chapter-30 class it reports under, and the
//              three declarations chapter 30 asks of each refusal.
// Example: CollectiveError::new(CollectiveErrorKind::MissingContribution { rank: 2 })
// =============================================================================

use std::error::Error;
use std::fmt;
use tenta_transport::{FailureScope, ResourceInvalidation, Retryability, TransportError};

/// The result every fallible entry point of this crate returns.
pub type CollectiveResult<T> = Result<T, CollectiveError>;

/// Which arm of chapter 30's `ErrorClass` a refusal reports under.
///
/// The seven-arm cross-layer `ErrorClass` **does not exist in this workspace** — `TF-P02-025`
/// measured that and declined to create a private copy, and this crate declines too. What is here
/// is the strictly smaller set of arms a collectives layer can actually produce, so that the
/// card's requirement — `Cluster` for epoch, membership and fencing, `Transport` for a break — is
/// a value a caller matches on rather than a sentence in a comment. `Backend`, `Device` and
/// `Resource` are absent because nothing in this crate can raise one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectiveErrorClass {
    /// A malformed request: a shape, a count, a policy that was not declared.
    Request,
    /// Epoch, membership, fencing — chapter 30's `Cluster`.
    Cluster,
    /// A break, a timeout, a partial transfer. Always carries the original in the cause chain.
    Transport,
    /// An invariant of this crate was violated. Never a wire condition.
    Internal,
}

impl CollectiveErrorClass {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Request => "request",
            Self::Cluster => "cluster",
            Self::Transport => "transport",
            Self::Internal => "internal",
        }
    }
}

impl fmt::Display for CollectiveErrorClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The closed taxonomy of collective refusals.
///
/// There is no `Other`, no `Unknown` and no `Default`. Every variant is classified by one `match`
/// per declaration, so adding a variant fails the build until it has been given a class, a
/// retryability, a scope and an invalidation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CollectiveErrorKind {
    // ---- membership and communicator lifecycle ---------------------------------------------
    /// A communicator with no members. Not "the local node alone" — nothing at all.
    EmptyMemberSet,
    /// One node listed twice. Rank is the position in the member list, so a repeat would give one
    /// machine two ranks and every reduction two copies of its contribution.
    DuplicateMember { node: u64 },
    /// More members than the declared bound.
    MemberSetTooLarge { members: u64, limit: u64 },
    /// A node that is not in this communicator.
    UnknownMember { node: u64 },
    /// A rank beyond the member count.
    RankOutOfRange { rank: u32, members: u32 },
    /// A root was required and none was declared. Never defaulted to rank zero.
    RootNotDeclared,
    /// A root was declared on an operation that has none. Accepting it would let a caller believe
    /// a broadcast happened where an all-reduce did.
    RootOnUnrootedOperation,
    /// The communicator was invalidated by a membership change and is not repaired in flight.
    CommunicatorInvalidated { superseded_by: u64 },
    /// An operation built for an older membership epoch.
    StaleMembershipEpoch { current: u64, offered: u64 },
    /// The operation names a communicator this runtime does not hold.
    UnknownCommunicator { communicator: u32 },
    /// The operation names a different communicator than the schedule was built for.
    CommunicatorMismatch { expected: u32, found: u32 },
    /// The schedule's membership hash is not this communicator's.
    MembershipHashMismatch,
    /// The schedule's topology hash is not this communicator's.
    TopologyHashMismatch,
    /// The schedule's own content hash does not match its body.
    ScheduleHashMismatch,
    /// The schedule was built for a different operation, reduction or root than the one presented.
    ScheduleOperationMismatch,
    /// The operation carries a different tenant than the communicator.
    TenantMismatch,
    /// The operation carries a different security context than the communicator.
    SecurityContextMismatch,

    // ---- topology --------------------------------------------------------------------------
    /// A topology with no levels. A reduction order has to come from somewhere.
    EmptyTopology,
    /// A level whose group size is zero.
    ZeroTopologyGroup { level: usize },
    /// The product of the level widths is not the member count, so some rank is in no group or in
    /// two.
    TopologyExtentMismatch { product: u64, members: u64 },
    /// The product of the level widths overflowed before it could be compared.
    TopologyArithmeticOverflow,

    // ---- parallelism -----------------------------------------------------------------------
    /// A parallelism kind spelled in a way this build does not know.
    UnknownParallelismKind,
    /// A degree of zero. Not "unsharded": a division by zero waiting for the first extent.
    ZeroParallelismDegree { kind: &'static str },
    /// One kind declared twice for one region.
    DuplicateParallelismKind { kind: &'static str },
    /// A region that declares no parallelism at all. Replication is `Data` at degree one, said out
    /// loud; it is not an absence.
    EmptyParallelismStrategy,
    /// Expert parallelism on a region that has no routing semantics to be expert-parallel over.
    ExpertParallelismWithoutRouting,
    /// More expert-parallel groups than experts.
    ExpertDegreeExceedsExperts { degree: u32, experts: u32 },
    /// A region placed on no device at all. Replication over nothing is not a placement.
    EmptyDeviceSet,
    /// One device named twice in a region's placement, which would count it twice against the
    /// product of the degrees.
    DuplicateDevice { device: u32 },
    /// The degrees multiply to a width the region's device set does not have.
    ParallelismWidthMismatch { product: u64, devices: u64 },
    /// The degrees multiplied past what a width can hold.
    ParallelismArithmeticOverflow,
    /// A region name outside the canonical charset reproducible names are spelled in.
    MalformedRegionName,
    /// One region given two strategies. The second does not silently win.
    DuplicateRegionAssignment,

    // ---- sharding --------------------------------------------------------------------------
    /// A shard set covering nothing.
    EmptyShardSet,
    /// A shard whose write owner was not declared. Invariant 14: exactly one owner, always named.
    ShardWithoutWriteOwner { index: usize },
    /// A shard whose logical range is empty.
    EmptyShardRange { index: usize },
    /// A shard whose end is before its start, or whose end overflows.
    MalformedShardRange { index: usize },
    /// Two shards claim the same logical element.
    ShardOverlap { at: u64 },
    /// No shard claims a logical element inside the global extent.
    ShardGap { at: u64 },
    /// The shards stop before the global extent does.
    ShardCoverageShort { covered: u64, extent: u64 },
    /// A shard's write owner is not a rank of the communicator it is sharded across.
    ShardOwnerNotAMember { rank: u32 },
    /// A shard set that does not declare a collective the region's strategy needs.
    ShardCollectiveNotDeclared { code: u16 },
    /// A shard set with a zero global extent.
    ZeroShardExtent,

    // ---- operation and schedule ------------------------------------------------------------
    /// A collective operation code this build does not know. Never decoded as a neighbour.
    UnknownCollectiveOpCode { code: u16 },
    /// A reduction code this build does not know.
    UnknownReductionCode { code: u16 },
    /// An element-type code this build does not know.
    UnknownElementCode { code: u16 },
    /// A reduction was declared on an operation that does not reduce.
    ReductionOnNonReducingOperation,
    /// An operation that reduces was given no reduction.
    ReductionNotDeclared,
    /// An element count of zero.
    ZeroElementCount,
    /// More elements than the declared bound.
    ElementCountTooLarge { declared: u64, limit: u64 },
    /// The element count is not divisible by the member count, so a scatter or an all-to-all has
    /// no whole blocks. Rounding it would silently drop the remainder.
    ElementCountNotDivisible { elements: u64, members: u64 },
    /// A step names a range outside the buffer it applies to.
    StepRangeOutOfBounds {
        offset: u64,
        length: u64,
        elements: u64,
    },
    /// An arithmetic on counts or offsets overflowed.
    CollectiveArithmeticOverflow,

    // ---- operands --------------------------------------------------------------------------
    /// A member of the communicator brought nothing. This is the refusal that stops an all-reduce
    /// from returning a smaller sum and calling it an answer.
    MissingContribution { rank: u32 },
    /// A contribution from a rank that is not in this communicator.
    UnexpectedContribution { rank: u32 },
    /// A contribution of the wrong length.
    ContributionLengthMismatch {
        rank: u32,
        expected: u64,
        found: u64,
    },
    /// A contribution whose element type is not the operation's.
    ContributionKindMismatch { rank: u32 },
    /// A buffer read as the wrong element type. Never a lossy conversion, never a reinterpretation.
    BufferKindMismatch {
        expected: &'static str,
        found: &'static str,
    },
    /// A value that is not a number entered a reduction. It fails here rather than propagating a
    /// `NaN` through a comparison that would let it pass.
    NonFiniteContribution { rank: u32, index: usize },

    // ---- MoE -------------------------------------------------------------------------------
    /// The routing spec declared no tie-break. Two runs of one request would select two sets of
    /// experts.
    TieBreakNotDeclared,
    /// The routing spec declared no overflow policy while declaring a capacity.
    OverflowPolicyNotDeclared,
    /// An overflow policy this build does not implement. `ExpertOverflowPolicy` is
    /// `#[non_exhaustive]` upstream, so a variant added there reaches this build as a refusal
    /// rather than as the nearest policy that happens to compile.
    UnknownOverflowPolicy,
    /// A tie-break rule this build does not implement, for the same reason.
    UnknownTieBreak,
    /// A capacity policy this build does not implement, for the same reason.
    UnknownCapacityPolicy,
    /// The router score function is not in this build's registry.
    UnknownRouterScore,
    /// The router normalization is not in this build's registry.
    UnknownRouterNormalization,
    /// The expert activation is not in this build's registry. An expert whose activation this
    /// build does not implement is refused at construction rather than run as the nearest
    /// activation that happens to compile.
    UnknownExpertActivation,
    /// A feed-forward expert with a zero input width or a zero hidden width. Either one makes the
    /// projection a matrix with no elements, which is not a small expert but no expert.
    ZeroExpertDimension { field: &'static str },
    /// One of an expert's three projection matrices does not hold the number of elements its
    /// declared shape requires.
    ExpertProjectionLengthMismatch {
        projection: &'static str,
        expected: usize,
        found: usize,
    },
    /// A weight that is not a number entered an expert. It is refused where the weights are
    /// admitted, so a `NaN` cannot reach the accumulator and be compared away.
    NonFiniteExpertWeight {
        projection: &'static str,
        index: usize,
    },
    /// One projection matrix larger than the declared element bound.
    ExpertWeightsTooLarge { elements: u64, limit: u64 },
    /// An expert produced a value that is not a number. Attributed to the expert and the token, so
    /// the combine is not the first place it is noticed.
    NonFiniteExpertOutput {
        expert: u32,
        token: u32,
        index: usize,
    },
    /// A grouped dispatch returned a different number of rows than the group it was given. An
    /// invariant of this crate, not a caller's mistake.
    ExpertOutputShapeMismatch { expected: usize, found: usize },
    /// A region with no experts.
    NoExperts,
    /// More experts than the declared bound.
    TooManyExperts { experts: u64, limit: u64 },
    /// One expert listed twice.
    DuplicateExpert { expert: u32 },
    /// `top_k` is larger than the number of experts to choose from.
    TopKExceedsExperts { top_k: u32, experts: u32 },
    /// The expert groups do not divide the experts evenly.
    ExpertGroupsDoNotDivide { experts: u32, groups: u32 },
    /// `RouteToShared` with no shared expert to route to. A policy that cannot be carried out is
    /// refused at admission rather than degraded to a drop at execution.
    RouteToSharedWithoutSharedExperts,
    /// A shared expert that is not among the region's experts.
    SharedExpertNotPlaced { expert: u32 },
    /// Every placed expert is a shared expert, so the router has nothing to choose from.
    ///
    /// Added 2026-08-24 with the routable pool. A shared expert is applied to every token by the
    /// shared rule and is deliberately not a router candidate; a placement made entirely of shared
    /// experts therefore leaves `top_k` nothing to select, and that is a malformed region rather
    /// than a region whose router quietly does nothing.
    NoRoutableExperts { placed: u32 },
    /// `ExpertOverflowPolicy::Fail`, carried out.
    ExpertOverflowRefused {
        expert: u32,
        capacity: u64,
        offered: u64,
    },
    /// A capacity policy with a zero denominator.
    ZeroCapacityDenominator,
    /// A token feature vector of the wrong width.
    TokenWidthMismatch {
        token: u32,
        expected: usize,
        found: usize,
    },
    /// An expert row of the wrong width.
    ExpertWidthMismatch {
        expert: u32,
        expected: usize,
        found: usize,
    },
    /// No tokens.
    NoTokens,
    /// More tokens than the declared bound.
    TooManyTokens { tokens: u64, limit: u64 },
    /// One token index listed twice.
    DuplicateToken { token: u32 },
    /// A router score that is not a number.
    NonFiniteScore { token: u32, expert: u32 },
    /// A router weight that is not a number after normalization.
    NonFiniteRouterWeight { token: u32, expert: u32 },
    /// The normalization denominator is zero or not a number, so no weight can be formed.
    RouterNormalizationDegenerate { token: u32 },
    /// A combined region output that is not a number.
    NonFiniteRegionOutput { token: u32, index: usize },
    /// An expert placement that names a rank outside the communicator.
    ExpertNotPlaced { expert: u32 },
    /// An expert whose owning rank is not a member of the group the region is executing over.
    ///
    /// Added 2026-08-24. The region used to take a bare `ranks: u32` and check the owner against
    /// that number, so the count and the group were two spellings bound by nothing. It now takes
    /// the [`crate::rank::MemberSet`] itself and this refusal names the rank that is not in it.
    ExpertOwnerNotAMember { expert: u32, rank: u32 },

    // ---- limits ----------------------------------------------------------------------------
    /// A declared bound of zero: nothing would ever be admitted.
    ZeroLimit { field: &'static str },
    /// A declared bound past what this build will ever accept.
    LimitTooLarge {
        field: &'static str,
        declared: u64,
        ceiling: u64,
    },

    // ---- wire ------------------------------------------------------------------------------
    /// A contribution envelope shorter than its own header.
    TruncatedContribution { expected: usize, available: usize },
    /// An envelope version this build does not know.
    UnknownContributionVersion { version: u16 },
    /// The envelope declares a different element count than the operation does. Compared before a
    /// single element is reserved.
    ContributionCountMismatch { declared: u64, expected: u64 },
    /// The bytes that followed the header are not the count the header declared.
    ContributionBodyLengthMismatch { expected: usize, available: usize },

    // ---- another layer ---------------------------------------------------------------------
    /// The control plane has fenced this communicator's epoch. Nothing from it publishes again.
    ///
    /// A **separate variant from [`Self::Transport`]**, added 2026-08-24. The decision is still the
    /// transport's — `ControlGate::check_not_fenced` takes it and the original `FencedEpoch` stays
    /// in the cause chain — but its *class* is this layer's, and the card requires `Cluster` for
    /// fencing. Folding it into `Transport` reported the control plane's stale-writer decision as
    /// a retryable connection fault, so a caller retrying on `IfIdempotent` retried a fenced
    /// operation. `Transport` keeps meaning a break.
    FencedEpoch,
    /// The transport refused. The original is in the cause chain, never replaced by this one.
    Transport,
    /// The canonical encoder refused to name a domain. Only reachable if a literal in this crate
    /// stopped being a canonical segment.
    CanonicalDomain,
}

/// The four things chapter 30 requires every refusal to declare, decided in one place.
///
/// They are returned together on purpose. Three separate matches over ninety variants drift the
/// moment somebody adds a variant to two of them; one match cannot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefusalDeclaration {
    pub class: CollectiveErrorClass,
    pub retryability: Retryability,
    pub scope: FailureScope,
    pub invalidation: ResourceInvalidation,
}

const fn declare(
    class: CollectiveErrorClass,
    retryability: Retryability,
    scope: FailureScope,
    invalidation: ResourceInvalidation,
) -> RefusalDeclaration {
    RefusalDeclaration {
        class,
        retryability,
        scope,
        invalidation,
    }
}

impl CollectiveErrorKind {
    /// What this refusal declares about itself.
    ///
    /// One exhaustive `match`, **no wildcard arm**: a new variant does not compile until somebody
    /// has decided its chapter-30 class, whether a retry can change the answer, how far it reaches
    /// and what it kills.
    #[must_use]
    pub const fn declaration(self) -> RefusalDeclaration {
        use CollectiveErrorClass as Class;
        match self {
            // A communicator whose epoch or membership has moved on is dead, not repairable.
            Self::CommunicatorInvalidated { .. }
            | Self::StaleMembershipEpoch { .. }
            | Self::MembershipHashMismatch
            | Self::TopologyHashMismatch => declare(
                Class::Cluster,
                Retryability::Never,
                FailureScope::Transfer,
                ResourceInvalidation::Lease,
            ),

            // Who the group is, and who brought what. Wrong for the whole collective, and asking
            // again does not change the membership.
            Self::EmptyMemberSet
            | Self::DuplicateMember { .. }
            | Self::MemberSetTooLarge { .. }
            | Self::UnknownMember { .. }
            | Self::RankOutOfRange { .. }
            | Self::UnknownCommunicator { .. }
            | Self::CommunicatorMismatch { .. }
            | Self::ScheduleHashMismatch
            | Self::ScheduleOperationMismatch
            | Self::MissingContribution { .. }
            | Self::UnexpectedContribution { .. } => declare(
                Class::Cluster,
                Retryability::Never,
                FailureScope::Transfer,
                ResourceInvalidation::None,
            ),

            // The operation carries the wrong tenant or context. One request's problem.
            Self::TenantMismatch | Self::SecurityContextMismatch => declare(
                Class::Cluster,
                Retryability::Never,
                FailureScope::Request,
                ResourceInvalidation::None,
            ),

            // A shard or an expert owned by somebody outside the group is a statement about one
            // region.
            Self::ShardOwnerNotAMember { .. } | Self::ExpertOwnerNotAMember { .. } => declare(
                Class::Cluster,
                Retryability::Never,
                FailureScope::Region,
                ResourceInvalidation::None,
            ),

            // The control plane fenced this epoch. Chapter 30 calls fencing a cluster condition,
            // and a fenced writer never publishes again — so the retry answer is `Never` and what
            // dies is the lease, not the connection.
            Self::FencedEpoch => declare(
                Class::Cluster,
                Retryability::Never,
                FailureScope::Transfer,
                ResourceInvalidation::Lease,
            ),

            // Somebody else's failure, kept in the cause chain.
            Self::Transport => declare(
                Class::Transport,
                Retryability::IfIdempotent,
                FailureScope::Transfer,
                ResourceInvalidation::Connection,
            ),

            // This crate broke its own invariant. Never a wire condition, never retried.
            Self::CanonicalDomain
            | Self::ExpertOutputShapeMismatch { .. }
            | Self::StepRangeOutOfBounds { .. }
            | Self::CollectiveArithmeticOverflow
            | Self::TopologyArithmeticOverflow
            | Self::ParallelismArithmeticOverflow => declare(
                Class::Internal,
                Retryability::Never,
                FailureScope::Request,
                ResourceInvalidation::None,
            ),

            // A malformed shard set: one region of one value.
            Self::EmptyShardSet
            | Self::ShardWithoutWriteOwner { .. }
            | Self::EmptyShardRange { .. }
            | Self::MalformedShardRange { .. }
            | Self::ShardOverlap { .. }
            | Self::ShardGap { .. }
            | Self::ShardCoverageShort { .. }
            | Self::ShardCollectiveNotDeclared { .. }
            | Self::ZeroShardExtent => declare(
                Class::Request,
                Retryability::Never,
                FailureScope::Region,
                ResourceInvalidation::None,
            ),

            // Everything else is a malformed request, listed rather than caught by a wildcard.
            Self::RootNotDeclared
            | Self::RootOnUnrootedOperation
            | Self::EmptyTopology
            | Self::ZeroTopologyGroup { .. }
            | Self::TopologyExtentMismatch { .. }
            | Self::UnknownParallelismKind
            | Self::ZeroParallelismDegree { .. }
            | Self::DuplicateParallelismKind { .. }
            | Self::EmptyParallelismStrategy
            | Self::ExpertParallelismWithoutRouting
            | Self::ExpertDegreeExceedsExperts { .. }
            | Self::EmptyDeviceSet
            | Self::DuplicateDevice { .. }
            | Self::ParallelismWidthMismatch { .. }
            | Self::MalformedRegionName
            | Self::DuplicateRegionAssignment
            | Self::UnknownCollectiveOpCode { .. }
            | Self::UnknownReductionCode { .. }
            | Self::UnknownElementCode { .. }
            | Self::ReductionOnNonReducingOperation
            | Self::ReductionNotDeclared
            | Self::ZeroElementCount
            | Self::ElementCountTooLarge { .. }
            | Self::ElementCountNotDivisible { .. }
            | Self::ContributionLengthMismatch { .. }
            | Self::ContributionKindMismatch { .. }
            | Self::BufferKindMismatch { .. }
            | Self::NonFiniteContribution { .. }
            | Self::TieBreakNotDeclared
            | Self::OverflowPolicyNotDeclared
            | Self::UnknownOverflowPolicy
            | Self::UnknownTieBreak
            | Self::UnknownCapacityPolicy
            | Self::UnknownRouterScore
            | Self::UnknownRouterNormalization
            | Self::UnknownExpertActivation
            | Self::ZeroExpertDimension { .. }
            | Self::ExpertProjectionLengthMismatch { .. }
            | Self::NonFiniteExpertWeight { .. }
            | Self::ExpertWeightsTooLarge { .. }
            | Self::NonFiniteExpertOutput { .. }
            | Self::NoExperts
            | Self::TooManyExperts { .. }
            | Self::DuplicateExpert { .. }
            | Self::TopKExceedsExperts { .. }
            | Self::ExpertGroupsDoNotDivide { .. }
            | Self::RouteToSharedWithoutSharedExperts
            | Self::SharedExpertNotPlaced { .. }
            | Self::NoRoutableExperts { .. }
            | Self::ExpertOverflowRefused { .. }
            | Self::ZeroCapacityDenominator
            | Self::TokenWidthMismatch { .. }
            | Self::ExpertWidthMismatch { .. }
            | Self::NoTokens
            | Self::TooManyTokens { .. }
            | Self::DuplicateToken { .. }
            | Self::NonFiniteScore { .. }
            | Self::NonFiniteRouterWeight { .. }
            | Self::RouterNormalizationDegenerate { .. }
            | Self::NonFiniteRegionOutput { .. }
            | Self::ExpertNotPlaced { .. }
            | Self::ZeroLimit { .. }
            | Self::LimitTooLarge { .. }
            | Self::TruncatedContribution { .. }
            | Self::UnknownContributionVersion { .. }
            | Self::ContributionCountMismatch { .. }
            | Self::ContributionBodyLengthMismatch { .. } => declare(
                Class::Request,
                Retryability::Never,
                FailureScope::Request,
                ResourceInvalidation::None,
            ),
        }
    }

    #[must_use]
    pub const fn class(self) -> CollectiveErrorClass {
        self.declaration().class
    }

    #[must_use]
    pub const fn retryability(self) -> Retryability {
        self.declaration().retryability
    }

    #[must_use]
    pub const fn scope(self) -> FailureScope {
        self.declaration().scope
    }

    #[must_use]
    pub const fn invalidation(self) -> ResourceInvalidation {
        self.declaration().invalidation
    }
}

/// One refusal: what happened, and — when this layer mapped somebody else's failure — the original.
///
/// The four declarations are computed from the kind, not stored, so no constructor can disagree
/// with the taxonomy.
#[derive(Debug)]
pub struct CollectiveError {
    kind: CollectiveErrorKind,
    cause: Option<Box<dyn Error + Send + Sync + 'static>>,
}

impl CollectiveError {
    #[must_use]
    pub const fn new(kind: CollectiveErrorKind) -> Self {
        Self { kind, cause: None }
    }

    /// Attaches the original failure this one was mapped from.
    ///
    /// Chapter 30: a layer does not map another layer's error onto its own class without keeping
    /// the original in the cause chain.
    #[must_use]
    pub fn with_cause<E>(mut self, cause: E) -> Self
    where
        E: Error + Send + Sync + 'static,
    {
        self.cause = Some(Box::new(cause));
        self
    }

    #[must_use]
    pub const fn kind(&self) -> CollectiveErrorKind {
        self.kind
    }

    #[must_use]
    pub const fn class(&self) -> CollectiveErrorClass {
        self.kind.class()
    }

    #[must_use]
    pub const fn retryability(&self) -> Retryability {
        self.kind.retryability()
    }

    #[must_use]
    pub const fn scope(&self) -> FailureScope {
        self.kind.scope()
    }

    #[must_use]
    pub const fn invalidation(&self) -> ResourceInvalidation {
        self.kind.invalidation()
    }
}

impl From<TransportError> for CollectiveError {
    /// The transport's refusal becomes this layer's class **with the original kept**.
    ///
    /// One transport refusal is classified rather than passed through: a fenced epoch is chapter
    /// 30's `Cluster`, not a break. Until 2026-08-24 every transport error arrived here as
    /// `Transport`, so `ControlGate`'s stale-writer decision reached the caller as
    /// `Transport / IfIdempotent / Connection` and invited the retry that fencing exists to
    /// forbid. Everything else keeps the generic arm, because everything else *is* a break.
    fn from(error: TransportError) -> Self {
        let kind = match error.kind() {
            tenta_transport::TransportErrorKind::FencedEpoch { .. } => {
                CollectiveErrorKind::FencedEpoch
            }
            _a_break_rather_than_a_control_decision => CollectiveErrorKind::Transport,
        };
        Self::new(kind).with_cause(error)
    }
}

impl fmt::Display for CollectiveError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "[{}] {:?}", self.class(), self.kind)
    }
}

impl Error for CollectiveError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.cause
            .as_ref()
            .map(|cause| cause.as_ref() as &(dyn Error + 'static))
    }
}
