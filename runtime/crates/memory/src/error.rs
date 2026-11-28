// =============================================================================
// File: error.rs
// Description: The refusal type of the memory runtime. Every refusal carries its reason as data:
//              a planner branches on it, and nothing here is a sentence to be read.
// Example: manager.release_buffer(buffer)  // Err(ReleaseBlockedByLease { .. })
// =============================================================================

use crate::allocator::WeightSegmentId;
use crate::backing::BackingRefusal;
use crate::host::MemoryError;
use crate::identity::{
    BufferId, BufferLeaseId, EventId, ExecutionRegionId, GenerationKind, LogicalSequenceId,
    LogicalStateBlockId, MemoryIdentityKind, RepresentationId, ReservationId, StateReplicaId,
};
use crate::paging::ResourceClass;
use crate::representation::CoherenceTag;
use crate::residency::{ResidencyKind, SealComponent, TransitionGuard};
use crate::space::{DurabilityClass, SpaceProperty};
use std::error::Error;
use std::fmt;
use tenta_core_types::{CoreError, MemorySpaceId, TensorVersion};
use tenta_device::state::StateTierKind;

/// The result every fallible entry point of this crate returns.
pub type MemoryResult<T> = Result<T, MemoryRefusal>;

/// What was asked for and could not be found, or was offered twice.
///
/// The subject carries the identity rather than a rendered name, because a caller recovering from
/// "unknown reservation" needs the reservation, not a sentence about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Subject {
    Space(MemorySpaceId),
    Tier(StateTierKind),
    Buffer(BufferId),
    Lease(BufferLeaseId),
    Event(EventId),
    Reservation(ReservationId),
    Representation(RepresentationId),
    Placement {
        block: LogicalStateBlockId,
        replica: StateReplicaId,
    },
    Sequence(LogicalSequenceId),
    Region(ExecutionRegionId),
    /// The fixed-size block pool of one resource class inside one space.
    BlockPool(ResourceClass),
    /// One long-lived weight segment.
    WeightSegment(WeightSegmentId),
}

impl fmt::Display for Subject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Space(space) => write!(formatter, "memory space {space}"),
            Self::Tier(tier) => write!(formatter, "tier {tier}"),
            Self::Buffer(buffer) => write!(formatter, "{buffer}"),
            Self::Lease(lease) => write!(formatter, "{lease}"),
            Self::Event(event) => write!(formatter, "{event}"),
            Self::Reservation(reservation) => write!(formatter, "{reservation}"),
            Self::Representation(representation) => write!(formatter, "{representation}"),
            Self::Placement { block, replica } => write!(formatter, "{block} replica {replica}"),
            Self::Sequence(sequence) => write!(formatter, "{sequence}"),
            Self::Region(region) => write!(formatter, "{region}"),
            Self::BlockPool(class) => write!(formatter, "the {class} block pool"),
            Self::WeightSegment(segment) => write!(formatter, "weight segment {segment}"),
        }
    }
}

/// Which pool ran out. The identity is part of the value so an admission decision can be retried
/// against the right budget rather than against "memory".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PoolKind {
    Space(MemorySpaceId),
    BlockPool(ResourceClass),
    ActivationArena(ExecutionRegionId),
    WeightSegments(MemorySpaceId),
}

impl fmt::Display for PoolKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Space(space) => write!(formatter, "memory space {space}"),
            Self::BlockPool(class) => write!(formatter, "the {class} block pool"),
            Self::ActivationArena(region) => write!(formatter, "the activation arena of {region}"),
            Self::WeightSegments(space) => write!(formatter, "the weight segments of {space}"),
        }
    }
}

/// Which arithmetic refused. Sizes, offsets, alignments and block counts arrive from outside the
/// process, so every one of them is checked before it becomes an allocation or a slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArithmeticSite {
    BlockCount,
    BlockCapacity,
    ByteLength,
    ArenaCursor,
    ReservationTotal,
    TransferCost,
    IdentityCounter,
    ShardExtent,
    ReplicaCount,
}

impl fmt::Display for ArithmeticSite {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::BlockCount => "the block count",
            Self::BlockCapacity => "the block pool capacity",
            Self::ByteLength => "a byte length",
            Self::ArenaCursor => "the arena cursor",
            Self::ReservationTotal => "the sum of reservations",
            Self::TransferCost => "the cost of a transfer",
            Self::IdentityCounter => "an identity counter",
            Self::ShardExtent => "the extent of a shard",
            Self::ReplicaCount => "the replica count of a state block",
        })
    }
}

/// What was zero where zero is not a size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SizeSubject {
    Allocation,
    Capacity,
    Transfer,
}

impl fmt::Display for SizeSubject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Allocation => "an allocation",
            Self::Capacity => "a capacity",
            Self::Transfer => "a transfer",
        })
    }
}

/// Every refusal the memory runtime can produce.
///
/// The enum is `#[non_exhaustive]` and deliberately has no `Other`, no `Unknown` and no `Default`.
/// A refusal nobody has named yet must not decode as a refusal somebody already handles, and a
/// caller that wants to recover has to match on a reason rather than read one.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MemoryRefusal {
    /// A refusal from the layer below: an identity, a counter or a hash domain.
    Core(CoreError),
    /// A property nobody declared. This is the answer, not a failure of the call: a space whose
    /// bandwidth was never stated has no bandwidth, and the caller decides what to do about it.
    PropertyNotDeclared {
        space: MemorySpaceId,
        property: SpaceProperty,
    },
    /// A declaration that declares nothing — an empty list where the list *is* the capability.
    EmptyDeclaration { property: SpaceProperty },
    /// A refusal from the bounded host pool that backs the host-pageable space.
    HostPool(MemoryError),
    /// Zero is the vacant slot.
    ZeroIdentity { kind: MemoryIdentityKind },
    /// A monotonic generation reached its maximum. Wrapping would make a stale writer look fresh.
    GenerationExhausted { counter: GenerationKind, at: u64 },
    /// Nothing of that identity is registered.
    Unknown { subject: Subject },
    /// That identity is already registered, and the second registration is refused rather than
    /// silently replacing the first.
    Duplicate { subject: Subject },
    /// The pool cannot satisfy the request. Both numbers are carried so a planner can decide
    /// whether to wait, spill or refuse the request outright.
    Exhausted {
        pool: PoolKind,
        requested: u64,
        available: u64,
    },
    /// A size, offset, alignment or block count that does not fit.
    Overflow { site: ArithmeticSite },
    /// A size of zero where zero is not a size.
    ZeroSize { subject: SizeSubject },
    /// An alignment that is not a power of two. Everything downstream rounds with it.
    AlignmentNotPowerOfTwo { alignment: u32 },
    /// An allocation aligned more weakly than the space's kernels can address.
    AlignmentBelowSpaceRequirement {
        space: MemorySpaceId,
        required: u32,
        requested: u32,
    },
    /// A tier bound to no memory space at all. The name would then be the only thing it had.
    TierHasNoMemorySpace { tier: StateTierKind },
    /// A placement, target or transfer naming a space the tier does not contain.
    SpaceNotInTier {
        tier: StateTierKind,
        space: MemorySpaceId,
    },
    /// A tier claiming durability that the spaces backing it do not declare. `LocalPersistent` is
    /// a name; surviving power loss is a capability.
    TierPersistenceUnbacked {
        tier: StateTierKind,
        space: MemorySpaceId,
        claimed: DurabilityClass,
        declared: DurabilityClass,
    },
    /// A tier whose stated alignment is weaker than a space it contains requires.
    TierAlignmentBelowSpace {
        tier: StateTierKind,
        space: MemorySpaceId,
        tier_alignment: u32,
        space_alignment: u32,
    },
    /// A preference for a tier the policy does not allow.
    PreferredTierNotAllowed { tier: StateTierKind },
    /// The same tier twice in one list.
    RepeatedTier { tier: StateTierKind },
    /// A policy that allows nothing.
    NoAllowedTier,
    /// A policy whose durability floor is below what one of its allowed tiers can offer.
    DurabilityFloorNotMet {
        tier: StateTierKind,
        floor: DurabilityClass,
        declared: DurabilityClass,
    },
    /// A residency transition that is not in the table.
    IllegalResidencyTransition {
        from: ResidencyKind,
        to: ResidencyKind,
    },
    /// A residency transition that is in the table and whose guard is not satisfied.
    TransitionGuardUnsatisfied {
        from: ResidencyKind,
        to: ResidencyKind,
        guard: TransitionGuard,
    },
    /// The manager's own state was left poisoned by a panicking caller. It is refused rather than
    /// absorbed: a panic inside `allocate` can leave a charge applied with no buffer recorded, and
    /// answering as if nothing had happened loses the bytes silently.
    StatePoisoned,
    /// Two spaces of one tier offer accesses that cannot be reconciled — one reads only and the
    /// other writes only. There is no access a placement in this tier could rely on.
    TierAccessIrreconcilable {
        tier: StateTierKind,
        space: MemorySpaceId,
    },
    /// A placement into a tier the state tier policy does not allow, or one replica too many for
    /// the policy's cross-tier replica rule. A policy that nothing consults is a declaration, not
    /// a promise, so both refusals live on the path that records a placement.
    StateTierPolicyViolated {
        block: LogicalStateBlockId,
        allowed_replicas: u64,
        found_replicas: u64,
    },
    /// Two spaces of one tier contend in different domains, so there is no one bandwidth figure a
    /// placement into the tier could be costed against. Aggregating across domains is not this
    /// crate's call to make, and inventing a number here is how a planner ends up costing a
    /// transfer against bandwidth that is already spoken for somewhere else.
    TierContentionDomainsDiffer {
        tier: StateTierKind,
        space: MemorySpaceId,
    },
    /// An allocation charging a reservation admitted for another resource class. A weights
    /// reservation is not state capacity wearing a different label.
    ResourceClassMismatch {
        reservation: ReservationId,
        expected: ResourceClass,
        found: ResourceClass,
    },
    /// A seal missing one of its three hashes, or carrying one in the wrong domain, or carrying a
    /// digest nobody computed.
    IncompleteSeal { component: SealComponent },
    /// The compare-and-swap lost: the observed generation is not the expected one.
    PublicationStale { expected: u64, observed: u64 },
    /// The buffer still has a live lease. The release is refused, not deferred behind an `Ok`.
    ReleaseBlockedByLease {
        buffer: BufferId,
        lease: BufferLeaseId,
    },
    /// The lease still waits on an event that has not completed.
    LeaseProtectedByEvent {
        lease: BufferLeaseId,
        event: EventId,
    },
    /// The event has already completed. Completing it twice would retire a second lease.
    EventAlreadyCompleted { event: EventId },
    /// The request would take capacity another admitted reservation is holding. This is refused
    /// before anything is allocated, which is the entire point of admission control.
    ReservationViolated {
        space: MemorySpaceId,
        requested: u64,
        available: u64,
    },
    /// The allocation is larger than what is left of the reservation it charges.
    ReservationOverdrawn {
        reservation: ReservationId,
        requested: u64,
        remaining: u64,
    },
    /// The reservation is held on another space than the request names.
    ReservationSpaceMismatch {
        reservation: ReservationId,
        expected: MemorySpaceId,
        found: MemorySpaceId,
    },
    /// The transfer's cost — payload and staging both — is not covered by the reservation. A
    /// transfer whose cost is not in the plan is a page-in hidden inside a submit.
    TransferCostNotReserved {
        reservation: ReservationId,
        required: u64,
        remaining: u64,
    },
    /// The three pools of a space were carved larger than the space.
    PoolBudgetsExceedCapacity {
        space: MemorySpaceId,
        pools: u64,
        capacity: u64,
    },
    /// The execution region is closed, and the activation buffer did not outlive it.
    RegionClosed { region: ExecutionRegionId },
    /// The handle belongs to an earlier incarnation of this region.
    RegionGenerationMismatch {
        region: ExecutionRegionId,
        expected: u64,
        found: u64,
    },
    /// Evicting the last exact copy without a backing rule that proves exactness.
    LastExactCopyEviction {
        block: LogicalStateBlockId,
        replica: StateReplicaId,
        backing: BackingRefusal,
    },
    /// A resource class with no paging policy. There is no default policy; the class that has
    /// none cannot be paged.
    PagingPolicyMissing { class: ResourceClass },
    /// A coherence state that contradicts the shards it describes.
    CoherenceContradictsShards {
        coherence: CoherenceTag,
        shards: usize,
    },
    /// A replicated representation whose replica version is not the representation's version.
    ReplicaVersionMismatch {
        representation: TensorVersion,
        replica: TensorVersion,
    },
    /// Two fields naming a space disagree.
    SpaceMismatch {
        expected: MemorySpaceId,
        found: MemorySpaceId,
    },
}

impl fmt::Display for MemoryRefusal {
    #[allow(clippy::too_many_lines)]
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(error) => write!(formatter, "{error}"),
            Self::PropertyNotDeclared { space, property } => {
                write!(formatter, "memory space {space} declares no {property}")
            }
            Self::EmptyDeclaration { property } => {
                write!(formatter, "the {property} declaration declares nothing")
            }
            Self::HostPool(error) => write!(formatter, "host pool: {error}"),
            Self::ZeroIdentity { kind } => {
                write!(formatter, "{kind} identity is zero, the vacant slot")
            }
            Self::GenerationExhausted { counter, at } => {
                write!(formatter, "{counter} is exhausted at {at}")
            }
            Self::Unknown { subject } => write!(formatter, "{subject} is not registered"),
            Self::Duplicate { subject } => write!(formatter, "{subject} is already registered"),
            Self::Exhausted {
                pool,
                requested,
                available,
            } => write!(
                formatter,
                "{pool} has {available} bytes available and {requested} were requested"
            ),
            Self::Overflow { site } => write!(formatter, "{site} does not fit"),
            Self::ZeroSize { subject } => write!(formatter, "{subject} of zero is not a size"),
            Self::AlignmentNotPowerOfTwo { alignment } => {
                write!(formatter, "alignment {alignment} is not a power of two")
            }
            Self::AlignmentBelowSpaceRequirement {
                space,
                required,
                requested,
            } => write!(
                formatter,
                "memory space {space} requires alignment {required} and {requested} was requested"
            ),
            Self::TierHasNoMemorySpace { tier } => {
                write!(formatter, "tier {tier} is bound to no memory space")
            }
            Self::SpaceNotInTier { tier, space } => {
                write!(
                    formatter,
                    "tier {tier} does not contain memory space {space}"
                )
            }
            Self::TierPersistenceUnbacked {
                tier,
                space,
                claimed,
                declared,
            } => write!(
                formatter,
                "tier {tier} claims {claimed} and memory space {space} declares {declared}"
            ),
            Self::TierAlignmentBelowSpace {
                tier,
                space,
                tier_alignment,
                space_alignment,
            } => write!(
                formatter,
                "tier {tier} states alignment {tier_alignment} and memory space {space} requires \
                 {space_alignment}"
            ),
            Self::PreferredTierNotAllowed { tier } => {
                write!(formatter, "tier {tier} is preferred and not allowed")
            }
            Self::RepeatedTier { tier } => write!(formatter, "tier {tier} appears twice"),
            Self::NoAllowedTier => formatter.write_str("the policy allows no tier"),
            Self::DurabilityFloorNotMet {
                tier,
                floor,
                declared,
            } => write!(
                formatter,
                "the policy floor is {floor} and allowed tier {tier} declares {declared}"
            ),
            Self::IllegalResidencyTransition { from, to } => {
                write!(formatter, "{from} does not transition to {to}")
            }
            Self::TransitionGuardUnsatisfied { from, to, guard } => {
                write!(formatter, "{from} to {to} requires {guard}")
            }
            Self::StatePoisoned => {
                formatter.write_str("the memory runtime's state was left poisoned by a panic")
            }
            Self::TierAccessIrreconcilable { tier, space } => write!(
                formatter,
                "tier {tier} cannot reconcile the access of memory space {space}"
            ),
            Self::StateTierPolicyViolated {
                block,
                allowed_replicas,
                found_replicas,
            } => write!(
                formatter,
                "state block {block} would hold {found_replicas} replicas where the tier policy \
                 allows {allowed_replicas}"
            ),
            Self::TierContentionDomainsDiffer { tier, space } => write!(
                formatter,
                "tier {tier} spans more than one contention domain; memory space {space} is in \
                 another one"
            ),
            Self::ResourceClassMismatch {
                reservation,
                expected,
                found,
            } => write!(
                formatter,
                "{reservation} was admitted for {found} and the request is {expected}"
            ),
            Self::IncompleteSeal { component } => write!(formatter, "the seal has no {component}"),
            Self::PublicationStale { expected, observed } => write!(
                formatter,
                "publication expected generation {expected} and observed {observed}"
            ),
            Self::ReleaseBlockedByLease { buffer, lease } => {
                write!(formatter, "{buffer} is still held by {lease}")
            }
            Self::LeaseProtectedByEvent { lease, event } => {
                write!(formatter, "{lease} still waits on {event}")
            }
            Self::EventAlreadyCompleted { event } => {
                write!(formatter, "{event} has already completed")
            }
            Self::ReservationViolated {
                space,
                requested,
                available,
            } => write!(
                formatter,
                "memory space {space} has {available} unreserved bytes and {requested} were \
                 requested"
            ),
            Self::ReservationOverdrawn {
                reservation,
                requested,
                remaining,
            } => write!(
                formatter,
                "{reservation} has {remaining} bytes left and {requested} were requested"
            ),
            Self::ReservationSpaceMismatch {
                reservation,
                expected,
                found,
            } => write!(
                formatter,
                "{reservation} is held on memory space {found}, not on {expected}"
            ),
            Self::TransferCostNotReserved {
                reservation,
                required,
                remaining,
            } => write!(
                formatter,
                "the transfer costs {required} bytes and {reservation} has {remaining} left"
            ),
            Self::PoolBudgetsExceedCapacity {
                space,
                pools,
                capacity,
            } => write!(
                formatter,
                "the pools of memory space {space} total {pools} bytes over a capacity of \
                 {capacity}"
            ),
            Self::RegionClosed { region } => write!(formatter, "{region} is closed"),
            Self::RegionGenerationMismatch {
                region,
                expected,
                found,
            } => write!(
                formatter,
                "{region} is at generation {expected} and the handle carries {found}"
            ),
            Self::LastExactCopyEviction {
                block,
                replica,
                backing,
            } => write!(
                formatter,
                "{block} replica {replica} is the last exact copy and {backing}"
            ),
            Self::PagingPolicyMissing { class } => {
                write!(formatter, "resource class {class} has no paging policy")
            }
            Self::CoherenceContradictsShards { coherence, shards } => {
                write!(formatter, "coherence {coherence} over {shards} shards")
            }
            Self::ReplicaVersionMismatch {
                representation,
                replica,
            } => write!(
                formatter,
                "the representation is at version {representation} and the replica at {replica}"
            ),
            Self::SpaceMismatch { expected, found } => write!(
                formatter,
                "memory space {found} was named where {expected} was required"
            ),
        }
    }
}

impl Error for MemoryRefusal {}

impl From<CoreError> for MemoryRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl From<MemoryError> for MemoryRefusal {
    fn from(error: MemoryError) -> Self {
        Self::HostPool(error)
    }
}
