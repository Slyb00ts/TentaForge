// =============================================================================
// File: tier.rs
// Description: A tier as a classification bound to real memory spaces, and the policy that says
//              which tiers a resource may live in. A tier name grants nothing.
// Example: capability.kernel_access(&spaces)?  // Err unless every space declares one
// =============================================================================

use crate::error::{MemoryRefusal, MemoryResult, Subject};
use crate::space::{DurabilityClass, MemorySpaceRegistry};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::num::NonZeroU64;
use tenta_core_types::MemorySpaceId;
use tenta_device::state::AlignmentRequirement;
use tenta_device::state::StateTierKind;
use tenta_device::topology::{BandwidthDomainId, BandwidthProvenance, ContentionDomainId};
use tenta_tensor::AccessMode;

/// What a tier can offer a kernel, derived from the spaces behind it.
///
/// Derived, never declared. A tier-level access declaration would be a second statement of the
/// same fact, and nothing would compare it to the spaces — which is how `DeviceLocal` comes to
/// mean "fast and addressable" in a planner that never asked the hardware.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierAccess {
    /// The weakest access any space of the tier offers: a tier is only as addressable as its
    /// least addressable space, because a placement may land in any of them.
    pub access: AccessMode,
    /// The strongest alignment any space of the tier requires.
    pub alignment: u32,
}

/// What it costs to move data into or out of a tier, read off the spaces behind it.
///
/// Derived exactly like [`TierAccess`], and for the same reason: a tier-level bandwidth figure
/// that nobody compared to the spaces is how `DeviceLocal` comes to mean "fast" in a planner that
/// never asked. The figures are the *weakest* the tier can promise — the slowest bandwidth and the
/// worst latency any of its spaces declares — because a placement may land in any of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierDataMovement {
    /// The slowest bandwidth any space of the tier declares.
    pub bytes_per_second: NonZeroU64,
    /// The worst access latency any space of the tier declares.
    pub access_nanoseconds: NonZeroU64,
    /// Where the reported bandwidth came from — the provenance of the *slowest* space, which is
    /// the space the figure was taken from. Provenances are never combined: a tier does not become
    /// measured because one of its spaces was.
    pub bandwidth_provenance: BandwidthProvenance,
    /// Where the reported latency came from, on the same rule: the worst space's own provenance.
    pub latency_provenance: BandwidthProvenance,
    /// The one bandwidth domain the tier's spaces share.
    pub bandwidth_domain: BandwidthDomainId,
    /// The one contention domain the tier's spaces share.
    pub contention_domain: ContentionDomainId,
}

/// One tier, bound to the concrete memory spaces that realize it.
///
/// Chapter 16's `persistence: PersistenceSemantics` is realized here as a [`DurabilityClass`] —
/// the *same* enum the spaces declare. A separate tier-side vocabulary would have to be mapped
/// onto the space-side one somewhere, and that mapping is precisely the place where a tier called
/// `LocalPersistent` acquires durability nobody declared.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateTierCapability {
    tier: StateTierKind,
    memory_spaces: Vec<MemorySpaceId>,
    persistence: DurabilityClass,
    alignment: AlignmentRequirement,
    maximum_transfer: Option<NonZeroU64>,
}

impl StateTierCapability {
    /// Builds a tier and checks it against the spaces it claims.
    ///
    /// Three things are compared here that a declaration cannot be trusted to keep in step:
    ///
    /// - a tier with no space is refused, because then its name would be all it had;
    /// - the durability the tier claims is compared against every space's *declared* durability,
    ///   and a space that never declared one cannot back a claim at all;
    /// - the tier's alignment is compared against every space's kernel alignment, because a tier
    ///   that rounds more weakly than its spaces would hand a kernel an address it cannot use.
    pub fn declare(
        tier: StateTierKind,
        memory_spaces: Vec<MemorySpaceId>,
        persistence: DurabilityClass,
        alignment: AlignmentRequirement,
        maximum_transfer: Option<NonZeroU64>,
        spaces: &MemorySpaceRegistry,
    ) -> MemoryResult<Self> {
        if memory_spaces.is_empty() {
            return Err(MemoryRefusal::TierHasNoMemorySpace { tier });
        }
        if alignment.0 == 0 || !alignment.0.is_power_of_two() {
            return Err(MemoryRefusal::AlignmentNotPowerOfTwo {
                alignment: alignment.0,
            });
        }
        let mut seen = BTreeSet::new();
        for space in &memory_spaces {
            if !seen.insert(*space) {
                return Err(MemoryRefusal::Duplicate {
                    subject: Subject::Space(*space),
                });
            }
            let descriptor = spaces.get(*space)?;
            // A claim of durability is backed by every space or by none: a placement may land in
            // any space of the tier, so the weakest space decides what the tier may promise.
            let declared = descriptor.durability()?;
            if !declared.at_least(persistence) {
                return Err(MemoryRefusal::TierPersistenceUnbacked {
                    tier,
                    space: *space,
                    claimed: persistence,
                    declared,
                });
            }
            if let Some(space_alignment) = descriptor.kernel_alignment()
                && alignment.0 < space_alignment
            {
                return Err(MemoryRefusal::TierAlignmentBelowSpace {
                    tier,
                    space: *space,
                    tier_alignment: alignment.0,
                    space_alignment,
                });
            }
        }
        Ok(Self {
            tier,
            memory_spaces,
            persistence,
            alignment,
            maximum_transfer,
        })
    }

    #[must_use]
    pub const fn tier(&self) -> StateTierKind {
        self.tier
    }

    #[must_use]
    pub fn memory_spaces(&self) -> &[MemorySpaceId] {
        &self.memory_spaces
    }

    /// The durability this tier claims, which construction has already compared to the spaces.
    #[must_use]
    pub const fn persistence(&self) -> DurabilityClass {
        self.persistence
    }

    #[must_use]
    pub const fn alignment(&self) -> AlignmentRequirement {
        self.alignment
    }

    #[must_use]
    pub const fn maximum_transfer(&self) -> Option<NonZeroU64> {
        self.maximum_transfer
    }

    /// Whether this tier contains a space. Placements, targets and transfers all resolve through
    /// this, so a tier and a space that disagree cannot both be recorded.
    #[must_use]
    pub fn contains(&self, space: MemorySpaceId) -> bool {
        self.memory_spaces.contains(&space)
    }

    /// The refusal for a space this tier does not contain.
    pub fn require_contains(&self, space: MemorySpaceId) -> MemoryResult<()> {
        if self.contains(space) {
            Ok(())
        } else {
            Err(MemoryRefusal::SpaceNotInTier {
                tier: self.tier,
                space,
            })
        }
    }

    /// What a kernel may do with this tier, read off the spaces.
    ///
    /// A tier whose spaces do not all declare kernel access has none: this is the read that makes
    /// `DeviceLocal` refuse rather than imply. The refusal names the first space that is silent.
    pub fn kernel_access(&self, spaces: &MemorySpaceRegistry) -> MemoryResult<TierAccess> {
        let mut access: Option<AccessMode> = None;
        let mut alignment = 1_u32;
        for space in &self.memory_spaces {
            let declared = spaces.get(*space)?.kernel_access()?;
            access = Some(match access {
                None => declared.access,
                Some(so_far) => weakest(so_far, declared.access).ok_or(
                    MemoryRefusal::TierAccessIrreconcilable {
                        tier: self.tier,
                        space: *space,
                    },
                )?,
            });
            alignment = alignment.max(declared.alignment.0);
        }
        let access = access.ok_or(MemoryRefusal::TierHasNoMemorySpace { tier: self.tier })?;
        Ok(TierAccess { access, alignment })
    }

    /// What it costs to move data in or out of this tier, read off the spaces.
    ///
    /// Fail-closed on three separate counts, because each of them is a different lie a planner
    /// would otherwise be told:
    ///
    /// - a space that declared no bandwidth or no latency propagates its own
    ///   [`MemoryRefusal::PropertyNotDeclared`], naming the space and the property;
    /// - spaces in different bandwidth or contention domains have no single figure between them,
    ///   and the answer is [`MemoryRefusal::TierContentionDomainsDiffer`] rather than an average;
    /// - a tier with no space has nothing to read at all.
    ///
    /// The provenances are combined at their weakest: one `Nominal` space makes the tier's figure
    /// `Nominal`, because a measurement that does not cover every space is not a measurement of
    /// the tier.
    pub fn data_movement(&self, spaces: &MemorySpaceRegistry) -> MemoryResult<TierDataMovement> {
        let mut movement: Option<TierDataMovement> = None;
        for space in &self.memory_spaces {
            let descriptor = spaces.get(*space)?;
            let bandwidth = descriptor.bandwidth()?;
            let latency = descriptor.latency()?;
            movement = Some(match movement {
                None => TierDataMovement {
                    bytes_per_second: bandwidth.bytes_per_second,
                    access_nanoseconds: latency.access_nanoseconds,
                    bandwidth_provenance: bandwidth.provenance,
                    latency_provenance: latency.provenance,
                    bandwidth_domain: bandwidth.bandwidth_domain,
                    contention_domain: bandwidth.contention_domain,
                },
                Some(mut so_far) => {
                    if so_far.bandwidth_domain != bandwidth.bandwidth_domain
                        || so_far.contention_domain != bandwidth.contention_domain
                    {
                        return Err(MemoryRefusal::TierContentionDomainsDiffer {
                            tier: self.tier,
                            space: *space,
                        });
                    }
                    // A figure and the provenance of that figure travel together: the tier reports
                    // the slowest space's bandwidth *and that space's* provenance, never a
                    // combination of two spaces' provenances, which would be a number no space
                    // ever declared.
                    if bandwidth.bytes_per_second < so_far.bytes_per_second {
                        so_far.bytes_per_second = bandwidth.bytes_per_second;
                        so_far.bandwidth_provenance = bandwidth.provenance;
                    }
                    if latency.access_nanoseconds > so_far.access_nanoseconds {
                        so_far.access_nanoseconds = latency.access_nanoseconds;
                        so_far.latency_provenance = latency.provenance;
                    }
                    so_far
                }
            });
        }
        movement.ok_or(MemoryRefusal::TierHasNoMemorySpace { tier: self.tier })
    }

    /// The maximum a single transfer into or out of this tier may carry.
    pub fn admit_transfer(&self, bytes: u64) -> MemoryResult<()> {
        match self.maximum_transfer {
            Some(maximum) if bytes > maximum.get() => Err(MemoryRefusal::Exhausted {
                pool: crate::error::PoolKind::Space(
                    *self
                        .memory_spaces
                        .first()
                        .ok_or(MemoryRefusal::TierHasNoMemorySpace { tier: self.tier })?,
                ),
                requested: bytes,
                available: maximum.get(),
            }),
            Some(_) | None => Ok(()),
        }
    }
}

/// The weaker of two access modes, where one exists.
///
/// `ReadWrite` weakens to whatever the other side is, and two equal modes weaken to themselves.
/// A read-only space and a write-only space have **no** common access, and the answer is `None`
/// rather than a guess: an earlier version returned `ReadOnly` there, inventing read access over a
/// space whose declaration says it can only be written.
fn weakest(left: AccessMode, right: AccessMode) -> Option<AccessMode> {
    match (left, right) {
        (AccessMode::ReadWrite, other) | (other, AccessMode::ReadWrite) => Some(other),
        (AccessMode::ReadOnly, AccessMode::ReadOnly) => Some(AccessMode::ReadOnly),
        (AccessMode::WriteOnly, AccessMode::WriteOnly) => Some(AccessMode::WriteOnly),
        (AccessMode::ReadOnly, AccessMode::WriteOnly)
        | (AccessMode::WriteOnly, AccessMode::ReadOnly) => None,
    }
}

/// The tiers this runtime knows about.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TierRegistry {
    tiers: BTreeMap<StateTierKind, StateTierCapability>,
}

impl TierRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, capability: StateTierCapability) -> MemoryResult<()> {
        let tier = capability.tier();
        if self.tiers.contains_key(&tier) {
            return Err(MemoryRefusal::Duplicate {
                subject: Subject::Tier(tier),
            });
        }
        self.tiers.insert(tier, capability);
        Ok(())
    }

    pub fn get(&self, tier: StateTierKind) -> MemoryResult<&StateTierCapability> {
        self.tiers.get(&tier).ok_or(MemoryRefusal::Unknown {
            subject: Subject::Tier(tier),
        })
    }

    /// The tier a space belongs to, or the refusal that no registered tier contains it.
    pub fn tier_of(&self, space: MemorySpaceId) -> MemoryResult<StateTierKind> {
        self.tiers
            .values()
            .find(|capability| capability.contains(space))
            .map(StateTierCapability::tier)
            .ok_or(MemoryRefusal::Unknown {
                subject: Subject::Space(space),
            })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.tiers.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tiers.is_empty()
    }
}

/// How much of a resource must stay in the hottest allowed tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MinimumHotResidency {
    pub blocks: u64,
}

/// When blocks are brought in ahead of use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StatePrefetchPolicy {
    Never,
    OnDemand,
    Ahead { blocks: NonZeroU64 },
}

/// How a tier chooses what to give up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StateEvictionPolicy {
    /// Nothing leaves this tier. A tier that fills refuses admission rather than evicting.
    Forbidden,
    LeastRecentlyUsed,
    /// Cheapest to reproduce goes first, which needs the per-class recompute cost.
    ByRecomputeCost,
}

/// When a dirty block is written to a colder tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StateWritebackPolicy {
    Never,
    OnEviction,
    Continuous,
}

/// How many tiers may hold a copy at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CrossTierReplicaPolicy {
    /// Exactly one copy exists. Every eviction is therefore an eviction of the last exact copy.
    Single,
    AtMost {
        replicas: NonZeroU64,
    },
}

/// Where a resource is allowed to live and in what order it is preferred.
///
/// Chapter 16's `durability_floor: StepDurabilityClass` is realized as a [`DurabilityClass`]:
/// `StepDurabilityClass` is TF-P02-016's type and pinning a request to it is that card's job.
/// What this card owns is the floor a *placement* has to clear, which is a property of the tier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateTierPolicy {
    allowed_tiers: Vec<StateTierKind>,
    preferred_order: Vec<StateTierKind>,
    minimum_hot_residency: MinimumHotResidency,
    prefetch: StatePrefetchPolicy,
    eviction: StateEvictionPolicy,
    writeback: StateWritebackPolicy,
    replica_policy: CrossTierReplicaPolicy,
    durability_floor: DurabilityClass,
}

impl StateTierPolicy {
    /// Builds a policy and checks it against the tiers it names.
    ///
    /// The checks are the ones nothing else would make: a preference for a tier that is not
    /// allowed, the same tier twice, an empty allow-list, and an allowed tier whose declared
    /// durability is below the floor the policy states. The last of these is the one that matters:
    /// a policy is a promise about where state may go, and a floor nobody compared to the tiers is
    /// not a promise.
    #[allow(clippy::too_many_arguments)]
    pub fn declare(
        allowed_tiers: Vec<StateTierKind>,
        preferred_order: Vec<StateTierKind>,
        minimum_hot_residency: MinimumHotResidency,
        prefetch: StatePrefetchPolicy,
        eviction: StateEvictionPolicy,
        writeback: StateWritebackPolicy,
        replica_policy: CrossTierReplicaPolicy,
        durability_floor: DurabilityClass,
        tiers: &TierRegistry,
    ) -> MemoryResult<Self> {
        if allowed_tiers.is_empty() {
            return Err(MemoryRefusal::NoAllowedTier);
        }
        let mut allowed = BTreeSet::new();
        for tier in &allowed_tiers {
            if !allowed.insert(*tier) {
                return Err(MemoryRefusal::RepeatedTier { tier: *tier });
            }
            let declared = tiers.get(*tier)?.persistence();
            if !declared.at_least(durability_floor) {
                return Err(MemoryRefusal::DurabilityFloorNotMet {
                    tier: *tier,
                    floor: durability_floor,
                    declared,
                });
            }
        }
        let mut preferred = BTreeSet::new();
        for tier in &preferred_order {
            if !allowed.contains(tier) {
                return Err(MemoryRefusal::PreferredTierNotAllowed { tier: *tier });
            }
            if !preferred.insert(*tier) {
                return Err(MemoryRefusal::RepeatedTier { tier: *tier });
            }
        }
        Ok(Self {
            allowed_tiers,
            preferred_order,
            minimum_hot_residency,
            prefetch,
            eviction,
            writeback,
            replica_policy,
            durability_floor,
        })
    }

    #[must_use]
    pub fn allowed_tiers(&self) -> &[StateTierKind] {
        &self.allowed_tiers
    }

    #[must_use]
    pub fn preferred_order(&self) -> &[StateTierKind] {
        &self.preferred_order
    }

    #[must_use]
    pub const fn minimum_hot_residency(&self) -> MinimumHotResidency {
        self.minimum_hot_residency
    }

    #[must_use]
    pub const fn prefetch(&self) -> StatePrefetchPolicy {
        self.prefetch
    }

    #[must_use]
    pub const fn eviction(&self) -> StateEvictionPolicy {
        self.eviction
    }

    #[must_use]
    pub const fn writeback(&self) -> StateWritebackPolicy {
        self.writeback
    }

    #[must_use]
    pub const fn replica_policy(&self) -> CrossTierReplicaPolicy {
        self.replica_policy
    }

    #[must_use]
    pub const fn durability_floor(&self) -> DurabilityClass {
        self.durability_floor
    }

    /// Whether a tier is allowed by this policy, as a refusal rather than a boolean where the
    /// answer decides a placement.
    pub fn require_allowed(&self, tier: StateTierKind) -> MemoryResult<()> {
        if self.allowed_tiers.contains(&tier) {
            Ok(())
        } else {
            Err(MemoryRefusal::PreferredTierNotAllowed { tier })
        }
    }
}

impl fmt::Display for TierAccess {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?} aligned to {}", self.access, self.alignment)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::{
        DurabilityClass, KernelAccess, MemorySpaceDescriptor, SpaceBandwidth, SpaceLatency,
        SpaceProperty,
    };
    use tenta_core_types::MemorySpaceId;

    fn space_id(raw: u64) -> MemorySpaceId {
        MemorySpaceId::new(raw).expect("a non-zero identity")
    }

    fn bytes(raw: u64) -> NonZeroU64 {
        NonZeroU64::new(raw).expect("a non-zero size")
    }

    fn registry_with(descriptors: Vec<MemorySpaceDescriptor>) -> MemorySpaceRegistry {
        let mut registry = MemorySpaceRegistry::new();
        for descriptor in descriptors {
            registry.register(descriptor).expect("distinct identities");
        }
        registry
    }

    /// A space that declares everything a device-local tier would want.
    fn vram(raw: u64) -> MemorySpaceDescriptor {
        MemorySpaceDescriptor::new(space_id(raw), bytes(1 << 30))
            .with_durability(DurabilityClass::Volatile)
            .with_kernel_access(KernelAccess {
                access: AccessMode::ReadWrite,
                alignment: AlignmentRequirement(256),
            })
    }

    /// A space that declares durability and nothing else.
    fn nvme(raw: u64, durability: DurabilityClass) -> MemorySpaceDescriptor {
        MemorySpaceDescriptor::new(space_id(raw), bytes(1 << 40)).with_durability(durability)
    }

    #[test]
    fn tier_name_grants_nothing() {
        // `DeviceLocal` over a space that never declared kernel access gives no kernel access.
        let spaces = registry_with(vec![
            MemorySpaceDescriptor::new(space_id(1), bytes(1 << 30))
                .with_durability(DurabilityClass::Volatile),
        ]);
        let device_local = StateTierCapability::declare(
            StateTierKind::DeviceLocal,
            vec![space_id(1)],
            DurabilityClass::Volatile,
            AlignmentRequirement(256),
            None,
            &spaces,
        )
        .expect("a tier over a declared space");
        assert_eq!(
            device_local.kernel_access(&spaces),
            Err(MemoryRefusal::PropertyNotDeclared {
                space: space_id(1),
                property: SpaceProperty::KernelAccess
            })
        );

        // `LocalPersistent` over a volatile space is not durable, and the refusal carries both
        // the claim and what the space actually declared.
        let volatile_store = registry_with(vec![nvme(2, DurabilityClass::Volatile)]);
        assert_eq!(
            StateTierCapability::declare(
                StateTierKind::LocalPersistent,
                vec![space_id(2)],
                DurabilityClass::SurvivesPowerLoss,
                AlignmentRequirement(4096),
                None,
                &volatile_store,
            ),
            Err(MemoryRefusal::TierPersistenceUnbacked {
                tier: StateTierKind::LocalPersistent,
                space: space_id(2),
                claimed: DurabilityClass::SurvivesPowerLoss,
                declared: DurabilityClass::Volatile,
            })
        );

        // A space that never declared durability at all cannot back any claim, not even the
        // weakest one: undeclared is not `Volatile`.
        let silent = registry_with(vec![MemorySpaceDescriptor::new(
            space_id(3),
            bytes(1 << 30),
        )]);
        assert_eq!(
            StateTierCapability::declare(
                StateTierKind::HostPageable,
                vec![space_id(3)],
                DurabilityClass::Volatile,
                AlignmentRequirement(64),
                None,
                &silent,
            ),
            Err(MemoryRefusal::PropertyNotDeclared {
                space: space_id(3),
                property: SpaceProperty::Durability
            })
        );

        // And with the capability declared, the same tier answers.
        let real = registry_with(vec![vram(4)]);
        let tier = StateTierCapability::declare(
            StateTierKind::DeviceLocal,
            vec![space_id(4)],
            DurabilityClass::Volatile,
            AlignmentRequirement(256),
            None,
            &real,
        )
        .expect("declared");
        assert_eq!(
            tier.kernel_access(&real).expect("declared"),
            TierAccess {
                access: AccessMode::ReadWrite,
                alignment: 256
            }
        );
    }

    #[test]
    fn a_tier_cannot_invent_an_access_its_spaces_do_not_share() {
        // One space reads only, the other writes only. There is no access a placement in this tier
        // could rely on, and the refusal says which space made it irreconcilable rather than
        // handing back the intersection of two disjoint declarations.
        let read_only = MemorySpaceDescriptor::new(space_id(1), bytes(1 << 20))
            .with_durability(DurabilityClass::Volatile)
            .with_kernel_access(KernelAccess {
                access: AccessMode::ReadOnly,
                alignment: AlignmentRequirement(256),
            });
        let write_only = MemorySpaceDescriptor::new(space_id(2), bytes(1 << 20))
            .with_durability(DurabilityClass::Volatile)
            .with_kernel_access(KernelAccess {
                access: AccessMode::WriteOnly,
                alignment: AlignmentRequirement(64),
            });
        let spaces = registry_with(vec![read_only, write_only]);
        let tier = StateTierCapability::declare(
            StateTierKind::DeviceLocal,
            vec![space_id(1), space_id(2)],
            DurabilityClass::Volatile,
            AlignmentRequirement(256),
            None,
            &spaces,
        )
        .expect("both spaces declare their durability and alignment");
        assert_eq!(
            tier.kernel_access(&spaces),
            Err(MemoryRefusal::TierAccessIrreconcilable {
                tier: StateTierKind::DeviceLocal,
                space: space_id(2),
            })
        );

        // Read-write beside read-only is reconcilable and weakens to read-only, with the stronger
        // of the two alignments.
        let mixed = registry_with(vec![
            MemorySpaceDescriptor::new(space_id(1), bytes(1 << 20))
                .with_durability(DurabilityClass::Volatile)
                .with_kernel_access(KernelAccess {
                    access: AccessMode::ReadWrite,
                    alignment: AlignmentRequirement(64),
                }),
            MemorySpaceDescriptor::new(space_id(2), bytes(1 << 20))
                .with_durability(DurabilityClass::Volatile)
                .with_kernel_access(KernelAccess {
                    access: AccessMode::ReadOnly,
                    alignment: AlignmentRequirement(256),
                }),
        ]);
        let tier = StateTierCapability::declare(
            StateTierKind::DeviceLocal,
            vec![space_id(1), space_id(2)],
            DurabilityClass::Volatile,
            AlignmentRequirement(256),
            None,
            &mixed,
        )
        .expect("declared");
        assert_eq!(
            tier.kernel_access(&mixed).expect("reconcilable"),
            TierAccess {
                access: AccessMode::ReadOnly,
                alignment: 256
            }
        );
    }

    fn bandwidth(bytes_per_second: u64, provenance: BandwidthProvenance) -> SpaceBandwidth {
        SpaceBandwidth {
            bytes_per_second: bytes(bytes_per_second),
            provenance,
            bandwidth_domain: BandwidthDomainId::new(1).expect("non-zero"),
            contention_domain: ContentionDomainId::new(1).expect("non-zero"),
        }
    }

    #[test]
    fn a_tier_reports_the_weakest_data_movement_of_its_spaces() {
        // The data-movement half of "a tier name grants nothing". Two spaces, different figures:
        // the tier promises the slower bandwidth and the worse latency, because a placement may
        // land in either, and each figure carries the provenance of the space it came from rather
        // than a provenance combined out of both.
        let spaces = registry_with(vec![
            vram(1)
                .with_bandwidth(bandwidth(1_600_000_000_000, BandwidthProvenance::Measured))
                .with_latency(SpaceLatency {
                    access_nanoseconds: bytes(350),
                    provenance: BandwidthProvenance::Measured,
                }),
            vram(2)
                .with_bandwidth(bandwidth(64_000_000_000, BandwidthProvenance::Nominal))
                .with_latency(SpaceLatency {
                    access_nanoseconds: bytes(1_200),
                    provenance: BandwidthProvenance::Nominal,
                }),
        ]);
        let tier = StateTierCapability::declare(
            StateTierKind::DeviceLocal,
            vec![space_id(1), space_id(2)],
            DurabilityClass::Volatile,
            AlignmentRequirement(256),
            None,
            &spaces,
        )
        .expect("both spaces back the claim");

        let movement = tier.data_movement(&spaces).expect("both spaces declared");
        assert_eq!(movement.bytes_per_second.get(), 64_000_000_000);
        assert_eq!(movement.access_nanoseconds.get(), 1_200);
        assert_eq!(movement.bandwidth_provenance, BandwidthProvenance::Nominal);
        assert_eq!(movement.latency_provenance, BandwidthProvenance::Nominal);
        assert_eq!(
            movement.bandwidth_domain,
            BandwidthDomainId::new(1).expect("non-zero")
        );
        assert_eq!(
            movement.contention_domain,
            ContentionDomainId::new(1).expect("non-zero")
        );
    }

    #[test]
    fn a_tier_data_movement_figure_is_refused_rather_than_invented() {
        // Three ways the figure does not exist, and three different refusals. None of them is a
        // number.
        //
        // One: a space that declared a bandwidth but no latency.
        let half =
            registry_with(vec![vram(1).with_bandwidth(bandwidth(
                1_000_000_000,
                BandwidthProvenance::Nominal,
            ))]);
        let tier = StateTierCapability::declare(
            StateTierKind::DeviceLocal,
            vec![space_id(1)],
            DurabilityClass::Volatile,
            AlignmentRequirement(256),
            None,
            &half,
        )
        .expect("durability and alignment are declared");
        assert_eq!(
            tier.data_movement(&half),
            Err(MemoryRefusal::PropertyNotDeclared {
                space: space_id(1),
                property: SpaceProperty::Latency,
            })
        );

        // Two: a space that declared neither.
        let none = registry_with(vec![vram(1)]);
        let bare_tier = StateTierCapability::declare(
            StateTierKind::DeviceLocal,
            vec![space_id(1)],
            DurabilityClass::Volatile,
            AlignmentRequirement(256),
            None,
            &none,
        )
        .expect("durability and alignment are declared");
        assert_eq!(
            bare_tier.data_movement(&none),
            Err(MemoryRefusal::PropertyNotDeclared {
                space: space_id(1),
                property: SpaceProperty::Bandwidth,
            })
        );

        // Three: two spaces contending in different domains. There is no aggregate to report, and
        // averaging them would cost a transfer against bandwidth somebody else is already using.
        let latency = SpaceLatency {
            access_nanoseconds: bytes(400),
            provenance: BandwidthProvenance::Measured,
        };
        let split = registry_with(vec![
            vram(1)
                .with_bandwidth(bandwidth(1_000_000_000, BandwidthProvenance::Measured))
                .with_latency(latency),
            vram(2)
                .with_bandwidth(SpaceBandwidth {
                    bytes_per_second: bytes(1_000_000_000),
                    provenance: BandwidthProvenance::Measured,
                    bandwidth_domain: BandwidthDomainId::new(1).expect("non-zero"),
                    contention_domain: ContentionDomainId::new(2).expect("non-zero"),
                })
                .with_latency(latency),
        ]);
        let spanning = StateTierCapability::declare(
            StateTierKind::DeviceLocal,
            vec![space_id(1), space_id(2)],
            DurabilityClass::Volatile,
            AlignmentRequirement(256),
            None,
            &split,
        )
        .expect("both spaces back the claim");
        assert_eq!(
            spanning.data_movement(&split),
            Err(MemoryRefusal::TierContentionDomainsDiffer {
                tier: StateTierKind::DeviceLocal,
                space: space_id(2),
            })
        );
    }

    #[test]
    fn a_tier_without_a_memory_space_is_refused() {
        let spaces = registry_with(vec![vram(1)]);
        assert_eq!(
            StateTierCapability::declare(
                StateTierKind::DeviceLocal,
                Vec::new(),
                DurabilityClass::Volatile,
                AlignmentRequirement(256),
                None,
                &spaces,
            ),
            Err(MemoryRefusal::TierHasNoMemorySpace {
                tier: StateTierKind::DeviceLocal
            })
        );
        // An unregistered space is refused too: a tier cannot be bound to a space nobody declared.
        assert_eq!(
            StateTierCapability::declare(
                StateTierKind::DeviceLocal,
                vec![space_id(9)],
                DurabilityClass::Volatile,
                AlignmentRequirement(256),
                None,
                &spaces,
            ),
            Err(MemoryRefusal::Unknown {
                subject: Subject::Space(space_id(9))
            })
        );
    }

    #[test]
    fn a_tier_may_not_round_more_weakly_than_its_spaces() {
        let spaces = registry_with(vec![vram(1)]);
        assert_eq!(
            StateTierCapability::declare(
                StateTierKind::DeviceLocal,
                vec![space_id(1)],
                DurabilityClass::Volatile,
                AlignmentRequirement(64),
                None,
                &spaces,
            ),
            Err(MemoryRefusal::TierAlignmentBelowSpace {
                tier: StateTierKind::DeviceLocal,
                space: space_id(1),
                tier_alignment: 64,
                space_alignment: 256,
            })
        );
        assert_eq!(
            StateTierCapability::declare(
                StateTierKind::DeviceLocal,
                vec![space_id(1)],
                DurabilityClass::Volatile,
                AlignmentRequirement(96),
                None,
                &spaces,
            ),
            Err(MemoryRefusal::AlignmentNotPowerOfTwo { alignment: 96 })
        );
    }

    #[test]
    fn tier_policy_preferences_are_a_subset_of_what_is_allowed() {
        let spaces = registry_with(vec![vram(1), nvme(2, DurabilityClass::SurvivesPowerLoss)]);
        let mut tiers = TierRegistry::new();
        tiers
            .register(
                StateTierCapability::declare(
                    StateTierKind::DeviceLocal,
                    vec![space_id(1)],
                    DurabilityClass::Volatile,
                    AlignmentRequirement(256),
                    None,
                    &spaces,
                )
                .expect("declared"),
            )
            .expect("first");
        tiers
            .register(
                StateTierCapability::declare(
                    StateTierKind::LocalPersistent,
                    vec![space_id(2)],
                    DurabilityClass::SurvivesPowerLoss,
                    AlignmentRequirement(4096),
                    Some(bytes(1 << 20)),
                    &spaces,
                )
                .expect("declared"),
            )
            .expect("second");

        let declare = |allowed: Vec<StateTierKind>, preferred: Vec<StateTierKind>, floor| {
            StateTierPolicy::declare(
                allowed,
                preferred,
                MinimumHotResidency { blocks: 8 },
                StatePrefetchPolicy::OnDemand,
                StateEvictionPolicy::ByRecomputeCost,
                StateWritebackPolicy::OnEviction,
                CrossTierReplicaPolicy::Single,
                floor,
                &tiers,
            )
        };

        assert_eq!(
            declare(
                vec![StateTierKind::DeviceLocal],
                vec![StateTierKind::LocalPersistent],
                DurabilityClass::Volatile,
            ),
            Err(MemoryRefusal::PreferredTierNotAllowed {
                tier: StateTierKind::LocalPersistent
            })
        );
        assert_eq!(
            declare(Vec::new(), Vec::new(), DurabilityClass::Volatile),
            Err(MemoryRefusal::NoAllowedTier)
        );
        assert_eq!(
            declare(
                vec![StateTierKind::DeviceLocal, StateTierKind::DeviceLocal],
                Vec::new(),
                DurabilityClass::Volatile,
            ),
            Err(MemoryRefusal::RepeatedTier {
                tier: StateTierKind::DeviceLocal
            })
        );
        // The floor is compared to what the tiers declare, not to their names.
        assert_eq!(
            declare(
                vec![StateTierKind::DeviceLocal],
                Vec::new(),
                DurabilityClass::SurvivesPowerLoss,
            ),
            Err(MemoryRefusal::DurabilityFloorNotMet {
                tier: StateTierKind::DeviceLocal,
                floor: DurabilityClass::SurvivesPowerLoss,
                declared: DurabilityClass::Volatile,
            })
        );
        let policy = declare(
            vec![StateTierKind::DeviceLocal, StateTierKind::LocalPersistent],
            vec![StateTierKind::DeviceLocal, StateTierKind::LocalPersistent],
            DurabilityClass::Volatile,
        )
        .expect("a consistent policy");
        assert_eq!(policy.preferred_order().len(), 2);
        assert!(policy.require_allowed(StateTierKind::HostPinned).is_err());
        assert!(policy.require_allowed(StateTierKind::DeviceLocal).is_ok());
    }

    #[test]
    fn a_tier_and_a_space_that_disagree_cannot_both_be_recorded() {
        let spaces = registry_with(vec![vram(1), vram(2)]);
        let tier = StateTierCapability::declare(
            StateTierKind::DeviceLocal,
            vec![space_id(1)],
            DurabilityClass::Volatile,
            AlignmentRequirement(256),
            None,
            &spaces,
        )
        .expect("declared");
        assert_eq!(
            tier.require_contains(space_id(2)),
            Err(MemoryRefusal::SpaceNotInTier {
                tier: StateTierKind::DeviceLocal,
                space: space_id(2)
            })
        );
        assert!(tier.require_contains(space_id(1)).is_ok());

        let mut tiers = TierRegistry::new();
        tiers.register(tier).expect("first");
        assert_eq!(tiers.tier_of(space_id(1)), Ok(StateTierKind::DeviceLocal));
        assert_eq!(
            tiers.tier_of(space_id(2)),
            Err(MemoryRefusal::Unknown {
                subject: Subject::Space(space_id(2))
            })
        );
        assert_eq!(
            tiers.get(StateTierKind::HostPinned),
            Err(MemoryRefusal::Unknown {
                subject: Subject::Tier(StateTierKind::HostPinned)
            })
        );
    }

    #[test]
    fn a_maximum_transfer_is_a_limit_and_not_a_hint() {
        let spaces = registry_with(vec![nvme(1, DurabilityClass::SurvivesPowerLoss)]);
        let tier = StateTierCapability::declare(
            StateTierKind::LocalPersistent,
            vec![space_id(1)],
            DurabilityClass::SurvivesPowerLoss,
            AlignmentRequirement(4096),
            Some(bytes(1 << 20)),
            &spaces,
        )
        .expect("declared");
        assert!(tier.admit_transfer(1 << 20).is_ok());
        assert!(matches!(
            tier.admit_transfer((1 << 20) + 1),
            Err(MemoryRefusal::Exhausted { .. })
        ));
    }
}
