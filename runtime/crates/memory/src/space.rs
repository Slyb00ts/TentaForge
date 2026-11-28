// =============================================================================
// File: space.rs
// Description: A memory space and the properties that are read off its capabilities. A property
//              nobody declared is a refusal, never a default and never an inference from a name.
// Example: descriptor.kernel_access()?  // Err(PropertyNotDeclared) until somebody declares it
// =============================================================================

use crate::error::{MemoryRefusal, MemoryResult, Subject};
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;
use tenta_core_types::{CapabilityId, CapabilitySet, MemorySpaceId};
use tenta_device::memory::CoherenceKind;
use tenta_device::memory::ExternalMemoryKind;
use tenta_device::state::AlignmentRequirement;
use tenta_device::topology::{BandwidthDomainId, BandwidthProvenance, ContentionDomainId};
use tenta_tensor::AccessMode;

/// The namespace every property capability of a memory space is named in.
pub const SPACE_CAPABILITY_NAMESPACE: &str = "memory-space";

/// The properties a space can declare, as one closed list.
///
/// The list is closed because it is the *only* place a property is named: the descriptor derives
/// its capability set from the values it holds, so there is no second list to keep in step and no
/// way to declare a capability whose value is absent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum SpaceProperty {
    Bandwidth,
    Latency,
    Durability,
    Coherence,
    KernelAccess,
    DmaRegistration,
}

impl SpaceProperty {
    /// Every property, so a caller can enumerate what a space did and did not declare.
    pub const ALL: [Self; 6] = [
        Self::Bandwidth,
        Self::Latency,
        Self::Durability,
        Self::Coherence,
        Self::KernelAccess,
        Self::DmaRegistration,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bandwidth => "bandwidth",
            Self::Latency => "latency",
            Self::Durability => "durability",
            Self::Coherence => "coherence",
            Self::KernelAccess => "kernel-access",
            Self::DmaRegistration => "dma-registration",
        }
    }

    /// The capability identity a caller requires when it needs this property.
    pub fn capability(self) -> MemoryResult<CapabilityId> {
        CapabilityId::new(SPACE_CAPABILITY_NAMESPACE, self.as_str(), 1).map_err(MemoryRefusal::Core)
    }
}

impl fmt::Display for SpaceProperty {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// How long the bytes in a space survive.
///
/// `Volatile` is a *declared* answer, not the absence of one. A space that never declared its
/// durability at all is a third thing, and reading it is a refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum DurabilityClass {
    /// Gone when the process goes.
    Volatile,
    /// Survives the process, not the machine.
    SurvivesProcess,
    /// Survives power loss, given the integrity contract of chapter 16 the persistent tier owes.
    SurvivesPowerLoss,
}

impl DurabilityClass {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Volatile => "volatile",
            Self::SurvivesProcess => "survives-process",
            Self::SurvivesPowerLoss => "survives-power-loss",
        }
    }

    /// Whether this class is at least as strong as another. The order is deliberate and total:
    /// a durability floor is meaningless without one.
    #[must_use]
    pub const fn at_least(self, floor: Self) -> bool {
        self.rank() >= floor.rank()
    }

    const fn rank(self) -> u8 {
        match self {
            Self::Volatile => 0,
            Self::SurvivesProcess => 1,
            Self::SurvivesPowerLoss => 2,
        }
    }
}

impl fmt::Display for DurabilityClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A bandwidth figure that cannot be stated without saying what it is shared with.
///
/// The domain identities are part of the value rather than optional neighbours of it, so a space
/// physically cannot declare a number without naming the domain it contends in. Aggregating
/// across a domain remains `tenta_device`'s refusal to make; this crate only guarantees that the
/// question can be asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceBandwidth {
    pub bytes_per_second: NonZeroU64,
    pub provenance: BandwidthProvenance,
    pub bandwidth_domain: BandwidthDomainId,
    pub contention_domain: ContentionDomainId,
}

/// The access latency of a space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceLatency {
    pub access_nanoseconds: NonZeroU64,
    pub provenance: BandwidthProvenance,
}

/// What a kernel of the owning device may do with the bytes of this space, directly.
///
/// There is no "declared but grants nothing" shape: the access mode is one of three real answers
/// and the alignment is a requirement, so declaring this capability always says something.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelAccess {
    pub access: AccessMode,
    pub alignment: AlignmentRequirement,
}

/// What of this space can be registered for direct device transfer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DmaRegistration {
    kinds: Vec<ExternalMemoryKind>,
    pinned: bool,
}

impl DmaRegistration {
    /// Builds a registration capability, refusing one that registers nothing.
    ///
    /// An empty kind list is not a declaration; it is the absence of one wearing a declaration's
    /// clothes, and a planner reading it as "registrable" would be right about the type and wrong
    /// about the hardware.
    pub fn new(kinds: Vec<ExternalMemoryKind>, pinned: bool) -> MemoryResult<Self> {
        if kinds.is_empty() {
            return Err(MemoryRefusal::EmptyDeclaration {
                property: SpaceProperty::DmaRegistration,
            });
        }
        Ok(Self { kinds, pinned })
    }

    #[must_use]
    pub fn kinds(&self) -> &[ExternalMemoryKind] {
        &self.kinds
    }

    #[must_use]
    pub const fn is_pinned(&self) -> bool {
        self.pinned
    }

    #[must_use]
    pub fn registers(&self, kind: ExternalMemoryKind) -> bool {
        self.kinds.contains(&kind)
    }
}

/// One physical memory space, described by what somebody declared about it.
///
/// Every property is `Option`, and the `Option` is the declaration: there is no separate
/// capability set to fall out of step with the values, because [`Self::declared_capabilities`]
/// derives the set from the values. Two places that must agree by hand is the defect this shape
/// removes rather than checks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemorySpaceDescriptor {
    id: MemorySpaceId,
    capacity_bytes: NonZeroU64,
    bandwidth: Option<SpaceBandwidth>,
    latency: Option<SpaceLatency>,
    durability: Option<DurabilityClass>,
    coherence: Option<CoherenceKind>,
    kernel_access: Option<KernelAccess>,
    dma_registration: Option<DmaRegistration>,
}

impl MemorySpaceDescriptor {
    /// A space that declares nothing but its identity and how much of it there is.
    ///
    /// Capacity is not a property that can be undeclared: a space of unknown size cannot be
    /// admitted against, and admission is the only thing standing between a request and an
    /// out-of-memory in the middle of a decode step.
    #[must_use]
    pub const fn new(id: MemorySpaceId, capacity_bytes: NonZeroU64) -> Self {
        Self {
            id,
            capacity_bytes,
            bandwidth: None,
            latency: None,
            durability: None,
            coherence: None,
            kernel_access: None,
            dma_registration: None,
        }
    }

    #[must_use]
    pub fn with_bandwidth(mut self, bandwidth: SpaceBandwidth) -> Self {
        self.bandwidth = Some(bandwidth);
        self
    }

    #[must_use]
    pub fn with_latency(mut self, latency: SpaceLatency) -> Self {
        self.latency = Some(latency);
        self
    }

    #[must_use]
    pub fn with_durability(mut self, durability: DurabilityClass) -> Self {
        self.durability = Some(durability);
        self
    }

    #[must_use]
    pub fn with_coherence(mut self, coherence: CoherenceKind) -> Self {
        self.coherence = Some(coherence);
        self
    }

    #[must_use]
    pub fn with_kernel_access(mut self, access: KernelAccess) -> Self {
        self.kernel_access = Some(access);
        self
    }

    #[must_use]
    pub fn with_dma_registration(mut self, registration: DmaRegistration) -> Self {
        self.dma_registration = Some(registration);
        self
    }

    #[must_use]
    pub const fn id(&self) -> MemorySpaceId {
        self.id
    }

    #[must_use]
    pub const fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes.get()
    }

    /// The bandwidth of this space, or the refusal that says nobody declared one.
    pub fn bandwidth(&self) -> MemoryResult<SpaceBandwidth> {
        self.bandwidth
            .ok_or_else(|| self.not_declared(SpaceProperty::Bandwidth))
    }

    pub fn latency(&self) -> MemoryResult<SpaceLatency> {
        self.latency
            .ok_or_else(|| self.not_declared(SpaceProperty::Latency))
    }

    pub fn durability(&self) -> MemoryResult<DurabilityClass> {
        self.durability
            .ok_or_else(|| self.not_declared(SpaceProperty::Durability))
    }

    pub fn coherence(&self) -> MemoryResult<CoherenceKind> {
        self.coherence
            .ok_or_else(|| self.not_declared(SpaceProperty::Coherence))
    }

    pub fn kernel_access(&self) -> MemoryResult<KernelAccess> {
        self.kernel_access
            .ok_or_else(|| self.not_declared(SpaceProperty::KernelAccess))
    }

    pub fn dma_registration(&self) -> MemoryResult<&DmaRegistration> {
        self.dma_registration
            .as_ref()
            .ok_or_else(|| self.not_declared(SpaceProperty::DmaRegistration))
    }

    /// The alignment a kernel of this space needs, or one byte where no kernel touches it.
    ///
    /// Deliberately *not* a defaulted property read: a space with no kernel access has no kernel
    /// alignment requirement, which is a different statement from "aligned to one".
    #[must_use]
    pub fn kernel_alignment(&self) -> Option<u32> {
        self.kernel_access.map(|access| access.alignment.0)
    }

    /// Which properties this space declares, in the capability vocabulary the rest of the
    /// workspace speaks, derived from the values themselves.
    ///
    /// This is the whole reason there is no capability set stored alongside the values. A stored
    /// set could say `kernel-access` while the value was absent, and nothing would compare them.
    pub fn declared_capabilities(&self) -> MemoryResult<CapabilitySet> {
        let mut declared = CapabilitySet::new();
        for property in SpaceProperty::ALL {
            if self.declares(property) {
                declared.declare(property.capability()?);
            }
        }
        Ok(declared)
    }

    /// Whether one property is declared, without reading its value.
    #[must_use]
    pub const fn declares(&self, property: SpaceProperty) -> bool {
        match property {
            SpaceProperty::Bandwidth => self.bandwidth.is_some(),
            SpaceProperty::Latency => self.latency.is_some(),
            SpaceProperty::Durability => self.durability.is_some(),
            SpaceProperty::Coherence => self.coherence.is_some(),
            SpaceProperty::KernelAccess => self.kernel_access.is_some(),
            SpaceProperty::DmaRegistration => self.dma_registration.is_some(),
        }
    }

    /// The refusal for a property this space never declared. It names the space as well as the
    /// property, because a planner recovering from it has to know which space to look at next.
    const fn not_declared(&self, property: SpaceProperty) -> MemoryRefusal {
        MemoryRefusal::PropertyNotDeclared {
            space: self.id,
            property,
        }
    }
}

/// The spaces this runtime knows about.
///
/// A space that is not here does not exist: every placement, transfer, tier and allocation
/// resolves through the registry, and an unregistered identity is a refusal rather than an
/// allocation against a budget nobody is tracking.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemorySpaceRegistry {
    spaces: BTreeMap<MemorySpaceId, MemorySpaceDescriptor>,
}

impl MemorySpaceRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a space, refusing a second registration of the same identity.
    ///
    /// Replacing silently would let a later declaration weaken an earlier one — a space that was
    /// registered with `SurvivesPowerLoss` becoming `Volatile` under the same identity, with every
    /// tier that already validated against it unchanged.
    pub fn register(&mut self, descriptor: MemorySpaceDescriptor) -> MemoryResult<()> {
        let id = descriptor.id();
        if self.spaces.contains_key(&id) {
            return Err(MemoryRefusal::Duplicate {
                subject: Subject::Space(id),
            });
        }
        self.spaces.insert(id, descriptor);
        Ok(())
    }

    /// The descriptor of a space, refusing an identity nobody registered.
    pub fn get(&self, space: MemorySpaceId) -> MemoryResult<&MemorySpaceDescriptor> {
        self.spaces.get(&space).ok_or(MemoryRefusal::Unknown {
            subject: Subject::Space(space),
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.spaces.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.spaces.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &MemorySpaceDescriptor> {
        self.spaces.values()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn space_id(raw: u64) -> MemorySpaceId {
        MemorySpaceId::new(raw).expect("a non-zero identity")
    }

    pub(crate) fn bytes(raw: u64) -> NonZeroU64 {
        NonZeroU64::new(raw).expect("a non-zero size")
    }

    pub(crate) fn bare_space(raw: u64, capacity: u64) -> MemorySpaceDescriptor {
        MemorySpaceDescriptor::new(space_id(raw), bytes(capacity))
    }

    fn assert_not_declared(result: &MemoryRefusal, space: u64, property: SpaceProperty) {
        assert_eq!(
            result,
            &MemoryRefusal::PropertyNotDeclared {
                space: space_id(space),
                property
            }
        );
    }

    #[test]
    fn space_property_requires_capability() {
        // Four properties, four separate reads, four separate refusals. The space is legal and
        // fully constructed: what it lacks is not a field but a declaration.
        let bare = bare_space(1, 4096);

        let bandwidth = bare.bandwidth().expect_err("nobody declared a bandwidth");
        assert_not_declared(&bandwidth, 1, SpaceProperty::Bandwidth);

        let coherence = bare.coherence().expect_err("nobody declared a coherence");
        assert_not_declared(&coherence, 1, SpaceProperty::Coherence);

        let kernel = bare
            .kernel_access()
            .expect_err("nobody declared kernel access");
        assert_not_declared(&kernel, 1, SpaceProperty::KernelAccess);

        let dma = bare
            .dma_registration()
            .expect_err("nobody declared dma registration");
        assert_not_declared(&dma, 1, SpaceProperty::DmaRegistration);

        // The other two behave the same way; they are read by the tier contract.
        assert_not_declared(
            &bare.durability().expect_err("no durability"),
            1,
            SpaceProperty::Durability,
        );
        assert_not_declared(
            &bare.latency().expect_err("no latency"),
            1,
            SpaceProperty::Latency,
        );

        // Declaring one grants exactly one.
        let with_coherence = bare_space(2, 4096).with_coherence(CoherenceKind::Hardware);
        assert_eq!(
            with_coherence.coherence().expect("declared"),
            CoherenceKind::Hardware
        );
        assert!(with_coherence.kernel_access().is_err());
        assert!(with_coherence.bandwidth().is_err());
        assert!(with_coherence.dma_registration().is_err());
    }

    #[test]
    fn a_declared_bandwidth_and_latency_are_read_back_exactly() {
        // The positive half of `space_property_requires_capability`. Both of these properties used
        // to have no producer anywhere in the crate, so `bandwidth()` and `latency()` could only
        // ever return `PropertyNotDeclared` and the two builders were unreachable code that still
        // compiled.
        let declared_bandwidth = SpaceBandwidth {
            bytes_per_second: bytes(1_600_000_000_000),
            provenance: BandwidthProvenance::Measured,
            bandwidth_domain: BandwidthDomainId::new(4).expect("non-zero"),
            contention_domain: ContentionDomainId::new(9).expect("non-zero"),
        };
        let declared_latency = SpaceLatency {
            access_nanoseconds: bytes(350),
            provenance: BandwidthProvenance::Nominal,
        };
        let space = bare_space(11, 1 << 30)
            .with_bandwidth(declared_bandwidth)
            .with_latency(declared_latency);

        assert_eq!(space.bandwidth().expect("declared"), declared_bandwidth);
        assert_eq!(space.latency().expect("declared"), declared_latency);
        assert!(space.declares(SpaceProperty::Bandwidth));
        assert!(space.declares(SpaceProperty::Latency));

        // And neither one grants anything else, including the other.
        let only_bandwidth = bare_space(12, 1 << 30).with_bandwidth(declared_bandwidth);
        assert_not_declared(
            &only_bandwidth.latency().expect_err("no latency"),
            12,
            SpaceProperty::Latency,
        );
        let only_latency = bare_space(13, 1 << 30).with_latency(declared_latency);
        assert_not_declared(
            &only_latency.bandwidth().expect_err("no bandwidth"),
            13,
            SpaceProperty::Bandwidth,
        );
    }

    #[test]
    fn the_declared_set_is_derived_from_the_values() {
        // There is one source of truth for what a space declares. A capability appears in the set
        // exactly when its value is present, so the set cannot claim a property whose value is
        // absent — the defect a stored second list would have made possible.
        let space = bare_space(3, 4096)
            .with_coherence(CoherenceKind::None)
            .with_durability(DurabilityClass::Volatile);
        let declared = space
            .declared_capabilities()
            .expect("every property name is canonical");
        assert_eq!(declared.len(), 2);
        for property in SpaceProperty::ALL {
            let capability = property.capability().expect("canonical");
            assert_eq!(
                declared.contains(&capability),
                space.declares(property),
                "{property} disagrees between the derived set and the value"
            );
        }
    }

    #[test]
    fn a_dma_registration_that_registers_nothing_is_not_a_declaration() {
        assert_eq!(
            DmaRegistration::new(Vec::new(), true),
            Err(MemoryRefusal::EmptyDeclaration {
                property: SpaceProperty::DmaRegistration
            })
        );
        let real = DmaRegistration::new(vec![ExternalMemoryKind::DmaBuf], true)
            .expect("one kind is a declaration");
        assert!(real.registers(ExternalMemoryKind::DmaBuf));
        assert!(!real.registers(ExternalMemoryKind::OpaqueFd));
    }

    #[test]
    fn a_space_is_registered_once_and_an_unknown_space_is_refused() {
        let mut registry = MemorySpaceRegistry::new();
        registry
            .register(bare_space(1, 4096).with_durability(DurabilityClass::SurvivesPowerLoss))
            .expect("first registration");
        // A second registration under the same identity would let a later, weaker declaration
        // replace one that tiers have already validated against.
        assert_eq!(
            registry.register(bare_space(1, 8192)),
            Err(MemoryRefusal::Duplicate {
                subject: Subject::Space(space_id(1))
            })
        );
        assert_eq!(
            registry.get(space_id(2)).expect_err("unregistered"),
            MemoryRefusal::Unknown {
                subject: Subject::Space(space_id(2))
            }
        );
        assert_eq!(
            registry
                .get(space_id(1))
                .expect("registered")
                .durability()
                .expect("declared"),
            DurabilityClass::SurvivesPowerLoss
        );
    }
}
