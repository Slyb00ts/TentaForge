// =============================================================================
// File: snapshot.rs
// Description: Everything about a plan that is true of one request and not of the plan: the space,
//              the tier, the address, the exact relocatable layout and the generations.
// Example: snapshot.identity()?
// =============================================================================

//! Chapter 10 draws a line through the middle of what a running plan knows. On one side is the
//! semantic fingerprint, which two requests share whenever they are running the same thing. On the
//! other is this: where the bytes are right now.
//!
//! Nothing in this file may appear in [`crate::fingerprint`], and a test reads the source of that
//! module and fails if any of these type names does.

use crate::canonical::{CanonicalWriter, schema};
use crate::constraint::{StateEncodingProfileRef, layout_tag, phase_tag};
use crate::error::{EncodableSubject, PlanRefusal, PlanResult};
use std::collections::BTreeMap;
use tenta_core_types::{ContentHash, MemorySpaceId};
use tenta_device::state::{StateEncodingPhase, StateTierKind};
use tenta_ir::StateSlot;
use tenta_memory::{
    LogicalStateBlockId, PhysicalLayout, ReplicaSetGeneration, RepresentationGeneration,
};

/// A device-visible address.
///
/// It is here, in the per-request snapshot, and nowhere else. Invariant 5 says a physical location
/// is not the semantics of a tensor or a state; this type exists so that "not in the fingerprint"
/// is a statement about a named thing rather than about a `u64` somebody could call anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceAddress(u64);

impl DeviceAddress {
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Where one state slot's bytes are, in this request, at this moment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateResidency {
    slot: StateSlot,
    memory_space: MemorySpaceId,
    tier: StateTierKind,
    address: DeviceAddress,
    layout: PhysicalLayout,
    phase: StateEncodingPhase,
    profile: StateEncodingProfileRef,
    representation_generation: RepresentationGeneration,
    block_replica_generations: BTreeMap<LogicalStateBlockId, ReplicaSetGeneration>,
}

impl StateResidency {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        slot: StateSlot,
        memory_space: MemorySpaceId,
        tier: StateTierKind,
        address: DeviceAddress,
        layout: PhysicalLayout,
        phase: StateEncodingPhase,
        profile: StateEncodingProfileRef,
        representation_generation: RepresentationGeneration,
        block_replica_generations: BTreeMap<LogicalStateBlockId, ReplicaSetGeneration>,
    ) -> Self {
        Self {
            slot,
            memory_space,
            tier,
            address,
            layout,
            phase,
            profile,
            representation_generation,
            block_replica_generations,
        }
    }

    #[must_use]
    pub const fn slot(&self) -> StateSlot {
        self.slot
    }

    #[must_use]
    pub const fn memory_space(&self) -> MemorySpaceId {
        self.memory_space
    }

    #[must_use]
    pub const fn tier(&self) -> StateTierKind {
        self.tier
    }

    #[must_use]
    pub const fn address(&self) -> DeviceAddress {
        self.address
    }

    #[must_use]
    pub const fn layout(&self) -> &PhysicalLayout {
        &self.layout
    }

    #[must_use]
    pub const fn phase(&self) -> StateEncodingPhase {
        self.phase
    }

    #[must_use]
    pub const fn profile(&self) -> &StateEncodingProfileRef {
        &self.profile
    }

    /// The top-level representation generation, which a submit compares and a plan does not.
    #[must_use]
    pub const fn representation_generation(&self) -> RepresentationGeneration {
        self.representation_generation
    }

    /// The replica-set generation of every block, per block. Invariant 81: one entry per block and
    /// a root over them, never a single generation standing for the whole representation.
    #[must_use]
    pub const fn block_replica_generations(
        &self,
    ) -> &BTreeMap<LogicalStateBlockId, ReplicaSetGeneration> {
        &self.block_replica_generations
    }

    /// A residency identical to this one but in another space — the relocation a resolver performs
    /// per submit, expressed so a test can perform it too.
    #[must_use]
    pub fn relocated_to_space(&self, memory_space: MemorySpaceId) -> Self {
        let mut moved = self.clone();
        moved.memory_space = memory_space;
        moved
    }

    #[must_use]
    pub fn relocated_to_tier(&self, tier: StateTierKind) -> Self {
        let mut moved = self.clone();
        moved.tier = tier;
        moved
    }

    #[must_use]
    pub fn relocated_to_address(&self, address: DeviceAddress) -> Self {
        let mut moved = self.clone();
        moved.address = address;
        moved
    }

    #[must_use]
    pub fn relaid_out(&self, layout: PhysicalLayout) -> Self {
        let mut moved = self.clone();
        moved.layout = layout;
        moved
    }

    fn encode(&self, writer: &mut CanonicalWriter) -> PlanResult<()> {
        writer.u32(self.slot.get());
        writer.u64(self.memory_space.get());
        writer.tag(match self.tier {
            StateTierKind::DeviceLocal => 1,
            StateTierKind::HostPinned => 2,
            StateTierKind::HostPageable => 3,
            StateTierKind::LocalPersistent => 4,
            StateTierKind::RemoteMemory => 5,
            StateTierKind::RemotePersistent => 6,
            _ => {
                return Err(PlanRefusal::UnencodableVariant {
                    subject: EncodableSubject::StateTierKind,
                });
            }
        });
        writer.u64(self.address.get());
        writer.tag(layout_tag(self.layout.class)?);
        writer.u32(self.layout.alignment.0);
        writer.u64(self.layout.byte_length);
        writer.tag(phase_tag(self.phase)?);
        self.profile.encode(writer)?;
        writer.u64(self.representation_generation.get());
        writer.count(self.block_replica_generations.len());
        for (block, generation) in &self.block_replica_generations {
            writer.u64(block.get()).u64(generation.get());
        }
        Ok(())
    }
}

/// The per-request half of a plan.
///
/// It holds the residencies and the exact requirements a submit compares against. Both are here
/// rather than in the plan because both change without the plan changing, and a plan that carried
/// them would be republished on every writeback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionSnapshot {
    residencies: BTreeMap<StateSlot, StateResidency>,
    requirements: BTreeMap<StateSlot, crate::constraint::ExactStateRequirement>,
}

impl ExecutionSnapshot {
    #[must_use]
    pub const fn new(
        residencies: BTreeMap<StateSlot, StateResidency>,
        requirements: BTreeMap<StateSlot, crate::constraint::ExactStateRequirement>,
    ) -> Self {
        Self {
            residencies,
            requirements,
        }
    }

    #[must_use]
    pub const fn residencies(&self) -> &BTreeMap<StateSlot, StateResidency> {
        &self.residencies
    }

    /// The exact requirements this submit carries, which invariant 77 says are made here and not
    /// in the plan.
    #[must_use]
    pub const fn requirements(
        &self,
    ) -> &BTreeMap<StateSlot, crate::constraint::ExactStateRequirement> {
        &self.requirements
    }

    /// The snapshot with one slot's residency replaced.
    #[must_use]
    pub fn with_residency(&self, residency: StateResidency) -> Self {
        let mut next = self.clone();
        next.residencies.insert(residency.slot(), residency);
        next
    }

    /// The single hash a precondition compares. It is *not* a plan identity: two snapshots of one
    /// plan differ here and agree in the fingerprint, which is the whole point of the split.
    pub fn identity(&self) -> PlanResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.count(self.residencies.len());
        for residency in self.residencies.values() {
            residency.encode(&mut writer)?;
        }
        writer.count(self.requirements.len());
        for requirement in self.requirements.values() {
            requirement.encode(&mut writer)?;
        }
        Ok(writer.hash(schema("plan-execution-snapshot", 1)?))
    }
}

/// The atomic precondition that goes with a snapshot.
///
/// Chapter 10 puts the placement details — the memory space, the tier, the address, the exact
/// relocatable layout, the top-level representation generation and the per-block replica
/// generations — in the request execution snapshot **and in an atomic precondition**.
/// [`ExecutionSnapshot`] is the first half: the value. This is the second: the comparison.
///
/// It is taken when a submit is prepared and checked when the submit is admitted. A residency that
/// moved in between — a writeback, an eviction, a tier relocation — loses the check rather than
/// letting the submit run against bytes that are no longer where it was told they were. It is not a
/// plan identity: two preconditions of one plan differ, and the plan's semantic fingerprint does
/// not, which is the whole point of the split.
///
/// The comparison is over the snapshot's whole identity rather than over a list of fields, because
/// a precondition that only compares what somebody remembered to list is the pair of places this
/// tree has already paid for five times.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPrecondition {
    expected: ContentHash,
}

impl ExecutionPrecondition {
    /// The precondition a snapshot establishes.
    ///
    /// There is no constructor taking a hash: a precondition that could be built from a digest
    /// somebody passed in would be a precondition nobody took from a snapshot.
    pub fn of(snapshot: &ExecutionSnapshot) -> PlanResult<Self> {
        Ok(Self {
            expected: snapshot.identity()?,
        })
    }

    /// The identity this precondition was taken from.
    #[must_use]
    pub const fn expected(&self) -> &ContentHash {
        &self.expected
    }

    /// Checks a snapshot against this precondition.
    ///
    /// The comparison goes through [`ContentHash::try_equals`], so two identities taken in
    /// different domains are a refusal rather than "a different snapshot".
    pub fn check(&self, snapshot: &ExecutionSnapshot) -> PlanResult<()> {
        let observed = snapshot.identity()?;
        if self.expected.try_equals(&observed)? {
            Ok(())
        } else {
            Err(PlanRefusal::SnapshotPreconditionFailed {
                expected: Box::new(self.expected.clone()),
                observed: Box::new(observed),
            })
        }
    }
}
