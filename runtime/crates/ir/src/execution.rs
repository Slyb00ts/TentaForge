// =============================================================================
// File: execution.rs
// Description: What a graph says about how it will be executed: sharding, collective membership,
//              the Mid IR's optimization decisions, the lossy-edge numeric contract, and the target
//              profile a module is verified against.
// Example: ShardingSpec::new(axis, shards)?; TargetProfile::new(backend, device, dialect, caps)
// =============================================================================

use crate::identity::{CommunicatorId, ParticipantId};
use crate::refusal::{Refusal, SpecificationDefect};
use std::collections::BTreeSet;
use tenta_core_types::{CapabilityId, CapabilitySet, ContentHash, DeviceId};
use tenta_quant::{BackendId, RegisteredSemanticId};

use crate::identity::TargetDialect;

/// How one value is split across devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShardingSpec {
    axis: usize,
    shards: u32,
}

impl ShardingSpec {
    /// Builds a sharding, refusing a zero shard count.
    ///
    /// Zero shards is not "unsharded"; it is a division by zero waiting for the first axis extent.
    pub fn new(axis: usize, shards: u32) -> Result<Self, Refusal> {
        if shards == 0 {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::ZeroShardCount,
            ));
        }
        Ok(Self { axis, shards })
    }

    #[must_use]
    pub const fn axis(&self) -> usize {
        self.axis
    }

    #[must_use]
    pub const fn shards(&self) -> u32 {
        self.shards
    }
}

/// The membership a collective executes against.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CommunicatorMembership {
    id: CommunicatorId,
    participants: BTreeSet<ParticipantId>,
}

impl CommunicatorMembership {
    /// Builds a membership, refusing an empty one.
    pub fn new(id: CommunicatorId, participants: BTreeSet<ParticipantId>) -> Result<Self, Refusal> {
        if participants.is_empty() {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::EmptyCommunicator,
            ));
        }
        Ok(Self { id, participants })
    }

    #[must_use]
    pub const fn id(&self) -> CommunicatorId {
        self.id
    }

    #[must_use]
    pub const fn participants(&self) -> &BTreeSet<ParticipantId> {
        &self.participants
    }
}

/// What one collective operation claims about itself.
///
/// The participants are repeated on the operation rather than only on the communicator on purpose:
/// a collective whose idea of the group differs from the communicator's is precisely the defect
/// that deadlocks a job, and it is only visible if both sides say what they think.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CollectiveParticipation {
    pub communicator: CommunicatorId,
    pub participants: BTreeSet<ParticipantId>,
}

/// Whether an operation may be fused with its neighbours.
///
/// Closed: a new boundary kind defaulting to "fusable" is a wrong answer, not a missing one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FusionBoundary {
    Fusable,
    Barrier,
}

/// Whether a value is kept or recomputed when it is needed again.
///
/// Closed: a new decision defaulting to legal is how a recompute rule stops being one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Materialization {
    Cache,
    Recompute,
}

/// Where the Mid IR would like this operation to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlacementHint {
    pub device: DeviceId,
}

/// The optimization decisions the Mid IR records.
///
/// Chapter 9.3 calls Mid IR the level at which layouts, sharding, placement hints, quantization
/// lowering, fusion boundaries and cache/recompute decisions become explicit. They are here because
/// chapter 9.5 makes effects the basis of whether those decisions are legal — and a decision the
/// verifier cannot read is a decision nothing can refuse.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MidDecisions {
    pub fusion: FusionBoundary,
    pub materialization: Materialization,
    pub placement: Option<PlacementHint>,
    /// The quantization the Mid level lowered this operation to, if it lowered one.
    pub quantization: Option<RegisteredSemanticId>,
}

/// The identity of an error contract pinned to a lossy edge.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ErrorContractRef(ContentHash);

/// The root of the numerical lineage a lossy edge continues.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NumericalLineageRoot(ContentHash);

macro_rules! content_ref {
    ($name:ident) => {
        impl $name {
            #[must_use]
            pub const fn new(hash: ContentHash) -> Self {
                Self(hash)
            }

            #[must_use]
            pub const fn hash(&self) -> &ContentHash {
                &self.0
            }
        }
    };
}

content_ref!(ErrorContractRef);
content_ref!(NumericalLineageRoot);

/// What a lossy edge carries.
///
/// Both fields are `Option` so that omitting them is expressible. Invariants 6 and 58 say a lossy
/// transformation needs a pinned error contract and creates a new lineage; a lossy edge that
/// declares neither is the case those invariants exist to refuse, and it has to be constructible in
/// order to be refused.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LossyEdge {
    pub error_contract: Option<ErrorContractRef>,
    pub lineage: Option<NumericalLineageRoot>,
}

/// Whether an edge preserves the value exactly.
///
/// Closed: a third kind of exactness defaulting to "not lossy" would skip invariants 6 and 58.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EdgeExactness {
    Exact,
    Lossy(LossyEdge),
}

/// The profile of the target a module is verified against.
///
/// A verification without one would be a verification against nothing: chapter 9.6 asks whether the
/// capabilities an operation requires are available, and "available" has no meaning without a
/// profile to ask.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetProfile {
    backend: BackendId,
    device: DeviceId,
    dialect: TargetDialect,
    capabilities: CapabilitySet,
}

impl TargetProfile {
    #[must_use]
    pub const fn new(
        backend: BackendId,
        device: DeviceId,
        dialect: TargetDialect,
        capabilities: CapabilitySet,
    ) -> Self {
        Self {
            backend,
            device,
            dialect,
            capabilities,
        }
    }

    #[must_use]
    pub const fn backend(&self) -> &BackendId {
        &self.backend
    }

    #[must_use]
    pub const fn device(&self) -> DeviceId {
        self.device
    }

    #[must_use]
    pub const fn dialect(&self) -> TargetDialect {
        self.dialect
    }

    /// Whether the profile declares a capability, answering with the reason when it does not.
    pub fn require(&self, capability: &CapabilityId) -> tenta_core_types::Supported<()> {
        self.capabilities.require(capability)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_shards_is_not_unsharded() {
        assert!(ShardingSpec::new(0, 0).is_err());
        assert!(ShardingSpec::new(0, 1).is_ok());
    }

    #[test]
    fn a_communicator_with_no_participants_is_not_a_communicator() {
        assert!(CommunicatorMembership::new(CommunicatorId::new(1), BTreeSet::new()).is_err());
    }
}
