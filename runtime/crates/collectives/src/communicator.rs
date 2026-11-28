// =============================================================================
// File: communicator.rs
// Description: The communicator: who the group is, which epoch it is, and the structural binding
//              a schedule has to match. Lifecycle here, fencing borrowed from the transport.
// Example: let comm = Communicator::new(id, members, topology, epoch)?;
// =============================================================================

use crate::canonical::{MEMBERSHIP_SCHEMA, domain};
use crate::error::{CollectiveError, CollectiveErrorKind, CollectiveResult};
use crate::rank::{MemberSet, RankId};
use crate::topology::Topology;
use tenta_core_types::ContentHash;
use tenta_ir::identity::CommunicatorId;
use tenta_security::CanonicalWriter;
use tenta_transport::frame::TransferIdentity;
use tenta_transport::plane::{ControlEpoch, ControlGate, FencingToken, TransportNodeId};

/// Where a communicator is in its life.
///
/// Two states, and the second is terminal. Chapter 28.2 separates communicator lifecycle from the
/// point-to-point transport, and the card is explicit that a membership change **invalidates** a
/// communicator rather than repairing it in flight — so there is no `Repairing`, no `Degraded` and
/// no way back from `Invalidated`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommunicatorState {
    Active,
    /// Superseded by the membership change published at this epoch.
    Invalidated {
        superseded_by: ControlEpoch,
    },
}

/// The pair a schedule has to match to be executed against this communicator.
///
/// Carried on both sides and **compared**, never remembered. The card names this tree's five
/// punishments for remembering such a pair; the whole content of this type is that a schedule
/// built for one membership and one topology cannot be run against another without the comparison
/// noticing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommunicatorBinding {
    communicator: CommunicatorId,
    membership_hash: ContentHash,
    topology_hash: ContentHash,
    epoch: ControlEpoch,
}

impl CommunicatorBinding {
    #[must_use]
    pub const fn communicator(&self) -> CommunicatorId {
        self.communicator
    }

    #[must_use]
    pub const fn membership_hash(&self) -> &ContentHash {
        &self.membership_hash
    }

    #[must_use]
    pub const fn topology_hash(&self) -> &ContentHash {
        &self.topology_hash
    }

    #[must_use]
    pub const fn epoch(&self) -> ControlEpoch {
        self.epoch
    }

    /// Refuses a binding that is not this one, naming which half differed.
    ///
    /// The comparison goes through [`ContentHash::try_equals`], so two hashes taken in different
    /// domains report a mismatch of domains rather than answering `false` and letting a caller act
    /// on it.
    pub fn check_matches(&self, other: &Self) -> CollectiveResult<()> {
        if self.communicator != other.communicator {
            return Err(CollectiveError::new(
                CollectiveErrorKind::CommunicatorMismatch {
                    expected: self.communicator.get(),
                    found: other.communicator.get(),
                },
            ));
        }
        let membership = self
            .membership_hash
            .try_equals(&other.membership_hash)
            .map_err(|_| CollectiveError::new(CollectiveErrorKind::MembershipHashMismatch))?;
        if !membership {
            return Err(CollectiveError::new(
                CollectiveErrorKind::MembershipHashMismatch,
            ));
        }
        let topology = self
            .topology_hash
            .try_equals(&other.topology_hash)
            .map_err(|_| CollectiveError::new(CollectiveErrorKind::TopologyHashMismatch))?;
        if !topology {
            return Err(CollectiveError::new(
                CollectiveErrorKind::TopologyHashMismatch,
            ));
        }
        if self.epoch != other.epoch {
            return Err(CollectiveError::new(
                CollectiveErrorKind::StaleMembershipEpoch {
                    current: self.epoch.get(),
                    offered: other.epoch.get(),
                },
            ));
        }
        Ok(())
    }
}

/// One communicator: the membership a collective executes against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Communicator {
    id: CommunicatorId,
    members: MemberSet,
    topology: Topology,
    epoch: ControlEpoch,
    state: CommunicatorState,
    binding: CommunicatorBinding,
}

impl Communicator {
    /// Builds an active communicator at a membership epoch.
    ///
    /// The epoch is [`ControlEpoch`] — the transport's, not a second spelling of one. Membership is
    /// published as a control decision (`ControlDecision::Membership`), so a membership epoch and a
    /// control epoch are the same counter seen from two layers, and giving this crate its own would
    /// have created exactly the pair of numbers that must agree and are changed one at a time.
    pub fn new(
        id: CommunicatorId,
        members: MemberSet,
        topology: Topology,
        epoch: ControlEpoch,
    ) -> CollectiveResult<Self> {
        if topology.members() != members.len() {
            return Err(CollectiveError::new(
                CollectiveErrorKind::TopologyExtentMismatch {
                    product: u64::from(topology.members()),
                    members: u64::from(members.len()),
                },
            ));
        }
        let membership_hash = membership_hash(id, &members, epoch)?;
        let topology_hash = topology.content_hash()?;
        let binding = CommunicatorBinding {
            communicator: id,
            membership_hash,
            topology_hash,
            epoch,
        };
        Ok(Self {
            id,
            members,
            topology,
            epoch,
            state: CommunicatorState::Active,
            binding,
        })
    }

    #[must_use]
    pub const fn id(&self) -> CommunicatorId {
        self.id
    }

    #[must_use]
    pub const fn members(&self) -> &MemberSet {
        &self.members
    }

    #[must_use]
    pub const fn topology(&self) -> &Topology {
        &self.topology
    }

    #[must_use]
    pub const fn epoch(&self) -> ControlEpoch {
        self.epoch
    }

    #[must_use]
    pub const fn state(&self) -> CommunicatorState {
        self.state
    }

    #[must_use]
    pub const fn binding(&self) -> &CommunicatorBinding {
        &self.binding
    }

    #[must_use]
    pub const fn identity(&self) -> TransferIdentity {
        self.members.identity()
    }

    /// Marks this communicator superseded by a membership change.
    ///
    /// It does not take a new member set: a changed membership is a **new** communicator, and this
    /// call is the old one's death certificate. Chapter 30's monotonic epoch is enforced here —
    /// superseding at an epoch that is not strictly newer is refused, so a delayed message from a
    /// superseded coordinator cannot retire a communicator the current one just published.
    pub fn invalidate(&mut self, superseded_by: ControlEpoch) -> CollectiveResult<()> {
        if superseded_by <= self.epoch {
            return Err(CollectiveError::new(
                CollectiveErrorKind::StaleMembershipEpoch {
                    current: self.epoch.get(),
                    offered: superseded_by.get(),
                },
            ));
        }
        self.state = CommunicatorState::Invalidated { superseded_by };
        Ok(())
    }

    /// Refuses an operation against a communicator that a membership change has retired.
    pub fn check_active(&self) -> CollectiveResult<()> {
        match self.state {
            CommunicatorState::Active => Ok(()),
            CommunicatorState::Invalidated { superseded_by } => Err(CollectiveError::new(
                CollectiveErrorKind::CommunicatorInvalidated {
                    superseded_by: superseded_by.get(),
                },
            )),
        }
    }

    /// Refuses an operation built for an epoch that is not this communicator's.
    ///
    /// Both directions are refused. An older epoch is the stale writer chapter 30 fences; a newer
    /// one is a caller holding a membership this node has not applied, and accepting it would let
    /// the group reduce over two different member lists.
    pub fn check_epoch(&self, offered: ControlEpoch) -> CollectiveResult<()> {
        if offered != self.epoch {
            return Err(CollectiveError::new(
                CollectiveErrorKind::StaleMembershipEpoch {
                    current: self.epoch.get(),
                    offered: offered.get(),
                },
            ));
        }
        Ok(())
    }

    /// Refuses a collective whose epoch the control plane has fenced.
    ///
    /// **The fencing rule is not re-derived here.** The token is built from this communicator's
    /// epoch and the gate's own node, and the decision is
    /// [`ControlGate::check_not_fenced`]'s — `TF-P02-025` owns it, and a second implementation of
    /// "is this epoch fenced" is exactly the pair of places this tree has been punished for.
    pub fn check_not_fenced(&self, gate: &ControlGate) -> CollectiveResult<()> {
        gate.check_not_fenced(FencingToken::new(self.epoch, gate.local_node()))?;
        Ok(())
    }

    /// The rank of a node in this group.
    pub fn rank_of(&self, node: TransportNodeId) -> CollectiveResult<RankId> {
        self.members.rank_of(node)
    }

    /// Refuses an identity that is not this group's, naming which half differed.
    pub fn check_identity(&self, identity: TransferIdentity) -> CollectiveResult<()> {
        let ours = self.identity();
        if identity.tenant != ours.tenant {
            return Err(CollectiveError::new(CollectiveErrorKind::TenantMismatch));
        }
        if identity.security_context != ours.security_context {
            return Err(CollectiveError::new(
                CollectiveErrorKind::SecurityContextMismatch,
            ));
        }
        Ok(())
    }
}

/// The canonical hash of a membership: the communicator, the epoch, and every member in rank order.
///
/// Rank order is part of the body, not an accident of iteration: two groups with the same nodes in
/// a different order reduce in a different order and must not share a hash.
fn membership_hash(
    id: CommunicatorId,
    members: &MemberSet,
    epoch: ControlEpoch,
) -> CollectiveResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text("membership");
    writer.u32(id.get());
    writer.u64(epoch.get());
    writer.u64(members.identity().tenant.get());
    writer.u64(members.identity().security_context.get());
    writer.list(members.endpoints().len());
    for endpoint in members.endpoints() {
        writer.u64(endpoint.node().get());
    }
    writer
        .hash(domain(MEMBERSHIP_SCHEMA)?)
        .map_err(|_| CollectiveError::new(CollectiveErrorKind::CanonicalDomain))
}
