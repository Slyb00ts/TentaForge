// =============================================================================
// File: rank.rs
// Description: Who is in the group and what each one is called. Rank is a position in an ordered
//              member list, and a position nobody declared is a refusal rather than zero.
// Example: let members = MemberSet::new(&[endpoint(1), endpoint(2)], &limits)?;
// =============================================================================

use crate::error::{CollectiveError, CollectiveErrorKind, CollectiveResult};
use crate::limits::CollectiveLimits;
use std::collections::BTreeSet;
use tenta_transport::TransportNodeId;
use tenta_transport::frame::TransferIdentity;

/// One member's position in the communicator's ordered member list.
///
/// **Deliberately without a `Default`.** Rank zero is the root of a great many collectives, so a
/// derived `Default` would make "nobody said" and "the root" the same value, and a caller that
/// forgot to set it would broadcast from the wrong place and get an answer rather than a refusal.
/// Where a rank may be absent the type is `Option<RankId>` and the absence is refused by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RankId(u32);

impl RankId {
    /// A rank. Zero is legal here — unlike a node identity, a rank *is* an index — which is
    /// exactly why the type carries no `Default`.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// One member of a communicator, as the collectives layer names it.
///
/// Chapter 28.2 spells this `Endpoint`. It is `CollectiveEndpoint` here because `Endpoint` is the
/// kind of word a serving layer will want for an HTTP route, and this tree has already paid for
/// one name meaning several things. The deviation is recorded in this card's evidence rather than
/// hidden.
///
/// No `Ord` and no `Hash`: `TransferIdentity` has neither, and deriving them here would mean
/// writing a second ordering of a tenant and a security context that nothing else in the tree
/// agrees with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollectiveEndpoint {
    node: TransportNodeId,
    identity: TransferIdentity,
}

impl CollectiveEndpoint {
    #[must_use]
    pub const fn new(node: TransportNodeId, identity: TransferIdentity) -> Self {
        Self { node, identity }
    }

    #[must_use]
    pub const fn node(&self) -> TransportNodeId {
        self.node
    }

    #[must_use]
    pub const fn identity(&self) -> TransferIdentity {
        self.identity
    }
}

/// The ordered members of one communicator.
///
/// The order **is** the rank assignment, and it is also the first key of every canonical reduction
/// order, so it is stored as given rather than sorted: a caller that wants ranks in node order
/// sorts before calling, and a caller that wants a topology-aware order gets to keep it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemberSet {
    members: Vec<CollectiveEndpoint>,
    /// The one tenant and security context this group carries. Every operation is checked against
    /// it, so a collective cannot quietly mix two contexts into one reduction.
    identity: TransferIdentity,
}

impl MemberSet {
    /// Builds the member set, refusing an empty group, a repeat, a group past the declared bound,
    /// and a group whose members do not all carry one identity.
    pub fn new(
        members: &[CollectiveEndpoint],
        limits: &CollectiveLimits,
    ) -> CollectiveResult<Self> {
        let Some(first) = members.first() else {
            return Err(CollectiveError::new(CollectiveErrorKind::EmptyMemberSet));
        };
        let count = members.len() as u64;
        if count > limits.max_members() {
            return Err(CollectiveError::new(
                CollectiveErrorKind::MemberSetTooLarge {
                    members: count,
                    limit: limits.max_members(),
                },
            ));
        }
        let identity = first.identity();
        let mut seen = BTreeSet::new();
        for member in members {
            if !seen.insert(member.node()) {
                return Err(CollectiveError::new(CollectiveErrorKind::DuplicateMember {
                    node: member.node().get(),
                }));
            }
            if member.identity().tenant != identity.tenant {
                return Err(CollectiveError::new(CollectiveErrorKind::TenantMismatch));
            }
            if member.identity().security_context != identity.security_context {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::SecurityContextMismatch,
                ));
            }
        }
        Ok(Self {
            members: members.to_vec(),
            identity,
        })
    }

    #[must_use]
    pub fn len(&self) -> u32 {
        // The constructor refused anything past `max_members`, whose ceiling is a `u32`.
        self.members.len() as u32
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        // Always false: the constructor refuses an empty group. Kept because a `len` without an
        // `is_empty` is a clippy lint, and answering it honestly is cheaper than allowing it.
        self.members.is_empty()
    }

    #[must_use]
    pub const fn identity(&self) -> TransferIdentity {
        self.identity
    }

    #[must_use]
    pub fn endpoints(&self) -> &[CollectiveEndpoint] {
        &self.members
    }

    /// Every rank of this group, in order. The one place a rank range is produced.
    pub fn ranks(&self) -> impl Iterator<Item = RankId> + use<> {
        (0..self.len()).map(RankId::new)
    }

    /// The endpoint at a rank, refusing a rank this group does not have.
    pub fn endpoint_at(&self, rank: RankId) -> CollectiveResult<CollectiveEndpoint> {
        self.members.get(rank.as_usize()).copied().ok_or_else(|| {
            CollectiveError::new(CollectiveErrorKind::RankOutOfRange {
                rank: rank.get(),
                members: self.len(),
            })
        })
    }

    /// The rank of a node, refusing a node that is not a member.
    pub fn rank_of(&self, node: TransportNodeId) -> CollectiveResult<RankId> {
        self.members
            .iter()
            .position(|member| member.node() == node)
            .map(|index| RankId::new(index as u32))
            .ok_or_else(|| {
                CollectiveError::new(CollectiveErrorKind::UnknownMember { node: node.get() })
            })
    }

    /// Refuses a rank outside the group. The one bounds check every caller goes through.
    pub fn check_rank(&self, rank: RankId) -> CollectiveResult<()> {
        if rank.get() >= self.len() {
            return Err(CollectiveError::new(CollectiveErrorKind::RankOutOfRange {
                rank: rank.get(),
                members: self.len(),
            }));
        }
        Ok(())
    }
}
