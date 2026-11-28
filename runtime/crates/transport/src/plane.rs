// =============================================================================
// File: plane.rs
// Description: The two planes, kept apart by types rather than by a paragraph. Control decides and
//              cannot carry bulk; data carries bulk and cannot decide.
// Example: let ticket = control.apply(decision)?; data.send(&ticket, payload)?;
// =============================================================================

use crate::error::{TransportError, TransportErrorKind, TransportResult};
use crate::frame::{MAX_CONTROL_PAYLOAD_BYTES, TransferIdentity};
use std::collections::BTreeMap;

/// A node of the cluster, as the transport sees it.
///
/// Deliberately not `NodeId`: `tenta_ir::frozen::NodeId` is a graph vertex and this is a machine.
/// Two different things do not share a name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TransportNodeId(u64);

impl TransportNodeId {
    /// Zero is the vacant slot, here as everywhere else in this tree.
    pub fn new(raw: u64) -> TransportResult<Self> {
        if raw == 0 {
            return Err(TransportError::new(TransportErrorKind::ZeroIdentityField {
                field: "node",
            }));
        }
        Ok(Self(raw))
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// A monotonic control-plane epoch. Every control decision is versioned by one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ControlEpoch(u64);

impl ControlEpoch {
    #[must_use]
    pub const fn initial() -> Self {
        Self(0)
    }

    #[must_use]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// The next epoch, refusing rather than wrapping. A wrapped epoch would republish a decision
    /// that has already been superseded, which is the one thing epochs exist to stop.
    pub fn successor(self) -> TransportResult<Self> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))
    }
}

/// The token an owner presents to prove it is the current one.
///
/// Chapter 30: leases do not assume synchronised wall clocks; correctness rests on fencing tokens
/// bound to an epoch. Expiry triggers *recovery*; the fencing token decides *writes*.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FencingToken {
    epoch: ControlEpoch,
    holder: TransportNodeId,
}

impl FencingToken {
    #[must_use]
    pub const fn new(epoch: ControlEpoch, holder: TransportNodeId) -> Self {
        Self { epoch, holder }
    }

    #[must_use]
    pub const fn epoch(self) -> ControlEpoch {
        self.epoch
    }

    #[must_use]
    pub const fn holder(self) -> TransportNodeId {
        self.holder
    }
}

/// Logical time. A counter the coordinator advances, not a clock anybody reads.
///
/// The whole crate takes deadlines in these units on purpose. There is no `SystemTime` anywhere in
/// this crate's lease logic, so no test and no deployment can accidentally depend on two machines'
/// clocks agreeing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct LogicalTime(u64);

impl LogicalTime {
    #[must_use]
    pub const fn origin() -> Self {
        Self(0)
    }

    #[must_use]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Advances by `ticks`, refusing rather than wrapping.
    pub fn advanced_by(self, ticks: u64) -> TransportResult<Self> {
        self.0
            .checked_add(ticks)
            .map(Self)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))
    }
}

/// A control-plane message body.
///
/// The only constructor checks the length against [`MAX_CONTROL_PAYLOAD_BYTES`], and there is no
/// `From<Vec<u8>>`, no public field and no `Deref`. That is the whole separation: a caller holding
/// a tensor cannot produce one of these, so it cannot put a tensor on the control plane. The
/// separation is not documented, it is unconstructable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControlPayload(Vec<u8>);

impl ControlPayload {
    /// Builds the body, refusing anything the control plane does not carry.
    pub fn new(bytes: Vec<u8>) -> TransportResult<Self> {
        let declared = bytes.len() as u64;
        if declared > MAX_CONTROL_PAYLOAD_BYTES {
            return Err(TransportError::new(
                TransportErrorKind::ControlPayloadTooLarge {
                    declared,
                    limit: MAX_CONTROL_PAYLOAD_BYTES,
                },
            ));
        }
        Ok(Self(bytes))
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// What the control plane decides. Routing, membership, leases, fencing — and nothing that moves
/// bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ControlDecision {
    /// This tenant's traffic for this context goes to this node, under this epoch.
    RouteAssignment {
        identity: TransferIdentity,
        target: TransportNodeId,
    },
    /// The named node is the writer for the epoch this decision carries.
    OwnerGrant { owner: TransportNodeId },
    /// Everything at or below `fenced_through` stops publishing.
    Fence { fenced_through: ControlEpoch },
    /// A node joined or left.
    ///
    /// Membership itself belongs to `TF-P02-026`; this gate takes the decision for exactly one
    /// effect — clearing the owner when the departing node was the owner, after which
    /// [`ControlGate::admit`] refuses with [`SuspensionReason::NoOwnerGranted`] rather than
    /// letting a second writer appear. Nothing else about membership is kept here.
    Membership { node: TransportNodeId, joined: bool },
}

/// One versioned control-plane decision, as the receiver sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControlMessage {
    pub epoch: ControlEpoch,
    pub decision: ControlDecision,
    /// Opaque body — bounded, by construction.
    pub payload: ControlPayload,
}

/// Permission to move bytes to one place, for one identity, for a bounded time.
///
/// **There is no public constructor.** A ticket exists only because [`ControlGate::apply`] minted
/// one from a control decision, so the data plane cannot invent a destination, cannot pick a node,
/// and cannot express a tenant routing rule — the only thing it can do with a target is present a
/// ticket somebody else decided on.
///
/// ```compile_fail
/// use tenta_transport::plane::{RouteTicket, TransportNodeId};
/// // The fields are private and there is no constructor: the data plane cannot route.
/// let _ = RouteTicket { target: TransportNodeId::new(1).unwrap() };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteTicket {
    target: TransportNodeId,
    identity: TransferIdentity,
    fencing: FencingToken,
    issued_at: LogicalTime,
    ttl: u64,
}

impl RouteTicket {
    #[must_use]
    pub const fn target(&self) -> TransportNodeId {
        self.target
    }

    #[must_use]
    pub const fn identity(&self) -> TransferIdentity {
        self.identity
    }

    #[must_use]
    pub const fn fencing(&self) -> FencingToken {
        self.fencing
    }

    /// Whether the cached routing state this ticket came from is still inside its bounded TTL.
    ///
    /// Chapter 28: the data plane works on cached routing state with a bounded time to live. An
    /// expired entry is not refreshed locally — it is a refusal that sends the caller back to the
    /// control plane.
    pub fn check_fresh(&self, now: LogicalTime) -> TransportResult<()> {
        let expires = self
            .issued_at
            .get()
            .checked_add(self.ttl)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
        if now.get() >= expires {
            return Err(TransportError::new(
                TransportErrorKind::RoutingCacheExpired {
                    issued_at: self.issued_at.get(),
                    ttl: self.ttl,
                    now: now.get(),
                },
            ));
        }
        Ok(())
    }
}

/// Whether the control plane is answering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlPlaneHealth {
    Reachable,
    /// Unreachable. In-flight transfers finish; new leases are not issued.
    Unreachable,
}

/// What may still be configured when the control plane is not answering.
///
/// Chapter 28 names three outcomes and this enum is exactly those three. Degradation is a declared
/// result the caller has to match on, never silence and never a default that keeps going.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DistributedAdmission {
    /// Routed, with the ticket that authorises the transfer.
    Admitted(RouteTicket),
    /// No new distributed work. Nothing is degraded to a guess.
    Suspended { reason: SuspensionReason },
    /// The work may proceed, but locally: no distributed transfer at all.
    DegradedToLocal { reason: SuspensionReason },
}

/// Why new distributed work is not being admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuspensionReason {
    ControlPlaneUnreachable,
    RoutingCacheExpired,
    NoRouteForIdentity,
    /// No owner has been granted for the current epoch. The fencing token on a ticket names the
    /// holder, and there is no holder to name — so nothing is minted, rather than the local node
    /// quietly naming itself.
    NoOwnerGranted,
}

/// What a node does with new work when the control plane is down. Configured, not inferred.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DegradationPolicy {
    /// Hold new distributed work until the control plane answers again.
    Suspend,
    /// Let new work run in the local, non-distributed mode.
    FallBackToLocal,
}

/// The receiver's view of the control plane: the highest epoch applied, the fence, and the routing
/// state the data plane is allowed to use.
#[derive(Debug)]
pub struct ControlGate {
    node: TransportNodeId,
    applied: ControlEpoch,
    fenced_through: Option<ControlEpoch>,
    owner: Option<TransportNodeId>,
    routes: BTreeMap<(u64, u64), (TransportNodeId, LogicalTime)>,
    ttl: u64,
    health: ControlPlaneHealth,
    degradation: DegradationPolicy,
}

impl ControlGate {
    /// Builds a gate. `ttl` is the bounded life of a cached routing entry, in logical ticks; zero
    /// is refused, because a cache entry that is never valid is not a cache and a caller asking for
    /// one has made a mistake worth reporting.
    pub fn new(
        node: TransportNodeId,
        ttl: u64,
        degradation: DegradationPolicy,
    ) -> TransportResult<Self> {
        if ttl == 0 {
            return Err(TransportError::new(
                TransportErrorKind::RoutingCacheExpired {
                    issued_at: 0,
                    ttl: 0,
                    now: 0,
                },
            ));
        }
        Ok(Self {
            node,
            applied: ControlEpoch::initial(),
            fenced_through: None,
            owner: None,
            routes: BTreeMap::new(),
            ttl,
            health: ControlPlaneHealth::Reachable,
            degradation,
        })
    }

    #[must_use]
    pub const fn applied_epoch(&self) -> ControlEpoch {
        self.applied
    }

    #[must_use]
    pub const fn owner(&self) -> Option<TransportNodeId> {
        self.owner
    }

    /// Which node this gate speaks for.
    #[must_use]
    pub const fn local_node(&self) -> TransportNodeId {
        self.node
    }

    /// Whether this node is the writer for the applied epoch.
    ///
    /// `None` — no owner granted yet — is **not** "yes"; it is "no". A node that assumed ownership
    /// because nobody had been named would be a second writer.
    #[must_use]
    pub const fn is_local_owner(&self) -> bool {
        match self.owner {
            Some(owner) => owner.get() == self.node.get(),
            None => false,
        }
    }

    /// The fencing token this node would present as the current owner, or a refusal when it is not
    /// the owner.
    pub fn local_fencing_token(&self) -> TransportResult<FencingToken> {
        if !self.is_local_owner() {
            return Err(TransportError::new(TransportErrorKind::FencedEpoch {
                fencing: self.applied.get(),
                current: self.applied.get(),
            }));
        }
        Ok(FencingToken::new(self.applied, self.node))
    }

    pub fn set_health(&mut self, health: ControlPlaneHealth) {
        self.health = health;
    }

    /// Applies a control decision, or refuses it.
    ///
    /// A decision whose epoch is not strictly newer than the applied one is refused — not applied
    /// "just in case", not merged, not taken as a no-op. This is the rule that stops a delayed
    /// message from a superseded coordinator undoing a newer one.
    pub fn apply(&mut self, message: &ControlMessage, now: LogicalTime) -> TransportResult<()> {
        if message.epoch <= self.applied {
            return Err(TransportError::new(TransportErrorKind::StaleEpoch {
                applied: self.applied.get(),
                offered: message.epoch.get(),
            }));
        }
        match &message.decision {
            ControlDecision::RouteAssignment { identity, target } => {
                self.routes.insert(
                    (identity.tenant.get(), identity.security_context.get()),
                    (*target, now),
                );
            }
            ControlDecision::OwnerGrant { owner } => self.owner = Some(*owner),
            ControlDecision::Fence { fenced_through } => {
                // Monotone, because the field's own documentation says "everything at or below
                // stops publishing" and un-saying that is not something a later decision may do.
                // `apply` guards the *message* epoch, not this number, so before 2026-08-24 a
                // `Fence { fenced_through: 1 }` at a newer epoch un-fenced everything a
                // `Fence { fenced_through: 10 }` had fenced.
                self.fenced_through = Some(match self.fenced_through {
                    Some(existing) if existing > *fenced_through => existing,
                    _ => *fenced_through,
                });
            }
            ControlDecision::Membership { node, joined } => {
                if !joined && Some(*node) == self.owner {
                    self.owner = None;
                }
            }
        }
        self.applied = message.epoch;
        Ok(())
    }

    /// Refuses a write from an epoch that has been fenced.
    ///
    /// Chapter 29 step 5: after `Fenced`, every write, commit and callback of that epoch is
    /// refused, whether or not the old owner knows.
    pub fn check_not_fenced(&self, token: FencingToken) -> TransportResult<()> {
        if let Some(fence) = self.fenced_through
            && token.epoch() <= fence
        {
            return Err(TransportError::new(TransportErrorKind::FencedEpoch {
                fencing: token.epoch().get(),
                current: fence.get(),
            }));
        }
        Ok(())
    }

    /// Decides whether new distributed work may start, and mints the ticket if it may.
    ///
    /// Every branch is a value the caller has to match on. There is no path through this function
    /// that returns a route the control plane did not decide.
    pub fn admit(
        &self,
        identity: TransferIdentity,
        now: LogicalTime,
    ) -> TransportResult<DistributedAdmission> {
        let key = (identity.tenant.get(), identity.security_context.get());
        let Some((target, issued_at)) = self.routes.get(&key).copied() else {
            return Ok(self.degrade(SuspensionReason::NoRouteForIdentity));
        };
        let expires = issued_at
            .get()
            .checked_add(self.ttl)
            .ok_or_else(|| TransportError::new(TransportErrorKind::HeaderArithmeticOverflow))?;
        if now.get() >= expires {
            return Ok(self.degrade(SuspensionReason::RoutingCacheExpired));
        }
        if self.health == ControlPlaneHealth::Unreachable {
            // The cached entry is still inside its TTL, and chapter 28 is explicit that a transfer
            // already under way finishes. What stops is *new* lease issuance, and that is what this
            // is: a new ticket.
            return Ok(self.degrade(SuspensionReason::ControlPlaneUnreachable));
        }
        let Some(owner) = self.owner else {
            return Ok(self.degrade(SuspensionReason::NoOwnerGranted));
        };
        Ok(DistributedAdmission::Admitted(RouteTicket {
            target,
            identity,
            fencing: FencingToken::new(self.applied, owner),
            issued_at,
            ttl: self.ttl,
        }))
    }

    const fn degrade(&self, reason: SuspensionReason) -> DistributedAdmission {
        match self.degradation {
            DegradationPolicy::Suspend => DistributedAdmission::Suspended { reason },
            DegradationPolicy::FallBackToLocal => DistributedAdmission::DegradedToLocal { reason },
        }
    }
}
