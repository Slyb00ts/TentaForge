// =============================================================================
// File: identity.rs
// Description: The identities a handoff is written in, and the one epoch it is published under.
// Example: let epoch = HandoffEpoch::at(ControlEpoch::from_raw(7));
// =============================================================================

//! Four identities and one epoch. Everything else a handoff names — the request, the tenant, the
//! security context, the state, the node, the backend incarnation — already has exactly one
//! spelling somewhere else in the tree, and this module does not add a second.
//!
//! ## The handoff epoch is the control plane's epoch
//!
//! Chapter 29 names a `HandoffEpoch`; chapter 28 says every control-plane decision is versioned by
//! one epoch and that receivers refuse a decision carrying an older one. Those are the same counter
//! seen from two places, and `tenta-collectives` already made the same call for the membership
//! epoch. So [`HandoffEpoch`] **wraps** [`ControlEpoch`] rather than counting on its own: the
//! wrapper says which decision the number names, and [`HandoffEpoch::control_epoch`] hands back the
//! very value [`tenta_transport::plane::ControlGate`] fences on. There is no second counter to keep
//! in step, and the fencing check is `TF-P02-025`'s, unchanged.

use crate::error::{HandoffError, HandoffErrorKind, HandoffResult};
use std::fmt;
use std::num::NonZeroU64;
use tenta_transport::plane::{ControlEpoch, FencingToken, TransportNodeId};

/// Declares an identity that refuses zero, because zero is the vacant slot everywhere in this tree.
macro_rules! handoff_id {
    ($(#[$meta:meta])* $name:ident, $label:literal) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(NonZeroU64);

        impl $name {
            /// Takes an identity, refusing zero.
            pub fn new(raw: u64) -> HandoffResult<Self> {
                NonZeroU64::new(raw).map(Self).ok_or_else(|| {
                    HandoffError::new(HandoffErrorKind::ZeroIdentity { subject: $label })
                })
            }

            #[must_use]
            pub const fn get(self) -> u64 {
                self.0.get()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{} {}", $label, self.0.get())
            }
        }
    };
}

handoff_id! {
    /// One import transaction on the target. The idempotency key of that transaction too: a retry
    /// under the same identity with the same body is the same import.
    HandoffImportCommitId, "handoff import commit"
}

handoff_id! {
    /// One durability proof. It is an identity rather than the proof itself in the owner record so
    /// that the reference graph stays acyclic — the record names the body hash and this, separately.
    HandoffDurabilityProofId, "handoff durability proof"
}

handoff_id! {
    /// One durable store a proof was taken against.
    DurableStoreId, "durable store"
}

handoff_id! {
    /// One durability domain. Two stores in one domain fail together; a proof says which domain it
    /// is a proof in.
    DurabilityDomainId, "durability domain"
}

/// The epoch one handoff is published under.
///
/// A newtype over [`ControlEpoch`] and not a counter of its own. See the module documentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HandoffEpoch(ControlEpoch);

impl HandoffEpoch {
    /// The handoff epoch a control decision at this epoch names.
    #[must_use]
    pub const fn at(epoch: ControlEpoch) -> Self {
        Self(epoch)
    }

    /// The control epoch this handoff is published under — the value the gate fences on.
    #[must_use]
    pub const fn control_epoch(self) -> ControlEpoch {
        self.0
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }

    /// The next epoch. Overflow is a refusal rather than a wrap, because a wrapped epoch would let
    /// a fenced writer look fresh.
    pub fn successor(self) -> HandoffResult<Self> {
        Ok(Self(self.0.successor()?))
    }

    /// The token a node would present under this epoch.
    ///
    /// Built here so that everything in this crate fences on one construction, and checked by
    /// [`tenta_transport::plane::ControlGate::check_not_fenced`] — `TF-P02-025` owns that decision
    /// and this crate does not re-derive it.
    #[must_use]
    pub const fn fencing_token(self, holder: TransportNodeId) -> FencingToken {
        FencingToken::new(self.0, holder)
    }
}

impl fmt::Display for HandoffEpoch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "handoff epoch {}", self.0.get())
    }
}
