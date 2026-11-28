// =============================================================================
// File: lease.rs
// Description: The two leases a ticket carries: the resource lease of chapter 15 and the state
//              read lease that keeps a resolved representation pinned to completion.
// Example: ledger.invalidate(representation)  // Err(RepresentationPinned { .. })
// =============================================================================

use crate::error::{ExecutorRefusal, ExecutorResult};
use crate::identity::{StateReadLeaseId, SubmissionIntentId};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tenta_core_types::StateVersion;
use tenta_memory::{EventId, RepresentationGeneration, RepresentationId, ResourceId};
use tenta_tensor::AccessMode;

/// One claim on a resource, valid until a named event.
///
/// The fields are private and there is no public constructor. A lease is something the executor
/// took from the memory runtime's ledger; a value a caller assembled would be a claim that a
/// resource is protected, which is exactly the claim invariant 13 exists to stop anyone making.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceLease {
    resource: ResourceId,
    access: AccessMode,
    valid_until: EventId,
}

impl ResourceLease {
    pub(crate) const fn hold(
        resource: ResourceId,
        access: AccessMode,
        valid_until: EventId,
    ) -> Self {
        Self {
            resource,
            access,
            valid_until,
        }
    }

    #[must_use]
    pub const fn resource(&self) -> ResourceId {
        self.resource
    }

    #[must_use]
    pub const fn access(&self) -> AccessMode {
        self.access
    }

    /// The event whose completion ends this lease.
    #[must_use]
    pub const fn valid_until(&self) -> EventId {
        self.valid_until
    }
}

/// One pin on a representation resolved for a submit.
///
/// It names the exact generation and state version it was resolved against, so a publication that
/// moved either of them is a different representation and not this one under a new number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateReadLease {
    id: StateReadLeaseId,
    representation: RepresentationId,
    generation: RepresentationGeneration,
    version: StateVersion,
    intent: SubmissionIntentId,
    pinned_until: EventId,
}

impl StateReadLease {
    #[must_use]
    pub const fn id(&self) -> StateReadLeaseId {
        self.id
    }

    #[must_use]
    pub const fn representation(&self) -> RepresentationId {
        self.representation
    }

    #[must_use]
    pub const fn generation(&self) -> RepresentationGeneration {
        self.generation
    }

    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    #[must_use]
    pub const fn intent(&self) -> SubmissionIntentId {
        self.intent
    }

    /// The completion this pin lasts at least until.
    #[must_use]
    pub const fn pinned_until(&self) -> EventId {
        self.pinned_until
    }
}

impl fmt::Display for StateReadLease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} pinning {} at generation {} until {}",
            self.id, self.representation, self.generation, self.pinned_until
        )
    }
}

/// What the executor knows about which representations are pinned.
///
/// It is the authority the invalidation path asks, rather than a flag an invalidating caller
/// supplies. A caller is never the party that knows whether somebody else's submit still needs the
/// bytes.
#[derive(Debug, Default)]
pub(crate) struct StateReadLedger {
    next: u64,
    leases: BTreeMap<StateReadLeaseId, StateReadLease>,
    by_representation: BTreeMap<RepresentationId, BTreeSet<StateReadLeaseId>>,
    invalidated: BTreeSet<RepresentationId>,
}

impl StateReadLedger {
    pub(crate) fn pin(
        &mut self,
        representation: RepresentationId,
        generation: RepresentationGeneration,
        version: StateVersion,
        intent: SubmissionIntentId,
        pinned_until: EventId,
    ) -> ExecutorResult<StateReadLease> {
        if self.invalidated.contains(&representation) {
            return Err(ExecutorRefusal::RepresentationUnknown { representation });
        }
        let next = self
            .next
            .checked_add(1)
            .ok_or(ExecutorRefusal::RecoverySequenceExhausted { at: self.next })?;
        let id = StateReadLeaseId::new(next)?;
        let lease = StateReadLease {
            id,
            representation,
            generation,
            version,
            intent,
            pinned_until,
        };
        self.leases.insert(id, lease);
        self.by_representation
            .entry(representation)
            .or_default()
            .insert(id);
        self.next = next;
        Ok(lease)
    }

    /// Releases one pin, refusing one nobody took.
    pub(crate) fn unpin(&mut self, id: StateReadLeaseId) -> ExecutorResult<()> {
        let lease = self
            .leases
            .remove(&id)
            .ok_or(ExecutorRefusal::StateReadLeaseUnknown { lease: id })?;
        if let Some(set) = self.by_representation.get_mut(&lease.representation) {
            set.remove(&id);
            if set.is_empty() {
                self.by_representation.remove(&lease.representation);
            }
        }
        Ok(())
    }

    /// Invalidates a representation, refusing while any pin is alive and naming the pin.
    pub(crate) fn invalidate(&mut self, representation: RepresentationId) -> ExecutorResult<()> {
        if let Some(set) = self.by_representation.get(&representation)
            && let Some(lease) = set.iter().next()
        {
            return Err(ExecutorRefusal::RepresentationPinned {
                representation,
                lease: *lease,
            });
        }
        if !self.invalidated.insert(representation) {
            return Err(ExecutorRefusal::RepresentationUnknown { representation });
        }
        Ok(())
    }
}
