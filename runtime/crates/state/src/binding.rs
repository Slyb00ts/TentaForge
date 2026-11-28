// =============================================================================
// File: binding.rs
// Description: What an executable binds to: a stable logical identity, resolved per submit into a
//              version and a pin.
// Example: let submit = bound.resolve(&runtime, event)?;
// =============================================================================

//! The rule chapter 22 states and this card owes: a `BoundExecutable` binds a *stable logical
//! identity*, and publishing the next version does not require a rebind. Every submit resolves the
//! current version, checks the epoch, and pins the representation it resolved with a
//! [`crate::lease::StateReadLease`].
//!
//! [`BoundState`] is what that looks like when it is a type. It holds the handle — the identity —
//! and nothing that moves: no version, no representation, no generation. Those are what
//! [`BoundState::resolve`] produces, once per submit, and a caller that wanted to cache them would
//! have to keep them itself, which is the point at which it becomes their bug rather than the
//! runtime's.

use crate::error::{StateRefusal, StateResult};
use crate::handle::LogicalStateHandle;
use crate::identity::{ModelVersionId, SecurityScopeId, StateId, StateRange};
use crate::kind::StateKind;
use crate::lease::StateReadLease;
use crate::runtime::StateRuntime;
use crate::runtime::StateRuntimeOwner;
use std::fmt;
use std::sync::Arc;
use tenta_core_types::{BindingGeneration, ContentHash, RequestId};
use tenta_core_types::{StateVersion, TenantId, WriterEpoch};
use tenta_ir::StateKind as PlanStateKind;
use tenta_ir::StateSlot;
use tenta_memory::{EventId, RepresentationId};
use tenta_tensor::AccessMode;

/// What one submit resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedSubmit {
    version: StateVersion,
    lease: StateReadLease,
    writer_epoch: Option<WriterEpoch>,
}

impl ResolvedSubmit {
    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    #[must_use]
    pub const fn lease(&self) -> StateReadLease {
        self.lease
    }

    /// The writer epoch that was live at resolution, if the state had a writer.
    ///
    /// Carried so a submit can be attributed: a completion that arrives after a fence names the
    /// epoch it was resolved under, and the two can be compared instead of assumed equal.
    #[must_use]
    pub const fn writer_epoch(&self) -> Option<WriterEpoch> {
        self.writer_epoch
    }
}

/// An executable's binding to one logical state.
///
/// Note what is not in it. There is no version field, so nothing can go stale; there is no
/// representation field, so a relocation cannot invalidate it. What it carries is the identity, the
/// security envelope it may be resolved under, and which representation to resolve against — and
/// the last of those is an identity, not a generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundState {
    handle: LogicalStateHandle,
    tenant: TenantId,
    scope: SecurityScopeId,
    representation: RepresentationId,
}

impl BoundState {
    /// Binds an executable to a logical state, checking the envelope once at bind time.
    ///
    /// The check is repeated at every resolution as well. Once here is not enough — a binding
    /// outlives many submits and the envelope is checked against the caller of each — and once
    /// there is not enough either, because a binding that was never legal should not exist.
    pub fn bind(
        handle: LogicalStateHandle,
        tenant: TenantId,
        scope: SecurityScopeId,
        representation: RepresentationId,
    ) -> StateResult<Self> {
        handle.resolvable_by(tenant, scope)?;
        Ok(Self {
            handle,
            tenant,
            scope,
            representation,
        })
    }

    #[must_use]
    pub const fn handle(&self) -> &LogicalStateHandle {
        &self.handle
    }

    #[must_use]
    pub const fn representation(&self) -> RepresentationId {
        self.representation
    }

    /// Resolves this binding for one submit.
    ///
    /// Atomically, from the runtime's point of view: the published version and the representation's
    /// generation are read under one lock and the pin is taken there, so the generation this submit
    /// runs against cannot be released between the read and the pin.
    pub fn resolve(&self, runtime: &StateRuntime, until: EventId) -> StateResult<ResolvedSubmit> {
        let (version, lease) = runtime.resolve(
            &self.handle,
            self.tenant,
            self.scope,
            self.representation,
            until,
        )?;
        let writer_epoch = runtime.writer_epoch(self.handle.id())?;
        Ok(ResolvedSubmit {
            version,
            lease,
            writer_epoch,
        })
    }

    /// Refuses a resolution by somebody the binding was not made for.
    pub fn resolvable_by(&self, tenant: TenantId, scope: SecurityScopeId) -> StateResult<()> {
        if self.tenant != tenant || self.scope != scope {
            return Err(StateRefusal::CrossScopeResolution {
                expected: (self.tenant, self.scope),
                observed: (tenant, scope),
            });
        }
        Ok(())
    }
}

pub const MAX_BINDING_ASSOCIATIONS: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestSlotProjection {
    index: u32,
    id: u32,
}

impl RequestSlotProjection {
    #[must_use]
    pub const fn new(index: u32, id: u32) -> Self {
        Self { index, id }
    }

    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    #[must_use]
    pub const fn id(self) -> u32 {
        self.id
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateAssociationClaim {
    pub(crate) request_slot: RequestSlotProjection,
    pub(crate) state_slot: StateSlot,
    pub(crate) state: StateId,
    pub(crate) request: RequestId,
    pub(crate) tenant: TenantId,
    pub(crate) security_scope: SecurityScopeId,
    pub(crate) access: AccessMode,
    pub(crate) constraint_identity: ContentHash,
}

impl StateAssociationClaim {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        request_slot: RequestSlotProjection,
        state_slot: StateSlot,
        state: StateId,
        request: RequestId,
        tenant: TenantId,
        security_scope: SecurityScopeId,
        access: AccessMode,
        constraint_identity: ContentHash,
    ) -> Self {
        Self {
            request_slot,
            state_slot,
            state,
            request,
            tenant,
            security_scope,
            access,
            constraint_identity,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AssociationState {
    Reserved,
    Confirmed(BindingGeneration),
}

#[derive(Debug)]
pub(crate) struct AssociationRecord {
    pub(crate) state: StateId,
    pub(crate) kind: StateKind,
    pub(crate) tenant: TenantId,
    pub(crate) security_scope: SecurityScopeId,
    pub(crate) model: ModelVersionId,
    pub(crate) request: RequestId,
    pub(crate) logical_range: StateRange,
    pub(crate) version: StateVersion,
    pub(crate) constraint_slot: StateSlot,
    pub(crate) access: AccessMode,
    pub(crate) constraint_identity: ContentHash,
    pub(crate) claim: Option<StateAssociationClaim>,
    pub(crate) status: AssociationState,
}

#[derive(Debug, Default)]
pub(crate) struct StateAssociationRegistry {
    pub(crate) records: Vec<(u64, AssociationRecord)>,
    pub(crate) next_id: u64,
}

impl StateAssociationRegistry {
    pub(crate) fn new() -> Self {
        Self {
            records: Vec::new(),
            next_id: 1,
        }
    }

    pub(crate) fn reserve(&mut self, record: AssociationRecord) -> StateResult<u64> {
        if self.records.len() >= MAX_BINDING_ASSOCIATIONS {
            return Err(StateRefusal::AssociationLimitExceeded {
                limit: MAX_BINDING_ASSOCIATIONS,
            });
        }
        self.records
            .try_reserve(1)
            .map_err(|_| StateRefusal::AssociationAllocationFailed)?;
        let id = self.next_id;
        self.next_id = id
            .checked_add(1)
            .ok_or(StateRefusal::RangeOverflow { at: id })?;
        self.records.push((id, record));
        Ok(id)
    }

    pub(crate) fn get(&self, reservation: u64) -> Option<&AssociationRecord> {
        self.records
            .iter()
            .find(|(id, _)| *id == reservation)
            .map(|(_, record)| record)
    }

    pub(crate) fn get_mut(&mut self, reservation: u64) -> Option<&mut AssociationRecord> {
        self.records
            .iter_mut()
            .find(|(id, _)| *id == reservation)
            .map(|(_, record)| record)
    }

    pub(crate) fn remove(&mut self, reservation: u64) -> Option<AssociationRecord> {
        let position = self.records.iter().position(|(id, _)| *id == reservation)?;
        Some(self.records.swap_remove(position).1)
    }
}

pub struct StateAssociationReceipt {
    pub(crate) owner: Arc<StateRuntimeOwner>,
    pub(crate) reservation: u64,
}

impl Drop for StateAssociationReceipt {
    fn drop(&mut self) {
        let Ok(mut registry) = self.owner.associations.lock() else {
            return;
        };
        if registry
            .get(self.reservation)
            .is_some_and(|record| record.status == AssociationState::Reserved)
        {
            registry.remove(self.reservation);
        }
    }
}

impl fmt::Debug for StateAssociationReceipt {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StateAssociationReceipt")
            .field("reservation", &self.reservation)
            .finish()
    }
}

pub struct PreparedAssociationSet {
    pub(crate) owner: Option<Arc<StateRuntimeOwner>>,
    pub(crate) reservations: Vec<u64>,
    pub(crate) generation: BindingGeneration,
}

impl fmt::Debug for PreparedAssociationSet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedAssociationSet")
            .field("reservations", &self.reservations.len())
            .field("generation", &self.generation)
            .finish()
    }
}

impl Drop for PreparedAssociationSet {
    fn drop(&mut self) {
        let Some(owner) = &self.owner else {
            return;
        };
        let Ok(mut registry) = owner.associations.lock() else {
            return;
        };
        for reservation in &self.reservations {
            if registry
                .get(*reservation)
                .is_some_and(|record| record.status == AssociationState::Confirmed(self.generation))
            {
                registry.remove(*reservation);
            }
        }
    }
}

pub struct BindingAssociationHolder {
    pub(crate) owner: Option<Arc<StateRuntimeOwner>>,
    pub(crate) reservations: Vec<u64>,
    pub(crate) generation: Option<BindingGeneration>,
}

impl fmt::Debug for BindingAssociationHolder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BindingAssociationHolder")
            .field("reservations", &self.reservations.len())
            .field("generation", &self.generation)
            .finish()
    }
}

impl BindingAssociationHolder {
    #[must_use]
    pub fn empty() -> Arc<Self> {
        Arc::new(Self {
            owner: None,
            reservations: Vec::new(),
            generation: None,
        })
    }

    pub fn abandon(self: Arc<Self>) -> StateResult<()> {
        let mut holder = Arc::try_unwrap(self).map_err(|_| StateRefusal::AssociationOwnerShared)?;
        let Some(owner) = holder.owner.take() else {
            return Ok(());
        };
        let Ok(mut registry) = owner.associations.lock() else {
            return Err(StateRefusal::AssociationAllocationFailed);
        };
        let Some(generation) = holder.generation else {
            return Ok(());
        };
        for reservation in holder.reservations.drain(..) {
            if registry
                .get(reservation)
                .is_some_and(|record| record.status == AssociationState::Confirmed(generation))
            {
                registry.remove(reservation);
            }
        }
        Ok(())
    }

    pub fn verify_exact_coverage(
        &self,
        binding_generation: BindingGeneration,
        projections: &[StateAssociationClaim],
    ) -> StateResult<()> {
        if projections.len() != self.reservations.len() {
            return Err(StateRefusal::AssociationClaimMismatch);
        }
        let Some(owner) = &self.owner else {
            return if projections.is_empty() {
                Ok(())
            } else {
                Err(StateRefusal::AssociationClaimMismatch)
            };
        };
        let Some(expected_generation) = self.generation else {
            return Err(StateRefusal::AssociationClaimMismatch);
        };
        if expected_generation != binding_generation {
            return Err(StateRefusal::AssociationGenerationMismatch {
                expected: binding_generation,
                observed: expected_generation,
            });
        }
        let registry = owner
            .associations
            .lock()
            .map_err(|_| StateRefusal::AssociationAllocationFailed)?;
        for (reservation, claim) in self.reservations.iter().zip(projections) {
            let Some(record) = registry.get(*reservation) else {
                return Err(StateRefusal::AssociationUnknown {
                    reservation: *reservation,
                });
            };
            match record.status {
                AssociationState::Confirmed(observed) if observed == binding_generation => {}
                AssociationState::Confirmed(observed) => {
                    return Err(StateRefusal::AssociationGenerationMismatch {
                        expected: binding_generation,
                        observed,
                    });
                }
                AssociationState::Reserved => {
                    return Err(StateRefusal::AssociationNotReserved {
                        reservation: *reservation,
                    });
                }
            }
            if record.state != claim.state
                || record.request != claim.request
                || record.tenant != claim.tenant
                || record.security_scope != claim.security_scope
                || record.constraint_identity != claim.constraint_identity
                || record.claim.as_ref() != Some(claim)
            {
                return Err(StateRefusal::AssociationClaimMismatch);
            }
        }
        Ok(())
    }
}

impl Drop for BindingAssociationHolder {
    fn drop(&mut self) {
        let Some(owner) = &self.owner else {
            return;
        };
        let Ok(mut registry) = owner.associations.lock() else {
            return;
        };
        for reservation in &self.reservations {
            if registry.get(*reservation).is_some_and(|record| {
                self.generation.is_some_and(|generation| {
                    record.status == AssociationState::Confirmed(generation)
                })
            }) {
                registry.remove(*reservation);
            }
        }
    }
}

pub(crate) fn map_plan_state_kind(kind: PlanStateKind) -> StateResult<StateKind> {
    match kind {
        PlanStateKind::KvCache => Ok(StateKind::KvCache),
        PlanStateKind::Convolution => Ok(StateKind::ConvolutionState),
        PlanStateKind::Recurrent => Ok(StateKind::RecurrentState),
    }
}
