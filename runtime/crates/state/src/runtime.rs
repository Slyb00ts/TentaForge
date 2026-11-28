// =============================================================================
// File: runtime.rs
// Description: The global State Runtime. It is the only thing that creates, forks, versions,
//              publishes and releases logical state.
// Example: let handle = runtime.create(spec)?;
// =============================================================================

//! Every rule of chapter 17.2 that is about *who* is enforced here, and most of them by the shape
//! of the code rather than by a check:
//!
//! - a [`crate::handle::LogicalStateHandle`] is built by a `pub(crate)` constructor that only this
//!   module calls;
//! - a version becomes published only through [`StateRuntime::publish`], which is the only caller
//!   of [`crate::publisher::VersionPublisher::compare_and_publish`] in the crate;
//! - `append` requires all three of an expected version, a live single-writer lease and a matching
//!   epoch, and refuses each of them by name — and the epoch is compared once more inside
//!   [`StateRuntime::publish`], under the lock a fence takes, because the check at the top of
//!   `append` happens before the backend runs and a fence can land while it does. The backend's
//!   write is staged until that second comparison has been made and the swap has won, so a writer
//!   that loses its epoch mid-append leaves nothing behind — neither a published version nor a
//!   representation that has moved past the one the runtime holds;
//! - a fork requires a committed version at a safe point, and freezes the prefix before a child
//!   exists.
//!
//! The runtime holds its own state behind a lock and is used through an `Arc`, because publication
//! is a compare-and-swap and a compare-and-swap that is not shared is not one.

use crate::backend::{
    RepresentationUpdateTicket, StateAppend, StateBackendCapabilities, StateBindingRequest,
    StateImport, StateRepresentationBackend, StateRepresentationHandle, StateRepresentationSpec,
};
use crate::binding::{
    AssociationRecord, AssociationState, BindingAssociationHolder, MAX_BINDING_ASSOCIATIONS,
    PreparedAssociationSet, StateAssociationClaim, StateAssociationReceipt,
    StateAssociationRegistry, map_plan_state_kind,
};
use crate::canonical::CanonicalWriter;
use crate::encoding::instance::{StateEncodingInstance, StateEncodingInstanceId};
use crate::encoding::map::ResolvedStateEncodingMap;
use crate::encoding::transition::{
    NumericalRepresentationTransition, NumericalRepresentationTransitionId, TransitionActivation,
};
use crate::error::{BackendOperation, StateRefusal, StateResult};
use crate::handle::LogicalStateHandle;
use crate::identity::{ModelVersionId, SafePointId, SecurityScopeId, StateId, StateRange};
use crate::kind::{StateKind, StateSemanticRegistry};
use crate::lease::{StateLeaseLedger, StateReadLease, StateWriterLease};
use crate::publisher::{NumericalStamp, PublicationRecord, VersionPublisher};
use crate::representation::{
    PhysicalBlockRef, RegistryClaim, RepresentationDescription, RepresentationRegistry,
    StateRepresentation,
};
use crate::window::{LayerWindowPolicies, WindowShift};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};
use tenta_core_types::{ContentHash, RequestId, StateVersion, TenantId, WriterEpoch};
use tenta_memory::{EventId, RepresentationGeneration, RepresentationId};

/// What a state is created as.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateCreation {
    pub tenant: TenantId,
    pub security_scope: SecurityScopeId,
    pub model: ModelVersionId,
    pub request: RequestId,
    pub kind: StateKind,
    pub window: LayerWindowPolicies,
}

/// One logical state, as the runtime knows it.
#[derive(Clone, Debug)]
struct StateRecord {
    handle: LogicalStateHandle,
    window: LayerWindowPolicies,
    shift: WindowShift,
    /// Everything below this position is frozen by a fork and may not be written.
    frozen_prefix_end: u64,
    /// The safe points this state has committed, in order.
    safe_points: BTreeMap<u64, StateVersion>,
}

/// A transition that has been prepared and is not visible to anything.
///
/// It holds the generation it was prepared against, which is what makes activation a
/// compare-and-swap rather than a hope: a preparation computed against generation three cannot be
/// activated onto generation four, because the numbers it produced describe the older one.
#[derive(Clone, Debug)]
struct PreparedTransition {
    transition: NumericalRepresentationTransition,
    expected_generation: u64,
}

#[derive(Debug)]
struct RuntimeInner {
    states: BTreeMap<u64, StateRecord>,
    prepared: BTreeMap<u64, PreparedTransition>,
    representations: RepresentationRegistry,
    leases: StateLeaseLedger,
    semantics: StateSemanticRegistry,
    next_state: u64,
    next_safe_point: u64,
    next_epoch: WriterEpoch,
}

pub(crate) struct StateRuntimeOwner {
    inner: Mutex<RuntimeInner>,
    publisher: Arc<dyn VersionPublisher>,
    pub(crate) associations: Mutex<StateAssociationRegistry>,
}

/// The global State Runtime.
pub struct StateRuntime {
    owner: Arc<StateRuntimeOwner>,
}

impl std::fmt::Debug for StateRuntime {
    /// The publisher is a trait object and this crate does not require it to be `Debug`: a store
    /// that is a socket or a WAL — which is what `TF-P02-016` will bring — has nothing useful to
    /// print, and requiring it would be requiring it of every future implementation.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.owner.inner.lock() {
            Ok(inner) => formatter
                .debug_struct("StateRuntime")
                .field("states", &inner.states.len())
                .field("representations", &inner.representations.len())
                .field("live_reads", &inner.leases.live_reads())
                .finish(),
            Err(_) => formatter.write_str("StateRuntime(poisoned)"),
        }
    }
}

impl StateRuntime {
    /// Builds a runtime over a publisher.
    #[must_use]
    pub fn new(publisher: Arc<dyn VersionPublisher>) -> Self {
        Self {
            owner: Arc::new(StateRuntimeOwner {
                inner: Mutex::new(RuntimeInner {
                    states: BTreeMap::new(),
                    prepared: BTreeMap::new(),
                    representations: RepresentationRegistry::new(),
                    leases: StateLeaseLedger::new(),
                    semantics: StateSemanticRegistry::new(),
                    next_state: 1,
                    next_safe_point: 1,
                    next_epoch: WriterEpoch::initial(),
                }),
                publisher,
                associations: Mutex::new(StateAssociationRegistry::new()),
            }),
        }
    }

    /// Registers what a `Custom` kind means.
    pub fn register_semantic(&self, semantic: crate::kind::RegisteredSemantic) -> StateResult<()> {
        self.lock()?.semantics.register(semantic)
    }

    pub fn prepare_binding_association(
        &self,
        handle: &LogicalStateHandle,
        requirement: &tenta_plan::StateRepresentationConstraint,
    ) -> StateResult<StateAssociationReceipt> {
        let handle_owner = handle
            .owner
            .upgrade()
            .ok_or(StateRefusal::AssociationOwnerGone)?;
        if !Arc::ptr_eq(&handle_owner, &self.owner) {
            return Err(StateRefusal::AssociationOwnerMismatch);
        }
        let constraint_identity = requirement
            .canonical_identity()
            .map_err(|_| StateRefusal::AssociationPlanIdentityFailed)?;
        let inner = self.lock()?;
        let Some(state) = inner.states.get(&handle.id().get()) else {
            return Err(StateRefusal::UnknownState { id: handle.id() });
        };
        if state.handle != *handle {
            return Err(StateRefusal::AssociationClaimMismatch);
        }
        let kind = map_plan_state_kind(requirement.state_kind())?;
        if kind != handle.kind() {
            return Err(StateRefusal::AssociationClaimMismatch);
        }
        let mut registry = self
            .owner
            .associations
            .lock()
            .map_err(|_| StateRefusal::AssociationAllocationFailed)?;
        let reservation = registry.reserve(AssociationRecord {
            state: handle.id(),
            kind,
            tenant: handle.tenant(),
            security_scope: handle.security_scope(),
            model: handle.model(),
            request: handle.request(),
            logical_range: handle.logical_range(),
            version: handle.version(),
            constraint_slot: requirement.slot(),
            access: requirement.access(),
            constraint_identity,
            claim: None,
            status: AssociationState::Reserved,
        })?;
        Ok(StateAssociationReceipt {
            owner: Arc::clone(&self.owner),
            reservation,
        })
    }

    pub fn confirm_binding_associations(
        &self,
        receipts: Vec<StateAssociationReceipt>,
        claims: &[StateAssociationClaim],
        binding_generation: tenta_core_types::BindingGeneration,
    ) -> StateResult<PreparedAssociationSet> {
        if receipts.len() != claims.len() {
            return Err(StateRefusal::AssociationClaimMismatch);
        }
        if receipts.len() > MAX_BINDING_ASSOCIATIONS {
            return Err(StateRefusal::AssociationLimitExceeded {
                limit: MAX_BINDING_ASSOCIATIONS,
            });
        }
        let mut reservations = Vec::new();
        reservations
            .try_reserve(receipts.len())
            .map_err(|_| StateRefusal::AssociationAllocationFailed)?;
        let inner = self.lock()?;
        let mut registry = self
            .owner
            .associations
            .lock()
            .map_err(|_| StateRefusal::AssociationAllocationFailed)?;
        for (receipt, claim) in receipts.iter().zip(claims) {
            if !Arc::ptr_eq(&receipt.owner, &self.owner) {
                return Err(StateRefusal::AssociationOwnerMismatch);
            }
            if reservations.contains(&receipt.reservation) {
                return Err(StateRefusal::AssociationClaimMismatch);
            }
            let Some(record) = registry.get(receipt.reservation) else {
                return Err(StateRefusal::AssociationUnknown {
                    reservation: receipt.reservation,
                });
            };
            if let AssociationState::Confirmed(_) = record.status {
                return Err(StateRefusal::AssociationAlreadyConfirmed {
                    reservation: receipt.reservation,
                });
            }
            if record.state != claim.state
                || record.request != claim.request
                || record.tenant != claim.tenant
                || record.security_scope != claim.security_scope
                || record.constraint_slot != claim.state_slot
                || record.access != claim.access
                || record.constraint_identity != claim.constraint_identity
            {
                return Err(StateRefusal::AssociationClaimMismatch);
            }
            let Some(live) = inner.states.get(&record.state.get()) else {
                return Err(StateRefusal::UnknownState { id: record.state });
            };
            let Some(live_owner) = live.handle.owner.upgrade() else {
                return Err(StateRefusal::AssociationOwnerGone);
            };
            if !Arc::ptr_eq(&live_owner, &self.owner)
                || live.handle.id() != record.state
                || live.handle.tenant() != record.tenant
                || live.handle.security_scope() != record.security_scope
                || live.handle.model() != record.model
                || live.handle.request() != record.request
                || live.handle.kind() != record.kind
                || live.handle.logical_range() != record.logical_range
                || live.handle.version() != record.version
            {
                return Err(StateRefusal::AssociationClaimMismatch);
            }
            reservations.push(receipt.reservation);
        }
        for (reservation, claim) in reservations.iter().zip(claims) {
            let Some(record) = registry.get_mut(*reservation) else {
                return Err(StateRefusal::AssociationUnknown {
                    reservation: *reservation,
                });
            };
            record.status = AssociationState::Confirmed(binding_generation);
            record.claim = Some(claim.clone());
        }
        Ok(PreparedAssociationSet {
            owner: Some(Arc::clone(&self.owner)),
            reservations,
            generation: binding_generation,
        })
    }

    pub fn association_holder(
        &self,
        prepared: PreparedAssociationSet,
    ) -> StateResult<Arc<BindingAssociationHolder>> {
        let mut prepared = prepared;
        let Some(owner) = prepared.owner.as_ref() else {
            return Err(StateRefusal::AssociationOwnerGone);
        };
        if !Arc::ptr_eq(owner, &self.owner) {
            return Err(StateRefusal::AssociationOwnerMismatch);
        }
        let owner = prepared
            .owner
            .take()
            .ok_or(StateRefusal::AssociationOwnerGone)?;
        Ok(Arc::new(BindingAssociationHolder {
            owner: Some(owner),
            reservations: std::mem::take(&mut prepared.reservations),
            generation: Some(prepared.generation),
        }))
    }

    /// Creates a logical state and publishes its genesis version.
    ///
    /// The kind is resolved *before* anything is allocated: an unregistered `Custom` identity is a
    /// state nobody can say the shape of, and finding that out after materialising blocks is
    /// finding it out too late.
    pub fn create(&self, creation: StateCreation) -> StateResult<LogicalStateHandle> {
        let mut inner = self.lock()?;
        let kind = inner.semantics.resolve(creation.kind)?;
        let raw = inner.next_state;
        inner.next_state = inner
            .next_state
            .checked_add(1)
            .ok_or(StateRefusal::RangeOverflow { at: raw })?;
        let id = StateId::new(raw)?;
        let range = StateRange::empty_at(0);
        let version = StateVersion::initial();
        let handle = LogicalStateHandle::new(
            Arc::downgrade(&self.owner),
            id,
            creation.tenant,
            creation.security_scope,
            creation.model,
            creation.request,
            kind,
            range,
            version,
        );
        let record = StateRecord {
            handle: handle.clone(),
            window: creation.window,
            shift: WindowShift::none(),
            frozen_prefix_end: 0,
            safe_points: BTreeMap::new(),
        };
        let genesis = PublicationRecord::exact(
            version,
            range,
            empty_content()?,
            WindowShift::none(),
            WriterEpoch::initial(),
        )?;
        self.owner.publisher.create(id, genesis)?;
        inner.states.insert(id.get(), record);
        Ok(handle)
    }

    /// The published version of a state.
    pub fn published(&self, state: StateId) -> StateResult<StateVersion> {
        Ok(self.owner.publisher.published(state)?.version())
    }

    /// The published record of a state, whole.
    pub fn published_record(&self, state: StateId) -> StateResult<PublicationRecord> {
        self.owner.publisher.published(state)
    }

    /// Opens the single writer of a state and issues its epoch.
    pub fn open_writer(&self, state: StateId) -> StateResult<StateWriterLease> {
        let mut inner = self.lock()?;
        inner.require_state(state)?;
        let epoch = inner.next_epoch;
        inner.next_epoch = inner.next_epoch.successor()?;
        inner.leases.take_writer(state, epoch)
    }

    /// Fences the current writer and returns the epoch that replaces it.
    ///
    /// This is the first step of a migration and of any ownership change. After it the previous
    /// writer's lease still exists as a value — a fence is something done *to* a writer — and no
    /// longer passes the check `append` makes.
    ///
    /// It takes the handle and the caller's envelope rather than a bare `StateId`, because
    /// `StateId::new` will build one from any `u64`: a fence keyed on a number alone is a way for
    /// one tenant to lock another tenant's writer out of its own state. Invariant 18 is checked
    /// here the same way `resolve` checks it.
    pub fn fence_writer(
        &self,
        handle: &LogicalStateHandle,
        tenant: TenantId,
        scope: SecurityScopeId,
    ) -> StateResult<WriterEpoch> {
        handle.resolvable_by(tenant, scope)?;
        let state = handle.id();
        let mut inner = self.lock()?;
        inner.require_state(state)?;
        let next = inner.next_epoch;
        inner.next_epoch = inner.next_epoch.successor()?;
        inner.leases.fence_writer(state, next)?;
        Ok(next)
    }

    /// Takes the single-writer lease for an epoch a fence has already installed.
    ///
    /// [`Self::fence_writer`] removes an owner; this is how the next one arrives. Without it a
    /// fence was a one-way door: the ledger held the new epoch, [`Self::open_writer`] refused
    /// because the slot was occupied, and no [`StateWriterLease`] carrying the live epoch could
    /// ever be issued again — so the state could never be appended to after any ownership change,
    /// migration included.
    ///
    /// The epoch has to be the live one, and it may be claimed once: a second claim is
    /// [`StateRefusal::WriterAlreadyLeased`], which is the same single-writer rule
    /// [`Self::open_writer`] enforces on a state that has never been fenced.
    pub fn claim_writer(
        &self,
        handle: &LogicalStateHandle,
        tenant: TenantId,
        scope: SecurityScopeId,
        epoch: WriterEpoch,
    ) -> StateResult<StateWriterLease> {
        handle.resolvable_by(tenant, scope)?;
        let state = handle.id();
        let mut inner = self.lock()?;
        inner.require_state(state)?;
        inner.leases.claim_writer(state, epoch)
    }

    /// Gives up the writer lease of a state.
    ///
    /// A fence replaces a writer; this is how the writer itself lets go. Without it the only way
    /// out of a writer lease is for someone else to fence it, which makes an orderly hand-back
    /// indistinguishable from an ownership change.
    pub fn release_writer(
        &self,
        handle: &LogicalStateHandle,
        tenant: TenantId,
        scope: SecurityScopeId,
        writer: &StateWriterLease,
    ) -> StateResult<()> {
        handle.resolvable_by(tenant, scope)?;
        if writer.state() != handle.id() {
            return Err(StateRefusal::WriterLeaseNotActive);
        }
        self.lock()?.leases.release_writer(writer)
    }

    /// Registers a representation the backend materialised.
    pub fn register_representation(&self, handle: &StateRepresentationHandle) -> StateResult<()> {
        let mut inner = self.lock()?;
        inner.representations.register(StateRepresentation::new(
            handle.id(),
            handle.description().clone(),
            handle.generation(),
            handle.blocks().to_vec(),
        ))
    }

    /// Materialises a representation through a backend and registers it.
    ///
    /// The capability is checked before the call: an operation the backend did not declare is a
    /// refusal here, not something discovered from what the backend answers.
    ///
    /// **The registration is decided before the backend allocates.** It used to be decided after:
    /// the backend materialised blocks, the answer was registered, and
    /// [`StateRefusal::DuplicateRepresentation`] or
    /// [`StateRefusal::RepresentationDigestCollision`] propagated out with nothing freeing what had
    /// just been built. That is the same class of defect as the single-phase append — a mutation
    /// made before the confirmation that allows it — and it is closed the same way, by removing the
    /// window rather than compensating for it: the description a registration is filed and refused
    /// under comes from the spec and the logical handle, so the registry can decide the whole thing
    /// before a single block exists. [`crate::representation::RepresentationRegistry::claim_registration`]
    /// is that decision.
    ///
    /// What is left after it is a backend that answers with a description other than the one it was
    /// asked for. Those blocks are freed by
    /// [`StateRepresentationBackend::discard_representation`], which cannot refuse.
    pub fn materialize(
        &self,
        backend: &dyn StateRepresentationBackend,
        handle: &LogicalStateHandle,
        spec: &StateRepresentationSpec,
    ) -> StateResult<StateRepresentationHandle> {
        backend
            .capabilities()
            .require(BackendOperation::Materialize)?;
        let description = spec.description(handle, handle.version());
        let claim = self
            .lock()?
            .representations
            .claim_registration(&description)?;
        let representation = match backend.materialize(handle, spec) {
            Ok(representation) => representation,
            Err(refusal) => {
                self.finish_claim(|registry| registry.abandon(claim));
                return Err(refusal);
            }
        };
        self.adopt_materialised(
            backend,
            claim,
            &description,
            representation,
            BackendOperation::Materialize,
        )
    }

    /// Files what a materialisation or an import handed back, or gives the claim and the blocks up.
    ///
    /// One place, because both call sites have the same two answers to give and a discard a caller
    /// has to remember is a discard a caller eventually forgets — the rule `append` already
    /// follows for its staging.
    fn adopt_materialised(
        &self,
        backend: &dyn StateRepresentationBackend,
        claim: RegistryClaim,
        expected: &RepresentationDescription,
        representation: StateRepresentationHandle,
        operation: BackendOperation,
    ) -> StateResult<StateRepresentationHandle> {
        // The description was claimed, so this compares the backend's whole answer against it and
        // not just the logical identity: a backend that files under another description would be
        // filed under the claimed key, where a lookup for it could never find it.
        if representation.description() != expected {
            self.finish_claim(|registry| registry.abandon(claim));
            backend.discard_representation(representation);
            return Err(StateRefusal::BackendAnswerMismatch { operation });
        }
        let entry = StateRepresentation::new(
            representation.id(),
            representation.description().clone(),
            representation.generation(),
            representation.blocks().to_vec(),
        );
        self.finish_claim(|registry| registry.fulfil_registration(claim, entry));
        Ok(representation)
    }

    /// Binds a representation to a request, keeping the security envelope and the access contract.
    ///
    /// Chapter 8: `InUse` must match the kernel's direct access profile or be explicitly transcoded
    /// before the bind, and chapter 17.3 says the planner picks only a reachable path to the
    /// kernel's `StateKernelAccessProfile`. Both are refusals here rather than something a kernel
    /// discovers: an `AtRest` representation used to bind exactly as an `InUse` one did, which is
    /// the implicit transcode the chapter forbids.
    ///
    /// A request that names no access profile still cannot bind anything but `InUse`. That is the
    /// weaker half of the same rule and it is the one that holds when the caller has not said which
    /// kernel is about to read.
    pub fn bind(
        &self,
        backend: &dyn StateRepresentationBackend,
        handle: &LogicalStateHandle,
        representation: &StateRepresentationHandle,
        request: &StateBindingRequest,
    ) -> StateResult<crate::backend::StateBinding> {
        backend.capabilities().require(BackendOperation::Bind)?;
        handle.resolvable_by(request.tenant(), request.scope())?;
        let description = representation.description();
        match request.access() {
            Some(access) => {
                if description.encoding_phase() != access.phase {
                    return Err(StateRefusal::AccessPhaseMismatch {
                        representation: format!("{:?}", description.encoding_phase()),
                        required: format!("{:?}", access.phase),
                    });
                }
                if description.layout().class() != access.layout {
                    return Err(StateRefusal::AccessLayoutMismatch {
                        representation: format!("{:?}", description.layout().class()),
                        required: format!("{:?}", access.layout),
                    });
                }
            }
            None => {
                if description.encoding_phase() != tenta_device::state::StateEncodingPhase::InUse {
                    return Err(StateRefusal::AccessPhaseMismatch {
                        representation: format!("{:?}", description.encoding_phase()),
                        required: format!("{:?}", tenta_device::state::StateEncodingPhase::InUse),
                    });
                }
            }
        }
        backend.bind(representation, request)
    }

    /// Appends to a state and publishes the next version.
    ///
    /// All three conditions of chapter 17.2 step four are checked here, each with its own refusal:
    /// the expected version, the live writer lease, and the epoch. The third is the one that is
    /// easy to leave out and the one that matters after a fence, because a fenced writer's expected
    /// version is still correct — it is the writer that is stale, not the number it holds.
    ///
    /// **The backend's write is staged, and every way out of this function that is not a published
    /// version drops the staging.** That is not tidiness. Until round 5 the backend was asked to
    /// append — really append — before the epoch was compared for the second time, and the refusal
    /// that comparison produces propagated with nothing undone: the representation ended one append
    /// past the version the runtime held, the next legal append of the *new* owner started where
    /// the runtime did not expect it, and [`StateRefusal::OutsideRange`] refused it and every one
    /// after it. A fence, whose whole purpose is to hand the state to somebody else, left a state
    /// nobody could write to. Staging removes the window rather than compensating for it: there is
    /// no undo, because there was no write.
    #[allow(clippy::too_many_arguments)]
    pub fn append(
        &self,
        backend: &dyn StateRepresentationBackend,
        handle: &LogicalStateHandle,
        representation: &StateRepresentationHandle,
        expected_version: StateVersion,
        writer: &StateWriterLease,
        append: StateAppend,
    ) -> StateResult<(LogicalStateHandle, RepresentationUpdateTicket)> {
        backend.capabilities().require(BackendOperation::Append)?;
        {
            let inner = self.lock()?;
            inner.require_state(handle.id())?;
            inner.leases.writer_is_active(writer)?;
        }
        if writer.state() != handle.id() {
            return Err(StateRefusal::WriterLeaseNotActive);
        }
        let published = self.owner.publisher.published(handle.id())?;
        if published.version() != expected_version {
            return Err(StateRefusal::StaleVersion {
                expected: expected_version,
                published: published.version(),
            });
        }

        // The bytes move here, outside every lock, and the state does not change yet.
        let ticket = backend.stage_append(representation, expected_version, writer, append)?;
        match self.adopt_staged_append(
            backend,
            handle,
            representation,
            expected_version,
            writer,
            &published,
            &ticket,
        ) {
            Ok(handle) => Ok((handle, ticket)),
            Err(refusal) => {
                // One discard site for every refusal after the staging, because a discard a caller
                // has to remember is a discard a caller eventually forgets.
                backend.discard_append(representation, &ticket);
                Err(refusal)
            }
        }
    }

    /// Checks a staged append against the state and, if it holds, publishes it and adopts it.
    ///
    /// Split out of [`Self::append`] so that the single caller can drop the staging on *every*
    /// refusal this function produces. Nothing here mutates the representation: the one thing that
    /// does is [`StateRepresentationBackend::commit_append`], and it runs inside
    /// [`Self::publish_with_commit`], in the critical section that has already confirmed the writer
    /// epoch and won the swap.
    #[allow(clippy::too_many_arguments)]
    fn adopt_staged_append(
        &self,
        backend: &dyn StateRepresentationBackend,
        handle: &LogicalStateHandle,
        representation: &StateRepresentationHandle,
        expected_version: StateVersion,
        writer: &StateWriterLease,
        published: &PublicationRecord,
        ticket: &RepresentationUpdateTicket,
    ) -> StateResult<LogicalStateHandle> {
        if ticket.representation() != representation.id() {
            return Err(StateRefusal::BackendAnswerMismatch {
                operation: BackendOperation::Append,
            });
        }

        let (range, shift, frozen_end) = {
            let inner = self.lock()?;
            let record = inner.record(handle.id())?;
            (
                record.handle.logical_range(),
                record.shift,
                record.frozen_prefix_end,
            )
        };
        // A write inside a frozen prefix is refused before it can be published. The prefix was
        // frozen by a fork, and a fork that could be written under would make the child's view of
        // its parent's prefix change after the fact.
        if ticket.appended().start() < frozen_end {
            return Err(StateRefusal::FrozenPrefix {
                at: ticket.appended().start(),
            });
        }
        if ticket.appended().start() != range.end() {
            return Err(StateRefusal::OutsideRange {
                position: ticket.appended().start(),
            });
        }

        let next_range = StateRange::of(range.start(), ticket.appended().end())?;
        let next_version = expected_version.successor()?;
        // The numerics are carried forward, not recomputed: more positions arriving does not change
        // how the ones already there are encoded. A record that reset them here would silently
        // declare a lossy state exact.
        let record = published.at_next_version(
            next_version,
            next_range,
            ticket.content().clone(),
            shift,
            writer.epoch(),
        );
        // The epoch checked at the top of `append` was checked before the staging ran, and a fence
        // can land while it runs. This compares it again, against the live ledger, in the same
        // critical section as the swap — and the staged bytes become the representation there too,
        // after the swap has won, so a fence that lands in the window costs the writer both the
        // version and the write.
        let published = self.publish_with_commit(
            handle.id(),
            expected_version,
            writer.epoch(),
            record,
            || backend.commit_append(representation, ticket),
        )?;
        let mut inner = self.lock()?;
        let state = inner.record_mut(handle.id())?;
        state.handle = state.handle.with_range(next_range).at_version(published);
        Ok(state.handle.clone())
    }

    /// The compare-and-swap. The only path in this crate that publishes a version.
    ///
    /// A failed CAS is never a success: the caller gets both versions and the published state is
    /// the previous one, whole. Whatever target the caller had prepared is theirs to invalidate,
    /// and [`crate::migration::Migration`] is what does that for a migration.
    ///
    /// **Two things are compared here, not one.** The version is the publisher's business and the
    /// writer epoch is the ledger's, and both have to hold at the instant of the swap. A caller
    /// that checked its epoch earlier — `append` does, before it calls into the backend — checked
    /// it in a window a fence can land in: the fence installs a new epoch while the physical write
    /// is in flight, the expected version is *still* correct because a fence does not publish
    /// anything, and a version-only compare-and-swap would let the fenced writer win. So the
    /// ledger read and the swap are one critical section under [`Self::lock`], which is the same
    /// lock [`Self::fence_writer`] takes to install an epoch: a fence either lands before this read
    /// and is refused by name, or after this swap and finds the version already moved.
    ///
    /// The epoch is not carried into [`crate::publisher::VersionPublisher`] instead, because the
    /// publisher does not know who owns a state. Its record carries the epoch that *wrote* the
    /// published version, which is history rather than ownership: after a fence that field still
    /// names the writer that has just been fenced out. Ownership lives in the lease ledger, this
    /// runtime owns the ledger, and `TF-P02-016` can swap `InMemoryVersionStore` for a
    /// `StepCommitStore` without inheriting a question its store cannot answer.
    ///
    /// **It is `pub(crate)` since `TF-P02-016`.** Chapter 21.2 makes a request-bound version
    /// publication an entry of a step commit, so this crate's public surface offers no way to
    /// publish one on its own: what a caller outside can reach is [`Self::append`], which the
    /// request runtime drives inside its transaction. The compare-and-swap itself is reachable from
    /// outside only through [`Self::publish_for_harness`], which the shipped library does not have.
    pub(crate) fn publish(
        &self,
        state: StateId,
        expected: StateVersion,
        expected_writer: WriterEpoch,
        record: PublicationRecord,
    ) -> StateResult<StateVersion> {
        self.publish_with_commit(state, expected, expected_writer, record, || Ok(()))
    }

    /// The compare-and-swap, with the physical adoption of a staged append inside it.
    ///
    /// [`Self::publish`] is this with nothing to adopt, which is what a migration and the harness
    /// want: they publish a target that is already whole. [`Self::adopt_staged_append`] passes the
    /// backend's commit, and the order in here is the whole point of the two-phase append:
    ///
    /// 1. the writer epoch is compared against the live ledger — a fenced writer stops here, having
    ///    changed nothing at all;
    /// 2. the version compare-and-swap runs — this is the linearisation point, and until it wins
    ///    the staged bytes are not part of anything;
    /// 3. only then does the backend adopt them.
    ///
    /// Committing before step two would put bytes into a representation the swap might not adopt,
    /// which is the defect this ordering exists to remove, one layer down. A refusal from the
    /// commit in step three is a backend answering about a staging it does not hold: the version
    /// has already moved and the refusal is reported rather than hidden, which is why
    /// [`StateRepresentationBackend::commit_append`] is contractually a link of what staging
    /// reserved and not an allocation.
    fn publish_with_commit<C: FnOnce() -> StateResult<()>>(
        &self,
        state: StateId,
        expected: StateVersion,
        expected_writer: WriterEpoch,
        record: PublicationRecord,
        commit: C,
    ) -> StateResult<StateVersion> {
        if record.version() <= expected {
            return Err(StateRefusal::StaleVersion {
                expected: record.version(),
                published: expected,
            });
        }
        let inner = self.lock()?;
        inner.leases.epoch_is_live(state, expected_writer)?;
        let published = self
            .owner
            .publisher
            .compare_and_publish(state, expected, record)?;
        commit()?;
        drop(inner);
        Ok(published)
    }

    /// The compare-and-swap, for the evidence harness and for nothing else.
    ///
    /// `runtime/crates/state/examples/state-report.rs` races this from many threads to show that a
    /// contended publication has exactly one winner. It is behind the `fixture` feature, so it is
    /// not in the shipped library, and it is named so that a call site cannot be mistaken for a
    /// production path.
    #[cfg(any(test, feature = "fixture"))]
    pub fn publish_for_harness(
        &self,
        state: StateId,
        expected: StateVersion,
        expected_writer: WriterEpoch,
        record: PublicationRecord,
    ) -> StateResult<StateVersion> {
        self.publish(state, expected, expected_writer, record)
    }

    /// Publishes an exact transcode: a new encoding map at the same version.
    ///
    /// Chapter 17.3 allows exactly this — an exact transcode may publish a new immutable
    /// representation for the same `StateVersion` through the registry's generation
    /// compare-and-swap — but the sentence has a condition: *if a verifier proves the neutrality*.
    /// So three things are required here, not two:
    ///
    /// - every instance of the new map declares itself exact;
    /// - the caller supplies [`ExactBackingEvidence`] for this state at this version covering this
    ///   range, whose content hash is the content the published record already carries. That is the
    ///   neutrality proof: the new backing decodes to the bytes the old one decodes to. Without it
    ///   "exact" is an author's self-declaration and the old fingerprint is carried forward on its
    ///   word;
    /// - it happens at a committed safe point that names the published version, the same anchor
    ///   `activate_transition` uses, because both are maintenance publications.
    pub fn publish_exact_transcode(
        &self,
        state: StateId,
        safe_point: SafePointId,
        map: &ResolvedStateEncodingMap,
        instances: &BTreeMap<StateEncodingInstanceId, StateEncodingInstance>,
        evidence: &crate::encoding::transition::ExactBackingEvidence,
    ) -> StateResult<u64> {
        if !map.is_exact(instances)? {
            return Err(StateRefusal::ExactTranscodeIsNotExact);
        }
        let published = self.owner.publisher.published(state)?;
        // The map has to describe *this* representation. `ResolvedStateEncodingMap::build` enforces
        // completeness only within the range the map declares about itself, so a map over `[0,4)`
        // is internally complete and, published for a state over `[0,16)`, leaves twelve positions
        // covered by nothing — the "gap is a position nothing can decode" this card refuses inside
        // the map and did not refuse at the publication that installs its root.
        Self::admit_map_range(map.range(), published.range())?;
        {
            let inner = self.lock()?;
            let at = inner
                .record(state)?
                .safe_points
                .get(&safe_point.get())
                .copied()
                .ok_or(StateRefusal::ForkOutsideSafePoint)?;
            if at != published.version() {
                return Err(StateRefusal::SafePointVersionMismatch {
                    at,
                    published: published.version(),
                });
            }
        }
        evidence.admits(state, published.version(), published.range())?;
        // The neutrality proof, read rather than assumed: the evidence's content hash is the
        // content this version already published. A repack that in fact changed values cannot
        // produce it, and asserting the copied fingerprint instead would prove only that the code
        // copies.
        if evidence.content_hash() != published.content() {
            return Err(StateRefusal::ExactTranscodeIsNotNeutral {
                published: published.content().to_string(),
                evidence: evidence.content_hash().to_string(),
            });
        }
        let numerics = published.numerics().advanced(
            map.root().clone(),
            published.numerics().lineage_root().clone(),
            published.numerics().fingerprint().clone(),
            published.numerics().error_contract(),
        )?;
        let record = PublicationRecord::new(
            published.version(),
            published.range(),
            published.content().clone(),
            published.window(),
            published.writer(),
            numerics,
        );
        self.owner.publisher.compare_and_maintain(
            state,
            published.version(),
            published.numerics().generation(),
            record,
        )
    }

    /// Prepares a lossy transition. Nothing about it is visible until it is activated.
    ///
    /// The preparation is kept out of the published record entirely — not marked invisible in it,
    /// *absent from it* — because a flag on a published record is a flag somebody reads without
    /// checking. `resolve`, `published_record` and `fingerprint` cannot see this.
    pub fn prepare_transition(
        &self,
        transition: NumericalRepresentationTransition,
    ) -> StateResult<NumericalRepresentationTransitionId> {
        transition.admit()?;
        let state = *transition.state();
        let published = self.owner.publisher.published(state)?;
        if published.version() != *transition.target_version() {
            return Err(StateRefusal::TransitionVersionMismatch {
                source: published.version(),
                target: *transition.target_version(),
            });
        }
        let id = *transition.id();
        let mut inner = self.lock()?;
        inner.require_state(state)?;
        inner.prepared.insert(
            id.get(),
            PreparedTransition {
                transition,
                expected_generation: published.numerics().generation(),
            },
        );
        Ok(id)
    }

    /// How many preparations are waiting. Diagnostic, and what a collector reads.
    pub fn prepared_transitions(&self) -> StateResult<usize> {
        Ok(self.lock()?.prepared.len())
    }

    /// Activates a prepared transition through a transition-only maintenance commit.
    ///
    /// The whole of chapter 17.3's activation rule:
    ///
    /// - it happens at a committed safe point, and the safe point must name the published version;
    /// - the logical version does not move — the publisher refuses a maintenance commit that would
    ///   move it;
    /// - it is a compare-and-swap on the numerical generation, so a second activation from the same
    ///   preparation loses;
    /// - a lost compare-and-swap activates nothing. The preparation stays invisible and stays
    ///   collectable, and the active lineage does not move.
    pub fn activate_transition(
        &self,
        id: NumericalRepresentationTransitionId,
        safe_point: SafePointId,
    ) -> StateResult<TransitionActivation> {
        let (transition, expected_generation) = {
            let inner = self.lock()?;
            let prepared = inner
                .prepared
                .get(&id.get())
                .ok_or(StateRefusal::UnknownTransition { id: id.get() })?;
            (prepared.transition.clone(), prepared.expected_generation)
        };
        let state = *transition.state();
        let published = self.owner.publisher.published(state)?;
        // The same rule as `publish_exact_transcode`, and it matters more here: activation installs
        // the transition's map root, its lineage root and its error contract over whatever the
        // state publishes now. A map built for a shorter range would publish a lossy lineage for
        // positions it never described.
        Self::admit_map_range(transition.target_encoding_map().range(), published.range())?;
        {
            let inner = self.lock()?;
            let record = inner.record(state)?;
            let at = record
                .safe_points
                .get(&safe_point.get())
                .copied()
                .ok_or(StateRefusal::ForkOutsideSafePoint)?;
            if at != published.version() {
                return Err(StateRefusal::SafePointVersionMismatch {
                    at,
                    published: published.version(),
                });
            }
        }

        let numerics = NumericalStamp::new(
            expected_generation
                .checked_add(1)
                .ok_or(StateRefusal::RangeOverflow {
                    at: expected_generation,
                })?,
            transition.target_encoding_map().root().clone(),
            transition.target_lineage_root().hash().clone(),
            transition.target_fingerprint().hash().clone(),
            Some(transition.accumulated_error_contract().get()),
        );
        let record = PublicationRecord::new(
            published.version(),
            published.range(),
            published.content().clone(),
            published.window(),
            published.writer(),
            numerics,
        );
        // A lost compare-and-swap returns here with the preparation still in the map. Nothing about
        // the active representation moved, and the preparation is exactly as invisible as it was.
        let generation = self.owner.publisher.compare_and_maintain(
            state,
            published.version(),
            expected_generation,
            record,
        )?;

        let mut inner = self.lock()?;
        inner.prepared.remove(&id.get());
        Ok(TransitionActivation::new(
            id,
            safe_point,
            published.version(),
            generation,
            transition.target_lineage_root().clone(),
            transition.target_fingerprint().clone(),
        ))
    }

    /// Refuses an encoding map published for a range other than the one the state publishes.
    ///
    /// One function for both maintenance publications, because "the active map describes the
    /// active representation" is one rule and two copies of it would be two rules the first time
    /// one of them was edited.
    fn admit_map_range(map: StateRange, published: StateRange) -> StateResult<()> {
        if map != published {
            return Err(StateRefusal::EncodingMapRangeMismatch { map, published });
        }
        Ok(())
    }

    /// Collects a preparation nobody activated. Idempotent: collecting twice is not an error.
    ///
    /// A crash between preparing and committing leaves exactly one of these, and a collector that
    /// failed the second time it ran would be a collector nobody could run on a schedule.
    pub fn collect_prepared(&self, id: NumericalRepresentationTransitionId) -> StateResult<bool> {
        Ok(self.lock()?.prepared.remove(&id.get()).is_some())
    }

    /// The numerical stamp of the active representation.
    pub fn active_numerics(&self, state: StateId) -> StateResult<NumericalStamp> {
        Ok(self.owner.publisher.published(state)?.numerics().clone())
    }

    /// Declares a committed safe point at the published version.
    pub fn commit_safe_point(&self, state: StateId) -> StateResult<SafePointId> {
        // Under the lock, for the same reason as `fork`: a safe point names a version, and one read
        // before the lock can name a version that is no longer published by the time it is
        // recorded.
        let mut inner = self.lock()?;
        let published = self.owner.publisher.published(state)?.version();
        inner.require_state(state)?;
        let raw = inner.next_safe_point;
        inner.next_safe_point = inner
            .next_safe_point
            .checked_add(1)
            .ok_or(StateRefusal::RangeOverflow { at: raw })?;
        let id = SafePointId::new(raw)?;
        inner
            .record_mut(state)?
            .safe_points
            .insert(id.get(), published);
        Ok(id)
    }

    /// Forks a state at a committed safe point.
    ///
    /// The order is chapter 17.2's and it is the order the code runs in: the version is checked
    /// against what is published, the safe point is checked against the version it named, the
    /// prefix is frozen, and only then does a child handle exist. A backend materialises or forks
    /// the physical side afterwards, for a child that is already there.
    pub fn fork(
        &self,
        parent: &LogicalStateHandle,
        at: SafePointId,
        committed: StateVersion,
    ) -> StateResult<LogicalStateHandle> {
        // The published version is read *under* the runtime lock, with the safe point and the
        // parent's range, because all three have to describe one instant. Read outside it, an
        // append landing in between would leave this fork building a child that claims the
        // committed version while carrying the range of the version after it.
        let mut inner = self.lock()?;
        let published = self.owner.publisher.published(parent.id())?;
        if published.version() != committed {
            return Err(StateRefusal::ForkOfUncommittedVersion {
                requested: committed,
            });
        }
        let record = inner.record(parent.id())?;
        let safe_point_version = record
            .safe_points
            .get(&at.get())
            .copied()
            .ok_or(StateRefusal::ForkOutsideSafePoint)?;
        if safe_point_version != committed {
            return Err(StateRefusal::SafePointVersionMismatch {
                at: safe_point_version,
                published: committed,
            });
        }
        let parent_range = record.handle.logical_range();
        let window = record.window.clone();

        // Freeze the prefix first. A child that existed before the freeze would be a child whose
        // prefix could still move.
        let frozen_end = parent_range.end();
        inner.record_mut(parent.id())?.frozen_prefix_end = frozen_end;

        let raw = inner.next_state;
        inner.next_state = inner
            .next_state
            .checked_add(1)
            .ok_or(StateRefusal::RangeOverflow { at: raw })?;
        let id = StateId::new(raw)?;
        let child = LogicalStateHandle::new(
            Arc::downgrade(&self.owner),
            id,
            parent.tenant(),
            parent.security_scope(),
            parent.model(),
            parent.request(),
            parent.kind(),
            parent_range,
            committed,
        );
        // The child inherits the parent's numerics: a fork copies bytes, and bytes encoded lossily
        // stay encoded lossily.
        let genesis = published.at_next_version(
            committed,
            parent_range,
            published.content().clone(),
            published.window(),
            published.writer(),
        );
        self.owner.publisher.create(id, genesis)?;
        inner.states.insert(
            id.get(),
            StateRecord {
                handle: child.clone(),
                window,
                shift: published.window(),
                frozen_prefix_end: frozen_end,
                safe_points: BTreeMap::new(),
            },
        );
        Ok(child)
    }

    /// Resolves a state for one submit: the current version, its representation, and a pin.
    ///
    /// The scope is checked on every resolution, which is invariant 18 as a comparison. The lease
    /// names the generation it resolved, so a relocation that advances the generation cannot free
    /// what this submit is reading.
    pub fn resolve(
        &self,
        handle: &LogicalStateHandle,
        tenant: TenantId,
        scope: SecurityScopeId,
        representation: RepresentationId,
        until: EventId,
    ) -> StateResult<(StateVersion, StateReadLease)> {
        handle.resolvable_by(tenant, scope)?;
        let published = self.owner.publisher.published(handle.id())?;
        let mut inner = self.lock()?;
        let generation = inner.generation_of(handle.id(), representation)?;
        let lease = inner.leases.take_read(
            handle.id(),
            representation,
            generation,
            published.version(),
            until,
        )?;
        Ok((published.version(), lease))
    }

    /// Ends a read lease because its event completed.
    pub fn complete_read(&self, lease: &StateReadLease) -> StateResult<()> {
        self.lock()?.leases.complete_read(lease.id())
    }

    /// Relocates a representation exactly: new blocks, new generation, same everything else.
    ///
    /// Refused while a lease protects the generation being replaced. That is the rule the card
    /// states twice — no resource or generation a lease protects is released before the protected
    /// event completes — and it is checked here rather than by whoever calls.
    pub fn relocate(
        &self,
        handle: &LogicalStateHandle,
        tenant: TenantId,
        scope: SecurityScopeId,
        representation: RepresentationId,
        blocks: Vec<PhysicalBlockRef>,
    ) -> StateResult<RepresentationGeneration> {
        handle.resolvable_by(tenant, scope)?;
        let state = handle.id();
        let mut inner = self.lock()?;
        let current = inner.generation_of(state, representation)?;
        inner.leases.admit_release(representation, current)?;
        let description = inner
            .representations
            .representations_of(state)
            .into_iter()
            .find(|entry| entry.id() == representation)
            .map(|entry| entry.description().clone())
            .ok_or(StateRefusal::UnknownRepresentation { id: state })?;
        let next = current.successor().map_err(StateRefusal::from)?;
        inner.representations.relocate(&description, next, blocks)?;
        Ok(next)
    }

    /// Checkpoints a representation at a safe point the backend declared it allows.
    ///
    /// This is where `allowed_safe_points` stops being a stored field. Chapter 17.2 makes the
    /// declared safe points a capability, and a capability that nothing compares against is a
    /// promise: a backend that cannot checkpoint at an arbitrary point would otherwise be asked to
    /// and would have to emulate or fail late. The safe point also has to be one this state
    /// committed, and the version it named is the version the checkpoint is taken at — a caller
    /// does not get to say which.
    pub fn checkpoint(
        &self,
        backend: &dyn StateRepresentationBackend,
        handle: &LogicalStateHandle,
        tenant: TenantId,
        scope: SecurityScopeId,
        representation: &StateRepresentationHandle,
        at: SafePointId,
    ) -> StateResult<crate::backend::RepresentationCheckpoint> {
        handle.resolvable_by(tenant, scope)?;
        let capabilities = backend.capabilities();
        capabilities.require(BackendOperation::CheckpointRepresentation)?;
        if !capabilities.allows_safe_point(at) {
            return Err(StateRefusal::SafePointNotAllowedByBackend { safe_point: at });
        }
        let version = {
            let inner = self.lock()?;
            inner
                .record(handle.id())?
                .safe_points
                .get(&at.get())
                .copied()
                .ok_or(StateRefusal::ForkOutsideSafePoint)?
        };
        let checkpoint = backend.checkpoint_representation(
            representation,
            crate::backend::CheckpointPoint::new(at, version),
        )?;
        capabilities.admit_checkpoint(&checkpoint)?;
        if checkpoint.representation() != representation.id() {
            return Err(StateRefusal::BackendAnswerMismatch {
                operation: BackendOperation::CheckpointRepresentation,
            });
        }
        Ok(checkpoint)
    }

    /// Exports a representation to a state ABI version.
    ///
    /// The operation and the transfer capability are both asked for. `declare` already refuses a
    /// backend that lists export or import without declaring transfer support, so this is the
    /// second half of the same rule read at the call: a backend whose declaration was built before
    /// that refusal existed still cannot be asked here.
    pub fn export_representation(
        &self,
        backend: &dyn StateRepresentationBackend,
        handle: &LogicalStateHandle,
        tenant: TenantId,
        scope: SecurityScopeId,
        representation: &StateRepresentationHandle,
        target: crate::backend::StateAbiVersion,
    ) -> StateResult<crate::backend::StateExportTicket> {
        handle.resolvable_by(tenant, scope)?;
        let capabilities = backend.capabilities();
        capabilities.require(BackendOperation::ExportRepresentation)?;
        if !capabilities.supports_import_export() {
            return Err(StateRefusal::OperationNotDeclared {
                operation: BackendOperation::ExportRepresentation,
            });
        }
        let ticket = backend.export_representation(representation, target)?;
        if ticket.representation() != representation.id() || ticket.target() != target {
            return Err(StateRefusal::BackendAnswerMismatch {
                operation: BackendOperation::ExportRepresentation,
            });
        }
        Ok(ticket)
    }

    /// Imports a representation into an existing logical state and registers it.
    ///
    /// The logical handle exists first and the backend fills it: an import does not create logical
    /// state, exactly as a materialisation does not — and, exactly as a materialisation does, it
    /// decides the registration before the backend allocates. See [`Self::materialize`] for why.
    pub fn import_into(
        &self,
        backend: &dyn StateRepresentationBackend,
        handle: &LogicalStateHandle,
        tenant: TenantId,
        scope: SecurityScopeId,
        source: StateImport,
    ) -> StateResult<StateRepresentationHandle> {
        handle.resolvable_by(tenant, scope)?;
        let capabilities = backend.capabilities();
        capabilities.require(BackendOperation::ImportInto)?;
        if !capabilities.supports_import_export() {
            return Err(StateRefusal::OperationNotDeclared {
                operation: BackendOperation::ImportInto,
            });
        }
        // The same order as `materialize`, for the same reason: an import's description is known
        // from the source spec and the logical handle, so the registration is decided before the
        // backend allocates rather than after, and a duplicate refuses without anything to strand.
        let description = source.spec().description(handle, handle.version());
        let claim = self
            .lock()?
            .representations
            .claim_registration(&description)?;
        let representation = match backend.import_into(handle, source) {
            Ok(representation) => representation,
            Err(refusal) => {
                self.finish_claim(|registry| registry.abandon(claim));
                return Err(refusal);
            }
        };
        self.adopt_materialised(
            backend,
            claim,
            &description,
            representation,
            BackendOperation::ImportInto,
        )
    }

    /// Releases a representation through the backend, refusing while a lease protects it.
    ///
    /// **The registry forgets it after the backend has freed it, not before.** The order used to be
    /// the other way round — the entry was removed under the lock and the backend was called
    /// afterwards — which is the mirror image of the single-phase append and worse in one respect:
    /// a backend refusal left a representation that physically existed and that this runtime could
    /// no longer name, so `relocate` and this method answered
    /// [`StateRefusal::UnknownRepresentation`] about it for ever. A leak is expensive; a leak
    /// nothing can address is a wedge.
    ///
    /// A plain reordering would have given the description back to `resolve` and `relocate` for the
    /// whole time the backend is freeing the blocks, which is a use-after-free window. So the
    /// release is decided under the lock exactly as it was, and what the decision installs is a
    /// claim: from that instant the description is invisible — the state it was in the instant
    /// after the old code removed the entry — while the entry itself stays. The backend answers,
    /// and only then does [`crate::representation::RepresentationRegistry::fulfil_release`] remove
    /// it. A refusal abandons the claim instead, and the representation is nameable again, whole.
    ///
    /// Neither finish can refuse. Both are a key removed from a map this process owns under a lock
    /// [`Self::lock`] recovers rather than refuses, so there is no second party to fail and no
    /// second physical write to undo — which is the property the rejected rollback of an append
    /// could not have.
    pub fn release_representation(
        &self,
        backend: &dyn StateRepresentationBackend,
        handle: &LogicalStateHandle,
        tenant: TenantId,
        scope: SecurityScopeId,
        representation: StateRepresentationHandle,
    ) -> StateResult<crate::backend::ReleaseTicket> {
        handle.resolvable_by(tenant, scope)?;
        let state = handle.id();
        backend
            .capabilities()
            .require(BackendOperation::ReleaseRepresentation)?;
        let claim = {
            let mut inner = self.lock()?;
            inner
                .leases
                .admit_release(representation.id(), representation.generation())?;
            // The `state` argument constrains the release the same way it constrains `relocate`:
            // the representation has to be one this logical state owns. Accepting the argument and
            // not comparing it would make a mismatched pair succeed silently. The description comes
            // from the registry rather than from the handle, because the registry's copy is the one
            // the claim has to name.
            let description = inner
                .representations
                .representations_of(state)
                .into_iter()
                .find(|entry| entry.id() == representation.id())
                .map(|entry| entry.description().clone())
                .ok_or(StateRefusal::UnknownRepresentation { id: state })?;
            inner.representations.claim_release(&description)?
        };
        match backend.release_representation(representation) {
            Ok(ticket) => {
                self.finish_claim(|registry| registry.fulfil_release(claim));
                Ok(ticket)
            }
            Err(refusal) => {
                self.finish_claim(|registry| registry.abandon(claim));
                Err(refusal)
            }
        }
    }

    /// Evicts everything before a position — explicitly, and as a published version.
    ///
    /// Chapter 17.1: window movement is an operation of the state runtime with a version, not a
    /// side effect of a kernel. There is no path to this from a backend, which is what "not a side
    /// effect" means when it is a property rather than a rule.
    pub fn evict_before(
        &self,
        handle: &LogicalStateHandle,
        position: u64,
        writer: &StateWriterLease,
    ) -> StateResult<LogicalStateHandle> {
        // "Eviction of blocks *outside the window*" is the whole of the sentence, so the policies
        // decide what is outside. A counter that nothing constrains would let the runtime publish
        // an eviction of positions every layer still reads.
        let published = self.owner.publisher.published(handle.id())?;
        let policies = self.window_policies(handle.id())?;
        let boundary = policies.evictable_before(published.range())?;
        if position > boundary {
            return Err(StateRefusal::EvictionInsideWindow {
                position,
                attended_from: boundary,
            });
        }
        self.window_operation(handle, writer, |shift| shift.evict_before(position))
    }

    /// Shifts the window forward — explicitly, and as a published version.
    ///
    /// A state whose every layer is `Full` has no window boundary to move, and a shift of it is
    /// [`StateRefusal::NoWindowToShift`] rather than a published no-op.
    pub fn shift_window(
        &self,
        handle: &LogicalStateHandle,
        by: u64,
        writer: &StateWriterLease,
    ) -> StateResult<LogicalStateHandle> {
        if !self.window_policies(handle.id())?.has_window() {
            return Err(StateRefusal::NoWindowToShift);
        }
        self.window_operation(handle, writer, |shift| shift.shift_by(by))
    }

    /// The semantic fingerprint of a state, window policy included.
    ///
    /// `TF-P02-015` is the consumer. What this card owes it is that a trimmed or shifted prefix
    /// cannot produce the fingerprint of a full one holding the same tokens.
    pub fn fingerprint(&self, state: StateId) -> StateResult<ContentHash> {
        let published = self.owner.publisher.published(state)?;
        let inner = self.lock()?;
        let record = inner.record(state)?;
        let window = record
            .window
            .fingerprint(published.range(), published.window())?;
        let mut writer = CanonicalWriter::new();
        writer.text("state-semantic-fingerprint");
        writer.text(record.handle.kind().as_str());
        writer.u64(record.handle.model().get());
        writer.digest(published.content());
        writer.digest(&window);
        writer.hash(crate::canonical::schema("state-fingerprint", 1)?)
    }

    /// The window policies of a state.
    pub fn window_policies(&self, state: StateId) -> StateResult<LayerWindowPolicies> {
        Ok(self.lock()?.record(state)?.window.clone())
    }

    /// How many live read leases protect a generation.
    pub fn leases_protecting(
        &self,
        representation: RepresentationId,
        generation: RepresentationGeneration,
    ) -> StateResult<usize> {
        Ok(self.lock()?.leases.protecting(representation, generation))
    }

    /// The live writer epoch of a state, if there is one.
    pub fn writer_epoch(&self, state: StateId) -> StateResult<Option<WriterEpoch>> {
        Ok(self.lock()?.leases.writer_epoch(state))
    }

    /// The capabilities a backend declared, for a planner that has to ask before it plans.
    #[must_use]
    pub fn capabilities_of(backend: &dyn StateRepresentationBackend) -> &StateBackendCapabilities {
        backend.capabilities()
    }

    fn window_operation<F>(
        &self,
        handle: &LogicalStateHandle,
        writer: &StateWriterLease,
        change: F,
    ) -> StateResult<LogicalStateHandle>
    where
        F: FnOnce(WindowShift) -> StateResult<WindowShift>,
    {
        {
            let inner = self.lock()?;
            inner.require_state(handle.id())?;
            inner.leases.writer_is_active(writer)?;
        }
        let published = self.owner.publisher.published(handle.id())?;
        let shift = change(published.window())?;
        let next_version = published.version().successor()?;
        let record = published.at_next_version(
            next_version,
            published.range(),
            published.content().clone(),
            shift,
            writer.epoch(),
        );
        let version = self.publish(handle.id(), published.version(), writer.epoch(), record)?;
        let mut inner = self.lock()?;
        let state = inner.record_mut(handle.id())?;
        state.shift = shift;
        state.handle = state.handle.at_version(version);
        Ok(state.handle.clone())
    }

    /// Runs the finishing half of a claim under the runtime lock. It cannot refuse.
    ///
    /// The three finishes — file what the backend built, forget what it freed, give the description
    /// back — all run after the decision they belong to has been taken, and two of them run on an
    /// error path. A finish that could produce a refusal of its own would have to choose between
    /// hiding it and reporting it in place of the refusal that stopped the operation, which is the
    /// reason [`StateRepresentationBackend::discard_append`] has no error type either. There is
    /// nothing here that could produce one: [`Self::lock`] recovers a poisoned mutex rather than
    /// refusing, and the finishes themselves are map operations.
    fn finish_claim<R>(&self, finish: impl FnOnce(&mut RepresentationRegistry) -> R) -> R {
        match self.owner.inner.lock() {
            Ok(mut inner) => finish(&mut inner.representations),
            Err(poisoned) => finish(&mut poisoned.into_inner().representations),
        }
    }

    fn lock(&self) -> StateResult<MutexGuard<'_, RuntimeInner>> {
        match self.owner.inner.lock() {
            Ok(guard) => Ok(guard),
            // As in the publisher: every value under this lock is written whole, so a panic cannot
            // have left half of one behind, and refusing forever would turn one panic into a
            // permanently unusable runtime.
            Err(poisoned) => Ok(poisoned.into_inner()),
        }
    }
}

impl RuntimeInner {
    fn require_state(&self, state: StateId) -> StateResult<()> {
        if self.states.contains_key(&state.get()) {
            return Ok(());
        }
        Err(StateRefusal::UnknownState { id: state })
    }

    fn record(&self, state: StateId) -> StateResult<&StateRecord> {
        self.states
            .get(&state.get())
            .ok_or(StateRefusal::UnknownState { id: state })
    }

    fn record_mut(&mut self, state: StateId) -> StateResult<&mut StateRecord> {
        self.states
            .get_mut(&state.get())
            .ok_or(StateRefusal::UnknownState { id: state })
    }

    fn generation_of(
        &self,
        state: StateId,
        representation: RepresentationId,
    ) -> StateResult<RepresentationGeneration> {
        self.representations
            .representations_of(state)
            .into_iter()
            .find(|entry| entry.id() == representation)
            .map(StateRepresentation::generation)
            .ok_or(StateRefusal::UnknownRepresentation { id: state })
    }
}

/// The content of a state that holds nothing yet.
fn empty_content() -> StateResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text("empty-state");
    writer.hash(crate::canonical::schema("state-content", 1)?)
}
