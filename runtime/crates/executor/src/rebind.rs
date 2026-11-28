// =============================================================================
// File: rebind.rs
// Description: Two-phase rebind: prepare a whole candidate, publish it by compare-and-swap.
// Example: let prepared = slot.prepare(candidate, deadline)?; slot.publish(prepared)?;
// =============================================================================

//! Changing what a batch is bound to is not an edit. Chapter 22 makes it two phases, and the reason
//! is what a partial edit would mean: an execution that started before the change and finished
//! after it would have read some of the old bindings and some of the new ones, and every individual
//! field would have looked valid.
//!
//! So [`BoundExecutableSlot::prepare`] builds a **whole** candidate and touches nothing active, and
//! [`BoundExecutableSlot::publish`] swaps it in under one lock, comparing the generation it was
//! prepared against. Two preparations from one base generation therefore end with exactly one
//! publication and one abort — and the loser's temporary leases are released inside the same
//! operation that refused it.
//!
//! ## Correctness does not live in `Drop`
//!
//! There is no `impl Drop` in this file, and a test reads the source to say so. A preparation is
//! cleaned up by [`BoundExecutableSlot::abort`], which works from the identifier alone, so a
//! candidate whose destructor never runs — leaked, forgotten, lost with a thread — is still
//! collectable. A registry entry carries a deadline, and
//! [`BoundExecutableSlot::collect_orphans`] aborts what is past it and never touches what was
//! published.
//!
//! ## Which counter moves
//!
//! This file moves [`BindingGeneration`] and nothing else. A change of shape class, variant,
//! placement, partitioning or transfer topology is a new [`PlanEpoch`], which is
//! `tenta-plan`'s [`tenta_plan::classify`] to decide and a full rebind to apply; an exact
//! relocation moves neither. The table lives in `tenta-plan::change` and is not restated here.

use crate::bindings::ExecutionBindings;
use crate::error::{ExecutorRefusal, ExecutorResult};
use crate::identity::RequestSlotLeaseId;
use crate::slot::SlotRegistry;
use crate::submit::{AuthorizedExecutionContext, AuthorizedSubmission};
use std::collections::BTreeMap;
use std::fmt;
#[cfg(test)]
use std::sync::Weak;
use std::sync::{Arc, Mutex, MutexGuard};
use tenta_core_types::{BindingGeneration, ContentHash, PlanEpoch};
use tenta_state::BindingAssociationHolder;

/// The identity of one preparation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PreparationId(u64);

impl PreparationId {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for PreparationId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "preparation {}", self.0)
    }
}

/// A monotonic tick. Not a wall clock: a deadline that depended on the host's clock would be a
/// deadline that moves when the clock does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PreparationDeadline(u64);

impl PreparationDeadline {
    #[must_use]
    pub const fn at(tick: u64) -> Self {
        Self(tick)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// What a preparation is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum PreparationState {
    Preparing,
    Published,
    Aborted,
}

impl PreparationState {
    pub const ALL: &'static [Self] = &[Self::Preparing, Self::Published, Self::Aborted];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Preparing => "preparing",
            Self::Published => "published",
            Self::Aborted => "aborted",
        }
    }

    /// Whether a collector may take this preparation. Never a published one.
    #[must_use]
    pub const fn is_collectable(self) -> bool {
        matches!(self, Self::Preparing)
    }
}

impl fmt::Display for PreparationState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What an executable is bound to, once it has been validated.
///
/// It may be executed many times. What invalidates it is listed in [`Self::still_valid`] and
/// nothing else: publishing the next state version, an exact relocation, a replica repair and a
/// representation generation inside the constraint are all things it survives, because none of them
/// changes what the binding says.
#[derive(Clone, Debug)]
pub struct BoundExecutable {
    bindings: ExecutionBindings,
    epoch: PlanEpoch,
    generation: BindingGeneration,
    adapter_snapshot: ContentHash,
    associations: Arc<BindingAssociationHolder>,
}

impl BoundExecutable {
    pub fn try_new(
        bindings: ExecutionBindings,
        epoch: PlanEpoch,
        generation: BindingGeneration,
        adapter_snapshot: ContentHash,
        associations: Arc<BindingAssociationHolder>,
    ) -> ExecutorResult<Self> {
        let projections = bindings.state_association_projections()?;
        associations.verify_exact_coverage(generation, &projections)?;
        Ok(Self {
            bindings,
            epoch,
            generation,
            adapter_snapshot,
            associations,
        })
    }

    #[cfg(test)]
    pub(crate) fn association_weak_for_test(&self) -> Weak<BindingAssociationHolder> {
        Arc::downgrade(&self.associations)
    }

    #[must_use]
    pub const fn bindings(&self) -> &ExecutionBindings {
        &self.bindings
    }

    #[must_use]
    pub const fn epoch(&self) -> PlanEpoch {
        self.epoch
    }

    #[must_use]
    pub const fn generation(&self) -> BindingGeneration {
        self.generation
    }

    #[must_use]
    pub const fn adapter_snapshot(&self) -> &ContentHash {
        &self.adapter_snapshot
    }

    /// Executes, once, under a context that says who authorized it.
    ///
    /// This is the third step of chapter 22's boundary — region, bind, authorized execution — and
    /// the step that did not exist. A [`BoundExecutable`] with no `execute` is a validated set of
    /// bindings that nothing can run, which is exactly what the tree had.
    ///
    /// The context has to have been authorized against **these** bindings. The schema hash and the
    /// batch index's canonical hash provide the cheap executable and batch check; the subsequent
    /// projection check compares every request, state, owner, access, and constraint identity, so
    /// a context with swapped logical states is refused even when its schema and batch shape match.
    ///
    /// The context is consumed. Its admission tokens go with it, which is chapter 22's
    /// "`BoundExecutable` does not retain tokens" as a property of the signature: there is nowhere
    /// for them to be kept.
    pub fn execute(
        &self,
        context: AuthorizedExecutionContext<'_>,
    ) -> ExecutorResult<AuthorizedSubmission> {
        if context.bindings().schema_hash() != self.bindings.schema_hash()
            || context.bindings().batch_index().canonical_hash()
                != self.bindings.batch_index().canonical_hash()
        {
            return Err(ExecutorRefusal::ContextBindsAnotherExecutable);
        }
        let projections = context.bindings().state_association_projections()?;
        self.associations
            .verify_exact_coverage(self.generation, &projections)?;
        Ok(AuthorizedSubmission::build(
            &context,
            self.epoch,
            self.generation,
            Arc::clone(&self.associations),
        ))
    }

    /// Whether this binding is still the one to execute.
    ///
    /// Four conditions and no others. Each one is something the binding *states*: the epoch it was
    /// planned under, the schema its fields are named by, the adapter snapshot it reads, and the
    /// slot generations it claims. A state version that moved is not on the list, because the
    /// binding never named one.
    pub fn still_valid(
        &self,
        registry: &SlotRegistry,
        published_epoch: PlanEpoch,
        schema_hash: &ContentHash,
        adapter_snapshot: &ContentHash,
    ) -> ExecutorResult<()> {
        if self.epoch != published_epoch {
            return Err(ExecutorRefusal::EpochNotPublished {
                published: published_epoch,
                submitted: self.epoch,
            });
        }
        if self.bindings.schema_hash() != schema_hash {
            return Err(ExecutorRefusal::Plan(
                tenta_plan::PlanRefusal::BindingSchemaMismatch,
            ));
        }
        if &self.adapter_snapshot != adapter_snapshot {
            return Err(ExecutorRefusal::AdapterSnapshotMoved);
        }
        for slot in self.bindings.request_slots() {
            let current = registry.generation_of(slot.slot())?;
            if current != slot.generation() {
                return Err(ExecutorRefusal::StaleSlotGeneration {
                    slot: slot.slot().get(),
                    current: current.get(),
                    presented: slot.generation().get(),
                    kind: crate::slot::SlotWorkKind::Submit,
                });
            }
        }
        Ok(())
    }
}

impl PartialEq for BoundExecutable {
    fn eq(&self, other: &Self) -> bool {
        self.bindings == other.bindings
            && self.epoch == other.epoch
            && self.generation == other.generation
            && self.adapter_snapshot == other.adapter_snapshot
            && Arc::ptr_eq(&self.associations, &other.associations)
    }
}

/// A complete candidate, waiting for its compare-and-swap.
///
/// It carries the generation it was prepared against, so publication is a comparison rather than a
/// hope, and the generation it would become, so two preparations from one base cannot both be
/// right. It has no `Drop`: see the module documentation.
#[derive(Debug)]
pub struct PreparedRebind {
    id: PreparationId,
    base_generation: BindingGeneration,
    next_generation: BindingGeneration,
    candidate: Arc<BoundExecutable>,
}

impl PreparedRebind {
    #[must_use]
    pub const fn id(&self) -> PreparationId {
        self.id
    }

    /// The generation this candidate was prepared against. Immutable.
    #[must_use]
    pub const fn base_generation(&self) -> BindingGeneration {
        self.base_generation
    }

    #[must_use]
    pub const fn next_generation(&self) -> BindingGeneration {
        self.next_generation
    }

    #[must_use]
    pub fn candidate(&self) -> &BoundExecutable {
        &self.candidate
    }
}

/// One preparation's entry in the registry.
#[derive(Clone, Debug)]
struct PreparationRecord {
    state: PreparationState,
    deadline: PreparationDeadline,
    temporary_leases: Vec<RequestSlotLeaseId>,
}

#[derive(Debug)]
struct SlotInner {
    active: Arc<BoundExecutable>,
    preparations: BTreeMap<u64, PreparationRecord>,
    next_preparation: u64,
    /// The temporary leases cleanup has actually released, so a test can look rather than trust.
    released: Vec<RequestSlotLeaseId>,
}

/// The published binding of one executable, and the registry of preparations against it.
///
/// One lock covers both, which is what makes "the compare-and-swap and the preparation's transition
/// to published are one operation" true rather than intended.
#[derive(Debug)]
pub struct BoundExecutableSlot {
    inner: Mutex<SlotInner>,
}

#[derive(Debug)]
pub struct SlotPublication {
    generation: BindingGeneration,
    outgoing: Arc<BoundExecutable>,
}

impl SlotPublication {
    #[must_use]
    pub const fn generation(&self) -> BindingGeneration {
        self.generation
    }

    pub fn retire(self) -> Arc<BoundExecutable> {
        self.outgoing
    }
}

impl BoundExecutableSlot {
    /// Publishes the first binding.
    #[must_use]
    pub fn new(active: BoundExecutable) -> Self {
        Self {
            inner: Mutex::new(SlotInner {
                active: Arc::new(active),
                preparations: BTreeMap::new(),
                next_preparation: 1,
                released: Vec::new(),
            }),
        }
    }

    /// What is published right now.
    pub fn active(&self) -> ExecutorResult<Arc<BoundExecutable>> {
        Ok(Arc::clone(&self.lock()?.active))
    }

    /// The generation that is published right now.
    pub fn generation(&self) -> ExecutorResult<BindingGeneration> {
        Ok(self.lock()?.active.generation())
    }

    /// Registers a complete candidate. Touches nothing active.
    ///
    /// The candidate's generation has to be exactly the successor of what is published: a candidate
    /// two generations ahead was prepared against something that is not there.
    pub fn prepare(
        &self,
        candidate: BoundExecutable,
        temporary_leases: Vec<RequestSlotLeaseId>,
        deadline: PreparationDeadline,
    ) -> ExecutorResult<PreparedRebind> {
        let mut inner = self.lock()?;
        let base_generation = inner.active.generation();
        let next_generation = base_generation.successor()?;
        if candidate.generation() != next_generation {
            return Err(ExecutorRefusal::RebindGenerationNotSuccessor {
                base: base_generation.get(),
                candidate: candidate.generation().get(),
            });
        }
        let raw = inner.next_preparation;
        inner.next_preparation = raw
            .checked_add(1)
            .ok_or(ExecutorRefusal::SlotGenerationExhausted { slot: raw })?;
        inner.preparations.insert(
            raw,
            PreparationRecord {
                state: PreparationState::Preparing,
                deadline,
                temporary_leases,
            },
        );
        Ok(PreparedRebind {
            id: PreparationId(raw),
            base_generation,
            next_generation,
            candidate: Arc::new(candidate),
        })
    }

    /// The compare-and-swap.
    ///
    /// Under one lock: the comparison, the swap and the preparation's transition to published. A
    /// loser is aborted here too — the temporary leases are released inside the operation that
    /// refused it, rather than when somebody remembers to.
    pub fn publish(&self, prepared: PreparedRebind) -> ExecutorResult<SlotPublication> {
        let mut inner = self.lock()?;
        let current = inner.active.generation();
        if current != prepared.base_generation() {
            Self::abort_locked(&mut inner, prepared.id());
            return Err(ExecutorRefusal::LostRebindRace {
                expected: prepared.base_generation().get(),
                published: current.get(),
            });
        }
        let Some(record) = inner.preparations.get_mut(&prepared.id().get()) else {
            return Err(ExecutorRefusal::UnknownPreparation {
                preparation: prepared.id().get(),
            });
        };
        if record.state != PreparationState::Preparing {
            return Err(ExecutorRefusal::PreparationNotPreparing {
                preparation: prepared.id().get(),
                state: record.state,
            });
        }
        record.state = PreparationState::Published;
        let generation = prepared.next_generation();
        let active = prepared.candidate;
        let outgoing = std::mem::replace(&mut inner.active, active);
        Ok(SlotPublication {
            generation,
            outgoing,
        })
    }

    /// Aborts a preparation by identifier, releasing its temporary leases. Idempotent.
    ///
    /// It works from the identifier alone, which is what makes cleanup independent of whether the
    /// candidate's destructor ever runs.
    pub fn abort(&self, preparation: PreparationId) -> ExecutorResult<bool> {
        let mut inner = self.lock()?;
        Ok(Self::abort_locked(&mut inner, preparation))
    }

    /// Aborts every preparation past its deadline. Never touches a published one.
    pub fn collect_orphans(&self, now: PreparationDeadline) -> ExecutorResult<usize> {
        let mut inner = self.lock()?;
        let stale: Vec<u64> = inner
            .preparations
            .iter()
            .filter(|(_, record)| record.state.is_collectable() && record.deadline <= now)
            .map(|(id, _)| *id)
            .collect();
        let mut collected = 0;
        for id in stale {
            if Self::abort_locked(&mut inner, PreparationId(id)) {
                collected += 1;
            }
        }
        Ok(collected)
    }

    /// The state of one preparation.
    pub fn preparation_state(
        &self,
        preparation: PreparationId,
    ) -> ExecutorResult<PreparationState> {
        let inner = self.lock()?;
        inner
            .preparations
            .get(&preparation.get())
            .map(|record| record.state)
            .ok_or(ExecutorRefusal::UnknownPreparation {
                preparation: preparation.get(),
            })
    }

    /// Every temporary lease cleanup has released, in order.
    pub fn released_leases(&self) -> ExecutorResult<Vec<RequestSlotLeaseId>> {
        Ok(self.lock()?.released.clone())
    }

    fn abort_locked(inner: &mut SlotInner, preparation: PreparationId) -> bool {
        let Some(record) = inner.preparations.get_mut(&preparation.get()) else {
            return false;
        };
        if record.state != PreparationState::Preparing {
            // A published preparation is never collected, and aborting twice frees nothing twice.
            return false;
        }
        record.state = PreparationState::Aborted;
        let leases = std::mem::take(&mut record.temporary_leases);
        inner.released.extend(leases);
        true
    }

    fn lock(&self) -> ExecutorResult<MutexGuard<'_, SlotInner>> {
        match self.inner.lock() {
            Ok(guard) => Ok(guard),
            // A poisoned lock means a thread panicked holding it. Everything here is whole values
            // in maps, so recovering is sound; refusing every subsequent publication would turn one
            // panic into a permanently unrebindable executable.
            Err(poisoned) => Ok(poisoned.into_inner()),
        }
    }
}
