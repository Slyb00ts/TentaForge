// =============================================================================
// File: submit.rs
// Description: The submit boundary: the exact state requirement of one execution, the resolver
//              that answers it, and the authorized context an execution is allowed to run under.
// Example: let context = AuthorizedExecutionContext::authorize(&bindings, intent, attempt, ..)?;
// =============================================================================

//! Chapter 22 separates two things that look alike. A [`crate::bindings::LogicalStateBinding`] is
//! *stable*: an identity, an access mode and a constraint, and nothing that moves. The **exact**
//! requirement is produced per submit and lives in [`SubmitPrecondition`], the snapshot and the
//! leases — which is why publishing `StateVersion N → N+1` does not invalidate a
//! [`crate::rebind::BoundExecutable`] and does not move a `BindingGeneration`.
//!
//! This module is that per-submit half, and it is where three sentences of chapter 22 stop being
//! prose:
//!
//! - `AuthorizedExecutionContext.admissions` carries one `Submit` token per executed `Occupied`
//!   and none for a `Vacant` (`ARCHITECTURE.md:2771`). The vector is checked against the batch
//!   index for the **submit** kind, which is a different vector from the `Bind` one
//!   `ExecutionBindings::bind` consumed.
//! - the resolver **compares and resolves** (`:2700`): a pin that answers a precondition with a
//!   different requirement, writer epoch or commit anchor is not a pin for that precondition, and
//!   [`StateResolution::seal`] refuses it rather than recording it.
//! - the command submission carries the snapshot hash, the `SubmissionIntentId` and the
//!   `OperationAttemptKey`, and the callback returns them unchanged (`:2816`).
//!   [`AuthorizedSubmission::accept_callback`] is that comparison.
//!
//! ## What this module names by hash, and why
//!
//! `StateRepresentationRequirement` and `StatePublicationContract` are the layer above's: the
//! requirement is `tenta-state`'s and the publication contract is `tenta-request-runtime`'s, and
//! **both of those crates depend on this one**. A copy of either here would be a second definition
//! of a value whose authority is elsewhere — the mistake this tree already made twice, with two
//! `StateReadLease`s and two spellings of a security scope. So they are carried by their canonical
//! hash: enough to compare, to bind and to refuse, and not enough to reinterpret.
//!
//! What that costs is stated plainly rather than hidden: this crate can check that a publication
//! contract set was **declared** and that it is the one the intent recorded; it cannot check what
//! is inside it. That check belongs to `TF-P02-016`, which owns the commit that settles the
//! contract.

use crate::authorization::{SlotAdmission, SlotOperationKind};
use crate::bindings::{ExecutionBindings, LogicalStateRef};
use crate::canonical::{CanonicalWriter, schema};
use crate::error::{ExecutorRefusal, ExecutorResult};
use crate::identity::{StateReadLeaseId, SubmissionIntentId};
use crate::recovery::OperationAttemptKey;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
#[cfg(test)]
use std::sync::Weak;
use tenta_core_types::{
    BindingGeneration, ContentHash, PlanEpoch, StateVersion, StepCommitAnchor, WriterEpoch,
};
use tenta_memory::{RepresentationGeneration, RepresentationId};
use tenta_state::BindingAssociationHolder;

/// What one logical state has to be for this submit to be the submit it claims to be.
///
/// Chapter 22's struct is three fields — a representation requirement, an expected writer epoch and
/// an expected commit — and this is those three plus the identity of the state they are about,
/// because a requirement with no subject cannot be matched to a pin.
///
/// The requirement itself is a hash: see the module documentation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubmitPrecondition {
    state: LogicalStateRef,
    requirement: ContentHash,
    expected_version: StateVersion,
    expected_writer_epoch: WriterEpoch,
    expected_commit: StepCommitAnchor,
}

impl SubmitPrecondition {
    #[must_use]
    pub const fn new(
        state: LogicalStateRef,
        requirement: ContentHash,
        expected_version: StateVersion,
        expected_writer_epoch: WriterEpoch,
        expected_commit: StepCommitAnchor,
    ) -> Self {
        Self {
            state,
            requirement,
            expected_version,
            expected_writer_epoch,
            expected_commit,
        }
    }

    #[must_use]
    pub const fn state(&self) -> LogicalStateRef {
        self.state
    }

    /// The canonical hash of the representation requirement this submit needs.
    #[must_use]
    pub const fn requirement(&self) -> &ContentHash {
        &self.requirement
    }

    #[must_use]
    pub const fn expected_version(&self) -> StateVersion {
        self.expected_version
    }

    #[must_use]
    pub const fn expected_writer_epoch(&self) -> WriterEpoch {
        self.expected_writer_epoch
    }

    #[must_use]
    pub const fn expected_commit(&self) -> &StepCommitAnchor {
        &self.expected_commit
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.tag(0x40);
        writer.u64(self.state.get());
        writer.digest(&self.requirement);
        writer.u64(self.expected_version.get());
        writer.u64(self.expected_writer_epoch.get());
        writer.digest(self.expected_commit.hash());
    }
}

/// One resolved state, pinned.
///
/// It records what the resolver actually found, not what the caller hoped for: the version, the
/// writer epoch and the anchor are the resolver's answers, and [`StateResolution::seal`] compares
/// each of them with the precondition that asked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedStatePin {
    state: LogicalStateRef,
    requirement: ContentHash,
    version: StateVersion,
    writer_epoch: WriterEpoch,
    commit: StepCommitAnchor,
    representation: RepresentationId,
    representation_generation: RepresentationGeneration,
    block_replica_set_root: ContentHash,
    lease: StateReadLeaseId,
}

impl ResolvedStatePin {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn new(
        state: LogicalStateRef,
        requirement: ContentHash,
        version: StateVersion,
        writer_epoch: WriterEpoch,
        commit: StepCommitAnchor,
        representation: RepresentationId,
        representation_generation: RepresentationGeneration,
        block_replica_set_root: ContentHash,
        lease: StateReadLeaseId,
    ) -> Self {
        Self {
            state,
            requirement,
            version,
            writer_epoch,
            commit,
            representation,
            representation_generation,
            block_replica_set_root,
            lease,
        }
    }

    #[must_use]
    pub const fn state(&self) -> LogicalStateRef {
        self.state
    }

    #[must_use]
    pub const fn requirement(&self) -> &ContentHash {
        &self.requirement
    }

    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    #[must_use]
    pub const fn writer_epoch(&self) -> WriterEpoch {
        self.writer_epoch
    }

    #[must_use]
    pub const fn commit(&self) -> &StepCommitAnchor {
        &self.commit
    }

    #[must_use]
    pub const fn representation(&self) -> RepresentationId {
        self.representation
    }

    #[must_use]
    pub const fn representation_generation(&self) -> RepresentationGeneration {
        self.representation_generation
    }

    #[must_use]
    pub const fn block_replica_set_root(&self) -> &ContentHash {
        &self.block_replica_set_root
    }

    #[must_use]
    pub const fn lease(&self) -> StateReadLeaseId {
        self.lease
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.tag(0x41);
        writer.u64(self.state.get());
        writer.digest(&self.requirement);
        writer.u64(self.version.get());
        writer.u64(self.writer_epoch.get());
        writer.digest(self.commit.hash());
        writer.u64(self.representation.get());
        writer.u64(self.representation_generation.get());
        writer.digest(&self.block_replica_set_root);
        writer.u64(self.lease.get());
    }
}

/// What a resolution produced: one identity for the whole thing, and every pin.
///
/// There is no constructor besides [`Self::seal`], so a value of this type is a resolution that
/// answered every precondition exactly once and answered each one with the requirement it asked
/// for. A submit that reads no state still gets an identity, because a snapshot of nothing is a
/// snapshot and recovery must not have to tell "no state" from "did not get that far".
///
/// The snapshot hash is **computed**, never supplied: a caller-supplied identity for a set of pins
/// is a caller asserting that the set is what it says, which is the assertion the hash exists to
/// replace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateResolution {
    intent: SubmissionIntentId,
    snapshot: ContentHash,
    pins: Vec<ResolvedStatePin>,
}

impl StateResolution {
    /// Seals a resolution against the preconditions it claims to answer.
    ///
    /// The compare half of "compare and resolve". Five refusals, and each one is a way a resolver
    /// can answer a question that was not asked:
    ///
    /// - a pin for a state no precondition names,
    /// - two pins for one state,
    /// - a precondition with no pin,
    /// - a pin whose representation requirement is not the one the precondition asked for,
    /// - a pin whose version, writer epoch or commit anchor is not the exact one required.
    ///
    /// The last two are the ones that matter most: a resolver that pins *something* for every
    /// state answers the arity check and still hands the execution a representation that was
    /// resolved against a different requirement.
    pub fn seal(
        intent: SubmissionIntentId,
        preconditions: &[SubmitPrecondition],
        mut pins: Vec<ResolvedStatePin>,
    ) -> ExecutorResult<Self> {
        let mut asked: BTreeMap<u64, &SubmitPrecondition> = BTreeMap::new();
        for precondition in preconditions {
            if asked
                .insert(precondition.state().get(), precondition)
                .is_some()
            {
                return Err(ExecutorRefusal::DuplicateSubmitPrecondition {
                    state: precondition.state().get(),
                });
            }
        }

        let mut answered: BTreeSet<u64> = BTreeSet::new();
        for pin in &pins {
            let Some(precondition) = asked.get(&pin.state().get()) else {
                return Err(ExecutorRefusal::ResolutionAnsweredAnUnaskedState {
                    state: pin.state().get(),
                });
            };
            if !answered.insert(pin.state().get()) {
                return Err(ExecutorRefusal::DuplicateResolutionForState {
                    state: pin.state().get(),
                });
            }
            if &precondition.requirement != pin.requirement() {
                return Err(ExecutorRefusal::ResolutionDoesNotMatchRequirement {
                    state: pin.state().get(),
                });
            }
            if precondition.expected_version() != pin.version() {
                return Err(ExecutorRefusal::ResolutionVersionMoved {
                    state: pin.state().get(),
                    expected: precondition.expected_version().get(),
                    resolved: pin.version().get(),
                });
            }
            if precondition.expected_writer_epoch() != pin.writer_epoch() {
                return Err(ExecutorRefusal::ResolutionWriterEpochMoved {
                    state: pin.state().get(),
                    expected: precondition.expected_writer_epoch().get(),
                    resolved: pin.writer_epoch().get(),
                });
            }
            if precondition.expected_commit() != pin.commit() {
                return Err(ExecutorRefusal::ResolutionAnchorMoved {
                    state: pin.state().get(),
                });
            }
        }
        for precondition in preconditions {
            if !answered.contains(&precondition.state().get()) {
                return Err(ExecutorRefusal::PreconditionNotResolved {
                    state: precondition.state().get(),
                });
            }
        }

        pins.sort_by_key(|pin| pin.state().get());
        let mut writer = CanonicalWriter::new();
        writer.tag(0x42);
        writer.u64(intent.get());
        writer.count(preconditions.len());
        let mut ordered: Vec<&SubmitPrecondition> = preconditions.iter().collect();
        ordered.sort_by_key(|precondition| precondition.state().get());
        for precondition in ordered {
            precondition.encode(&mut writer);
        }
        writer.count(pins.len());
        for pin in &pins {
            pin.encode(&mut writer);
        }
        let snapshot = writer.finish(schema("state-resolution-snapshot", 1)?);
        Ok(Self {
            intent,
            snapshot,
            pins,
        })
    }

    #[must_use]
    pub const fn intent(&self) -> SubmissionIntentId {
        self.intent
    }

    /// The identity of the whole resolution. Computed from the preconditions and the pins.
    #[must_use]
    pub const fn snapshot(&self) -> &ContentHash {
        &self.snapshot
    }

    #[must_use]
    pub fn pins(&self) -> &[ResolvedStatePin] {
        &self.pins
    }

    /// The pin for one state, or nothing.
    #[must_use]
    pub fn pin(&self, state: LogicalStateRef) -> Option<&ResolvedStatePin> {
        self.pins.iter().find(|pin| pin.state() == state)
    }
}

/// The one thing allowed to turn a stable logical-state binding into an exact representation.
///
/// Chapter 22's signature, with this crate's types. It is a trait because the authority is the
/// lease registry and the registry is not this crate's: `tenta-state` owns representations and
/// `tenta-request-runtime` owns the journal that makes the transaction durable, and both depend on
/// this crate.
///
/// A resolver's answer is **not** trusted on arrival: [`resolve_for_submit`] re-checks it against
/// the preconditions and the intent it was asked about, so an implementation that answers with
/// somebody else's snapshot is refused by the caller rather than believed.
pub trait StateSubmitResolver: Send + Sync {
    /// Compares every precondition and pins what satisfies it, in one transaction.
    fn compare_and_resolve(
        &self,
        intent: SubmissionIntentId,
        preconditions: &[SubmitPrecondition],
    ) -> ExecutorResult<StateResolution>;
}

/// Calls a resolver and checks the answer before anything is allowed to use it.
///
/// Two properties a resolver could otherwise get wrong without anybody noticing: the resolution is
/// for **this** intent, and its snapshot is the one its own contents hash to. The second matters
/// because [`StateResolution`] can cross a process boundary as data, and a snapshot identity that
/// nobody recomputes is a label.
pub fn resolve_for_submit(
    resolver: &dyn StateSubmitResolver,
    intent: SubmissionIntentId,
    preconditions: &[SubmitPrecondition],
) -> ExecutorResult<StateResolution> {
    let resolution = resolver.compare_and_resolve(intent, preconditions)?;
    if resolution.intent() != intent {
        return Err(ExecutorRefusal::ResolutionForAnotherIntent {
            expected: intent,
            resolved: resolution.intent(),
        });
    }
    let recomputed = StateResolution::seal(intent, preconditions, resolution.pins().to_vec())?;
    if recomputed.snapshot() != resolution.snapshot() {
        return Err(ExecutorRefusal::ResolutionSnapshotIsNotItsContents {
            intent: intent.get(),
        });
    }
    Ok(resolution)
}

/// Everything one execution is authorized to do, for exactly one attempt.
///
/// There is no constructor besides [`Self::authorize`], so a value of this type is a submit whose
/// admissions cover exactly the occupied entries with `Submit` tokens, whose resolution answers
/// exactly the states the bindings own, and which declares where its publication contracts are.
///
/// Chapter 22's struct carries `&mut ExecutionContext`; this one carries the bindings by shared
/// reference instead, because there is no mutable execution context in this crate to borrow and
/// inventing one would be a type with nothing in it. The lifetime is the point either way: the
/// context borrows the bindings it was authorized against, so it cannot outlive them and cannot be
/// replayed against a different set.
#[derive(Debug)]
pub struct AuthorizedExecutionContext<'a> {
    bindings: &'a ExecutionBindings,
    intent: SubmissionIntentId,
    attempt: OperationAttemptKey,
    admissions: Vec<SlotAdmission>,
    resolution: StateResolution,
    expected_publications: ContentHash,
}

impl<'a> AuthorizedExecutionContext<'a> {
    /// Builds the context, refusing everything chapter 22 says a submit may not be.
    ///
    /// `expected_publications` is the canonical hash of the `StatePublicationContract` set the
    /// submission intent recorded for this attempt. What is checked here is that it attests to
    /// something at all — an all-zero digest is the shape a caller with no contracts to declare
    /// produces. What is *not* checked here is what is inside it: that value belongs to
    /// `tenta-request-runtime` and is settled by the `StepCommit` of `TF-P02-016`.
    pub fn authorize(
        bindings: &'a ExecutionBindings,
        intent: SubmissionIntentId,
        attempt: OperationAttemptKey,
        admissions: Vec<SlotAdmission>,
        resolution: StateResolution,
        expected_publications: ContentHash,
    ) -> ExecutorResult<Self> {
        // 1. The admissions, for the submit kind. A `Bind` token here is a token for the operation
        //    that already happened.
        bindings.admit_admissions_of_kind(&admissions, SlotOperationKind::Submit)?;

        // 2. The resolution is this attempt's.
        if resolution.intent() != intent {
            return Err(ExecutorRefusal::ResolutionForAnotherIntent {
                expected: intent,
                resolved: resolution.intent(),
            });
        }

        // 3. Every resolved state is owned by a slot these bindings occupy, and every state a slot
        //    owns is resolved. The first half is what "nothing can be resolved from a `Vacant`"
        //    means when it is a check rather than a sentence: a pin for a state no occupied slot
        //    names has no owner in this batch. The second half is chapter 22's "each submit
        //    resolves the exact requirement" — a bound state with no pin is a state the execution
        //    would read at whatever version it happened to find.
        let mut owned: BTreeSet<u64> = BTreeSet::new();
        for slot in bindings.request_slots() {
            for state in slot.states() {
                owned.insert(state.state().get());
            }
        }
        for pin in resolution.pins() {
            if !owned.contains(&pin.state().get()) {
                return Err(ExecutorRefusal::ResolvedStateHasNoOwner {
                    state: pin.state().get(),
                });
            }
        }
        for state in &owned {
            if !resolution
                .pins()
                .iter()
                .any(|pin| pin.state().get() == *state)
            {
                return Err(ExecutorRefusal::BoundStateNotResolved { state: *state });
            }
        }

        // 4. The publication contracts were declared.
        if expected_publications.digest() == &[0_u8; 32] {
            return Err(ExecutorRefusal::PublicationContractsNotDeclared);
        }

        Ok(Self {
            bindings,
            intent,
            attempt,
            admissions,
            resolution,
            expected_publications,
        })
    }

    #[must_use]
    pub const fn bindings(&self) -> &ExecutionBindings {
        self.bindings
    }

    #[must_use]
    pub const fn intent(&self) -> SubmissionIntentId {
        self.intent
    }

    #[must_use]
    pub const fn attempt(&self) -> &OperationAttemptKey {
        &self.attempt
    }

    /// The submit tokens. Read, never retained past the execution that consumed them.
    #[must_use]
    pub fn admissions(&self) -> &[SlotAdmission] {
        &self.admissions
    }

    #[must_use]
    pub const fn resolution(&self) -> &StateResolution {
        &self.resolution
    }

    /// The canonical hash of the publication contract set this attempt recorded.
    #[must_use]
    pub const fn expected_publications(&self) -> &ContentHash {
        &self.expected_publications
    }
}

/// What an execution hands the dispatch path.
///
/// Chapter 22 (`ARCHITECTURE.md:2816`) names the three things a command submission carries and
/// says the callback returns them unchanged. [`Self::accept_callback`] is that sentence: a callback
/// that comes back with a different intent, attempt or snapshot is refused, and refused *by
/// comparison* rather than by a backend promising it did not change them.
#[derive(Clone, Debug)]
pub struct AuthorizedSubmission {
    intent: SubmissionIntentId,
    attempt: OperationAttemptKey,
    snapshot: ContentHash,
    epoch: PlanEpoch,
    generation: BindingGeneration,
    expected_publications: ContentHash,
    active_mask: Vec<bool>,
    permutation: Vec<u32>,
    leases: Vec<StateReadLeaseId>,
    associations: Arc<BindingAssociationHolder>,
}

impl PartialEq for AuthorizedSubmission {
    fn eq(&self, other: &Self) -> bool {
        self.intent == other.intent
            && self.attempt == other.attempt
            && self.snapshot == other.snapshot
            && self.epoch == other.epoch
            && self.generation == other.generation
            && self.expected_publications == other.expected_publications
            && self.active_mask == other.active_mask
            && self.permutation == other.permutation
            && self.leases == other.leases
            && Arc::ptr_eq(&self.associations, &other.associations)
    }
}

impl Eq for AuthorizedSubmission {}

impl AuthorizedSubmission {
    pub(crate) fn build(
        context: &AuthorizedExecutionContext<'_>,
        epoch: PlanEpoch,
        generation: BindingGeneration,
        associations: Arc<BindingAssociationHolder>,
    ) -> Self {
        Self {
            intent: context.intent(),
            attempt: context.attempt().clone(),
            snapshot: context.resolution().snapshot().clone(),
            epoch,
            generation,
            expected_publications: context.expected_publications().clone(),
            active_mask: context.bindings().batch_index().active_mask(),
            permutation: context.bindings().batch_index().permutation(),
            leases: context
                .resolution()
                .pins()
                .iter()
                .map(ResolvedStatePin::lease)
                .collect(),
            associations,
        }
    }

    #[cfg(test)]
    pub(crate) fn association_weak_for_test(&self) -> Weak<BindingAssociationHolder> {
        Arc::downgrade(&self.associations)
    }

    #[must_use]
    pub const fn intent(&self) -> SubmissionIntentId {
        self.intent
    }

    #[must_use]
    pub const fn attempt(&self) -> &OperationAttemptKey {
        &self.attempt
    }

    #[must_use]
    pub const fn snapshot(&self) -> &ContentHash {
        &self.snapshot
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
    pub const fn expected_publications(&self) -> &ContentHash {
        &self.expected_publications
    }

    /// The active mask, taken from the batch index and from nowhere else.
    #[must_use]
    pub fn active_mask(&self) -> &[bool] {
        &self.active_mask
    }

    #[must_use]
    pub fn permutation(&self) -> &[u32] {
        &self.permutation
    }

    /// Every state read lease this submit holds, so nothing is released without a proof naming it.
    #[must_use]
    pub fn leases(&self) -> &[StateReadLeaseId] {
        &self.leases
    }

    /// Checks a backend's callback against what it was given.
    pub fn accept_callback(
        &self,
        intent: SubmissionIntentId,
        attempt: &OperationAttemptKey,
        snapshot: &ContentHash,
    ) -> ExecutorResult<()> {
        if intent != self.intent || attempt != &self.attempt || snapshot != &self.snapshot {
            return Err(ExecutorRefusal::CallbackDoesNotMatchSubmission {
                intent: self.intent,
            });
        }
        Ok(())
    }
}
