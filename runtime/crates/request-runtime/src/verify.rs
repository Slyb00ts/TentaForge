// =============================================================================
// File: verify.rs
// Description: The checks that turn a well-formed commit into a true one.
// Access: verify(commit, descriptor, &view) -> VerifiedStepCommit
// =============================================================================

//! Sealing a [`StepCommit`] makes it well formed. Verifying it makes it true, and the difference is
//! everything this module does: an anchor is checked against the head that exists, a durability
//! class against the one the request was admitted under, an expected publication list against the
//! submission intent that was made durable before the step ran.
//!
//! The result is a [`VerifiedStepCommit`], and [`crate::store::StepCommitStore::commit`] takes
//! nothing else. That is the point of the type: there is no path that writes a commit which was not
//! checked, because the store's signature will not accept one.
//!
//! The order of the checks is not arbitrary. Everything that can be decided from the envelope alone
//! is decided first, so a malformed commit is refused without consulting the store at all; then the
//! anchor, because a commit against the wrong head is not worth checking further; then the
//! contracts. Every check has its own refusal, because "rejected" is not something an operator can
//! act on.

use crate::canonical::{CanonicalWriter, schema};
use crate::commit::{CommittedSafePoint, StepCommit};
use crate::error::{StepCommitRefusal, StepCommitResult};
use crate::identity::{OutputSequence, StatefulWorkloadKind, StepCommitAnchor, StepCommitId};
use crate::payload::{ListRule, ListSubject, OutputRule, PayloadVariant, StepPositionAdvance};
use crate::publication::StatePublicationContract;
use crate::resume::{CanonicalResumeDescriptor, ResumeCheckpointPayload};
use std::collections::{BTreeMap, BTreeSet};
use tenta_core_types::{
    ContentHash, PlanEpoch, RequestId, StateVersion, StepDurabilityClass, StepId,
};
use tenta_state::encoding::StateNumericalFingerprint;
use tenta_state::identity::StateId;

/// What a step said it would publish, made durable before the step ran.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubmissionIntent {
    request: RequestId,
    step: StepId,
    /// The plan epoch the attempt was resolved under. A commit written under a different one was
    /// not the attempt this record authorises, which is invariant 26 seen from the store's side.
    plan_epoch: PlanEpoch,
    expected_state_publications: Vec<StatePublicationContract>,
    canonical_hash: ContentHash,
}

impl SubmissionIntent {
    /// Records an intent, in canonical order.
    pub fn record(
        request: RequestId,
        step: StepId,
        plan_epoch: PlanEpoch,
        mut expected_state_publications: Vec<StatePublicationContract>,
    ) -> StepCommitResult<Self> {
        expected_state_publications.sort_by_key(StatePublicationContract::state);
        let canonical_hash = contracts_hash(&expected_state_publications)?;
        Ok(Self {
            request,
            step,
            plan_epoch,
            expected_state_publications,
            canonical_hash,
        })
    }

    /// The epoch the attempt was resolved under.
    #[must_use]
    pub const fn plan_epoch(&self) -> PlanEpoch {
        self.plan_epoch
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn step(&self) -> StepId {
        self.step
    }

    #[must_use]
    pub fn expected_state_publications(&self) -> &[StatePublicationContract] {
        &self.expected_state_publications
    }

    /// The hash the commit's own expected list has to reproduce.
    #[must_use]
    pub const fn canonical_hash(&self) -> &ContentHash {
        &self.canonical_hash
    }
}

/// The canonical hash of a contract list. Bit-for-bit comparison, done once.
pub(crate) fn contracts_hash(
    contracts: &[StatePublicationContract],
) -> StepCommitResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text("expected-state-publications");
    writer.list(contracts.len());
    for contract in contracts {
        contract.write_canonical(&mut writer);
    }
    writer.hash(schema("expected-state-publications", 1)?)
}

/// The head of a request, as the store holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadRecord {
    commit: StepCommitId,
    commit_hash: ContentHash,
    step: StepId,
    workload: StatefulWorkloadKind,
    resume_descriptor: ContentHash,
    state_versions: Vec<(StateId, StateVersion)>,
}

impl HeadRecord {
    #[must_use]
    pub const fn new(
        commit: StepCommitId,
        commit_hash: ContentHash,
        step: StepId,
        workload: StatefulWorkloadKind,
        resume_descriptor: ContentHash,
        state_versions: Vec<(StateId, StateVersion)>,
    ) -> Self {
        Self {
            commit,
            commit_hash,
            step,
            workload,
            resume_descriptor,
            state_versions,
        }
    }

    #[must_use]
    pub const fn commit(&self) -> StepCommitId {
        self.commit
    }

    #[must_use]
    pub const fn commit_hash(&self) -> &ContentHash {
        &self.commit_hash
    }

    #[must_use]
    pub const fn step(&self) -> StepId {
        self.step
    }

    #[must_use]
    pub const fn workload(&self) -> StatefulWorkloadKind {
        self.workload
    }

    #[must_use]
    pub const fn resume_descriptor(&self) -> &ContentHash {
        &self.resume_descriptor
    }

    #[must_use]
    pub fn state_versions(&self) -> &[(StateId, StateVersion)] {
        &self.state_versions
    }

    /// The anchor a commit following this head has to carry.
    #[must_use]
    pub fn anchor(&self) -> StepCommitAnchor {
        StepCommitAnchor::Previous {
            commit: self.commit,
            commit_hash: self.commit_hash.clone(),
        }
    }
}

/// Everything the verifier needs to know about the world, from the store and nowhere else.
#[derive(Clone, Copy, Debug)]
pub struct RequestView<'a> {
    pub request: RequestId,
    /// The class pinned at admission. Read from the request record, never from the commit.
    pub durability: StepDurabilityClass,
    /// The immutable genesis record's hash: admission, model snapshot and request input.
    pub genesis_hash: &'a ContentHash,
    pub head: Option<&'a HeadRecord>,
    pub intent: Option<&'a SubmissionIntent>,
    /// The states that have a writer in flight right now.
    pub writers_in_flight: &'a BTreeSet<u64>,
    /// The active numerical representation root of every state of this request, as the store holds
    /// it. A maintenance transition's source is compared against this, which is the compare half of
    /// the source compare-and-swap.
    pub representations: &'a BTreeMap<u64, crate::store::ActiveRepresentation>,
    pub committed_through: Option<OutputSequence>,
}

/// A commit that passed every check.
///
/// [`crate::store::StepCommitStore::commit`] takes one of these and nothing else, so there is no
/// path that stores an unverified commit.
#[derive(Debug)]
pub struct VerifiedStepCommit {
    commit: StepCommit,
    descriptor: CanonicalResumeDescriptor,
}

impl VerifiedStepCommit {
    #[must_use]
    pub const fn commit(&self) -> &StepCommit {
        &self.commit
    }

    #[must_use]
    pub const fn descriptor(&self) -> &CanonicalResumeDescriptor {
        &self.descriptor
    }

    /// Unwraps back to the commit. For the store, which owns what it writes.
    #[must_use]
    pub fn into_parts(self) -> (StepCommit, CanonicalResumeDescriptor) {
        (self.commit, self.descriptor)
    }
}

/// The fingerprint a safe point has to carry, computed from what the commit says it did.
///
/// A restatement rather than a new fact — which is exactly why it is worth recomputing: recovery
/// reads the safe point alone, and a fingerprint nobody checks is a field that drifts.
pub fn expected_fingerprint(
    lineages: &[(StateId, tenta_state::encoding::NumericalLineageRoot)],
) -> StepCommitResult<StateNumericalFingerprint> {
    let mut writer = CanonicalWriter::new();
    writer.text("step-commit-state-fingerprint");
    writer.list(lineages.len());
    for (state, root) in lineages {
        writer.u64(state.get());
        writer.digest(root.hash());
    }
    Ok(StateNumericalFingerprint::from_hash(
        writer.hash(schema("step-commit-state-fingerprint", 1)?)?,
    ))
}

/// Turns a sealed commit into a verified one, or says why not.
pub fn verify(
    commit: StepCommit,
    descriptor: CanonicalResumeDescriptor,
    view: &RequestView<'_>,
) -> StepCommitResult<VerifiedStepCommit> {
    check_conflict_table(&commit)?;
    check_safe_point_identity(&commit, &descriptor)?;
    check_anchor(&commit, view)?;
    check_durability(&commit, view)?;
    check_publications(&commit, view)?;
    check_safe_point_contents(&commit, view)?;
    check_maintenance(&commit, view)?;
    check_resume_chain(&descriptor, &commit)?;
    check_outbox(&commit, view)?;
    Ok(VerifiedStepCommit { commit, descriptor })
}

/// The normative table, read rather than restated.
fn check_conflict_table(commit: &StepCommit) -> StepCommitResult<()> {
    let variant = commit.payload().variant();
    let rules = variant.rules();

    if commit.safe_point().position_advance() != rules.position_advance {
        return Err(StepCommitRefusal::PositionAdvanceMismatch {
            variant,
            expected: rules.position_advance,
            found: commit.safe_point().position_advance(),
        });
    }
    check_list(
        variant,
        ListSubject::ActualPublications,
        rules.state_publications,
        commit.state_publications().len(),
    )?;
    check_list(
        variant,
        ListSubject::ExpectedPublications,
        rules.state_publications,
        commit.expected_state_publications().len(),
    )?;
    let transitions = commit
        .payload()
        .maintenance()
        .map_or(0, |payload| payload.transitions().len());
    check_list(
        variant,
        ListSubject::Transitions,
        rules.transitions,
        transitions,
    )?;
    if matches!(rules.output, OutputRule::AlwaysAbsent) && commit.output().is_some() {
        return Err(StepCommitRefusal::OutputForbidden { variant });
    }
    Ok(())
}

fn check_list(
    variant: PayloadVariant,
    list: ListSubject,
    rule: ListRule,
    count: usize,
) -> StepCommitResult<()> {
    match rule {
        ListRule::Allowed => Ok(()),
        ListRule::Forbidden if count == 0 => Ok(()),
        ListRule::Forbidden => Err(StepCommitRefusal::ListForbidden { variant, list }),
        ListRule::RequiredNonEmpty if count > 0 => Ok(()),
        ListRule::RequiredNonEmpty => Err(StepCommitRefusal::ListRequired { variant, list }),
    }
}

/// The safe point belongs to this commit, and the descriptor is the one it points at.
fn check_safe_point_identity(
    commit: &StepCommit,
    descriptor: &CanonicalResumeDescriptor,
) -> StepCommitResult<()> {
    let point = commit.safe_point();
    if point.request() != commit.request() || point.step() != commit.step() {
        return Err(StepCommitRefusal::SafePointIsForAnotherStep {
            commit_request: commit.request(),
            commit_step: commit.step(),
            point_request: point.request(),
            point_step: point.step(),
        });
    }
    if descriptor.request() != commit.request() || descriptor.step() != commit.step() {
        return Err(StepCommitRefusal::SafePointIsForAnotherStep {
            commit_request: commit.request(),
            commit_step: commit.step(),
            point_request: descriptor.request(),
            point_step: descriptor.step(),
        });
    }
    if !crate::address::addresses(point.resume_descriptor(), descriptor)? {
        return Err(StepCommitRefusal::SafePointResumeMismatch);
    }
    // A workload payload's safe point names that workload. A maintenance one names the workload it
    // is suspended between, which is checked against the head further down.
    if let Some(workload) = commit.payload().variant().workload()
        && (point.workload() != workload || descriptor.workload() != workload)
    {
        return Err(StepCommitRefusal::SafePointWorkloadMismatch {
            payload: workload,
            point: point.workload(),
        });
    }
    Ok(())
}

fn check_anchor(commit: &StepCommit, view: &RequestView<'_>) -> StepCommitResult<()> {
    check_anchor_against_head(
        commit.expected_previous_commit(),
        view.request,
        view.genesis_hash,
        view.head,
    )
}

/// The anchor-legality rule of ARCH-STEP-COMMIT, written once.
///
/// `Genesis` is legal only when the request has no head yet and the genesis hash is the one the
/// admission record fixed; `Previous` is legal only when both the identifier and the hash name the
/// current head. Two commit kinds anchor against the same head — a [`StepCommit`] and a
/// [`crate::durability::DurabilityTransitionCommit`] — and they call this rather than each deriving
/// the rule again, because a rule kept in two places is a rule that will be changed in one.
pub(crate) fn check_anchor_against_head(
    anchor: &StepCommitAnchor,
    request: RequestId,
    genesis_hash: &ContentHash,
    head: Option<&HeadRecord>,
) -> StepCommitResult<()> {
    match anchor {
        StepCommitAnchor::Genesis {
            request: named,
            genesis_hash: named_hash,
        } => {
            if let Some(head) = head {
                return Err(StepCommitRefusal::GenesisWithExistingHead {
                    head: head.commit(),
                });
            }
            if *named != request {
                return Err(StepCommitRefusal::GenesisForAnotherRequest {
                    expected: request,
                    found: *named,
                });
            }
            if named_hash != genesis_hash {
                return Err(StepCommitRefusal::GenesisHashMismatch);
            }
            Ok(())
        }
        StepCommitAnchor::Previous {
            commit: named,
            commit_hash,
        } => {
            let Some(head) = head else {
                return Err(StepCommitRefusal::PreviousAnchorWithoutHead);
            };
            // **a flush is a request's last commit** (owner decision of 2026-11-20): nothing anchors to one
            if head.workload() == crate::identity::StatefulWorkloadKind::Flush {
                return Err(StepCommitRefusal::CommitAfterFlush {
                    flush: head.commit(),
                });
            }
            if *named != head.commit() {
                return Err(StepCommitRefusal::AnchorIsNotHead {
                    expected: head.commit(),
                    found: *named,
                });
            }
            // Both halves. The identifier alone would let a commit anchor to a head whose body was
            // replaced, which is the case the card names.
            if commit_hash != head.commit_hash() {
                return Err(StepCommitRefusal::AnchorHashMismatch { commit: *named });
            }
            Ok(())
        }
    }
}

fn check_durability(commit: &StepCommit, view: &RequestView<'_>) -> StepCommitResult<()> {
    if commit.durability() != view.durability {
        return Err(StepCommitRefusal::DurabilityClassMismatch {
            pinned: view.durability,
            declared: commit.durability(),
        });
    }
    Ok(())
}

fn check_publications(commit: &StepCommit, view: &RequestView<'_>) -> StepCommitResult<()> {
    if commit.payload().variant() == PayloadVariant::StateMaintenance {
        return Ok(());
    }
    let Some(intent) = view.intent else {
        return Err(StepCommitRefusal::NoSubmissionIntent {
            request: commit.request(),
            step: commit.step(),
        });
    };
    if intent.request() != commit.request() || intent.step() != commit.step() {
        return Err(StepCommitRefusal::NoSubmissionIntent {
            request: commit.request(),
            step: commit.step(),
        });
    }
    // The epoch the durable intent was resolved under is the epoch the commit has to be written
    // under. Invariant 26: an executable runs only the published plan epoch, and a commit written
    // under another one belongs to an attempt this record does not authorise.
    if commit.plan_epoch() != intent.plan_epoch() {
        return Err(StepCommitRefusal::CommitPlanEpochDoesNotMatchIntent {
            request: commit.request(),
            step: commit.step(),
            intent: intent.plan_epoch(),
            commit: commit.plan_epoch(),
        });
    }
    // Bit for bit, through one canonical hash of the whole list.
    if &contracts_hash(commit.expected_state_publications())? != intent.canonical_hash() {
        return Err(StepCommitRefusal::ExpectedPublicationsDoNotMatchIntent);
    }

    // One result per contract, and no result without one. Both lists are sorted by state, so this
    // is a merge rather than a search.
    let mut results = commit.state_publications().iter();
    let mut result = results.next();
    for contract in commit.expected_state_publications() {
        let Some(current) = result else {
            return Err(StepCommitRefusal::MissingPublicationResult {
                state: contract.state(),
            });
        };
        if current.state() != contract.state() {
            return Err(StepCommitRefusal::MissingPublicationResult {
                state: contract.state(),
            });
        }
        contract.satisfied_by(current)?;
        result = results.next();
    }
    if let Some(extra) = result {
        return Err(StepCommitRefusal::UnexpectedPublicationResult {
            state: extra.state(),
        });
    }

    // Every published state has a way back.
    let recoverable: BTreeSet<u64> = commit
        .state_recovery()
        .iter()
        .map(|record| record.state().get())
        .collect();
    for publication in commit.state_publications() {
        if !recoverable.contains(&publication.state().get()) {
            return Err(StepCommitRefusal::MissingRecoveryRecord {
                state: publication.state(),
            });
        }
    }
    Ok(())
}

/// The safe point restates the commit exactly.
fn check_safe_point_contents(commit: &StepCommit, view: &RequestView<'_>) -> StepCommitResult<()> {
    let point = commit.safe_point();
    match commit.payload().variant() {
        PayloadVariant::StateMaintenance => check_maintenance_safe_point(commit, point, view)?,
        _ => check_workload_safe_point(commit, point)?,
    }
    let expected = expected_fingerprint(point.numerical_lineages())?;
    if &expected != point.state_fingerprint() {
        return Err(StepCommitRefusal::SafePointFingerprintMismatch);
    }
    Ok(())
}

fn check_workload_safe_point(
    commit: &StepCommit,
    point: &CommittedSafePoint,
) -> StepCommitResult<()> {
    // Unconditional. A length mismatch is a refusal whether or not a state can be named for it:
    // a safe point carrying lineage roots for a commit that published nothing is precisely the
    // case where no state can be named, and it is the case a conditional refusal let through.
    if point.logical_state_versions().len() != commit.state_publications().len() {
        return Err(StepCommitRefusal::SafePointStateSetSizeMismatch {
            subject: "logical state versions",
            expected: commit.state_publications().len(),
            found: point.logical_state_versions().len(),
        });
    }
    if point.numerical_lineages().len() != commit.state_publications().len() {
        return Err(StepCommitRefusal::SafePointStateSetSizeMismatch {
            subject: "numerical lineages",
            expected: commit.state_publications().len(),
            found: point.numerical_lineages().len(),
        });
    }
    for (publication, ((version_state, version), (lineage_state, lineage))) in
        commit.state_publications().iter().zip(
            point
                .logical_state_versions()
                .iter()
                .zip(point.numerical_lineages()),
        )
    {
        if publication.state() != *version_state || publication.state() != *lineage_state {
            return Err(StepCommitRefusal::SafePointStateSetMismatch {
                state: publication.state(),
            });
        }
        if publication.published_version() != *version {
            return Err(StepCommitRefusal::SafePointVersionMismatch {
                state: publication.state(),
                published: publication.published_version(),
                point: *version,
            });
        }
        if publication.numerical_lineage_root() != lineage {
            return Err(StepCommitRefusal::SafePointLineageMismatch {
                state: publication.state(),
            });
        }
    }
    Ok(())
}

/// A maintenance safe point publishes no version, so it restates the head's versions and the
/// transitions' target lineage roots.
fn check_maintenance_safe_point(
    commit: &StepCommit,
    point: &CommittedSafePoint,
    view: &RequestView<'_>,
) -> StepCommitResult<()> {
    let Some(head) = view.head else {
        return Err(StepCommitRefusal::PreviousAnchorWithoutHead);
    };
    if point.workload() != head.workload() {
        return Err(StepCommitRefusal::SafePointWorkloadMismatch {
            payload: head.workload(),
            point: point.workload(),
        });
    }
    if point.logical_state_versions() != head.state_versions() {
        if let Some((state, _)) = point
            .logical_state_versions()
            .iter()
            .chain(head.state_versions())
            .next()
        {
            return Err(StepCommitRefusal::SafePointStateSetMismatch { state: *state });
        }
        return Err(StepCommitRefusal::SafePointStateSetSizeMismatch {
            subject: "logical state versions",
            expected: head.state_versions().len(),
            found: point.logical_state_versions().len(),
        });
    }
    let Some(payload) = commit.payload().maintenance() else {
        return Err(StepCommitRefusal::MaintenanceWithoutTransitions);
    };
    if payload.transitions().len() != point.numerical_lineages().len() {
        if let Some(transition) = payload.transitions().first() {
            return Err(StepCommitRefusal::SafePointStateSetMismatch {
                state: *transition.state(),
            });
        }
        return Err(StepCommitRefusal::SafePointStateSetSizeMismatch {
            subject: "numerical lineages",
            expected: payload.transitions().len(),
            found: point.numerical_lineages().len(),
        });
    }
    for (transition, (state, lineage)) in
        payload.transitions().iter().zip(point.numerical_lineages())
    {
        if transition.state() != state {
            return Err(StepCommitRefusal::SafePointStateSetMismatch { state: *state });
        }
        if transition.target_lineage_root() != lineage {
            return Err(StepCommitRefusal::SafePointLineageMismatch { state: *state });
        }
    }
    Ok(())
}

/// Everything maintenance has to be true about the head at once.
fn check_maintenance(commit: &StepCommit, view: &RequestView<'_>) -> StepCommitResult<()> {
    let Some(payload) = commit.payload().maintenance() else {
        return Ok(());
    };
    let Some(head) = view.head else {
        return Err(StepCommitRefusal::PreviousAnchorWithoutHead);
    };
    let head_anchor = head.anchor();
    for transition in payload.transitions() {
        // The three-way equality chapter 21.2 states: the transition's source, the commit's anchor
        // and the current head are one value. All of it is checked before anything is activated.
        if transition.source_commit() != &head_anchor
            || commit.expected_previous_commit() != &head_anchor
        {
            return Err(StepCommitRefusal::MaintenanceSourceCommitMismatch {
                state: *transition.state(),
            });
        }
        if view.writers_in_flight.contains(&transition.state().get()) {
            return Err(StepCommitRefusal::MaintenanceWriterInFlight {
                state: *transition.state(),
            });
        }
        // The source compare-and-swap, inside the same transaction as everything else. A transition
        // prepared against a representation an append has since replaced aborts the whole
        // maintenance; it is never rebased onto the new source.
        let Some(active) = view.representations.get(&transition.state().get()) else {
            return Err(StepCommitRefusal::MaintenanceSourceNotActive {
                state: *transition.state(),
                expected: transition.source().expected_version(),
                active: None,
            });
        };
        if transition.source().expected_version() != active.version() {
            return Err(StepCommitRefusal::MaintenanceSourceNotActive {
                state: *transition.state(),
                expected: transition.source().expected_version(),
                active: Some(active.version()),
            });
        }
        if transition.source_writer_epoch() != &active.writer_epoch() {
            return Err(StepCommitRefusal::MaintenanceSourceWriterEpochMoved {
                state: *transition.state(),
                expected: *transition.source_writer_epoch(),
                active: active.writer_epoch(),
            });
        }
    }
    // The descriptor and the payload have to defer to the same thing, and that thing has to be the
    // head's descriptor.
    if payload.unchanged_workload_resume().hash() != head.resume_descriptor() {
        return Err(StepCommitRefusal::ResumeChainBroken);
    }
    Ok(())
}

/// The descriptor's own deferral, checked against the payload's.
fn check_resume_chain(
    descriptor: &CanonicalResumeDescriptor,
    commit: &StepCommit,
) -> StepCommitResult<()> {
    let Some(payload) = commit.payload().maintenance() else {
        return Ok(());
    };
    let ResumeCheckpointPayload::StateMaintenance {
        unchanged_workload_resume,
    } = descriptor.checkpoints()
    else {
        return Err(StepCommitRefusal::MaintenanceResumePayloadMismatch);
    };
    if unchanged_workload_resume != payload.unchanged_workload_resume() {
        return Err(StepCommitRefusal::MaintenanceResumePayloadMismatch);
    }
    Ok(())
}

fn check_outbox(commit: &StepCommit, view: &RequestView<'_>) -> StepCommitResult<()> {
    let Some(record) = commit.output() else {
        return Ok(());
    };
    if record.request() != commit.request() {
        return Err(StepCommitRefusal::GenesisForAnotherRequest {
            expected: commit.request(),
            found: record.request(),
        });
    }
    record.follows(view.committed_through)
}

/// The position advance a variant declares, for a caller building a safe point.
#[must_use]
pub const fn position_advance_for(variant: PayloadVariant) -> StepPositionAdvance {
    variant.rules().position_advance
}
