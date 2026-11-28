// =============================================================================
// File: commit.rs
// Description: The envelope: one transaction for decode, prefill, solver and maintenance.
// Example: StepCommit::seal(draft)?
// =============================================================================

//! One envelope, four payloads, and a checksum over everything but itself.
//!
//! [`StepCommit`] is built through [`StepCommitDraft`] and sealed. Sealing is not a formality: it
//! sorts the three lists canonically, refuses a duplicate state in any of them, and computes the
//! checksum over the whole canonical body. A commit that exists is a commit whose lists are in
//! order, because there is no other way to make one.
//!
//! What sealing does **not** do is check the commit against the world. Whether the anchor names the
//! current head, whether the expected publications match a durable submission intent, whether the
//! declared durability is the request's — those need the store, and they live in
//! [`crate::verify`]. The split is deliberate: a sealed commit is a well-formed statement, and a
//! verified one is a true statement.

use crate::canonical::{CanonicalWriter, schema};
use crate::consumption::ConsumedAdmission;
use crate::error::{StepCommitRefusal, StepCommitResult};
use crate::identity::{StatefulWorkloadKind, StepCommitAnchor, StepCommitId};
use crate::outbox::StepOutboxRecord;
use crate::payload::{ListSubject, StepCommitPayload, StepPositionAdvance};
use crate::publication::{
    CommittedStatePublication, StatePublicationContract, StateRecoveryRecord,
};
use crate::resume::CanonicalResumeDescriptor;
use tenta_core_types::ContentAddress;
use tenta_core_types::{
    ContentHash, PlanEpoch, RequestId, StateVersion, StepDurabilityClass, StepId,
};
use tenta_state::encoding::{NumericalLineageRoot, StateNumericalFingerprint};
use tenta_state::identity::StateId;

/// The point work may be resumed from.
///
/// Everything here is a restatement of something in the commit, and that is the point: recovery
/// reads the safe point alone, so anything the safe point does not say is something recovery cannot
/// know. The verifier's job is to make sure the restatement is exact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommittedSafePoint {
    request: RequestId,
    step: StepId,
    workload: StatefulWorkloadKind,
    logical_state_versions: Vec<(StateId, StateVersion)>,
    numerical_lineages: Vec<(StateId, NumericalLineageRoot)>,
    state_fingerprint: StateNumericalFingerprint,
    position_advance: StepPositionAdvance,
    resume_descriptor: ContentAddress<CanonicalResumeDescriptor>,
}

impl CommittedSafePoint {
    /// Builds a safe point, sorting both lists and refusing a duplicate state in either.
    ///
    /// Eight arguments, and the lint is allowed rather than satisfied: every one of them is
    /// something recovery reads, and folding some into a struct would make it possible to build
    /// that struct with a field missing — which is the shape a safe point exists to refuse.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        request: RequestId,
        step: StepId,
        workload: StatefulWorkloadKind,
        mut logical_state_versions: Vec<(StateId, StateVersion)>,
        mut numerical_lineages: Vec<(StateId, NumericalLineageRoot)>,
        state_fingerprint: StateNumericalFingerprint,
        position_advance: StepPositionAdvance,
        resume_descriptor: ContentAddress<CanonicalResumeDescriptor>,
    ) -> StepCommitResult<Self> {
        logical_state_versions.sort_by_key(|(state, _)| state.get());
        numerical_lineages.sort_by_key(|(state, _)| state.get());
        for pair in logical_state_versions.windows(2) {
            let [(left, _), (right, _)] = pair else {
                continue;
            };
            if left == right {
                return Err(StepCommitRefusal::DuplicateStateInList {
                    list: ListSubject::ActualPublications,
                    state: *left,
                });
            }
        }
        for pair in numerical_lineages.windows(2) {
            let [(left, _), (right, _)] = pair else {
                continue;
            };
            if left == right {
                return Err(StepCommitRefusal::DuplicateStateInList {
                    list: ListSubject::ActualPublications,
                    state: *left,
                });
            }
        }
        Ok(Self {
            request,
            step,
            workload,
            logical_state_versions,
            numerical_lineages,
            state_fingerprint,
            position_advance,
            resume_descriptor,
        })
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn step(&self) -> StepId {
        self.step
    }

    /// The workload this point resumes into.
    ///
    /// For a maintenance commit this stays the kind of the workload that is suspended, because
    /// nobody resumes into maintenance.
    #[must_use]
    pub const fn workload(&self) -> StatefulWorkloadKind {
        self.workload
    }

    #[must_use]
    pub fn logical_state_versions(&self) -> &[(StateId, StateVersion)] {
        &self.logical_state_versions
    }

    #[must_use]
    pub fn numerical_lineages(&self) -> &[(StateId, NumericalLineageRoot)] {
        &self.numerical_lineages
    }

    #[must_use]
    pub const fn state_fingerprint(&self) -> &StateNumericalFingerprint {
        &self.state_fingerprint
    }

    #[must_use]
    pub const fn position_advance(&self) -> StepPositionAdvance {
        self.position_advance
    }

    #[must_use]
    pub const fn resume_descriptor(&self) -> &ContentAddress<CanonicalResumeDescriptor> {
        &self.resume_descriptor
    }

    pub(crate) fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("committed-safe-point");
        writer.u64(self.request.get());
        writer.u64(self.step.get());
        writer.u32(self.workload.code());
        writer.list(self.logical_state_versions.len());
        for (state, version) in &self.logical_state_versions {
            writer.u64(state.get());
            writer.u64(version.get());
        }
        writer.list(self.numerical_lineages.len());
        for (state, lineage) in &self.numerical_lineages {
            writer.u64(state.get());
            writer.digest(lineage.hash());
        }
        writer.digest(self.state_fingerprint.hash());
        writer.u32(self.position_advance.code());
        writer.digest(self.resume_descriptor.hash());
    }
}

/// Everything a commit needs, before it is sealed.
///
/// A struct rather than a builder, so a field cannot be left unset: every one of them has to be
/// written at the call site, and adding a field to the envelope breaks every construction until it
/// is given a value.
#[derive(Clone, Debug)]
pub struct StepCommitDraft {
    pub request: RequestId,
    pub step: StepId,
    pub idempotency_key: StepCommitId,
    pub expected_previous_commit: StepCommitAnchor,
    pub plan_epoch: PlanEpoch,
    pub durability: StepDurabilityClass,
    pub authorization: ConsumedAdmission,
    pub safe_point: CommittedSafePoint,
    pub payload: StepCommitPayload,
    pub expected_state_publications: Vec<StatePublicationContract>,
    pub state_publications: Vec<CommittedStatePublication>,
    pub state_recovery: Vec<StateRecoveryRecord>,
    pub output: Option<StepOutboxRecord>,
}

/// One transaction of a stateful step.
///
/// Sealed: the lists are canonically ordered, no list holds a state twice, and the checksum covers
/// the whole body except itself.
#[derive(Debug)]
pub struct StepCommit {
    request: RequestId,
    step: StepId,
    idempotency_key: StepCommitId,
    expected_previous_commit: StepCommitAnchor,
    plan_epoch: PlanEpoch,
    durability: StepDurabilityClass,
    authorization: ConsumedAdmission,
    safe_point: CommittedSafePoint,
    payload: StepCommitPayload,
    expected_state_publications: Vec<StatePublicationContract>,
    state_publications: Vec<CommittedStatePublication>,
    state_recovery: Vec<StateRecoveryRecord>,
    output: Option<StepOutboxRecord>,
    checksum: ContentHash,
}

impl StepCommit {
    /// Seals a draft into a commit.
    ///
    /// Canonical order is imposed rather than demanded: a caller that assembled its lists in a
    /// different order gets the same commit and the same checksum, which is what makes the checksum
    /// a statement about content instead of about assembly order.
    pub fn seal(draft: StepCommitDraft) -> StepCommitResult<Self> {
        let StepCommitDraft {
            request,
            step,
            idempotency_key,
            expected_previous_commit,
            plan_epoch,
            durability,
            authorization,
            safe_point,
            payload,
            mut expected_state_publications,
            mut state_publications,
            mut state_recovery,
            output,
        } = draft;

        expected_state_publications.sort_by_key(StatePublicationContract::state);
        state_publications.sort_by_key(CommittedStatePublication::state);
        state_recovery.sort_by_key(StateRecoveryRecord::state);
        Self::refuse_duplicates(
            ListSubject::ExpectedPublications,
            expected_state_publications
                .iter()
                .map(StatePublicationContract::state),
        )?;
        Self::refuse_duplicates(
            ListSubject::ActualPublications,
            state_publications
                .iter()
                .map(CommittedStatePublication::state),
        )?;

        let mut writer = CanonicalWriter::new();
        Self::write_body(
            request,
            step,
            idempotency_key,
            &expected_previous_commit,
            plan_epoch,
            durability,
            &authorization,
            &safe_point,
            &payload,
            &expected_state_publications,
            &state_publications,
            &state_recovery,
            output.as_ref(),
            &mut writer,
        );
        let checksum = writer.hash(schema("step-commit", 1)?)?;

        Ok(Self {
            request,
            step,
            idempotency_key,
            expected_previous_commit,
            plan_epoch,
            durability,
            authorization,
            safe_point,
            payload,
            expected_state_publications,
            state_publications,
            state_recovery,
            output,
            checksum,
        })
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
    pub const fn idempotency_key(&self) -> StepCommitId {
        self.idempotency_key
    }

    #[must_use]
    pub const fn expected_previous_commit(&self) -> &StepCommitAnchor {
        &self.expected_previous_commit
    }

    #[must_use]
    pub const fn plan_epoch(&self) -> PlanEpoch {
        self.plan_epoch
    }

    #[must_use]
    pub const fn durability(&self) -> StepDurabilityClass {
        self.durability
    }

    #[must_use]
    pub const fn authorization(&self) -> &ConsumedAdmission {
        &self.authorization
    }

    #[must_use]
    pub const fn safe_point(&self) -> &CommittedSafePoint {
        &self.safe_point
    }

    #[must_use]
    pub const fn payload(&self) -> &StepCommitPayload {
        &self.payload
    }

    #[must_use]
    pub fn expected_state_publications(&self) -> &[StatePublicationContract] {
        &self.expected_state_publications
    }

    #[must_use]
    pub fn state_publications(&self) -> &[CommittedStatePublication] {
        &self.state_publications
    }

    #[must_use]
    pub fn state_recovery(&self) -> &[StateRecoveryRecord] {
        &self.state_recovery
    }

    #[must_use]
    pub const fn output(&self) -> Option<&StepOutboxRecord> {
        self.output.as_ref()
    }

    /// The checksum over the whole body except itself.
    #[must_use]
    pub const fn checksum(&self) -> &ContentHash {
        &self.checksum
    }

    /// The anchor a commit that follows this one must carry.
    #[must_use]
    pub fn anchor_for_next(&self) -> StepCommitAnchor {
        StepCommitAnchor::Previous {
            commit: self.idempotency_key,
            commit_hash: self.checksum.clone(),
        }
    }

    fn refuse_duplicates(
        list: ListSubject,
        states: impl Iterator<Item = StateId>,
    ) -> StepCommitResult<()> {
        let mut previous: Option<StateId> = None;
        for state in states {
            if previous == Some(state) {
                return Err(StepCommitRefusal::DuplicateStateInList { list, state });
            }
            previous = Some(state);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn write_body(
        request: RequestId,
        step: StepId,
        idempotency_key: StepCommitId,
        expected_previous_commit: &StepCommitAnchor,
        plan_epoch: PlanEpoch,
        durability: StepDurabilityClass,
        authorization: &ConsumedAdmission,
        safe_point: &CommittedSafePoint,
        payload: &StepCommitPayload,
        expected_state_publications: &[StatePublicationContract],
        state_publications: &[CommittedStatePublication],
        state_recovery: &[StateRecoveryRecord],
        output: Option<&StepOutboxRecord>,
        writer: &mut CanonicalWriter,
    ) {
        writer.text("step-commit");
        writer.u64(request.get());
        writer.u64(step.get());
        writer.u64(idempotency_key.get());
        write_anchor(expected_previous_commit, writer);
        writer.u64(plan_epoch.get());
        writer.u32(durability.code());
        write_admission(authorization, writer);
        safe_point.write_canonical(writer);
        payload.write_canonical(writer);
        writer.list(expected_state_publications.len());
        for contract in expected_state_publications {
            contract.write_canonical(writer);
        }
        writer.list(state_publications.len());
        for publication in state_publications {
            publication.write_canonical(writer);
        }
        writer.list(state_recovery.len());
        for record in state_recovery {
            record.write_canonical(writer);
        }
        match output {
            Some(record) => {
                writer.text("present");
                record.write_canonical(writer);
            }
            None => writer.text("absent"),
        }
    }
}

/// Writes the admission a commit was made under: its identity, what it authorises and the body it
/// was issued for.
///
/// Not the whole token. What the commit's checksum has to cover is *which* authorisation this is —
/// so that a commit cannot be re-signed under another one — and these six fields say that. The
/// token itself is `tenta-security`'s and is consumed there.
///
/// Since 2026-08-25 the argument is the complete consumed identity rather than the token, which
/// is what that paragraph always described. The token is spent in
/// [`crate::consumption::AdmissionConsumption::consume`] before the commit is drafted, so by the
/// time a body is written there is no token left to pass.
pub(crate) fn write_admission(admission: &ConsumedAdmission, writer: &mut CanonicalWriter) {
    writer.text("admission-binding");
    writer.digest(admission.authority_domain_id().as_content_hash());
    writer.u64(admission.work());
    writer.u32(admission.operation().code());
    writer.digest(admission.payload_hash());
    writer.u64(admission.expires_at().seconds());
    writer.u64(admission.authorization_log_index().get());
}

/// Writes an anchor by variant and by hash.
///
/// Both, never only the hash: a genesis anchor and a previous-commit anchor carrying the same
/// digest would otherwise encode alike.
pub(crate) fn write_anchor(anchor: &StepCommitAnchor, writer: &mut CanonicalWriter) {
    match anchor {
        StepCommitAnchor::Genesis {
            request,
            genesis_hash,
        } => {
            writer.text("genesis");
            writer.u64(request.get());
            writer.digest(genesis_hash);
        }
        StepCommitAnchor::Previous {
            commit,
            commit_hash,
        } => {
            writer.text("previous");
            writer.u64(commit.get());
            writer.digest(commit_hash);
        }
    }
}
