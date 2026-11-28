// =============================================================================
// File: verify.rs
// Description: Step 7: everything the target checks before a single byte is committed.
// Example: let verified = verify(input)?;
// =============================================================================

//! One entry point, and a [`VerifiedHandoff`] that has no other constructor. The import transaction
//! takes the verified value and not the candidate, so there is no path that imports something
//! nobody checked — the same shape `tenta-request-runtime` uses for `VerifiedStepCommit`.
//!
//! Every component is an `Option` in the input on purpose. Chapter 29 says a handoff without the
//! canonical source head, without the safe point, without the resume descriptor, without a complete
//! `StateVersionSet`, without the pending outbox or without the immutable claims is refused, and a
//! type in which those cannot be absent is a type in which that refusal cannot be tested.
//!
//! ## What "exact relocation only" means here
//!
//! Before the owner compare-and-swap the target may relocate and repack, and nothing else. So the
//! lineage root, the error contract and the fingerprint the target holds after materialization are
//! compared against the ones the source committed, per state, and any difference is
//! [`HandoffErrorKind::LossyTransformationDuringImport`]. A lossy change is legal — chapter 29 says
//! where: committed by the source before its final safe point, or by the target *after* the owner
//! CAS in its own maintenance commit. Not here.

use crate::claims::ImmutableHandoffClaims;
use crate::error::{
    HandoffComponent, HandoffError, HandoffErrorKind, HandoffResult, ProjectionField,
};
use crate::head::{CanonicalSourceHead, TransferredResumeChain};
use crate::identity::HandoffEpoch;
use crate::outbox::PendingUnackedOutbox;
use crate::versions::{StateRepresentationActivationSet, StateVersionSet};
use tenta_core_types::{ContentAddress, ContentHash, RequestId, SecurityContextId, TenantId};
use tenta_request_runtime::{CanonicalResumeDescriptor, CommittedSafePoint};
use tenta_state::{NumericalLineageRoot, StateErrorContractId, StateId, StateNumericalFingerprint};

/// What the target holds for one state once it has materialized it locally.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaterializedState {
    state: StateId,
    lineage_root: NumericalLineageRoot,
    error_contract: StateErrorContractId,
}

impl MaterializedState {
    #[must_use]
    pub const fn new(
        state: StateId,
        lineage_root: NumericalLineageRoot,
        error_contract: StateErrorContractId,
    ) -> Self {
        Self {
            state,
            lineage_root,
            error_contract,
        }
    }

    #[must_use]
    pub const fn state(&self) -> StateId {
        self.state
    }

    #[must_use]
    pub const fn lineage_root(&self) -> &NumericalLineageRoot {
        &self.lineage_root
    }

    #[must_use]
    pub const fn error_contract(&self) -> StateErrorContractId {
        self.error_contract
    }
}

/// Everything the target has in front of it when it decides whether to import.
///
/// Six of the fields are optional because chapter 29 names six components a handoff can arrive
/// without, and each absence is its own refusal.
#[derive(Debug)]
pub struct HandoffVerificationInput {
    pub request: RequestId,
    pub tenant: TenantId,
    pub security_context: SecurityContextId,
    pub handoff_epoch: HandoffEpoch,
    pub source_head: Option<CanonicalSourceHead>,
    pub safe_point: Option<CommittedSafePoint>,
    pub imported_resume_descriptor: Option<ContentAddress<CanonicalResumeDescriptor>>,
    pub state_versions: Option<StateVersionSet>,
    pub pending_outbox: Option<PendingUnackedOutbox>,
    pub claims: Option<ImmutableHandoffClaims>,
    /// What the target actually activated, built after exact materialization.
    pub activations: StateRepresentationActivationSet,
    /// The states this handoff imports. The version set must cover exactly these.
    pub imported_states: Vec<StateId>,
    /// The activation set the target expects to have materialized, independently derived.
    pub expected_activations: StateRepresentationActivationSet,
    /// What the target holds per state after relocation.
    pub materialized: Vec<MaterializedState>,
    /// The fingerprint the target computed over what it materialized.
    pub materialized_fingerprint: StateNumericalFingerprint,
    /// The fingerprint the source committed.
    pub source_fingerprint: StateNumericalFingerprint,
    /// The transferred maintenance links, for the resume walk.
    pub resume_chain: TransferredResumeChain,
}

/// A handoff that passed every check in [`verify`]. There is no other way to build one.
#[derive(Debug)]
pub struct VerifiedHandoff {
    request: RequestId,
    handoff_epoch: HandoffEpoch,
    source_head: CanonicalSourceHead,
    safe_point: CommittedSafePoint,
    imported_resume_descriptor: ContentAddress<CanonicalResumeDescriptor>,
    state_versions: StateVersionSet,
    activations: StateRepresentationActivationSet,
    pending_outbox: PendingUnackedOutbox,
    claims: ImmutableHandoffClaims,
    workload_resume_descriptor: ContentHash,
}

impl VerifiedHandoff {
    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn handoff_epoch(&self) -> HandoffEpoch {
        self.handoff_epoch
    }

    #[must_use]
    pub const fn source_head(&self) -> &CanonicalSourceHead {
        &self.source_head
    }

    #[must_use]
    pub const fn safe_point(&self) -> &CommittedSafePoint {
        &self.safe_point
    }

    #[must_use]
    pub const fn imported_resume_descriptor(&self) -> &ContentAddress<CanonicalResumeDescriptor> {
        &self.imported_resume_descriptor
    }

    #[must_use]
    pub const fn state_versions(&self) -> &StateVersionSet {
        &self.state_versions
    }

    #[must_use]
    pub const fn activations(&self) -> &StateRepresentationActivationSet {
        &self.activations
    }

    #[must_use]
    pub const fn pending_outbox(&self) -> &PendingUnackedOutbox {
        &self.pending_outbox
    }

    #[must_use]
    pub const fn claims(&self) -> &ImmutableHandoffClaims {
        &self.claims
    }

    /// The last workload checkpoint the transferred resume chain dereferences to.
    ///
    /// Chapter 29: when the head is maintenance the descriptor defers, and recovery follows the
    /// chain to the last workload checkpoint without moving the position. This is where that walk
    /// ended, recorded so a caller does not repeat it.
    #[must_use]
    pub const fn workload_resume_descriptor(&self) -> &ContentHash {
        &self.workload_resume_descriptor
    }
}

fn required<T>(value: Option<T>, component: HandoffComponent) -> HandoffResult<T> {
    value.ok_or_else(|| HandoffError::new(HandoffErrorKind::MissingComponent { component }))
}

/// Step 7 of chapter 29, in the order chapter 29 states it.
pub fn verify(input: HandoffVerificationInput) -> HandoffResult<VerifiedHandoff> {
    let source_head = required(input.source_head, HandoffComponent::CanonicalSourceHead)?;
    let safe_point = required(input.safe_point, HandoffComponent::CommittedSafePoint)?;
    let imported_resume_descriptor = required(
        input.imported_resume_descriptor,
        HandoffComponent::ResumeDescriptor,
    )?;
    let state_versions = required(input.state_versions, HandoffComponent::StateVersionSet)?;
    let pending_outbox = required(input.pending_outbox, HandoffComponent::PendingOutbox)?;
    let claims = required(input.claims, HandoffComponent::ImmutableClaims)?;

    // The claims are the request's identity and must not have moved.
    if claims.request() != input.request
        || claims.tenant() != input.tenant
        || claims.security_context() != input.security_context
    {
        return Err(HandoffError::new(
            HandoffErrorKind::SourceHeadForAnotherRequest,
        ));
    }
    if source_head.request() != input.request {
        return Err(HandoffError::new(
            HandoffErrorKind::SourceHeadForAnotherRequest,
        ));
    }
    source_head.check_hash()?;

    // The three descriptors are one descriptor, and the chain from it reaches a workload
    // checkpoint without moving the position.
    source_head.check_resume_agreement(&safe_point, &imported_resume_descriptor)?;
    let workload_resume_descriptor = input
        .resume_chain
        .dereference(imported_resume_descriptor.hash())?;

    // The set is complete, sorted, and hashed by the one canonical function.
    state_versions.check_hash()?;
    state_versions.check_covers_exactly(&input.imported_states)?;

    // The safe point's two lists are exact projections of the set.
    if safe_point.logical_state_versions() != state_versions.logical_versions_projection() {
        return Err(HandoffError::new(
            HandoffErrorKind::SafePointProjectionMismatch {
                field: ProjectionField::LogicalStateVersions,
            },
        ));
    }
    if safe_point.numerical_lineages() != state_versions.numerical_lineages_projection() {
        return Err(HandoffError::new(
            HandoffErrorKind::SafePointProjectionMismatch {
                field: ProjectionField::NumericalLineages,
            },
        ));
    }

    // The activation set is the target's own and is checked independently of the version set.
    input.activations.check_root()?;
    input.activations.check_covers_exactly(&state_versions)?;
    input
        .activations
        .check_matches(&input.expected_activations)?;

    // Exact relocation only. The lineage root, the error contract and the fingerprint the target
    // holds must be the ones the source committed.
    for entry in state_versions.entries() {
        let local = input
            .materialized
            .iter()
            .find(|held| held.state() == entry.state())
            .ok_or_else(|| {
                HandoffError::new(HandoffErrorKind::StateVersionSetEntryMissing {
                    state: entry.state(),
                })
            })?;
        if local.lineage_root() != entry.numerical_lineage_root()
            || local.error_contract() != entry.error_contract()
        {
            return Err(HandoffError::new(
                HandoffErrorKind::LossyTransformationDuringImport {
                    state: entry.state(),
                },
            ));
        }
    }
    if input.materialized_fingerprint != input.source_fingerprint {
        return Err(HandoffError::new(
            HandoffErrorKind::FingerprintChangedDuringImport,
        ));
    }
    if safe_point.state_fingerprint() != &input.source_fingerprint {
        return Err(HandoffError::new(
            HandoffErrorKind::FingerprintChangedDuringImport,
        ));
    }

    // The pending outbox is the full contiguous range and its payload set is its own.
    pending_outbox.check_payload_set()?;
    pending_outbox.resume_from()?;

    Ok(VerifiedHandoff {
        request: input.request,
        handoff_epoch: input.handoff_epoch,
        source_head,
        safe_point,
        imported_resume_descriptor,
        state_versions,
        activations: input.activations,
        pending_outbox,
        claims,
        workload_resume_descriptor,
    })
}
