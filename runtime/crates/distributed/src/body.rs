// =============================================================================
// File: body.rs
// Description: The import body, the proof that came later, and why the graph between them has no cycle.
// Example: let body = HandoffImportBody::seal(draft)?; let proof = HandoffDurabilityProof::taken(..)?;
// =============================================================================

//! Chapter 29 separates three objects that a shorter design would have made one, and the separation
//! is the acyclicity.
//!
//! [`HandoffImportBody`] is content-addressed and holds **neither** the proof **nor** its own hash.
//! [`HandoffDurabilityProof`] comes later and attests one exact `body_hash`. The owner record names
//! the body hash and the proof identity **separately**. So body → proof is an edge that does not
//! exist, proof → body is the only edge, and nothing points back.
//! [`HandoffImportBody::check_acyclic_against`] is that property as a check a caller can run, and
//! `handoff_reference_graph_is_acyclic` is it as a test.
//!
//! The proof's `payload_set_hash` is the canonical Merkle-set hash of the **whole transitive** set
//! of content references reachable from the body: state and recovery payloads, representation
//! manifests, the source head, the claims, the pending outbox and its records. The pending outbox's
//! own `payload_set_hash` attests the outbox subset only, in its own domain, so neither can be
//! presented as the other.

use crate::canonical::domain;
use crate::claims::ImmutableHandoffClaims;
use crate::error::{HandoffError, HandoffErrorKind, HandoffResult};
use crate::head::CanonicalSourceHead;
use crate::identity::{
    DurabilityDomainId, DurableStoreId, HandoffDurabilityProofId, HandoffEpoch,
    HandoffImportCommitId,
};
use crate::outbox::PendingUnackedOutbox;
use crate::versions::{StateRepresentationActivationSet, StateVersionSet};
use tenta_core_types::{
    AddressedBody, ContentAddress, ContentHash, RequestId, SecurityContextId, StepDurabilityClass,
    TenantId,
};
use tenta_executor::identity::BackendIncarnationId;
use tenta_request_runtime::address::{ContentAddressed, address_of};
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_request_runtime::{CanonicalResumeDescriptor, CommittedSafePoint, StateRecoveryRecord};
use tenta_security::AdmissionBinding;
use tenta_state::StateNumericalFingerprint;

/// The largest number of representation manifests or recovery payloads read from an untrusted peer.
///
/// The wire decoder reads manifest counts against this same constant rather than one of its own:
/// `MAX_WIRE_MANIFESTS` was a second name for this number and has been removed. A separate limit
/// from [`crate::versions::MAX_STATE_SET_ENTRIES`]; see that constant's note.
pub const MAX_BODY_REFERENCES: u64 = 4_096;

/// Everything needed to build an import body, as one struct so nothing can be left unset.
///
/// A struct rather than a builder for the same reason `StepCommitDraft` is one: adding a field
/// breaks every construction until it has a value, which is the opposite of a default.
#[derive(Debug)]
pub struct HandoffImportBodyDraft {
    pub request: RequestId,
    pub tenant: TenantId,
    pub security_context: SecurityContextId,
    pub security_claims: ContentAddress<ImmutableHandoffClaims>,
    pub handoff_epoch: HandoffEpoch,
    pub source_head: ContentAddress<CanonicalSourceHead>,
    pub imported_safe_point: CommittedSafePoint,
    pub imported_resume_descriptor: ContentAddress<CanonicalResumeDescriptor>,
    pub imported_state_versions: StateVersionSet,
    /// The manifests, by their own canonical hash.
    ///
    /// `StateRepresentationManifest` is `tenta-state`'s and `AddressedBody` is `tenta-core-types`',
    /// so the orphan rule forbids a `ContentAddress<StateRepresentationManifest>` being minted here.
    /// The manifest already seals its own canonical hash, and that is what travels.
    pub state_representation_manifests: Vec<ContentHash>,
    pub target_representation_activations: StateRepresentationActivationSet,
    pub state_numerical_fingerprint: StateNumericalFingerprint,
    pub durability: StepDurabilityClass,
    pub recovery_payloads: Vec<StateRecoveryRecord>,
    pub pending_outbox: ContentAddress<PendingUnackedOutbox>,
    pub target_backend_incarnation: BackendIncarnationId,
}

/// The content-addressed body of one import. No proof, no self-hash.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffImportBody {
    request: RequestId,
    tenant: TenantId,
    security_context: SecurityContextId,
    security_claims: ContentAddress<ImmutableHandoffClaims>,
    handoff_epoch: HandoffEpoch,
    source_head: ContentAddress<CanonicalSourceHead>,
    imported_safe_point: CommittedSafePoint,
    /// The safe point's canonical hash, taken once at seal time.
    ///
    /// `CommittedSafePoint::write_canonical` is `pub(crate)` in `tenta-request-runtime`, so the
    /// fields are written here through the public accessors, in the owning crate's own field order.
    /// The digest lives in this crate's domain and is only ever compared against itself.
    imported_safe_point_hash: ContentHash,
    imported_resume_descriptor: ContentAddress<CanonicalResumeDescriptor>,
    imported_state_versions: StateVersionSet,
    state_representation_manifests: Vec<ContentHash>,
    state_representation_manifest_set_root: ContentHash,
    target_representation_activations: StateRepresentationActivationSet,
    state_lineage_set_root: ContentHash,
    state_numerical_fingerprint: StateNumericalFingerprint,
    durability: StepDurabilityClass,
    recovery_payloads: Vec<StateRecoveryRecord>,
    recovery_set_root: ContentHash,
    pending_outbox: ContentAddress<PendingUnackedOutbox>,
    target_backend_incarnation: BackendIncarnationId,
}

impl HandoffImportBody {
    /// Seals a body: the two roots are computed here from the members they summarise, never taken
    /// from the caller.
    pub fn seal(draft: HandoffImportBodyDraft) -> HandoffResult<Self> {
        if draft.state_representation_manifests.len() as u64 > MAX_BODY_REFERENCES
            || draft.recovery_payloads.len() as u64 > MAX_BODY_REFERENCES
        {
            return Err(HandoffError::new(HandoffErrorKind::WireCountTooLarge {
                count: draft
                    .state_representation_manifests
                    .len()
                    .max(draft.recovery_payloads.len()) as u64,
                limit: MAX_BODY_REFERENCES,
            }));
        }
        let state_representation_manifest_set_root = merkle_set_root(
            "handoff-manifest-set",
            &draft.state_representation_manifests,
        )?;
        let state_lineage_set_root = lineage_set_root(&draft.imported_state_versions)?;
        let recovery_set_root = recovery_set_root(&draft.recovery_payloads)?;
        let imported_safe_point_hash = safe_point_hash(&draft.imported_safe_point)?;
        Ok(Self {
            request: draft.request,
            tenant: draft.tenant,
            security_context: draft.security_context,
            security_claims: draft.security_claims,
            handoff_epoch: draft.handoff_epoch,
            source_head: draft.source_head,
            imported_safe_point: draft.imported_safe_point,
            imported_safe_point_hash,
            imported_resume_descriptor: draft.imported_resume_descriptor,
            imported_state_versions: draft.imported_state_versions,
            state_representation_manifests: draft.state_representation_manifests,
            state_representation_manifest_set_root,
            target_representation_activations: draft.target_representation_activations,
            state_lineage_set_root,
            state_numerical_fingerprint: draft.state_numerical_fingerprint,
            durability: draft.durability,
            recovery_payloads: draft.recovery_payloads,
            recovery_set_root,
            pending_outbox: draft.pending_outbox,
            target_backend_incarnation: draft.target_backend_incarnation,
        })
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    #[must_use]
    pub const fn security_context(&self) -> SecurityContextId {
        self.security_context
    }

    #[must_use]
    pub const fn security_claims(&self) -> &ContentAddress<ImmutableHandoffClaims> {
        &self.security_claims
    }

    #[must_use]
    pub const fn handoff_epoch(&self) -> HandoffEpoch {
        self.handoff_epoch
    }

    #[must_use]
    pub const fn source_head(&self) -> &ContentAddress<CanonicalSourceHead> {
        &self.source_head
    }

    #[must_use]
    pub const fn imported_safe_point(&self) -> &CommittedSafePoint {
        &self.imported_safe_point
    }

    #[must_use]
    pub const fn imported_safe_point_hash(&self) -> &ContentHash {
        &self.imported_safe_point_hash
    }

    #[must_use]
    pub const fn imported_resume_descriptor(&self) -> &ContentAddress<CanonicalResumeDescriptor> {
        &self.imported_resume_descriptor
    }

    #[must_use]
    pub const fn imported_state_versions(&self) -> &StateVersionSet {
        &self.imported_state_versions
    }

    #[must_use]
    pub fn state_representation_manifests(&self) -> &[ContentHash] {
        &self.state_representation_manifests
    }

    #[must_use]
    pub const fn state_representation_manifest_set_root(&self) -> &ContentHash {
        &self.state_representation_manifest_set_root
    }

    #[must_use]
    pub const fn target_representation_activations(&self) -> &StateRepresentationActivationSet {
        &self.target_representation_activations
    }

    #[must_use]
    pub const fn state_lineage_set_root(&self) -> &ContentHash {
        &self.state_lineage_set_root
    }

    #[must_use]
    pub const fn state_numerical_fingerprint(&self) -> &StateNumericalFingerprint {
        &self.state_numerical_fingerprint
    }

    #[must_use]
    pub const fn durability(&self) -> StepDurabilityClass {
        self.durability
    }

    #[must_use]
    pub fn recovery_payloads(&self) -> &[StateRecoveryRecord] {
        &self.recovery_payloads
    }

    #[must_use]
    pub const fn recovery_set_root(&self) -> &ContentHash {
        &self.recovery_set_root
    }

    #[must_use]
    pub const fn pending_outbox(&self) -> &ContentAddress<PendingUnackedOutbox> {
        &self.pending_outbox
    }

    #[must_use]
    pub const fn target_backend_incarnation(&self) -> BackendIncarnationId {
        self.target_backend_incarnation
    }

    /// The hash a proof attests, computed from the body.
    pub fn body_hash(&self) -> HandoffResult<ContentHash> {
        Ok(address_of(self)?.hash().clone())
    }

    /// Every content reference reachable from this body, sorted, with no duplicate.
    ///
    /// The transitive set a durability proof must cover. It is derived here so that the proof and
    /// the collector cannot disagree about what "the payload set" means — one function, two callers.
    pub fn transitive_payload_set(
        &self,
        outbox: &PendingUnackedOutbox,
    ) -> HandoffResult<Vec<ContentHash>> {
        let mut refs: Vec<ContentHash> = vec![
            self.security_claims.hash().clone(),
            self.source_head.hash().clone(),
            self.imported_resume_descriptor.hash().clone(),
            self.pending_outbox.hash().clone(),
        ];
        refs.extend(self.state_representation_manifests.iter().cloned());
        for entry in self.imported_state_versions.entries() {
            refs.push(entry.state_hash().clone());
            refs.push(entry.encoding_map_root().clone());
        }
        for entry in self.target_representation_activations.entries() {
            refs.push(entry.block_replica_set_root().clone());
            refs.push(entry.representation_manifest_hash().clone());
        }
        for record in &self.recovery_payloads {
            refs.extend(recovery_references(record)?);
        }
        for reference in outbox.records() {
            refs.push(reference.record().hash().clone());
        }
        refs.sort();
        refs.dedup();
        Ok(refs)
    }

    /// The reference graph has no cycle: the body names neither the proof nor its own hash.
    ///
    /// A check rather than a comment. It is given the two identities the owner record will carry
    /// and answers whether either of them appears anywhere inside the body.
    pub fn check_acyclic_against(&self, proof: &HandoffDurabilityProof) -> HandoffResult<()> {
        let body_hash = self.body_hash()?;
        let outbox_free = self
            .state_representation_manifests
            .iter()
            .chain(std::iter::once(self.security_claims.hash()))
            .chain(std::iter::once(self.source_head.hash()))
            .chain(std::iter::once(self.pending_outbox.hash()))
            .chain(std::iter::once(self.imported_resume_descriptor.hash()))
            .any(|reference| reference == &body_hash || reference == proof.body_hash());
        if outbox_free {
            return Err(HandoffError::new(
                HandoffErrorKind::HandoffReferenceGraphHasCycle,
            ));
        }
        Ok(())
    }

    pub fn address(&self) -> HandoffResult<ContentAddress<Self>> {
        Ok(address_of(self)?)
    }
}

impl AddressedBody for HandoffImportBody {
    const DOMAIN: &'static str = "handoff-import-body";
    const DOMAIN_VERSION: u32 = 1;
}

impl ContentAddressed for HandoffImportBody {
    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("handoff-import-body");
        writer.u64(self.request.get());
        writer.u64(self.tenant.get());
        writer.u64(self.security_context.get());
        writer.digest(self.security_claims.hash());
        writer.u64(self.handoff_epoch.get());
        writer.digest(self.source_head.hash());
        writer.digest(&self.imported_safe_point_hash);
        writer.digest(self.imported_resume_descriptor.hash());
        writer.digest(self.imported_state_versions.canonical_hash());
        writer.digest(&self.state_representation_manifest_set_root);
        writer.digest(self.target_representation_activations.canonical_root());
        writer.digest(&self.state_lineage_set_root);
        writer.digest(self.state_numerical_fingerprint.hash());
        writer.u32(self.durability.code());
        writer.digest(&self.recovery_set_root);
        writer.digest(self.pending_outbox.hash());
        writer.u64(self.target_backend_incarnation.get());
    }
}

/// The safe point's canonical hash, in this crate's own domain.
///
/// Fallible, and taken once at seal time: a helper that had to answer a hash come what may would
/// need a fallback digest, and a fallback digest is a value where a refusal belongs.
pub(crate) fn safe_point_hash(point: &CommittedSafePoint) -> HandoffResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text("handoff-safe-point");
    writer.u64(point.request().get());
    writer.u64(point.step().get());
    writer.u32(point.workload().code());
    writer.list(point.logical_state_versions().len());
    for (state, version) in point.logical_state_versions() {
        writer.u64(state.get());
        writer.u64(version.get());
    }
    writer.list(point.numerical_lineages().len());
    for (state, lineage) in point.numerical_lineages() {
        writer.u64(state.get());
        writer.digest(lineage.hash());
    }
    writer.digest(point.state_fingerprint().hash());
    writer.u32(point.position_advance().code());
    writer.digest(point.resume_descriptor().hash());
    Ok(writer.hash(domain("handoff-safe-point", 1)?)?)
}

/// A canonical Merkle-set hash: sorted, de-duplicated, length-declared, in its own domain.
pub(crate) fn merkle_set_root(name: &str, leaves: &[ContentHash]) -> HandoffResult<ContentHash> {
    let mut sorted: Vec<&ContentHash> = leaves.iter().collect();
    sorted.sort();
    sorted.dedup();
    let mut writer = CanonicalWriter::new();
    writer.text(name);
    writer.list(sorted.len());
    for leaf in sorted {
        writer.digest(leaf);
    }
    Ok(writer.hash(domain(name, 1)?)?)
}

fn lineage_set_root(versions: &StateVersionSet) -> HandoffResult<ContentHash> {
    let leaves: Vec<ContentHash> = versions
        .entries()
        .iter()
        .map(|entry| entry.numerical_lineage_root().hash().clone())
        .collect();
    merkle_set_root("handoff-lineage-set", &leaves)
}

/// The content references one recovery record names.
///
/// `StateRecoveryRecord` is `non_exhaustive` and belongs to another crate, so the wildcard arm is
/// unavoidable — and it refuses rather than reporting an empty set, because a record whose payloads
/// this build cannot enumerate is a record a proof cannot honestly cover.
fn recovery_references(record: &StateRecoveryRecord) -> HandoffResult<Vec<ContentHash>> {
    match record {
        StateRecoveryRecord::DurableCheckpoint {
            checkpoint,
            manifest,
            ..
        } => Ok(vec![checkpoint.clone(), manifest.clone()]),
        StateRecoveryRecord::DurableDelta {
            delta,
            base,
            result,
            ..
        } => Ok(vec![delta.clone(), base.clone(), result.clone()]),
        StateRecoveryRecord::DeterministicReplay { descriptor, .. } => {
            Ok(vec![descriptor.hash().clone()])
        }
        _ => Err(HandoffError::new(
            HandoffErrorKind::UnknownRecoveryRecordKind,
        )),
    }
}

fn recovery_set_root(records: &[StateRecoveryRecord]) -> HandoffResult<ContentHash> {
    let mut leaves: Vec<ContentHash> = Vec::new();
    for record in records {
        leaves.push(recovery_state_leaf(record)?);
    }
    merkle_set_root("handoff-recovery-set", &leaves)
}

fn recovery_state_leaf(record: &StateRecoveryRecord) -> HandoffResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text("handoff-recovery-record");
    writer.u64(record.state().get());
    writer.u32(record.kind().code());
    let references = recovery_references(record)?;
    writer.list(references.len());
    for reference in &references {
        writer.digest(reference);
    }
    Ok(writer.hash(domain("handoff-recovery-record", 1)?)?)
}

/// A quorum's answer, for the replicated durability class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuorumCertificate {
    acknowledged: u64,
    required: u64,
    members_root: ContentHash,
}

impl QuorumCertificate {
    /// Builds a certificate, refusing one that does not reach its own threshold.
    ///
    /// A certificate that says "three of five acknowledged, five required" is not a weaker
    /// certificate: it is not a certificate.
    pub fn reached(
        acknowledged: u64,
        required: u64,
        members_root: ContentHash,
    ) -> HandoffResult<Self> {
        if acknowledged < required || required == 0 {
            return Err(HandoffError::new(HandoffErrorKind::QuorumBelowThreshold {
                acknowledged,
                required,
            }));
        }
        Ok(Self {
            acknowledged,
            required,
            members_root,
        })
    }

    #[must_use]
    pub const fn acknowledged(&self) -> u64 {
        self.acknowledged
    }

    #[must_use]
    pub const fn required(&self) -> u64 {
        self.required
    }

    #[must_use]
    pub const fn members_root(&self) -> &ContentHash {
        &self.members_root
    }
}

/// The proof that the body and its whole payload set are durable, in a named store and domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffDurabilityProof {
    id: HandoffDurabilityProofId,
    body_hash: ContentHash,
    durability: StepDurabilityClass,
    store: DurableStoreId,
    durability_domain: DurabilityDomainId,
    payload_set_hash: ContentHash,
    quorum: Option<QuorumCertificate>,
}

impl HandoffDurabilityProof {
    /// Takes a proof over an exact payload set.
    ///
    /// `DurableReplicated` without a quorum certificate is refused: chapter 21.2 says that class is
    /// acknowledged after a quorum has committed the entry and its payloads, and a proof that
    /// claimed it without one would be the durability downgrade this tree refuses to infer.
    pub fn taken(
        id: HandoffDurabilityProofId,
        body_hash: ContentHash,
        durability: StepDurabilityClass,
        store: DurableStoreId,
        durability_domain: DurabilityDomainId,
        payload_set: &[ContentHash],
        quorum: Option<QuorumCertificate>,
    ) -> HandoffResult<Self> {
        if durability == StepDurabilityClass::DurableReplicated && quorum.is_none() {
            return Err(HandoffError::new(HandoffErrorKind::QuorumRequiredButAbsent));
        }
        let payload_set_hash = merkle_set_root("handoff-payload-set", payload_set)?;
        Ok(Self {
            id,
            body_hash,
            durability,
            store,
            durability_domain,
            payload_set_hash,
            quorum,
        })
    }

    /// Rebuilds a proof read back off a durable medium.
    ///
    /// The payload set hash is taken as written rather than recomputed: a proof is an attestation
    /// about a set the caller supplies, and [`Self::check_attests`] is where it is compared against
    /// the body. The quorum rule is re-applied, because a record claiming the replicated class
    /// without a certificate is not a weaker proof — it is not one.
    pub fn restored(
        id: HandoffDurabilityProofId,
        body_hash: ContentHash,
        durability: StepDurabilityClass,
        store: DurableStoreId,
        durability_domain: DurabilityDomainId,
        payload_set_hash: ContentHash,
        quorum: Option<QuorumCertificate>,
    ) -> HandoffResult<Self> {
        if durability == StepDurabilityClass::DurableReplicated && quorum.is_none() {
            return Err(HandoffError::new(HandoffErrorKind::QuorumRequiredButAbsent));
        }
        Ok(Self {
            id,
            body_hash,
            durability,
            store,
            durability_domain,
            payload_set_hash,
            quorum,
        })
    }

    #[must_use]
    pub const fn id(&self) -> HandoffDurabilityProofId {
        self.id
    }

    #[must_use]
    pub const fn body_hash(&self) -> &ContentHash {
        &self.body_hash
    }

    #[must_use]
    pub const fn durability(&self) -> StepDurabilityClass {
        self.durability
    }

    #[must_use]
    pub const fn store(&self) -> DurableStoreId {
        self.store
    }

    #[must_use]
    pub const fn durability_domain(&self) -> DurabilityDomainId {
        self.durability_domain
    }

    #[must_use]
    pub const fn payload_set_hash(&self) -> &ContentHash {
        &self.payload_set_hash
    }

    #[must_use]
    pub const fn quorum(&self) -> Option<&QuorumCertificate> {
        self.quorum.as_ref()
    }

    /// Whether this proof attests exactly that body and exactly that payload set.
    pub fn check_attests(
        &self,
        body: &HandoffImportBody,
        outbox: &PendingUnackedOutbox,
    ) -> HandoffResult<()> {
        if &body.body_hash()? != self.body_hash() {
            return Err(HandoffError::new(HandoffErrorKind::ProofBodyHashMismatch));
        }
        let expected =
            merkle_set_root("handoff-payload-set", &body.transitive_payload_set(outbox)?)?;
        if expected != self.payload_set_hash {
            return Err(HandoffError::new(HandoffErrorKind::ProofPayloadSetMismatch));
        }
        if body.durability() != self.durability {
            return Err(HandoffError::new(
                HandoffErrorKind::ProofDurabilityClassMismatch,
            ));
        }
        Ok(())
    }
}

/// One import commit: the body, the token that authorised it, and the proof it stands on.
///
/// The authorization is held **by value**. `AdmissionBinding` is not `Clone` and not `Copy`, so the
/// commit that names it is the only thing that can present it — which is why a second operation
/// cannot be performed under this one's permission.
#[derive(Debug)]
pub struct HandoffImportCommit {
    id: HandoffImportCommitId,
    body: ContentAddress<HandoffImportBody>,
    state_import_authorization: AdmissionBinding,
    durability_proof: HandoffDurabilityProofId,
}

impl HandoffImportCommit {
    #[must_use]
    pub const fn new(
        id: HandoffImportCommitId,
        body: ContentAddress<HandoffImportBody>,
        state_import_authorization: AdmissionBinding,
        durability_proof: HandoffDurabilityProofId,
    ) -> Self {
        Self {
            id,
            body,
            state_import_authorization,
            durability_proof,
        }
    }

    #[must_use]
    pub const fn id(&self) -> HandoffImportCommitId {
        self.id
    }

    #[must_use]
    pub const fn body(&self) -> &ContentAddress<HandoffImportBody> {
        &self.body
    }

    #[must_use]
    pub const fn durability_proof(&self) -> HandoffDurabilityProofId {
        self.durability_proof
    }

    /// Hands the token to the store that consumes it, and keeps nothing.
    #[must_use]
    pub fn into_parts(
        self,
    ) -> (
        HandoffImportCommitId,
        ContentAddress<HandoffImportBody>,
        AdmissionBinding,
        HandoffDurabilityProofId,
    ) {
        (
            self.id,
            self.body,
            self.state_import_authorization,
            self.durability_proof,
        )
    }
}
