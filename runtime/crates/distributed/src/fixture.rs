// =============================================================================
// File: fixture.rs
// Description: One complete, valid handoff the tests mutate exactly one thing in at a time.
// Example: let scenario = Scenario::valid();
// =============================================================================

//! Every refusal test in this crate starts from a handoff that **works**, changes one thing, and
//! shows the refusal. That is the shape the two dependency cards set: a refusal tested beside the
//! same input succeeding is a decision; a refusal tested on its own could be a broken fixture.

use crate::body::{
    HandoffDurabilityProof, HandoffImportBody, HandoffImportBodyDraft, QuorumCertificate,
};
use crate::claims::ImmutableHandoffClaims;
use crate::error::{HandoffError, HandoffResult};
use crate::exclusion::{DirectoryRecords, ExclusiveInstall, ExclusiveRecordMedium};
use crate::head::{CanonicalSourceHead, TransferredResumeChain};
use crate::identity::{
    DurabilityDomainId, DurableStoreId, HandoffDurabilityProofId, HandoffEpoch,
    HandoffImportCommitId,
};
use crate::outbox::{HandoffOutboxRecord, PendingOutboxRecordRef, PendingUnackedOutbox};
use crate::verify::{HandoffVerificationInput, MaterializedState};
use crate::versions::{
    StateRepresentationActivationEntry, StateRepresentationActivationSet, StateVersionSet,
    StateVersionSetEntry,
};
use crate::wire::HandoffDelta;
use std::path::PathBuf;
use tenta_collectives::communicator::Communicator;
use tenta_collectives::limits::CollectiveLimits;
use tenta_collectives::rank::{CollectiveEndpoint, MemberSet};
use tenta_collectives::topology::{GroupWidth, Topology};
use tenta_core_types::{
    AddressedBody, ContentAddress, ContentHash, MemorySpaceId, ProvisionedClock, RequestId,
    RevocationEpoch, SchemaId, SecureTimestamp, SecurityContextId, StateVersion, StepCommitAnchor,
    StepCommitId, StepDurabilityClass, StepId, TenantId, WriterEpoch,
};
use tenta_executor::identity::{BackendIncarnationId, OperationAttemptId};
use tenta_executor::recovery::OperationIdempotencyKey;
use tenta_ir::identity::CommunicatorId;
use tenta_memory::RepresentationGeneration;
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_request_runtime::{
    CanonicalResumeDescriptor, Checkpoint, CheckpointKind, CommittedSafePoint, OutputAckCursor,
    OutputFragment, OutputSequence, ResumeCheckpointPayload, StatefulWorkloadKind,
    StepOutboxRecord, StepOutputFragment, StepPositionAdvance,
};
use tenta_security::{
    AdmissionBinding, AdmissionRequest, AdmissionSubject, AuthorizationStateMachine,
    AuthorizedOperationKind, PolicyVersion, ScopeSet, SecurityContext, SubjectId,
};
use tenta_state::StateRefusal;
use tenta_state::identity::SecurityScopeId;
use tenta_state::{
    NumericalLineageRoot, StateErrorContractId, StateId, StateKind, StateNumericalFingerprint,
};
use tenta_transport::frame::TransferIdentity;
use tenta_transport::plane::{ControlEpoch, TransportNodeId};

pub(crate) const NOW: SecureTimestamp = SecureTimestamp::from_seconds(1_000);
pub(crate) const EXPIRY: SecureTimestamp = SecureTimestamp::from_seconds(9_000);
pub(crate) const REQUEST: u64 = 7;
pub(crate) const TENANT: u64 = 3;
pub(crate) const CONTEXT: u64 = 11;
pub(crate) const SOURCE_NODE: u64 = 1;
pub(crate) const TARGET_NODE: u64 = 2;
pub(crate) const EPOCH: u64 = 5;

pub(crate) fn request() -> RequestId {
    RequestId::new(REQUEST).expect("a request identity")
}

pub(crate) fn tenant() -> TenantId {
    TenantId::new(TENANT).expect("a tenant identity")
}

pub(crate) fn context_id() -> SecurityContextId {
    SecurityContextId::new(CONTEXT).expect("a context identity")
}

pub(crate) fn node(raw: u64) -> TransportNodeId {
    TransportNodeId::new(raw).expect("a node identity")
}

pub(crate) fn epoch() -> HandoffEpoch {
    HandoffEpoch::at(ControlEpoch::from_raw(EPOCH))
}

pub(crate) fn state(raw: u64) -> StateId {
    StateId::new(raw).expect("a state identity")
}

pub(crate) fn clock() -> ProvisionedClock {
    ProvisionedClock::at(NOW)
}

/// A hash in a named domain, derived from text so two different texts cannot collide by accident.
pub(crate) fn hash_in(domain: &str, text: &str) -> ContentHash {
    let mut writer = CanonicalWriter::new();
    writer.text(text);
    writer
        .hash(SchemaId::new(domain, 1).expect("a canonical domain"))
        .expect("a hash")
}

pub(crate) fn hash(text: &str) -> ContentHash {
    hash_in("handoff-test", text)
}

/// An address of a body kind, derived from text. The domain is the body's own, so
/// `ContentAddress::in_domain` accepts it.
pub(crate) fn address_of_text<T: AddressedBody>(text: &str) -> ContentAddress<T> {
    let mut writer = CanonicalWriter::new();
    writer.text(text);
    let digest = writer
        .hash(SchemaId::new(T::DOMAIN, T::DOMAIN_VERSION).expect("a canonical domain"))
        .expect("a hash");
    ContentAddress::in_domain(digest).expect("the body's own domain")
}

pub(crate) fn scopes() -> ScopeSet {
    ScopeSet::all()
}

pub(crate) fn security_context() -> SecurityContext {
    SecurityContext::issued(
        context_id(),
        tenant(),
        SubjectId::new("handoff-subject").expect("a subject"),
        scopes(),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        EXPIRY,
    )
}

pub(crate) fn authority() -> AuthorizationStateMachine {
    let machine = AuthorizationStateMachine::new().expect("secure installation entropy");
    machine.open(security_context()).expect("a fresh context");
    machine
}

pub(crate) fn subject() -> AdmissionSubject {
    AdmissionSubject::Request {
        request: request(),
        tenant: tenant(),
        security_context: context_id(),
    }
}

/// One token for one operation over one payload hash.
pub(crate) fn admit(
    machine: &AuthorizationStateMachine,
    operation: AuthorizedOperationKind,
    attempt: u64,
    payload_hash: ContentHash,
) -> AdmissionBinding {
    machine
        .admit(
            &clock(),
            AdmissionRequest {
                context: context_id(),
                operation,
                subject: subject(),
                attempt: OperationAttemptId::new(attempt).expect("an attempt identity"),
                idempotency_key: OperationIdempotencyKey::new(hash(&format!("attempt-{attempt}"))),
                payload_hash,
                expires_at: EXPIRY,
            },
        )
        .expect("an admission")
}

pub(crate) fn claims() -> ImmutableHandoffClaims {
    ImmutableHandoffClaims::seal(
        request(),
        tenant(),
        context_id(),
        SubjectId::new("handoff-subject").expect("a subject"),
        SecurityScopeId::new(4).expect("a scope identity"),
        &scopes(),
        PolicyVersion::new(1),
    )
    .expect("sealed claims")
}

pub(crate) fn resume_descriptor() -> CanonicalResumeDescriptor {
    CanonicalResumeDescriptor::seal(
        request(),
        StepId::new(41).expect("a step identity"),
        StatefulWorkloadKind::Decode,
        ResumeCheckpointPayload::Decode {
            rng: Checkpoint::new(CheckpointKind::Rng, hash("rng")),
            sampler: Checkpoint::new(CheckpointKind::Sampler, hash("sampler")),
            constraints: Checkpoint::new(CheckpointKind::Constraint, hash("constraints")),
            speculation: Checkpoint::new(CheckpointKind::Speculation, hash("speculation")),
            detokenizer: Checkpoint::new(CheckpointKind::Detokenizer, hash("detokenizer")),
        },
    )
    .expect("a sealed descriptor")
}

pub(crate) fn lineage(text: &str) -> NumericalLineageRoot {
    NumericalLineageRoot::from_hash(hash_in("numerical-lineage-root", text))
}

pub(crate) fn fingerprint() -> StateNumericalFingerprint {
    StateNumericalFingerprint::from_hash(hash_in("state-numerical-fingerprint", "fingerprint"))
}

pub(crate) fn version_entries() -> Vec<StateVersionSetEntry> {
    vec![
        StateVersionSetEntry::new(
            state(1),
            StateVersion::from_raw(9),
            WriterEpoch::from_raw(4),
            hash("state-1-content"),
            lineage("state-1"),
            StateErrorContractId::new(2).expect("a contract identity"),
            hash("state-1-encoding-map"),
        ),
        StateVersionSetEntry::new(
            state(2),
            StateVersion::from_raw(12),
            WriterEpoch::from_raw(4),
            hash("state-2-content"),
            lineage("state-2"),
            StateErrorContractId::new(2).expect("a contract identity"),
            hash("state-2-encoding-map"),
        ),
    ]
}

pub(crate) fn version_set() -> StateVersionSet {
    StateVersionSet::seal(version_entries()).expect("a sealed version set")
}

pub(crate) fn activation_entries() -> Vec<StateRepresentationActivationEntry> {
    vec![
        StateRepresentationActivationEntry::new(
            state(1),
            MemorySpaceId::new(1).expect("a memory space"),
            StateKind::KvCache,
            RepresentationGeneration::from_raw(3),
            hash("state-1-replica-root"),
            hash("state-1-manifest"),
        ),
        StateRepresentationActivationEntry::new(
            state(2),
            MemorySpaceId::new(1).expect("a memory space"),
            StateKind::KvCache,
            RepresentationGeneration::from_raw(3),
            hash("state-2-replica-root"),
            hash("state-2-manifest"),
        ),
    ]
}

pub(crate) fn activation_set() -> StateRepresentationActivationSet {
    StateRepresentationActivationSet::seal(activation_entries()).expect("a sealed activation set")
}

pub(crate) fn outbox_record(first: u64, fragments: usize) -> HandoffOutboxRecord {
    let pieces: Vec<StepOutputFragment> = (0..fragments)
        .map(|index| StepOutputFragment::TokenText(OutputFragment::new(&format!("piece-{index}"))))
        .collect();
    HandoffOutboxRecord::of(
        StepOutboxRecord::new(
            request(),
            OutputSequence::new(first).expect("a sequence"),
            pieces,
        )
        .expect("a non-empty record"),
    )
    .expect("every fragment kind is known")
}

pub(crate) fn outbox_reference(first: u64, fragments: usize) -> PendingOutboxRecordRef {
    PendingOutboxRecordRef::of(&outbox_record(first, fragments)).expect("a reference")
}

/// The pending range after the client acknowledged through sequence 4.
pub(crate) fn pending_outbox() -> PendingUnackedOutbox {
    PendingUnackedOutbox::seal(
        OutputAckCursor::AcknowledgedThrough(OutputSequence::new(4).expect("a sequence")),
        vec![outbox_reference(5, 2), outbox_reference(7, 3)],
    )
    .expect("a contiguous range")
}

pub(crate) fn safe_point(versions: &StateVersionSet) -> CommittedSafePoint {
    CommittedSafePoint::new(
        request(),
        StepId::new(41).expect("a step identity"),
        StatefulWorkloadKind::Decode,
        versions.logical_versions_projection(),
        versions.numerical_lineages_projection(),
        fingerprint(),
        StepPositionAdvance::WorkloadAdvanced,
        resume_descriptor().address().expect("an address"),
    )
    .expect("a safe point")
}

pub(crate) fn source_head(safe_point: &CommittedSafePoint) -> CanonicalSourceHead {
    CanonicalSourceHead::seal(
        request(),
        StepCommitAnchor::Previous {
            commit: StepCommitId::new(40).expect("a commit identity"),
            commit_hash: hash("head-commit"),
        },
        hash("head-commit"),
        crate::body::safe_point_hash(safe_point).expect("a safe point hash"),
        resume_descriptor().address().expect("an address"),
        hash("state-publications"),
        Some(hash("outbox-head")),
    )
    .expect("a sealed head")
}

pub(crate) fn communicator() -> Communicator {
    let identity = TransferIdentity {
        tenant: tenant(),
        security_context: context_id(),
    };
    let limits =
        CollectiveLimits::new(64, 4_096, 256, 4_096).expect("no zero, nothing past a ceiling");
    let members = MemberSet::new(
        &[
            CollectiveEndpoint::new(node(SOURCE_NODE), identity),
            CollectiveEndpoint::new(node(TARGET_NODE), identity),
        ],
        &limits,
    )
    .expect("a two-node group");
    let topology =
        Topology::new(&[GroupWidth::new(2).expect("a width")], &members).expect("a topology");
    Communicator::new(
        CommunicatorId::new(1),
        members,
        topology,
        ControlEpoch::from_raw(EPOCH),
    )
    .expect("an active communicator")
}

/// One complete, valid handoff.
#[derive(Debug)]
pub(crate) struct Scenario {
    pub authority: AuthorizationStateMachine,
    pub claims: ImmutableHandoffClaims,
    pub descriptor: CanonicalResumeDescriptor,
    pub versions: StateVersionSet,
    pub activations: StateRepresentationActivationSet,
    pub outbox: PendingUnackedOutbox,
    pub safe_point: CommittedSafePoint,
    pub source_head: CanonicalSourceHead,
    pub body: HandoffImportBody,
    pub proof: HandoffDurabilityProof,
    pub import: HandoffImportCommitId,
}

impl Scenario {
    pub(crate) fn valid() -> Self {
        let claims = claims();
        let descriptor = resume_descriptor();
        let versions = version_set();
        let activations = activation_set();
        let outbox = pending_outbox();
        let safe_point = safe_point(&versions);
        let source_head = source_head(&safe_point);
        let body = HandoffImportBody::seal(HandoffImportBodyDraft {
            request: request(),
            tenant: tenant(),
            security_context: context_id(),
            security_claims: claims.address().expect("an address"),
            handoff_epoch: epoch(),
            source_head: source_head.address().expect("an address"),
            imported_safe_point: safe_point.clone(),
            imported_resume_descriptor: descriptor.address().expect("an address"),
            imported_state_versions: versions.clone(),
            state_representation_manifests: vec![
                hash("state-1-manifest"),
                hash("state-2-manifest"),
            ],
            target_representation_activations: activations.clone(),
            state_numerical_fingerprint: fingerprint(),
            durability: StepDurabilityClass::DurableLocal,
            recovery_payloads: Vec::new(),
            pending_outbox: outbox.address().expect("an address"),
            target_backend_incarnation: BackendIncarnationId::new(17)
                .expect("an incarnation identity"),
        })
        .expect("a sealed body");
        let payload_set = body.transitive_payload_set(&outbox).expect("a payload set");
        let proof = HandoffDurabilityProof::taken(
            HandoffDurabilityProofId::new(31).expect("a proof identity"),
            body.body_hash().expect("a body hash"),
            StepDurabilityClass::DurableLocal,
            DurableStoreId::new(2).expect("a store identity"),
            DurabilityDomainId::new(1).expect("a domain identity"),
            &payload_set,
            None,
        )
        .expect("a proof");
        Self {
            authority: authority(),
            claims,
            descriptor,
            versions,
            activations,
            outbox,
            safe_point,
            source_head,
            body,
            proof,
            import: HandoffImportCommitId::new(23).expect("an import identity"),
        }
    }

    /// The materialized view the target holds: exactly what the source committed.
    pub(crate) fn materialized(&self) -> Vec<MaterializedState> {
        self.versions
            .entries()
            .iter()
            .map(|entry| {
                MaterializedState::new(
                    entry.state(),
                    entry.numerical_lineage_root().clone(),
                    entry.error_contract(),
                )
            })
            .collect()
    }

    pub(crate) fn imported_states(&self) -> Vec<StateId> {
        self.versions
            .entries()
            .iter()
            .map(StateVersionSetEntry::state)
            .collect()
    }

    /// A verification input that passes.
    pub(crate) fn input(&self) -> HandoffVerificationInput {
        HandoffVerificationInput {
            request: request(),
            tenant: tenant(),
            security_context: context_id(),
            handoff_epoch: epoch(),
            source_head: Some(self.source_head.clone()),
            safe_point: Some(self.safe_point.clone()),
            imported_resume_descriptor: Some(self.descriptor.address().expect("an address")),
            state_versions: Some(self.versions.clone()),
            pending_outbox: Some(self.outbox.clone()),
            claims: Some(self.claims.clone()),
            activations: self.activations.clone(),
            imported_states: self.imported_states(),
            expected_activations: self.activations.clone(),
            materialized: self.materialized(),
            materialized_fingerprint: fingerprint(),
            source_fingerprint: fingerprint(),
            resume_chain: TransferredResumeChain::new(),
        }
    }

    /// The delta the source puts on the wire.
    pub(crate) fn delta(&self) -> HandoffDelta {
        HandoffDelta {
            request: request(),
            tenant: tenant(),
            security_context: context_id(),
            handoff_epoch: epoch(),
            claims: self.claims.clone(),
            source_head: self.source_head.clone(),
            safe_point: self.safe_point.clone(),
            imported_resume_descriptor: self.descriptor.address().expect("an address"),
            state_versions: self.versions.clone(),
            activations: self.activations.clone(),
            pending_outbox: self.outbox.clone(),
            state_representation_manifests: vec![
                hash("state-1-manifest"),
                hash("state-2-manifest"),
            ],
            state_numerical_fingerprint: fingerprint(),
            durability: StepDurabilityClass::DurableLocal,
            target_backend_incarnation: BackendIncarnationId::new(17)
                .expect("an incarnation identity"),
        }
    }

    /// Every payload the body names, with bytes, so the store has something to write.
    pub(crate) fn payloads(&self) -> Vec<(ContentHash, Vec<u8>)> {
        self.body
            .transitive_payload_set(&self.outbox)
            .expect("a payload set")
            .into_iter()
            .map(|reference| {
                let bytes = format!("payload for {reference}").into_bytes();
                (reference, bytes)
            })
            .collect()
    }

    /// A quorum certificate for the replicated class, for the tests that need one.
    pub(crate) fn quorum() -> QuorumCertificate {
        QuorumCertificate::reached(3, 2, hash("quorum-members")).expect("a reached quorum")
    }
}

/// The environment variable that moves the crash tests onto a real block device.
///
/// The default is the platform temporary directory, which on this host is `tmpfs` — where `fsync`
/// is a no-op and no run can distinguish a barrier that reached a platter from one that did not.
/// That is enough for what these tests assert, which is that a **reopened** store shows what the
/// medium holds and nothing an abandoned process remembered. It is **not** enough to claim
/// durability across a power loss, so the directory is overridable and the evidence records a run
/// on btrfs as well as the default one.
///
/// A name of this crate's own: `TENTA_WAL_TEST_DIR` already means "where `tenta-request-runtime`
/// puts its write-ahead log tests", and one variable meaning two things is the duplicate this tree
/// keeps paying for.
pub(crate) const HANDOFF_TEST_DIR_VARIABLE: &str = "TENTA_HANDOFF_TEST_DIR";

/// A directory this test may write to, emptied first so a previous run cannot answer for it.
pub(crate) fn scratch(name: &str) -> PathBuf {
    let mut path: PathBuf = std::env::var(HANDOFF_TEST_DIR_VARIABLE)
        .map_or_else(|_| std::env::temp_dir(), PathBuf::from);
    path.push(format!("tenta-distributed-{name}"));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("a scratch directory");
    path
}

/// A record medium that reads like the real one and refuses every exclusive install.
///
/// The fault-point walk needs a process that spends its `HandoffPublish` token and then dies before
/// the record reaches the medium. `InterruptingFileStore` used to play that part, and it cannot any
/// more: the ownership store's medium is an [`ExclusiveRecordMedium`], not a `BlockStore`. This is
/// the same injection against the same real directory — the reads go through, so the compare half
/// of the swap runs exactly as it does in production, and only the install refuses.
#[derive(Debug)]
pub(crate) struct RecordsThatRefuseToInstall {
    inner: DirectoryRecords,
    refusals: usize,
}

impl RecordsThatRefuseToInstall {
    /// Opens a real directory whose installs will refuse.
    pub(crate) fn open(root: &std::path::Path) -> RecordsThatRefuseToInstall {
        Self {
            inner: DirectoryRecords::open(root).expect("a medium"),
            refusals: 0,
        }
    }

    /// How many installs were actually refused. Asserted, so an injection that silently did not
    /// happen fails rather than passing quietly.
    pub(crate) const fn refusals(&self) -> usize {
        self.refusals
    }
}

impl ExclusiveRecordMedium for RecordsThatRefuseToInstall {
    fn install_exclusive(&mut self, _name: &str, _bytes: &[u8]) -> HandoffResult<ExclusiveInstall> {
        self.refusals += 1;
        Err(HandoffError::from(StateRefusal::StoreIo {
            kind: std::io::ErrorKind::PermissionDenied,
        }))
    }

    fn read_record(&self, name: &str) -> HandoffResult<Option<Vec<u8>>> {
        self.inner.read_record(name)
    }

    fn description(&self) -> String {
        format!("{} that refuses every install", self.inner.description())
    }
}

/// A block store that takes every write except the durability proof record.
///
/// Chapter 29 lists "provisional refcount" and "proof" as two fault points, and `stage` writes them
/// in that order. Without an injection between the two, a run that stopped "after the provisional
/// refcount" was byte-for-byte the run that stopped "after the proof": both wrote everything. This
/// is the one write that separates them, refused by name against a real directory.
#[derive(Debug)]
pub(crate) struct RefusingToWriteProofs {
    inner: tenta_state::tiering::persistent::FileBlockStore,
    refusals: usize,
}

impl RefusingToWriteProofs {
    pub(crate) fn open(root: &std::path::Path) -> Self {
        Self {
            inner: tenta_state::tiering::persistent::FileBlockStore::open(root).expect("a medium"),
            refusals: 0,
        }
    }

    /// How many proof writes were actually refused. Asserted, so an injection that silently did not
    /// happen fails rather than passing quietly.
    pub(crate) const fn refusals(&self) -> usize {
        self.refusals
    }
}

impl tenta_state::tiering::persistent::BlockStore for RefusingToWriteProofs {
    fn write(&mut self, name: &str, bytes: &[u8]) -> tenta_state::StateResult<()> {
        if name.starts_with("handoff-proof-") {
            self.refusals += 1;
            return Err(StateRefusal::StoreIo {
                kind: std::io::ErrorKind::PermissionDenied,
            });
        }
        self.inner.write(name, bytes)
    }

    fn barrier(&mut self) -> tenta_state::StateResult<()> {
        self.inner.barrier()
    }

    fn publish(&mut self, name: &str, bytes: &[u8]) -> tenta_state::StateResult<()> {
        self.inner.publish(name, bytes)
    }

    fn remove(&mut self, name: &str) -> tenta_state::StateResult<()> {
        self.inner.remove(name)
    }

    fn read(&self, name: &str) -> tenta_state::StateResult<Option<Vec<u8>>> {
        self.inner.read(name)
    }

    fn description(&self) -> String {
        format!(
            "{} that refuses every proof write",
            self.inner.description()
        )
    }
}
