// =============================================================================
// File: submission.rs
// Description: The durable intent to submit: its state machine, its resolution, and what it takes
//              to let go of a pin.
// Example: journal.open(intent)?; journal.resolve(id, &preconditions)?
// =============================================================================

//! Chapter 22 puts a durable record *before* anything is resolved, and the reason is what a crash
//! means. A process that died between pinning a representation and recording that it had pinned one
//! leaves a pin nobody owns; a process that died between recording an intent and dispatching leaves
//! a record that proves nothing was dispatched. The first is a leak, the second is evidence — and
//! the difference is entirely which one was written first.
//!
//! So the order is: journal the intent as [`IntentState::Resolving`], with the whole attempt key and
//! the admission already consumed; then resolve; then transition to [`IntentState::Prepared`]
//! **together with** the complete snapshot, in one journal operation. There is no point at which
//! `Prepared` is visible with a partial snapshot, because the snapshot and the state are one write.
//!
//! ## The state machine is a table
//!
//! [`IntentState::may_move_to`] is the whole of it. `Running` is not reachable without a durable
//! `Dispatched` — which is the point of `Dispatched` existing at all: its absence is the proof that
//! no authorised call was made. A terminal state has no successor, so nothing walks back.
//!
//! ## Releasing a pin needs evidence
//!
//! A timeout is not evidence. Neither is a cancellation, a crash or an ambiguous answer: all four
//! are things that happen when nobody knows whether the device is still reading the bytes.
//! [`LeaseReleaseEvidence`] lists the four things that *are* evidence, and
//! [`SubmissionJournal::release_pins`] takes one — and records which one, on the allocation itself,
//! so an audit asking *why* a pin was let go has an answer.
//!
//! ## The token is spent here, and in one place
//!
//! [`SubmissionJournal::open`] takes the `AdmissionBinding` **by value** and hands it to
//! [`crate::consumption::AdmissionConsumption`], which spends it in the authoritative
//! `tenta_security::OperationStore` of its own operation. This journal keeps no one-shot registry
//! of its own: it did until 2026-08-25, a `BTreeMap` in this process holding the same rule as the
//! durable store nothing called, and the two could not be told apart from here.
//!
//! ## The medium, and what it does not reach
//!
//! Until `TF-P02-045`'s round this journal had **no medium**: three maps in one process, so the
//! chapter's word *durable* covered nothing, and the fault-point tests here proved the resolver's
//! write **ordering** and nothing about a crash. It now writes every record through
//! `tenta-state`'s `BlockStore` — the same boundary [`crate::store::WalStepCommitStore`] uses — and
//! [`SubmissionJournal::recover`] rebuilds it from those bytes alone. See [`crate::journal`] for
//! the record format and for why replay drives the same transitions a caller does.
//!
//! What that does **not** reach is [`crate::flow::RequestFlow`]. The flow holds a journal on the
//! default in-process medium, so a `DurableLocal` request's flow still keeps its attempts exactly
//! as long as its process. Giving the flow a durable one means a third type parameter on
//! `RequestFlow`, which lands in `tenta-serving`'s construction sites, and whether it is *required*
//! for a class is the `requires_durable_consumption` question `TF-P02-045` puts in front of the
//! lead rather than answering. Named here rather than implied by a journal that has a medium.

use crate::canonical::{CanonicalReader, CanonicalWriter, schema};
use crate::consumption::{AdmissionConsumption, ConsumedAdmission};
use crate::error::{StepCommitRefusal, StepCommitResult, VariantSubject};
use crate::journal::{JournalRecord, OpenedRecord, decode_record, encode_record, record_name};
use crate::publication::StatePublicationContract;
use crate::verify::SubmissionIntent;
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::{
    BindingGeneration, ContentHash, PlanEpoch, RequestId, SecureClock, SecurityContextId,
    StateVersion, StepId, TenantId, WriterEpoch,
};
use tenta_executor::identity::{StateReadLeaseId, SubmissionIntentId};
use tenta_memory::RepresentationGeneration;
use tenta_security::AdmissionBinding;
use tenta_state::encoding::{NumericalLineageRoot, StateErrorContractId};
use tenta_state::identity::StateId;
use tenta_state::tiering::persistent::{BlockStore, RecordingStore};

/// Where one attempt to submit has got to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum IntentState {
    /// Journalled, admission consumed, state not yet resolved.
    Resolving,
    /// Resolved: the whole snapshot and every pin are durable.
    Prepared,
    /// Durably recorded as handed to the backend. Its absence is the proof that nothing was.
    Dispatched,
    /// The backend acknowledged it.
    Running,
    /// Finished, one way or another.
    Terminal,
    /// The backend's answer does not say whether it ran. Not terminal: an ambiguous attempt still
    /// holds its pins.
    Ambiguous,
}

impl IntentState {
    pub const ALL: &'static [Self] = &[
        Self::Resolving,
        Self::Prepared,
        Self::Dispatched,
        Self::Running,
        Self::Terminal,
        Self::Ambiguous,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Resolving => "resolving",
            Self::Prepared => "prepared",
            Self::Dispatched => "dispatched",
            Self::Running => "running",
            Self::Terminal => "terminal",
            Self::Ambiguous => "ambiguous",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Resolving => 0,
            Self::Prepared => 1,
            Self::Dispatched => 2,
            Self::Running => 3,
            Self::Terminal => 4,
            Self::Ambiguous => 5,
        }
    }

    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }

    /// The one table, and it is chapter 22's.
    ///
    /// `Resolving` may abort straight to `Terminal`, which is what recovery does to an orphan.
    /// `Running` is reachable only from `Dispatched`. `Ambiguous` is reachable from the two states
    /// where the backend might have been called, and resolves either way. Nothing leaves
    /// `Terminal`.
    ///
    /// `Dispatched -> Terminal` is the arm chapter 22 names — "`Dispatched → Terminal` po terminal
    /// query" — and this table omitted. Without it a dispatched attempt whose authoritative
    /// terminal query answered could only be recorded through `Ambiguous`, which stamps a
    /// definitively answered attempt as unanswered and, by this file's own rule, then refuses to
    /// release its pins.
    #[must_use]
    pub const fn may_move_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Resolving, Self::Prepared)
                | (Self::Resolving, Self::Terminal)
                | (Self::Prepared, Self::Dispatched)
                | (Self::Prepared, Self::Terminal)
                | (Self::Dispatched, Self::Running)
                | (Self::Dispatched, Self::Terminal)
                | (Self::Dispatched, Self::Ambiguous)
                | (Self::Running, Self::Terminal)
                | (Self::Running, Self::Ambiguous)
                | (Self::Ambiguous, Self::Terminal)
        )
    }

    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Terminal)
    }
}

impl fmt::Display for IntentState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Everything that identifies one attempt.
///
/// Sealed under a domain-separated hash covering every other field. Two attempts that differ
/// anywhere are different attempts, which is what makes a retry findable and a different submit
/// distinguishable from it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttemptKey {
    request: RequestId,
    step: StepId,
    tenant: TenantId,
    context: SecurityContextId,
    plan_epoch: PlanEpoch,
    binding_generation: BindingGeneration,
    payload_hash: ContentHash,
    claims_root: ContentHash,
    canonical_hash: ContentHash,
}

impl AttemptKey {
    /// Seals a key.
    #[allow(clippy::too_many_arguments)]
    pub fn seal(
        request: RequestId,
        step: StepId,
        tenant: TenantId,
        context: SecurityContextId,
        plan_epoch: PlanEpoch,
        binding_generation: BindingGeneration,
        payload_hash: ContentHash,
        claims_root: ContentHash,
    ) -> StepCommitResult<Self> {
        let mut writer = CanonicalWriter::new();
        writer.text("submission-attempt-key");
        writer.u64(request.get());
        writer.u64(step.get());
        writer.u64(tenant.get());
        writer.u64(context.get());
        writer.u64(plan_epoch.get());
        writer.u64(binding_generation.get());
        writer.digest(&payload_hash);
        writer.digest(&claims_root);
        let canonical_hash = writer.hash(schema("submission-attempt-key", 1)?)?;
        Ok(Self {
            request,
            step,
            tenant,
            context,
            plan_epoch,
            binding_generation,
            payload_hash,
            claims_root,
            canonical_hash,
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
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    #[must_use]
    pub const fn context(&self) -> SecurityContextId {
        self.context
    }

    #[must_use]
    pub const fn plan_epoch(&self) -> PlanEpoch {
        self.plan_epoch
    }

    #[must_use]
    pub const fn binding_generation(&self) -> BindingGeneration {
        self.binding_generation
    }

    #[must_use]
    pub const fn payload_hash(&self) -> &ContentHash {
        &self.payload_hash
    }

    #[must_use]
    pub const fn claims_root(&self) -> &ContentHash {
        &self.claims_root
    }

    #[must_use]
    pub const fn canonical_hash(&self) -> &ContentHash {
        &self.canonical_hash
    }
}

/// What one state has to be for this submit to be the submit it claims to be.
///
/// Every field is compared in one transaction before any pin is taken. Chapter 22 lists them and
/// the list is the struct: a precondition that is not a field is a precondition nobody checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatePrecondition {
    state: StateId,
    version: StateVersion,
    writer_epoch: WriterEpoch,
    anchor: ContentHash,
    fingerprint: ContentHash,
    lineage_root: NumericalLineageRoot,
    error_contract: StateErrorContractId,
    encoding_map_root: ContentHash,
    representation_generation: RepresentationGeneration,
    block_replica_set_root: ContentHash,
}

impl StatePrecondition {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn new(
        state: StateId,
        version: StateVersion,
        writer_epoch: WriterEpoch,
        anchor: ContentHash,
        fingerprint: ContentHash,
        lineage_root: NumericalLineageRoot,
        error_contract: StateErrorContractId,
        encoding_map_root: ContentHash,
        representation_generation: RepresentationGeneration,
        block_replica_set_root: ContentHash,
    ) -> Self {
        Self {
            state,
            version,
            writer_epoch,
            anchor,
            fingerprint,
            lineage_root,
            error_contract,
            encoding_map_root,
            representation_generation,
            block_replica_set_root,
        }
    }

    #[must_use]
    pub const fn state(&self) -> StateId {
        self.state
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
    pub const fn anchor(&self) -> &ContentHash {
        &self.anchor
    }

    #[must_use]
    pub const fn representation_generation(&self) -> RepresentationGeneration {
        self.representation_generation
    }

    /// Every field, in a fixed order, so the requirement hash and the comparison read one list.
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text("state-precondition");
        writer.u64(self.state.get());
        writer.u64(self.version.get());
        writer.u64(self.writer_epoch.get());
        writer.digest(&self.anchor);
        writer.digest(&self.fingerprint);
        writer.digest(self.lineage_root.hash());
        writer.u64(self.error_contract.get());
        writer.digest(&self.encoding_map_root);
        writer.u64(self.representation_generation.get());
        writer.digest(&self.block_replica_set_root);
    }

    /// The same ten fields, for the journal record that has to be able to read them back.
    ///
    /// It writes through [`Self::encode`] and then nothing else: the record **is** the canonical
    /// encoding, so there is one description of what a precondition is and a field added to the
    /// struct reaches both the requirement hash and the medium or neither.
    pub(crate) fn write_record(&self, writer: &mut CanonicalWriter) {
        self.encode(writer);
    }

    /// Reads a precondition back from a journal record, in the order [`Self::encode`] writes.
    pub(crate) fn read_record(reader: &mut CanonicalReader<'_>) -> StepCommitResult<Self> {
        let label = reader.text()?;
        if label != "state-precondition" {
            return Err(StepCommitRefusal::UnknownVariant {
                subject: VariantSubject::RecordKind,
                code: label.len() as u32,
            });
        }
        Ok(Self {
            state: StateId::new(reader.u64()?)?,
            version: StateVersion::from_raw(reader.u64()?),
            writer_epoch: WriterEpoch::from_raw(reader.u64()?),
            anchor: reader.digest()?,
            fingerprint: reader.digest()?,
            lineage_root: NumericalLineageRoot::from_hash(reader.digest()?),
            error_contract: StateErrorContractId::new(reader.u64()?)?,
            encoding_map_root: reader.digest()?,
            representation_generation: RepresentationGeneration::from_raw(reader.u64()?),
            block_replica_set_root: reader.digest()?,
        })
    }

    /// The hash of this requirement, for the allocation key that names it.
    pub fn requirement_hash(&self) -> StepCommitResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.encode(&mut writer);
        writer.hash(schema("state-precondition", 1)?)
    }
}

/// What a resolution produced: one identity for the whole thing, and every pin.
///
/// It is written with the transition to `Prepared` in one operation, so there is no observable
/// snapshot that is missing a pin. A submit that reads no state still gets an identity — a
/// snapshot of nothing is a snapshot, and having one means recovery does not have to tell "no state"
/// from "did not get that far".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedStateSnapshot {
    id: ContentHash,
    pins: Vec<(StateId, StateReadLeaseId)>,
}

impl ResolvedStateSnapshot {
    /// Seals a snapshot over the preconditions it resolved and the pins it took.
    pub fn seal(
        preconditions: &[StatePrecondition],
        mut pins: Vec<(StateId, StateReadLeaseId)>,
    ) -> StepCommitResult<Self> {
        pins.sort_by_key(|(state, _)| state.get());
        let mut writer = CanonicalWriter::new();
        writer.text("resolved-state-snapshot");
        writer.list(preconditions.len());
        for precondition in preconditions {
            precondition.encode(&mut writer);
        }
        writer.list(pins.len());
        for (state, lease) in &pins {
            writer.u64(state.get());
            writer.u64(lease.get());
        }
        let id = writer.hash(schema("resolved-state-snapshot", 1)?)?;
        Ok(Self { id, pins })
    }

    /// Rebuilds a snapshot from a journal record.
    ///
    /// The identity is taken from the record rather than re-sealed, because re-sealing would need
    /// the preconditions the *caller* sealed over and a replay only has the ones on file. The
    /// record's own checksum is what protects both halves, and a snapshot whose identity did not
    /// survive the medium is a refused record rather than a re-derived one.
    pub(crate) const fn from_record(
        id: ContentHash,
        pins: Vec<(StateId, StateReadLeaseId)>,
    ) -> Self {
        Self { id, pins }
    }

    #[must_use]
    pub const fn id(&self) -> &ContentHash {
        &self.id
    }

    #[must_use]
    pub fn pins(&self) -> &[(StateId, StateReadLeaseId)] {
        &self.pins
    }
}

/// The four things that are evidence a pin may go.
///
/// A timeout, a cancellation, a crash and an ambiguous answer are not on the list, and that is the
/// list's purpose: each of them is a moment when nobody knows whether the device is still reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum LeaseReleaseEvidence {
    /// The authoritative store answered terminally for this attempt.
    TerminalQuery,
    /// The completion event for the ticket that took the pin.
    Completion,
    /// A fence the backend confirmed.
    ConfirmedFence,
    /// The device was reset, so nothing of the previous world is reading anything.
    DeviceReset,
}

impl LeaseReleaseEvidence {
    pub const ALL: &'static [Self] = &[
        Self::TerminalQuery,
        Self::Completion,
        Self::ConfirmedFence,
        Self::DeviceReset,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TerminalQuery => "a terminal query",
            Self::Completion => "a completion",
            Self::ConfirmedFence => "a confirmed fence",
            Self::DeviceReset => "a device reset",
        }
    }

    /// This kind's position in [`Self::ALL`], and the only thing binding that hand-written array to
    /// the enum. The match is exhaustive, so a variant added to the enum does not compile until it
    /// is given an ordinal, and `all_tables_are_bound_to_their_enum_by_an_ordinal` then requires
    /// that ordinal to index `ALL` back to the variant — which the array cannot do unless it grew
    /// too.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::TerminalQuery => 0,
            Self::Completion => 1,
            Self::ConfirmedFence => 2,
            Self::DeviceReset => 3,
        }
    }

    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }
}

impl fmt::Display for LeaseReleaseEvidence {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Where one allocation record has got to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum AllocationState {
    /// The key is journalled and the allocator has not been called.
    Recorded,
    /// The allocator answered and the lease identifier is on file.
    Allocated,
    /// Recovery is taking it back.
    Releasing,
    /// Every entry has a verified tombstone and the registry confirms no lease remains.
    Released,
}

impl AllocationState {
    pub const ALL: &'static [Self] = &[
        Self::Recorded,
        Self::Allocated,
        Self::Releasing,
        Self::Released,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Recorded => "recorded",
            Self::Allocated => "allocated",
            Self::Releasing => "releasing",
            Self::Released => "released",
        }
    }

    /// This kind's position in [`Self::ALL`], and the only thing binding that hand-written array to
    /// the enum. The match is exhaustive, so a variant added to the enum does not compile until it
    /// is given an ordinal, and `all_tables_are_bound_to_their_enum_by_an_ordinal` then requires
    /// that ordinal to index `ALL` back to the variant — which the array cannot do unless it grew
    /// too.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Recorded => 0,
            Self::Allocated => 1,
            Self::Releasing => 2,
            Self::Released => 3,
        }
    }

    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }

    /// The one table. Neither `Releasing` nor `Released` goes back onto the preparation path.
    #[must_use]
    pub const fn may_move_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Recorded, Self::Allocated)
                | (Self::Recorded, Self::Releasing)
                | (Self::Allocated, Self::Releasing)
                | (Self::Releasing, Self::Released)
        )
    }
}

impl fmt::Display for AllocationState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The key one physical allocation is found by.
///
/// The hash is domain-separated and covers the intent, the ordinal and the requirement it was made
/// for. After a lookup the fields are compared as well — a hash is a bucket, and comparing only the
/// hash is how a collision or an ABA becomes an adopted allocation belonging to somebody else.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocationKey {
    intent: SubmissionIntentId,
    ordinal: u32,
    requirement: ContentHash,
    canonical_hash: ContentHash,
}

impl AllocationKey {
    pub fn seal(
        intent: SubmissionIntentId,
        ordinal: u32,
        requirement: ContentHash,
    ) -> StepCommitResult<Self> {
        let mut writer = CanonicalWriter::new();
        writer.text("resolver-allocation-key");
        writer.u64(intent.get());
        writer.u32(ordinal);
        writer.digest(&requirement);
        let canonical_hash = writer.hash(schema("resolver-allocation-key", 1)?)?;
        Ok(Self {
            intent,
            ordinal,
            requirement,
            canonical_hash,
        })
    }

    #[must_use]
    pub const fn intent(&self) -> SubmissionIntentId {
        self.intent
    }

    #[must_use]
    pub const fn ordinal(&self) -> u32 {
        self.ordinal
    }

    #[must_use]
    pub const fn requirement(&self) -> &ContentHash {
        &self.requirement
    }

    #[must_use]
    pub const fn canonical_hash(&self) -> &ContentHash {
        &self.canonical_hash
    }

    /// Whether two keys are the same key, field by field.
    #[must_use]
    pub fn same_as(&self, other: &Self) -> bool {
        self.intent == other.intent
            && self.ordinal == other.ordinal
            && self.requirement == other.requirement
    }
}

/// One physical allocation the resolver made or is taking back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolverAllocationRecord {
    key: AllocationKey,
    state: AllocationState,
    lease: Option<StateReadLeaseId>,
    /// What proved the entry gone, once it has been. A collector that crashes and reruns sees it,
    /// and an audit asking *why* this pin was released has the answer rather than a flag.
    tombstone: Option<LeaseReleaseEvidence>,
}

impl ResolverAllocationRecord {
    #[must_use]
    pub const fn key(&self) -> &AllocationKey {
        &self.key
    }

    #[must_use]
    pub const fn state(&self) -> AllocationState {
        self.state
    }

    #[must_use]
    pub const fn lease(&self) -> Option<StateReadLeaseId> {
        self.lease
    }

    #[must_use]
    pub const fn has_tombstone(&self) -> bool {
        self.tombstone.is_some()
    }

    /// Which of the four declared facts released this allocation's lease.
    #[must_use]
    pub const fn tombstone_evidence(&self) -> Option<LeaseReleaseEvidence> {
        self.tombstone
    }
}

/// Everything the journal holds about one attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubmissionIntentRecord {
    id: SubmissionIntentId,
    key: AttemptKey,
    state: IntentState,
    /// The publication contracts this attempt promised. The same value `TF-P02-016`'s store
    /// compares the commit against, carried here so the two cannot drift.
    intent: SubmissionIntent,
    preconditions: Vec<StatePrecondition>,
    snapshot: Option<ResolvedStateSnapshot>,
    /// The admission this attempt consumed, by its work identifier and canonical payload hash.
    ///
    /// `TF-P02-018` owns what an admission is; this is the identity of the one that was consumed,
    /// so a record on a reopened journal names the token rather than a counter somebody minted.
    admission: ConsumedAdmission,
    /// The content-addressed proof that authorised taking this attempt's allocations back.
    release_proof: Option<NoDispatchProof>,
    /// The canonical hash of the complete tombstone set, once every entry has one.
    tombstones_hash: Option<ContentHash>,
}

impl SubmissionIntentRecord {
    #[must_use]
    pub const fn id(&self) -> SubmissionIntentId {
        self.id
    }

    #[must_use]
    pub const fn key(&self) -> &AttemptKey {
        &self.key
    }

    #[must_use]
    pub const fn state(&self) -> IntentState {
        self.state
    }

    #[must_use]
    pub const fn intent(&self) -> &SubmissionIntent {
        &self.intent
    }

    #[must_use]
    pub fn preconditions(&self) -> &[StatePrecondition] {
        &self.preconditions
    }

    /// The snapshot, once the attempt is prepared. `None` while it is resolving, and never partial.
    #[must_use]
    pub const fn snapshot(&self) -> Option<&ResolvedStateSnapshot> {
        self.snapshot.as_ref()
    }

    /// The admission this attempt consumed.
    #[must_use]
    pub const fn admission(&self) -> &ConsumedAdmission {
        &self.admission
    }

    /// The proof that authorised the release, once one has been offered.
    #[must_use]
    pub const fn release_proof(&self) -> Option<&NoDispatchProof> {
        self.release_proof.as_ref()
    }

    /// The canonical hash binding the complete set of tombstones, once the release finished.
    #[must_use]
    pub const fn tombstones_hash(&self) -> Option<&ContentHash> {
        self.tombstones_hash.as_ref()
    }

    #[must_use]
    pub fn expected_state_publications(&self) -> &[StatePublicationContract] {
        self.intent.expected_state_publications()
    }

    #[cfg(test)]
    pub(crate) fn without_snapshot(&self) -> Self {
        let mut record = self.clone();
        record.snapshot = None;
        record
    }
}

/// Immutable captured view of one journal record after preparation.
///
/// The captured snapshot is neither the journal's current lifecycle state nor a dispatch
/// permission or proof of a physical state lease.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedStepContext {
    record: SubmissionIntentRecord,
}

impl PreparedStepContext {
    /// Captures a record only after it is prepared and has a complete snapshot.
    pub fn from_prepared_record(record: &SubmissionIntentRecord) -> StepCommitResult<Self> {
        if record.state() != IntentState::Prepared {
            return Err(StepCommitRefusal::IllegalIntentTransition {
                intent: record.id().get(),
                from: record.state(),
                to: IntentState::Prepared,
            });
        }
        if record.snapshot().is_none() {
            return Err(StepCommitRefusal::PreparedWithoutSnapshot {
                intent: record.id().get(),
            });
        }
        Ok(Self {
            record: record.clone(),
        })
    }

    #[must_use]
    pub const fn record(&self) -> &SubmissionIntentRecord {
        &self.record
    }
}

/// What the resolver does, and where it can be interrupted.
///
/// Every variant is a point at which a write can be refused. The harness stops the journal there
/// and the test inspects it, which is how `prepared_is_never_visible_partially` is a statement
/// about the resolver's write ordering — now read back through [`SubmissionJournal::recover`], so
/// it is a statement about the medium as well.
///
/// These four are the resolver's writes and nothing else. The release path writes records too and
/// has no position here, which is why [`SubmissionJournal`] passes this step only where one is
/// true: a release record labelled `publish prepared` would be a fault point naming the wrong
/// operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ResolverStep {
    /// The intent record, with the attempt key and the admission consumed.
    JournalResolving,
    /// One allocation key, before the allocator is called.
    RecordAllocationKey,
    /// The allocator answered; the lease identifier goes on file.
    RecordAllocatedLease,
    /// The snapshot and the transition to `Prepared`, as one write.
    PublishPrepared,
}

impl ResolverStep {
    pub const SEQUENCE: [Self; 4] = [
        Self::JournalResolving,
        Self::RecordAllocationKey,
        Self::RecordAllocatedLease,
        Self::PublishPrepared,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::JournalResolving => "journal resolving",
            Self::RecordAllocationKey => "record allocation key",
            Self::RecordAllocatedLease => "record allocated lease",
            Self::PublishPrepared => "publish prepared",
        }
    }

    /// This step's position in [`Self::SEQUENCE`], with the same job as every other `code` in this
    /// crate: the exhaustive match forces a new variant to be given an ordinal, and the round-trip
    /// test forces the hand-written array to hold it.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::JournalResolving => 0,
            Self::RecordAllocationKey => 1,
            Self::RecordAllocatedLease => 2,
            Self::PublishPrepared => 3,
        }
    }

    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::SEQUENCE.get(code as usize).copied()
    }
}

impl fmt::Display for ResolverStep {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The durable record of every attempt and every allocation.
///
/// ## The medium
///
/// One [`BlockStore`], the same I/O boundary [`crate::store::WalStepCommitStore`] writes through.
/// Every write is one [`JournalRecord`] installed under its own name and then a barrier, so a
/// process that dies leaves a **prefix** of the records and never half of one: `publish` is the
/// atomic install of a name, which is the property the persistent tier already proved.
///
/// The type parameter carries the medium and defaults to [`RecordingStore`], which keeps the
/// records in this process. That default is what an `Ephemeral` request gets and it is honest about
/// itself — records exactly as durable as the flow that wrote them — in the same way
/// [`crate::store::InMemoryStepCommitStore`] is. Wiring a durable medium all the way into
/// [`crate::flow::RequestFlow`] is **not** done here; see this module's header for why.
///
/// ## Where a write can be refused
///
/// Two places, and they are different facts. `interrupting_after` stops the journal after a number
/// of its own writes and is the resolver's fault harness — a statement about ordering. The medium's
/// own interruption stops the *bytes*, which is what a dead process looks like, and the recovery
/// afterwards reads a store reopened over what was actually installed.
///
/// A refused medium write **poisons** the journal. After one, the in-process maps and the medium
/// can no longer be assumed to agree — the record may have been installed and the barrier refused —
/// so every later call is refused rather than answered from a state the medium does not hold.
#[derive(Debug)]
pub struct SubmissionJournal<S: BlockStore = RecordingStore> {
    intents: BTreeMap<u64, SubmissionIntentRecord>,
    allocations: BTreeMap<(u64, u32), ResolverAllocationRecord>,
    medium: S,
    writes: usize,
    stop_after: Option<usize>,
    next_intent: u64,
    /// How many records this journal has ever written, across restarts.
    ///
    /// This is the linearisation position a [`NoDispatchProof`] is compared against: a proof read
    /// at a position the journal has since moved past rules out nothing that happened in between.
    /// It is not held in memory across a restart — it is the number of records on the medium.
    position: u64,
    /// The first position the medium holds: the records before it belonged to attempts that were let go.
    first: u64,
    /// Where the records of each held attempt begin.
    began: BTreeMap<u64, u64>,
    /// Whether a medium write was refused. See the type's own note.
    poisoned: bool,
}

/// **The keys of every allocation `intent` owns**, as a range of the allocation map, whose keys are
/// `(intent, ordinal)` (TF-P02-026, 128 clients): the same records in the same order the filters over
/// the whole map answered, read without visiting every other attempt's — one request's journal
/// holds every step's allocations, so a filter over all of them grew with the answer's length.
const fn owned_by(intent: u64) -> std::ops::RangeInclusive<(u64, u32)> {
    (intent, 0)..=(intent, u32::MAX)
}

impl SubmissionJournal<RecordingStore> {
    /// A journal whose records live exactly as long as this process.
    #[must_use]
    pub fn new() -> Self {
        Self::over(RecordingStore::new())
    }
}

impl Default for SubmissionJournal<RecordingStore> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: BlockStore> SubmissionJournal<S> {
    /// An empty journal over a medium.
    ///
    /// It does **not** read the medium. [`Self::recover`] is the door that does, and keeping the
    /// two apart is what makes "this journal replayed what was there" a different statement from
    /// "this journal was handed a store".
    #[must_use]
    pub fn over(medium: S) -> Self {
        Self {
            intents: BTreeMap::new(),
            allocations: BTreeMap::new(),
            medium,
            writes: 0,
            stop_after: None,
            next_intent: 1,
            position: 0,
            first: 1,
            began: BTreeMap::new(),
            poisoned: false,
        }
    }

    /// Replays what is on the medium into a fresh journal.
    ///
    /// This is what a restart does, and it is the only way the maps are ever populated from the
    /// medium: nothing of the previous process is carried across, so what comes back is a function
    /// of the bytes and of nothing else.
    ///
    /// Replay stops at the first position the medium does not hold. Every record is one atomic
    /// install, so what a crash leaves is a prefix, and a record beyond a gap is a record whose
    /// predecessor never reached the medium — replaying it would be inventing an order the writer
    /// never wrote.
    pub fn recover(medium: S) -> StepCommitResult<Self> {
        let mut journal = Self::over(medium);
        journal.replay()?;
        Ok(journal)
    }

    fn replay(&mut self) -> StepCommitResult<()> {
        if let Some(head) = self
            .medium
            .read(crate::journal::HEAD_NAME)
            .map_err(StepCommitRefusal::from)?
        {
            self.first = crate::journal::decode_head(&head)?;
        }
        let mut position = self.first.saturating_sub(1);
        self.position = position;
        loop {
            let next = position
                .checked_add(1)
                .ok_or(StepCommitRefusal::SequenceExhausted)?;
            let Some(bytes) = self
                .medium
                .read(&record_name(next))
                .map_err(StepCommitRefusal::from)?
            else {
                break;
            };
            let record = decode_record(&bytes, next)?;
            self.position = next;
            // attempts may overlap, so one that was let go may have records behind the first of an attempt that is held
            let held = self.began.keys().next();
            if held.is_none_or(|oldest| record.intent() >= *oldest) {
                self.apply(&record)?;
            }
            position = next;
        }
        Ok(())
    }

    /// **Lets the settled attempts go, all but the newest one**: chapter 22's joint collection of an intent and its
    /// allocation records. An attempt is settled once it is terminal and every lease of it has its tombstone. The oldest go
    /// first and nothing behind an unsettled one does, so what the medium holds stays one run of records. An attempt that
    /// was let go is unknown from then on, and an allocation under its key is refused.
    ///
    /// Without it a request kept 5.8 KB of its journal for every token of its answer (TF-P02-142).
    pub fn collect_settled(&mut self) -> StepCommitResult<usize> {
        self.admit_use()?;
        let newest = self.began.keys().next_back().copied();
        let settled: Vec<u64> = self
            .began
            .keys()
            .copied()
            .take_while(|intent| Some(*intent) != newest && self.is_settled(*intent))
            .collect();
        let first = self.began.values().nth(settled.len()).copied();
        let Some(first) = first.filter(|first| *first > self.first) else {
            return Ok(0);
        };
        let head = crate::journal::encode_head(first)?;
        let removed = self
            .medium
            .publish(crate::journal::HEAD_NAME, &head)
            .and_then(|()| self.medium.barrier())
            .and_then(|()| {
                (self.first..first).try_for_each(|gone| self.medium.remove(&record_name(gone)))
            });
        if let Err(refusal) = removed {
            self.poisoned = true;
            return Err(StepCommitRefusal::from(refusal));
        }
        self.first = first;
        for intent in &settled {
            self.began.remove(intent);
            self.intents.remove(intent);
            while let Some((&key, _)) = self.allocations.range(owned_by(*intent)).next() {
                self.allocations.remove(&key);
            }
        }
        Ok(settled.len())
    }

    /// Whether nothing of an attempt is open any more: it is terminal and each of its allocations is released.
    fn is_settled(&self, intent: u64) -> bool {
        let terminal = |record: &SubmissionIntentRecord| record.state().is_terminal();
        self.intents.get(&intent).is_some_and(terminal)
            && self
                .allocations
                .range(owned_by(intent))
                .all(|(_, record)| record.state() == AllocationState::Released)
    }

    /// The same journal, told to stop after `count` of its own writes.
    #[must_use]
    pub fn interrupting_after(mut self, count: usize) -> Self {
        self.stop_after = Some(count);
        self
    }

    /// Stops after the requested number of subsequent journal writes.
    #[cfg(test)]
    pub(crate) fn interrupt_after_writes(&mut self, count: usize) {
        self.stop_after = Some(self.writes.saturating_add(count));
    }

    /// The medium, for the harness that reopens it.
    #[must_use]
    pub const fn medium(&self) -> &S {
        &self.medium
    }

    /// The journal's linearisation position: how many records it has ever written.
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    /// How many records the medium holds, and of how many attempts.
    #[must_use]
    pub fn held(&self) -> (u64, usize) {
        (
            (self.position + 1).saturating_sub(self.first),
            self.began.len(),
        )
    }

    /// How many writes this journal has applied since it was opened.
    #[must_use]
    pub const fn writes(&self) -> usize {
        self.writes
    }

    /// Journals a new attempt as `Resolving`, consuming its admission.
    ///
    /// This is the first write and it happens before anything is resolved: after it, a record
    /// exists saying an attempt was authorised and nothing was dispatched.
    ///
    /// **The token arrives by value and is spent here.** Chapter 22 puts the consumption at the
    /// `Resolving` record — *"with the admission already consumed"* — so the consumption and the
    /// record are one call rather than two a caller could take one of. Until 2026-08-25 this took
    /// `&AdmissionBinding` and kept its own `consumed: BTreeMap` beside
    /// `tenta_security::OperationStore`: a second one-shot registry, in memory, holding the same
    /// rule as the authoritative store nothing called. The map is gone and the rule has one home —
    /// `consumption` spends the token in the store its operation names, and a token offered twice
    /// comes back as `SecurityRefusal::AdmissionAlreadyConsumed` from there.
    ///
    /// Order inside: the token is spent first, then the record is written. A refused write
    /// therefore leaves a spent token and no attempt, which is the safe half of the pair — the
    /// token authorised nothing and cannot be presented again. The reverse, a record of an attempt
    /// whose token was never spent, is the defect.
    pub fn open(
        &mut self,
        key: AttemptKey,
        intent: SubmissionIntent,
        preconditions: Vec<StatePrecondition>,
        admission: AdmissionBinding,
        consumption: &mut AdmissionConsumption,
        clock: &dyn SecureClock,
    ) -> StepCommitResult<SubmissionIntentId> {
        self.admit_use()?;
        let admission = consumption.consume(admission, clock)?;
        let raw = self.next_intent;
        let id = SubmissionIntentId::new(raw).map_err(|_| StepCommitRefusal::ZeroIdentity {
            subject: "submission intent",
        })?;
        let record = JournalRecord::Opened(Box::new(OpenedRecord {
            id: raw,
            key,
            intent,
            preconditions,
            admission,
        }));
        self.write(Some(ResolverStep::JournalResolving), &record)?;
        self.apply(&record)?;
        Ok(id)
    }

    /// Every attempt that has not reached a terminal answer, oldest first.
    ///
    /// What a drain has to work through. An attempt is in this list because something stopped
    /// between its `Resolving` record and its terminal one — a refused commit, a store that would
    /// not write, a backend that did not answer — and each of them still holds whatever pins its
    /// snapshot took. Ordered by intent identifier so a drain that runs twice runs the same way.
    #[must_use]
    pub fn unresolved(&self) -> Vec<SubmissionIntentId> {
        self.intents
            .values()
            .filter(|record| !record.state().is_terminal())
            .map(SubmissionIntentRecord::id)
            .collect()
    }

    /// The record of one attempt.
    pub fn record(&self, intent: SubmissionIntentId) -> StepCommitResult<&SubmissionIntentRecord> {
        self.intents
            .get(&intent.get())
            .ok_or(StepCommitRefusal::UnknownIntent {
                intent: intent.get(),
            })
    }

    /// Records an allocation key before the allocator is called.
    ///
    /// Idempotent: the same key recorded again returns what is on file, after comparing the fields
    /// rather than the hash. That is what makes a crash between the record and the allocator
    /// survivable — the retry finds its own entry instead of making a second allocation.
    pub fn record_allocation(
        &mut self,
        key: AllocationKey,
    ) -> StepCommitResult<ResolverAllocationRecord> {
        self.admit_use()?;
        let slot = (key.intent().get(), key.ordinal());
        if let Some(existing) = self.allocations.get(&slot) {
            if !existing.key().same_as(&key) {
                return Err(StepCommitRefusal::AllocationKeyCollision {
                    intent: key.intent().get(),
                    ordinal: key.ordinal(),
                });
            }
            return Ok(existing.clone());
        }
        // an attempt that was let go had its tombstones: its key makes no second lease
        if self.began.keys().next().is_some_and(|held| slot.0 < *held) {
            return Err(StepCommitRefusal::UnknownIntent { intent: slot.0 });
        }
        let record = JournalRecord::AllocationRecorded { key };
        self.write(Some(ResolverStep::RecordAllocationKey), &record)?;
        self.apply(&record)?;
        self.allocations
            .get(&slot)
            .cloned()
            .ok_or(StepCommitRefusal::UnknownAllocation {
                intent: slot.0,
                ordinal: slot.1,
            })
    }

    /// Puts the allocator's answer on file.
    pub fn record_allocated(
        &mut self,
        key: &AllocationKey,
        lease: StateReadLeaseId,
    ) -> StepCommitResult<()> {
        self.admit_use()?;
        let slot = (key.intent().get(), key.ordinal());
        let Some(record) = self.allocations.get(&slot) else {
            return Err(StepCommitRefusal::UnknownAllocation {
                intent: key.intent().get(),
                ordinal: key.ordinal(),
            });
        };
        if !record.key().same_as(key) {
            return Err(StepCommitRefusal::AllocationKeyCollision {
                intent: key.intent().get(),
                ordinal: key.ordinal(),
            });
        }
        if record.state() == AllocationState::Allocated && record.lease() == Some(lease) {
            return Ok(());
        }
        Self::admit_allocation_transition(record.state(), AllocationState::Allocated, key)?;
        let record = JournalRecord::AllocationAllocated {
            intent: slot.0,
            ordinal: slot.1,
            lease: lease.get(),
        };
        self.write(Some(ResolverStep::RecordAllocatedLease), &record)?;
        self.apply(&record)
    }

    /// The snapshot and the transition to `Prepared`, as one write.
    ///
    /// One write is the whole property: there is no moment at which the record says `Prepared` and
    /// the snapshot is missing a pin, because the two are the same record on the medium.
    pub fn publish_prepared(
        &mut self,
        intent: SubmissionIntentId,
        snapshot: ResolvedStateSnapshot,
    ) -> StepCommitResult<()> {
        self.admit_use()?;
        let record = self.record(intent)?;
        Self::admit_intent_transition(record.state(), IntentState::Prepared, intent)?;
        // Every precondition has a pin. A snapshot short of that is not a snapshot.
        for precondition in record.preconditions() {
            if !snapshot
                .pins()
                .iter()
                .any(|(state, _)| *state == precondition.state())
            {
                return Err(StepCommitRefusal::SnapshotMissingPin {
                    state: precondition.state().get(),
                });
            }
        }
        let record = JournalRecord::Prepared {
            intent: intent.get(),
            snapshot: snapshot.id().clone(),
            pins: snapshot
                .pins()
                .iter()
                .map(|(state, lease)| (state.get(), lease.get()))
                .collect(),
        };
        self.write(Some(ResolverStep::PublishPrepared), &record)?;
        self.apply(&record)
    }

    /// Moves an attempt on, refusing anything not on the table.
    pub fn advance(
        &mut self,
        intent: SubmissionIntentId,
        next: IntentState,
    ) -> StepCommitResult<()> {
        self.admit_use()?;
        let record = self.record(intent)?;
        Self::admit_intent_transition(record.state(), next, intent)?;
        if next == IntentState::Prepared {
            // `Prepared` is reachable only through `publish_prepared`, which carries the snapshot.
            return Err(StepCommitRefusal::PreparedWithoutSnapshot {
                intent: intent.get(),
            });
        }
        let record = JournalRecord::Advanced {
            intent: intent.get(),
            state: next,
        };
        self.write(Some(ResolverStep::PublishPrepared), &record)?;
        self.apply(&record)
    }

    /// The allocation record for one ordinal.
    pub fn allocation(
        &self,
        intent: SubmissionIntentId,
        ordinal: u32,
    ) -> StepCommitResult<&ResolverAllocationRecord> {
        self.allocations
            .get(&(intent.get(), ordinal))
            .ok_or(StepCommitRefusal::UnknownAllocation {
                intent: intent.get(),
                ordinal,
            })
    }

    /// Every allocation an attempt owns.
    #[must_use]
    pub fn allocations_of(&self, intent: SubmissionIntentId) -> Vec<&ResolverAllocationRecord> {
        self.allocations
            .range(owned_by(intent.get()))
            .map(|(_, record)| record)
            .collect()
    }

    /// Begins taking an orphan's allocations back.
    ///
    /// The proof comes first: a linearisable answer that nothing was dispatched. Without it the
    /// pins stay, because "we think it never ran" and "it never ran" are different statements and
    /// only one of them is safe to act on.
    pub fn begin_release(
        &mut self,
        intent: SubmissionIntentId,
        proof: &NoDispatchProof,
    ) -> StepCommitResult<usize> {
        self.admit_use()?;
        let record = self.record(intent)?;
        proof.admits(record)?;
        // A rerun of a collector that already got this far. Nothing left to move and the proof on
        // file is this one, so there is no effect to record — and writing one anyway would move the
        // journal's position, which is what the *next* proof is compared against. The check is
        // ahead of the staleness rule on purpose: a proof taken before this journal's own release
        // record is stale for anything new and is still the proof that authorised what is already
        // there.
        if record.release_proof() == Some(proof) && self.admit_marking_releasing(intent)? == 0 {
            return Ok(0);
        }
        // The linearisation half. A proof is a statement about a store *at a position*; one taken
        // before a write that could itself have recorded the dispatch rules that dispatch out of
        // nothing. `position` is now compared rather than carried.
        if proof.position() < self.position {
            return Err(StepCommitRefusal::NoDispatchProofIsStale {
                intent: intent.get(),
                proof_position: proof.position(),
                journal_position: self.position,
            });
        }
        if record.state() == IntentState::Dispatched
            || record.state() == IntentState::Running
            || record.state() == IntentState::Ambiguous
        {
            return Err(StepCommitRefusal::IntentMayHaveDispatched {
                intent: intent.get(),
                state: record.state(),
            });
        }
        let moved = self.admit_marking_releasing(intent)?;
        let record = JournalRecord::ReleaseBegun {
            intent: intent.get(),
            // The record of *which* proof authorised taking these allocations back. Chapter 22 puts
            // the reference on the transition; without it, after a restart nothing distinguishes a
            // proved release from a state somebody set.
            proof: Some((proof.attempt().clone(), proof.position())),
        };
        self.write(None, &record)?;
        self.apply(&record)?;
        Ok(moved)
    }

    /// Records that one allocation's lease is gone, with the evidence that says so.
    pub fn tombstone(
        &mut self,
        intent: SubmissionIntentId,
        ordinal: u32,
        evidence: LeaseReleaseEvidence,
    ) -> StepCommitResult<()> {
        self.admit_use()?;
        let record = self.allocation(intent, ordinal)?;
        if record.state() != AllocationState::Releasing {
            return Err(StepCommitRefusal::AllocationNotReleasing {
                intent: intent.get(),
                ordinal,
                state: record.state(),
            });
        }
        // Idempotent, and only for the same evidence: a collector that crashes after writing a
        // tombstone and reruns writes the same one. A rerun offering *different* evidence is not
        // the same collection, and rewriting the record would lose which fact actually released
        // the pin.
        if let Some(existing) = record.tombstone_evidence() {
            if existing != evidence {
                return Err(StepCommitRefusal::TombstoneEvidenceConflict {
                    intent: intent.get(),
                    ordinal,
                    recorded: existing,
                    offered: evidence,
                });
            }
            return Ok(());
        }
        let record = JournalRecord::Tombstoned {
            intent: intent.get(),
            ordinal,
            evidence,
        };
        self.write(None, &record)?;
        self.apply(&record)
    }

    /// Finishes the release, refusing while any entry lacks a tombstone.
    ///
    /// Every check runs before any write. The ledger used to be written first — allocations set to
    /// `Released`, the tombstones hash bound on the intent — and only then was the intent's own
    /// transition checked, so a refusal left the journal saying every pin of the attempt was gone
    /// while the attempt itself said it might still be running, with no way back:
    /// `AllocationState::may_move_to` forbids `Released` returning to the preparation path. The
    /// staged form below cannot half-apply: everything is decided, then one record is written, then
    /// the record is applied.
    pub fn finish_release(&mut self, intent: SubmissionIntentId) -> StepCommitResult<()> {
        self.admit_use()?;
        // ---- checks ----------------------------------------------------------------------------
        let record = self.record(intent)?;
        // An ambiguous attempt does not release its pins, whatever the tombstones say. Chapter 22:
        // a timeout, a crashed process, a cancellation and `Ambiguous` are none of them evidence.
        // `release_pins` already refuses it; this is the same rule on the other public door.
        if record.state() == IntentState::Ambiguous {
            return Err(StepCommitRefusal::IntentMayHaveDispatched {
                intent: intent.get(),
                state: record.state(),
            });
        }
        if !record.state().is_terminal() {
            Self::admit_intent_transition(record.state(), IntentState::Terminal, intent)?;
        }
        let ordinals: Vec<u32> = self.ordinals_of(intent);
        for ordinal in &ordinals {
            let record = self.allocation(intent, *ordinal)?;
            if record.state() == AllocationState::Released {
                continue;
            }
            if !record.has_tombstone() {
                return Err(StepCommitRefusal::AllocationWithoutTombstone {
                    intent: intent.get(),
                    ordinal: *ordinal,
                });
            }
        }
        // `Released` may not be written before the complete canonical set of tombstones is bound by
        // one hash. Computing it here, from the records rather than from a caller's list, is what
        // makes it a binding rather than a label.
        let tombstones = self.tombstones_hash(intent)?;

        // ---- application: nothing above this line wrote anything, and nothing below refuses -----
        let record = JournalRecord::ReleaseFinished {
            intent: intent.get(),
            tombstones,
        };
        self.write(None, &record)?;
        self.apply(&record)
    }

    /// Releases the pins of an attempt, on the strength of evidence.
    ///
    /// A timeout, a cancellation, a crashed process and an ambiguous answer are not arguments this
    /// function accepts, because [`LeaseReleaseEvidence`] has no variant for them. `TF-P02-019`
    /// added the second half: the evidence now drives the allocation records rather than being
    /// accepted and ignored, so a released pin leaves a tombstone naming what released it.
    ///
    /// An attempt whose state is `Ambiguous` is refused whatever evidence is offered. Ambiguous
    /// means the device may still be reading, and a terminal query that says otherwise resolves the
    /// attempt first — through `advance`, which is a different call and a different fact.
    pub fn release_pins(
        &mut self,
        intent: SubmissionIntentId,
        evidence: LeaseReleaseEvidence,
    ) -> StepCommitResult<Vec<StateReadLeaseId>> {
        self.admit_use()?;
        let record = self.record(intent)?;
        if record.state() == IntentState::Ambiguous {
            return Err(StepCommitRefusal::IntentMayHaveDispatched {
                intent: intent.get(),
                state: record.state(),
            });
        }
        let released: Vec<StateReadLeaseId> = record
            .snapshot()
            .map(|snapshot| snapshot.pins().iter().map(|(_, lease)| *lease).collect())
            .unwrap_or_default();
        let ordinals = self.ordinals_of(intent);
        if !ordinals.is_empty() {
            self.admit_marking_releasing(intent)?;
            // No proof: this door takes evidence per allocation rather than a linearisable answer
            // about the attempt, and a record claiming a proof it was never given would make an
            // audit read this release as proved.
            let marked = JournalRecord::ReleaseBegun {
                intent: intent.get(),
                proof: None,
            };
            self.write(None, &marked)?;
            self.apply(&marked)?;
            for ordinal in &ordinals {
                self.tombstone(intent, *ordinal, evidence)?;
            }
            self.finish_release(intent)?;
        } else {
            let record = self.record(intent)?;
            if !record.state().is_terminal() {
                Self::admit_intent_transition(record.state(), IntentState::Terminal, intent)?;
                let record = JournalRecord::Advanced {
                    intent: intent.get(),
                    state: IntentState::Terminal,
                };
                self.write(None, &record)?;
                self.apply(&record)?;
            }
        }
        Ok(released)
    }

    /// The canonical hash of every tombstone this attempt owns, in allocation-key order.
    ///
    /// Each entry binds the allocation key, the lease that was pinned and the evidence that
    /// released it, so the hash changes if any one of the three does.
    fn tombstones_hash(&self, intent: SubmissionIntentId) -> StepCommitResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("resolver-lease-release-tombstones");
        let entries: Vec<&ResolverAllocationRecord> = self
            .allocations
            .range(owned_by(intent.get()))
            .map(|(_, record)| record)
            .collect();
        writer.list(entries.len());
        for record in entries {
            writer.digest(record.key().canonical_hash());
            writer.u32(record.key().ordinal());
            match record.lease() {
                Some(lease) => {
                    writer.text("lease");
                    writer.u64(lease.get());
                }
                None => writer.text("no-lease"),
            }
            match record.tombstone_evidence() {
                Some(evidence) => {
                    writer.text("evidence");
                    writer.text(evidence.as_str());
                }
                None => writer.text("no-evidence"),
            }
        }
        writer.hash(schema("resolver-lease-release-tombstones", 1)?)
    }

    /// The ordinals one attempt owns, ascending.
    fn ordinals_of(&self, intent: SubmissionIntentId) -> Vec<u32> {
        self.allocations
            .range(owned_by(intent.get()))
            .map(|((_, ordinal), _)| *ordinal)
            .collect()
    }

    /// Checks that every allocation of an attempt may move to `Releasing`, and counts the ones that
    /// would move. Writes nothing: the caller writes the record and [`Self::apply`] does the move.
    fn admit_marking_releasing(&self, intent: SubmissionIntentId) -> StepCommitResult<usize> {
        let mut moved = 0;
        for ordinal in self.ordinals_of(intent) {
            let Some(record) = self.allocations.get(&(intent.get(), ordinal)) else {
                continue;
            };
            if matches!(
                record.state(),
                AllocationState::Releasing | AllocationState::Released
            ) {
                continue;
            }
            Self::admit_allocation_transition(
                record.state(),
                AllocationState::Releasing,
                record.key(),
            )?;
            moved += 1;
        }
        Ok(moved)
    }

    fn admit_intent_transition(
        from: IntentState,
        to: IntentState,
        intent: SubmissionIntentId,
    ) -> StepCommitResult<()> {
        if !from.may_move_to(to) {
            return Err(StepCommitRefusal::IllegalIntentTransition {
                intent: intent.get(),
                from,
                to,
            });
        }
        Ok(())
    }

    fn admit_allocation_transition(
        from: AllocationState,
        to: AllocationState,
        key: &AllocationKey,
    ) -> StepCommitResult<()> {
        if !from.may_move_to(to) {
            return Err(StepCommitRefusal::IllegalAllocationTransition {
                intent: key.intent().get(),
                ordinal: key.ordinal(),
                from,
                to,
            });
        }
        Ok(())
    }

    /// Refuses every call on a journal whose medium refused a write.
    fn admit_use(&self) -> StepCommitResult<()> {
        if self.poisoned {
            return Err(StepCommitRefusal::JournalMediumRefused {
                at: self.position,
                medium: self.medium.description(),
            });
        }
        Ok(())
    }

    /// Puts one record on the medium, durably, before anything in memory moves.
    ///
    /// `step` is present for the four resolver writes the fault harness names and absent for the
    /// release path, which has no position in [`ResolverStep::SEQUENCE`] and would be lying if it
    /// claimed one.
    fn write(
        &mut self,
        step: Option<ResolverStep>,
        record: &JournalRecord,
    ) -> StepCommitResult<()> {
        if let Some(step) = step
            && let Some(limit) = self.stop_after
            && self.writes >= limit
        {
            return Err(StepCommitRefusal::JournalInterrupted {
                after: self.writes,
                step,
            });
        }
        let position = self
            .position
            .checked_add(1)
            .ok_or(StepCommitRefusal::SequenceExhausted)?;
        let bytes = encode_record(position, record)?;
        // `publish` installs the name atomically and `barrier` makes it durable, in the order
        // `WalStepCommitStore` uses for its head. A refusal at either point is a dead process from
        // the caller's side, and the journal is poisoned rather than carrying on over a medium it
        // can no longer describe.
        if let Err(refusal) = self
            .medium
            .publish(&record_name(position), &bytes)
            .and_then(|()| self.medium.barrier())
        {
            self.poisoned = true;
            return Err(StepCommitRefusal::from(refusal));
        }
        self.writes = self.writes.saturating_add(1);
        self.position = position;
        Ok(())
    }

    /// Applies one record.
    ///
    /// The only place the maps change, whether the record came from a caller or from the medium.
    /// A replay that ran its own copy of these assignments would be a second encoding of the state
    /// machine, and the two would drift the first time a transition changed.
    fn apply(&mut self, record: &JournalRecord) -> StepCommitResult<()> {
        match record {
            JournalRecord::Opened(opened) => {
                let identifier = SubmissionIntentId::new(opened.id).map_err(|_| {
                    StepCommitRefusal::ZeroIdentity {
                        subject: "submission intent",
                    }
                })?;
                self.intents.insert(
                    opened.id,
                    SubmissionIntentRecord {
                        id: identifier,
                        key: opened.key.clone(),
                        state: IntentState::Resolving,
                        intent: opened.intent.clone(),
                        preconditions: opened.preconditions.clone(),
                        snapshot: None,
                        admission: opened.admission.clone(),
                        release_proof: None,
                        tombstones_hash: None,
                    },
                );
                let next = opened
                    .id
                    .checked_add(1)
                    .ok_or(StepCommitRefusal::SequenceExhausted)?;
                self.next_intent = self.next_intent.max(next);
                self.began.insert(opened.id, self.position);
            }
            JournalRecord::AllocationRecorded { key } => {
                self.allocations.insert(
                    (key.intent().get(), key.ordinal()),
                    ResolverAllocationRecord {
                        key: key.clone(),
                        state: AllocationState::Recorded,
                        lease: None,
                        tombstone: None,
                    },
                );
            }
            JournalRecord::AllocationAllocated {
                intent,
                ordinal,
                lease,
            } => {
                let lease =
                    StateReadLeaseId::new(*lease).map_err(|_| StepCommitRefusal::ZeroIdentity {
                        subject: "state read lease",
                    })?;
                let Some(record) = self.allocations.get_mut(&(*intent, *ordinal)) else {
                    return Err(StepCommitRefusal::UnknownAllocation {
                        intent: *intent,
                        ordinal: *ordinal,
                    });
                };
                record.state = AllocationState::Allocated;
                record.lease = Some(lease);
            }
            JournalRecord::Prepared {
                intent,
                snapshot,
                pins,
            } => {
                let mut resolved = Vec::with_capacity(pins.len());
                for (state, lease) in pins {
                    resolved.push((
                        StateId::new(*state)?,
                        StateReadLeaseId::new(*lease).map_err(|_| {
                            StepCommitRefusal::ZeroIdentity {
                                subject: "state read lease",
                            }
                        })?,
                    ));
                }
                let Some(record) = self.intents.get_mut(intent) else {
                    return Err(StepCommitRefusal::UnknownIntent { intent: *intent });
                };
                record.snapshot = Some(ResolvedStateSnapshot::from_record(
                    snapshot.clone(),
                    resolved,
                ));
                record.state = IntentState::Prepared;
            }
            JournalRecord::Advanced { intent, state } => {
                let Some(record) = self.intents.get_mut(intent) else {
                    return Err(StepCommitRefusal::UnknownIntent { intent: *intent });
                };
                record.state = *state;
            }
            JournalRecord::ReleaseBegun { intent, proof } => {
                for ordinal in self
                    .allocations
                    .range(owned_by(*intent))
                    .map(|((_, ordinal), _)| *ordinal)
                    .collect::<Vec<u32>>()
                {
                    let Some(record) = self.allocations.get_mut(&(*intent, ordinal)) else {
                        continue;
                    };
                    if matches!(
                        record.state,
                        AllocationState::Releasing | AllocationState::Released
                    ) {
                        continue;
                    }
                    record.state = AllocationState::Releasing;
                }
                if let Some((attempt, position)) = proof {
                    let Some(record) = self.intents.get_mut(intent) else {
                        return Err(StepCommitRefusal::UnknownIntent { intent: *intent });
                    };
                    record.release_proof = Some(NoDispatchProof::new(attempt.clone(), *position));
                }
            }
            JournalRecord::Tombstoned {
                intent,
                ordinal,
                evidence,
            } => {
                let Some(record) = self.allocations.get_mut(&(*intent, *ordinal)) else {
                    return Err(StepCommitRefusal::UnknownAllocation {
                        intent: *intent,
                        ordinal: *ordinal,
                    });
                };
                record.tombstone = Some(*evidence);
            }
            JournalRecord::ReleaseFinished { intent, tombstones } => {
                let Some(record) = self.intents.get_mut(intent) else {
                    return Err(StepCommitRefusal::UnknownIntent { intent: *intent });
                };
                record.tombstones_hash = Some(tombstones.clone());
                if !record.state.is_terminal() {
                    record.state = IntentState::Terminal;
                }
                for ordinal in self
                    .allocations
                    .range(owned_by(*intent))
                    .map(|((_, ordinal), _)| *ordinal)
                    .collect::<Vec<u32>>()
                {
                    let Some(record) = self.allocations.get_mut(&(*intent, ordinal)) else {
                        continue;
                    };
                    if record.state == AllocationState::Released {
                        continue;
                    }
                    record.state = AllocationState::Released;
                }
            }
        }
        Ok(())
    }
}

/// A linearisable answer that an attempt was never dispatched.
///
/// It names the attempt by its key hash and the position of the authoritative store it was read at,
/// so a proof taken before the dispatch it is meant to rule out is not a proof of anything.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoDispatchProof {
    attempt: ContentHash,
    position: u64,
}

impl NoDispatchProof {
    #[must_use]
    pub const fn new(attempt: ContentHash, position: u64) -> Self {
        Self { attempt, position }
    }

    #[must_use]
    pub const fn attempt(&self) -> &ContentHash {
        &self.attempt
    }

    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    /// Whether this proof is about that attempt.
    pub fn admits(&self, record: &SubmissionIntentRecord) -> StepCommitResult<()> {
        if &self.attempt != record.key().canonical_hash() {
            return Err(StepCommitRefusal::NoDispatchProofForAnotherAttempt {
                intent: record.id().get(),
            });
        }
        Ok(())
    }
}
