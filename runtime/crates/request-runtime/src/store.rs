// =============================================================================
// File: store.rs
// Description: The one authoritative register of a request's head, versions, outbox and class.
// Example: store.commit(verified)?
// =============================================================================

//! Chapter 21.2 says a transaction spread across two independent stores is forbidden, so the
//! contract here is written so one cannot be expressed: [`StepCommitStore::commit`] takes the whole
//! transaction and returns when all of it is durable. There is no `begin`, no handle to a
//! half-open transaction and no way to publish a version without a commit around it.
//!
//! Two implementations, one machine. [`CommitLedger`] is the state machine — anchors, versions,
//! outbox, durability class, orphans — and both stores hold one. [`InMemoryStepCommitStore`] is the
//! machine and nothing else, which is exactly what `Ephemeral` means. [`WalStepCommitStore`] is the
//! machine plus a medium, and the medium is `tenta-state`'s [`BlockStore`] — the same I/O boundary
//! the persistent tier uses, so this crate did not invent a second idea of what durable means.
//!
//! ## The commit sequence, and where it can be interrupted
//!
//! [`CommitStep::SEQUENCE`] is the order the write-ahead log is written in, and every step is a
//! store operation, so a medium that stops at operation *n* stops the sequence there. That is what
//! makes the fault-injection harness able to interrupt anywhere without this module knowing about
//! the harness. The commit point is [`CommitStep::PublishHead`]: before it, reopening the store
//! shows the previous head; at or after it, the new one. Never a mixture, because nothing else is
//! reachable except through the head.

use crate::canonical::{CanonicalReader, CanonicalWriter, Reader, schema};
use crate::commit::StepCommit;
use crate::durability::{DurabilityTransitionCommit, DurabilityTransitionDirection};
use crate::error::{StepCommitRefusal, StepCommitResult, VariantSubject};
use crate::identity::{OutputSequence, StepCommitAnchor, StepCommitId, TokenId};
use crate::outbox::{OutputAckCursor, StepOutboxRecord};
use crate::payload::StepCommitPayload;
use crate::verify::{HeadRecord, RequestView, SubmissionIntent, VerifiedStepCommit};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tenta_core_types::{
    ContentHash, RequestId, StateVersion, StepDurabilityClass, StepId, WriterEpoch,
};
use tenta_memory::RepresentationGeneration;
use tenta_security::ConsumptionJournal;
use tenta_state::encoding::NumericalLineageRoot;
use tenta_state::tiering::persistent::BlockStore;

/// One step of the write-ahead sequence.
///
/// The order is the contract, and every index is an interruption point the harness replays.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum CommitStep {
    /// The recovery payloads, and the provisional references that own them.
    WriteRecoveryPayloads,
    /// The request index, carrying the provisional set this preparation owns.
    ///
    /// It is here rather than after the commit point because it is what a collector reads: a
    /// preparation whose payloads are on the medium and whose ownership is not is a preparation
    /// nothing can free.
    RegisterProvisional,
    /// Everything the recovery payloads name is on the medium.
    RecoveryBarrier,
    /// The orphan record: what this preparation owns if it never commits.
    WriteOrphanRefs,
    /// One published state version. There is one of these per publication.
    WriteStateVersion,
    /// The published versions have reached the medium.
    PublicationBarrier,
    /// The outbox record, if the step emitted.
    WriteOutbox,
    /// The commit body, under a temporary name.
    WriteCommit,
    /// The commit body has reached the medium. Nothing may be published before this.
    CommitBarrier,
    /// The head becomes this commit, atomically. **This is the commit point.**
    PublishHead,
    /// The head is durable.
    HeadBarrier,
    /// The orphan record is no longer needed: everything it named was adopted.
    ClearOrphanRefs,
}

impl CommitStep {
    /// The sequence, in order, excluding the per-publication repetition of
    /// [`Self::WriteStateVersion`].
    pub const SEQUENCE: [Self; 12] = [
        Self::WriteRecoveryPayloads,
        Self::RegisterProvisional,
        Self::RecoveryBarrier,
        Self::WriteOrphanRefs,
        Self::WriteStateVersion,
        Self::PublicationBarrier,
        Self::WriteOutbox,
        Self::WriteCommit,
        Self::CommitBarrier,
        Self::PublishHead,
        Self::HeadBarrier,
        Self::ClearOrphanRefs,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WriteRecoveryPayloads => "write recovery payloads",
            Self::RegisterProvisional => "register provisional",
            Self::RecoveryBarrier => "recovery barrier",
            Self::WriteOrphanRefs => "write orphan refs",
            Self::WriteStateVersion => "write state version",
            Self::PublicationBarrier => "publication barrier",
            Self::WriteOutbox => "write outbox",
            Self::WriteCommit => "write commit",
            Self::CommitBarrier => "commit barrier",
            Self::PublishHead => "publish head",
            Self::HeadBarrier => "head barrier",
            Self::ClearOrphanRefs => "clear orphan refs",
        }
    }

    /// Whether the transaction is committed once this step has happened.
    #[must_use]
    pub const fn is_committed(self) -> bool {
        matches!(
            self,
            Self::PublishHead | Self::HeadBarrier | Self::ClearOrphanRefs
        )
    }
}

impl fmt::Display for CommitStep {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// **How a request's prompt is cut into prefill chunks**, pinned in its record at open so a recovery cuts it as the run
/// before the restart did: the prefix the run reused from the cache, the chunk size and the one end cut
/// (`FlowSetup::prefill_end_cut`) and the tail cut (`FlowSetup::prefill_tail_cut`). The prompt commits of a chain are positions under this geometry and no other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptGeometry {
    /// The prompt tokens the run took from the prefix cache before its first chunk.
    pub reusable_prefix: usize,
    /// The prompt tokens one prefill chunk covers.
    pub chunk_tokens: usize,
    /// The one more cut of the prompt, at this absolute position, or `None`.
    pub end_cut: Option<usize>,
    /// The prompt's tail cut (`FlowSetup::prefill_tail_cut`), or `None`.
    pub tail_cut: Option<usize>,
}

/// What a request record holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestRecord {
    request: RequestId,
    durability: StepDurabilityClass,
    genesis_hash: ContentHash,
    /// The prompt geometry the request's commits were cut under, `None` until the flow pins it.
    geometry: Option<PromptGeometry>,
    head: Option<HeadRecord>,
    acknowledged: OutputAckCursor,
    committed_through: Option<OutputSequence>,
}

impl RequestRecord {
    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    /// The class pinned at admission. The only thing that changes it is a transition commit.
    #[must_use]
    pub const fn durability(&self) -> StepDurabilityClass {
        self.durability
    }

    #[must_use]
    pub const fn genesis_hash(&self) -> &ContentHash {
        &self.genesis_hash
    }

    /// The prompt geometry pinned for this request, `None` where nothing pinned one.
    #[must_use]
    pub const fn prompt_geometry(&self) -> Option<PromptGeometry> {
        self.geometry
    }

    #[must_use]
    pub const fn head(&self) -> Option<&HeadRecord> {
        self.head.as_ref()
    }

    #[must_use]
    pub const fn acknowledged(&self) -> OutputAckCursor {
        self.acknowledged
    }

    #[must_use]
    pub const fn committed_through(&self) -> Option<OutputSequence> {
        self.committed_through
    }
}

/// What a commit did, once it is durable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepCommitReceipt {
    commit: StepCommitId,
    anchor: StepCommitAnchor,
    durability: StepDurabilityClass,
    committed_through: Option<OutputSequence>,
    /// Whether this was a repeat of a commit already in the log.
    idempotent_repeat: bool,
}

impl StepCommitReceipt {
    #[must_use]
    pub const fn commit(&self) -> StepCommitId {
        self.commit
    }

    #[must_use]
    pub const fn anchor(&self) -> &StepCommitAnchor {
        &self.anchor
    }

    #[must_use]
    pub const fn durability(&self) -> StepDurabilityClass {
        self.durability
    }

    #[must_use]
    pub const fn committed_through(&self) -> Option<OutputSequence> {
        self.committed_through
    }

    #[must_use]
    pub const fn idempotent_repeat(&self) -> bool {
        self.idempotent_repeat
    }
}

/// The authoritative register.
///
/// One trait, one transaction per method. Nothing here hands out a half-open transaction, because
/// a transaction a caller can hold is a transaction a caller can spread across two stores.
pub trait StepCommitStore {
    /// Opens a request with the class it was admitted under.
    fn open_request(
        &mut self,
        request: RequestId,
        durability: StepDurabilityClass,
        genesis_hash: ContentHash,
    ) -> StepCommitResult<()>;

    /// **Pins the prompt geometry of a request** ([`PromptGeometry`]), durably, before its first commit; a request whose
    /// chain holds a commit keeps the geometry it was cut under, and another one is refused
    /// ([`StepCommitRefusal::PromptGeometryPinned`]).
    fn pin_prompt_geometry(
        &mut self,
        request: RequestId,
        geometry: PromptGeometry,
    ) -> StepCommitResult<()>;

    /// The request record, or a refusal naming the request.
    fn request_record(&self, request: RequestId) -> StepCommitResult<&RequestRecord>;

    /// Records the submission intent of a step, durably, before the step runs.
    fn record_intent(&mut self, intent: SubmissionIntent) -> StepCommitResult<()>;

    /// The intent of a step, if one was recorded.
    fn intent_of(&self, request: RequestId, step: StepId) -> Option<&SubmissionIntent>;

    /// Declares that a state has a writer in flight, so maintenance is not legal for it.
    fn open_writer(&mut self, request: RequestId, state: u64) -> StepCommitResult<()>;

    /// Declares that the writer is gone.
    fn close_writer(&mut self, request: RequestId, state: u64) -> StepCommitResult<()>;

    /// Whether this commit identifier is already in the log, and with what.
    ///
    /// `Ok(Some(receipt))` is a retry of a commit that already happened; `Err(CommitConflict)` is
    /// the same identifier with a different body. It is asked **before** the anchor is verified,
    /// because a retry carries the anchor the original carried and that anchor is no longer the
    /// head — checking the anchor first would turn every retry into a refusal.
    fn repeat(
        &self,
        request: RequestId,
        commit: &StepCommit,
    ) -> StepCommitResult<Option<StepCommitReceipt>>;

    /// The one atomic operation: verify the anchor, publish the versions, append the commit.
    fn commit(&mut self, verified: VerifiedStepCommit) -> StepCommitResult<StepCommitReceipt>;

    /// Changes the durability class. The compare-and-swap, the record and the class are one write.
    fn transition_durability(
        &mut self,
        transition: DurabilityTransitionCommit,
        checkpoint: Option<&crate::durability::FullRequestCheckpoint>,
    ) -> StepCommitResult<StepDurabilityClass>;

    /// Moves the acknowledgement cursor.
    fn acknowledge(
        &mut self,
        request: RequestId,
        cursor: OutputAckCursor,
    ) -> StepCommitResult<OutputAckCursor>;

    /// The committed outbox, in sequence order. Nothing that is not behind a commit appears here.
    fn committed_outbox(&self, request: RequestId) -> StepCommitResult<Vec<StepOutboxRecord>>;

    /// **The committed outbox from a sequence on, which is what a delivery attempt actually reads.**
    ///
    /// The dispatcher walks the outbox once per token and skips everything at or before the cursor,
    /// so a whole-outbox read makes the work of one token grow with the tokens before it: a response
    /// of eight hundred copies about three hundred thousand records to deliver eight hundred. `perf`
    /// on the served path put that copy and its scan at seventeen per cent of the server's own
    /// processor time.
    ///
    /// The default answers it the slow way so no store outside this crate has to change; a store
    /// that can index its ledger answers it directly.
    fn committed_outbox_after(
        &self,
        request: RequestId,
        past: Option<OutputSequence>,
    ) -> StepCommitResult<Vec<StepOutboxRecord>> {
        let mut records = self.committed_outbox(request)?;
        if let Some(taken) = past {
            records.retain(|record| !matches!(record.last_sequence(), Ok(last) if last <= taken));
        }
        Ok(records)
    }

    /// The chain from the genesis to the head, oldest first.
    fn chain(&self, request: RequestId) -> StepCommitResult<Vec<StepCommitId>>;

    /// The workload each commit of the chain resumes into, oldest first: the run's own account of which
    /// commits wrote the prompt and which decoded, read at recovery in place of a count over today's cache.
    fn chain_workloads(
        &self,
        request: RequestId,
    ) -> StepCommitResult<Vec<crate::identity::StatefulWorkloadKind>>;

    /// Every token the request's committed chain holds, oldest commit first.
    ///
    /// The door recovery needs. Chapter 21.2 resumes from the last `CommittedSafePoint` and from
    /// nothing else, and a resume that rebuilt the generated prefix by asking the backend to
    /// propose again would be resuming from the proposer: once step 19's ordered transforms can
    /// select a token the proposal did not carry, the two lists differ and only the committed one
    /// is the request's answer. Reading it is not a redispatch — it is a read of the chain.
    fn committed_tokens(&self, request: RequestId) -> StepCommitResult<Vec<TokenId>>;

    /// Releases everything a preparation that never committed owns. Idempotent.
    fn release_orphans(&mut self, id: StepCommitId) -> StepCommitResult<usize>;

    /// The resume descriptor of the last workload checkpoint, through any maintenance links.
    ///
    /// Chapter 21.2 puts the dereference on recovery's side: a maintenance descriptor points at the
    /// head it suspended, and a resume that stopped at the head's own descriptor could land on a
    /// maintenance checkpoint that restores no workload.
    fn workload_resume_descriptor(&self, request: RequestId) -> StepCommitResult<ContentHash>;

    /// The active numerical representation root of one state, as this store holds it.
    fn active_representation(
        &self,
        request: RequestId,
        state: u64,
    ) -> StepCommitResult<Option<&ActiveRepresentation>>;

    /// How far the acknowledgement cursor is **durable**, as opposed to merely recorded.
    ///
    /// A store with no medium answers `None` however far its cursor has moved, which is what makes
    /// the outbox collection rule a fact about the store rather than about a flag a caller set.
    fn durably_acknowledged(&self, request: RequestId) -> StepCommitResult<Option<OutputSequence>>;

    /// What this store is, for the evidence artifact.
    fn description(&self) -> String;

    /// Where this store writes the consumption of the admission tokens it authorises.
    ///
    /// This store **is** the authoritative store of `AuthoritativeStore::StepCommitStore` — the
    /// commit, the outbox dispatch, the recovery attempt, the state import, the durability
    /// transition and the representation transition all name it — so where a token of those
    /// operations is spent is a property of this store and not of whoever opened the flow. That is
    /// the difference from the shape round 7 proposed: the journal is not threaded down through
    /// `FlowSetup` from two construction sites in another crate, so nothing outside this crate has
    /// to be rebuilt to install one.
    ///
    /// `None` is the default and it is fail-closed: [`crate::flow::RequestFlow::open`] refuses with
    /// [`StepCommitRefusal::ConsumptionHasNowhereToGo`] rather than opening a flow whose tokens
    /// could only ever be abandoned. Taken by `&mut self` and by value: the journal is *moved* into
    /// the flow's `OperationStore`, so a store cannot hand the same one to two flows.
    fn consumption_journal(&mut self) -> Option<Box<dyn ConsumptionJournal>> {
        None
    }

    /// A view of one request for the verifier.
    fn view(&self, request: RequestId, step: StepId) -> StepCommitResult<RequestView<'_>>;
}

/// One committed entry, as the ledger holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct LedgerEntry {
    id: StepCommitId,
    checksum: ContentHash,
    step: StepId,
    anchor: StepCommitAnchor,
    outbox: Option<StepOutboxRecord>,
    descriptor: ContentHash,
    /// The tokens a `Decode` payload committed, and nothing for any other payload.
    ///
    /// Recovery reads these rather than recomputing them. Chapter 21.2 puts the resume point at the
    /// last `CommittedSafePoint` and nowhere else, and once step 19's transforms can select a token
    /// the proposer did not offer, "what the proposer would say again" and "what was committed" are
    /// two different lists. Only one of them is the request's answer.
    tokens: Vec<TokenId>,
    /// The workload the commit's safe point resumes into: what recovery reads the chain's prefill and decode
    /// commits by, never today's cache (the review of 3e6ef7a08, its Medium).
    workload: crate::identity::StatefulWorkloadKind,
}

/// A provisional payload a preparation owns until a commit adopts it.
///
/// The set holds the **names** the payloads live under on the medium, not their bytes. A collector
/// has to be able to free them, and freeing means removing a name — a set of bytes names nothing a
/// medium can be asked to delete.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct OrphanRefs {
    /// The name the orphan record itself lives under, so a collector can free that too.
    record: Option<String>,
    payloads: BTreeSet<String>,
}

/// The state machine both stores hold.
///
/// Written once so the in-memory store and the write-ahead one cannot disagree about what a commit
/// means — which is the same failure mode as two definitions of a capacity, one layer up.
#[derive(Debug, Default)]
struct CommitLedger {
    requests: BTreeMap<u64, RequestRecord>,
    entries: BTreeMap<u64, Vec<LedgerEntry>>,
    intents: BTreeMap<(u64, u64), SubmissionIntent>,
    writers: BTreeMap<u64, BTreeSet<u64>>,
    /// Payload names a preparation owns, by commit identifier.
    provisional: BTreeMap<u64, OrphanRefs>,
    /// Payload names a commit adopted, with how many commits hold each.
    committed_refs: BTreeMap<String, usize>,
    /// Payload names a collector released, so releasing twice is a no-op rather than a second free.
    tombstones: BTreeSet<String>,
    /// Which resume descriptor each one defers to, or `None` for a workload descriptor.
    ///
    /// This is what recovery walks: a maintenance commit's descriptor defers to the head it
    /// suspended, and dereferencing the chain gets back to the last workload checkpoint. Keeping
    /// the deferral rather than the whole descriptor is deliberate — the walk needs the edge, and a
    /// map of whole descriptors would be a second copy of what the commit records already hold.
    deferrals: BTreeMap<Vec<u8>, DeferralEdge>,
    /// Durability transitions, in the order they were applied, per request.
    transitions: BTreeMap<u64, Vec<DurabilityTransitionRecord>>,
    /// The active representation root per state, per request.
    representations: BTreeMap<u64, BTreeMap<u64, ActiveRepresentation>>,
}

/// The representation root a state is being read from right now.
///
/// Chapter 21.2 makes the commit store the authoritative register of the *active numerical
/// representation roots* as well as of logical versions. A workload commit moves it by publishing;
/// a maintenance commit moves it by activating a transition and publishes no logical version at
/// all. Holding it here is what lets a maintenance commit be checked against something rather than
/// against the caller's memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveRepresentation {
    version: StateVersion,
    writer_epoch: WriterEpoch,
    lineage_root: NumericalLineageRoot,
    generation: RepresentationGeneration,
}

impl ActiveRepresentation {
    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    #[must_use]
    pub const fn writer_epoch(&self) -> WriterEpoch {
        self.writer_epoch
    }

    #[must_use]
    pub const fn lineage_root(&self) -> &NumericalLineageRoot {
        &self.lineage_root
    }

    #[must_use]
    pub const fn generation(&self) -> RepresentationGeneration {
        self.generation
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u64(self.version.get());
        writer.u64(self.writer_epoch.get());
        writer.digest(self.lineage_root.hash());
        writer.u64(self.generation.get());
    }
}

/// One edge of the resume graph: a descriptor, and the descriptor it defers to.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DeferralEdge {
    descriptor: ContentHash,
    deferred: Option<ContentHash>,
}

/// One applied change of durability class, as the ledger and the medium hold it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DurabilityTransitionRecord {
    request: RequestId,
    ordinal: u64,
    source: StepDurabilityClass,
    target: StepDurabilityClass,
    anchor: StepCommitAnchor,
}

impl DurabilityTransitionRecord {
    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    /// Its position in the request's transition log, one-based.
    #[must_use]
    pub const fn ordinal(&self) -> u64 {
        self.ordinal
    }

    #[must_use]
    pub const fn source(&self) -> StepDurabilityClass {
        self.source
    }

    #[must_use]
    pub const fn target(&self) -> StepDurabilityClass {
        self.target
    }

    #[must_use]
    pub const fn anchor(&self) -> &StepCommitAnchor {
        &self.anchor
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u64(self.request.get());
        writer.u64(self.ordinal);
        writer.u32(self.source.code());
        writer.u32(self.target.code());
        crate::commit::write_anchor(&self.anchor, writer);
    }
}

impl CommitLedger {
    fn record(&self, request: RequestId) -> StepCommitResult<&RequestRecord> {
        self.requests
            .get(&request.get())
            .ok_or(StepCommitRefusal::UnknownRequest { request })
    }

    /// [`StepCommitStore::pin_prompt_geometry`] on the ledger: the same geometry again is a no-op, another one is
    /// refused once the request holds a commit.
    fn pin_geometry(
        &mut self,
        request: RequestId,
        geometry: PromptGeometry,
    ) -> StepCommitResult<()> {
        let record = self.record_mut(request)?;
        if record.head.is_some() && record.geometry != Some(geometry) {
            return Err(StepCommitRefusal::PromptGeometryPinned { request });
        }
        record.geometry = Some(geometry);
        Ok(())
    }

    fn record_mut(&mut self, request: RequestId) -> StepCommitResult<&mut RequestRecord> {
        self.requests
            .get_mut(&request.get())
            .ok_or(StepCommitRefusal::UnknownRequest { request })
    }

    fn open_request(
        &mut self,
        request: RequestId,
        durability: StepDurabilityClass,
        genesis_hash: ContentHash,
    ) -> StepCommitResult<()> {
        if self.requests.contains_key(&request.get()) {
            return Err(StepCommitRefusal::DuplicateRequest { request });
        }
        self.requests.insert(
            request.get(),
            RequestRecord {
                request,
                durability,
                genesis_hash,
                geometry: None,
                head: None,
                acknowledged: OutputAckCursor::BeforeFirst,
                committed_through: None,
            },
        );
        self.entries.insert(request.get(), Vec::new());
        self.writers.insert(request.get(), BTreeSet::new());
        self.representations.insert(request.get(), BTreeMap::new());
        Ok(())
    }

    /// Whether this identifier is already in the log with the same body.
    ///
    /// Idempotence and conflict are the same lookup with opposite answers, so they are one function:
    /// separating them is how a retry ends up overwriting a head.
    fn repeat_of(
        &self,
        request: RequestId,
        commit: &StepCommit,
    ) -> StepCommitResult<Option<StepCommitReceipt>> {
        let Some(entries) = self.entries.get(&request.get()) else {
            return Ok(None);
        };
        let Some(existing) = entries
            .iter()
            .find(|entry| entry.id == commit.idempotency_key())
        else {
            return Ok(None);
        };
        if &existing.checksum != commit.checksum() {
            return Err(StepCommitRefusal::CommitConflict {
                id: commit.idempotency_key(),
            });
        }
        let record = self.record(request)?;
        Ok(Some(StepCommitReceipt {
            commit: existing.id,
            anchor: StepCommitAnchor::Previous {
                commit: existing.id,
                commit_hash: existing.checksum.clone(),
            },
            durability: record.durability,
            committed_through: record.committed_through,
            idempotent_repeat: true,
        }))
    }

    /// The anchor rule, asked again at the moment of appending.
    ///
    /// [`crate::verify::verify`] asks it against the view the caller took, and
    /// [`crate::coordinator::StepCommitCoordinator::prepare`] hands that caller a
    /// [`VerifiedStepCommit`] to hold: between the view and the append the head can have moved.
    /// Chapter 21.2 puts the anchor check *inside* the atomic operation — "the store atomically
    /// verifies the `StepCommitAnchor` and appends the commit" — so it is asked here as well, and a
    /// commit anchored to a head that is no longer the head is refused rather than overwriting it.
    fn check_anchor_now(&self, commit: &StepCommit) -> StepCommitResult<()> {
        let record = self.record(commit.request())?;
        crate::verify::check_anchor_against_head(
            commit.expected_previous_commit(),
            commit.request(),
            &record.genesis_hash,
            record.head.as_ref(),
        )
    }

    /// The active representation roots this commit installs, computed once.
    ///
    /// Both halves of the register chapter 21.2 describes: a workload commit moves a root by
    /// publishing a version, a maintenance commit by activating a transition and publishing none.
    /// The list is computed here and written into the commit record on the medium, so a restart
    /// derives the roots from the same durable bytes the head is derived from.
    fn representation_updates(
        &self,
        verified: &VerifiedStepCommit,
    ) -> StepCommitResult<Vec<(u64, ActiveRepresentation)>> {
        let commit = verified.commit();
        let mut roots = self
            .representations
            .get(&commit.request().get())
            .cloned()
            .unwrap_or_default();
        let mut updates = Vec::new();
        for publication in commit.state_publications() {
            let active = ActiveRepresentation {
                version: publication.published_version(),
                writer_epoch: publication.writer_epoch(),
                lineage_root: publication.numerical_lineage_root().clone(),
                generation: publication.representation_generation(),
            };
            roots.insert(publication.state().get(), active.clone());
            updates.push((publication.state().get(), active));
        }
        if let Some(payload) = commit.payload().maintenance() {
            for transition in payload.transitions() {
                let generation = roots
                    .get(&transition.state().get())
                    .map_or(RepresentationGeneration::initial(), |active| {
                        active.generation
                    })
                    .successor()
                    .map_err(|_| StepCommitRefusal::SequenceExhausted)?;
                let active = ActiveRepresentation {
                    version: *transition.target_version(),
                    writer_epoch: *transition.source_writer_epoch(),
                    lineage_root: transition.target_lineage_root().clone(),
                    generation,
                };
                roots.insert(transition.state().get(), active.clone());
                updates.push((transition.state().get(), active));
            }
        }
        Ok(updates)
    }

    /// The payload names a commit with this identifier adopts, in canonical order.
    fn adopted_payloads(&self, id: StepCommitId) -> Vec<String> {
        self.provisional
            .get(&id.get())
            .map(|orphans| orphans.payloads.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Installs what a commit implies about the ledger's derived state.
    ///
    /// One function, called both by [`Self::apply`] on the live path and by the replay of a commit
    /// record on the recovery path, so a recovered ledger and a live one cannot disagree about the
    /// active roots or about which payloads a head is holding.
    fn install_committed(
        &mut self,
        request: RequestId,
        id: StepCommitId,
        updates: &[(u64, ActiveRepresentation)],
        adopted: &[String],
    ) {
        let roots = self.representations.entry(request.get()).or_default();
        for (state, active) in updates {
            roots.insert(*state, active.clone());
        }
        // A provisional payload becomes committed here and nowhere else. Promotion is what makes
        // the refcount mean "somebody is using this" rather than "somebody was going to".
        self.provisional.remove(&id.get());
        for payload in adopted {
            *self.committed_refs.entry(payload.clone()).or_insert(0) += 1;
        }
    }

    /// Applies a verified commit. Called only after the medium has accepted every step.
    fn apply(&mut self, verified: &VerifiedStepCommit) -> StepCommitResult<StepCommitReceipt> {
        let commit = verified.commit();
        let request = commit.request();
        self.check_anchor_now(commit)?;
        let committed_through = match commit.output() {
            Some(record) => Some(record.last_sequence()?),
            None => self.record(request)?.committed_through,
        };
        let descriptor = verified.descriptor().canonical_hash().clone();
        let head = HeadRecord::new(
            commit.idempotency_key(),
            commit.checksum().clone(),
            commit.step(),
            commit.safe_point().workload(),
            descriptor.clone(),
            commit.safe_point().logical_state_versions().to_vec(),
        );
        let entry = LedgerEntry {
            id: commit.idempotency_key(),
            checksum: commit.checksum().clone(),
            step: commit.step(),
            anchor: commit.expected_previous_commit().clone(),
            outbox: commit.output().cloned(),
            descriptor: descriptor.clone(),
            tokens: committed_tokens_of(commit.payload()),
            workload: commit.safe_point().workload(),
        };
        // The active representation roots and the provisional-to-committed promotion. Both are the
        // same two lists the commit record carries to the medium, installed through the same
        // function the replay path uses.
        let updates = self.representation_updates(verified)?;
        let adopted = self.adopted_payloads(commit.idempotency_key());
        self.install_committed(request, commit.idempotency_key(), &updates, &adopted);
        // The edge a maintenance chain is walked along. A workload descriptor defers to nothing,
        // which is what makes it the end of the walk.
        self.deferrals.insert(
            descriptor.digest().to_vec(),
            DeferralEdge {
                descriptor: descriptor.clone(),
                deferred: verified
                    .descriptor()
                    .checkpoints()
                    .deferred_to()
                    .map(|address| address.hash().clone()),
            },
        );
        self.entries.entry(request.get()).or_default().push(entry);
        let record = self.record_mut(request)?;
        record.head = Some(head);
        record.committed_through = committed_through;
        let durability = record.durability;
        Ok(StepCommitReceipt {
            commit: commit.idempotency_key(),
            anchor: commit.anchor_for_next(),
            durability,
            committed_through,
            idempotent_repeat: false,
        })
    }
}

/// The `Ephemeral` store: the machine and no medium.
///
/// It refuses to acknowledge a durable class, which is the honest thing for a store that cannot
/// survive its own process to do.
#[derive(Debug, Default)]
pub struct InMemoryStepCommitStore {
    ledger: CommitLedger,
    consumptions: Option<Box<dyn ConsumptionJournal>>,
}

impl InMemoryStepCommitStore {
    /// A store with no consumption journal. A flow over it refuses at its first step.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The same store, recording its consumptions in `journal`.
    ///
    /// A builder rather than a second constructor, so the call site says out loud what it installed
    /// — `crate::consumption::ProcessLocalConsumptionJournal` is not durable and the two serving
    /// runtimes that install one are visibly the ones that hold only `Ephemeral` requests.
    #[must_use]
    pub fn recording_consumptions(mut self, journal: Box<dyn ConsumptionJournal>) -> Self {
        self.consumptions = Some(journal);
        self
    }

    /// The store the `Ephemeral` path uses: process-local commits, process-local consumptions.
    ///
    /// One name for the pairing, because the pairing is the argument. `open_request` refuses every
    /// class that survives process loss, so a consumption recorded here is exactly as durable as
    /// the commit it authorises.
    #[must_use]
    pub fn ephemeral() -> Self {
        Self::new()
            .recording_consumptions(crate::consumption::ProcessLocalConsumptionJournal::boxed())
    }
}

/// The classes an in-memory store can hold, written once.
///
/// Admission and a durability transition both put a class in the request record, so both ask this.
fn in_memory_class_admits(class: StepDurabilityClass) -> StepCommitResult<()> {
    if class.survives_process_loss() {
        return Err(StepCommitRefusal::StoreCannotHoldClass {
            store: "an in-memory store",
            class,
        });
    }
    Ok(())
}

/// The classes a local write-ahead log can hold. A local log is not a quorum.
fn wal_class_admits(class: StepDurabilityClass) -> StepCommitResult<()> {
    if class == StepDurabilityClass::DurableReplicated {
        return Err(StepCommitRefusal::QuorumUnavailable);
    }
    Ok(())
}

impl StepCommitStore for InMemoryStepCommitStore {
    fn open_request(
        &mut self,
        request: RequestId,
        durability: StepDurabilityClass,
        genesis_hash: ContentHash,
    ) -> StepCommitResult<()> {
        in_memory_class_admits(durability)?;
        self.ledger.open_request(request, durability, genesis_hash)
    }

    fn pin_prompt_geometry(
        &mut self,
        request: RequestId,
        geometry: PromptGeometry,
    ) -> StepCommitResult<()> {
        self.ledger.pin_geometry(request, geometry)
    }

    fn request_record(&self, request: RequestId) -> StepCommitResult<&RequestRecord> {
        self.ledger.record(request)
    }

    fn record_intent(&mut self, intent: SubmissionIntent) -> StepCommitResult<()> {
        self.ledger.record(intent.request())?;
        self.ledger
            .intents
            .insert((intent.request().get(), intent.step().get()), intent);
        Ok(())
    }

    fn intent_of(&self, request: RequestId, step: StepId) -> Option<&SubmissionIntent> {
        self.ledger.intents.get(&(request.get(), step.get()))
    }

    fn open_writer(&mut self, request: RequestId, state: u64) -> StepCommitResult<()> {
        self.ledger.record(request)?;
        self.ledger
            .writers
            .entry(request.get())
            .or_default()
            .insert(state);
        Ok(())
    }

    fn close_writer(&mut self, request: RequestId, state: u64) -> StepCommitResult<()> {
        self.ledger.record(request)?;
        if let Some(writers) = self.ledger.writers.get_mut(&request.get()) {
            writers.remove(&state);
        }
        Ok(())
    }

    fn repeat(
        &self,
        request: RequestId,
        commit: &StepCommit,
    ) -> StepCommitResult<Option<StepCommitReceipt>> {
        self.ledger.repeat_of(request, commit)
    }

    fn commit(&mut self, verified: VerifiedStepCommit) -> StepCommitResult<StepCommitReceipt> {
        let request = verified.commit().request();
        if let Some(receipt) = self.ledger.repeat_of(request, verified.commit())? {
            return Ok(receipt);
        }
        self.ledger.apply(&verified)
    }

    fn transition_durability(
        &mut self,
        transition: DurabilityTransitionCommit,
        checkpoint: Option<&crate::durability::FullRequestCheckpoint>,
    ) -> StepCommitResult<StepDurabilityClass> {
        let record = validate_transition(
            &self.ledger,
            &transition,
            checkpoint,
            in_memory_class_admits,
        )?;
        apply_transition_record(&mut self.ledger, record)
    }

    fn acknowledge(
        &mut self,
        request: RequestId,
        cursor: OutputAckCursor,
    ) -> StepCommitResult<OutputAckCursor> {
        apply_ack(&mut self.ledger, request, cursor)
    }

    fn committed_outbox(&self, request: RequestId) -> StepCommitResult<Vec<StepOutboxRecord>> {
        committed_outbox(&self.ledger, request, None)
    }

    fn committed_outbox_after(
        &self,
        request: RequestId,
        past: Option<OutputSequence>,
    ) -> StepCommitResult<Vec<StepOutboxRecord>> {
        committed_outbox(&self.ledger, request, past)
    }

    fn chain(&self, request: RequestId) -> StepCommitResult<Vec<StepCommitId>> {
        chain(&self.ledger, request)
    }

    fn chain_workloads(
        &self,
        request: RequestId,
    ) -> StepCommitResult<Vec<crate::identity::StatefulWorkloadKind>> {
        chain_workloads(&self.ledger, request)
    }

    fn committed_tokens(&self, request: RequestId) -> StepCommitResult<Vec<TokenId>> {
        committed_tokens(&self.ledger, request)
    }

    fn release_orphans(&mut self, id: StepCommitId) -> StepCommitResult<usize> {
        Ok(release_orphans(&mut self.ledger, id)?.1.len())
    }

    fn workload_resume_descriptor(&self, request: RequestId) -> StepCommitResult<ContentHash> {
        workload_resume_descriptor(&self.ledger, request)
    }

    fn active_representation(
        &self,
        request: RequestId,
        state: u64,
    ) -> StepCommitResult<Option<&ActiveRepresentation>> {
        active_representation(&self.ledger, request, state)
    }

    fn durably_acknowledged(&self, request: RequestId) -> StepCommitResult<Option<OutputSequence>> {
        // Nothing this store holds survives the process, so no acknowledgement it holds is durable.
        self.ledger.record(request)?;
        Ok(None)
    }

    fn description(&self) -> String {
        "in-memory step commit store, ephemeral only".to_owned()
    }

    fn consumption_journal(&mut self) -> Option<Box<dyn ConsumptionJournal>> {
        self.consumptions.take()
    }

    fn view(&self, request: RequestId, step: StepId) -> StepCommitResult<RequestView<'_>> {
        view(&self.ledger, request, step)
    }
}

/// Everything a transition has to be true about before anything moves.
///
/// It changes nothing. The caller writes the transition record to its medium and only then applies
/// it, so a class that is durable and a class the process is holding cannot disagree.
///
/// `class_admits` is the store's own rule about which classes it can hold, the same one
/// `open_request` applies at admission. A transition changes that field in that record, so it is
/// held to that rule too: without it a request on a store with no medium can be moved to
/// `DurableLocal` and every commit afterwards is acknowledged as fsync-durable with nothing written
/// anywhere.
fn validate_transition(
    ledger: &CommitLedger,
    transition: &DurabilityTransitionCommit,
    checkpoint: Option<&crate::durability::FullRequestCheckpoint>,
    class_admits: fn(StepDurabilityClass) -> StepCommitResult<()>,
) -> StepCommitResult<DurabilityTransitionRecord> {
    let request = transition.request();
    let record = ledger.record(request)?;
    // The source class comes from the record, never from the caller.
    let source = record.durability;
    transition.direction_is_strict(source)?;
    // The same anchor-legality rule a `StepCommit` is held to, from the same function. A second
    // derivation here is how one of the two commit kinds ends up with a rule the other lost.
    crate::verify::check_anchor_against_head(
        transition.expected_previous_commit(),
        request,
        &record.genesis_hash,
        record.head.as_ref(),
    )?;
    // The store's admission rule, asked of the target class. `open_request` and a transition are
    // two ways to put a class in the same field of the same record, and one rule covers both.
    class_admits(transition.direction().target())?;
    match transition.direction() {
        DurabilityTransitionDirection::Upgrade {
            target,
            full_checkpoint,
        } => {
            let Some(body) = checkpoint else {
                return Err(StepCommitRefusal::UpgradeCheckpointDoesNotMatchRequest);
            };
            if !crate::address::addresses(full_checkpoint, body)? {
                return Err(StepCommitRefusal::UpgradeCheckpointDoesNotMatchRequest);
            }
            if body.request() != request {
                return Err(StepCommitRefusal::UpgradeCheckpointDoesNotMatchRequest);
            }
            match record.head.as_ref() {
                Some(head) => {
                    if body.head() != head.commit() || body.head_hash() != head.commit_hash() {
                        return Err(StepCommitRefusal::UpgradeCheckpointDoesNotMatchRequest);
                    }
                }
                None => return Err(StepCommitRefusal::PreviousAnchorWithoutHead),
            }
            // Durable *in the class being moved to*, not in the one being left.
            if body.durable_in() < *target {
                return Err(StepCommitRefusal::UpgradeCheckpointNotDurableInTarget {
                    target: *target,
                    durable_in: body.durable_in(),
                });
            }
        }
        DurabilityTransitionDirection::Downgrade {
            target: _,
            consent,
            sla,
            acknowledged_through,
        } => {
            if consent.request() != request {
                return Err(StepCommitRefusal::ConsentForAnotherRequest {
                    expected: request,
                    found: consent.request(),
                });
            }
            if consent.sla() != *sla {
                return Err(StepCommitRefusal::ConsentSlaMismatch);
            }
            if !acknowledged_through.covers_all(record.committed_through) {
                return Err(StepCommitRefusal::DowngradeOutboxNotFullyAcknowledged {
                    acknowledged: *acknowledged_through,
                    committed_through: record.committed_through,
                });
            }
        }
    }
    let target = transition.direction().target();
    let ordinal = ledger.transitions.get(&request.get()).map_or(0, Vec::len) as u64 + 1;
    Ok(DurabilityTransitionRecord {
        request,
        ordinal,
        source,
        target,
        anchor: transition.expected_previous_commit().clone(),
    })
}

/// Applies a validated transition to the ledger.
fn apply_transition_record(
    ledger: &mut CommitLedger,
    record: DurabilityTransitionRecord,
) -> StepCommitResult<StepDurabilityClass> {
    let request = record.request;
    let target = record.target;
    ledger
        .transitions
        .entry(request.get())
        .or_default()
        .push(record);
    ledger.record_mut(request)?.durability = target;
    Ok(target)
}

fn apply_ack(
    ledger: &mut CommitLedger,
    request: RequestId,
    cursor: OutputAckCursor,
) -> StepCommitResult<OutputAckCursor> {
    let record = ledger.record(request)?;
    let next = record
        .acknowledged
        .advanced_to(cursor, record.committed_through)?;
    ledger.record_mut(request)?.acknowledged = next;
    Ok(next)
}

fn committed_outbox(
    ledger: &CommitLedger,
    request: RequestId,
    past: Option<OutputSequence>,
) -> StepCommitResult<Vec<StepOutboxRecord>> {
    ledger.record(request)?;
    Ok(ledger
        .entries
        .get(&request.get())
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| entry.outbox.as_ref())
                // The records are appended in sequence order, so a caller resuming past a sequence
                // wants the tail and the tail is contiguous. Cloning the head of it to throw it away
                // is what made one token's delivery cost the tokens before it. A record that cannot
                // name its own last sequence is kept, because that refusal belongs to the caller.
                .filter(|record| {
                    past.is_none_or(
                        |taken| !matches!(record.last_sequence(), Ok(last) if last <= taken),
                    )
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default())
}

/// The tokens one payload committed: a `Decode` payload's accepted tokens, nothing otherwise.
fn committed_tokens_of(payload: &StepCommitPayload) -> Vec<TokenId> {
    payload
        .decode()
        .map(|decode| decode.accepted_tokens().to_vec())
        .unwrap_or_default()
}

/// Every token the request's chain committed, oldest commit first.
fn committed_tokens(ledger: &CommitLedger, request: RequestId) -> StepCommitResult<Vec<TokenId>> {
    ledger.record(request)?;
    Ok(ledger
        .entries
        .get(&request.get())
        .map(|entries| {
            entries
                .iter()
                .flat_map(|entry| entry.tokens.iter().copied())
                .collect()
        })
        .unwrap_or_default())
}

fn chain_workloads(
    ledger: &CommitLedger,
    request: RequestId,
) -> StepCommitResult<Vec<crate::identity::StatefulWorkloadKind>> {
    ledger.record(request)?;
    Ok(ledger
        .entries
        .get(&request.get())
        .map(|entries| entries.iter().map(|entry| entry.workload).collect())
        .unwrap_or_default())
}

fn chain(ledger: &CommitLedger, request: RequestId) -> StepCommitResult<Vec<StepCommitId>> {
    ledger.record(request)?;
    Ok(ledger
        .entries
        .get(&request.get())
        .map(|entries| entries.iter().map(|entry| entry.id).collect())
        .unwrap_or_default())
}

fn release_orphans(
    ledger: &mut CommitLedger,
    id: StepCommitId,
) -> StepCommitResult<(Option<String>, Vec<String>)> {
    let Some(orphans) = ledger.provisional.remove(&id.get()) else {
        // Releasing twice is releasing nothing the second time, not an error and not a second free.
        return Ok((None, Vec::new()));
    };
    let mut released = Vec::new();
    for payload in orphans.payloads.clone() {
        // A payload a commit adopted is not this preparation's to free, and a tombstone says it has
        // already been dealt with. Both checks are what makes a crashed collector safe to rerun.
        if ledger.committed_refs.contains_key(&payload) || ledger.tombstones.contains(&payload) {
            continue;
        }
        ledger.tombstones.insert(payload.clone());
        released.push(payload);
    }
    Ok((orphans.record, released))
}

fn active_representation(
    ledger: &CommitLedger,
    request: RequestId,
    state: u64,
) -> StepCommitResult<Option<&ActiveRepresentation>> {
    ledger.record(request)?;
    Ok(ledger
        .representations
        .get(&request.get())
        .and_then(|roots| roots.get(&state)))
}

/// The resume descriptor of the last **workload** checkpoint, dereferencing maintenance links.
///
/// A maintenance commit's descriptor defers to the head it was taken between, so the head's own
/// descriptor is not always a workload one. Recovery needs the workload checkpoint, so the chain is
/// walked here rather than assumed to be one link long. A cycle or a broken link is a refusal:
/// guessing where to resume is the thing chapter 21.2 forbids.
fn workload_resume_descriptor(
    ledger: &CommitLedger,
    request: RequestId,
) -> StepCommitResult<ContentHash> {
    let record = ledger.record(request)?;
    let Some(head) = record.head.as_ref() else {
        return Err(StepCommitRefusal::PreviousAnchorWithoutHead);
    };
    let mut current = head.resume_descriptor().clone();
    let mut seen = BTreeSet::new();
    loop {
        if !seen.insert(current.digest().to_vec()) {
            return Err(StepCommitRefusal::ResumeChainBroken);
        }
        match ledger.deferrals.get(current.digest().as_slice()) {
            None => return Err(StepCommitRefusal::ResumeChainBroken),
            Some(edge) => match &edge.deferred {
                None => return Ok(current),
                Some(next) => current = next.clone(),
            },
        }
    }
}

fn view<'a>(
    ledger: &'a CommitLedger,
    request: RequestId,
    step: StepId,
) -> StepCommitResult<RequestView<'a>> {
    let record = ledger.record(request)?;
    Ok(RequestView {
        request,
        durability: record.durability,
        genesis_hash: &record.genesis_hash,
        head: record.head.as_ref(),
        intent: ledger.intents.get(&(request.get(), step.get())),
        writers_in_flight: ledger
            .writers
            .get(&request.get())
            .unwrap_or(const { &BTreeSet::new() }),
        representations: ledger
            .representations
            .get(&request.get())
            .unwrap_or(const { &BTreeMap::new() }),
        committed_through: record.committed_through,
    })
}

/// The `DurableLocal` store: the same machine, over a medium.
///
/// The medium is `tenta-state`'s [`BlockStore`], so `fsync`, the atomic install of a name and the
/// barrier ordering are the ones the persistent tier already proved, rather than a second
/// implementation of the same three ideas.
#[derive(Debug)]
pub struct WalStepCommitStore<S: BlockStore> {
    ledger: CommitLedger,
    medium: S,
    schema_version: u32,
    consumptions: Option<Box<dyn ConsumptionJournal>>,
}

impl<S: BlockStore> WalStepCommitStore<S> {
    /// Opens a store over a medium.
    #[must_use]
    pub fn new(medium: S) -> Self {
        Self {
            ledger: CommitLedger::default(),
            medium,
            schema_version: WAL_SCHEMA_VERSION,
            consumptions: None,
        }
    }

    /// The same store, recording its consumptions in `journal`.
    ///
    /// Separate from the medium on purpose. `BlockStore` is owned by value and every write on it
    /// takes `&mut self`, so a journal that wrote through *this* store's medium would be a second
    /// mutable owner of it. Naming the journal at construction is the honest alternative: a durable
    /// store whose consumptions have nowhere to go refuses to open a flow, and that refusal is
    /// `a_store_with_no_consumption_journal_refuses_to_open_a_flow`.
    #[must_use]
    pub fn recording_consumptions(mut self, journal: Box<dyn ConsumptionJournal>) -> Self {
        self.consumptions = Some(journal);
        self
    }

    /// The medium, for the harness that reopens it.
    #[must_use]
    pub const fn medium(&self) -> &S {
        &self.medium
    }

    /// Replays what is on the medium into a fresh ledger.
    ///
    /// This is what a restart does, and it is the only way the ledger is ever populated from the
    /// medium: the in-memory projection is never trusted across a restart.
    pub fn recover(medium: S) -> StepCommitResult<Self> {
        let mut store = Self::new(medium);
        store.replay()?;
        Ok(store)
    }

    /// Writes one step of the sequence.
    fn write_step(&mut self, step: CommitStep, name: &str, bytes: &[u8]) -> StepCommitResult<()> {
        match step {
            CommitStep::RecoveryBarrier
            | CommitStep::PublicationBarrier
            | CommitStep::CommitBarrier
            | CommitStep::HeadBarrier => self.medium.barrier().map_err(Into::into),
            CommitStep::PublishHead => self.medium.publish(name, bytes).map_err(Into::into),
            CommitStep::ClearOrphanRefs => self.medium.remove(name).map_err(Into::into),
            _ => self.medium.write(name, bytes).map_err(Into::into),
        }
    }

    /// Replays the medium into a fresh ledger.
    ///
    /// The class of a request comes from the index **record**, never from which files happen to be
    /// present. The chain is walked forward from the genesis and stops at the first entry whose
    /// body is missing or whose checksum does not match — so what comes back is the longest valid
    /// prefix, and a corrupt tail is dropped rather than making the whole request unreadable.
    fn replay(&mut self) -> StepCommitResult<()> {
        let Some(index) = self
            .medium
            .read(REQUEST_INDEX)
            .map_err(StepCommitRefusal::from)?
        else {
            return Ok(());
        };
        let index = decode_request_index(&index, self.schema_version)?;
        // What the index holds is what no commit implies: the provisional sets of preparations that
        // may never have committed, the collector's tombstones and the applied class transitions.
        // It is installed before the chains are walked, because walking a chain promotes a
        // provisional set to committed and that promotion has to land on top of the record rather
        // than under it.
        self.ledger.provisional = index.provisional;
        self.ledger.tombstones = index.tombstones;
        self.ledger.transitions = index.transitions;
        for (request, durability, genesis_hash, geometry, acknowledged) in index.requests {
            self.ledger
                .open_request(request, durability, genesis_hash)?;
            let record = self.ledger.record_mut(request)?;
            record.acknowledged = acknowledged;
            record.geometry = geometry;
            let Some(head_bytes) = self
                .medium
                .read(&head_name(request))
                .map_err(StepCommitRefusal::from)?
            else {
                continue;
            };
            let chain = decode_chain(&head_bytes, self.schema_version)?;
            self.replay_chain(request, &chain)?;
        }
        for intent in index.intents {
            self.ledger
                .intents
                .insert((intent.request().get(), intent.step().get()), intent);
        }
        Ok(())
    }

    /// Whether every recovery payload a commit record names is still on the medium.
    fn recovery_payloads_present(
        &self,
        request: RequestId,
        record: &CommitRecord,
    ) -> StepCommitResult<bool> {
        for state in &record.recovery_states {
            if self
                .medium
                .read(&recovery_name(request, record.id, *state))
                .map_err(StepCommitRefusal::from)?
                .is_none()
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Walks the chain forward and keeps the longest **valid** prefix.
    ///
    /// Chapter 21.2 names three conditions, and all three are checked here rather than two: the
    /// record's own checksum has to match, its anchor has to name the record before it by both
    /// identifier and hash, and every recovery payload it names has to still be on the medium. A
    /// record failing any one of them ends the chain, and everything before it stays.
    fn replay_chain(&mut self, request: RequestId, chain: &[StepCommitId]) -> StepCommitResult<()> {
        let genesis_hash = self.ledger.record(request)?.genesis_hash.clone();
        let mut walked: Vec<CommitRecord> = Vec::new();
        for id in chain {
            let Some(bytes) = self
                .medium
                .read(&commit_name(request, *id))
                .map_err(StepCommitRefusal::from)?
            else {
                break;
            };
            // A tail that does not check out is not part of the chain. It is dropped, not
            // guessed at, and everything before it stays.
            let Ok(record) = CommitRecord::decode(&bytes, self.schema_version) else {
                break;
            };
            // The anchor has to be the link it claims. A record whose `Previous` names another
            // commit, or the right commit with the wrong hash, is not a link in this chain.
            let previous = walked.last().map(|previous| {
                HeadRecord::new(
                    previous.id,
                    previous.checksum.clone(),
                    previous.step,
                    previous.workload,
                    previous.descriptor.clone(),
                    previous.state_versions.clone(),
                )
            });
            if crate::verify::check_anchor_against_head(
                &record.anchor,
                request,
                &genesis_hash,
                previous.as_ref(),
            )
            .is_err()
            {
                break;
            }
            // And a commit whose recovery payload is gone cannot be resumed from, so it is not a
            // head this store will install.
            if !self.recovery_payloads_present(request, &record)? {
                break;
            }
            walked.push(record);
        }
        for record in walked {
            self.ledger.deferrals.insert(
                record.descriptor.digest().to_vec(),
                DeferralEdge {
                    descriptor: record.descriptor.clone(),
                    deferred: record.deferred_to.clone(),
                },
            );
            let entry = LedgerEntry {
                id: record.id,
                checksum: record.checksum.clone(),
                step: record.step,
                anchor: record.anchor.clone(),
                outbox: record.outbox.clone(),
                descriptor: record.descriptor.clone(),
                tokens: record.tokens.clone(),
                workload: record.workload,
            };
            let head = HeadRecord::new(
                record.id,
                record.checksum.clone(),
                record.step,
                record.workload,
                record.descriptor.clone(),
                record.state_versions.clone(),
            );
            self.ledger
                .entries
                .entry(request.get())
                .or_default()
                .push(entry);
            let committed_through = match &record.outbox {
                Some(outbox) => Some(outbox.last_sequence()?),
                None => self.ledger.record(request)?.committed_through,
            };
            // The same installation the live path performs, from the same two lists, so a recovered
            // ledger and a live one hold the same active roots and the same committed references.
            self.ledger.install_committed(
                request,
                record.id,
                &record.representations,
                &record.adopted_payloads,
            );
            let ledger_record = self.ledger.record_mut(request)?;
            ledger_record.head = Some(head);
            ledger_record.committed_through = committed_through;
        }
        Ok(())
    }

    fn persist_request_index(&mut self) -> StepCommitResult<()> {
        let bytes = encode_request_index(&self.ledger, self.schema_version)?;
        self.medium
            .write(REQUEST_INDEX, &bytes)
            .map_err(StepCommitRefusal::from)?;
        self.medium.barrier().map_err(Into::into)
    }
}

impl<S: BlockStore> StepCommitStore for WalStepCommitStore<S> {
    fn open_request(
        &mut self,
        request: RequestId,
        durability: StepDurabilityClass,
        genesis_hash: ContentHash,
    ) -> StepCommitResult<()> {
        // A local log is not a quorum, and saying so is the whole of this card's
        // `DurableReplicated` support.
        wal_class_admits(durability)?;
        self.ledger
            .open_request(request, durability, genesis_hash)?;
        self.persist_request_index()
    }

    fn pin_prompt_geometry(
        &mut self,
        request: RequestId,
        geometry: PromptGeometry,
    ) -> StepCommitResult<()> {
        self.ledger.pin_geometry(request, geometry)?;
        self.persist_request_index()
    }

    fn request_record(&self, request: RequestId) -> StepCommitResult<&RequestRecord> {
        self.ledger.record(request)
    }

    fn record_intent(&mut self, intent: SubmissionIntent) -> StepCommitResult<()> {
        self.ledger.record(intent.request())?;
        self.ledger
            .intents
            .insert((intent.request().get(), intent.step().get()), intent);
        // Durable before the step runs, which is what makes the bit-for-bit comparison afterwards
        // a comparison against something rather than against the caller's memory.
        self.persist_request_index()
    }

    fn intent_of(&self, request: RequestId, step: StepId) -> Option<&SubmissionIntent> {
        self.ledger.intents.get(&(request.get(), step.get()))
    }

    fn open_writer(&mut self, request: RequestId, state: u64) -> StepCommitResult<()> {
        self.ledger.record(request)?;
        self.ledger
            .writers
            .entry(request.get())
            .or_default()
            .insert(state);
        Ok(())
    }

    fn close_writer(&mut self, request: RequestId, state: u64) -> StepCommitResult<()> {
        self.ledger.record(request)?;
        if let Some(writers) = self.ledger.writers.get_mut(&request.get()) {
            writers.remove(&state);
        }
        Ok(())
    }

    fn repeat(
        &self,
        request: RequestId,
        commit: &StepCommit,
    ) -> StepCommitResult<Option<StepCommitReceipt>> {
        self.ledger.repeat_of(request, commit)
    }

    /// The sequence, in order, through the medium.
    ///
    /// Every step is a store operation, so a medium that stops at operation *n* stops here. Nothing
    /// in this function knows about the harness; what makes the interruption observable is that the
    /// head is installed last and nothing is reachable except through it.
    fn commit(&mut self, verified: VerifiedStepCommit) -> StepCommitResult<StepCommitReceipt> {
        let request = verified.commit().request();
        if let Some(receipt) = self.ledger.repeat_of(request, verified.commit())? {
            return Ok(receipt);
        }
        // The anchor, asked again before anything reaches the medium. `prepare` hands a caller a
        // verified commit to hold, so the head it was verified against may not be the head any
        // more; chapter 21.2 puts this check inside the atomic operation. `apply` asks it once
        // more at the end, and this call is what keeps a doomed commit from writing anything.
        self.ledger.check_anchor_now(verified.commit())?;
        let commit = verified.commit();
        let id = commit.idempotency_key();

        for record in commit.state_recovery() {
            let mut writer = CanonicalWriter::new();
            record.write_canonical(&mut writer);
            let bytes = writer.into_bytes();
            let name = recovery_name(request, id, record.state().get());
            self.write_step(CommitStep::WriteRecoveryPayloads, &name, &bytes)?;
            let orphans = self.ledger.provisional.entry(id.get()).or_default();
            orphans.record = Some(orphan_name(request, id));
            orphans.payloads.insert(name);
        }
        let orphans = self.ledger.provisional.entry(id.get()).or_default();
        orphans.record = Some(orphan_name(request, id));
        // A maintenance payload prepared a representation that is not visible yet. Its
        // `ProvisionalStateRefSet` names the manifests, primary blocks, sidecars and dependencies
        // that belong to this preparation, and until this commit lands they belong to nobody else.
        // The set exposes its canonical root and not its members, so what is registered here is the
        // root: the enumeration a collector would need to free each object one by one requires
        // accessors `tenta-state` does not expose, and that is routed rather than worked around.
        if let Some(payload) = commit.payload().maintenance() {
            for transition in payload.transitions() {
                let refs = transition.orphan_refs();
                if refs.is_empty() {
                    continue;
                }
                orphans
                    .payloads
                    .insert(provisional_refs_name(request, id, refs.canonical_root()));
            }
        }
        // The provisional set is what a crashed preparation leaves behind, so it goes to the medium
        // before the payloads it owns are barriered — a collector that only ever saw the payloads
        // would have no record of who owns them.
        let index = encode_request_index(&self.ledger, self.schema_version)?;
        self.write_step(CommitStep::RegisterProvisional, REQUEST_INDEX, &index)?;
        self.write_step(CommitStep::RecoveryBarrier, "", &[])?;

        let orphan_bytes = encode_orphans(&self.ledger, id)?;
        self.write_step(
            CommitStep::WriteOrphanRefs,
            &orphan_name(request, id),
            &orphan_bytes,
        )?;

        for publication in commit.state_publications() {
            let mut writer = CanonicalWriter::new();
            publication.write_canonical(&mut writer);
            self.write_step(
                CommitStep::WriteStateVersion,
                &version_name(request, id, publication.state().get()),
                &writer.into_bytes(),
            )?;
        }
        self.write_step(CommitStep::PublicationBarrier, "", &[])?;

        if let Some(record) = commit.output() {
            let mut writer = CanonicalWriter::new();
            record.write_canonical(&mut writer);
            self.write_step(
                CommitStep::WriteOutbox,
                &outbox_name(request, id),
                &writer.into_bytes(),
            )?;
        }

        // What this commit implies about the ledger's derived state travels *in the commit record*,
        // which the chain file installs atomically at the commit point. An index written earlier in
        // the sequence is a second, older copy of the same facts, and a restart that trusted it came
        // back one commit behind its own head.
        let representations = self.ledger.representation_updates(&verified)?;
        let adopted = self.ledger.adopted_payloads(id);
        let body = CommitRecord::from_verified(&verified, representations, adopted)
            .encode(self.schema_version)?;
        self.write_step(CommitStep::WriteCommit, &commit_name(request, id), &body)?;
        self.write_step(CommitStep::CommitBarrier, "", &[])?;

        // The commit point. The whole chain is installed, so recovery walks it forward.
        let mut chain: Vec<StepCommitId> = self
            .ledger
            .entries
            .get(&request.get())
            .map(|entries| entries.iter().map(|entry| entry.id).collect())
            .unwrap_or_default();
        chain.push(id);
        let head_bytes = encode_chain(&chain, self.schema_version)?;
        self.write_step(CommitStep::PublishHead, &head_name(request), &head_bytes)?;
        self.write_step(CommitStep::HeadBarrier, "", &[])?;
        self.write_step(CommitStep::ClearOrphanRefs, &orphan_name(request, id), &[])?;

        self.ledger.apply(&verified)
    }

    fn transition_durability(
        &mut self,
        transition: DurabilityTransitionCommit,
        checkpoint: Option<&crate::durability::FullRequestCheckpoint>,
    ) -> StepCommitResult<StepDurabilityClass> {
        // Validate, then make the record durable, then apply. The order is the whole point: the
        // in-memory class never moves ahead of the medium, so an interruption of the write leaves
        // the process holding the class the medium holds rather than one it does not.
        let record = validate_transition(&self.ledger, &transition, checkpoint, wal_class_admits)?;
        let mut writer = CanonicalWriter::new();
        writer.text("durability-transition");
        record.write_canonical(&mut writer);
        self.medium
            .write(
                &transition_name(record.request(), record.ordinal()),
                &writer.into_bytes(),
            )
            .map_err(StepCommitRefusal::from)?;
        self.medium.barrier().map_err(StepCommitRefusal::from)?;
        let target = apply_transition_record(&mut self.ledger, record)?;
        self.persist_request_index()?;
        Ok(target)
    }

    /// Moves the cursor, and the medium is what moves it.
    ///
    /// [`Self::durably_acknowledged`] answers from this ledger, so an in-memory cursor that moved
    /// before the index reached the medium would make the store report an acknowledgement as
    /// durable that no medium holds — and the outbox collector, which reads exactly that answer,
    /// would free the record. So the write is the commit point: the ledger is moved, the index is
    /// persisted, and a medium that refuses puts the ledger back where the medium says it is.
    fn acknowledge(
        &mut self,
        request: RequestId,
        cursor: OutputAckCursor,
    ) -> StepCommitResult<OutputAckCursor> {
        let previous = self.ledger.record(request)?.acknowledged;
        let next = apply_ack(&mut self.ledger, request, cursor)?;
        match self.persist_request_index() {
            Ok(()) => Ok(next),
            Err(refusal) => {
                self.ledger.record_mut(request)?.acknowledged = previous;
                Err(refusal)
            }
        }
    }

    fn committed_outbox(&self, request: RequestId) -> StepCommitResult<Vec<StepOutboxRecord>> {
        committed_outbox(&self.ledger, request, None)
    }

    fn committed_outbox_after(
        &self,
        request: RequestId,
        past: Option<OutputSequence>,
    ) -> StepCommitResult<Vec<StepOutboxRecord>> {
        committed_outbox(&self.ledger, request, past)
    }

    fn chain(&self, request: RequestId) -> StepCommitResult<Vec<StepCommitId>> {
        chain(&self.ledger, request)
    }

    fn chain_workloads(
        &self,
        request: RequestId,
    ) -> StepCommitResult<Vec<crate::identity::StatefulWorkloadKind>> {
        chain_workloads(&self.ledger, request)
    }

    fn committed_tokens(&self, request: RequestId) -> StepCommitResult<Vec<TokenId>> {
        committed_tokens(&self.ledger, request)
    }

    /// Frees what a preparation that never committed owns, from the medium.
    ///
    /// The tombstone is written before the payload is removed and persisted after, so a collector
    /// that dies half way through reruns over a set that already says which names it dealt with.
    /// What it returns is a count of freed names, not of flags.
    fn release_orphans(&mut self, id: StepCommitId) -> StepCommitResult<usize> {
        let (record, released) = release_orphans(&mut self.ledger, id)?;
        // The tombstones first: a collector that dies after removing a payload and before recording
        // the tombstone would rerun and find a name that is already gone.
        self.persist_request_index()?;
        for name in &released {
            self.medium.remove(name).map_err(StepCommitRefusal::from)?;
        }
        if let Some(record) = record {
            self.medium
                .remove(&record)
                .map_err(StepCommitRefusal::from)?;
        }
        self.medium.barrier().map_err(StepCommitRefusal::from)?;
        Ok(released.len())
    }

    fn workload_resume_descriptor(&self, request: RequestId) -> StepCommitResult<ContentHash> {
        workload_resume_descriptor(&self.ledger, request)
    }

    fn active_representation(
        &self,
        request: RequestId,
        state: u64,
    ) -> StepCommitResult<Option<&ActiveRepresentation>> {
        active_representation(&self.ledger, request, state)
    }

    /// The persisted cursor, which is the durable one: `acknowledge` writes the index and barriers
    /// before it returns, so a cursor this store reports has reached the medium.
    fn durably_acknowledged(&self, request: RequestId) -> StepCommitResult<Option<OutputSequence>> {
        Ok(self.ledger.record(request)?.acknowledged.sequence())
    }

    fn description(&self) -> String {
        format!(
            "write-ahead step commit store over {}",
            self.medium.description()
        )
    }

    fn consumption_journal(&mut self) -> Option<Box<dyn ConsumptionJournal>> {
        self.consumptions.take()
    }

    fn view(&self, request: RequestId, step: StepId) -> StepCommitResult<RequestView<'_>> {
        view(&self.ledger, request, step)
    }
}

/// The version of the write-ahead record format.
///
/// Version 3 moves everything a commit implies into the commit record: the active representation
/// roots it installs and the provisional payload names it adopts. Both used to live only in the
/// request index, which is written *before* the commit point, so a restart came back with the roots
/// and the refcounts of the commit before its own head. An older medium is refused rather than
/// half-read.
///
/// Version 5 (2026-11-21) admits the flush, a request's last commit (workload code 3, payload variant 4): a reader
/// of version 4 would not decode such a record and would recover the request as running, so it refuses the medium
/// by its version instead.
///
/// Version 6 (2026-11-21) keeps each request's prompt geometry in the request index ([`PromptGeometry`]): a reader of
/// version 5 would recover a request under the reopened flow's geometry, so it refuses the medium by its version.
///
/// Version 7 (2026-12-15) adds the prompt geometry's tail cut (`FlowSetup::prefill_tail_cut`, ADR-0055 amendment of
/// that date): a reader of version 6 would read the tail's tag as the next record's, so it refuses the medium by its
/// version.
pub const WAL_SCHEMA_VERSION: u32 = 7;

const REQUEST_INDEX: &str = "requests";

fn head_name(request: RequestId) -> String {
    format!("head-{}", request.get())
}

fn commit_name(request: RequestId, id: StepCommitId) -> String {
    format!("commit-{}-{}", request.get(), id.get())
}

fn recovery_name(request: RequestId, id: StepCommitId, state: u64) -> String {
    format!("recovery-{}-{}-{state}", request.get(), id.get())
}

fn version_name(request: RequestId, id: StepCommitId, state: u64) -> String {
    format!("version-{}-{}-{state}", request.get(), id.get())
}

fn outbox_name(request: RequestId, id: StepCommitId) -> String {
    format!("outbox-{}-{}", request.get(), id.get())
}

fn orphan_name(request: RequestId, id: StepCommitId) -> String {
    format!("orphans-{}-{}", request.get(), id.get())
}

/// The name a maintenance preparation's provisional reference set is owned under.
fn provisional_refs_name(request: RequestId, id: StepCommitId, root: &ContentHash) -> String {
    let mut hex = String::with_capacity(64);
    for byte in root.digest() {
        hex.push_str(&format!("{byte:02x}"));
    }
    format!("provisional-{}-{}-{hex}", request.get(), id.get())
}

fn transition_name(request: RequestId, ordinal: u64) -> String {
    format!("transition-{}-{ordinal}", request.get())
}

fn encode_orphans(ledger: &CommitLedger, id: StepCommitId) -> StepCommitResult<Vec<u8>> {
    let mut writer = CanonicalWriter::new();
    writer.text("orphan-refs");
    writer.u64(id.get());
    let payloads = ledger
        .provisional
        .get(&id.get())
        .map(|orphans| orphans.payloads.len())
        .unwrap_or(0);
    writer.list(payloads);
    if let Some(orphans) = ledger.provisional.get(&id.get()) {
        for payload in &orphans.payloads {
            writer.text(payload);
        }
    }
    Ok(writer.into_bytes())
}

/// The head file: the whole chain in order, installed atomically at the commit point.
///
/// The chain rather than the last identifier, because recovery has to reconstruct the **longest
/// valid** chain. Walking backwards from a head whose own record is corrupt cannot find the
/// predecessor — the predecessor is named inside the record that failed to decode.
fn encode_chain(chain: &[StepCommitId], schema_version: u32) -> StepCommitResult<Vec<u8>> {
    let mut writer = CanonicalWriter::new();
    writer.u32(schema_version);
    writer.list(chain.len());
    for id in chain {
        writer.u64(id.get());
    }
    let body = writer.into_bytes();
    let mut checksummer = CanonicalWriter::new();
    checksummer.bytes(&body);
    let checksum = checksummer.hash(schema("step-commit-head", 1)?)?;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(body.len() as u64).to_be_bytes());
    bytes.extend_from_slice(&body);
    bytes.extend_from_slice(checksum.digest());
    Ok(bytes)
}

fn decode_chain(bytes: &[u8], schema_version: u32) -> StepCommitResult<Vec<StepCommitId>> {
    let mut outer = Reader::new(bytes);
    let length = usize::try_from(outer.u64()?).map_err(|_| StepCommitRefusal::RecordTruncated {
        needed: usize::MAX,
        present: bytes.len(),
    })?;
    let body = outer.take(length)?.to_vec();
    let stored = outer.take(32)?;
    let mut checksummer = CanonicalWriter::new();
    checksummer.bytes(&body);
    if checksummer.hash(schema("step-commit-head", 1)?)?.digest() != stored {
        return Err(StepCommitRefusal::ChecksumMismatch);
    }
    let mut reader = CanonicalReader::new(&body);
    let found = reader.u32()?;
    if found != schema_version {
        return Err(StepCommitRefusal::UnknownVariant {
            subject: VariantSubject::RecordKind,
            code: found,
        });
    }
    let count = reader.list()?;
    let mut chain = Vec::with_capacity(count);
    for _ in 0..count {
        chain.push(StepCommitId::new(reader.u64()?)?);
    }
    Ok(chain)
}

/// The request index: the class, the genesis record and the submission intents.
///
/// One file rather than several, because recovery reads the class from a **record** and never from
/// the presence of a file. A class inferred from which files happen to be on the medium is a class
/// that changes when a collector runs.
fn encode_request_index(ledger: &CommitLedger, schema_version: u32) -> StepCommitResult<Vec<u8>> {
    let body = encode_request_index_body(ledger, schema_version)?;
    // The same length-plus-digest framing the head file and every commit record carry. This file
    // holds the class, the genesis anchor and the intents the commit is compared against bit for
    // bit; leaving it the one unprotected file would make a flipped byte in a genesis digest
    // replay as truth.
    let mut checksummer = CanonicalWriter::new();
    checksummer.bytes(&body);
    let checksum = checksummer.hash(schema("step-commit-request-index", 1)?)?;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(body.len() as u64).to_be_bytes());
    bytes.extend_from_slice(&body);
    bytes.extend_from_slice(checksum.digest());
    Ok(bytes)
}

fn encode_request_index_body(
    ledger: &CommitLedger,
    schema_version: u32,
) -> StepCommitResult<Vec<u8>> {
    let mut writer = CanonicalWriter::new();
    writer.u32(schema_version);
    writer.list(ledger.requests.len());
    for record in ledger.requests.values() {
        writer.u64(record.request.get());
        writer.u32(record.durability.code());
        writer.digest(&record.genesis_hash);
        match record.geometry {
            None => writer.text("no-geometry"),
            Some(geometry) => {
                writer.text("geometry");
                writer.u64(geometry.reusable_prefix as u64);
                writer.u64(geometry.chunk_tokens as u64);
                match geometry.end_cut {
                    None => writer.text("no-end-cut"),
                    Some(cut) => {
                        writer.text("end-cut");
                        writer.u64(cut as u64);
                    }
                }
                match geometry.tail_cut {
                    None => writer.text("no-tail-cut"),
                    Some(cut) => {
                        writer.text("tail-cut");
                        writer.u64(cut as u64);
                    }
                }
            }
        }
        record.acknowledged.write_canonical(&mut writer);
    }
    writer.list(ledger.intents.len());
    for intent in ledger.intents.values() {
        writer.u64(intent.request().get());
        writer.u64(intent.step().get());
        writer.u64(intent.plan_epoch().get());
        writer.list(intent.expected_state_publications().len());
        for contract in intent.expected_state_publications() {
            writer.u64(contract.state().get());
            writer.u64(contract.expected_version().get());
            writer.u64(contract.writer_epoch().get());
            writer.u64(contract.error_contract().get());
        }
    }
    // The collector's own state. Without it a restart finds an empty provisional set, decides there
    // is nothing to collect, and the payloads a dead preparation owns stay on the medium forever.
    writer.list(ledger.provisional.len());
    for (id, orphans) in &ledger.provisional {
        writer.u64(*id);
        match &orphans.record {
            Some(name) => {
                writer.text("record");
                writer.text(name);
            }
            None => writer.text("no-record"),
        }
        writer.list(orphans.payloads.len());
        for name in &orphans.payloads {
            writer.text(name);
        }
    }
    writer.list(ledger.tombstones.len());
    for name in &ledger.tombstones {
        writer.text(name);
    }
    writer.list(ledger.transitions.values().map(Vec::len).sum());
    for record in ledger.transitions.values().flatten() {
        record.write_canonical(&mut writer);
    }
    Ok(writer.into_bytes())
}

/// What the index holds, once it has been read back and checked.
///
/// Only what no committed record implies. The active representation roots and the committed
/// refcounts used to be here as well, and being here meant being written before the commit point:
/// they now travel in the commit record, which the chain file installs atomically.
struct RequestIndex {
    requests: Vec<(
        RequestId,
        StepDurabilityClass,
        ContentHash,
        Option<PromptGeometry>,
        OutputAckCursor,
    )>,
    intents: Vec<SubmissionIntent>,
    provisional: BTreeMap<u64, OrphanRefs>,
    tombstones: BTreeSet<String>,
    transitions: BTreeMap<u64, Vec<DurabilityTransitionRecord>>,
}

fn decode_request_index(bytes: &[u8], schema_version: u32) -> StepCommitResult<RequestIndex> {
    let mut outer = Reader::new(bytes);
    let length = usize::try_from(outer.u64()?).map_err(|_| StepCommitRefusal::RecordTruncated {
        needed: usize::MAX,
        present: bytes.len(),
    })?;
    let body = outer.take(length)?.to_vec();
    let stored = outer.take(32)?;
    let mut checksummer = CanonicalWriter::new();
    checksummer.bytes(&body);
    if checksummer
        .hash(schema("step-commit-request-index", 1)?)?
        .digest()
        != stored
    {
        return Err(StepCommitRefusal::ChecksumMismatch);
    }
    decode_request_index_body(&body, schema_version)
}

/// A count the request index stores as a `u64`, read back as the `usize` it was written from.
fn index_usize(value: u64) -> StepCommitResult<usize> {
    usize::try_from(value).map_err(|_| StepCommitRefusal::RecordTruncated {
        needed: usize::MAX,
        present: 0,
    })
}

fn decode_request_index_body(bytes: &[u8], schema_version: u32) -> StepCommitResult<RequestIndex> {
    let mut reader = CanonicalReader::new(bytes);
    let found = reader.u32()?;
    if found != schema_version {
        return Err(StepCommitRefusal::UnknownVariant {
            subject: VariantSubject::RecordKind,
            code: found,
        });
    }
    let count = reader.list()?;
    let mut requests = Vec::with_capacity(count);
    for _ in 0..count {
        let request = RequestId::new(reader.u64()?)?;
        let code = reader.u32()?;
        let durability =
            StepDurabilityClass::from_code(code).ok_or(StepCommitRefusal::UnknownVariant {
                subject: VariantSubject::DurabilityClass,
                code,
            })?;
        let genesis = reader.digest()?;
        let geometry = match reader.text()?.as_str() {
            "no-geometry" => None,
            "geometry" => {
                let reusable_prefix = index_usize(reader.u64()?)?;
                let chunk_tokens = index_usize(reader.u64()?)?;
                let end_cut = match reader.text()?.as_str() {
                    "no-end-cut" => None,
                    "end-cut" => Some(index_usize(reader.u64()?)?),
                    other => {
                        return Err(StepCommitRefusal::UnknownVariant {
                            subject: VariantSubject::RecordKind,
                            code: other.len() as u32,
                        });
                    }
                };
                let tail_cut = match reader.text()?.as_str() {
                    "no-tail-cut" => None,
                    "tail-cut" => Some(index_usize(reader.u64()?)?),
                    other => {
                        return Err(StepCommitRefusal::UnknownVariant {
                            subject: VariantSubject::RecordKind,
                            code: other.len() as u32,
                        });
                    }
                };
                Some(PromptGeometry {
                    reusable_prefix,
                    chunk_tokens,
                    end_cut,
                    tail_cut,
                })
            }
            other => {
                return Err(StepCommitRefusal::UnknownVariant {
                    subject: VariantSubject::RecordKind,
                    code: other.len() as u32,
                });
            }
        };
        let acknowledged = match reader.text()?.as_str() {
            "before-first" => OutputAckCursor::BeforeFirst,
            "acknowledged-through" => {
                OutputAckCursor::AcknowledgedThrough(OutputSequence::new(reader.u64()?)?)
            }
            other => {
                return Err(StepCommitRefusal::UnknownVariant {
                    subject: VariantSubject::RecordKind,
                    code: other.len() as u32,
                });
            }
        };
        requests.push((request, durability, genesis, geometry, acknowledged));
    }
    let count = reader.list()?;
    let mut intents = Vec::with_capacity(count);
    for _ in 0..count {
        let request = RequestId::new(reader.u64()?)?;
        let step = StepId::new(reader.u64()?)?;
        let plan_epoch = tenta_core_types::PlanEpoch::from_raw(reader.u64()?);
        let contracts = reader.list()?;
        let mut expected = Vec::with_capacity(contracts);
        for _ in 0..contracts {
            let state = tenta_state::identity::StateId::new(reader.u64()?)?;
            let version = tenta_core_types::StateVersion::from_raw(reader.u64()?);
            let epoch = tenta_core_types::WriterEpoch::from_raw(reader.u64()?);
            let contract = tenta_state::encoding::StateErrorContractId::new(reader.u64()?)?;
            expected.push(crate::publication::StatePublicationContract::new(
                state, version, epoch, contract,
            ));
        }
        intents.push(SubmissionIntent::record(
            request, step, plan_epoch, expected,
        )?);
    }
    let count = reader.list()?;
    let mut provisional = BTreeMap::new();
    for _ in 0..count {
        let id = reader.u64()?;
        let record = match reader.text()?.as_str() {
            "record" => Some(reader.text()?),
            "no-record" => None,
            other => {
                return Err(StepCommitRefusal::UnknownVariant {
                    subject: VariantSubject::RecordKind,
                    code: other.len() as u32,
                });
            }
        };
        let payloads = reader.list()?;
        let mut names = BTreeSet::new();
        for _ in 0..payloads {
            names.insert(reader.text()?);
        }
        provisional.insert(
            id,
            OrphanRefs {
                record,
                payloads: names,
            },
        );
    }
    let count = reader.list()?;
    let mut tombstones = BTreeSet::new();
    for _ in 0..count {
        tombstones.insert(reader.text()?);
    }
    let count = reader.list()?;
    let mut transitions: BTreeMap<u64, Vec<DurabilityTransitionRecord>> = BTreeMap::new();
    for _ in 0..count {
        let request = RequestId::new(reader.u64()?)?;
        let ordinal = reader.u64()?;
        let source_code = reader.u32()?;
        let source = StepDurabilityClass::from_code(source_code).ok_or(
            StepCommitRefusal::UnknownVariant {
                subject: VariantSubject::DurabilityClass,
                code: source_code,
            },
        )?;
        let target_code = reader.u32()?;
        let target = StepDurabilityClass::from_code(target_code).ok_or(
            StepCommitRefusal::UnknownVariant {
                subject: VariantSubject::DurabilityClass,
                code: target_code,
            },
        )?;
        let anchor = reader.anchor()?;
        transitions
            .entry(request.get())
            .or_default()
            .push(DurabilityTransitionRecord {
                request,
                ordinal,
                source,
                target,
                anchor,
            });
    }
    Ok(RequestIndex {
        requests,
        intents,
        provisional,
        tombstones,
        transitions,
    })
}

/// What a commit looks like on the medium.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CommitRecord {
    id: StepCommitId,
    checksum: ContentHash,
    step: StepId,
    workload: crate::identity::StatefulWorkloadKind,
    anchor: StepCommitAnchor,
    descriptor: ContentHash,
    state_versions: Vec<(
        tenta_state::identity::StateId,
        tenta_core_types::StateVersion,
    )>,
    /// The states whose recovery payloads this commit needs on the medium to be resumable.
    recovery_states: Vec<u64>,
    /// The descriptor this commit's resume descriptor defers to, or nothing for a workload one.
    ///
    /// The resume graph lives with the records rather than in a separate index, so a chain replayed
    /// from the medium reconstructs it exactly — including the last commit before a crash, which an
    /// index written earlier in the sequence would not have.
    deferred_to: Option<ContentHash>,
    /// The active representation roots this commit installs, per state.
    ///
    /// Chapter 21.2 makes the store the register of the numerical half as well as the logical one,
    /// and this is where that half is durable. It rides in the record rather than in the request
    /// index because the record is what the chain file installs at the commit point: an index
    /// written earlier in the sequence is a copy of the roots as of the *previous* commit.
    representations: Vec<(u64, ActiveRepresentation)>,
    /// The provisional payload names this commit adopted.
    ///
    /// Invariant 43's promotion, made durable. Without it a restart reads a provisional set that
    /// still names the head's own recovery payloads, and the collector frees them.
    adopted_payloads: Vec<String>,
    outbox: Option<StepOutboxRecord>,
    /// The tokens this commit's `Decode` payload carried, empty for every other payload.
    ///
    /// It rides in the record because a restart has to be able to read what was committed without
    /// asking a backend to produce it again. The payload itself is not stored — only the token list
    /// recovery needs — so this is not a second copy of the commit body.
    tokens: Vec<TokenId>,
}

impl CommitRecord {
    fn from_verified(
        verified: &VerifiedStepCommit,
        representations: Vec<(u64, ActiveRepresentation)>,
        adopted_payloads: Vec<String>,
    ) -> Self {
        let commit = verified.commit();
        Self {
            id: commit.idempotency_key(),
            checksum: commit.checksum().clone(),
            step: commit.step(),
            workload: commit.safe_point().workload(),
            anchor: commit.expected_previous_commit().clone(),
            descriptor: verified.descriptor().canonical_hash().clone(),
            state_versions: commit.safe_point().logical_state_versions().to_vec(),
            recovery_states: commit
                .state_recovery()
                .iter()
                .map(|record| record.state().get())
                .collect(),
            deferred_to: verified
                .descriptor()
                .checkpoints()
                .deferred_to()
                .map(|address| address.hash().clone()),
            representations,
            adopted_payloads,
            outbox: commit.output().cloned(),
            tokens: committed_tokens_of(commit.payload()),
        }
    }

    fn body(&self, schema_version: u32) -> Vec<u8> {
        let mut writer = CanonicalWriter::new();
        writer.u32(schema_version);
        writer.u64(self.id.get());
        writer.digest(&self.checksum);
        writer.u64(self.step.get());
        writer.u32(self.workload.code());
        crate::commit::write_anchor(&self.anchor, &mut writer);
        writer.digest(&self.descriptor);
        writer.list(self.state_versions.len());
        for (state, version) in &self.state_versions {
            writer.u64(state.get());
            writer.u64(version.get());
        }
        writer.list(self.recovery_states.len());
        for state in &self.recovery_states {
            writer.u64(*state);
        }
        match &self.deferred_to {
            Some(hash) => {
                writer.text("defers");
                writer.digest(hash);
            }
            None => writer.text("workload"),
        }
        writer.list(self.representations.len());
        for (state, active) in &self.representations {
            writer.u64(*state);
            active.write_canonical(&mut writer);
        }
        writer.list(self.adopted_payloads.len());
        for name in &self.adopted_payloads {
            writer.text(name);
        }
        match &self.outbox {
            Some(record) => {
                writer.text("present");
                record.write_canonical(&mut writer);
            }
            None => writer.text("absent"),
        }
        writer.list(self.tokens.len());
        for token in &self.tokens {
            writer.u32(token.get());
        }
        writer.into_bytes()
    }

    fn encode(&self, schema_version: u32) -> StepCommitResult<Vec<u8>> {
        let body = self.body(schema_version);
        let mut writer = CanonicalWriter::new();
        writer.bytes(&body);
        let checksum = writer.hash(schema("step-commit-record", 1)?)?;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(body.len() as u64).to_be_bytes());
        bytes.extend_from_slice(&body);
        bytes.extend_from_slice(checksum.digest());
        Ok(bytes)
    }

    /// Decodes a record and refuses one that does not check out.
    ///
    /// The body is re-encoded from what was decoded and compared, so a record that decodes into
    /// something other than what was written fails here rather than downstream.
    fn decode(bytes: &[u8], schema_version: u32) -> StepCommitResult<Self> {
        let mut reader = Reader::new(bytes);
        let length =
            usize::try_from(reader.u64()?).map_err(|_| StepCommitRefusal::RecordTruncated {
                needed: usize::MAX,
                present: bytes.len(),
            })?;
        let body = reader.take(length)?.to_vec();
        let stored = reader.take(32)?;
        let mut writer = CanonicalWriter::new();
        writer.bytes(&body);
        if writer.hash(schema("step-commit-record", 1)?)?.digest() != stored {
            return Err(StepCommitRefusal::ChecksumMismatch);
        }
        decode_commit_body(&body, schema_version)
    }
}

fn decode_commit_body(body: &[u8], schema_version: u32) -> StepCommitResult<CommitRecord> {
    // The body is canonical, so it is walked with the same tags the writer produced.
    let mut reader = CanonicalReader::new(body);
    let found = reader.u32()?;
    if found != schema_version {
        return Err(StepCommitRefusal::UnknownVariant {
            subject: VariantSubject::RecordKind,
            code: found,
        });
    }
    let id = StepCommitId::new(reader.u64()?)?;
    let checksum = reader.digest()?;
    let step = StepId::new(reader.u64()?)?;
    let workload_code = reader.u32()?;
    let workload = crate::identity::StatefulWorkloadKind::from_code(workload_code).ok_or(
        StepCommitRefusal::UnknownVariant {
            subject: VariantSubject::WorkloadKind,
            code: workload_code,
        },
    )?;
    let anchor = reader.anchor()?;
    let descriptor = reader.digest()?;
    let count = reader.list()?;
    let mut state_versions = Vec::with_capacity(count);
    for _ in 0..count {
        let state = tenta_state::identity::StateId::new(reader.u64()?)?;
        let version = tenta_core_types::StateVersion::from_raw(reader.u64()?);
        state_versions.push((state, version));
    }
    let count = reader.list()?;
    let mut recovery_states = Vec::with_capacity(count);
    for _ in 0..count {
        recovery_states.push(reader.u64()?);
    }
    let deferred_to = match reader.text()?.as_str() {
        "defers" => Some(reader.digest()?),
        "workload" => None,
        other => {
            return Err(StepCommitRefusal::UnknownVariant {
                subject: VariantSubject::RecordKind,
                code: other.len() as u32,
            });
        }
    };
    let count = reader.list()?;
    let mut representations = Vec::with_capacity(count);
    for _ in 0..count {
        let state = reader.u64()?;
        representations.push((state, reader.active_representation()?));
    }
    let count = reader.list()?;
    let mut adopted_payloads = Vec::with_capacity(count);
    for _ in 0..count {
        adopted_payloads.push(reader.text()?);
    }
    let outbox = match reader.text()?.as_str() {
        "absent" => None,
        "present" => Some(reader.outbox()?),
        other => {
            return Err(StepCommitRefusal::UnknownVariant {
                subject: VariantSubject::RecordKind,
                code: other.len() as u32,
            });
        }
    };
    let count = reader.list()?;
    let mut tokens = Vec::with_capacity(count);
    for _ in 0..count {
        tokens.push(TokenId::new(reader.u32()?));
    }
    Ok(CommitRecord {
        id,
        checksum,
        step,
        workload,
        anchor,
        descriptor,
        state_versions,
        recovery_states,
        deferred_to,
        representations,
        adopted_payloads,
        outbox,
        tokens,
    })
}

/// A bounds-checked reader over raw bytes.
/// The domain-specific half of the canonical reader: the shapes only this module decodes.
impl CanonicalReader<'_> {
    fn anchor(&mut self) -> StepCommitResult<StepCommitAnchor> {
        match self.text()?.as_str() {
            "genesis" => {
                let request = RequestId::new(self.u64()?)?;
                let genesis_hash = self.digest()?;
                Ok(StepCommitAnchor::Genesis {
                    request,
                    genesis_hash,
                })
            }
            "previous" => {
                let commit = StepCommitId::new(self.u64()?)?;
                let commit_hash = self.digest()?;
                Ok(StepCommitAnchor::Previous {
                    commit,
                    commit_hash,
                })
            }
            other => Err(StepCommitRefusal::UnknownVariant {
                subject: VariantSubject::AnchorKind,
                code: other.len() as u32,
            }),
        }
    }

    /// One active representation root, in the order [`ActiveRepresentation::write_canonical`] writes.
    fn active_representation(&mut self) -> StepCommitResult<ActiveRepresentation> {
        let version = StateVersion::from_raw(self.u64()?);
        let writer_epoch = WriterEpoch::from_raw(self.u64()?);
        let lineage_root = NumericalLineageRoot::from_hash(self.digest()?);
        let generation = RepresentationGeneration::from_raw(self.u64()?);
        Ok(ActiveRepresentation {
            version,
            writer_epoch,
            lineage_root,
            generation,
        })
    }

    fn outbox(&mut self) -> StepCommitResult<StepOutboxRecord> {
        let label = self.text()?;
        if label != "step-outbox-record" {
            return Err(StepCommitRefusal::UnknownVariant {
                subject: VariantSubject::RecordKind,
                code: label.len() as u32,
            });
        }
        let request = RequestId::new(self.u64()?)?;
        let first = OutputSequence::new(self.u64()?)?;
        let count = self.list()?;
        let mut fragments = Vec::with_capacity(count);
        for _ in 0..count {
            match self.text()?.as_str() {
                "token-text" => fragments.push(crate::outbox::StepOutputFragment::TokenText(
                    crate::outbox::OutputFragment::new(&self.text()?),
                )),
                "artifact" => {
                    let kind = self.text()?;
                    let version = self.u32()?;
                    let content = self.digest()?;
                    fragments.push(crate::outbox::StepOutputFragment::Artifact(
                        crate::outbox::ArtifactOutboxFragment::new(&kind, version, content),
                    ));
                }
                other => {
                    return Err(StepCommitRefusal::UnknownVariant {
                        subject: VariantSubject::RecordKind,
                        code: other.len() as u32,
                    });
                }
            }
        }
        StepOutboxRecord::new(request, first, fragments)
    }
}
