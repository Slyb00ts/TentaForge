// =============================================================================
// File: import.rs
// Description: Step 8: the target's durable ledger, and the one transaction that installs a head.
// Example: let receipt = store.install(staged, commit, &authority, &clock)?;
// =============================================================================

//! Chapter 29 puts the import in one transaction and lists what it does: consume the `StateImport`
//! admission whose payload hash binds the import identity, the body hash and the proof identity;
//! write the `OperationIntent`, the `HandoffImportCommit` and the committed references; and install
//! the `ImportedStepHead` as the local authoritative head, **not yet admitted to execution**.
//!
//! ## The order is the contract
//!
//! [`ImportStep::SEQUENCE`] is what the medium is asked to do and in what order.
//! [`ImportStep::PublishHead`] is the commit point: everything before it can be interrupted and a
//! reopened store shows an import that never happened; everything from it on is an import that did.
//! The consumption of the token happens **before** the head is published, which is chapter 29's own
//! rule that a failed publication does not un-consume the `StateImport` — and it is what makes
//! `failed_cas_does_not_unconsume_state_import` a fact about a store reopened from disk.
//!
//! ## What is deliberately not here
//!
//! The `StepCommitStore` of `TF-P02-016` is the authoritative register of a request's head, and this
//! is not a second one: this store holds the *handoff* records — the body, the payloads, the proof,
//! the reference counts and the imported head — that the store's public contract has no signature
//! for. Where the two meet is [`ImportedStepHead::check_first_commit_anchor`], which the new owner's
//! first commit passes through before it is presented to the commit store. That the commit store
//! cannot itself be seeded with an imported head is a finding against `TF-P02-016`, recorded in this
//! card's evidence rather than worked around here.

use crate::body::{HandoffDurabilityProof, HandoffImportBody, HandoffImportCommit};
use crate::epoch::{HandoffEpochMachine, HandoffPhase};
use crate::error::{HandoffError, HandoffErrorKind, HandoffResult};
use crate::exclusion::{ExclusiveInstall, ExclusiveRecordMedium};
use crate::head::ImportedStepHead;
use crate::identity::{HandoffDurabilityProofId, HandoffImportCommitId};
use crate::verify::VerifiedHandoff;
use crate::wire::{
    DurabilityProofRecord, ImportedHeadRecord, decode_body, decode_imported_head_record,
    decode_proof_record, encode_body, encode_imported_head_record, encode_proof_record,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tenta_core_types::{ContentHash, RequestId, SecureClock};
use tenta_security::{
    AdmissionIdentity, AuthorizationStateMachine, AuthorizedOperationKind, OperationIntent,
    OperationStore, payload_hash,
};
use tenta_state::tiering::persistent::BlockStore;

/// The name an imported head lives under.
#[must_use]
pub fn imported_head_name(request: RequestId) -> String {
    format!("handoff-imported-head-{}", request.get())
}

/// The name a durability proof lives under.
#[must_use]
pub fn proof_name(proof: HandoffDurabilityProofId) -> String {
    format!("handoff-proof-{}", proof.get())
}

/// The name an orphan marker lives under.
///
/// Chapter 29: a failed compare-and-swap, a timeout before publication or a lost reservation marks
/// the imported head and the import an orphan. A marker that lived in a `BTreeSet` said so until
/// the process ended, which is not what "marks" means for a record recovery reads.
#[must_use]
pub fn orphan_marker_name(import: HandoffImportCommitId) -> String {
    format!("handoff-orphan-{}", import.get())
}

/// The name one content-addressed payload lives under.
#[must_use]
pub fn payload_name(hash: &ContentHash) -> String {
    let mut name = String::with_capacity(80);
    name.push_str("handoff-payload-");
    name.push_str(hash.domain().name());
    name.push('-');
    for byte in hash.digest() {
        name.push_str(&format!("{byte:02x}"));
    }
    name
}

/// One step of the import sequence. The order is the contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImportStep {
    /// The body, under its content address.
    WriteBody,
    /// Every state and recovery payload the body names.
    WritePayloads,
    /// Everything written so far has reached the medium.
    PayloadBarrier,
    /// The proof, and the provisional reference counts it covers.
    WriteProvisionalRefs,
    /// The references have reached the medium.
    RefsBarrier,
    /// The `StateImport` token is spent and the intent written, in the operation ledger's own
    /// transaction. After this the token is gone whatever happens next.
    ConsumeStateImport,
    /// The imported head becomes the local authoritative head, atomically. The commit point.
    PublishHead,
    /// The head is durable. Realized inside the same exclusive install as
    /// [`ImportStep::PublishHead`]: the medium answers `Installed` only after the bytes are whole
    /// and durable, so this step names a property of that answer rather than a separate call.
    HeadBarrier,
    /// The provisional references become committed.
    PromoteRefs,
}

impl ImportStep {
    /// The whole sequence, in order.
    pub const SEQUENCE: [Self; 9] = [
        Self::WriteBody,
        Self::WritePayloads,
        Self::PayloadBarrier,
        Self::WriteProvisionalRefs,
        Self::RefsBarrier,
        Self::ConsumeStateImport,
        Self::PublishHead,
        Self::HeadBarrier,
        Self::PromoteRefs,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WriteBody => "write body",
            Self::WritePayloads => "write payloads",
            Self::PayloadBarrier => "payload barrier",
            Self::WriteProvisionalRefs => "write provisional refs",
            Self::RefsBarrier => "refs barrier",
            Self::ConsumeStateImport => "consume state import",
            Self::PublishHead => "publish head",
            Self::HeadBarrier => "head barrier",
            Self::PromoteRefs => "promote refs",
        }
    }

    /// Whether an interruption at or after this step leaves an import that happened.
    #[must_use]
    pub const fn is_committed(self) -> bool {
        matches!(
            self,
            Self::PublishHead | Self::HeadBarrier | Self::PromoteRefs
        )
    }
}

impl fmt::Display for ImportStep {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The body of the `StateImport` token's payload.
///
/// Chapter 29: the payload hash binds the import identity, the body hash and the proof identity —
/// exactly those three and nothing else, so a token issued for one import cannot cover another.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateImportPayload {
    import: HandoffImportCommitId,
    body_hash: ContentHash,
    proof: HandoffDurabilityProofId,
}

impl StateImportPayload {
    #[must_use]
    pub const fn new(
        import: HandoffImportCommitId,
        body_hash: ContentHash,
        proof: HandoffDurabilityProofId,
    ) -> Self {
        Self {
            import,
            body_hash,
            proof,
        }
    }

    /// The hash the authorization state machine issues the token under.
    pub fn canonical_hash(&self) -> HandoffResult<ContentHash> {
        Ok(payload_hash(AuthorizedOperationKind::StateImport, self)?)
    }
}

impl tenta_security::AuthorizedBody for StateImportPayload {
    fn write_canonical_without_authorization(&self, writer: &mut tenta_security::CanonicalWriter) {
        writer.text("handoff-state-import-payload");
        writer.u64(self.import.get());
        writer.digest(&self.body_hash);
        writer.u64(self.proof.get());
    }
}

/// Everything durable that must exist before the token is spent.
///
/// Produced by [`HandoffImportStore::stage`] and consumed by [`HandoffImportStore::install`]. It is
/// a separate value so that a caller cannot install a head for payloads that were never written.
#[derive(Debug)]
pub struct StagedImport {
    import: HandoffImportCommitId,
    request: RequestId,
    head: ImportedStepHead,
    proof: HandoffDurabilityProofId,
    payloads: Vec<ContentHash>,
    /// The blobs this staging wrote, which the install adopts. Names are derived from these, so the
    /// durable record carries content addresses rather than strings.
    written: Vec<ContentHash>,
    /// The address of the claims [`crate::verify::verify`] validated.
    ///
    /// Not a caller argument. `install` used to take the claims hash from whoever called it, so the
    /// hash written into the `OperationIntent` was one nothing had checked; it is now the address of
    /// the `ImmutableHandoffClaims` the verification established, and `stage` refuses a body that
    /// names any other.
    claims: ContentHash,
}

impl StagedImport {
    #[must_use]
    pub const fn import(&self) -> HandoffImportCommitId {
        self.import
    }

    #[must_use]
    pub const fn head(&self) -> &ImportedStepHead {
        &self.head
    }

    #[must_use]
    pub fn payloads(&self) -> &[ContentHash] {
        &self.payloads
    }

    /// The claims address the verification established and the body agreed with.
    #[must_use]
    pub const fn claims(&self) -> &ContentHash {
        &self.claims
    }
}

/// What one installed import left behind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportReceipt {
    import: HandoffImportCommitId,
    request: RequestId,
    authority_domain_id: tenta_core_types::AuthorityDomainId,
    admission: u64,
    promoted: usize,
}

impl ImportReceipt {
    #[must_use]
    pub const fn import(&self) -> HandoffImportCommitId {
        self.import
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub fn identity(&self) -> AdmissionIdentity {
        AdmissionIdentity::new(self.authority_domain_id.clone(), self.admission)
    }

    /// The token identity this import spent. What a retry reads the intent under.
    #[must_use]
    pub const fn admission(&self) -> u64 {
        self.admission
    }

    #[must_use]
    pub const fn promoted_references(&self) -> usize {
        self.promoted
    }
}

/// The four values chapter 29's `HandoffImportCommit` carries, recovered off the medium.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveredImportCommit {
    pub import: HandoffImportCommitId,
    pub body_hash: ContentHash,
    pub durability_proof: HandoffDurabilityProofId,
    /// The `StateImport` token identity, which a retry reads the `OperationIntent` under.
    pub admission: u64,
}

/// The target's durable handoff ledger.
///
/// Two media, because the head and the payloads have different exclusion requirements. The payload
/// medium ([`BlockStore`]) is a name-to-bytes medium whose `publish` replaces whatever it lands on —
/// the right semantics for content-addressed bodies and payloads, which are written once under a
/// hash of their own bytes. It is the wrong semantics for the imported head: two processes importing
/// the same request into one directory would both publish, last writer winning, while each process's
/// in-memory `heads` map kept saying it was the only one. The head therefore installs through an
/// [`ExclusiveRecordMedium`], whose `install_exclusive` is atomic with respect to every other
/// process on the medium — the same primitive the ownership store's compare-and-swap rests on.
#[derive(Debug)]
pub struct HandoffImportStore<S: BlockStore, E: ExclusiveRecordMedium> {
    medium: S,
    head_medium: E,
    operations: OperationStore,
    /// The head records the exclusive medium holds, by request. Read back on every open; never a
    /// cache of something only this process knows.
    heads: BTreeMap<u64, ImportedHeadRecord>,
    proofs: BTreeMap<u64, HandoffDurabilityProof>,
    /// The payload set of each proof, by proof identity. The collector needs the members, and a
    /// proof carries only their root — so the members travel in the proof's own durable record and
    /// are read back here, bound to the proof by its payload set root.
    proof_payloads: BTreeMap<u64, Vec<ContentHash>>,
    /// Payloads a staged import owns until an install adopts them. Process-local by construction: a
    /// staging that never installed leaves orphan blobs, which are what the collector is for.
    provisional: BTreeMap<u64, Vec<ContentHash>>,
    /// Payload names an install adopted, with how many installs hold each. Rebuilt on open from the
    /// head records, which is where the fact is durable.
    committed: BTreeMap<String, usize>,
}

impl<S: BlockStore, E: ExclusiveRecordMedium> HandoffImportStore<S, E> {
    /// Opens a store over its two media, reading back what they already hold.
    ///
    /// A restart calls this on the same directory: nothing is carried over in memory. The requests
    /// and the proofs to look for are given, because a `BlockStore` is a name-to-bytes medium with
    /// no directory listing — which is deliberate, since a store that enumerated its medium would
    /// be reading names nobody wrote down. Heads are read from the exclusive medium, where
    /// [`HandoffImportStore::install`] puts them.
    pub fn open(
        medium: S,
        head_medium: E,
        operations: OperationStore,
        known_requests: &[RequestId],
        known_proofs: &[HandoffDurabilityProofId],
    ) -> HandoffResult<Self> {
        let mut heads = BTreeMap::new();
        let mut committed: BTreeMap<String, usize> = BTreeMap::new();
        for request in known_requests {
            if let Some(bytes) = head_medium.read_record(&imported_head_name(*request))? {
                let record = decode_imported_head_record(&bytes)?;
                // The committed reference counts are facts about the head, so they come back with
                // it. A store that rebuilt an empty accounting here would answer "nothing holds
                // this payload" for every blob a live owner stands on.
                for payload in &record.committed_payloads {
                    let holders = committed.entry(payload_name(payload)).or_insert(0);
                    *holders = holders.saturating_add(1);
                }
                heads.insert(request.get(), record);
            }
        }
        let mut proofs = BTreeMap::new();
        let mut proof_payloads = BTreeMap::new();
        for proof in known_proofs {
            if let Some(bytes) = medium.read(&proof_name(*proof))? {
                let record = decode_proof_record(&bytes)?;
                proof_payloads.insert(proof.get(), record.payload_set);
                proofs.insert(proof.get(), record.proof);
            }
        }
        Ok(Self {
            medium,
            head_medium,
            operations,
            heads,
            proofs,
            proof_payloads,
            provisional: BTreeMap::new(),
            committed,
        })
    }

    #[must_use]
    pub const fn medium(&self) -> &S {
        &self.medium
    }

    /// The medium imported heads install on. Tests use it to count installs the way
    /// [`HandoffImportStore::medium`] counts payload writes.
    #[must_use]
    pub const fn head_medium(&self) -> &E {
        &self.head_medium
    }

    /// The operation ledger. A retry reads the intent it wrote rather than rebuilding a key.
    #[must_use]
    pub const fn operations(&self) -> &OperationStore {
        &self.operations
    }

    /// The head installed for one request, or nothing.
    #[must_use]
    pub fn imported_head(&self, request: RequestId) -> Option<&ImportedStepHead> {
        self.heads.get(&request.get()).map(|record| &record.head)
    }

    /// The head installed for one request, or a refusal naming what is missing.
    ///
    /// The shape a retry wants: chapter 29 says a retry after a failed publication reads what is
    /// durable rather than rebuilding it, and "there is no head" is a refusal with a name rather
    /// than an `Option` a caller may quietly treat as "not yet".
    pub fn require_imported_head(
        &self,
        request: RequestId,
        import: HandoffImportCommitId,
    ) -> HandoffResult<&ImportedStepHead> {
        self.imported_head(request).ok_or_else(|| {
            HandoffError::new(HandoffErrorKind::ImportNotInstalled {
                import: import.get(),
            })
        })
    }

    /// Whether an import is an orphan: staged, or authorised, and never published.
    ///
    /// Read off the medium. A marker that only this process remembered answered `false` for every
    /// import after a restart, which is the one moment the question is asked.
    pub fn is_orphan(&self, import: HandoffImportCommitId) -> HandoffResult<bool> {
        Ok(self.medium.read(&orphan_marker_name(import))?.is_some())
    }

    /// Refuses an import that is an orphan.
    pub fn check_not_orphan(&self, import: HandoffImportCommitId) -> HandoffResult<()> {
        if self.is_orphan(import)? {
            return Err(HandoffError::new(HandoffErrorKind::ImportIsOrphan {
                import: import.get(),
            }));
        }
        Ok(())
    }

    /// Marks an import an orphan, durably.
    ///
    /// A failed compare-and-swap, a timeout before publication and a lost reservation all land
    /// here. It does **not** touch the operation ledger: chapter 29 says a failed publication does
    /// not un-consume the `StateImport`, and a retry reads the intent.
    pub fn mark_orphan(&mut self, import: HandoffImportCommitId) -> HandoffResult<()> {
        self.medium
            .write(&orphan_marker_name(import), &import.get().to_be_bytes())?;
        self.medium.barrier()?;
        Ok(())
    }

    /// The four values chapter 29 puts in a `HandoffImportCommit`, recovered from the medium.
    ///
    /// The commit record is not written under a name of its own — the card records that — and its
    /// contents are nevertheless durable: the import identity, the body hash and the proof identity
    /// are in the head record the commit point installs, and so is the token identity, which is
    /// what a retry reads the `OperationIntent` under. This is that recovery as a function with a
    /// test rather than as a sentence.
    pub fn recover_import_commit(
        &self,
        request: RequestId,
    ) -> HandoffResult<RecoveredImportCommit> {
        let record = self.heads.get(&request.get()).ok_or_else(|| {
            HandoffError::new(HandoffErrorKind::RecordNotFound {
                name: imported_head_name(request),
            })
        })?;
        Ok(RecoveredImportCommit {
            import: record.head.import_commit(),
            body_hash: record.head.body_hash().clone(),
            durability_proof: record.head.durability_proof(),
            admission: record.admission,
        })
    }

    /// Reads one import body back off the medium and refuses bytes that are not its own.
    ///
    /// The blob under a content address must hash to that address. Nothing read this back before,
    /// so nothing checked it, and what the medium held under the body's name was a different
    /// object's encoding.
    pub fn read_body(&self, body_hash: &ContentHash) -> HandoffResult<HandoffImportBody> {
        let name = payload_name(body_hash);
        let bytes = self.medium.read(&name)?.ok_or_else(|| {
            HandoffError::new(HandoffErrorKind::RecordNotFound { name: name.clone() })
        })?;
        let body = decode_body(&bytes)?;
        if &body.body_hash()? != body_hash {
            return Err(HandoffError::new(HandoffErrorKind::RecordCorrupt { name }));
        }
        Ok(body)
    }

    /// How many installs hold one payload.
    #[must_use]
    pub fn committed_references(&self, hash: &ContentHash) -> usize {
        self.committed
            .get(&payload_name(hash))
            .copied()
            .unwrap_or(0)
    }

    /// Whether one payload is covered by a proof this store holds.
    #[must_use]
    pub fn covered_by_proof(&self, hash: &ContentHash) -> bool {
        self.proof_payloads
            .values()
            .any(|set| set.iter().any(|member| member == hash))
    }

    /// Steps 1 to 5: everything durable that must exist before the token is spent.
    ///
    /// Every transferred member of the head is taken from the **verified** handoff and then
    /// compared against the body. Four of the eight clauses used to compare the body with members
    /// copied out of that same body one line earlier — a comparison whose answer was fixed before
    /// it was asked. The addresses the body carries for the source head, the pending outbox and the
    /// claims, and the epoch it names, are now each checked against what verification established.
    ///
    /// The order of the writes is chapter 29's fault-point order: the body and the payload blobs,
    /// a barrier, the reachability of the whole attested set, the provisional references, the
    /// proof, a barrier.
    pub fn stage(
        &mut self,
        import: HandoffImportCommitId,
        verified: &VerifiedHandoff,
        body: &HandoffImportBody,
        proof: &HandoffDurabilityProof,
        payloads: &[(ContentHash, Vec<u8>)],
    ) -> HandoffResult<StagedImport> {
        proof.check_attests(body, verified.pending_outbox())?;
        body.check_acyclic_against(proof)?;
        let body_hash = body.body_hash()?;

        // The body's own identity fields, against what verification established. None of these had
        // a production reader before; each is written into the durable head or the intent.
        if body.handoff_epoch() != verified.handoff_epoch() {
            return Err(HandoffError::new(HandoffErrorKind::HandoffEpochMismatch {
                body: body.handoff_epoch().get(),
                verified: verified.handoff_epoch().get(),
            }));
        }
        if body.request() != verified.request() {
            return Err(HandoffError::new(
                HandoffErrorKind::SourceHeadForAnotherRequest,
            ));
        }
        let claims_address = verified.claims().address()?;
        if body.security_claims() != &claims_address {
            return Err(HandoffError::new(HandoffErrorKind::ImmutableClaimsMismatch));
        }

        let head = ImportedStepHead::new(
            import,
            verified.source_head().address()?,
            verified.source_head().anchor().clone(),
            verified.safe_point().clone(),
            verified.imported_resume_descriptor().clone(),
            verified.state_versions().clone(),
            verified.activations().clone(),
            verified.pending_outbox().address()?,
            proof.body_hash().clone(),
            proof.id(),
        );
        let local_safe_point_hash = crate::body::safe_point_hash(verified.safe_point())?;
        head.check_matches_body(body, proof, &local_safe_point_hash)?;
        if &body_hash != head.body_hash() {
            return Err(HandoffError::new(
                HandoffErrorKind::ImportedHeadDiffersFromBody {
                    field: crate::error::ImportedHeadField::BodyHash,
                },
            ));
        }

        // Step 1 and 2: the body's own bytes under the body's own address, then the payloads.
        let mut written = vec![body_hash.clone()];
        self.medium
            .write(&payload_name(&body_hash), &encode_body(body))?;
        for (hash, bytes) in payloads {
            self.medium.write(&payload_name(hash), bytes)?;
            written.push(hash.clone());
        }
        // Step 3.
        self.medium.barrier()?;

        // The payload set the proof attests must actually be readable. A proof over bytes that are
        // not there is the thing chapter 29 calls invalid.
        let set = body.transitive_payload_set(verified.pending_outbox())?;
        let names: BTreeSet<String> = written.iter().map(payload_name).collect();
        for hash in &set {
            let name = payload_name(hash);
            if self.medium.read(&name)?.is_none() && !names.contains(&name) {
                return Err(HandoffError::new(HandoffErrorKind::PayloadNotDurable {
                    name,
                }));
            }
        }

        // Step 4: the provisional references, then the proof with the exact set it attests.
        self.provisional.insert(import.get(), written.clone());
        self.mark_orphan(import)?;
        self.medium.write(
            &proof_name(proof.id()),
            &encode_proof_record(&DurabilityProofRecord {
                proof: proof.clone(),
                payload_set: set.clone(),
            }),
        )?;
        // Step 5.
        self.medium.barrier()?;

        self.proofs.insert(proof.id().get(), proof.clone());
        self.proof_payloads.insert(proof.id().get(), set.clone());
        Ok(StagedImport {
            import,
            request: verified.request(),
            head,
            proof: proof.id(),
            payloads: set,
            written,
            claims: claims_address.hash().clone(),
        })
    }

    /// Steps 6 to 9: consume the token, publish the head, promote the references.
    ///
    /// The token arrives by value and is spent inside `tenta-security`'s own transaction, which
    /// takes the live check there — the policy version, the revocation epoch and both expiries are
    /// read at that moment rather than remembered. Publishing the head afterwards is the commit
    /// point; an interruption between the two leaves a consumed token and no head, which is exactly
    /// the orphan the protocol expects and recovers from.
    ///
    /// The epoch machine is asked first. Chapter 29 orders `DeltaClosed → Verified → Imported`, and
    /// a store that never consulted the machine left that ordering as a convention a caller could
    /// simply not follow; the phase the machine reports is now a precondition of the transaction.
    pub fn install(
        &mut self,
        staged: StagedImport,
        commit: HandoffImportCommit,
        machine: &HandoffEpochMachine,
        authority: &AuthorizationStateMachine,
        clock: &dyn SecureClock,
    ) -> HandoffResult<ImportReceipt> {
        machine.check_phase(staged.request, HandoffPhase::Verified)?;
        let (commit_id, body_address, authorization, commit_proof) = commit.into_parts();
        // The commit names the three values the token's payload binds. A commit for another import,
        // another body or another proof is refused before the token is even looked at.
        if commit_id != staged.import {
            return Err(HandoffError::new(
                HandoffErrorKind::ImportCommitIdentityMismatch {
                    expected: staged.import.get(),
                    found: commit_id.get(),
                },
            ));
        }
        if commit_proof != staged.proof {
            return Err(HandoffError::new(
                HandoffErrorKind::ImportCommitIdentityMismatch {
                    expected: staged.proof.get(),
                    found: commit_proof.get(),
                },
            ));
        }
        if body_address.hash() != staged.head.body_hash() {
            return Err(HandoffError::new(
                HandoffErrorKind::ImportedHeadDiffersFromBody {
                    field: crate::error::ImportedHeadField::BodyHash,
                },
            ));
        }
        if authorization.operation() != AuthorizedOperationKind::StateImport {
            return Err(HandoffError::new(
                HandoffErrorKind::SingleAdmissionForBothOperations,
            ));
        }
        // A fast path, not the authority: this map is one process's memory, so a second process
        // importing the same request into the same directory walks straight past it. The medium
        // refuses at the commit point below, where the answer is exclusive across processes.
        if self.heads.contains_key(&staged.request.get()) {
            return Err(HandoffError::new(
                HandoffErrorKind::ImportAlreadyInstalled {
                    import: staged.import.get(),
                },
            ));
        }
        let admission = authorization.id().get();
        let expected =
            StateImportPayload::new(staged.import, staged.head.body_hash().clone(), staged.proof)
                .canonical_hash()?;
        if authorization.payload_hash() != &expected {
            return Err(HandoffError::new(
                HandoffErrorKind::AuthorizationPayloadMismatch { admission },
            ));
        }
        let authority_domain_id = authorization.authority_domain_id().clone();
        let intent = OperationIntent::new(
            authority_domain_id.clone(),
            AuthorizedOperationKind::StateImport,
            authorization.subject(),
            authorization.attempt(),
            authorization.idempotency_key().clone(),
            expected,
            Some(staged.claims.clone()),
            None,
        );
        // Step 6. From here the token is spent whatever happens next.
        self.operations
            .consume(authorization, intent, authority, clock)?;
        // Steps 7 and 8, the commit point: the head installs exclusively and durably in one
        // primitive, carrying the accounting a reopened store needs. `install_exclusive` answers
        // `Installed` only after the bytes are whole and durable on the medium, so the barrier the
        // sequence names is inside it rather than a separate call — and a second process that got
        // here first is refused with what it left under the name, read back rather than guessed at.
        let record = ImportedHeadRecord {
            head: staged.head,
            admission,
            committed_payloads: staged.written,
        };
        let bytes = encode_imported_head_record(&record);
        match self
            .head_medium
            .install_exclusive(&imported_head_name(staged.request), &bytes)?
        {
            ExclusiveInstall::Installed => {}
            ExclusiveInstall::AlreadyHeld(held) => {
                let existing = decode_imported_head_record(&held)?;
                return Err(HandoffError::new(
                    HandoffErrorKind::ImportAlreadyInstalled {
                        import: existing.head.import_commit().get(),
                    },
                ));
            }
        }
        // Step 9.
        let mut promoted: usize = 0;
        self.provisional.remove(&staged.import.get());
        for payload in &record.committed_payloads {
            let holders = self.committed.entry(payload_name(payload)).or_insert(0);
            *holders = holders.saturating_add(1);
            promoted = promoted.saturating_add(1);
        }
        self.medium.remove(&orphan_marker_name(staged.import))?;
        self.heads.insert(staged.request.get(), record);
        Ok(ImportReceipt {
            import: staged.import,
            request: staged.request,
            authority_domain_id,
            admission,
            promoted,
        })
    }

    /// Whether one proof's payload set holds one payload.
    #[must_use]
    pub fn proof_covers(&self, proof: HandoffDurabilityProofId, hash: &ContentHash) -> bool {
        match self.proof_payloads.get(&proof.get()) {
            Some(set) => set.iter().any(|member| member == hash),
            None => false,
        }
    }

    /// Whether the medium still holds one payload.
    pub fn payload_exists(&self, hash: &ContentHash) -> HandoffResult<bool> {
        Ok(self.medium.read(&payload_name(hash))?.is_some())
    }

    /// Removes one payload from the medium and forgets its reference count.
    ///
    /// Raw: it applies no policy. [`crate::gc::release`] is the policy, and it is the only caller
    /// in this crate — a collector that could reach the medium without going through the checks
    /// would be a collector that could free a payload an active proof attests.
    pub fn remove_payload(&mut self, hash: &ContentHash) -> HandoffResult<()> {
        let name = payload_name(hash);
        self.medium.remove(&name)?;
        self.committed.remove(&name);
        Ok(())
    }

    /// Whether a token identity was consumed here. A failed publication does not change this.
    #[must_use]
    pub fn was_consumed(&self, identity: &AdmissionIdentity) -> bool {
        self.operations.was_consumed(identity)
    }

    /// What the store is, for the evidence artifact.
    #[must_use]
    pub fn description(&self) -> String {
        format!(
            "handoff import store on {} with heads on {}",
            self.medium.description(),
            self.head_medium.description()
        )
    }
}
