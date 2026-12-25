// =============================================================================
// File: store.rs
// Description: Consuming the permission and writing the intent, as one local operation.
// Example: store.consume(admission, intent)?
// =============================================================================

//! Chapter 33 is careful about exactly how much atomicity is promised, and the care is the point:
//! consuming the token and writing the immutable `OperationIntent` are atomic **locally, in the
//! store that owns the operation**, and explicitly **not** atomic with an external device or
//! network dispatch.
//!
//! So [`OperationStore::consume`] takes the token by value — it cannot be consumed twice because it
//! cannot exist twice — checks every clause in the same transaction, and writes the consumption
//! together with the intent. A token offered to the wrong store is refused rather than consumed
//! there: a token consumed in the wrong ledger is a token recovery cannot find.
//!
//! What the missing atomicity means downstream is also stated rather than papered over. The
//! physical dispatch is at-least-once. No double *logical* effect comes from four things together —
//! the attempt key, fencing epochs, deduplication of callbacks and results, and the store's own
//! compare-and-swap — and a retry rebuilds the original key by reading the intent rather than by
//! reconstructing it from what it happens to remember.

use crate::admission::{AdmissionBinding, AdmissionSubject};
use crate::authority::{AuthorizationStateMachine, LiveAuthorization};
use crate::error::{SecurityRefusal, SecurityResult};
use crate::journal::{ConsumptionJournal, ConsumptionRecord};
use crate::operation::{AuthoritativeStore, AuthorizedOperationKind};
use std::collections::BTreeMap;
use tenta_core_types::{AuthorityDomainId, ContentHash, SecureClock};
use tenta_executor::identity::{BackendIncarnationId, OperationAttemptId};
use tenta_executor::recovery::{
    BackendAttemptStatus, BackendOperationKind, OperationIdempotencyKey,
};

/// What was authorised, written down so a retry can rebuild the attempt rather than guess it.
///
/// Immutable once written. Chapter 33 calls it that and means it: a retry reads this to reconstruct
/// the exact key, so an intent that could be edited would be a key that could change under a retry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperationIntent {
    authority_domain_id: AuthorityDomainId,
    operation: AuthorizedOperationKind,
    /// Who the operation is for. Chapter 33 lists the subject among the clauses the consuming
    /// transaction checks, and an intent that did not name one would leave the store nothing to
    /// check it against.
    subject: AdmissionSubject,
    attempt: OperationAttemptId,
    idempotency_key: OperationIdempotencyKey,
    payload_hash: ContentHash,
    /// The immutable claims of a handoff, for the two operations that carry them. Immutable means
    /// across attempts: the store refuses a second operation on the same request under different
    /// claims.
    handoff_claims: Option<ContentHash>,
    /// The backend operation kind, the incarnation and the recovery domain a retry needs to rebuild
    /// the original key. Absent for operations that never reach a backend.
    backend: Option<BackendAttribution>,
}

/// What a retry needs to name the same attempt it named before.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendAttribution {
    kind: BackendOperationKind,
    incarnation: BackendIncarnationId,
    recovery_domain: u64,
}

/// The complete identity of one consumed admission.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AdmissionIdentity {
    domain: AuthorityDomainId,
    admission: u64,
}

impl AdmissionIdentity {
    /// Builds the lookup key used by authoritative stores.
    ///
    /// This is deliberately a lookup-only value; issuance remains the only source of a valid
    /// admission number. Callers reading an untrusted record must validate that number before
    /// constructing a key.
    #[must_use]
    pub const fn new(domain: AuthorityDomainId, admission: u64) -> Self {
        Self { domain, admission }
    }

    #[must_use]
    pub const fn domain(&self) -> &AuthorityDomainId {
        &self.domain
    }

    #[must_use]
    pub const fn admission(&self) -> u64 {
        self.admission
    }
}

impl BackendAttribution {
    #[must_use]
    pub const fn new(
        kind: BackendOperationKind,
        incarnation: BackendIncarnationId,
        recovery_domain: u64,
    ) -> Self {
        Self {
            kind,
            incarnation,
            recovery_domain,
        }
    }

    #[must_use]
    pub const fn kind(&self) -> BackendOperationKind {
        self.kind
    }

    #[must_use]
    pub const fn incarnation(&self) -> BackendIncarnationId {
        self.incarnation
    }

    #[must_use]
    pub const fn recovery_domain(&self) -> u64 {
        self.recovery_domain
    }
}

impl OperationIntent {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        authority_domain_id: AuthorityDomainId,
        operation: AuthorizedOperationKind,
        subject: AdmissionSubject,
        attempt: OperationAttemptId,
        idempotency_key: OperationIdempotencyKey,
        payload_hash: ContentHash,
        handoff_claims: Option<ContentHash>,
        backend: Option<BackendAttribution>,
    ) -> Self {
        Self {
            authority_domain_id,
            operation,
            subject,
            attempt,
            idempotency_key,
            payload_hash,
            handoff_claims,
            backend,
        }
    }

    #[must_use]
    pub const fn authority_domain_id(&self) -> &AuthorityDomainId {
        &self.authority_domain_id
    }

    #[must_use]
    pub const fn subject(&self) -> AdmissionSubject {
        self.subject
    }

    #[must_use]
    pub const fn handoff_claims(&self) -> Option<&ContentHash> {
        self.handoff_claims.as_ref()
    }

    #[must_use]
    pub const fn operation(&self) -> AuthorizedOperationKind {
        self.operation
    }

    #[must_use]
    pub const fn attempt(&self) -> OperationAttemptId {
        self.attempt
    }

    #[must_use]
    pub const fn idempotency_key(&self) -> &OperationIdempotencyKey {
        &self.idempotency_key
    }

    #[must_use]
    pub const fn payload_hash(&self) -> &ContentHash {
        &self.payload_hash
    }

    #[must_use]
    pub const fn backend(&self) -> Option<&BackendAttribution> {
        self.backend.as_ref()
    }
}

/// How an attempt's status resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AttemptOutcome {
    /// It happened, and the result may be published.
    Terminal,
    /// Nobody knows whether it happened. No result is published, and recovery resumes from the last
    /// commit. Unknown status, an expired unresolved lease, a resolution deadline passed and a key
    /// mismatch all arrive here.
    Ambiguous,
    /// Still in flight, within its lease and before its deadline. Not an answer: the decision waits,
    /// and when the lease or the deadline runs out it becomes [`Self::Ambiguous`] rather than
    /// becoming a guess.
    Undecided,
}

impl AttemptOutcome {
    /// Whether a result may be published. Only a terminal answer says yes.
    #[must_use]
    pub const fn publishes(self) -> bool {
        matches!(self, Self::Terminal)
    }

    /// Whether the request resumes from its last commit instead.
    #[must_use]
    pub const fn recovers_from_last_commit(self) -> bool {
        matches!(self, Self::Ambiguous)
    }
}

/// Whether the key a retry rebuilt is the key the attempt was made under.
///
/// Two named values rather than a boolean, so a call site cannot pass the answer it wanted in a
/// positional argument beside another one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AttemptKeyMatch {
    Matches,
    Differs,
}

/// How long an in-flight status may still hold the decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InFlightStanding {
    /// Within the lease and before the resolution deadline.
    Live,
    /// The lease expired without the attempt resolving.
    LeaseExpired,
    /// The resolution deadline passed.
    DeadlinePassed,
}

/// What one backend status means for publication.
///
/// The vocabulary of statuses is [`tenta_executor::recovery::BackendAttemptStatus`]'; this is the
/// authorization consequence, and the only thing that turns a status into permission to publish.
/// Everything that is not a terminal answer within a live lease is
/// [`AttemptOutcome::Ambiguous`] — chapter 33 names unknown status, an expired unresolved lease, a
/// passed resolution deadline and a key mismatch, and all four arrive here by different routes.
#[must_use]
pub fn resolve_attempt(
    status: &BackendAttemptStatus,
    key: AttemptKeyMatch,
    standing: InFlightStanding,
) -> AttemptOutcome {
    // A key mismatch first: a terminal answer about a different attempt is not this attempt's
    // answer, and publishing it would be publishing somebody else's result.
    if matches!(key, AttemptKeyMatch::Differs) {
        return AttemptOutcome::Ambiguous;
    }
    match status {
        BackendAttemptStatus::Succeeded(_) | BackendAttemptStatus::Failed(_) => {
            AttemptOutcome::Terminal
        }
        BackendAttemptStatus::Unknown | BackendAttemptStatus::Ambiguous => {
            AttemptOutcome::Ambiguous
        }
        BackendAttemptStatus::InFlight(_) => match standing {
            InFlightStanding::Live => AttemptOutcome::Undecided,
            InFlightStanding::LeaseExpired | InFlightStanding::DeadlinePassed => {
                AttemptOutcome::Ambiguous
            }
        },
        // The status enum is `non_exhaustive` and belongs to another crate. A status this build
        // does not know is not a licence to publish: it is exactly the unknown case.
        _ => AttemptOutcome::Ambiguous,
    }
}

/// The store that owns one kind of operation.
///
/// One entry point, taking the token by value. There is no `check` beside a `consume` a caller
/// could forget to call.
///
/// Durability is a [`ConsumptionJournal`] rather than a map: the atomicity chapter 33 asks for is
/// about what a **reopened** store holds, and a store that only ever lived in memory cannot answer
/// that question. [`Self::new`] builds one with no journal; [`Self::journaled`] builds one over a
/// durable medium and loads what is already there, which is also the reopen path.
///
/// Whether the medium is optional is a property of the store, not of the caller:
/// [`AuthoritativeStore::requires_durable_consumption`] says which of the five must survive a
/// restart, and [`Self::consume`] refuses for those before it spends anything. A journal-less store
/// of a durable kind is still useful — it answers `was_consumed` and `intent` for a caller that
/// only reads — it just cannot be the thing that consumes.
#[derive(Debug)]
pub struct OperationStore {
    kind: AuthoritativeStore,
    consumed: BTreeMap<AdmissionIdentity, OperationIntent>,
    /// The immutable handoff claims already recorded per request. A second handoff operation on the
    /// same request under different claims is refused rather than written.
    claims: BTreeMap<u64, ContentHash>,
    writes: usize,
    stop_after: Option<usize>,
    journal: Option<Box<dyn ConsumptionJournal>>,
}

impl OperationStore {
    /// A store with no durable medium. Every clause is still checked; nothing survives the process.
    #[must_use]
    pub fn new(kind: AuthoritativeStore) -> Self {
        Self {
            kind,
            consumed: BTreeMap::new(),
            claims: BTreeMap::new(),
            writes: 0,
            stop_after: None,
            journal: None,
        }
    }

    /// A store over a durable journal, holding whatever the journal already holds.
    ///
    /// Calling it a second time on the same medium is what a restart does: nothing is carried over
    /// in memory, and everything the store knows it read back from the journal.
    pub fn journaled(
        kind: AuthoritativeStore,
        journal: Box<dyn ConsumptionJournal>,
    ) -> SecurityResult<Self> {
        let mut store = Self {
            kind,
            consumed: BTreeMap::new(),
            claims: BTreeMap::new(),
            writes: 0,
            stop_after: None,
            journal: None,
        };
        for record in journal.read()? {
            let (admission, intent) = record.into_parts();
            if let Some(claims) = intent.handoff_claims() {
                store
                    .claims
                    .insert(intent.subject().request().get(), claims.clone());
            }
            let key = AdmissionIdentity::new(intent.authority_domain_id().clone(), admission);
            store.consumed.insert(key, intent);
        }
        store.journal = Some(journal);
        Ok(store)
    }

    /// The same store, told to stop after `count` writes.
    ///
    /// What a process that died between the check and the write looks like from the caller's side.
    /// It refuses *before* the journal append, so a reopen after an interruption sees neither the
    /// consumption nor the intent.
    #[must_use]
    pub fn interrupting_after(mut self, count: usize) -> Self {
        self.stop_after = Some(count);
        self
    }

    #[must_use]
    pub const fn kind(&self) -> AuthoritativeStore {
        self.kind
    }

    /// Consumes the token and writes the intent, in one transaction.
    ///
    /// The token arrives by value and is dropped here, so there is nothing left to present again.
    /// Everything chapter 33 lists is checked before the write, in this transaction: the operation
    /// kind against this store and against the intent, the attempt, the idempotency key, the
    /// payload hash, the subject, the immutable handoff claims — and the policy version, the
    /// revocation epoch and both expiries, which are read from the authority **here**, inside this
    /// transaction, because they are facts about now rather than fields of the token. That is why
    /// the machine and the clock are arguments: a caller that could bring its own answer to those
    /// four clauses would be a caller with a cached decision, which is the grandfathering chapter
    /// 33 forbids.
    ///
    /// The live check it took is returned as evidence — it permits nothing further; the token it
    /// was taken for has just been spent.
    pub fn consume(
        &mut self,
        mut admission: AdmissionBinding,
        intent: OperationIntent,
        authority: &AuthorizationStateMachine,
        clock: &dyn SecureClock,
    ) -> SecurityResult<LiveAuthorization> {
        let expected = admission.operation().authoritative_store();
        if expected != self.kind {
            return Err(SecurityRefusal::WrongOperationStore {
                operation: admission.operation(),
                expected: expected.as_str(),
                found: self.kind.as_str(),
            });
        }
        if intent.authority_domain_id() != admission.authority_domain_id() {
            return Err(SecurityRefusal::UnknownAdmission {
                admission: admission.id().get(),
            });
        }
        // Before anything is spent: three of the five stores must be able to answer for this
        // consumption after the process is gone, and one with no medium cannot. Refusing here
        // rather than at construction is what keeps a store that only ever *reads* — a caller
        // holding one to look an intent up — from having to invent a journal it never writes to.
        if self.kind.requires_durable_consumption() && self.journal.is_none() {
            return Err(SecurityRefusal::ConsumptionWouldNotSurvive {
                store: self.kind.as_str(),
            });
        }
        if authority.authority_domain_id()? != *admission.authority_domain_id() {
            return Err(SecurityRefusal::UnknownAdmission {
                admission: admission.id().get(),
            });
        }
        let identity = AdmissionIdentity::new(
            admission.authority_domain_id().clone(),
            admission.id().get(),
        );
        if self.consumed.contains_key(&identity) {
            return Err(SecurityRefusal::AdmissionAlreadyConsumed {
                admission: admission.id().get(),
            });
        }
        // Everything about the world now: the policy source, secure time, the context, both
        // expiries, the published epoch and version, the scopes, and that this machine issued this
        // identity at this index. Taken for this token, in this transaction, not by the caller.
        let live = authority.authorize_consumption(clock, admission.claims())?;
        if live.decision().operation != admission.operation() {
            return Err(SecurityRefusal::AdmissionForAnotherOperation {
                expected: live.decision().operation,
                found: admission.operation(),
            });
        }
        if intent.operation() != admission.operation() {
            return Err(SecurityRefusal::AdmissionForAnotherOperation {
                expected: intent.operation(),
                found: admission.operation(),
            });
        }
        if intent.subject() != admission.subject() || live.subject() != admission.subject() {
            return Err(SecurityRefusal::AdmissionSubjectMismatch {
                admission: admission.id().get(),
            });
        }
        if intent.payload_hash() != admission.payload_hash() {
            return Err(SecurityRefusal::AdmissionPayloadMismatch {
                admission: admission.id().get(),
            });
        }
        if intent.attempt() != admission.attempt() {
            return Err(SecurityRefusal::AdmissionAttemptMismatch {
                admission: admission.id().get(),
            });
        }
        if intent.idempotency_key() != admission.idempotency_key() {
            return Err(SecurityRefusal::AdmissionPayloadMismatch {
                admission: admission.id().get(),
            });
        }
        self.check_claims(&intent)?;
        // The write. Interrupted here, nothing is appended, nothing is consumed and nothing is
        // recorded — which is what makes `consume_and_intent_are_atomic` a statement about a store
        // reopened from its journal.
        self.admit_write()?;
        let domain = admission.authority_domain_id().clone();
        let record = ConsumptionRecord::new(admission.id().get(), intent);
        if let Some(journal) = self.journal.as_mut() {
            journal.append(&record)?;
        }
        let (id, intent) = record.into_parts();
        if let Some(claims) = intent.handoff_claims() {
            self.claims
                .insert(intent.subject().request().get(), claims.clone());
        }
        self.consumed
            .insert(AdmissionIdentity::new(domain, id), intent);
        // The token was spent here, so dropping it is not an abandonment, and the machine need not
        // hold its record any longer.
        admission.settle();
        authority.let_go_consumed(admission.id());
        Ok(live)
    }

    /// The immutable claims rule, as the store's own clause.
    ///
    /// A handoff names claims; everything else does not. And "immutable" is checked rather than
    /// asserted: the claims recorded for a request are the claims every later handoff operation on
    /// that request must present.
    fn check_claims(&self, intent: &OperationIntent) -> SecurityResult<()> {
        let carries = matches!(
            intent.operation(),
            AuthorizedOperationKind::StateImport | AuthorizedOperationKind::HandoffPublish
        );
        match (carries, intent.handoff_claims()) {
            (true, None) | (false, Some(_)) => Err(SecurityRefusal::HandoffClaimsMisplaced {
                operation: intent.operation(),
                present: intent.handoff_claims().is_some(),
            }),
            (false, None) => Ok(()),
            (true, Some(claims)) => match self.claims.get(&intent.subject().request().get()) {
                Some(recorded) if recorded != claims => {
                    Err(SecurityRefusal::HandoffClaimsMismatch {
                        admission: intent.attempt().get(),
                    })
                }
                _ => Ok(()),
            },
        }
    }

    /// Whether a complete authority-qualified admission identity was consumed here.
    #[must_use]
    pub fn was_consumed(&self, identity: &AdmissionIdentity) -> bool {
        self.consumed.contains_key(identity)
    }

    /// The intent one consumption wrote. What a retry reads before rebuilding its key.
    pub fn intent(&self, identity: &AdmissionIdentity) -> SecurityResult<&OperationIntent> {
        self.consumed
            .get(identity)
            .ok_or(SecurityRefusal::UnknownAdmission {
                admission: identity.admission(),
            })
    }

    /// Rebuilds the attempt key of a previous consumption.
    ///
    /// It reads the intent rather than taking the caller's word, because a retry that rebuilt the
    /// key from what it remembered would be a retry that could name a different attempt.
    pub fn rebuild_attempt(
        &self,
        identity: &AdmissionIdentity,
    ) -> SecurityResult<(OperationAttemptId, BackendAttribution)> {
        let intent = self.intent(identity)?;
        let attribution = intent
            .backend()
            .cloned()
            .ok_or(SecurityRefusal::UnknownAdmission {
                admission: identity.admission(),
            })?;
        Ok((intent.attempt(), attribution))
    }

    /// How many writes have been applied.
    #[must_use]
    pub const fn writes(&self) -> usize {
        self.writes
    }

    fn admit_write(&mut self) -> SecurityResult<()> {
        if let Some(limit) = self.stop_after
            && self.writes >= limit
        {
            return Err(SecurityRefusal::StoreInterrupted { after: self.writes });
        }
        self.writes += 1;
        Ok(())
    }
}
