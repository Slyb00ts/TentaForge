// =============================================================================
// File: consumption.rs
// Description: The one place this crate spends an admission token, and the record it leaves.
// Example: let spent = consumption.consume(admission)?;
// =============================================================================

//! `CLAUDE.md` says it in one sentence: *"`AdmissionBinding` is a linear, one-time token
//! consumed atomically with `OperationIntent` in the authoritative operation store"*. Until 2026-08-25 this
//! crate did the first half and skipped the second. It minted real tokens, checked them, moved them
//! into a commit and dropped them; the one-shot rule was kept beside them in
//! `SubmissionJournal`'s own `BTreeMap`, in memory, while
//! [`tenta_security::OperationStore`] — the authoritative store, with the durable journal and the
//! live check inside one transaction — was never called. Measured on a complete run before the fix:
//! twelve of twelve tokens in [`tenta_security::AbandonedAdmissions`], every one issued and never
//! spent.
//!
//! ## What replaced it
//!
//! [`AdmissionConsumption`] is the only thing in this crate that takes an `AdmissionBinding` by
//! value, and everything that mints one hands it here. It owns the `OperationStore` of every
//! authoritative store this crate's operations map to, routes each token to the one its own
//! operation names — `AuthorizedOperationKind::authoritative_store`, not a second table here — and
//! refuses a kind it does not own rather than spending it in the wrong ledger.
//!
//! What comes back is a [`ConsumedAdmission`]: the identity of a token that has already been spent.
//! It is what the commit records, what the submission journal records, and it is the only form in
//! which an authorisation survives the transaction that consumed it. The token itself is gone —
//! `OperationStore::consume` took it by value, settled it and dropped it.
//!
//! ## Where the durability of a consumption comes from
//!
//! `AuthoritativeStore::StepCommitStore::requires_durable_consumption()` is `true`, so
//! [`AdmissionConsumption::over`] cannot be built without a [`ConsumptionJournal`]. The journal is
//! the step commit store's, because the step commit store **is** the authoritative store for
//! `StepCommit`, `OutboxDispatch`, `StateImport`, `Recovery`, `DurabilityTransition` and
//! `NumericalRepresentationTransition` — see [`crate::store::StepCommitStore::consumption_journal`]
//! for which store offers what, and why a store that offers nothing refuses to open a flow at all.
//!
//! The preparation registry's two operations — `PrepareRebind` and `PublishRebind` — are
//! `requires_durable_consumption() == false` in `tenta-security`'s own table, for a reason it
//! states: a prepared rebind candidate a crash orphans is aborted and collected, never resumed. So
//! that store is built with no journal here, and that is the contract's answer rather than this
//! crate's shortcut.

use crate::error::{StepCommitRefusal, StepCommitResult};
use std::sync::Arc;
use tenta_core_types::{AuthorityDomainId, ContentHash, SecureClock, SecureTimestamp};
use tenta_security::{
    AdmissionBinding, AdmissionIdentity, AuthoritativeStore, AuthorizationLogIndex,
    AuthorizationStateMachine, AuthorizedOperationKind, ConsumptionJournal, ConsumptionRecord,
    OperationIntent, OperationStore, SecurityResult,
};

/// The identity of an admission token that was spent, as a record can hold it.
///
/// Six fields, and they are exactly the complete identity a commit's checksum covers: the
/// authority domain, token number, operation, body, expiry and authorization log position.
/// [`crate::commit::write_admission`]'s own note has always said the commit records *which*
/// authorisation it was made under rather than the token — this is that, as a type.
///
/// Not a permission. There is no path from a `ConsumedAdmission` to an operation, which is why
/// carrying one around does not weaken the rule that a permission is moved: the permission was
/// already moved, into [`AdmissionConsumption::consume`], and this is what it left behind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConsumedAdmission {
    authority_domain_id: AuthorityDomainId,
    work: u64,
    operation: AuthorizedOperationKind,
    payload_hash: ContentHash,
    expires_at: SecureTimestamp,
    authorization_log_index: AuthorizationLogIndex,
}

impl ConsumedAdmission {
    /// Reads the identity of a token.
    ///
    /// Public because a caller outside this crate that holds a real `AdmissionBinding` — the
    /// scheduler's commit fixtures do — has to be able to name it. It reads the complete identity and
    /// consumes nothing: the consumption is [`AdmissionConsumption::consume`]'s, and inside this
    /// crate that is the only call site.
    #[must_use]
    pub fn of(admission: &AdmissionBinding) -> Self {
        Self {
            authority_domain_id: admission.authority_domain_id().clone(),
            work: admission.id().get(),
            operation: admission.operation(),
            payload_hash: admission.payload_hash().clone(),
            expires_at: admission.expires_at(),
            authorization_log_index: admission.linearization_index(),
        }
    }

    /// Rebuilds the identity of a token that was spent, from a durable record.
    ///
    /// Crate-private and named for where it is used: this is not a second door onto
    /// [`Self::of`], which reads a live token. A journal record holds the complete identity, and a
    /// replay that could not rebuild it would have to drop the fact that the attempt
    /// was authorised at all.
    pub(crate) const fn from_record(
        authority_domain_id: AuthorityDomainId,
        work: u64,
        operation: AuthorizedOperationKind,
        payload_hash: ContentHash,
        expires_at: SecureTimestamp,
        authorization_log_index: AuthorizationLogIndex,
    ) -> Self {
        Self {
            authority_domain_id,
            work,
            operation,
            payload_hash,
            expires_at,
            authorization_log_index,
        }
    }

    /// The work identifier the authorization machine minted.
    #[must_use]
    pub const fn work(&self) -> u64 {
        self.work
    }

    #[must_use]
    pub const fn authority_domain_id(&self) -> &AuthorityDomainId {
        &self.authority_domain_id
    }

    #[must_use]
    pub const fn authorization_log_index(&self) -> AuthorizationLogIndex {
        self.authorization_log_index
    }

    #[must_use]
    pub fn identity(&self) -> AdmissionIdentity {
        AdmissionIdentity::new(self.authority_domain_id.clone(), self.work)
    }

    #[must_use]
    pub const fn operation(&self) -> AuthorizedOperationKind {
        self.operation
    }

    /// The canonical hash of the body the token was granted for.
    #[must_use]
    pub const fn payload_hash(&self) -> &ContentHash {
        &self.payload_hash
    }

    #[must_use]
    pub const fn expires_at(&self) -> SecureTimestamp {
        self.expires_at
    }
}

/// The authoritative operation stores of one request flow, and the only place a token is spent.
///
/// One per flow rather than one per process, for the same reason the flow holds one authorization
/// machine handle: what has to be single is the ledger a token is spent in, and a request's tokens
/// are spent against the request's own step commit store.
#[derive(Debug)]
pub struct AdmissionConsumption {
    /// The one machine of this request's `SecurityContextId`. Handed to every `consume` so the
    /// live check is taken **inside** the consuming transaction rather than by this crate before
    /// it — which is the grandfathering chapter 33 forbids.
    ///
    /// The clock is **not** held here and arrives with every `consume`. A copy taken at
    /// construction would be a second reading of secure time that stops moving when the flow's
    /// does not — `RequestFlow::observe` advances one clock, and a token checked against a stale
    /// copy of it is a grant that outlives its own expiry.
    authority: Arc<AuthorizationStateMachine>,
    /// `StepCommit`, `OutboxDispatch`, `Recovery`, `StateImport`, `DurabilityTransition` and
    /// `NumericalRepresentationTransition`. Journaled, because the store kind says so.
    commits: OperationStore,
    /// `PrepareRebind` and `PublishRebind`. No journal, because the store kind says so.
    preparations: OperationStore,
}

impl AdmissionConsumption {
    /// Builds the stores of one flow over the journal its step commit store offered.
    ///
    /// The journal is required and there is no constructor without one: `OperationStore::consume`
    /// refuses a durable-kind store with no medium before it spends anything, so a flow built
    /// without one would mint tokens it could never spend — which is the defect this module exists
    /// to close, reintroduced one layer up.
    pub fn over(
        authority: Arc<AuthorizationStateMachine>,
        journal: Box<dyn ConsumptionJournal>,
    ) -> StepCommitResult<Self> {
        Ok(Self {
            authority,
            commits: OperationStore::journaled(AuthoritativeStore::StepCommitStore, journal)
                .map_err(StepCommitRefusal::Authorization)?,
            preparations: OperationStore::new(AuthoritativeStore::PreparationRegistry),
        })
    }

    /// Spends one token in the store its own operation names.
    ///
    /// The token arrives by value and does not leave: `OperationStore::consume` checks every clause
    /// of chapter 33 in one transaction — the operation against the store and against the intent,
    /// the subject, the attempt, the idempotency key, the payload hash, and the policy version,
    /// the revocation epoch and both expiries read live from the authority — writes the
    /// consumption together with the immutable `OperationIntent`, settles the token and drops it.
    ///
    /// The intent is derived from the token rather than assembled beside it. Every field it needs
    /// is on the token already, so there is no second description of the operation that could
    /// disagree with the first — and `consume` compares them anyway.
    pub fn consume(
        &mut self,
        admission: AdmissionBinding,
        clock: &dyn SecureClock,
    ) -> StepCommitResult<ConsumedAdmission> {
        let spent = ConsumedAdmission::of(&admission);
        let intent = OperationIntent::new(
            admission.authority_domain_id().clone(),
            admission.operation(),
            admission.subject(),
            admission.attempt(),
            admission.idempotency_key().clone(),
            admission.payload_hash().clone(),
            // No handoff claims: neither of the two operations that carry them
            // (`StateImport`, `HandoffPublish`) is minted by a request flow, and
            // `OperationStore::check_claims` refuses one that arrives with claims it should not
            // have.
            None,
            // No backend attribution: nothing this crate mints reaches a backend under its own
            // attempt key. A `Submit` would, and this crate does not mint one — the executor does.
            None,
        );
        let store = match admission.operation().authoritative_store() {
            AuthoritativeStore::StepCommitStore => &mut self.commits,
            AuthoritativeStore::PreparationRegistry => &mut self.preparations,
            // `AuthoritativeStore` is `non_exhaustive` and belongs to another crate, so the
            // compiler requires an arm here. It is a refusal rather than a fallback: a token spent
            // in a ledger that does not own its operation is a token recovery cannot find, and
            // "this flow has no store for that operation" is the honest answer.
            other => {
                return Err(StepCommitRefusal::ConsumptionHasNoStore {
                    operation: admission.operation(),
                    store: other.as_str(),
                });
            }
        };
        store
            .consume(admission, intent, &self.authority, clock)
            .map_err(StepCommitRefusal::Authorization)?;
        Ok(spent)
    }

    /// Whether a complete authority-qualified admission identity was spent here.
    #[must_use]
    pub fn was_consumed(&self, identity: &AdmissionIdentity) -> bool {
        self.commits.was_consumed(identity) || self.preparations.was_consumed(identity)
    }
}

/// A consumption journal that lives exactly as long as the process that wrote it.
///
/// [`ConsumptionJournal::append`]'s contract is that a record survives the loss of the process, and
/// this one does not. It exists for one store and is documented at both ends:
/// [`crate::store::InMemoryStepCommitStore`] holds only classes that do **not** survive process
/// loss — `open_request` refuses every other one, and
/// `an_in_memory_store_refuses_every_class_that_outlives_it` is that refusal as a test — so the
/// consumptions it records are exactly as durable as the commits they authorise. No more, and
/// deliberately no less.
///
/// What that does not do is make `AuthoritativeStore::requires_durable_consumption` say so.
/// That answer is a per-kind constant in `tenta-security` and cannot depend on a request's
/// `StepDurabilityClass`; the substance is carried here by the store's own class gate, and the gap
/// between the two is recorded in `TF-P02-019`'s evidence rather than hidden behind a name.
///
/// It is not a fallback: a store that has no journal is a store that refuses, and nothing installs
/// this one implicitly.
#[derive(Debug, Default)]
pub struct ProcessLocalConsumptionJournal {
    records: Vec<ConsumptionRecord>,
}

impl ProcessLocalConsumptionJournal {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The same journal in a box, which is the only shape a store takes.
    #[must_use]
    pub fn boxed() -> Box<dyn ConsumptionJournal> {
        Box::new(Self::new())
    }
}

impl ConsumptionJournal for ProcessLocalConsumptionJournal {
    fn append(&mut self, record: &ConsumptionRecord) -> SecurityResult<()> {
        self.records.push(record.clone());
        Ok(())
    }

    fn read(&self) -> SecurityResult<Vec<ConsumptionRecord>> {
        Ok(self.records.clone())
    }
}
