// =============================================================================
// File: authority.rs
// Description: One linearizable order per context, in which admission and revocation are the same
//              kind of event.
// Example: let token = authority.admit(&clock, request)?;
// =============================================================================

//! Chapter 33's hardest sentence: admission and revocation for one `SecurityContextId` are
//! operations of the **same** linearizable state machine. Not two machines that coordinate — one,
//! with one order.
//!
//! That is what makes the two race outcomes decidable instead of arguable:
//!
//! - an admission that took an index **before** the revocation's is in-flight work. It is not
//!   cancelled retroactively; it drains, and it is re-checked before the commit and before the
//!   emission.
//! - an attempt that linearises **after** the revocation's index sees the new epoch and is refused.
//!
//! Both are one comparison of two indices from one counter, taken under one lock — which is why
//! `admission_and_revocation_linearize_per_context` can run them concurrently and assert that every
//! attempt's outcome matches its position.
//!
//! ## Live, not snapshot
//!
//! Every issue reads the *published* policy version and epoch inside the same critical section that
//! writes the token. A caller's cached view cannot reach this function's decision, and there is no
//! entry point that takes a policy version as an argument — which is
//! `stale_policy_cache_cannot_mint_admission` written as an absence.

use crate::admission::{
    AbandonedAdmissions, AdmissionBinding, AdmissionClaims, AdmissionSubject,
    AuthorizationLogIndex, WorkAdmissionId,
};
use crate::audit::{AuditAction, AuditRecord, AuditSink, Decision, ResourceDecision};
use crate::context::{PolicyVersion, ResourceClass, SecurityContext, SubjectId};
use crate::error::{SecurityRefusal, SecurityResult};
use crate::journal::{AuthorityLedger, AuthorityLedgerHeader, AuthorityRecord, PublishedAuthority};
use crate::operation::AuthorizedOperationKind;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;
use std::sync::{Arc, Mutex, MutexGuard};
use tenta_core_types::{
    AuthorityDomainId, ContentHash, RevocationEpoch, SchemaId, SecureClock, SecureTimestamp,
    SecurityContextId, TenantId,
};
use tenta_executor::identity::OperationAttemptId;
use tenta_executor::recovery::OperationIdempotencyKey;

/// What an admission is being asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmissionRequest {
    pub context: SecurityContextId,
    pub operation: AuthorizedOperationKind,
    pub subject: AdmissionSubject,
    pub attempt: OperationAttemptId,
    pub idempotency_key: OperationIdempotencyKey,
    pub payload_hash: ContentHash,
    /// When this token should stop being good. Clamped to the credential's expiry: a token cannot
    /// outlive the credential it was issued under.
    pub expires_at: SecureTimestamp,
}

/// The published policy, as the machine holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ContextRecord {
    context: SecurityContext,
    /// The epoch published for this context. Starts at the context's own and only moves forward.
    published_epoch: RevocationEpoch,
    /// The published policy version. Also only moves forward.
    published_policy: PolicyVersion,
}

/// One admission, as the machine wrote it down at its linearization point.
///
/// Chapter 33 calls the linearization point of an admission an **atomic write**. A machine that
/// handed out a token and kept nothing could not say afterwards which tokens it issued, so a
/// replica of a spent token — or one carrying an index the counter never produced — would be
/// indistinguishable from the real thing to everything except the store that already consumed it.
///
/// The record goes once a store has consumed the token. The machine then answers for that identity
/// as for one it never issued, so a replica of a spent token is refused by every store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IssuedAdmission {
    authority_domain_id: AuthorityDomainId,
    id: WorkAdmissionId,
    index: AuthorizationLogIndex,
    attempt: OperationAttemptId,
    idempotency_key: OperationIdempotencyKey,
    operation: AuthorizedOperationKind,
    subject: AdmissionSubject,
    payload_hash: ContentHash,
    policy_version: PolicyVersion,
    revocation_epoch: RevocationEpoch,
    expires_at: SecureTimestamp,
}

impl IssuedAdmission {
    /// One issuance as a durable ledger read it back.
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn rebuilt(
        authority_domain_id: AuthorityDomainId,
        id: WorkAdmissionId,
        index: AuthorizationLogIndex,
        attempt: OperationAttemptId,
        idempotency_key: OperationIdempotencyKey,
        operation: AuthorizedOperationKind,
        subject: AdmissionSubject,
        payload_hash: ContentHash,
        policy_version: PolicyVersion,
        revocation_epoch: RevocationEpoch,
        expires_at: SecureTimestamp,
    ) -> Self {
        Self {
            authority_domain_id,
            id,
            index,
            attempt,
            idempotency_key,
            operation,
            subject,
            payload_hash,
            policy_version,
            revocation_epoch,
            expires_at,
        }
    }

    #[must_use]
    pub const fn authority_domain_id(&self) -> &AuthorityDomainId {
        &self.authority_domain_id
    }

    #[must_use]
    pub const fn id(&self) -> WorkAdmissionId {
        self.id
    }

    #[must_use]
    pub const fn index(&self) -> AuthorizationLogIndex {
        self.index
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
    pub const fn operation(&self) -> AuthorizedOperationKind {
        self.operation
    }

    #[must_use]
    pub const fn subject(&self) -> AdmissionSubject {
        self.subject
    }

    #[must_use]
    pub const fn payload_hash(&self) -> &ContentHash {
        &self.payload_hash
    }

    #[must_use]
    pub const fn policy_version(&self) -> PolicyVersion {
        self.policy_version
    }

    #[must_use]
    pub const fn revocation_epoch(&self) -> RevocationEpoch {
        self.revocation_epoch
    }

    #[must_use]
    pub const fn expires_at(&self) -> SecureTimestamp {
        self.expires_at
    }
}

/// One attempt to be admitted, and where it landed in the one order.
///
/// The index is there whether the attempt succeeded or was refused, because "before the
/// revocation" and "after the revocation" have to be answerable for a refusal too. An attempt with
/// no position would be half of the ordering rule left unproven.
#[derive(Debug)]
pub struct AdmittedAttempt {
    index: AuthorizationLogIndex,
    outcome: SecurityResult<AdmissionBinding>,
}

impl AdmittedAttempt {
    /// Where this attempt linearised.
    #[must_use]
    pub const fn index(&self) -> AuthorizationLogIndex {
        self.index
    }

    /// The token, or the refusal.
    pub fn into_outcome(self) -> SecurityResult<AdmissionBinding> {
        self.outcome
    }
}

/// A live check taken for one specific token, at one specific moment.
///
/// This is what makes the consumption transaction a *live* one. Chapter 33 requires the store to
/// check, in the same transaction that spends the token, the operation kind, the attempt, the
/// idempotency key, the payload hash, the subject, the immutable handoff claims, the policy
/// version, the revocation epoch and the expiry. The operation, attempt, idempotency key, payload
/// hash and subject are checked against the token and the intent by the store; the current policy,
/// epoch and time are facts about the world now, so they are read here under the authority's lock
/// and carried into the store as a witness that cannot be built any other way.
///
/// Not `Clone`: one witness authorises one consumption.
#[derive(Debug)]
pub struct LiveAuthorization {
    admission: WorkAdmissionId,
    subject: AdmissionSubject,
    tenant: TenantId,
    credential_subject: SubjectId,
    decision: Decision,
    checked_at: SecureTimestamp,
}

impl LiveAuthorization {
    /// Which token this check was taken for.
    #[must_use]
    pub const fn admission(&self) -> WorkAdmissionId {
        self.admission
    }

    /// The subject the token names, as the machine recorded it at issue.
    #[must_use]
    pub const fn subject(&self) -> AdmissionSubject {
        self.subject
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    #[must_use]
    pub const fn credential_subject(&self) -> &SubjectId {
        &self.credential_subject
    }

    /// The recomputed decision, carrying the policy version and epoch actually in force.
    #[must_use]
    pub const fn decision(&self) -> Decision {
        self.decision
    }

    /// The secure time the check was taken at.
    #[must_use]
    pub const fn checked_at(&self) -> SecureTimestamp {
        self.checked_at
    }
}

#[derive(Debug)]
struct AuthorityInner {
    authority_domain_id: AuthorityDomainId,
    installation_identity: [u8; 32],
    contexts: BTreeMap<u64, ContextRecord>,
    /// Every admission this machine issued and no store has consumed, written at the same point the
    /// index is taken.
    issued: BTreeMap<u64, IssuedAdmission>,
    /// The one counter both admissions and revocations take an index from.
    next_index: u64,
    next_admission: u64,
    /// Where each revocation landed, so an admission's position is a comparison of two numbers.
    revocations: Vec<(u64, AuthorizationLogIndex)>,
    /// Whether the authoritative policy source is reachable. False is fail-closed, not degraded.
    policy_reachable: bool,
    /// The authority this machine has published per context, whether or not that context is open.
    ///
    /// Separate from `contexts` on purpose. A context is a **credential**, and this crate does not
    /// issue credentials; a published epoch and a published policy version are minted here, by
    /// `revoke` and `publish_policy`, and there is nothing upstream to re-read them from. So the
    /// credential does not survive a restart and this does.
    published: BTreeMap<u64, PublishedAuthority>,
    /// Where the linearization point is written so that a restart can see it.
    ledger: Option<Box<dyn AuthorityLedger>>,
}

/// The authorization state machine.
#[derive(Debug)]
pub struct AuthorizationStateMachine {
    inner: Mutex<AuthorityInner>,
    /// Where a token dropped without being consumed is recorded.
    abandonment: Arc<AbandonedAdmissions>,
}

fn read_installation_identity(source: &mut impl Read) -> SecurityResult<[u8; 32]> {
    let mut identity = [0_u8; 32];
    source
        .read_exact(&mut identity)
        .map_err(|error| SecurityRefusal::JournalUnreadable {
            detail: format!("secure installation entropy unavailable: {error}"),
        })?;
    if identity.iter().all(|byte| *byte == 0) {
        return Err(SecurityRefusal::JournalUnreadable {
            detail: "secure installation entropy was zero".to_owned(),
        });
    }
    Ok(identity)
}

fn fresh_installation_identity() -> SecurityResult<[u8; 32]> {
    let mut bytes = [0_u8; 32];
    tenta_device::plugin::exchange_link::fill_random(&mut bytes).map_err(|error| {
        SecurityRefusal::JournalUnreadable {
            detail: format!("secure installation entropy unavailable: {error}"),
        }
    })?;
    read_installation_identity(&mut bytes.as_slice())
}

fn domain_for(identity: &[u8; 32]) -> SecurityResult<AuthorityDomainId> {
    let schema = SchemaId::new(
        AuthorityDomainId::SCHEMA_NAME,
        AuthorityDomainId::SCHEMA_VERSION,
    )?;
    let mut hasher = Sha256::new();
    hasher.update(schema.canonical_prefix());
    hasher.update(identity);
    AuthorityDomainId::new(ContentHash::new(schema, hasher.finalize().into())).map_err(Into::into)
}

impl AuthorizationStateMachine {
    pub fn authority_domain_id(&self) -> SecurityResult<AuthorityDomainId> {
        Ok(self.lock()?.authority_domain_id.clone())
    }

    pub fn installation_identity(&self) -> SecurityResult<[u8; 32]> {
        Ok(self.lock()?.installation_identity)
    }

    pub fn new() -> SecurityResult<Self> {
        let installation_identity = fresh_installation_identity()?;
        let authority_domain_id = domain_for(&installation_identity)?;
        Ok(Self {
            abandonment: Arc::new(AbandonedAdmissions::new()),
            inner: Mutex::new(AuthorityInner {
                authority_domain_id,
                installation_identity,
                contexts: BTreeMap::new(),
                issued: BTreeMap::new(),
                next_index: 1,
                next_admission: 1,
                revocations: Vec::new(),
                policy_reachable: true,
                published: BTreeMap::new(),
                ledger: None,
            }),
        })
    }

    /// A machine over a durable ledger, holding whatever the ledger already holds.
    ///
    /// Calling it a second time on the same medium is what a restart does.
    ///
    /// **What survives, and why it must.** The identities and indices it goes on to mint continue
    /// past every one the ledger records, because an admission identity is the key of the durable
    /// consumption ledger on the other side of the transaction and an index is a position in the
    /// one order a revocation also takes a position in. And every revocation epoch and policy
    /// version this machine published comes back, because `revoke` and `publish_policy` are where
    /// they are **minted**: a machine that forgot them would accept a context reopened at its
    /// pre-revocation epoch and hand out tokens under a credential that was revoked.
    ///
    /// **What cannot survive, said at the type.** [`SecurityContext`] is a credential, verified by
    /// an identity provider this crate is explicitly not — chapter 33 puts the context's creation
    /// *after* authentication, and the card's scope excludes issuing credentials. Its subject,
    /// scopes and expiry are therefore not written here and not read back: a restarted machine has
    /// no context open until the credential is presented to [`Self::open`] again. What [`Self::open`]
    /// then does is reconcile that credential with the authority this machine published, so the
    /// credential being re-presented cannot walk an epoch backwards.
    pub fn journaled(ledger: Box<dyn AuthorityLedger>) -> SecurityResult<Self> {
        let mut ledger = ledger;
        ledger.acquire_exclusive()?;
        let records = ledger.read()?;
        let header = match ledger.read_header()? {
            Some(header) => header,
            None if records.is_empty() => {
                let installation_identity = fresh_installation_identity()?;
                let header = AuthorityLedgerHeader::new(
                    domain_for(&installation_identity)?,
                    installation_identity,
                );
                ledger.install_header(&header)?;
                return Self::journaled_with_header(ledger, records, header);
            }
            None => {
                return Err(SecurityRefusal::JournalUnreadable {
                    detail: "authority ledger records exist without an installation header"
                        .to_owned(),
                });
            }
        };
        Self::journaled_with_header(ledger, records, header)
    }

    fn journaled_with_header(
        ledger: Box<dyn AuthorityLedger>,
        records: Vec<AuthorityRecord>,
        header: AuthorityLedgerHeader,
    ) -> SecurityResult<Self> {
        let mut issued = BTreeMap::new();
        let mut published: BTreeMap<u64, PublishedAuthority> = BTreeMap::new();
        let mut revocations = Vec::new();
        let mut next_admission = 1_u64;
        let mut next_index = 1_u64;
        for record in records {
            match record {
                AuthorityRecord::Admission(record) => {
                    if record.authority_domain_id() != header.domain_id() {
                        return Err(SecurityRefusal::JournalUnreadable {
                            detail: "authority admission domain does not match its header"
                                .to_owned(),
                        });
                    }
                    next_admission = next_admission.max(record.id().get().saturating_add(1));
                    next_index = next_index.max(record.index().get().saturating_add(1));
                    issued.insert(record.id().get(), record);
                }
                AuthorityRecord::Publication(record) => {
                    if let Some(index) = record.index() {
                        // A revocation took a position in the same order an admission takes one
                        // from. Forgetting the position would let a later admission be handed an
                        // index a revocation already holds, and "before the revocation" would stop
                        // being a comparison of two distinct numbers.
                        next_index = next_index.max(index.get().saturating_add(1));
                        revocations.push((record.context().get(), index));
                    }
                    published.insert(record.context().get(), record);
                }
            }
        }
        Ok(Self {
            abandonment: Arc::new(AbandonedAdmissions::new()),
            inner: Mutex::new(AuthorityInner {
                authority_domain_id: header.domain_id().clone(),
                installation_identity: *header.installation_identity(),
                contexts: BTreeMap::new(),
                issued,
                next_index,
                next_admission,
                revocations,
                policy_reachable: true,
                published,
                ledger: Some(ledger),
            }),
        })
    }

    /// Opens a context whose credential has already been verified.
    ///
    /// After a restart this is the only way a context comes back, and it is where the credential
    /// meets the authority this machine already published. Both are monotone, so the later of the
    /// two wins: a credential the identity provider issued after our last publication carries the
    /// machine forward, and a credential that predates a revocation this machine published does
    /// **not** carry it back — the context opens at the published epoch and every check on it
    /// refuses as [`SecurityRefusal::Revoked`], exactly as it did before the restart. Opening it at
    /// all rather than refusing is deliberate: the administrative reclaim of a dead request's
    /// resources needs the context present to be refused *by name*.
    pub fn open(&self, context: SecurityContext) -> SecurityResult<()> {
        let mut inner = self.lock()?;
        let id = context.id();
        if inner.contexts.contains_key(&id.get()) {
            return Err(SecurityRefusal::DuplicateContext { context: id });
        }
        let held = inner.published.get(&id.get()).copied();
        let published_epoch = held.map_or(context.revocation_epoch(), |record| {
            record.published_epoch().max(context.revocation_epoch())
        });
        let published_policy = held.map_or(context.policy_version(), |record| {
            record.published_policy().max(context.policy_version())
        });
        let unchanged = held.is_some_and(|record| {
            record.published_epoch() == published_epoch
                && record.published_policy() == published_policy
        });
        if !unchanged {
            inner.publish(PublishedAuthority::new(
                id,
                published_policy,
                published_epoch,
                None,
            ))?;
        }
        inner.contexts.insert(
            id.get(),
            ContextRecord {
                context,
                published_epoch,
                published_policy,
            },
        );
        Ok(())
    }

    /// Takes the authoritative policy source away. Everything refuses from here on.
    ///
    /// Not a test hook bolted on: chapter 33 requires that an unreachable source is fail-closed for
    /// new work *and* for recovery, and a rule with no way to exercise it is a rule nobody has
    /// checked.
    pub fn set_policy_reachable(&self, reachable: bool) -> SecurityResult<()> {
        self.lock()?.policy_reachable = reachable;
        Ok(())
    }

    /// Publishes the next revocation epoch for one context. The linearisation point of a revocation.
    ///
    /// Durable before it is visible: the publication is appended to the ledger and only then does
    /// the machine hold it. An append that fails revokes nothing, which keeps the medium and the
    /// memory saying the same thing — a revocation visible only in memory would be undone by the
    /// next restart.
    pub fn revoke(&self, context: SecurityContextId) -> SecurityResult<RevocationEpoch> {
        let mut inner = self.lock()?;
        let index = inner.take_index()?;
        let record = inner
            .contexts
            .get(&context.get())
            .ok_or(SecurityRefusal::UnknownContext { context })?;
        let next = record.published_epoch.successor()?;
        let policy = record.published_policy;
        inner.publish(PublishedAuthority::new(context, policy, next, Some(index)))?;
        let record = inner
            .contexts
            .get_mut(&context.get())
            .ok_or(SecurityRefusal::UnknownContext { context })?;
        record.published_epoch = next;
        inner.revocations.push((context.get(), index));
        Ok(next)
    }

    /// Publishes the next policy version for one context.
    ///
    /// Durable before it is visible, for the same reason a revocation is: a version this machine
    /// minted and did not write down would move backwards across a restart, and a context holding
    /// the older version would stop being stale — which is grandfathering by way of a crash.
    pub fn publish_policy(&self, context: SecurityContextId) -> SecurityResult<PolicyVersion> {
        let mut inner = self.lock()?;
        let record = inner
            .contexts
            .get(&context.get())
            .ok_or(SecurityRefusal::UnknownContext { context })?;
        let next = record.published_policy.successor()?;
        let epoch = record.published_epoch;
        inner.publish(PublishedAuthority::new(context, next, epoch, None))?;
        let record = inner
            .contexts
            .get_mut(&context.get())
            .ok_or(SecurityRefusal::UnknownContext { context })?;
        record.published_policy = next;
        Ok(next)
    }

    /// Re-evaluates an already open context against the policy that has since been published.
    ///
    /// Chapter 33 forbids grandfathering by saying the decision is **recomputed** — not that a
    /// publication is a silent, permanent revocation of everything already open. Publishing a
    /// version does stop every context that still holds the old one, and this is the only way back:
    /// the caller presents the same subject re-evaluated at the version now in force, and the
    /// machine installs it.
    ///
    /// Three things it deliberately will not do, and one it structurally cannot. It will not readmit a **revoked** context — a
    /// revocation is not undone by a new policy, and a subject whose credential was revoked needs a
    /// new context, not this one. It will not install a context that is not the same subject in
    /// the same tenant under the same identity, because that would be a re-admission of somebody
    /// else. And it will not install a candidate whose **scopes** or **credential expiry** differ
    /// from the ones the context was opened with.
    ///
    /// That last one is not a convenience check. Authorization here is live and this machine is not
    /// a policy source: it has no way to tell a scope set the policy computed from a scope set the
    /// caller wrote down. What a readmit recomputes is the version and the epoch in force; what it
    /// carries is the credential that was already verified. A widened scope set or a later expiry
    /// is a *new* credential, and issuing credentials is out of this crate's scope — so a
    /// difference is refused rather than installed, and a subject whose entitlements really changed
    /// gets a new context rather than this one back.
    ///
    /// The one it cannot do: install the candidate. What is written back is the credential the
    /// context already held, re-evaluated at the published version. The candidate is an argument
    /// the caller must *match*, never a value the caller supplies. Every field of it is covered by
    /// [`SecurityContext::first_difference`], which destructures the struct, so the coverage is the
    /// compiler's rather than a list — and the identity is covered by the lookup, which resolves
    /// the record by the candidate's own identity and therefore cannot resolve another one.
    pub fn readmit(&self, candidate: SecurityContext) -> SecurityResult<PolicyVersion> {
        let mut inner = self.lock()?;
        let context = candidate.id();
        let record = inner
            .contexts
            .get_mut(&context.get())
            .ok_or(SecurityRefusal::UnknownContext { context })?;
        if record.published_epoch != record.context.revocation_epoch() {
            return Err(SecurityRefusal::Revoked {
                context,
                held: record.context.revocation_epoch(),
                published: record.published_epoch,
            });
        }
        if candidate.tenant() != record.context.tenant()
            || candidate.subject() != record.context.subject()
        {
            return Err(SecurityRefusal::NotOwned {
                resource: "security context",
            });
        }
        if candidate.policy_version() != record.published_policy {
            return Err(SecurityRefusal::StalePolicy {
                context,
                held: candidate.policy_version(),
                published: record.published_policy,
            });
        }
        if candidate.revocation_epoch() != record.published_epoch {
            return Err(SecurityRefusal::Revoked {
                context,
                held: candidate.revocation_epoch(),
                published: record.published_epoch,
            });
        }
        // Everything left. Not a list of the fields somebody thought of: `first_difference`
        // destructures the whole struct, so a field added to a credential later is refused here by
        // default instead of riding in behind a comparison nobody extended.
        let published = record.published_policy;
        let expected = record.context.re_evaluated_at(published);
        if let Some(field) = expected.first_difference(&candidate) {
            return Err(SecurityRefusal::ReadmitChangesCredential { field });
        }
        // The candidate itself is never installed. It has just been shown to be the credential
        // already held at the version now published, so what goes in is that — no byte of the
        // caller's value reaches the store.
        record.context = expected;
        Ok(published)
    }

    /// The published policy version of one context.
    ///
    /// The deny path needs this. A refusal has to record the policy version that was **in force**
    /// when it was refused, and the version the context happens to carry is exactly the stale one
    /// the refusal is about.
    pub fn published_policy(&self, context: SecurityContextId) -> SecurityResult<PolicyVersion> {
        let inner = self.lock()?;
        inner
            .contexts
            .get(&context.get())
            .map(|record| record.published_policy)
            .ok_or(SecurityRefusal::UnknownContext { context })
    }

    /// Where a context's first revocation landed in the one order, if it has one.
    ///
    /// The race test needs this rather than a wall-clock ordering: "before the revocation" is a
    /// comparison against exactly this number.
    pub fn revocation_index(
        &self,
        context: SecurityContextId,
    ) -> SecurityResult<Option<AuthorizationLogIndex>> {
        let inner = self.lock()?;
        Ok(inner
            .revocations
            .iter()
            .filter(|(revoked, _)| *revoked == context.get())
            .map(|(_, index)| *index)
            .min())
    }

    /// The published epoch of one context.
    pub fn published_epoch(&self, context: SecurityContextId) -> SecurityResult<RevocationEpoch> {
        let inner = self.lock()?;
        inner
            .contexts
            .get(&context.get())
            .map(|record| record.published_epoch)
            .ok_or(SecurityRefusal::UnknownContext { context })
    }

    /// The live check, on its own, for every protected operation that is not issuing a token.
    ///
    /// Chapter 33 lists where it happens — before a device submit, before both halves of a rebind,
    /// before a step commit, before a state import, before a handoff publish, before an outbox
    /// dispatch and before recovery — and every one of those calls this.
    pub fn check(
        &self,
        clock: &dyn SecureClock,
        context: SecurityContextId,
        operation: AuthorizedOperationKind,
    ) -> SecurityResult<Decision> {
        let inner = self.lock()?;
        Self::check_locked(&inner, clock, context, operation)
    }

    /// The live check for an owned resource, with its audit projected from the same lock snapshot.
    pub fn check_resource(
        &self,
        clock: &dyn SecureClock,
        context: SecurityContextId,
        actual_tenant_owner: TenantId,
        class: ResourceClass,
        audit: &mut dyn AuditSink,
    ) -> SecurityResult<ResourceDecision> {
        let (outcome, record) = {
            let inner = self.lock()?;
            if !inner.policy_reachable {
                (Err(SecurityRefusal::NoPolicySource), None)
            } else {
                let now = clock.now();
                let context_record = inner.contexts.get(&context.get());
                match (now, context_record) {
                    (None, Some(record)) => {
                        let audit = AuditRecord::deny(
                            record.context.tenant(),
                            context,
                            record.context.subject().clone(),
                            AuditAction::Resource(class),
                            record.published_policy,
                            record.published_epoch,
                            &SecurityRefusal::NoSecureTime,
                        );
                        (Err(SecurityRefusal::NoSecureTime), Some(audit))
                    }
                    (None, None) => (Err(SecurityRefusal::NoSecureTime), None),
                    (Some(_), None) => (Err(SecurityRefusal::UnknownContext { context }), None),
                    (Some(now), Some(record)) => {
                        let tenant = record.context.tenant();
                        let subject = record.context.subject().clone();
                        let policy_version = record.published_policy;
                        let revocation_epoch = record.published_epoch;
                        let deny = |refusal: &SecurityRefusal| {
                            AuditRecord::deny(
                                tenant,
                                context,
                                subject.clone(),
                                AuditAction::Resource(class),
                                policy_version,
                                revocation_epoch,
                                refusal,
                            )
                        };
                        let refusal = Self::validate_context_locked(record, context, now)
                            .err()
                            .or_else(|| record.context.resolve(actual_tenant_owner, class).err());
                        match refusal {
                            Some(refusal) => (Err(refusal.clone()), Some(deny(&refusal))),
                            None => (
                                Ok(ResourceDecision::resolved(
                                    class,
                                    policy_version,
                                    revocation_epoch,
                                )),
                                Some(AuditRecord::allow_resource(
                                    tenant,
                                    context,
                                    subject,
                                    ResourceDecision::resolved(
                                        class,
                                        policy_version,
                                        revocation_epoch,
                                    ),
                                )),
                            ),
                        }
                    }
                }
            }
        };
        if let Some(record) = record {
            audit.write(record);
        }
        outcome
    }

    /// The live check, and then the token, under one lock.
    ///
    /// The two are one critical section because they must be: a check that released the lock before
    /// writing would be a check of a world that could already have moved.
    pub fn admit(
        &self,
        clock: &dyn SecureClock,
        request: AdmissionRequest,
    ) -> SecurityResult<AdmissionBinding> {
        self.try_admit(clock, request)?.into_outcome()
    }

    /// The same attempt, with the position it took in the one order whether it was admitted or
    /// refused.
    ///
    /// The index is taken **first**, before the check, so that every attempt has a position. That
    /// is what makes the ordering rule provable for both halves: an attempt refused because it
    /// linearised after a revocation can be shown to have linearised after it, rather than being a
    /// refusal with no place in the order at all.
    pub fn try_admit(
        &self,
        clock: &dyn SecureClock,
        request: AdmissionRequest,
    ) -> SecurityResult<AdmittedAttempt> {
        let mut inner = self.lock()?;
        let index = inner.take_index()?;
        let outcome = Self::admit_locked(&mut inner, clock, index, request, &self.abandonment);
        Ok(AdmittedAttempt { index, outcome })
    }

    fn admit_locked(
        inner: &mut AuthorityInner,
        clock: &dyn SecureClock,
        index: AuthorizationLogIndex,
        request: AdmissionRequest,
        abandonment: &Arc<AbandonedAdmissions>,
    ) -> SecurityResult<AdmissionBinding> {
        Self::check_locked(inner, clock, request.context, request.operation)?;
        let record =
            inner
                .contexts
                .get(&request.context.get())
                .ok_or(SecurityRefusal::UnknownContext {
                    context: request.context,
                })?;
        // A token never outlives the credential it was issued under.
        let credential = record.context.credential_expiry();
        if request.expires_at.is_at_or_after(credential) && request.expires_at != credential {
            return Err(SecurityRefusal::AdmissionOutlivesCredential {
                admission: request.expires_at,
                credential,
            });
        }
        let published_policy = record.published_policy;
        let published_epoch = record.published_epoch;
        let raw = inner.next_admission;
        inner.next_admission = raw.checked_add(1).ok_or(SecurityRefusal::NoPolicySource)?;
        let id = WorkAdmissionId(raw);
        // The linearization point is a write, and this is the write. Durable first: an identity the
        // medium does not hold is one a restart would hand out again, and the counter has already
        // moved past it either way, so a failed append burns the identity rather than reusing it.
        let record = IssuedAdmission {
            authority_domain_id: inner.authority_domain_id.clone(),
            id,
            index,
            attempt: request.attempt,
            idempotency_key: request.idempotency_key.clone(),
            operation: request.operation,
            subject: request.subject,
            payload_hash: request.payload_hash.clone(),
            policy_version: published_policy,
            revocation_epoch: published_epoch,
            expires_at: request.expires_at,
        };
        if let Some(ledger) = inner.ledger.as_mut() {
            ledger.append(&AuthorityRecord::Admission(record.clone()))?;
        }
        inner.issued.insert(raw, record);
        Ok(AdmissionBinding::issued(
            inner.authority_domain_id.clone(),
            id,
            index,
            request.attempt,
            request.idempotency_key,
            request.operation,
            request.subject,
            request.payload_hash,
            published_policy,
            published_epoch,
            request.expires_at,
            Some(Arc::clone(abandonment)),
        ))
    }

    /// Whether an admission linearised before every revocation of its context.
    ///
    /// This is the in-flight rule as a comparison. A token that came first is not retroactively
    /// void — it drains and is re-checked — and the re-check is what
    /// [`Self::check`] does when the caller reaches its commit.
    ///
    /// It takes the token's **identity**, not the token, for two reasons. The token is linear and
    /// every contract takes it by value, so a contract here that borrowed one would be the one
    /// exception the rule cannot afford. And the answer is read out of what the machine wrote at
    /// the linearization point rather than out of the caller's copy: an identity this machine never
    /// issued is refused instead of being measured. So is one a store has consumed, whose record is
    /// gone: it is `UnknownAdmission` here, whichever side of a revocation it stood on.
    pub fn linearized_before_revocation(&self, admission: WorkAdmissionId) -> SecurityResult<bool> {
        let inner = self.lock()?;
        let issued = inner.issued_admission(admission)?;
        let context = issued.subject.security_context().get();
        let index = issued.index;
        Ok(!inner
            .revocations
            .iter()
            .any(|(revoked, revoked_at)| *revoked == context && *revoked_at < index))
    }

    /// Drops the record of a token a store has just consumed.
    ///
    /// A server issues a token for every step and every streamed fragment, so records kept past
    /// their use grow with everything it ever answered. Only [`crate::OperationStore::consume`]
    /// calls it, once its journal and its own table hold the consumption: the store refuses the
    /// identity as consumed, and this machine refuses it as unknown wherever else it is presented.
    /// A number is never issued twice, so the identity cannot come back. A ledger keeps its record.
    ///
    /// It answers nothing: the consumption is already written, and no failure here may turn it into a
    /// refusal. Where the machine cannot be locked the consumption still stands and the record stays.
    pub(crate) fn let_go_consumed(&self, admission: WorkAdmissionId) {
        if let Ok(mut inner) = self.lock() {
            inner.issued.remove(&admission.get());
        }
    }

    /// What this machine wrote down when it issued one token. `UnknownAdmission` for an identity it
    /// never issued, and for one a store has consumed: its record is gone.
    pub fn issued(&self, admission: WorkAdmissionId) -> SecurityResult<IssuedAdmission> {
        let inner = self.lock()?;
        inner.issued_admission(admission).cloned()
    }

    /// How many tokens this machine holds a record of.
    #[cfg(test)]
    pub(crate) fn issued_admissions(&self) -> usize {
        self.lock().map_or(0, |inner| inner.issued.len())
    }

    /// The tokens this machine issued that were dropped without ever being consumed.
    #[must_use]
    pub fn abandoned_admissions(&self) -> Vec<u64> {
        self.abandonment.ids()
    }

    /// The live check taken for one token, in the form a store can consume.
    ///
    /// Everything chapter 33 requires the consuming transaction to re-read is read here, under the
    /// lock, at the moment of consumption: the policy source is reachable, secure time exists, the
    /// context is open and its credential has not expired, the published epoch and policy version
    /// have not moved past the ones the token was minted under, the subject still holds the scopes
    /// the operation needs, the token has not expired on its own, and this machine actually issued
    /// this identity at this index for this operation and this subject.
    pub fn authorize_consumption(
        &self,
        clock: &dyn SecureClock,
        claims: AdmissionClaims,
    ) -> SecurityResult<LiveAuthorization> {
        let inner = self.lock()?;
        if claims.authority_domain_id() != &inner.authority_domain_id {
            return Err(SecurityRefusal::UnknownAdmission {
                admission: claims.id().get(),
            });
        }
        let context = claims.subject().security_context();
        let issued = inner.issued_admission(claims.id())?;
        if issued.index != claims.linearization_index()
            || issued.attempt != claims.attempt()
            || &issued.idempotency_key != claims.idempotency_key()
            || issued.operation != claims.operation()
            || issued.subject != claims.subject()
            || &issued.payload_hash != claims.payload_hash()
            || issued.policy_version != claims.policy_version()
            || issued.revocation_epoch != claims.revocation_epoch()
            || issued.expires_at != claims.expires_at()
        {
            return Err(SecurityRefusal::UnknownAdmission {
                admission: claims.id().get(),
            });
        }
        let decision = Self::check_locked(&inner, clock, context, claims.operation())?;
        let Some(now) = clock.now() else {
            return Err(SecurityRefusal::NoSecureTime);
        };
        if now.is_at_or_after(claims.expires_at()) {
            return Err(SecurityRefusal::AdmissionExpired {
                admission: claims.id().get(),
                expiry: claims.expires_at(),
                now,
            });
        }
        // The token carries the version and the epoch it was minted under. They are compared
        // against what is published *now*, which is what makes a token minted before a revocation
        // unusable after one.
        if claims.revocation_epoch() != decision.revocation_epoch {
            return Err(SecurityRefusal::Revoked {
                context,
                held: claims.revocation_epoch(),
                published: decision.revocation_epoch,
            });
        }
        if claims.policy_version() != decision.policy_version {
            return Err(SecurityRefusal::StalePolicy {
                context,
                held: claims.policy_version(),
                published: decision.policy_version,
            });
        }
        let record = inner
            .contexts
            .get(&context.get())
            .ok_or(SecurityRefusal::UnknownContext { context })?;
        Ok(LiveAuthorization {
            admission: claims.id(),
            subject: claims.subject(),
            tenant: record.context.tenant(),
            credential_subject: record.context.subject().clone(),
            decision,
            checked_at: now,
        })
    }

    /// The audit record of one allowed decision, built from what is published rather than from what
    /// the caller remembers.
    pub fn audit_allow(
        &self,
        context: SecurityContextId,
        decision: Decision,
    ) -> SecurityResult<AuditRecord> {
        let inner = self.lock()?;
        let record = inner
            .contexts
            .get(&context.get())
            .ok_or(SecurityRefusal::UnknownContext { context })?;
        Ok(AuditRecord::allow(
            record.context.tenant(),
            context,
            record.context.subject().clone(),
            decision,
        ))
    }

    /// The audit record of one refusal.
    ///
    /// Chapter 33 wants the policy version and epoch **in force** in the audit, for a deny exactly
    /// as for an allow. A refusal carries no decision, so the values are read here under the lock
    /// instead of being invented by the caller or copied off the context that is stale.
    pub fn audit_denial(
        &self,
        context: SecurityContextId,
        operation: AuthorizedOperationKind,
        refusal: &SecurityRefusal,
    ) -> SecurityResult<AuditRecord> {
        let inner = self.lock()?;
        let record = inner
            .contexts
            .get(&context.get())
            .ok_or(SecurityRefusal::UnknownContext { context })?;
        Ok(AuditRecord::deny(
            record.context.tenant(),
            context,
            record.context.subject().clone(),
            AuditAction::Operation(operation),
            record.published_policy,
            record.published_epoch,
            refusal,
        ))
    }

    /// Records a decision. The audit is the caller's sink so this crate does not own a log.
    pub fn record(&self, sink: &mut dyn AuditSink, record: AuditRecord) {
        sink.write(record);
    }

    fn check_locked(
        inner: &AuthorityInner,
        clock: &dyn SecureClock,
        context: SecurityContextId,
        operation: AuthorizedOperationKind,
    ) -> SecurityResult<Decision> {
        let (record, _) = Self::live_context_locked(inner, clock, context)?;
        record.context.admits(operation)?;
        Ok(Decision {
            operation,
            policy_version: record.published_policy,
            revocation_epoch: record.published_epoch,
            allowed: true,
        })
    }

    fn live_context_locked<'a>(
        inner: &'a AuthorityInner,
        clock: &dyn SecureClock,
        context: SecurityContextId,
    ) -> SecurityResult<(&'a ContextRecord, SecureTimestamp)> {
        if !inner.policy_reachable {
            return Err(SecurityRefusal::NoPolicySource);
        }
        let now = clock.now().ok_or(SecurityRefusal::NoSecureTime)?;
        let record = inner
            .contexts
            .get(&context.get())
            .ok_or(SecurityRefusal::UnknownContext { context })?;
        Self::validate_context_locked(record, context, now)?;
        Ok((record, now))
    }

    fn validate_context_locked(
        record: &ContextRecord,
        context: SecurityContextId,
        now: SecureTimestamp,
    ) -> SecurityResult<()> {
        if now.is_at_or_after(record.context.credential_expiry()) {
            return Err(SecurityRefusal::CredentialExpired {
                context,
                expiry: record.context.credential_expiry(),
                now,
            });
        }
        if record.published_epoch != record.context.revocation_epoch() {
            return Err(SecurityRefusal::Revoked {
                context,
                held: record.context.revocation_epoch(),
                published: record.published_epoch,
            });
        }
        if record.published_policy != record.context.policy_version() {
            return Err(SecurityRefusal::StalePolicy {
                context,
                held: record.context.policy_version(),
                published: record.published_policy,
            });
        }
        Ok(())
    }

    fn lock(&self) -> SecurityResult<MutexGuard<'_, AuthorityInner>> {
        match self.inner.lock() {
            Ok(guard) => Ok(guard),
            // A poisoned lock means a thread panicked holding it. Everything here is whole values
            // in maps; refusing every subsequent decision would turn one panic into an outage.
            Err(poisoned) => Ok(poisoned.into_inner()),
        }
    }
}

impl AuthorityInner {
    /// What was written down when one token was issued, or a refusal.
    ///
    /// An identity this machine never issued is not a token whose position is merely unknown; it is
    /// not a token.
    fn issued_admission(&self, admission: WorkAdmissionId) -> SecurityResult<&IssuedAdmission> {
        self.issued
            .get(&admission.get())
            .ok_or(SecurityRefusal::UnknownAdmission {
                admission: admission.get(),
            })
    }

    /// Writes one publication of authority durably, then holds it.
    ///
    /// The order matters: an epoch or a version that exists only in memory is one a restart
    /// silently rolls back, and rolling a revocation back is the failure this ledger exists to
    /// prevent.
    fn publish(&mut self, record: PublishedAuthority) -> SecurityResult<()> {
        if let Some(ledger) = self.ledger.as_mut() {
            ledger.append(&AuthorityRecord::Publication(record))?;
        }
        self.published.insert(record.context().get(), record);
        Ok(())
    }

    /// The one counter. Both an admission and a revocation take an index from it, which is what
    /// makes their order a comparison rather than a judgement.
    fn take_index(&mut self) -> SecurityResult<AuthorizationLogIndex> {
        let raw = self.next_index;
        self.next_index = raw.checked_add(1).ok_or(SecurityRefusal::NoPolicySource)?;
        Ok(AuthorizationLogIndex::at(raw))
    }
}

#[cfg(test)]
mod tests {
    use super::read_installation_identity;
    use std::io::{self, Cursor, Read};

    struct FailingEntropy;

    impl Read for FailingEntropy {
        fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("entropy unavailable"))
        }
    }

    #[test]
    fn entropy_read_failure_is_refused() {
        assert!(read_installation_identity(&mut FailingEntropy).is_err());
    }

    #[test]
    fn zero_entropy_is_refused() {
        assert!(read_installation_identity(&mut Cursor::new([0_u8; 32])).is_err());
    }
}
