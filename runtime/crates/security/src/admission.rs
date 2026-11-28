// =============================================================================
// File: admission.rs
// Description: The linear, single-use token: what it binds, and what it refuses to be.
// Example: store.consume(admission, &intent)?
// =============================================================================

//! An `AdmissionBinding` is a permission to perform **one** operation, **once**, on **one** body.
//!
//! Every word of that is a field, and the type refuses two things structurally rather than by
//! convention.
//!
//! **It is not copyable.** There is no `Clone` and no `Copy`, and every contract takes it by value.
//! A caller that has handed a token to an operation no longer has one, so the same authorisation
//! cannot cover two. `admission_binding_is_not_cloneable` is a compilation that must fail.
//!
//! **It is not forgeable from a cached policy.** The constructor is `pub(crate)` and the only path
//! to it is [`crate::authority::AuthorizationStateMachine::admit`], which reads the *published*
//! policy version and revocation epoch under the same lock that writes the token. A caller holding
//! an older epoch holds a fact about the past, and there is no function that turns one into a
//! token — which is `stale_policy_cache_cannot_mint_admission`.

use crate::canonical::{CanonicalWriter, schema};
use crate::context::PolicyVersion;
use crate::error::{SecurityRefusal, SecurityResult};
use crate::operation::AuthorizedOperationKind;
use std::collections::BTreeSet;
use std::fmt;
use std::sync::{Arc, Mutex};
use tenta_core_types::{
    AuthorityDomainId, ContentHash, RequestId, RevocationEpoch, SecureTimestamp, SecurityContextId,
    TenantId,
};
use tenta_executor::identity::OperationAttemptId;
use tenta_executor::recovery::OperationIdempotencyKey;
use tenta_executor::slot::{RequestSlotId, SlotGeneration};

/// The identity of one admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkAdmissionId(pub(crate) u64);

impl WorkAdmissionId {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for WorkAdmissionId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "admission {}", self.0)
    }
}

/// Where in the authorization log this admission linearised.
///
/// It is what makes "before the revocation" and "after the revocation" a fact rather than a
/// judgement: both an admission and a revocation take an index from the same counter, so their
/// order is the order of two numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AuthorizationLogIndex(u64);

impl AuthorizationLogIndex {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    pub(crate) const fn at(index: u64) -> Self {
        Self(index)
    }

    #[must_use]
    pub const fn from_raw(index: u64) -> Self {
        Self(index)
    }
}

impl fmt::Display for AuthorizationLogIndex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "index {}", self.0)
    }
}

/// Who the operation is for.
///
/// A slot operation names the slot **and its generation**, because a slot number alone means
/// nothing after a hand-over — the same slot is exactly the problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AdmissionSubject {
    Request {
        request: RequestId,
        tenant: TenantId,
        security_context: SecurityContextId,
    },
    Slot {
        request: RequestId,
        slot: RequestSlotId,
        generation: SlotGeneration,
        tenant: TenantId,
        security_context: SecurityContextId,
    },
}

impl AdmissionSubject {
    #[must_use]
    pub const fn request(self) -> RequestId {
        match self {
            Self::Request { request, .. } | Self::Slot { request, .. } => request,
        }
    }

    #[must_use]
    pub const fn tenant(self) -> TenantId {
        match self {
            Self::Request { tenant, .. } | Self::Slot { tenant, .. } => tenant,
        }
    }

    #[must_use]
    pub const fn security_context(self) -> SecurityContextId {
        match self {
            Self::Request {
                security_context, ..
            }
            | Self::Slot {
                security_context, ..
            } => security_context,
        }
    }

    #[must_use]
    pub const fn slot(self) -> Option<(RequestSlotId, SlotGeneration)> {
        match self {
            Self::Request { .. } => None,
            Self::Slot {
                slot, generation, ..
            } => Some((slot, generation)),
        }
    }

    /// The subject as canonical bytes, for a body that names one.
    pub fn write_canonical(self, writer: &mut CanonicalWriter) {
        match self {
            Self::Request {
                request,
                tenant,
                security_context,
            } => {
                writer.text("request");
                writer.u64(request.get());
                writer.u64(tenant.get());
                writer.u64(security_context.get());
            }
            Self::Slot {
                request,
                slot,
                generation,
                tenant,
                security_context,
            } => {
                writer.text("slot");
                writer.u64(request.get());
                writer.u32(slot.get());
                writer.u64(generation.get());
                writer.u64(tenant.get());
                writer.u64(security_context.get());
            }
        }
    }
}

/// The tokens that were issued and then dropped without ever being consumed.
///
/// A linear token says a permission cannot be used twice. It does not, by itself, say anything
/// about a permission that is used *zero* times — and a call site that drops a token instead of
/// presenting it to its store leaves nothing behind for recovery to find. So the machine that
/// issues a token hands it a reference to this ledger, [`crate::store::OperationStore::consume`]
/// settles the token before it goes out of scope, and anything else that drops one lands here.
#[derive(Debug, Default)]
pub struct AbandonedAdmissions {
    ids: Mutex<BTreeSet<u64>>,
}

impl AbandonedAdmissions {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn record(&self, id: WorkAdmissionId) {
        // A poisoned ledger still holds a set of integers. Losing the record of an abandoned token
        // because another thread panicked would be losing exactly the evidence this exists for.
        let mut ids = match self.ids.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        ids.insert(id.get());
    }

    /// Every abandoned token identity, in order.
    #[must_use]
    pub fn ids(&self) -> Vec<u64> {
        let ids = match self.ids.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        ids.iter().copied().collect()
    }

    /// Whether one token was dropped without being consumed.
    #[must_use]
    pub fn contains(&self, admission: u64) -> bool {
        self.ids().contains(&admission)
    }
}

/// What a live check needs to know about a token, without being handed the token.
///
/// Every contract that *performs* an operation takes the permission by value. A check is not a
/// contract that performs one — it produces a [`crate::authority::LiveAuthorization`], which
/// permits nothing on its own — so it takes this description instead. Nothing here can be spent:
/// there is no path from an `AdmissionClaims` to an operation, which is why handing one around does
/// not weaken the rule that a permission is moved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmissionClaims {
    authority_domain_id: AuthorityDomainId,
    id: WorkAdmissionId,
    linearization_index: AuthorizationLogIndex,
    attempt: OperationAttemptId,
    idempotency_key: OperationIdempotencyKey,
    operation: AuthorizedOperationKind,
    subject: AdmissionSubject,
    payload_hash: ContentHash,
    policy_version: PolicyVersion,
    revocation_epoch: RevocationEpoch,
    expires_at: SecureTimestamp,
}

impl AdmissionClaims {
    #[must_use]
    pub const fn authority_domain_id(&self) -> &AuthorityDomainId {
        &self.authority_domain_id
    }
    #[must_use]
    pub fn id(&self) -> WorkAdmissionId {
        self.id
    }

    #[must_use]
    pub fn linearization_index(&self) -> AuthorizationLogIndex {
        self.linearization_index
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
    pub fn operation(&self) -> AuthorizedOperationKind {
        self.operation
    }

    #[must_use]
    pub fn subject(&self) -> AdmissionSubject {
        self.subject
    }

    #[must_use]
    pub const fn payload_hash(&self) -> &ContentHash {
        &self.payload_hash
    }

    #[must_use]
    pub fn policy_version(&self) -> PolicyVersion {
        self.policy_version
    }

    #[must_use]
    pub fn revocation_epoch(&self) -> RevocationEpoch {
        self.revocation_epoch
    }

    #[must_use]
    pub fn expires_at(&self) -> SecureTimestamp {
        self.expires_at
    }
}

/// The permission to perform one operation, once, on one body.
///
/// Deliberately not `Clone` and not `Copy`. See the module documentation.
#[derive(Debug)]
pub struct AdmissionBinding {
    authority_domain_id: AuthorityDomainId,
    id: WorkAdmissionId,
    linearization_index: AuthorizationLogIndex,
    attempt: OperationAttemptId,
    idempotency_key: OperationIdempotencyKey,
    operation: AuthorizedOperationKind,
    subject: AdmissionSubject,
    payload_hash: ContentHash,
    policy_version: PolicyVersion,
    revocation_epoch: RevocationEpoch,
    expires_at: SecureTimestamp,
    /// Where this token is recorded if it is dropped without being consumed. `None` for a token
    /// built inside this crate's tests, which have no issuing machine to report to.
    abandonment: Option<Arc<AbandonedAdmissions>>,
}

impl AdmissionBinding {
    /// Only [`crate::authority`] builds one, and only after reading the published policy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn issued(
        authority_domain_id: AuthorityDomainId,
        id: WorkAdmissionId,
        linearization_index: AuthorizationLogIndex,
        attempt: OperationAttemptId,
        idempotency_key: OperationIdempotencyKey,
        operation: AuthorizedOperationKind,
        subject: AdmissionSubject,
        payload_hash: ContentHash,
        policy_version: PolicyVersion,
        revocation_epoch: RevocationEpoch,
        expires_at: SecureTimestamp,
        abandonment: Option<Arc<AbandonedAdmissions>>,
    ) -> Self {
        Self {
            authority_domain_id,
            id,
            linearization_index,
            attempt,
            idempotency_key,
            operation,
            subject,
            payload_hash,
            policy_version,
            revocation_epoch,
            expires_at,
            abandonment,
        }
    }

    /// Marks this token as spent, so dropping it is not an abandonment.
    ///
    /// Called by the store inside the transaction that consumes it, after every clause has been
    /// checked and the write has been admitted. Nothing else calls it: a token settled anywhere
    /// else would be a token that vanished without a ledger entry.
    pub(crate) fn settle(&mut self) {
        self.abandonment = None;
    }

    #[must_use]
    pub const fn id(&self) -> WorkAdmissionId {
        self.id
    }

    #[must_use]
    pub const fn authority_domain_id(&self) -> &AuthorityDomainId {
        &self.authority_domain_id
    }

    #[must_use]
    pub const fn linearization_index(&self) -> AuthorizationLogIndex {
        self.linearization_index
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

    /// What a live check reads. Not a copy of the permission: see [`AdmissionClaims`].
    #[must_use]
    pub fn claims(&self) -> AdmissionClaims {
        AdmissionClaims {
            authority_domain_id: self.authority_domain_id.clone(),
            id: self.id,
            linearization_index: self.linearization_index,
            attempt: self.attempt,
            idempotency_key: self.idempotency_key.clone(),
            operation: self.operation,
            subject: self.subject,
            payload_hash: self.payload_hash.clone(),
            policy_version: self.policy_version,
            revocation_epoch: self.revocation_epoch,
            expires_at: self.expires_at,
        }
    }

    /// Whether this token authorises exactly that operation on exactly that body.
    ///
    /// Every clause is compared. A token that matches four of the five is a token for something
    /// else.
    pub fn authorizes(
        &self,
        operation: AuthorizedOperationKind,
        subject: AdmissionSubject,
        payload_hash: &ContentHash,
        attempt: OperationAttemptId,
    ) -> SecurityResult<()> {
        if self.operation != operation {
            return Err(SecurityRefusal::AdmissionForAnotherOperation {
                expected: operation,
                found: self.operation,
            });
        }
        if self.subject != subject {
            return Err(SecurityRefusal::AdmissionSubjectMismatch {
                admission: self.id.get(),
            });
        }
        if &self.payload_hash != payload_hash {
            return Err(SecurityRefusal::AdmissionPayloadMismatch {
                admission: self.id.get(),
            });
        }
        if self.attempt != attempt {
            return Err(SecurityRefusal::AdmissionAttemptMismatch {
                admission: self.id.get(),
            });
        }
        Ok(())
    }
}

/// The projection `tenta-executor` reads a slot token through.
///
/// The direction is forced and worth writing down: `tenta-security` depends on `tenta-executor`
/// (this file's own `use tenta_executor::slot::{RequestSlotId, SlotGeneration}` is why), so the
/// executor cannot name this type. It names [`tenta_executor::SlotAuthorization`] instead and this
/// is the implementation, which puts the mapping in the crate that owns the vocabulary being
/// mapped.
///
/// The match over [`AuthorizedOperationKind`] is exhaustive and has no wildcard arm. A thirteenth
/// kind added to that enum is a compile error **here**, in the file that would have to decide
/// whether it is slot-scoped — rather than a silent `None`, or worse a silent `Submit`, in a crate
/// that cannot see the enum at all.
impl tenta_executor::SlotAuthorization for AdmissionBinding {
    fn admission_id(&self) -> u64 {
        self.id.get()
    }

    fn operation(&self) -> Option<tenta_executor::SlotOperationKind> {
        use tenta_executor::SlotOperationKind as Slot;
        match self.operation {
            AuthorizedOperationKind::Bind => Some(Slot::Bind),
            AuthorizedOperationKind::Submit => Some(Slot::Submit),
            AuthorizedOperationKind::PrepareRebind => Some(Slot::PrepareRebind),
            AuthorizedOperationKind::PublishRebind => Some(Slot::PublishRebind),
            AuthorizedOperationKind::StepCommit
            | AuthorizedOperationKind::DurabilityTransition
            | AuthorizedOperationKind::NumericalRepresentationTransition
            | AuthorizedOperationKind::StateImport
            | AuthorizedOperationKind::HandoffPublish
            | AuthorizedOperationKind::OutboxDispatch
            | AuthorizedOperationKind::Recovery
            | AuthorizedOperationKind::AdministrativeReclaim => None,
        }
    }

    fn subject_slot(&self) -> Option<(RequestSlotId, SlotGeneration)> {
        self.subject.slot()
    }

    fn subject_request(&self) -> RequestId {
        self.subject.request()
    }

    fn subject_tenant(&self) -> TenantId {
        self.subject.tenant()
    }

    fn subject_context(&self) -> SecurityContextId {
        self.subject.security_context()
    }
}

impl PartialEq for AdmissionBinding {
    /// Every clause, and not the ledger a token happens to report to. Two tokens are the same
    /// permission or they are not; where the abandonment of one would be recorded is not part of
    /// what it permits.
    fn eq(&self, other: &Self) -> bool {
        self.authority_domain_id == other.authority_domain_id
            && self.id == other.id
            && self.linearization_index == other.linearization_index
            && self.attempt == other.attempt
            && self.idempotency_key == other.idempotency_key
            && self.operation == other.operation
            && self.subject == other.subject
            && self.payload_hash == other.payload_hash
            && self.policy_version == other.policy_version
            && self.revocation_epoch == other.revocation_epoch
            && self.expires_at == other.expires_at
    }
}

impl Eq for AdmissionBinding {}

impl Drop for AdmissionBinding {
    fn drop(&mut self) {
        if let Some(ledger) = &self.abandonment {
            ledger.record(self.id);
        }
    }
}

impl fmt::Display for AdmissionBinding {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} for {} at {}",
            self.id, self.operation, self.linearization_index
        )
    }
}

/// The canonical hash of an operation's body, excluding its authorization field.
///
/// Chapter 33 is explicit that the payload hash covers the whole body and excludes **only** the
/// authorization. Taking the body's canonical bytes rather than a hash a caller computed is what
/// makes `token_payload_hash_binds_exact_operation_body` a property rather than a hope.
pub fn payload_hash(
    operation: AuthorizedOperationKind,
    body: &dyn AuthorizedBody,
) -> SecurityResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text("admission-payload");
    writer.u32(operation.code());
    body.write_canonical_without_authorization(&mut writer);
    writer.hash(schema("admission-payload", 1)?)
}

/// A body an admission can be issued for.
///
/// The one method's name is the contract: what it writes excludes the authorization field, and
/// nothing else.
pub trait AuthorizedBody {
    fn write_canonical_without_authorization(&self, writer: &mut CanonicalWriter);
}
