// =============================================================================
// File: administrative.rs
// Description: Reclaiming a dead request's resources without becoming the dead request.
// Example: authorize_reclaim(reclaim, admission, live, &mut store)?
// =============================================================================

//! Chapter 33 ends the story of a request whose context stopped being valid with two sentences.
//! Recovery does not resume it: it finishes with an authorization error, publishing nothing. And
//! its resources are reclaimed or deleted **by a separate, audited path that does not take over the
//! request's identity**.
//!
//! The second sentence is the one that is easy to leave as prose, because the shortest way to free
//! a dead request's state is to keep using the request's own token — which is precisely what it
//! forbids. So the reclaim is its own operation kind, needing its own scope
//! ([`crate::context::Scope::Administration`]) and its own token, consumed through the control
//! plane's ownership store like every other operation; and it refuses, explicitly, to be presented
//! under the identity of the request whose resources it is taking.

use crate::admission::{AdmissionBinding, AuthorizedBody, WorkAdmissionId, payload_hash};
use crate::audit::AuditRecord;
use crate::authority::AuthorizationStateMachine;
use crate::canonical::CanonicalWriter;
use crate::context::{ResourceClass, SecurityContext, SubjectId};
use crate::error::{SecurityRefusal, SecurityResult};
use crate::operation::AuthorizedOperationKind;
use crate::store::{OperationIntent, OperationStore};
use std::fmt;
use tenta_core_types::{RequestId, SecureClock};

/// What the administrative path is taking back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ReclaimedResource {
    /// The request's published state versions.
    State,
    /// Its slot occupancy.
    Slot,
    /// Its undelivered outbox entries.
    Outbox,
    /// Host buffers still held on its behalf.
    HostBuffers,
}

impl ReclaimedResource {
    pub const ALL: &'static [Self] = &[Self::State, Self::Slot, Self::Outbox, Self::HostBuffers];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::State => "state",
            Self::Slot => "slot",
            Self::Outbox => "outbox",
            Self::HostBuffers => "host buffers",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::State => 0,
            Self::Slot => 1,
            Self::Outbox => 2,
            Self::HostBuffers => 3,
        }
    }
}

impl fmt::Display for ReclaimedResource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The body a reclaim's token is issued over.
///
/// It implements [`AuthorizedBody`] like anything else that needs a token, so the reclaim's payload
/// hash covers exactly which request and which resource — and excludes only the authorization
/// field, which is the one thing chapter 33 leaves out of the hash.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReclaimBody {
    request: RequestId,
    resource: ReclaimedResource,
    /// The authorization field. Never written into the hash.
    authorization: Option<WorkAdmissionId>,
}

impl ReclaimBody {
    #[must_use]
    pub const fn new(request: RequestId, resource: ReclaimedResource) -> Self {
        Self {
            request,
            resource,
            authorization: None,
        }
    }

    /// The same body with its authorization field filled in. The hash does not move.
    #[must_use]
    pub const fn authorized_by(mut self, admission: WorkAdmissionId) -> Self {
        self.authorization = Some(admission);
        self
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn resource(&self) -> ReclaimedResource {
        self.resource
    }
}

impl AuthorizedBody for ReclaimBody {
    fn write_canonical_without_authorization(&self, writer: &mut CanonicalWriter) {
        writer.text("administrative-reclaim");
        writer.u64(self.request.get());
        writer.u32(self.resource.code());
    }
}

/// Who is reclaiming what, and from whom.
#[derive(Clone, Copy, Debug)]
pub struct ReclaimRequest<'a> {
    /// The administrator's own context. Not the request's.
    pub administrator: &'a SecurityContext,
    /// The request whose resources are being taken back.
    pub dead_request: RequestId,
    /// The subject the dead request ran as.
    pub dead_subject: &'a SubjectId,
    /// What is being taken back.
    pub resource: ReclaimedResource,
}

/// Authorises one administrative reclaim, consumes its token and returns the record it audits to.
///
/// Every clause is a sentence of the chapter:
///
/// - it is its own operation kind, so a commit's or a recovery's token cannot stand in for it;
/// - the administrator holds [`crate::context::Scope::Administration`] and resolves the resource as
///   an administrative one, so the RBAC class exists as a check rather than as a label;
/// - neither the token's subject nor the administrator's own subject may be the dead request's,
///   which is "without taking over the request's identity" stated as a refusal;
/// - the token is spent through [`OperationStore`] like everything else, so the reclaim leaves an
///   intent behind for recovery to find;
/// - and the caller is handed an [`AuditRecord`], because an unaudited administrative path is the
///   other half of what the sentence forbids.
pub fn authorize_reclaim(
    reclaim: ReclaimRequest<'_>,
    admission: AdmissionBinding,
    authority: &AuthorizationStateMachine,
    clock: &dyn SecureClock,
    store: &mut OperationStore,
) -> SecurityResult<AuditRecord> {
    if admission.operation() != AuthorizedOperationKind::AdministrativeReclaim {
        return Err(SecurityRefusal::NotAnAdministrativeOperation {
            operation: admission.operation(),
        });
    }
    reclaim
        .administrator
        .admits(AuthorizedOperationKind::AdministrativeReclaim)?;
    reclaim.administrator.resolve(
        admission.subject().tenant(),
        ResourceClass::AdministrativeResource,
    )?;
    // The identity rule, both ways round: the token may not be minted for the dead request, and the
    // administrator may not be the subject the dead request ran as.
    if admission.subject().request() == reclaim.dead_request
        || reclaim.administrator.subject() == reclaim.dead_subject
    {
        return Err(SecurityRefusal::AdministrativeIdentityReuse {
            request: reclaim.dead_request.get(),
        });
    }
    let body = ReclaimBody::new(reclaim.dead_request, reclaim.resource);
    let hash = payload_hash(AuthorizedOperationKind::AdministrativeReclaim, &body)?;
    if &hash != admission.payload_hash() {
        return Err(SecurityRefusal::AdmissionPayloadMismatch {
            admission: admission.id().get(),
        });
    }
    let intent = OperationIntent::new(
        admission.authority_domain_id().clone(),
        AuthorizedOperationKind::AdministrativeReclaim,
        admission.subject(),
        admission.attempt(),
        admission.idempotency_key().clone(),
        hash,
        None,
        None,
    );
    let context = admission.subject().security_context();
    // The token is spent through the one entry point, and the live check it was spent under is what
    // the audit records — not a decision assembled beside it.
    let live = store.consume(admission, intent, authority, clock)?;
    Ok(AuditRecord::allow(
        live.tenant(),
        context,
        live.credential_subject().clone(),
        live.decision(),
    ))
}
