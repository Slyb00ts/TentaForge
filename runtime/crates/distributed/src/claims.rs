// =============================================================================
// File: claims.rs
// Description: The security identity a handoff carries unchanged from one node to the other.
// Example: let claims = ImmutableHandoffClaims::seal(request, tenant, context, subject, scope, ..)?;
// =============================================================================

//! Chapter 29 calls these claims **immutable**, and chapter 33 makes the operation store enforce it:
//! a second handoff operation on the same request under different claims is refused rather than
//! written. So the claims are content-addressed here, the hash is what both admissions carry into
//! [`tenta_security::OperationIntent`], and the store compares it.
//!
//! Nothing here decides authorization. The live check — policy version, revocation epoch, expiry,
//! scopes — is [`tenta_security::AuthorizationStateMachine`]'s and is taken inside the transaction
//! that spends the token. What travels with a handoff is *who the request is*, and that must not
//! change on the way.

use crate::canonical::domain;
use crate::error::HandoffResult;
use tenta_core_types::{
    AddressedBody, ContentAddress, ContentHash, RequestId, SecurityContextId, TenantId,
};
use tenta_request_runtime::address::{ContentAddressed, address_of};
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_security::{PolicyVersion, ScopeSet, SubjectId};
use tenta_state::SecurityScopeId;

/// The identity of the request, as it must remain across the handoff.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImmutableHandoffClaims {
    request: RequestId,
    tenant: TenantId,
    security_context: SecurityContextId,
    subject: SubjectId,
    security_scope: SecurityScopeId,
    scopes_hash: ContentHash,
    policy_version: PolicyVersion,
}

impl ImmutableHandoffClaims {
    /// Seals a set of claims, taking the scope hash from the scope set itself.
    ///
    /// The hash is computed from the scopes rather than accepted as an argument: a caller that
    /// could hand in a hash could hand in a hash of scopes it does not hold.
    pub fn seal(
        request: RequestId,
        tenant: TenantId,
        security_context: SecurityContextId,
        subject: SubjectId,
        security_scope: SecurityScopeId,
        scopes: &ScopeSet,
        policy_version: PolicyVersion,
    ) -> HandoffResult<Self> {
        let mut writer = CanonicalWriter::new();
        writer.text("handoff-scope-set");
        let held: Vec<&'static str> = scopes.iter().map(|scope| scope.as_str()).collect();
        writer.list(held.len());
        for scope in held {
            writer.text(scope);
        }
        let scopes_hash = writer.hash(domain("handoff-scope-set", 1)?)?;
        Ok(Self {
            request,
            tenant,
            security_context,
            subject,
            security_scope,
            scopes_hash,
            policy_version,
        })
    }

    /// Rebuilds claims from the wire, taking the scope hash rather than a list of scopes.
    ///
    /// The decoder must not be able to mint a scope, so it never sees one: what travels is the
    /// digest the two admissions bind and the operation store compares. A caller that wants to
    /// check the claims against a local scope set re-seals with [`Self::seal`] and compares.
    #[must_use]
    pub const fn from_wire(
        request: RequestId,
        tenant: TenantId,
        security_context: SecurityContextId,
        subject: SubjectId,
        security_scope: SecurityScopeId,
        scopes_hash: ContentHash,
        policy_version: PolicyVersion,
    ) -> Self {
        Self {
            request,
            tenant,
            security_context,
            subject,
            security_scope,
            scopes_hash,
            policy_version,
        }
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
    pub const fn subject(&self) -> &SubjectId {
        &self.subject
    }

    #[must_use]
    pub const fn security_scope(&self) -> SecurityScopeId {
        self.security_scope
    }

    #[must_use]
    pub const fn scopes_hash(&self) -> &ContentHash {
        &self.scopes_hash
    }

    #[must_use]
    pub const fn policy_version(&self) -> PolicyVersion {
        self.policy_version
    }

    /// The address of these claims, computed from them.
    pub fn address(&self) -> HandoffResult<ContentAddress<Self>> {
        Ok(address_of(self)?)
    }
}

impl AddressedBody for ImmutableHandoffClaims {
    const DOMAIN: &'static str = "immutable-handoff-claims";
    const DOMAIN_VERSION: u32 = 1;
}

impl ContentAddressed for ImmutableHandoffClaims {
    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("immutable-handoff-claims");
        writer.u64(self.request.get());
        writer.u64(self.tenant.get());
        writer.u64(self.security_context.get());
        writer.text(self.subject.as_str());
        writer.u64(self.security_scope.get());
        writer.digest(&self.scopes_hash);
        writer.u64(self.policy_version.get());
    }
}
