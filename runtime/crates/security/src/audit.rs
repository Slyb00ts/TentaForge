// =============================================================================
// File: audit.rs
// Description: What a decision records, and what it structurally cannot.
// Example: sink.write(AuditRecord::deny(tenant, context, subject, action, policy, epoch, refusal))
// =============================================================================

//! Chapter 33 audits both allow and deny, and forbids secrets in either. The way that is enforced
//! here is by what an [`AuditRecord`] can hold: identities, an operation or resource action, a
//! policy version, an epoch, an outcome and a refusal's own words. There is no field for a token, a
//! credential, or the contents of a request — so `audit_records_contain_no_secrets` is a check on a
//! type as much as on a value.
//!
//! The sink is a trait rather than a global log because a log this crate owned would be a second
//! place decisions live.

use crate::context::{PolicyVersion, ResourceClass, SubjectId};
use crate::operation::AuthorizedOperationKind;
use std::fmt;
use tenta_core_types::{RevocationEpoch, SecurityContextId, TenantId};

/// The outcome of one live check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    pub operation: AuthorizedOperationKind,
    pub policy_version: PolicyVersion,
    pub revocation_epoch: RevocationEpoch,
    pub allowed: bool,
}

/// The kind of thing a decision authorized or resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuditAction {
    Operation(AuthorizedOperationKind),
    Resource(ResourceClass),
}

impl fmt::Display for AuditAction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Operation(operation) => operation.fmt(formatter),
            Self::Resource(resource) => resource.fmt(formatter),
        }
    }
}

/// The live result of resolving one owned resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceDecision {
    class: ResourceClass,
    policy_version: PolicyVersion,
    revocation_epoch: RevocationEpoch,
}

impl ResourceDecision {
    pub(crate) const fn resolved(
        class: ResourceClass,
        policy_version: PolicyVersion,
        revocation_epoch: RevocationEpoch,
    ) -> Self {
        Self {
            class,
            policy_version,
            revocation_epoch,
        }
    }

    #[must_use]
    pub const fn class(&self) -> ResourceClass {
        self.class
    }

    #[must_use]
    pub const fn policy_version(&self) -> PolicyVersion {
        self.policy_version
    }

    #[must_use]
    pub const fn revocation_epoch(&self) -> RevocationEpoch {
        self.revocation_epoch
    }
}

/// One audited decision.
///
/// Every field is an identity, a version or an outcome. Note what is missing and stays missing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditRecord {
    action: AuditAction,
    tenant: TenantId,
    context: SecurityContextId,
    /// Who the credential belongs to. Chapter 33 lists the subject between the operation kind and
    /// the policy version, and a record naming a tenant and a context but not a subject cannot say
    /// who was allowed or refused.
    subject: SubjectId,
    policy_version: PolicyVersion,
    revocation_epoch: RevocationEpoch,
    allowed: bool,
    /// Why it was refused, in the refusal's own words. A refusal in this crate never prints a
    /// token, a credential or a request body, so this cannot carry one.
    reason: Option<String>,
}

impl AuditRecord {
    #[must_use]
    pub fn allow(
        tenant: TenantId,
        context: SecurityContextId,
        subject: SubjectId,
        decision: Decision,
    ) -> Self {
        Self {
            action: AuditAction::Operation(decision.operation),
            tenant,
            context,
            subject,
            policy_version: decision.policy_version,
            revocation_epoch: decision.revocation_epoch,
            allowed: true,
            reason: None,
        }
    }
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn deny(
        tenant: TenantId,
        context: SecurityContextId,
        subject: SubjectId,
        action: AuditAction,
        policy_version: PolicyVersion,
        revocation_epoch: RevocationEpoch,
        refusal: &crate::error::SecurityRefusal,
    ) -> Self {
        Self {
            action,
            tenant,
            context,
            subject,
            policy_version,
            revocation_epoch,
            allowed: false,
            reason: Some(refusal.to_string()),
        }
    }

    #[must_use]
    pub const fn action(&self) -> AuditAction {
        self.action
    }

    #[must_use]
    pub fn allow_resource(
        tenant: TenantId,
        context: SecurityContextId,
        subject: SubjectId,
        decision: ResourceDecision,
    ) -> Self {
        Self {
            action: AuditAction::Resource(decision.class),
            tenant,
            context,
            subject,
            policy_version: decision.policy_version,
            revocation_epoch: decision.revocation_epoch,
            allowed: true,
            reason: None,
        }
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    #[must_use]
    pub const fn context(&self) -> SecurityContextId {
        self.context
    }

    /// Who the decision was about.
    #[must_use]
    pub const fn subject(&self) -> &SubjectId {
        &self.subject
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
    pub const fn was_allowed(&self) -> bool {
        self.allowed
    }

    #[must_use]
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    /// Every piece of text this record would emit. For the test that searches for material that
    /// must never be here.
    #[must_use]
    pub fn text(&self) -> String {
        format!(
            "{} tenant={} context={} subject={} policy={} epoch={} allowed={} reason={}",
            self.action,
            self.tenant.get(),
            self.context.get(),
            self.subject,
            self.policy_version,
            self.revocation_epoch,
            self.allowed,
            self.reason.as_deref().unwrap_or("-")
        )
    }
}

impl fmt::Display for AuditRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.text())
    }
}

/// Where audit records go.
pub trait AuditSink {
    fn write(&mut self, record: AuditRecord);
}

/// A sink that keeps what it was given. For the test that searches it.
#[derive(Debug, Default)]
pub struct RecordingAudit {
    records: Vec<AuditRecord>,
}

impl RecordingAudit {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn records(&self) -> &[AuditRecord] {
        &self.records
    }
}

impl AuditSink for RecordingAudit {
    fn write(&mut self, record: AuditRecord) {
        self.records.push(record);
    }
}
