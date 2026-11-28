// =============================================================================
// File: isolation.rs
// Description: Which contexts may execute together, and the bindings that represent exactly one.
// Example: mode.admit(&contexts)?
// =============================================================================

//! Chapter 33 gives the isolation modes and one rule about what happens when isolation is not
//! confirmed: the batches are **split**, not warned about. So [`admit_isolation`] returns a refusal
//! rather than a diagnostic, and the scheduler's answer is "run them separately".
//!
//! The mode itself is **not** defined here. [`tenta_device::ExecutionIsolationMode`] is the
//! adapter's declaration and was already written; a second enum with the same two variants would be
//! the shape this tree keeps finding, where one rule has two definitions that drift. What is here
//! is the *decision*, which takes the device's whole declaration rather than its mode alone — so
//! `PerSlot` cannot be claimed by a device that has not made all four of the guarantees `PerSlot`
//! is made of.
//!
//! [`ManagedExecutionBindings`] is the other half. Chapter 33 says it represents exactly one
//! request, one admission and one complete security context — and the way to make "exactly one"
//! true is to make a second unrepresentable: the constructor takes one of each, the token is moved
//! in, and there is no method that adds another.

use crate::admission::AdmissionBinding;
use crate::context::SecurityContext;
use crate::error::{SecurityRefusal, SecurityResult};
use tenta_core_types::{RequestId, SecurityContextId, TenantId};
use tenta_device::isolation::{ExecutionIsolationCapabilities, ExecutionIsolationMode};

/// Whether these contexts may execute together, given what the adapter declared.
///
/// `cross_tenant` is the explicit policy chapter 33 requires beside the capability. Both are
/// needed: a device that declares cross-tenant batching does not thereby authorise it, and a policy
/// that admits it cannot conjure a guarantee the device did not make.
pub fn admit_isolation(
    capabilities: &ExecutionIsolationCapabilities,
    contexts: &[&SecurityContext],
    cross_tenant: CrossTenantBatching,
) -> SecurityResult<()> {
    let Some(first) = contexts.first() else {
        return Ok(());
    };
    match capabilities.mode {
        ExecutionIsolationMode::SingleSecurityContext => {
            for other in contexts.iter().skip(1) {
                if other.id() != first.id() {
                    return Err(SecurityRefusal::IsolationWouldMixContexts {
                        mode: capabilities.mode,
                        first: first.id(),
                        second: other.id(),
                    });
                }
            }
            Ok(())
        }
        ExecutionIsolationMode::PerSlot => {
            // `PerSlot` is four guarantees, not a label. A device that named the mode without
            // making them has not made them.
            if let Some(missing) = capabilities.missing_guarantees().first() {
                return Err(SecurityRefusal::IsolationGuaranteeMissing {
                    guarantee: missing.to_string(),
                });
            }
            let mixed = contexts
                .iter()
                .skip(1)
                .any(|other| other.tenant() != first.tenant());
            if !mixed {
                return Ok(());
            }
            if !capabilities.cross_tenant_batching
                || !matches!(cross_tenant, CrossTenantBatching::Declared)
            {
                return Err(SecurityRefusal::CrossTenantBatchingNotDeclared);
            }
            Ok(())
        }
        // The mode enum is `non_exhaustive` and belongs to the device crate. A mode this build does
        // not know is not a mode this build may batch under.
        _ => Err(SecurityRefusal::CrossTenantBatchingNotDeclared),
    }
}

/// Whether batching two tenants has been declared and policed.
///
/// Two variants, and the permissive one carries the evidence for it rather than being a bare
/// `true`: a boolean would be a capability nobody had to declare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CrossTenantBatching {
    /// Not declared. Two tenants are split.
    Absent,
    /// The backend declared the capability and a policy admitted it.
    Declared,
}

/// The bindings of one managed-graph execution.
///
/// Exactly one request, one admission, one complete context — and no way to add a second, because
/// there is no method that takes one.
#[derive(Debug)]
pub struct ManagedExecutionBindings {
    request: RequestId,
    context: SecurityContext,
    admission: AdmissionBinding,
}

impl ManagedExecutionBindings {
    /// Builds the bindings, refusing an admission that is not this request's and this context's.
    ///
    /// The check is here rather than at the call site: a caller that passed a mismatched pair would
    /// otherwise have produced a value claiming they belonged together.
    pub fn of(
        request: RequestId,
        context: SecurityContext,
        admission: AdmissionBinding,
    ) -> SecurityResult<Self> {
        if admission.subject().request() != request {
            return Err(SecurityRefusal::ManagedBindingsAreNotSingular { subject: "request" });
        }
        if admission.subject().security_context() != context.id() {
            return Err(SecurityRefusal::ManagedBindingsAreNotSingular {
                subject: "security context",
            });
        }
        if admission.subject().tenant() != context.tenant() {
            return Err(SecurityRefusal::ManagedBindingsAreNotSingular { subject: "tenant" });
        }
        Ok(Self {
            request,
            context,
            admission,
        })
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn context(&self) -> &SecurityContext {
        &self.context
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.context.tenant()
    }

    #[must_use]
    pub const fn security_context(&self) -> SecurityContextId {
        self.context.id()
    }

    /// Takes the admission out, which is what performing the operation does. The bindings are
    /// consumed with it: there is no second operation to authorise.
    #[must_use]
    pub fn into_admission(self) -> AdmissionBinding {
        self.admission
    }
}
