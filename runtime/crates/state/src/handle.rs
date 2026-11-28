// =============================================================================
// File: handle.rs
// Description: The logical handle. It names who owns the state, which model it belongs to, what it
//              is and how far it reaches — and it never names a block.
// Example: handle.resolvable_by(tenant, scope)?
// =============================================================================

use crate::error::{StateRefusal, StateResult};
use crate::identity::{ModelVersionId, SecurityScopeId, StateId, StateRange};
use crate::kind::StateKind;
use crate::runtime::StateRuntimeOwner;
use std::fmt;
use std::sync::Weak;
use tenta_core_types::{RequestId, StateVersion, TenantId};

/// The identity of one logical state.
///
/// Chapter 17's first sentence is that request state is logical and independent of the backend's
/// layout, and this type is where that stops being a sentence: it has no field for a block, no
/// accessor that produces one, and no constructor outside this crate's runtime module. A component
/// holding one of these cannot reach physical memory through it — it has to go to the registry,
/// which is where the scope check lives.
///
/// Every field is part of the identity. Two handles agreeing on everything but the model version
/// are two states: state is not portable across a model version, and a handle that let them compare
/// equal would make it look like it is.
#[derive(Clone, Debug)]
pub struct LogicalStateHandle {
    pub(crate) owner: Weak<StateRuntimeOwner>,
    id: StateId,
    tenant: TenantId,
    security_scope: SecurityScopeId,
    model: ModelVersionId,
    request: RequestId,
    kind: StateKind,
    logical_range: StateRange,
    version: StateVersion,
}

impl LogicalStateHandle {
    /// Builds a handle. `pub(crate)` and called from exactly one module.
    ///
    /// This is the structural half of "the global State Runtime is the only thing that creates,
    /// forks, versions, publishes and releases a logical handle". A backend cannot construct one
    /// because it cannot name this function, and it cannot obtain one it was not given.
    ///
    /// Eight arguments, and the lint that objects is allowed rather than satisfied: every one of
    /// them is part of the identity, and grouping some of them into a struct to reach seven would
    /// make the identity look like it has parts that travel separately.
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn new(
        owner: Weak<StateRuntimeOwner>,
        id: StateId,
        tenant: TenantId,
        security_scope: SecurityScopeId,
        model: ModelVersionId,
        request: RequestId,
        kind: StateKind,
        logical_range: StateRange,
        version: StateVersion,
    ) -> Self {
        Self {
            owner,
            id,
            tenant,
            security_scope,
            model,
            request,
            kind,
            logical_range,
            version,
        }
    }

    #[must_use]
    pub const fn id(&self) -> StateId {
        self.id
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    #[must_use]
    pub const fn security_scope(&self) -> SecurityScopeId {
        self.security_scope
    }

    #[must_use]
    pub const fn model(&self) -> ModelVersionId {
        self.model
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn kind(&self) -> StateKind {
        self.kind
    }

    #[must_use]
    pub const fn logical_range(&self) -> StateRange {
        self.logical_range
    }

    /// The version this handle was observed at.
    ///
    /// It is a snapshot, not a subscription: a handle held across a publication names the version
    /// it was taken at, and resolving it is what produces the current one. That is deliberate —
    /// a handle that silently followed the latest version would make "which version did this
    /// submit run against" unanswerable.
    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    /// The same handle at another version. `pub(crate)`: only the runtime moves a version.
    pub(crate) fn at_version(&self, version: StateVersion) -> Self {
        Self {
            version,
            ..self.clone()
        }
    }

    /// The same handle over a longer range. `pub(crate)`, for the same reason.
    pub(crate) fn with_range(&self, logical_range: StateRange) -> Self {
        Self {
            logical_range,
            ..self.clone()
        }
    }

    /// Refuses a resolution from another tenant or another security scope.
    ///
    /// Invariant 18, as a comparison rather than a convention. Both halves are checked because they
    /// are two different failures: a cross-tenant resolution is a multi-tenancy breach, and a
    /// cross-scope one inside a tenant is a request reading another request's state.
    pub fn resolvable_by(&self, tenant: TenantId, scope: SecurityScopeId) -> StateResult<()> {
        if self.tenant != tenant || self.security_scope != scope {
            return Err(StateRefusal::CrossScopeResolution {
                expected: (self.tenant, self.security_scope),
                observed: (tenant, scope),
            });
        }
        Ok(())
    }
}

impl PartialEq for LogicalStateHandle {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.tenant == other.tenant
            && self.security_scope == other.security_scope
            && self.model == other.model
            && self.request == other.request
            && self.kind == other.kind
            && self.logical_range == other.logical_range
            && self.version == other.version
    }
}

impl Eq for LogicalStateHandle {}

impl fmt::Display for LogicalStateHandle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} {} {} v{} {}",
            self.id, self.kind, self.logical_range, self.version, self.tenant
        )
    }
}
