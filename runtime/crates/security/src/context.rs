// =============================================================================
// File: context.rs
// Description: Who is asking, what they may ask for, and until when.
// Example: context.admits(AuthorizedOperationKind::StepCommit)?
// =============================================================================

//! A `SecurityContext` is made once, after authentication, and travels without losing scope. That
//! last part is the requirement chapter 33 states and the one that is easy to lose: a context that
//! is rebuilt at a layer boundary, or reduced to a tenant identifier and passed on, is a context
//! that stopped carrying the thing it exists to carry.
//!
//! So it is one value with every field the decision needs, and the decision function is on it.
//!
//! ## What the version and the epoch are for
//!
//! They are **not** a cached decision. A context carries the policy version and revocation epoch it
//! was admitted under so that a later check can notice they have moved — which is what
//! [`crate::authority`] does. Chapter 33 forbids grandfathering, and the mechanism is exactly this:
//! the held values are compared against the published ones and the decision is recomputed, rather
//! than the held values being taken as a decision that was already made.

use crate::error::{SecurityRefusal, SecurityResult};
use crate::operation::AuthorizedOperationKind;
use std::collections::BTreeSet;
use std::fmt;
use tenta_core_types::{RevocationEpoch, SecureTimestamp, SecurityContextId, TenantId};
use tenta_executor::SecurityContextClaims;

/// Who the credential belongs to.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SubjectId(String);

impl SubjectId {
    /// Builds a subject, refusing an empty name.
    pub fn new(name: &str) -> SecurityResult<Self> {
        if name.is_empty() {
            return Err(SecurityRefusal::NotOwned {
                resource: "subject",
            });
        }
        Ok(Self(name.to_owned()))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SubjectId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// One permission.
///
/// A closed set: a scope this build does not know is not a scope, and there is no way to name one
/// by string at a call site. Chapter 33's list — models, adapters, artifacts, tenant cache,
/// hot-load and unload, administrative operations, remote resources — is this enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Scope {
    ModelRead,
    AdapterRead,
    ArtifactRead,
    CacheRead,
    CacheWrite,
    ModelHotLoad,
    ModelUnload,
    Administration,
    RemoteResource,
    Inference,
    StateImport,
    HandoffPublish,
}

impl Scope {
    pub const ALL: &'static [Self] = &[
        Self::ModelRead,
        Self::AdapterRead,
        Self::ArtifactRead,
        Self::CacheRead,
        Self::CacheWrite,
        Self::ModelHotLoad,
        Self::ModelUnload,
        Self::Administration,
        Self::RemoteResource,
        Self::Inference,
        Self::StateImport,
        Self::HandoffPublish,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ModelRead => "model:read",
            Self::AdapterRead => "adapter:read",
            Self::ArtifactRead => "artifact:read",
            Self::CacheRead => "cache:read",
            Self::CacheWrite => "cache:write",
            Self::ModelHotLoad => "model:hot-load",
            Self::ModelUnload => "model:unload",
            Self::Administration => "admin",
            Self::RemoteResource => "remote",
            Self::Inference => "inference",
            Self::StateImport => "state:import",
            Self::HandoffPublish => "handoff:publish",
        }
    }
}

impl fmt::Display for Scope {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A class of resource a context resolves.
///
/// Chapter 33 does not say "check ownership"; it says every resolution of a model, an adapter set,
/// an artifact, a cache or state handle, a slot, an endpoint or a remote resource checks ownership
/// **and scope**. The scope half needs a table, because a tenant identifier does not carry which
/// permission the resolution needs — so the class of the resource names it here, once, beside the
/// per-operation table in [`crate::operation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ResourceClass {
    Model,
    AdapterSet,
    Artifact,
    /// Reading a tenant's own cache entry.
    CacheEntry,
    /// Writing one.
    CacheWrite,
    StateHandle,
    Slot,
    Endpoint,
    RemoteResource,
    /// Loading a model into a live process.
    ModelHotLoad,
    /// Taking one out again.
    ModelUnload,
    /// A resource touched by the administrative path rather than by the request that owns it.
    AdministrativeResource,
}

impl ResourceClass {
    pub const ALL: &'static [Self] = &[
        Self::Model,
        Self::AdapterSet,
        Self::Artifact,
        Self::CacheEntry,
        Self::CacheWrite,
        Self::StateHandle,
        Self::Slot,
        Self::Endpoint,
        Self::RemoteResource,
        Self::ModelHotLoad,
        Self::ModelUnload,
        Self::AdministrativeResource,
    ];

    /// The name a call site may spell. Closed: a name this build does not know resolves to nothing
    /// and the resolution refuses rather than falling back on an ownership-only check.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::AdapterSet => "adapter set",
            Self::Artifact => "artifact",
            Self::CacheEntry => "cache entry",
            Self::CacheWrite => "cache write",
            Self::StateHandle => "state handle",
            Self::Slot => "slot",
            Self::Endpoint => "endpoint",
            Self::RemoteResource => "remote resource",
            Self::ModelHotLoad => "model hot-load",
            Self::ModelUnload => "model unload",
            Self::AdministrativeResource => "administrative resource",
        }
    }

    /// The class one name means, or nothing. Never a default.
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|class| class.as_str() == name)
    }

    /// The scope resolving this class of resource requires.
    ///
    /// Exhaustive, no wildcard: a class added without a scope does not compile.
    #[must_use]
    pub const fn required_scope(self) -> Scope {
        match self {
            Self::Model => Scope::ModelRead,
            Self::AdapterSet => Scope::AdapterRead,
            Self::Artifact => Scope::ArtifactRead,
            Self::CacheEntry => Scope::CacheRead,
            Self::CacheWrite => Scope::CacheWrite,
            // A state handle, a slot and an endpoint are the resources one inference resolves; the
            // permission to resolve them is the permission to run.
            Self::StateHandle | Self::Slot | Self::Endpoint => Scope::Inference,
            Self::RemoteResource => Scope::RemoteResource,
            Self::ModelHotLoad => Scope::ModelHotLoad,
            Self::ModelUnload => Scope::ModelUnload,
            Self::AdministrativeResource => Scope::Administration,
        }
    }
}

impl fmt::Display for ResourceClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The scopes one subject holds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScopeSet {
    scopes: BTreeSet<Scope>,
}

impl ScopeSet {
    #[must_use]
    pub fn of(scopes: &[Scope]) -> Self {
        Self {
            scopes: scopes.iter().copied().collect(),
        }
    }

    /// Every scope. For an administrative context in a test; not a default anywhere.
    #[must_use]
    pub fn all() -> Self {
        Self::of(Scope::ALL)
    }

    #[must_use]
    pub fn holds(&self, scope: Scope) -> bool {
        self.scopes.contains(&scope)
    }

    pub fn iter(&self) -> impl Iterator<Item = Scope> + '_ {
        self.scopes.iter().copied()
    }
}

/// The version of the published policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PolicyVersion(u64);

impl PolicyVersion {
    #[must_use]
    pub const fn new(version: u64) -> Self {
        Self(version)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// The next version. Overflow is a refusal: a wrapped version would make a stale policy look
    /// current, which is the grandfathering this crate exists to forbid.
    pub fn successor(self) -> SecurityResult<Self> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(SecurityRefusal::NoPolicySource)
    }
}

impl fmt::Display for PolicyVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "v{}", self.0)
    }
}

/// Who is asking, what they may ask for, and until when.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecurityContext {
    id: SecurityContextId,
    tenant: TenantId,
    subject: SubjectId,
    scopes: ScopeSet,
    policy_version: PolicyVersion,
    revocation_epoch: RevocationEpoch,
    credential_expiry: SecureTimestamp,
}

impl SecurityContext {
    /// Builds a context from a credential that has already been verified.
    ///
    /// Verification is not this crate's: chapter 33 says the context is made *after*
    /// authentication, and issuing credentials belongs to an identity provider.
    #[must_use]
    pub const fn issued(
        id: SecurityContextId,
        tenant: TenantId,
        subject: SubjectId,
        scopes: ScopeSet,
        policy_version: PolicyVersion,
        revocation_epoch: RevocationEpoch,
        credential_expiry: SecureTimestamp,
    ) -> Self {
        Self {
            id,
            tenant,
            subject,
            scopes,
            policy_version,
            revocation_epoch,
            credential_expiry,
        }
    }

    #[must_use]
    pub const fn id(&self) -> SecurityContextId {
        self.id
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    #[must_use]
    pub const fn subject(&self) -> &SubjectId {
        &self.subject
    }

    #[must_use]
    pub const fn scopes(&self) -> &ScopeSet {
        &self.scopes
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
    pub const fn credential_expiry(&self) -> SecureTimestamp {
        self.credential_expiry
    }

    /// Projects every authenticated field into the executor's descriptive claims view.
    #[must_use]
    pub fn claims_view(&self) -> SecurityContextClaims {
        let Self {
            id,
            tenant,
            subject,
            scopes,
            policy_version,
            revocation_epoch,
            credential_expiry,
        } = self;
        SecurityContextClaims::new(
            *id,
            *tenant,
            subject.as_str().to_owned(),
            scopes
                .iter()
                .map(|scope| scope.as_str().to_owned())
                .collect(),
            policy_version.get(),
            *revocation_epoch,
            *credential_expiry,
        )
    }

    /// Compares the complete claims view with this authenticated context.
    #[must_use]
    pub fn claims_match(&self, claims: &SecurityContextClaims) -> bool {
        let Self {
            id,
            tenant,
            subject,
            scopes,
            policy_version,
            revocation_epoch,
            credential_expiry,
        } = self;
        *id == claims.id()
            && *tenant == claims.tenant()
            && subject.as_str() == claims.subject()
            && scopes
                .iter()
                .map(|scope| scope.as_str())
                .eq(claims.scopes().iter().map(String::as_str))
            && policy_version.get() == claims.policy_version()
            && *revocation_epoch == claims.revocation_epoch()
            && *credential_expiry == claims.credential_expiry()
    }

    /// The same credential re-evaluated at a policy version that has since been published.
    ///
    /// Everything except the version is carried over unchanged, because everything except the
    /// version *is* the credential and this crate does not issue credentials.
    pub(crate) fn re_evaluated_at(&self, policy_version: PolicyVersion) -> Self {
        Self {
            policy_version,
            ..self.clone()
        }
    }

    /// The name of the first field in which `candidate` differs from this context, or nothing.
    ///
    /// Destructured rather than compared field by field on purpose. A field added to
    /// `SecurityContext` does not compile until it is named here, so what this function covers is
    /// the whole struct by construction — not whichever fields somebody remembered to list. That
    /// is the difference between closing four holes and closing the class.
    pub(crate) fn first_difference(&self, candidate: &Self) -> Option<&'static str> {
        let Self {
            id,
            tenant,
            subject,
            scopes,
            policy_version,
            revocation_epoch,
            credential_expiry,
        } = candidate;
        if *scopes != self.scopes {
            return Some("scopes");
        }
        if *credential_expiry != self.credential_expiry {
            return Some("credential expiry");
        }
        if *subject != self.subject {
            return Some("subject");
        }
        if *tenant != self.tenant {
            return Some("tenant");
        }
        if *policy_version != self.policy_version {
            return Some("policy version");
        }
        if *revocation_epoch != self.revocation_epoch {
            return Some("revocation epoch");
        }
        // Last, because it cannot get here: `readmit` looks the record up **by** the candidate's
        // own identity, so the identity is pinned by the lookup rather than by a comparison.
        // `readmit_refuses_a_candidate_that_differs_in_any_field_of_the_credential` covers it from
        // the other side — a different identity resolves to a different context, or to none.
        if *id != self.id {
            return Some("identity");
        }
        None
    }

    /// Whether this context holds every scope an operation kind requires.
    pub fn admits(&self, operation: AuthorizedOperationKind) -> SecurityResult<()> {
        for scope in operation.required_scopes() {
            if !self.scopes.holds(*scope) {
                return Err(SecurityRefusal::ScopeMissing {
                    context: self.id,
                    operation,
                    scope: scope.as_str(),
                });
            }
        }
        Ok(())
    }

    /// Whether a resource of `class` belonging to `owner` may be resolved by this context.
    ///
    /// Both halves of chapter 33's sentence, in one call: the scope the class requires, then the
    /// tenant that owns the instance. It takes the owner rather than a boolean, so a caller cannot
    /// pass the answer it wanted, and it takes the class rather than a free string, so a caller
    /// cannot resolve a remote resource under a model's permission.
    pub fn resolve(&self, owner: TenantId, class: ResourceClass) -> SecurityResult<()> {
        let scope = class.required_scope();
        if !self.scopes.holds(scope) {
            return Err(SecurityRefusal::ScopeMissingForResource {
                context: self.id,
                class,
                scope: scope.as_str(),
            });
        }
        if owner != self.tenant {
            return Err(SecurityRefusal::NotOwned {
                resource: class.as_str(),
            });
        }
        Ok(())
    }

    /// The same resolution, named by the resource's own word.
    ///
    /// A name this build does not know is a refusal, not an ownership-only check: an unrecognised
    /// resource class has no scope, and a resolution with no scope is the hole this function used
    /// to be.
    pub fn owns(&self, owner: TenantId, resource: &'static str) -> SecurityResult<()> {
        let Some(class) = ResourceClass::named(resource) else {
            return Err(SecurityRefusal::NotOwned { resource });
        };
        self.resolve(owner, class)
    }
}
