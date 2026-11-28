// =============================================================================
// File: p01.rs
// Description: The scope-bound store TF-P01-015 left, now standing on the versioned runtime. Same
//              surface, same behaviour, different machinery underneath.
// Example: StateStore::new().create(SecurityScope::new(1, 7))
// =============================================================================

//! `TF-P01-015` needed a store that could hold one request's publications and move an anchor
//! forward atomically. It got one, and `runtime/crates/request-runtime/` was written against it.
//! This card does not delete that surface — it moves it onto the types the rest of the wave is
//! built on, so there is one version machine rather than two.
//!
//! What is the same: every method, every error, every observable answer. `request-runtime`'s tests
//! were not touched and the frozen tokens do not move.
//!
//! What is different underneath: an anchor is a [`tenta_core_types::StateVersion`], a commit is a
//! compare-and-swap through [`crate::publisher::VersionPublisher`], and the store holds a real
//! [`crate::handle::LogicalStateHandle`] per scope. The stale-anchor refusal that used to be an
//! equality check on a field is now the CAS refusing, which is the same answer arrived at the way
//! the rest of the runtime arrives at it.
//!
//! One behaviour is new and it is a refusal: a scope with a zero tenant or a zero request is
//! rejected. Zero is the vacant slot everywhere else in this tree, `TenantId` and `RequestId` have
//! always refused it, and the P01 store was the one place it could be used. Nothing in the tree
//! passes zero — `request-runtime` uses `(7, 11)` and `(8, 11)` — so no observable behaviour of any
//! caller changes, but the store no longer accepts an identity the rest of the runtime would not.

use crate::identity::{ModelVersionId, SecurityScopeId};
use crate::kind::StateKind;
use crate::publisher::{InMemoryVersionStore, VersionPublisher};
use crate::runtime::{StateCreation, StateRuntime};
use crate::window::{ContextWindowPolicy, LayerWindowPolicies};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;
use tenta_core_types::{RequestId, StateVersion, TenantId, WriterEpoch};

/// The largest total publication payload one step may carry.
pub const MAX_PUBLICATION_BYTES: usize = 16 * 1024 * 1024;

/// One request's scope, as P01 spelled it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SecurityScope {
    pub tenant_id: u64,
    pub request_id: u64,
}

impl SecurityScope {
    #[must_use]
    pub const fn new(tenant_id: u64, request_id: u64) -> Self {
        Self {
            tenant_id,
            request_id,
        }
    }

    /// The typed identities behind this scope, refusing zero.
    fn typed(self) -> Result<(TenantId, SecurityScopeId, RequestId), StateError> {
        let tenant = TenantId::new(self.tenant_id).map_err(|_| StateError::ZeroIdentity)?;
        let request = RequestId::new(self.request_id).map_err(|_| StateError::ZeroIdentity)?;
        let scope = SecurityScopeId::new(self.request_id).map_err(|_| StateError::ZeroIdentity)?;
        Ok((tenant, scope, request))
    }
}

/// Where a request's state is. A version, under its P01 name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateAnchor {
    pub version: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepKind {
    PrefillChunk,
    Decode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PublicationKind {
    KvCache,
    Convolution,
    Recurrent,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Publication {
    pub kind: PublicationKind,
    pub bytes: Vec<u8>,
}

/// A step that has been checked and not yet committed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedState {
    scope: SecurityScope,
    anchor: StateAnchor,
    next_anchor: StateAnchor,
    step: StepKind,
    publications: Vec<Publication>,
}

impl PreparedState {
    #[must_use]
    pub const fn scope(&self) -> SecurityScope {
        self.scope
    }

    #[must_use]
    pub const fn next_anchor(&self) -> StateAnchor {
        self.next_anchor
    }

    /// Which kind of step this is. `TF-P02-016` needs it to choose the commit payload.
    #[must_use]
    pub const fn step(&self) -> StepKind {
        self.step
    }
}

#[derive(Debug)]
struct RequestState {
    state: crate::identity::StateId,
    writer: crate::lease::StateWriterLease,
    last_step: Option<StepKind>,
    publications: BTreeMap<PublicationKind, Vec<u8>>,
}

/// The scope-bound store, over the versioned runtime.
#[derive(Debug)]
pub struct StateStore {
    runtime: StateRuntime,
    publisher: Arc<InMemoryVersionStore>,
    requests: BTreeMap<SecurityScope, RequestState>,
}

impl Default for StateStore {
    fn default() -> Self {
        Self::new()
    }
}

impl StateStore {
    #[must_use]
    pub fn new() -> Self {
        let publisher = Arc::new(InMemoryVersionStore::new());
        Self {
            runtime: StateRuntime::new(publisher.clone()),
            publisher,
            requests: BTreeMap::new(),
        }
    }

    /// The runtime underneath, for a caller that wants the versioned surface.
    #[must_use]
    pub const fn runtime(&self) -> &StateRuntime {
        &self.runtime
    }

    pub fn create(&mut self, scope: SecurityScope) -> Result<StateAnchor, StateError> {
        if self.requests.contains_key(&scope) {
            return Err(StateError::DuplicateScope);
        }
        let (tenant, security_scope, request) = scope.typed()?;
        let window = LayerWindowPolicies::uniform(ContextWindowPolicy::Full, 1)
            .map_err(|_| StateError::InvalidTransition)?;
        let handle = self
            .runtime
            .create(StateCreation {
                tenant,
                security_scope,
                model: ModelVersionId::new(1).map_err(|_| StateError::ZeroIdentity)?,
                request,
                kind: StateKind::KvCache,
                window,
            })
            .map_err(|_| StateError::DuplicateScope)?;
        let writer = self
            .runtime
            .open_writer(handle.id())
            .map_err(|_| StateError::DuplicateScope)?;
        self.requests.insert(
            scope,
            RequestState {
                state: handle.id(),
                writer,
                last_step: None,
                publications: BTreeMap::new(),
            },
        );
        Ok(StateAnchor {
            version: handle.version().get(),
        })
    }

    pub fn prepare(
        &self,
        scope: SecurityScope,
        anchor: StateAnchor,
        step: StepKind,
        publications: Vec<Publication>,
    ) -> Result<PreparedState, StateError> {
        let current = self.requests.get(&scope).ok_or(StateError::UnknownScope)?;
        let published = self
            .runtime
            .published(current.state)
            .map_err(|_| StateError::UnknownScope)?;
        if published.get() != anchor.version {
            return Err(StateError::StaleAnchor);
        }
        if (current.last_step.is_none() && step != StepKind::PrefillChunk)
            || (current.last_step.is_some() && step != StepKind::Decode)
        {
            return Err(StateError::InvalidTransition);
        }
        let mut kinds = BTreeSet::new();
        let mut total_bytes = 0usize;
        for publication in &publications {
            if !kinds.insert(publication.kind) {
                return Err(StateError::DuplicatePublication(publication.kind));
            }
            total_bytes = total_bytes
                .checked_add(publication.bytes.len())
                .ok_or(StateError::PublicationLimitExceeded)?;
            if total_bytes > MAX_PUBLICATION_BYTES {
                return Err(StateError::PublicationLimitExceeded);
            }
        }
        let next_version = anchor
            .version
            .checked_add(1)
            .ok_or(StateError::VersionExhausted)?;
        Ok(PreparedState {
            scope,
            anchor,
            next_anchor: StateAnchor {
                version: next_version,
            },
            step,
            publications,
        })
    }

    pub fn commit(&mut self, prepared: PreparedState) -> Result<StateAnchor, StateError> {
        let current = self
            .requests
            .get_mut(&prepared.scope)
            .ok_or(StateError::UnknownScope)?;
        let record = self
            .publisher
            .published(current.state)
            .map_err(|_| StateError::UnknownScope)?;
        if record.version().get() != prepared.anchor.version {
            return Err(StateError::StaleAnchor);
        }
        // The commit is the compare-and-swap. A concurrent commit of the same anchor loses it and
        // gets `StaleAnchor` — the same answer P01 gave, arrived at the way the rest of the runtime
        // arrives at it.
        let next = record.at_next_version(
            StateVersion::from_raw(prepared.next_anchor.version),
            record.range(),
            record.content().clone(),
            record.window(),
            current.writer.epoch(),
        );
        self.runtime
            .publish(
                current.state,
                record.version(),
                current.writer.epoch(),
                next,
            )
            .map_err(|_| StateError::StaleAnchor)?;
        for publication in prepared.publications {
            current
                .publications
                .insert(publication.kind, publication.bytes);
        }
        current.last_step = Some(prepared.step);
        Ok(prepared.next_anchor)
    }

    pub fn read(
        &self,
        scope: SecurityScope,
        kind: PublicationKind,
    ) -> Result<Option<&[u8]>, StateError> {
        let current = self.requests.get(&scope).ok_or(StateError::UnknownScope)?;
        Ok(current.publications.get(&kind).map(Vec::as_slice))
    }

    /// The logical state a scope's publications are made against.
    ///
    /// `TF-P02-016` needs it: a step commit names the states it published, and the P01 surface is
    /// the one place where the caller has a scope rather than a handle.
    #[must_use]
    pub fn state_id(&self, scope: SecurityScope) -> Option<crate::identity::StateId> {
        self.requests.get(&scope).map(|request| request.state)
    }

    /// The writer epoch of a scope, for a caller that wants to see the fencing surface.
    #[must_use]
    pub fn writer_epoch(&self, scope: SecurityScope) -> Option<WriterEpoch> {
        self.requests
            .get(&scope)
            .map(|request| request.writer.epoch())
    }
}

/// Every refusal of the P01 store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateError {
    UnknownScope,
    DuplicateScope,
    StaleAnchor,
    InvalidTransition,
    DuplicatePublication(PublicationKind),
    PublicationLimitExceeded,
    VersionExhausted,
    /// A scope naming a zero tenant or a zero request. New with the migration onto the versioned
    /// runtime, where zero has never been a legal identity.
    ZeroIdentity,
}

impl fmt::Display for StateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for StateError {}
