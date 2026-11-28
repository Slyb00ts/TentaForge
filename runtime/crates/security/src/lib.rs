// =============================================================================
// File: lib.rs
// Description: Who may do what, once, until when — and the store that consumes the permission.
// Example: let token = authority.admit(&clock, request)?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! Chapter 33 asks for authorization with **live** semantics, not snapshot isolation, and almost
//! everything here follows from taking that literally.
//!
//! **A decision is recomputed, never remembered.** [`context::SecurityContext`] carries the policy
//! version and revocation epoch it was admitted under so a later check can notice they moved — not
//! so the check can be skipped. There is no cache of decisions and no entry point that takes a
//! policy version as an argument.
//!
//! **Admission and revocation are one order.** Both take an index from one counter in
//! [`authority::AuthorizationStateMachine`], under one lock, so "before the revocation" and "after
//! the revocation" is a comparison of two numbers. Work admitted before drains and is re-checked;
//! an attempt linearising after sees the new epoch and is refused.
//!
//! **A permission is linear.** [`admission::AdmissionBinding`] has no `Clone`, no `Copy`, and every
//! contract takes it by value. One authorisation cannot cover two operations, and the compiler is
//! what says so.
//!
//! **Not knowing is a denial.** An unreachable policy source and a machine with no secure clock both
//! refuse — for new work and for recovery alike.
//!
//! ## What this crate is not
//!
//! `ARCH-SECURITY` is much wider than this card. Not here, and named so nobody assumes otherwise:
//! state encryption at rest, AEAD envelopes, nonce allocation and key lifecycle (`TF-P02-014`);
//! egress and SSRF policy for remote resources; trust classes and signature allowlists for
//! executable artifacts (`tenta-kernels` holds part of that); the sandboxed converter process
//! itself; rate limiting and quota; authentication and credential issuance. What is here is the
//! authorization contract the rest of wave F4 consumes.
//!
//! ## One type rule, with a compilation that must fail
//!
//! An admission is consumed, not copied:
//!
//! ```compile_fail
//! use tenta_security::AdmissionBinding;
//!
//! fn requires_clone<T: Clone>(_value: &T) {}
//!
//! fn share(binding: &AdmissionBinding) {
//!     requires_clone(binding);
//! }
//! ```
//!
//! And it cannot cover two operations, because presenting it to the first one moves it:
//!
//! ```compile_fail
//! use tenta_security::{
//!     AdmissionBinding, AuthorizationStateMachine, OperationIntent, OperationStore, SecureClock,
//! };
//!
//! fn twice(
//!     store: &mut OperationStore,
//!     binding: AdmissionBinding,
//!     intent: OperationIntent,
//!     authority: &AuthorizationStateMachine,
//!     clock: &dyn SecureClock,
//! ) -> Result<(), Box<dyn std::error::Error>> {
//!     store.consume(binding, intent.clone(), authority, clock)?;
//!     store.consume(binding, intent, authority, clock)?;
//!     Ok(())
//! }
//! ```

pub mod administrative;
pub mod admission;
pub mod audit;
pub mod authority;
pub mod canonical;
pub mod checkpoint;
pub mod context;
pub mod error;
pub mod isolation;
pub mod journal;
pub mod maintenance;
pub mod memory;
pub mod operation;
pub mod store;

#[cfg(test)]
mod tests;

pub use administrative::{ReclaimBody, ReclaimedResource, authorize_reclaim};
pub use admission::{
    AbandonedAdmissions, AdmissionBinding, AdmissionSubject, AuthorizationLogIndex, AuthorizedBody,
    WorkAdmissionId, payload_hash,
};
pub use audit::{AuditAction, AuditRecord, AuditSink, Decision, RecordingAudit, ResourceDecision};
pub use authority::{
    AdmissionRequest, AdmittedAttempt, AuthorizationStateMachine, IssuedAdmission,
    LiveAuthorization,
};
pub use canonical::CanonicalWriter;
pub use checkpoint::{CheckpointFormat, ConversionAllowlist};
pub use context::{PolicyVersion, ResourceClass, Scope, ScopeSet, SecurityContext, SubjectId};
pub use error::{SecurityRefusal, SecurityResult};
pub use isolation::{CrossTenantBatching, ManagedExecutionBindings, admit_isolation};
pub use journal::{
    AuthorityLedger, AuthorityLedgerHeader, AuthorityRecord, ConsumptionJournal, ConsumptionRecord,
    FileAuthorityLedger, FileConsumptionJournal, PublishedAuthority,
};
pub use maintenance::{AuthorizedMaintenance, TransitionAuthorization};
pub use memory::{TenantBufferPool, TenantNamespace};
pub use operation::{AuthoritativeStore, AuthorizedOperationKind};
pub use store::{
    AdmissionIdentity, AttemptKeyMatch, AttemptOutcome, BackendAttribution, InFlightStanding,
    OperationIntent, OperationStore, resolve_attempt,
};

// The identities and the trust vocabulary are `tenta-core-types`'. A context that carried its own
// idea of a tenant would be a second tenant identity, which is the shape this tree keeps finding.
pub use tenta_core_types::{
    NoSecureClock, ProvisionedClock, RevocationEpoch, SecureClock, SecureTimestamp,
    SecurityContextId, TenantId,
};
// The isolation mode an adapter declares is `tenta-device`'s. This crate decides *with* it; it does
// not hold a second copy of it.
pub use tenta_device::isolation::{ExecutionIsolationCapabilities, ExecutionIsolationMode};
