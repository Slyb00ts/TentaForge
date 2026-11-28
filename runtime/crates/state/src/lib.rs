// =============================================================================
// File: lib.rs
// Description: The State Runtime: who owns logical state, how a version becomes published, and what
//              a backend is allowed to do with the bytes underneath.
// Example: let handle = runtime.create(creation)?;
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

//! Chapter 17 opens with one sentence — request state is logical and independent of the backend's
//! layout — and everything here follows from taking it literally.
//!
//! **One owner.** The global [`runtime::StateRuntime`] is the only thing that creates, forks,
//! versions, publishes and releases a [`handle::LogicalStateHandle`]. That is structural rather than
//! remembered: the handle's constructor is `pub(crate)` and lives in a module a backend cannot be,
//! and no method of [`backend::StateRepresentationBackend`] returns a published version or builds a
//! handle. A test reads the backend module's source and fails if either stops being true.
//!
//! **One publication point.** A version becomes published through
//! [`publisher::VersionPublisher::compare_and_publish`] and nowhere else. The comparison and the
//! write happen under one lock, so a reader sees the whole old version or the whole new one. For
//! request state chapter 21.2 makes that publication the same `StepCommitStore` entry as the step
//! commit; `TF-P02-016` replaces the implementation without touching a call site.
//!
//! **Three conditions on a write.** `append` needs an expected version, a live single-writer lease
//! and a matching writer epoch, and each is refused by name. The third is the one that is easy to
//! omit and the one that matters after a fence: a fenced writer's expected version is still
//! correct, because it is the writer that is stale rather than the number it is holding. It is also
//! the one that cannot be checked once and left: the physical write happens outside every lock, so
//! the epoch is compared *again* against the live lease ledger in the same critical section as the
//! compare-and-swap. A version-only swap accepts the writer a fence has just replaced.
//!
//! And the write is *staged* until that second comparison has been made. A backend's `stage_append`
//! moves bytes without changing what a representation holds or where it ends; `commit_append` does
//! that, inside the same critical section, after the swap has won. Refusing a writer whose write had
//! already landed left the representation one append past the version the runtime held — a refusal
//! for the fenced writer and a state nobody could append to afterwards, including the owner the
//! fence installed.
//!
//! **Location is not meaning.** An exact relocation moves blocks and advances a
//! `RepresentationGeneration`. It does not touch the version or the lineage, and nothing that reads
//! the state's meaning reads the generation.
//!
//! ## What this card does not own
//!
//! Encoding semantics, transcode error contracts and numerical lineage are `TF-P02-013`'s; tiers,
//! replicas, manifests and durability are `TF-P02-014`'s; radix and prefix caching are
//! `TF-P02-015`'s. `TF-P02-012` carried their identities as two opaque newtypes in `identity`;
//! `TF-P02-013` replaced both with real values, so the map's identity is now its own Merkle root
//! ([`encoding::ResolvedStateEncodingMap::root`]) and the lineage's is
//! [`encoding::NumericalLineageRoot`]. The link that used to stand here named
//! `identity::ResolvedEncodingMapId`, which was deleted rather than renamed and exists nowhere in
//! the workspace.
//!
//! ## Two type rules, each with a compilation that must fail
//!
//! A logical handle cannot be assembled by anything that is not the runtime. The fields are private
//! and the constructor is `pub(crate)`:
//!
//! ```compile_fail
//! use tenta_state::handle::LogicalStateHandle;
//! use tenta_core_types::StateVersion;
//!
//! fn forge(handle: &LogicalStateHandle) -> LogicalStateHandle {
//!     LogicalStateHandle::new(
//!         handle.id(),
//!         handle.tenant(),
//!         handle.security_scope(),
//!         handle.model(),
//!         handle.request(),
//!         handle.kind(),
//!         handle.logical_range(),
//!         StateVersion::from_raw(999),
//!     )
//! }
//! ```
//!
//! A read lease cannot be built beside the ledger that issued it:
//!
//! ```compile_fail
//! use tenta_state::lease::{StateReadLease, StateReadLeaseId};
//!
//! fn claim(id: StateReadLeaseId) -> StateReadLease {
//!     StateReadLease { id, ..todo!() }
//! }
//! ```
//!
//! An association receipt cannot be cloned outside the confirmation call:
//!
//! ```compile_fail
//! use tenta_state::StateAssociationReceipt;
//!
//! fn clone_receipt(receipt: StateAssociationReceipt) {
//!     let _ = receipt.clone();
//! }
//! ```
//!
//! It also cannot be copied into a second use:
//!
//! ```compile_fail
//! use tenta_state::StateAssociationReceipt;
//!
//! fn copy_receipt(receipt: StateAssociationReceipt) {
//!     let _ = (receipt, receipt);
//! }
//! ```
//!
//! ## Nonce reuse, as two compilations that must fail
//!
//! Chapter 33: a nonce is unique in a key's domain and is allocated crash-safely without reuse. The
//! card states it as a property of the types rather than of discipline, and these are the two halves
//! of it. A caller cannot pick a nonce, because [`tiering::aead::Nonce`]'s field is private and it
//! has no public constructor:
//!
//! ```compile_fail
//! use tenta_state::tiering::aead::Nonce;
//!
//! fn pick() -> Nonce {
//!     Nonce(1)
//! }
//! ```
//!
//! And a nonce the registry issued cannot be used for a second seal, because
//! [`tiering::aead::IssuedNonce`] is neither `Clone` nor `Copy` and
//! [`tiering::aead::StateAeadCipher::seal`] takes it by value:
//!
//! ```compile_fail
//! use tenta_core_types::ContentHash;
//! use tenta_state::tiering::aead::{IssuedNonce, KeyId, KeyVersion, StateAeadCipher};
//!
//! fn seal_twice(
//!     cipher: &dyn StateAeadCipher,
//!     key: KeyId,
//!     version: KeyVersion,
//!     nonce: IssuedNonce,
//!     aad: &ContentHash,
//!     plaintext: &[u8],
//! ) {
//!     let _ = cipher.seal(key, version, nonce, aad, plaintext);
//!     let _ = cipher.seal(key, version, nonce, aad, plaintext);
//! }
//! ```

pub mod backend;
pub mod binding;
mod canonical;
pub mod encoding;
pub mod error;
pub mod handle;
pub mod identity;
pub mod kind;
pub mod lease;
pub mod migration;
pub mod p01;
pub mod publisher;
pub mod representation;
pub mod runtime;
pub mod tiering;
pub mod transcode;
pub mod window;

#[cfg(any(test, feature = "fixture"))]
pub mod fixture;
#[cfg(any(test, feature = "fixture"))]
pub mod harness;

#[cfg(test)]
mod encoding_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tiering_tests;

pub use backend::{
    CheckpointPoint, ReleaseTicket, RepresentationCheckpoint, RepresentationUpdateTicket,
    StateAbiVersion, StateAppend, StateBackendCapabilities, StateBinding, StateBindingRequest,
    StateExportTicket, StateImport, StateRepresentationBackend, StateRepresentationHandle,
    StateRepresentationSpec,
};
pub use binding::{
    BindingAssociationHolder, BoundState, MAX_BINDING_ASSOCIATIONS, PreparedAssociationSet,
    RequestSlotProjection, ResolvedSubmit, StateAssociationClaim, StateAssociationReceipt,
};
pub use encoding::{
    ErrorBudget, ErrorUnit, ExactBackingEvidence, NumericalLineage, NumericalLineageRoot,
    NumericalRepresentationTransition, ResolvedStateEncodingMap, StateBlockObjectSet,
    StateEncodingInstance, StateEncodingInstanceManifest, StateEncodingPolicy,
    StateEncodingProfile, StateEncodingProfileRef, StateEncodingProfileRegistry,
    StateEncodingSchema, StateErrorContract, StateErrorContractId, StateNumericalFingerprint,
    TransitionActivation,
};
pub use error::{BackendOperation, MigrationPhase, StateRefusal, StateResult, VerificationSubject};
pub use handle::LogicalStateHandle;
pub use identity::{
    ModelVersionId, SafePointId, SecurityScopeId, StateId, StateRange, StateTypeId,
};
pub use kind::{RegisteredSemantic, StateKind, StateSemanticRegistry};
pub use lease::{StateLeaseLedger, StateReadLease, StateReadLeaseId, StateWriterLease};
pub use migration::{Migration, MigrationOutcome, MigrationVerification, SourceReleasePolicy};
pub use publisher::{InMemoryVersionStore, PublicationRecord, VersionPublisher};
pub use representation::{
    PhysicalBlockRef, RepresentationDescription, RepresentationRegistry, StateLayout,
    StateRepresentation,
};
pub use runtime::{StateCreation, StateRuntime};
pub use transcode::{
    ResolvedTranscodeExactness, StateEncodingNode, StateTranscodeEdge, StateTranscodeGraph,
    TranscodeEdgeKind, TranscodePlan,
};
pub use window::{CompressionSpec, ContextWindowPolicy, LayerWindowPolicies, WindowShift};

// The P01 surface, unchanged, so `runtime/crates/request-runtime/` compiles against exactly what it
// was written against. What moved is everything underneath it — see `p01`.
pub use p01::{
    MAX_PUBLICATION_BYTES, PreparedState, Publication, PublicationKind, SecurityScope, StateAnchor,
    StateError, StateStore, StepKind,
};

/// The version of the state contract this crate implements.
///
/// A backend declares the version it was built against and a mismatch is refused at registration.
///
/// It is separate from [`StateAbiVersion`], which is what an *export* targets: this one is what a
/// backend implements, and the two move for different reasons. The sentence here used to name
/// `tenta-device`'s `StateAbiVersion` — **`tenta-device` defines no such type**, and naming the
/// wrong neighbour meant it failed to name the real one: `tenta-kernels` also declares a
/// `StateAbiVersion`, with a validating constructor and a `matches()` this one does not have. That
/// duplication is recorded on the duplicate allowlist and owned by `TF-P02-030`.
pub const STATE_CONTRACT_VERSION: u32 = 1;
