// =============================================================================
// File: lib.rs
// Description: The step commit: one transaction per stateful step, and the store that is its only
//              authority.
// Example: coordinator.commit(&mut store, draft, descriptor)?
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

//! Chapter 21.2 says every step that changes a request's logical state is one transaction, and that
//! after a failure a partly executed one is discarded whole. Everything here follows from taking
//! that literally.
//!
//! **One envelope.** [`commit::StepCommit`] is the same shape for decode, chunked prefill, a solver
//! step and maintenance. What differs between them is a payload, and what each payload may carry is
//! [`payload::PayloadVariant::rules`] — one table, read by the verifier and restated nowhere.
//!
//! **Two stages, two types.** Sealing produces a well-formed commit: lists canonically ordered, no
//! state named twice, a checksum over the whole body but itself. Verifying produces a
//! [`verify::VerifiedStepCommit`]: an anchor that names the head that exists, a durability class
//! that is the one pinned at admission, an expected publication list that is bit-for-bit the
//! durable submission intent. [`store::StepCommitStore::commit`] takes the second and not the
//! first, so there is no path that writes an unverified commit.
//!
//! **One store.** The head, the logical versions, the outbox, the acknowledgement cursor and the
//! durability class are all in [`store::StepCommitStore`], and its operations are whole
//! transactions. There is no `begin`, no handle to a half-open transaction, and therefore no way to
//! express a transaction spread across two stores — which chapter 21.2 forbids.
//!
//! **One commit point.** [`store::CommitStep::SEQUENCE`] is the order the write-ahead store writes
//! in, and [`store::CommitStep::PublishHead`] is the point after which the new head is the head.
//! Every step is a medium operation, so a medium that stops at operation *n* stops the sequence
//! there; reopening the store then shows the old head or the new one, and never a mixture, because
//! nothing is reachable except through the head.
//!
//! ## What this card does not own
//!
//! Slot binding, `BatchIndexBinding` and the request-slot lease belong to `TF-P02-017`. The
//! admission and revocation machine belongs to `TF-P02-018`: [`identity::AdmissionBinding`] is
//! opaque here and the one property enforced is that it is linear — no `Clone`, no `Copy`, moved
//! into the commit it authorises. The outbox dispatch loop and the client acknowledgement belong to
//! `TF-P02-019`. Representations, manifests and tiers come from `TF-P02-012` and `TF-P02-014`.
//! `DurableReplicated` exists as a typed contract and a refusal; the replicated machine is
//! `TF-P02-027`'s.
//!
//! ## One type rule, with a compilation that must fail
//!
//! An authorisation is consumed, not copied. There is no way to put one binding on two commits:
//!
//! ```compile_fail
//! use tenta_request_runtime::identity::AdmissionBinding;
//!
//! fn two_commits(binding: AdmissionBinding) -> (AdmissionBinding, AdmissionBinding) {
//!     let first = binding;
//!     let second = binding;
//!     (first, second)
//! }
//! ```

pub mod address;
pub mod canonical;
pub mod commit;
pub mod consumption;
pub mod coordinator;
pub mod detokenize;
pub mod dispatch;
pub mod durability;
pub mod error;
pub mod flow;
pub mod identity;
pub mod intake;
pub mod journal;
pub mod outbox;
pub mod payload;
pub mod publication;
pub mod reservation;
pub mod resume;
pub mod safe_point;
pub mod sample;
pub mod step;
pub mod store;
pub mod stub;
pub mod submission;
pub mod verify;

pub mod p01;

#[cfg(test)]
mod flow_tests;
#[cfg(test)]
mod tests;

pub use address::{ContentAddressed, address_of, addresses};
pub use commit::{CommittedSafePoint, StepCommit, StepCommitDraft};
pub use consumption::{AdmissionConsumption, ConsumedAdmission, ProcessLocalConsumptionJournal};
pub use coordinator::StepCommitCoordinator;
pub use detokenize::{StopReason, StreamingDetokenizer, TokenPiece};
pub use dispatch::{
    Delivery, DeliveryOutcome, OutboxDispatcher, OutputTransport, ParsedToolCall,
    RecordingTransport,
};
pub use durability::{
    ConsentOrigin, DurabilityDowngradeConsent, DurabilityTransitionCommit,
    DurabilityTransitionDirection, FullRequestCheckpoint, StepDurabilityClass,
};
pub use error::{StepCommitRefusal, StepCommitResult, VariantSubject};
pub use flow::{AccountingRecord, FlowOutcome, FlowSetup, RequestFlow};
pub use identity::{
    AdmissionBinding, DurabilitySlaVersion, OutputSequence, StatefulWorkloadKind, StepCommitAnchor,
    StepCommitId, TokenId,
};
pub use intake::{
    AcceptedRequest, CacheOutcome, GenerationParameters, PinnedVersions, PrefixCache,
    PromptWindowPolicy, SemanticFingerprint,
};
pub use outbox::{
    ArtifactOutboxFragment, OutputAckCursor, OutputFragment, StepOutboxRecord, StepOutputFragment,
};
pub use payload::{
    DecodeStepPayload, FlushStepPayload, ListRule, ListSubject, OutputRule, PayloadRules,
    PayloadVariant, PrefillChunkPayload, SolverStepPayload, StateMaintenancePayload,
    StepCommitPayload, StepPositionAdvance,
};
pub use publication::{
    CommittedStatePublication, RecoveryRecordKind, ReplayDescriptor, StatePublicationContract,
    StateRecoveryRecord,
};
pub use reservation::{Reservation, ReservationKind, ReservationSet};
pub use resume::{CanonicalResumeDescriptor, Checkpoint, CheckpointKind, ResumeCheckpointPayload};
pub use sample::{
    OutputTransformStep, RowPick, SamplingRecord, SelectionInput, StepLogits, TokenSelection,
};
pub use step::{FlowRecorder, FlowScope, FlowStep};
pub use store::{
    CommitStep, InMemoryStepCommitStore, PromptGeometry, RequestRecord, StepCommitReceipt,
    StepCommitStore, WAL_SCHEMA_VERSION, WalStepCommitStore,
};
pub use stub::{
    FlowBackend, StubBackend, StubModel, StubVerification, StubVocabulary, VerifiedProposal,
};
pub use submission::{
    AllocationKey, AllocationState, AttemptKey, IntentState, LeaseReleaseEvidence, NoDispatchProof,
    PreparedStepContext, ResolvedStateSnapshot, ResolverAllocationRecord, ResolverStep,
    StatePrecondition, SubmissionIntentRecord, SubmissionJournal,
};
pub use tenta_core_types::ContentAddress;
pub use verify::{HeadRecord, RequestView, SubmissionIntent, VerifiedStepCommit, verify};

// The P01 surface, unchanged, so `crates/model-runtime/`'s example compiles against exactly what it
// was written against. What moved is everything underneath it — see `p01`.
pub use p01::{MAX_OUTPUT_BYTES, PreparedStep, RequestRuntime, RuntimeError};
