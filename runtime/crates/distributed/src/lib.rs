// =============================================================================
// File: lib.rs
// Description: The handoff: how one live request changes owner and leaves exactly one owner behind.
// Example: let published = ownership.publish(publication, &expected, &authority, &clock, &group)?;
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

//! Chapter 29's ten-step protocol, and chapter 30's failure model around it. Moving the ownership
//! of a live request is the hardest operation in this system: at every point where it can be
//! interrupted it has to leave **exactly one owner** and lose no unacknowledged output.
//!
//! ## Four rules, each of them a test rather than a paragraph
//!
//! **`Quiescing` and `Fenced` are two states.** `Quiescing` refuses new steps and lets one
//! already-admitted final commit finish, so it is *not* evidence that no writer remains —
//! [`epoch::HandoffEpochMachine::check_no_writers`] refuses in it, by name. Only a **durable** fence
//! closes the final delta, and the durability is read back off the medium rather than believed from
//! a field.
//!
//! **Two operations, two tokens.** The import consumes an `AuthorizedOperationKind::StateImport`
//! and the publication consumes an `AuthorizedOperationKind::HandoffPublish`. They are separate
//! operations in separate authoritative stores, and `AdmissionBinding` is not `Clone`, so one token
//! cannot cover both — the compiler says so before a test does.
//!
//! **The import is durable before the compare-and-swap.** [`import::ImportStep::SEQUENCE`] writes
//! the body, the payloads and the proof, crosses two barriers, spends the token and only then
//! publishes the head. A target that won a CAS and then failed to install would own state it cannot
//! serve, so the order is the other way round and the tests interrupt every step of it against a
//! directory that is then **reopened**.
//!
//! **Nothing off the wire is trusted.** [`wire`] checks every length, offset and count against a
//! declared bound before anything is reserved, does checked arithmetic, puts every identity through
//! a constructor that refuses zero, and has no `unwrap`. An unknown tag, an unknown wire version
//! and a trailing byte are refusals.
//!
//! ## The collocated mode is the same protocol
//!
//! On one node the handoff epoch degenerates to a local publication with no network transfer, and
//! chapter 29 says the protocol stays semantically identical. So [`coordinator::HandoffMode`]
//! changes only which [`coordinator::DeltaChannel`] the bytes go through: the same encoder, the
//! same bounded decoder, the same verification, the same two tokens, the same CAS.
//!
//! ## What this crate is not
//!
//! It is not a replicated control plane. Chapter 28 requires the ownership state to live in a
//! replicated store with strong consistency; [`ownership::OwnershipStore`] is one local medium,
//! which makes the compare-and-swap atomic and durable **on one directory** and no more. Since
//! 2026-08-22 that sentence means what it says: the compare is taken on the medium by
//! [`exclusion::ExclusiveRecordMedium::install_exclusive`], so two processes on one directory are
//! excluded and not merely two threads sharing one store. Two directories are still two
//! authorities. The limitation is stated on the type, in [`exclusion`] with the mechanism's failure
//! modes, and in this card's evidence, and choosing a replicated store is a decision of its own.
//!
//! It is not the `StepCommit` contract: `TF-P02-016` owns `StepCommit`, `StepCommitStore`,
//! `CommittedSafePoint` and the durability classes, and this crate consumes them. It is not the
//! transport: `TF-P02-025` owns fencing, checksums and idempotency keys, and
//! [`epoch::HandoffEpochMachine::check_old_epoch_act`] asks `ControlGate::check_not_fenced` rather than
//! deciding again. It is not collectives: `TF-P02-026` owns the communicator and the membership
//! epoch, and the owner CAS asks the communicator whether the proposed owner is a member.
//!
//! ## One type rule, with a compilation that must fail
//!
//! One authorisation cannot cover both handoff operations, because presenting it to the first one
//! moves it:
//!
//! ```compile_fail
//! use tenta_distributed::import::HandoffImportStore;
//! use tenta_security::AdmissionBinding;
//!
//! fn twice(token: AdmissionBinding) -> (AdmissionBinding, AdmissionBinding) {
//!     let import = token;
//!     let publish = token;
//!     (import, publish)
//! }
//! ```

mod canonical;

pub mod body;
pub mod claims;
pub mod coordinator;
pub mod epoch;
pub mod error;
pub mod exclusion;
pub mod gc;
pub mod head;
pub mod identity;
pub mod import;
pub mod outbox;
pub mod ownership;
pub mod retransmit;
pub mod verify;
pub mod versions;
pub mod wire;

#[cfg(test)]
mod fixture;
#[cfg(test)]
mod tests;

pub use body::{
    HandoffDurabilityProof, HandoffImportBody, HandoffImportBodyDraft, HandoffImportCommit,
    QuorumCertificate,
};
pub use claims::ImmutableHandoffClaims;
pub use coordinator::{CollocatedChannel, DeltaChannel, HandoffCoordinator, HandoffMode};
pub use epoch::{HandoffEpochMachine, HandoffPhase, OldEpochAct};
pub use error::{HandoffComponent, HandoffError, HandoffErrorKind, HandoffResult};
pub use exclusion::{DirectoryRecords, ExclusiveInstall, ExclusiveRecordMedium};
pub use head::{CanonicalSourceHead, ImportedStepHead, ResumeChainLink, TransferredResumeChain};
pub use identity::{
    DurabilityDomainId, DurableStoreId, HandoffDurabilityProofId, HandoffEpoch,
    HandoffImportCommitId,
};
pub use import::{HandoffImportStore, ImportReceipt, ImportStep, StagedImport, StateImportPayload};
pub use outbox::{HandoffOutboxRecord, PendingOutboxRecordRef, PendingUnackedOutbox};
pub use ownership::{
    DistributedOwnerRecord, HandoffPublishRequest, OwnershipStore, PublishedOwner,
};
pub use retransmit::OutboxRetransmitter;
pub use verify::{HandoffVerificationInput, MaterializedState, VerifiedHandoff, verify};
pub use versions::{
    StateRepresentationActivationEntry, StateRepresentationActivationSet, StateVersionSet,
    StateVersionSetEntry,
};
pub use wire::{HandoffDelta, decode_delta, encode_delta};
