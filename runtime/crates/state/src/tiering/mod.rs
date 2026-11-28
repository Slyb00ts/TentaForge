// =============================================================================
// File: mod.rs
// Description: Where a state's blocks physically are, who may move them, and what it means to say a
//              write survived a restart.
// Example: writeback.publish(&store, &placement)?
// =============================================================================

//! `TF-P02-012` gave state an identity and a version, `TF-P02-013` gave it an encoding and a
//! lineage. Neither says where the bytes are. This module does, and it is fail-closed throughout,
//! because a mistake in this layer is a silent loss or a silent leak rather than an error.
//!
//! ## What lives here and what already lived in `tenta-memory`
//!
//! `TF-P02-006` built the memory side of chapter 17.4 and this module does not rebuild it. Tiers,
//! their capabilities and the policy over them, the residency state machine and its transition
//! table, placements, replica identities, generations and the eviction-backing rule are
//! `tenta-memory`'s and are used from here. What this module adds is the *state* side: the
//! representation manifest and its per-block replica-set Merkle root, the ordered writeback
//! protocol, the local persistent tier with its write-ahead log, the AEAD envelope and the
//! associated data it binds, and the garbage collector's reference classes.
//!
//! ## Three rules that shape every file here
//!
//! **The reversible party moves first and the irreversible party moves last.** Every operation in
//! this module is a two-party transaction with no shared commit protocol: on one side bookkeeping
//! this process owns — a map, a phase, a journal generation held in memory — which is cheap and can
//! be given back; on the other a medium, which is expensive and cannot. Whichever side can be undone
//! goes first, so that the side that cannot is the one that decides. That is why
//! [`gc::GarbageCollector::delete`] removes the objects before the entry that names them, why
//! [`writeback::WritebackRequest::publish`] is the last step and the only one that changes what a
//! reader sees, and why nothing that can refuse stands behind
//! [`aead::PersistentNonceRegistry::issue`]. The mirror of the rule is the defect it exists to stop:
//! **a mutation made before the confirmation that allows it, with nothing that undoes it.** The
//! first question about a new operation is therefore not "what cleans up" but "can the mutation move
//! behind the check that refuses" — and only when the check reads what the mutation produced does an
//! unwind belong, infallible by signature, because one that could refuse would have to choose
//! between hiding its own failure and reporting it in place of the one that stopped the operation.
//!
//! **Nothing enforces this rule.** No type expresses it and no test can: a sweep can prove an unwind
//! exists and cannot refuse — `tiering_tests` has three that do — but "exists" is not "on the right
//! side". A guard type says *you did not forget*; it does not say *which way round*. Rust has no
//! effect system, so a signature cannot distinguish a method that reached a medium from one that
//! computed a digest, and the compiler will accept either order of any pair here. The rule is
//! written down because writing it down is the only enforcement available, and because it is what
//! tells the author of the next operation which order is correct before anything can catch them
//! being wrong. It was recovered the expensive way, from seven instances across two crates.
//!
//! **Durability is proved, never inferred.** Not from a write returning `Ok`, not from a file being
//! present, not from a transport acknowledging. A block is `Clean` when there is an atomically
//! published manifest and a proof for the exact payload set, and [`persistent`] is where that is a
//! sequence with a recovery for every point it can be interrupted at.
//!
//! **Confidentiality rests on the key.** `discard` is an operational hint about free space and this
//! module has no path that turns one into a proof of deletion. What makes data unreadable is
//! destroying the key, and [`aead::KeyRing::crypto_erase`] is the audited decision that does it.

pub mod aead;
pub mod corrupt;
pub mod exclusion;
pub mod gc;
pub mod manifest;
pub mod persistent;
pub mod writeback;

pub use aead::{
    KeyHold, KeyHolds, KeyId, KeyRing, KeyState, KeyVersion, Nonce, NonceRegistry,
    PersistentKeyRing, PersistentNonceRegistry, StateAeadAad, StateAeadCipher, StateAeadEnvelope,
};
pub use corrupt::{CorruptRecovery, corrupt_and_recover, is_corruption};
pub use exclusion::{ExclusionBoundary, ExclusiveNameMedium, GenerationJournal};
pub use gc::{GarbageCollector, ReferenceClass, ReferenceCounts, TrackedObjectSet};
pub use manifest::{
    DeterministicRecomputeDescriptor, StateBlockManifestEntry, StateRepresentationManifest,
};
pub use persistent::{
    BlockStore, DurabilityLedger, DurabilityProof, FileBlockStore, PersistentTier,
    PublishedManifest, RecordingStore, WalRecord, WalStep,
};
pub use writeback::{SealedSnapshot, WritebackOutcome, WritebackPhase, WritebackRequest};
