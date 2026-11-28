// =============================================================================
// File: writeback.rs
// Description: The writeback sequence, in the order chapter 17.4 gives it, ending in a
//              compare-and-swap that a loser never mistakes for a success.
// Example: request.seal(snapshot)?.reserve(tier)?.write(&mut store)?
// =============================================================================

//! The order is the contract:
//!
//! ```text
//! seal an immutable snapshot of the replica
//!   → reserve the target
//!   → write the whole object set
//!   → verify completeness, content hashes, checksum and AEAD
//!   → for a durable tier, obtain a durability proof
//!   → compare-and-swap on the exact source set generation, content generation and hash
//! ```
//!
//! A lost compare-and-swap is `Stale` or `Cancelled` and never a success. That is the difference
//! between a writeback that raced and lost — whose bytes are correct but describe a generation that
//! is gone — and one that published: the first must not mark anything `Clean`.
//!
//! Like the migration protocol in `TF-P02-012`, this is a typestate rather than a builder. A
//! builder can be finished with a field unset; a typestate cannot skip the verification step
//! because the value that comes after it only exists on the other side of it.

use crate::error::{StateRefusal, StateResult};
use crate::tiering::persistent::{BlockStore, DurabilityProof, PersistentTier};
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::ContentHash;
use tenta_device::state::StateTierKind;
use tenta_memory::{
    ContentGeneration, DurabilityClass, LogicalStateBlockId, ReplicaSetGeneration,
    StateTierCapability,
};

/// An immutable snapshot of what is being written back.
///
/// Sealed first, before anything is reserved, because everything after it is described in terms of
/// these exact bytes: the target is reserved for this size, the verification is against this hash,
/// and the compare-and-swap is on the generation these bytes came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealedSnapshot {
    block: LogicalStateBlockId,
    set_generation: ReplicaSetGeneration,
    content_generation: ContentGeneration,
    object_set_hash: ContentHash,
    objects: BTreeMap<String, Vec<u8>>,
}

impl SealedSnapshot {
    /// Seals a snapshot, refusing an empty object set.
    ///
    /// An object set with no primary is not an object set — `TF-P02-013` makes the set the unit,
    /// and a writeback of nothing would publish a `Clean` block with no bytes behind it.
    pub fn seal(
        block: LogicalStateBlockId,
        set_generation: ReplicaSetGeneration,
        content_generation: ContentGeneration,
        object_set_hash: ContentHash,
        objects: BTreeMap<String, Vec<u8>>,
    ) -> StateResult<Self> {
        if objects.is_empty() {
            return Err(StateRefusal::ObjectSetMissingMember);
        }
        Ok(Self {
            block,
            set_generation,
            content_generation,
            object_set_hash,
            objects,
        })
    }

    #[must_use]
    pub const fn block(&self) -> LogicalStateBlockId {
        self.block
    }

    #[must_use]
    pub const fn set_generation(&self) -> ReplicaSetGeneration {
        self.set_generation
    }

    #[must_use]
    pub const fn content_generation(&self) -> ContentGeneration {
        self.content_generation
    }

    #[must_use]
    pub const fn object_set_hash(&self) -> &ContentHash {
        &self.object_set_hash
    }

    #[must_use]
    pub const fn objects(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.objects
    }
}

/// Where a writeback is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum WritebackPhase {
    Sealed,
    Reserved,
    Written,
    Verified,
    Durable,
    Published,
}

impl WritebackPhase {
    pub const SEQUENCE: [Self; 6] = [
        Self::Sealed,
        Self::Reserved,
        Self::Written,
        Self::Verified,
        Self::Durable,
        Self::Published,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sealed => "sealed",
            Self::Reserved => "reserved",
            Self::Written => "written",
            Self::Verified => "verified",
            Self::Durable => "durable",
            Self::Published => "published",
        }
    }

    #[must_use]
    pub const fn next(self) -> Option<Self> {
        match self {
            Self::Sealed => Some(Self::Reserved),
            Self::Reserved => Some(Self::Written),
            Self::Written => Some(Self::Verified),
            Self::Verified => Some(Self::Durable),
            Self::Durable => Some(Self::Published),
            Self::Published => None,
        }
    }
}

impl fmt::Display for WritebackPhase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a writeback did.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WritebackOutcome {
    /// The target is published and the replica may be marked clean.
    ///
    /// The proof is `Some` exactly when the tier's declared durability class requires one. A
    /// volatile tier publishes without one — chapter 16 gives the ordered writeback protocol for
    /// every tier, not only the two whose names end in `Persistent` — and a durable tier cannot
    /// publish at all without it.
    Published { proof: Option<DurabilityProof> },
    /// The source generation moved while this writeback was running. The bytes are correct and
    /// describe something that is gone.
    Stale {
        expected: ReplicaSetGeneration,
        observed: ReplicaSetGeneration,
    },
    /// The writeback was cancelled before it published.
    Cancelled,
}

impl WritebackOutcome {
    #[must_use]
    pub const fn is_published(&self) -> bool {
        matches!(self, Self::Published { .. })
    }

    /// The proof, or the refusal that says why there is not one.
    pub fn proof(self) -> StateResult<DurabilityProof> {
        match self {
            Self::Published { proof: Some(proof) } => Ok(proof),
            Self::Published { proof: None } => Err(StateRefusal::VolatileTierHasNoProof),
            Self::Stale { expected, observed } => {
                Err(StateRefusal::WritebackStale { expected, observed })
            }
            Self::Cancelled => Err(StateRefusal::WritebackCancelled),
        }
    }
}

/// One writeback, moving through its phases.
#[derive(Clone, Debug)]
pub struct WritebackRequest {
    snapshot: SealedSnapshot,
    tier: StateTierKind,
    /// The durability the tier's *declared capability* says the space behind it has.
    ///
    /// Chapter 16: "the planner does not infer a property from the name of a tier." Deciding this
    /// from `matches!(tier, LocalPersistent | RemotePersistent)` is exactly that inference, and it
    /// is the one that gives a tier called `LocalPersistent` over a volatile space a durability
    /// nobody declared.
    persistence: DurabilityClass,
    phase: WritebackPhase,
    manifest_hash: Option<ContentHash>,
    payload_root: Option<ContentHash>,
    proof: Option<DurabilityProof>,
}

impl WritebackRequest {
    /// Starts from a sealed snapshot and the capability of the tier it is being written to.
    ///
    /// The capability rather than the tier kind: the kind is a classification and the capability is
    /// what the registered memory space actually declared. They are compared here, so a capability
    /// for one tier cannot be handed in for another.
    pub fn from_sealed(
        snapshot: SealedSnapshot,
        capability: &StateTierCapability,
        tier: StateTierKind,
    ) -> StateResult<Self> {
        if capability.tier() != tier {
            return Err(StateRefusal::TierCapabilityForAnotherTier {
                declared: capability.tier(),
                requested: tier,
            });
        }
        Ok(Self {
            snapshot,
            tier,
            persistence: capability.persistence(),
            phase: WritebackPhase::Sealed,
            manifest_hash: None,
            payload_root: None,
            proof: None,
        })
    }

    /// The durability class the tier's capability declared.
    #[must_use]
    pub const fn persistence(&self) -> DurabilityClass {
        self.persistence
    }

    /// Whether this writeback must be proved durable before it may publish.
    ///
    /// Read off the declared class, never off the tier's name.
    #[must_use]
    pub const fn requires_durability_proof(&self) -> bool {
        !matches!(self.persistence, DurabilityClass::Volatile)
    }

    /// Cancels the writeback before it publishes.
    ///
    /// A writeback that is abandoned — the request went away, the placement was evicted, the tier
    /// was withdrawn — has to end in something other than a publication and other than a stale
    /// compare-and-swap, because neither of those is what happened. It is a terminal outcome: the
    /// request is consumed and there is nothing left to publish.
    #[must_use]
    pub fn cancel(self) -> WritebackOutcome {
        WritebackOutcome::Cancelled
    }

    #[must_use]
    pub const fn phase(&self) -> WritebackPhase {
        self.phase
    }

    #[must_use]
    pub const fn snapshot(&self) -> &SealedSnapshot {
        &self.snapshot
    }

    /// The tier this writeback targets. A classification, and nothing more: what it is allowed to
    /// promise comes from [`Self::persistence`].
    #[must_use]
    pub const fn tier(&self) -> StateTierKind {
        self.tier
    }

    /// Reserves the target. Nothing is written before there is somewhere to put it.
    pub fn reserve(mut self, manifest_hash: ContentHash) -> StateResult<Self> {
        self.advance(WritebackPhase::Reserved)?;
        self.manifest_hash = Some(manifest_hash);
        Ok(self)
    }

    /// Writes the whole object set through the store, and takes back what it wrote if it cannot
    /// write all of it.
    ///
    /// The object set is the unit — chapter 17.4 makes it the unit of publication and of collection
    /// alike — and a refusal partway through this loop, or at the barrier after it, used to leave
    /// part of one on the medium with nothing able to reach it. `self` is taken by value, so the
    /// caller was left with no request to resume or cancel; `publish` never ran, so no manifest
    /// names those bytes; and [`crate::tiering::gc::GarbageCollector`] only removes sets that were
    /// handed to `track`, which a set that never published never was. Bytes nothing names and no
    /// collector can reach are the one kind of leak an operator cannot clear.
    ///
    /// Compensated rather than reordered, unlike the other repairs of this class in this crate.
    /// The question that decides the shape is whether the check that refuses needs anything the
    /// mutation produces, and here there is no check: writing the objects *is* the step, and the
    /// only refusals are the writes themselves and the barrier over them. The phase check that can
    /// refuse — [`Self::advance`] — is already above the first write. So there is no window to
    /// remove, only one to close behind.
    ///
    /// [`Self::discard_written`] answers `()` for the reason every unwind in this crate does: it
    /// runs on the error path, and a fallible one would have to choose between hiding its own
    /// refusal and reporting it in place of the one that stopped the writeback.
    ///
    /// What this does **not** undo: a caller that seals a snapshot under a name a published
    /// manifest already binds has destroyed those bytes at `store.write`, before any unwind exists
    /// to run. The unwind then takes a name whose content this call had already replaced — an
    /// absent object instead of a wrong one, both of which the tier refuses on read. Neither is
    /// reachable through [`crate::tiering::persistent::PersistentTier::publish`], which addresses
    /// every payload by its own content hash and therefore never writes over a name the current
    /// manifest references.
    pub fn write<S: BlockStore>(mut self, store: &mut S) -> StateResult<Self> {
        self.advance(WritebackPhase::Written)?;
        let mut written: Vec<&str> = Vec::with_capacity(self.snapshot.objects().len());
        for (name, bytes) in self.snapshot.objects() {
            // Recorded before the attempt, not after it: a write that refused may still have
            // created the name — a file store opens the file, then writes into it — so the name it
            // failed on is one of the names the unwind has to take back.
            written.push(name.as_str());
            if let Err(refusal) = store.write(name, bytes) {
                Self::discard_written(store, &written);
                return Err(refusal);
            }
        }
        if let Err(refusal) = store.barrier() {
            Self::discard_written(store, &written);
            return Err(refusal);
        }
        Ok(self)
    }

    /// Removes the names this writeback put on the medium, once the writeback is already lost.
    ///
    /// Infallible by signature, and best effort by construction, for the same reason
    /// [`crate::tiering::exclusion::GenerationJournal`]'s sweep and `FileBlockStore`'s staging
    /// discard are: the outcome is decided, and a removal that failed would leave a name behind
    /// rather than change what happened.
    fn discard_written<S: BlockStore>(store: &mut S, names: &[&str]) {
        for name in names {
            drop(store.remove(name));
        }
    }

    /// Verifies completeness, content hashes and checksums against what actually reached the store.
    ///
    /// Read back rather than remembered: the point of a verification step after a write is that it
    /// reads the medium, and one that compared the buffer it just wrote against itself would pass
    /// for a store that dropped everything.
    pub fn verify<S: BlockStore>(mut self, store: &S) -> StateResult<Self> {
        let manifest = self
            .manifest_hash
            .clone()
            .ok_or(StateRefusal::WritebackOutOfOrder {
                from: self.phase,
                to: WritebackPhase::Verified,
            })?;
        self.advance(WritebackPhase::Verified)?;
        let mut hashes = Vec::with_capacity(self.snapshot.objects().len());
        for (name, expected) in self.snapshot.objects() {
            let Some(bytes) = store.read(name)? else {
                return Err(StateRefusal::BlockNotOnMedium);
            };
            if &bytes != expected {
                return Err(StateRefusal::ChecksumMismatch);
            }
            // `PersistentTier::object_hash`, not a second copy of it. The payload root computed
            // here has to be the one the tier's proof is for, and this loop used to restate the
            // encoding — two places that must agree, and the tier is the one that publishes.
            hashes.push(PersistentTier::object_hash(&bytes)?);
        }
        self.payload_root = Some(PersistentTier::payload_root(&manifest, &hashes)?);
        Ok(self)
    }

    /// Obtains the durability proof. Required for a durable tier and skipped for a volatile one.
    ///
    /// The tier decides, not the caller: a volatile tier has nothing to prove and a durable one
    /// cannot publish without a proof, and letting a caller choose would let a durable write be
    /// published on the strength of an acknowledgement.
    pub fn make_durable(mut self, proof: Option<DurabilityProof>) -> StateResult<Self> {
        let payload_root = self
            .payload_root
            .clone()
            .ok_or(StateRefusal::WritebackOutOfOrder {
                from: self.phase,
                to: WritebackPhase::Durable,
            })?;
        let manifest = self
            .manifest_hash
            .clone()
            .ok_or(StateRefusal::WritebackOutOfOrder {
                from: self.phase,
                to: WritebackPhase::Durable,
            })?;
        self.advance(WritebackPhase::Durable)?;
        if self.requires_durability_proof() {
            let proof = proof.ok_or(StateRefusal::CleanWithoutDurabilityProof)?;
            proof.admits(&manifest, &payload_root)?;
            self.proof = Some(proof);
        }
        Ok(self)
    }

    /// The compare-and-swap.
    ///
    /// The exact source set generation, content generation and object-set hash are compared. A
    /// mismatch in any of them is `Stale`; equality publishes. This is the last step and the only
    /// one that changes what a reader sees.
    pub fn publish(
        mut self,
        observed_set: ReplicaSetGeneration,
        observed_content: ContentGeneration,
        observed_hash: &ContentHash,
    ) -> StateResult<WritebackOutcome> {
        self.advance(WritebackPhase::Published)?;
        if observed_set != self.snapshot.set_generation()
            || observed_content != self.snapshot.content_generation()
            || observed_hash != self.snapshot.object_set_hash()
        {
            return Ok(WritebackOutcome::Stale {
                expected: self.snapshot.set_generation(),
                observed: observed_set,
            });
        }
        match self.proof {
            Some(proof) => Ok(WritebackOutcome::Published { proof: Some(proof) }),
            None if !self.requires_durability_proof() => {
                Ok(WritebackOutcome::Published { proof: None })
            }
            None => Err(StateRefusal::CleanWithoutDurabilityProof),
        }
    }

    fn advance(&mut self, to: WritebackPhase) -> StateResult<()> {
        match self.phase.next() {
            Some(next) if next == to => {
                self.phase = to;
                Ok(())
            }
            _ => Err(StateRefusal::WritebackOutOfOrder {
                from: self.phase,
                to,
            }),
        }
    }
}
