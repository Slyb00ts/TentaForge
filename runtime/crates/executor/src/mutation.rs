// =============================================================================
// File: mutation.rs
// Description: How a batch's composition changes: only at a safe point, only by the scheduler.
// Example: protocol.join(&mut registry, slot, epoch, request, tenant, context)?
// =============================================================================

//! Continuous batching means the composition of a batch changes while the model is being served,
//! and chapter 22 is careful about who may do it and when. The backend declares which operations it
//! admits and never performs one; the scheduler initiates; and every change lands at a
//! `CommittedSafePoint`, which is `TF-P02-016`'s.
//!
//! Two rules are worth stating as the failures they prevent.
//!
//! **A join takes a released slot and nothing else.** Not a draining one, not a zeroizing one, and
//! not one whose bytes were never overwritten. [`SlotRegistry::acquire`] refuses all three, and
//! this protocol adds the fourth condition: the zeroization proof for the occupancy being replaced
//! has to be on file.
//!
//! **A leave does not publish a vacant entry.** Revocation begins, the drain runs, the fence is
//! observed, the bytes are overwritten, the generation moves — *then* the slot may appear as
//! vacant. [`BatchMutationProtocol::vacant_entry`] refuses to build one before that, so the
//! intermediate states have no representation in a batch index.
//!
//! ## The safe point is attested, not named
//!
//! [`CommittedSafePointRef`] is the hash of a committed safe point, and until `TF-P02-045`'s round
//! it was a **name**: `CommittedSafePointRef::of` was public and took any digest, so both
//! publication doors could ask no more than whether the value was non-zero. A replayed hash of an
//! old commit — one that really happened and is no longer the head — passed.
//!
//! There is now no way to make one except [`CommittedSafePointRef::attested_by`], which asks a
//! [`CommittedSafePointAuthority`]. What a committed safe point *is* still belongs to
//! `tenta-request-runtime`, a layer above this crate, and the dependency cannot be taken the other
//! way: `cargo metadata` says `tenta-request-runtime` depends on `tenta-executor`, so an edge back
//! is a cycle Cargo refuses. The trait is the same inversion [`crate::authorization`] already uses
//! for admission tokens — this crate names the question, the layer holding the store answers it.

use crate::batch::{BatchIndex, VacantBatchIndexEntry, ZeroedSlotBinding};
use crate::error::{ExecutorRefusal, ExecutorResult};
use crate::slot::{RequestSlotId, RequestSlotLease, SlotLeaseState, SlotRegistry};
use std::fmt;
use tenta_core_types::{ContentHash, PlanEpoch, RequestId, SecurityContextId, TenantId};
use tenta_device::BatchMutationCapabilities;
use tenta_device::concurrency::{BatchMutationSafePoint as DeviceSafePoint, CompactionMode};

/// Who can say that a committed safe point happened, and is the one being stood on.
///
/// The authoritative register of a request's commits is `tenta-request-runtime`'s `StepCommitStore`
/// and this crate cannot name it — `tenta-request-runtime` already depends on `tenta-executor`, so
/// an edge back would be a cycle Cargo refuses. So the question lives here and the answer lives
/// there, the same way [`crate::authorization::SlotAuthorization`] projects a `tenta-security`
/// token.
///
/// The rule the implementor owes is **not** "this commit exists". It is "this is the commit the
/// request's head stands on **now**": invariant 26 puts a plan change at *a* committed safe point,
/// and a plan published against a superseded one is a plan published against a state the request
/// has already moved past. A store that answered for any commit in its chain would let a replayed
/// old hash through, which is the defect this trait exists to close.
pub trait CommittedSafePointAuthority {
    /// Refuses unless `commit` is the hash of the commit the safe point stands on.
    fn attest_committed_safe_point(&self, commit: &ContentHash) -> ExecutorResult<()>;

    /// What answered, for the refusal and for the evidence artifact.
    fn description(&self) -> String;
}

/// One particular committed safe point, and the proof that it is the one being stood on.
///
/// Not to be confused with `tenta-device`'s `BatchMutationSafePoint`, which is the *kind* of point a
/// backend declares it can mutate at — a step boundary, a chunk boundary, a committed safe point.
/// This is an instance of the third kind, and what one *is* belongs to `tenta-request-runtime`, a
/// layer above this crate.
///
/// There is exactly one constructor and it goes through a [`CommittedSafePointAuthority`]. Holding
/// one of these therefore is the proof: no door has to re-check what could not have been built
/// without the check. What it is **not** is a *fresh* proof — see [`Self::attested_by`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CommittedSafePointRef(ContentHash);

impl CommittedSafePointRef {
    /// Asks the authority whether this hash is the committed safe point being stood on.
    ///
    /// Two refusals, and they are different facts. An all-zero digest is the shape a caller with no
    /// commit to stand on produces and it is refused here, before the store is asked, as
    /// [`ExecutorRefusal::SafePointNotAttested`]. Everything else is the authority's answer.
    ///
    /// **What this does not establish** is that the reference is still current when it is used. The
    /// value is attested at the moment it is minted and it is `Clone`; the scheduler deliberately
    /// mints one when a change is *decided* and publishes with it after the drain, because chapter
    /// 23.1 wants the publication to stand on the commit the change was decided at. A caller that
    /// wants freshness re-mints.
    pub fn attested_by(
        authority: &dyn CommittedSafePointAuthority,
        commit: ContentHash,
    ) -> ExecutorResult<Self> {
        if commit.digest() == &[0_u8; 32] {
            return Err(ExecutorRefusal::SafePointNotAttested);
        }
        authority.attest_committed_safe_point(&commit)?;
        Ok(Self(commit))
    }

    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.0
    }
}

/// What a scheduler may ask for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum BatchMutationKind {
    /// A request takes a free slot.
    Join,
    /// A request gives its slot up.
    Leave,
    /// Occupied slots are moved together so the active range is contiguous.
    Compact,
    /// A slot's physical index changes without its occupancy changing.
    Remap,
}

impl BatchMutationKind {
    pub const ALL: &'static [Self] = &[Self::Join, Self::Leave, Self::Compact, Self::Remap];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Join => "join",
            Self::Leave => "leave",
            Self::Compact => "compact",
            Self::Remap => "remap",
        }
    }
}

impl fmt::Display for BatchMutationKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One change to a batch's composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BatchMutation {
    Join {
        slot: RequestSlotId,
        request: RequestId,
        tenant: TenantId,
        context: SecurityContextId,
    },
    Leave {
        slot: RequestSlotId,
    },
    Compact {
        slot: RequestSlotId,
        to: BatchIndex,
    },
    Remap {
        slot: RequestSlotId,
        to: BatchIndex,
    },
}

impl BatchMutation {
    #[must_use]
    pub const fn kind(self) -> BatchMutationKind {
        match self {
            Self::Join { .. } => BatchMutationKind::Join,
            Self::Leave { .. } => BatchMutationKind::Leave,
            Self::Compact { .. } => BatchMutationKind::Compact,
            Self::Remap { .. } => BatchMutationKind::Remap,
        }
    }

    #[must_use]
    pub const fn slot(self) -> RequestSlotId {
        match self {
            Self::Join { slot, .. }
            | Self::Leave { slot }
            | Self::Compact { slot, .. }
            | Self::Remap { slot, .. } => slot,
        }
    }
}

/// A batch of changes the scheduler wants applied at one safe point.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BatchDelta {
    mutations: Vec<BatchMutation>,
}

impl BatchDelta {
    #[must_use]
    pub const fn new(mutations: Vec<BatchMutation>) -> Self {
        Self { mutations }
    }

    #[must_use]
    pub fn mutations(&self) -> &[BatchMutation] {
        &self.mutations
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.mutations.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.mutations.is_empty()
    }
}

/// The protocol. It holds the backend's declaration and nothing else.
///
/// The declaration is `tenta-device`'s [`BatchMutationCapabilities`] — the one a device already
/// makes, with its safe points, its active mask, its compaction mode and its budget. This crate
/// reads it rather than defining a second, thinner idea of what a backend admits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchMutationProtocol {
    capabilities: BatchMutationCapabilities,
}

impl BatchMutationProtocol {
    #[must_use]
    pub const fn new(capabilities: BatchMutationCapabilities) -> Self {
        Self { capabilities }
    }

    #[must_use]
    pub const fn capabilities(&self) -> &BatchMutationCapabilities {
        &self.capabilities
    }

    /// Whether the backend's declaration admits one kind of change.
    ///
    /// The mapping is here rather than in the device crate, because it is this protocol's reading
    /// of that declaration: a join and a leave change which positions are active, a compaction
    /// needs a compaction mode, and a remap needs the device to say it can move a slot.
    #[must_use]
    pub fn admits(&self, kind: BatchMutationKind) -> bool {
        match kind {
            BatchMutationKind::Join | BatchMutationKind::Leave => self.capabilities.active_mask,
            BatchMutationKind::Compact => {
                !matches!(self.capabilities.compaction, CompactionMode::None)
            }
            BatchMutationKind::Remap => self.capabilities.slot_remap,
        }
    }

    /// How many changes the backend admits in one step.
    #[must_use]
    pub const fn max_changes_per_step(&self) -> u32 {
        self.capabilities.max_changes_per_step
    }

    /// Splits a delta into what fits in one step.
    ///
    /// A delta over the declared limit is not refused and not truncated: it is split, and the
    /// remainder waits for the next safe point. Truncating would drop changes the scheduler asked
    /// for; refusing would make a busy scheduler unable to make progress at all.
    pub fn split(&self, delta: BatchDelta) -> ExecutorResult<Vec<BatchDelta>> {
        for mutation in delta.mutations() {
            if !self.admits(mutation.kind()) {
                return Err(ExecutorRefusal::MutationNotAdmitted {
                    kind: mutation.kind(),
                });
            }
        }
        if delta.is_empty() {
            return Ok(Vec::new());
        }
        let limit = self.max_changes_per_step();
        if limit == 0 {
            return Err(ExecutorRefusal::MutationLimitIsZero);
        }
        Ok(delta
            .mutations()
            .chunks(limit as usize)
            .map(|chunk| BatchDelta::new(chunk.to_vec()))
            .collect())
    }

    /// A request takes a free slot.
    ///
    /// The registry refuses a slot that is not released, still draining or unfenced. This adds the
    /// fourth condition chapter 22 names: for a slot that has been occupied before, the zeroization
    /// proof for the occupancy that was vacated has to be on file.
    #[allow(clippy::too_many_arguments)]
    pub fn join(
        &self,
        registry: &mut SlotRegistry,
        slot: RequestSlotId,
        epoch: PlanEpoch,
        request: RequestId,
        tenant: TenantId,
        context: SecurityContextId,
        occupied_before: bool,
    ) -> ExecutorResult<RequestSlotLease> {
        if !self.admits(BatchMutationKind::Join) {
            return Err(ExecutorRefusal::MutationNotAdmitted {
                kind: BatchMutationKind::Join,
            });
        }
        // The state first, so a slot that is half way through a hand-over answers with where it
        // actually is rather than with the proof it has not produced yet.
        let state = registry.state_of(slot)?;
        if state != SlotLeaseState::Released {
            return Err(ExecutorRefusal::SlotNotReleased {
                slot: slot.get(),
                state,
            });
        }
        if occupied_before && registry.zeroization_proof(slot)?.is_none() {
            return Err(ExecutorRefusal::SlotNotZeroized { slot: slot.get() });
        }
        registry.acquire(slot, epoch, request, tenant, context)
    }

    /// A request gives its slot up. This begins revocation and nothing else.
    ///
    /// The drain, the fence, the zeroization and the generation increment are separate steps on the
    /// registry, in that order, and a caller that skips one is refused by the state machine rather
    /// than by this function.
    pub fn leave(
        &self,
        registry: &mut SlotRegistry,
        lease: &RequestSlotLease,
    ) -> ExecutorResult<()> {
        if !self.admits(BatchMutationKind::Leave) {
            return Err(ExecutorRefusal::MutationNotAdmitted {
                kind: BatchMutationKind::Leave,
            });
        }
        registry.revoke(lease)
    }

    /// Builds the vacant entry for a slot that has finished leaving.
    ///
    /// The only way to make one, and it refuses everything short of `Released` — so a slot that is
    /// revoking, draining or zeroizing has no representation in a batch index at all.
    pub fn vacant_entry(
        &self,
        registry: &SlotRegistry,
        slot: RequestSlotId,
        logical: BatchIndex,
        physical: BatchIndex,
    ) -> ExecutorResult<VacantBatchIndexEntry> {
        let state = registry.state_of(slot)?;
        if state != SlotLeaseState::Released {
            return Err(ExecutorRefusal::VacantSlotNotReleased {
                slot: slot.get(),
                state,
            });
        }
        let Some(proof) = registry.zeroization_proof(slot)? else {
            return Err(ExecutorRefusal::SlotNotZeroized { slot: slot.get() });
        };
        let generation = registry.generation_of(slot)?;
        Ok(VacantBatchIndexEntry::new(
            logical,
            physical,
            ZeroedSlotBinding::new(slot, generation, proof.clone()),
        ))
    }

    /// Publishes a new plan epoch.
    ///
    /// What the signature establishes, precisely: no entry point here changes an epoch without a
    /// [`CommittedSafePointRef`], and since `TF-P02-045`'s round one of those cannot be built
    /// without a [`CommittedSafePointAuthority`] having answered for it. The earlier shape read the
    /// value for the one property this crate could check alone — that the digest was not all zero —
    /// and said so; a replayed hash of an old commit passed that check, because it is not all zero.
    ///
    /// There is no check of the reference left in this body, and that is the point: the check
    /// happened where the store is, and a value that failed it does not exist to be passed here.
    pub fn publish_epoch(
        &self,
        safe_point: &CommittedSafePointRef,
        from: PlanEpoch,
        to: PlanEpoch,
    ) -> ExecutorResult<PlanEpoch> {
        // Nothing to read: the value cannot exist unless a `CommittedSafePointAuthority` answered
        // for it, so re-checking it here would be checking a check. This is deliberately the
        // opposite of what stood here before, where the discard sat under a comment claiming the
        // parameter was the enforcement.
        let _ = safe_point;
        // The backend has to say it can mutate at a committed safe point at all. A device that
        // declares only a step boundary cannot take a new plan epoch, whatever the caller holds.
        if !self
            .capabilities
            .safe_points
            .contains(&DeviceSafePoint::CommittedSafePoint)
        {
            return Err(ExecutorRefusal::MutationNotAdmitted {
                kind: BatchMutationKind::Remap,
            });
        }
        if to <= from {
            return Err(ExecutorRefusal::EpochNotPublished {
                published: from,
                submitted: to,
            });
        }
        Ok(to)
    }
}
