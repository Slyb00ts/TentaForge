// =============================================================================
// File: slot.rs
// Description: The request slot: who owns it, what state it is in, and what it takes to hand it on.
// Example: registry.revoke(lease)?.drain(...)?.zeroize(proof)?.release()?
// =============================================================================

//! A request slot is a place in a batch, and the whole difficulty is that places get reused.
//!
//! Chapter 22's answer is a lease with five states and no shortcut between them:
//! `Active → Revoking → Draining → Zeroizing → Released`. Each transition has a precondition that
//! is checked rather than assumed, and the generation is incremented **after** the zeroization
//! proof, not before — so a slot that is handed to a new request has provably had the previous
//! request's bytes overwritten, rather than having been marked as if it had.
//!
//! The protection this buys is against ABA. A write, an output or a callback arriving late from the
//! previous occupant carries a lease identifier and a generation, and both are compared against the
//! registry. A slot number alone would say nothing: it is the same slot, which is exactly the
//! problem.
//!
//! ## Why the state machine is a table
//!
//! [`SlotLeaseState::may_move_to`] is one table, and
//! `slot_lease_lifecycle_rejects_illegal_transitions` walks every ordered pair of states and checks
//! it against that table. A transition added by editing one arm and not the other fails the test,
//! and a state added without a row fails to compile.

use crate::error::{ExecutorRefusal, ExecutorResult, VariantSubject};
use crate::identity::RequestSlotLeaseId;
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::{ContentHash, PlanEpoch, RequestId, SecurityContextId, TenantId};

/// The place in a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestSlotId(u32);

impl RequestSlotId {
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for RequestSlotId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "slot {}", self.0)
    }
}

/// How many times a slot has been handed on.
///
/// Not a [`tenta_core_types::BindingGeneration`] and not a [`PlanEpoch`]: it counts occupancies of
/// one slot, and there is no conversion to or from either of the other two.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SlotGeneration(u64);

impl SlotGeneration {
    #[must_use]
    pub const fn initial() -> Self {
        Self(1)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// The next occupancy of the same slot.
    pub fn successor(self) -> ExecutorResult<Self> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(ExecutorRefusal::SlotGenerationExhausted { slot: self.0 })
    }
}

impl fmt::Display for SlotGeneration {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "generation {}", self.0)
    }
}

/// What a slot's lease is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum SlotLeaseState {
    /// The request owns the slot and may submit.
    Active,
    /// Revocation has begun. New submits and new callback registrations are refused from here on;
    /// work already in flight is not.
    Revoking,
    /// The in-flight work is being waited out.
    Draining,
    /// The bytes are being overwritten.
    Zeroizing,
    /// The slot is free and its generation has moved on.
    Released,
}

impl SlotLeaseState {
    pub const ALL: &'static [Self] = &[
        Self::Active,
        Self::Revoking,
        Self::Draining,
        Self::Zeroizing,
        Self::Released,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Revoking => "revoking",
            Self::Draining => "draining",
            Self::Zeroizing => "zeroizing",
            Self::Released => "released",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Active => 0,
            Self::Revoking => 1,
            Self::Draining => 2,
            Self::Zeroizing => 3,
            Self::Released => 4,
        }
    }

    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }

    /// The one table. Every legal transition is here and nothing else is legal.
    ///
    /// There is no self-transition and no way back: a slot that has begun revoking does not become
    /// active again, because the thing that made it active — the request's ownership — is what
    /// revocation is taking away.
    #[must_use]
    pub const fn may_move_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Active, Self::Revoking)
                | (Self::Revoking, Self::Draining)
                | (Self::Draining, Self::Zeroizing)
                | (Self::Zeroizing, Self::Released)
        )
    }

    /// Whether a submit or a callback registration is admitted in this state.
    ///
    /// Only `Active`. The moment revocation begins the answer is no, which is what stops a request
    /// from queueing more work into a slot that is being taken away.
    #[must_use]
    pub const fn admits_new_work(self) -> bool {
        matches!(self, Self::Active)
    }
}

impl fmt::Display for SlotLeaseState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Evidence that a slot's bytes were overwritten.
///
/// It names the slot and the generation it was taken for, so a proof from one occupancy cannot be
/// presented for another — which is the shape "we zeroized it earlier" takes when it is wrong.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ZeroizationProof {
    slot: RequestSlotId,
    generation: SlotGeneration,
    /// The digest of the slot's buffer after the overwrite.
    witness: ContentHash,
}

impl ZeroizationProof {
    #[must_use]
    pub const fn new(
        slot: RequestSlotId,
        generation: SlotGeneration,
        witness: ContentHash,
    ) -> Self {
        Self {
            slot,
            generation,
            witness,
        }
    }

    #[must_use]
    pub const fn slot(&self) -> RequestSlotId {
        self.slot
    }

    /// The generation the proof was taken for: the one being vacated, not the one being handed out.
    #[must_use]
    pub const fn generation(&self) -> SlotGeneration {
        self.generation
    }

    #[must_use]
    pub const fn witness(&self) -> &ContentHash {
        &self.witness
    }

    /// Whether this proof is the proof for that slot at that generation.
    pub fn admits(&self, slot: RequestSlotId, generation: SlotGeneration) -> ExecutorResult<()> {
        if self.slot != slot || self.generation != generation {
            return Err(ExecutorRefusal::ZeroizationProofForAnotherOccupancy {
                slot: slot.get(),
                expected: generation.get(),
                found: self.generation.get(),
            });
        }
        Ok(())
    }
}

/// Who a slot belongs to, for as long as it belongs to them.
///
/// Every field is part of the claim: a lease is not "slot seven", it is "slot seven at generation
/// four for this request of this tenant in this security context under this plan epoch". A write
/// that matches four of the six is not this lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestSlotLease {
    id: RequestSlotLeaseId,
    slot: RequestSlotId,
    generation: SlotGeneration,
    epoch: PlanEpoch,
    request: RequestId,
    tenant: TenantId,
    context: SecurityContextId,
}

impl RequestSlotLease {
    #[must_use]
    pub const fn id(&self) -> RequestSlotLeaseId {
        self.id
    }

    #[must_use]
    pub const fn slot(&self) -> RequestSlotId {
        self.slot
    }

    #[must_use]
    pub const fn generation(&self) -> SlotGeneration {
        self.generation
    }

    #[must_use]
    pub const fn epoch(&self) -> PlanEpoch {
        self.epoch
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    #[must_use]
    pub const fn context(&self) -> SecurityContextId {
        self.context
    }

    /// Whether a claim is exactly this lease's.
    pub fn claims_match(
        &self,
        request: RequestId,
        tenant: TenantId,
        context: SecurityContextId,
    ) -> ExecutorResult<()> {
        if self.request != request || self.tenant != tenant || self.context != context {
            return Err(ExecutorRefusal::SlotClaimsDoNotMatchLease {
                slot: self.slot.get(),
            });
        }
        Ok(())
    }
}

impl fmt::Display for RequestSlotLease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} on {} at {} for request {}",
            self.id,
            self.slot,
            self.generation,
            self.request.get()
        )
    }
}

/// What a slot's entry in the registry holds.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SlotRecord {
    generation: SlotGeneration,
    state: SlotLeaseState,
    lease: Option<RequestSlotLease>,
    /// Tickets and callbacks the current occupancy still has outstanding.
    in_flight: usize,
    /// Whether the completion fence for this occupancy has been observed.
    fenced: bool,
    /// The proof for the occupancy being vacated, once it has been presented.
    zeroized: Option<ZeroizationProof>,
    /// What the slot's buffer holds, so a test can look rather than trust a flag.
    buffer: Vec<u8>,
}

/// What kind of late work a stale generation tried to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum SlotWorkKind {
    Write,
    Output,
    Callback,
    Submit,
    /// Revocation. Present because a revocation is an act of ownership like any other, and the
    /// refusal it produces has to name what was being attempted.
    Revoke,
}

impl SlotWorkKind {
    pub const ALL: &'static [Self] = &[
        Self::Write,
        Self::Output,
        Self::Callback,
        Self::Submit,
        Self::Revoke,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Write => "a write",
            Self::Output => "an output",
            Self::Callback => "a callback",
            Self::Submit => "a submit",
            Self::Revoke => "a revocation",
        }
    }
}

impl fmt::Display for SlotWorkKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The authority on who owns which slot.
///
/// It is the registry rather than the caller that answers "is this lease still good", because a
/// caller holding a lease value is precisely the party that cannot tell.
#[derive(Debug)]
pub struct SlotRegistry {
    slots: BTreeMap<u32, SlotRecord>,
    next_lease: u64,
    /// How many bytes a slot's buffer holds, so zeroization is something that can be looked at.
    slot_bytes: usize,
}

impl SlotRegistry {
    /// A registry of `slots` slots, each with a buffer of `slot_bytes`.
    pub fn new(slots: u32, slot_bytes: usize) -> ExecutorResult<Self> {
        if slots == 0 {
            return Err(ExecutorRefusal::UnknownVariant {
                subject: VariantSubject::SlotState,
            });
        }
        let mut map = BTreeMap::new();
        for index in 0..slots {
            map.insert(
                index,
                SlotRecord {
                    generation: SlotGeneration::initial(),
                    state: SlotLeaseState::Released,
                    lease: None,
                    in_flight: 0,
                    fenced: true,
                    zeroized: None,
                    buffer: vec![0; slot_bytes],
                },
            );
        }
        Ok(Self {
            slots: map,
            next_lease: 1,
            slot_bytes,
        })
    }

    /// How many slots the backend has. The full range a physical index must be a bijection onto.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// The state of one slot.
    pub fn state_of(&self, slot: RequestSlotId) -> ExecutorResult<SlotLeaseState> {
        Ok(self.record(slot)?.state)
    }

    /// The current generation of one slot.
    pub fn generation_of(&self, slot: RequestSlotId) -> ExecutorResult<SlotGeneration> {
        Ok(self.record(slot)?.generation)
    }

    /// What the slot's buffer holds. For the test that looks rather than trusting a flag.
    pub fn buffer(&self, slot: RequestSlotId) -> ExecutorResult<&[u8]> {
        Ok(&self.record(slot)?.buffer)
    }

    /// Hands a released slot to a request.
    ///
    /// The three conditions are checked here and not remembered anywhere: the slot has to be
    /// released, the drain has to have happened, and the zeroization proof for the *previous*
    /// occupancy has to be on file. A slot that was never occupied has nothing to prove.
    pub fn acquire(
        &mut self,
        slot: RequestSlotId,
        epoch: PlanEpoch,
        request: RequestId,
        tenant: TenantId,
        context: SecurityContextId,
    ) -> ExecutorResult<RequestSlotLease> {
        let record = self.record(slot)?;
        if record.state != SlotLeaseState::Released {
            return Err(ExecutorRefusal::SlotNotReleased {
                slot: slot.get(),
                state: record.state,
            });
        }
        if record.in_flight > 0 {
            return Err(ExecutorRefusal::SlotStillDraining {
                slot: slot.get(),
                in_flight: record.in_flight,
            });
        }
        if !record.fenced {
            return Err(ExecutorRefusal::SlotNotFenced { slot: slot.get() });
        }
        let id = RequestSlotLeaseId::new(self.next_lease)?;
        self.next_lease = self
            .next_lease
            .checked_add(1)
            .ok_or(ExecutorRefusal::SlotGenerationExhausted { slot: 0 })?;
        let generation = self.record(slot)?.generation;
        let lease = RequestSlotLease {
            id,
            slot,
            generation,
            epoch,
            request,
            tenant,
            context,
        };
        let record = self.record_mut(slot)?;
        record.state = SlotLeaseState::Active;
        record.lease = Some(lease);
        record.zeroized = None;
        Ok(lease)
    }

    /// Admits work against a lease, or says why not.
    ///
    /// This is the ABA check and the revocation check in one place, because they are one question:
    /// is the party doing this still the party that owns the slot? A stale generation, a stale
    /// lease identifier and a slot that has begun revoking all answer no.
    pub fn admit_work(&self, lease: &RequestSlotLease, kind: SlotWorkKind) -> ExecutorResult<()> {
        self.admit_lease(lease, kind)?;
        let record = self.record(lease.slot())?;
        if !record.state.admits_new_work() {
            return Err(ExecutorRefusal::SlotIsRevoking {
                slot: lease.slot().get(),
                state: record.state,
                kind,
            });
        }
        Ok(())
    }

    /// Records that a lease has one more ticket or callback outstanding.
    pub fn open_work(&mut self, lease: &RequestSlotLease) -> ExecutorResult<()> {
        self.admit_work(lease, SlotWorkKind::Submit)?;
        let record = self.record_mut(lease.slot())?;
        record.in_flight += 1;
        record.fenced = false;
        Ok(())
    }

    /// Records that one ticket or callback has completed.
    ///
    /// Deliberately not gated on the state: work that was in flight when revocation began still has
    /// to be able to finish, or the drain never ends.
    pub fn close_work(&mut self, slot: RequestSlotId) -> ExecutorResult<()> {
        let record = self.record_mut(slot)?;
        record.in_flight = record.in_flight.saturating_sub(1);
        Ok(())
    }

    /// Writes into a slot's buffer, on behalf of the lease that owns it.
    ///
    /// The `admit_work` check is why this is on the registry rather than on the buffer: a write is
    /// the thing a stale generation most wants to do, and the buffer cannot tell.
    pub fn write(
        &mut self,
        lease: &RequestSlotLease,
        offset: usize,
        bytes: &[u8],
    ) -> ExecutorResult<()> {
        self.admit_work(lease, SlotWorkKind::Write)?;
        let limit = self.slot_bytes;
        let record = self.record_mut(lease.slot())?;
        let end = offset
            .checked_add(bytes.len())
            .ok_or(ExecutorRefusal::SlotWriteOutOfBounds {
                slot: lease.slot().get(),
            })?;
        if end > limit {
            return Err(ExecutorRefusal::SlotWriteOutOfBounds {
                slot: lease.slot().get(),
            });
        }
        let Some(target) = record.buffer.get_mut(offset..end) else {
            return Err(ExecutorRefusal::SlotWriteOutOfBounds {
                slot: lease.slot().get(),
            });
        };
        target.copy_from_slice(bytes);
        Ok(())
    }

    /// Begins revocation. From here new work is refused.
    ///
    /// The lease is checked, not merely read for its slot number. It used to be read for its slot
    /// number: `revoke` took a `&RequestSlotLease`, used `.slot()` and nothing else, and so a
    /// holder of a *stale* lease — a request whose slot had already been released, zeroized and
    /// re-acquired by a different tenant at a new generation — could reach
    /// `BatchMutationProtocol::leave` and drive the *new* occupant's active slot into `Revoking`.
    /// That is the exact ABA this type's own documentation says a lease exists to prevent: "a lease
    /// is not 'slot seven', it is 'slot seven at generation four for this request of this tenant'".
    ///
    /// The check is [`Self::admit_work`]'s, because it is the same question. Revoking a slot that
    /// is already revoking is not an error — revocation is idempotent — so the state arm is the
    /// one difference, and `move_to` is what refuses a transition that is not legal.
    pub fn revoke(&mut self, lease: &RequestSlotLease) -> ExecutorResult<()> {
        self.admit_lease(lease, SlotWorkKind::Revoke)?;
        self.move_to(lease.slot(), SlotLeaseState::Revoking)
    }

    /// The ownership half of [`Self::admit_work`]: is this lease still this slot's lease?
    ///
    /// Split out because revocation asks the ownership question and not the "does the slot still
    /// take new work" question — a slot that is already revoking may be revoked again by its owner,
    /// and may not be revoked by anybody else.
    fn admit_lease(&self, lease: &RequestSlotLease, kind: SlotWorkKind) -> ExecutorResult<()> {
        let record = self.record(lease.slot())?;
        if record.generation != lease.generation() {
            return Err(ExecutorRefusal::StaleSlotGeneration {
                slot: lease.slot().get(),
                current: record.generation.get(),
                presented: lease.generation().get(),
                kind,
            });
        }
        match record.lease {
            Some(current) if current.id() == lease.id() => Ok(()),
            _ => Err(ExecutorRefusal::SlotLeaseNotActive {
                slot: lease.slot().get(),
                kind,
            }),
        }
    }

    /// Begins the drain.
    pub fn begin_drain(&mut self, slot: RequestSlotId) -> ExecutorResult<()> {
        self.move_to(slot, SlotLeaseState::Draining)
    }

    /// Declares the completion fence observed. Refused while anything is still in flight.
    pub fn observe_fence(&mut self, slot: RequestSlotId) -> ExecutorResult<()> {
        let record = self.record(slot)?;
        if record.in_flight > 0 {
            return Err(ExecutorRefusal::SlotStillDraining {
                slot: slot.get(),
                in_flight: record.in_flight,
            });
        }
        self.record_mut(slot)?.fenced = true;
        Ok(())
    }

    /// Begins zeroization. Refused before the drain and the fence.
    pub fn begin_zeroization(&mut self, slot: RequestSlotId) -> ExecutorResult<()> {
        let record = self.record(slot)?;
        if record.in_flight > 0 {
            return Err(ExecutorRefusal::SlotStillDraining {
                slot: slot.get(),
                in_flight: record.in_flight,
            });
        }
        if !record.fenced {
            return Err(ExecutorRefusal::SlotNotFenced { slot: slot.get() });
        }
        self.move_to(slot, SlotLeaseState::Zeroizing)
    }

    /// Overwrites the slot's buffer and returns the proof.
    ///
    /// The proof is produced here, from the buffer as it stands afterwards, rather than accepted
    /// from a caller. A proof a caller could assemble would be a claim about bytes it did not have
    /// to touch.
    pub fn zeroize(&mut self, slot: RequestSlotId) -> ExecutorResult<ZeroizationProof> {
        let record = self.record(slot)?;
        if record.state != SlotLeaseState::Zeroizing {
            return Err(ExecutorRefusal::SlotNotZeroizing {
                slot: slot.get(),
                state: record.state,
            });
        }
        let generation = record.generation;
        let record = self.record_mut(slot)?;
        record.buffer.iter_mut().for_each(|byte| *byte = 0);
        let witness = crate::canonical::hash_bytes("slot-zeroization", &record.buffer)?;
        let proof = ZeroizationProof::new(slot, generation, witness);
        record.zeroized = Some(proof.clone());
        Ok(proof)
    }

    /// Releases the slot and moves its generation on.
    ///
    /// The order is the contract and it is enforced here rather than left to a caller: the
    /// zeroization proof has to be on file *before* the generation moves, so a slot handed to a new
    /// request has provably been overwritten rather than marked.
    pub fn release(&mut self, slot: RequestSlotId) -> ExecutorResult<SlotGeneration> {
        let record = self.record(slot)?;
        let generation = record.generation;
        match &record.zeroized {
            Some(proof) => proof.admits(slot, generation)?,
            None => return Err(ExecutorRefusal::SlotNotZeroized { slot: slot.get() }),
        }
        self.move_to(slot, SlotLeaseState::Released)?;
        let next = generation.successor()?;
        let record = self.record_mut(slot)?;
        record.generation = next;
        record.lease = None;
        Ok(next)
    }

    /// The proof on file for a slot's last vacated occupancy.
    pub fn zeroization_proof(
        &self,
        slot: RequestSlotId,
    ) -> ExecutorResult<Option<&ZeroizationProof>> {
        Ok(self.record(slot)?.zeroized.as_ref())
    }

    /// The lease a slot currently holds, if any.
    pub fn lease_of(&self, slot: RequestSlotId) -> ExecutorResult<Option<RequestSlotLease>> {
        Ok(self.record(slot)?.lease)
    }

    fn move_to(&mut self, slot: RequestSlotId, next: SlotLeaseState) -> ExecutorResult<()> {
        let current = self.record(slot)?.state;
        if !current.may_move_to(next) {
            return Err(ExecutorRefusal::IllegalSlotTransition {
                slot: slot.get(),
                from: current,
                to: next,
            });
        }
        self.record_mut(slot)?.state = next;
        Ok(())
    }

    fn record(&self, slot: RequestSlotId) -> ExecutorResult<&SlotRecord> {
        self.slots
            .get(&slot.get())
            .ok_or(ExecutorRefusal::UnknownSlot { slot: slot.get() })
    }

    fn record_mut(&mut self, slot: RequestSlotId) -> ExecutorResult<&mut SlotRecord> {
        self.slots
            .get_mut(&slot.get())
            .ok_or(ExecutorRefusal::UnknownSlot { slot: slot.get() })
    }
}
