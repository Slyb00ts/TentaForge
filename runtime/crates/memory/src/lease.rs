// =============================================================================
// File: lease.rs
// Description: Leases, the events they wait on, and the transfer tickets that carry a cost. A
//              resource is not released while a lease is alive, and the refusal says which lease.
// Example: ledger.release_buffer(buffer)  // Err(ReleaseBlockedByLease { .. })
// =============================================================================

use crate::error::{MemoryRefusal, MemoryResult, Subject};
use crate::identity::{BufferId, BufferLeaseId, EventId, ReservationId, TransferId};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tenta_core_types::MemorySpaceId;
use tenta_tensor::AccessMode;

/// One claim on a buffer, held for as long as the events behind it are outstanding.
///
/// The events are part of the lease rather than beside it. A lease that could be released while an
/// event it started was still in flight would be a lease that protects nothing, which is the exact
/// shape of the defect invariant 13 exists to prevent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferLease {
    id: BufferLeaseId,
    buffer: BufferId,
    space: MemorySpaceId,
    access: AccessMode,
    protecting_events: BTreeSet<EventId>,
}

impl BufferLease {
    #[must_use]
    pub const fn id(&self) -> BufferLeaseId {
        self.id
    }

    #[must_use]
    pub const fn buffer(&self) -> BufferId {
        self.buffer
    }

    #[must_use]
    pub const fn space(&self) -> MemorySpaceId {
        self.space
    }

    #[must_use]
    pub const fn access(&self) -> AccessMode {
        self.access
    }

    pub fn protecting_events(&self) -> impl Iterator<Item = EventId> + '_ {
        self.protecting_events.iter().copied()
    }
}

/// What the ledger says about whether a buffer is still held.
///
/// The point of the type is that **only** [`LeaseLedger::observe`] can build one. A residency
/// transition that needed a `lease_active: bool` would take whatever its caller claimed, and the
/// caller is never the party that knows — the ledger is. The field is private and there is no
/// public constructor, so an observation is always something the ledger said.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeaseObservation {
    buffer: BufferId,
    leased: bool,
}

impl LeaseObservation {
    #[must_use]
    pub const fn buffer(self) -> BufferId {
        self.buffer
    }

    #[must_use]
    pub const fn is_leased(self) -> bool {
        self.leased
    }
}

/// What a transfer is for.
///
/// The four asynchronous operations of chapter 16 are one kind each rather than one flag: what a
/// planner does about a prefetch that is late and about a writeback that is late are different
/// things.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TransferKind {
    Prefetch,
    Writeback,
    Eviction,
    Migration,
}

impl fmt::Display for TransferKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Prefetch => "prefetch",
            Self::Writeback => "writeback",
            Self::Eviction => "eviction",
            Self::Migration => "migration",
        })
    }
}

/// Whether the copy goes through an intermediate buffer, and how much of one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StagingPlan {
    /// Source and target are reachable from each other; nothing is staged.
    None,
    /// The copy lands in a staging buffer first. The bytes are stated because they are part of the
    /// cost admitted before the ticket exists.
    Through { space: MemorySpaceId, bytes: u64 },
}

impl StagingPlan {
    #[must_use]
    pub const fn bytes(self) -> u64 {
        match self {
            Self::None => 0,
            Self::Through { bytes, .. } => bytes,
        }
    }
}

/// What a transfer costs, as a value that existed before the transfer was issued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransferCost {
    pub payload_bytes: u64,
    pub staging: StagingPlan,
    /// The reservation the cost was admitted against. A ticket without one cannot be built.
    pub reservation: ReservationId,
    /// Payload and staging together, as admitted.
    pub admitted_bytes: u64,
}

/// One asynchronous data movement, its event and its cost.
///
/// Prefetch, writeback, eviction and migration all come out of here, and all of them are
/// asynchronous: the ticket names the event a caller waits on, and the leases that hold the source
/// and the target open until it completes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransferTicket {
    id: TransferId,
    kind: TransferKind,
    source: MemorySpaceId,
    target: MemorySpaceId,
    event: EventId,
    source_lease: BufferLeaseId,
    target_lease: BufferLeaseId,
    cost: TransferCost,
}

impl TransferTicket {
    #[must_use]
    pub const fn id(&self) -> TransferId {
        self.id
    }

    #[must_use]
    pub const fn kind(&self) -> TransferKind {
        self.kind
    }

    #[must_use]
    pub const fn source(&self) -> MemorySpaceId {
        self.source
    }

    #[must_use]
    pub const fn target(&self) -> MemorySpaceId {
        self.target
    }

    #[must_use]
    pub const fn event(&self) -> EventId {
        self.event
    }

    #[must_use]
    pub const fn source_lease(&self) -> BufferLeaseId {
        self.source_lease
    }

    #[must_use]
    pub const fn target_lease(&self) -> BufferLeaseId {
        self.target_lease
    }

    #[must_use]
    pub const fn cost(&self) -> TransferCost {
        self.cost
    }
}

/// One allocation as the ledger sees it: how big it is, whose space it is in, and whether somebody
/// has asked for it to go away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BufferRecord {
    space: MemorySpaceId,
    bytes: u64,
    reservation: Option<ReservationId>,
    release_requested: bool,
}

/// The ledger of buffers, leases and events.
///
/// It is the only place that decides whether something may be freed. Two rules, and both of them
/// are refusals rather than deferrals dressed up as success:
///
/// - a lease whose events have not all completed cannot be released;
/// - a buffer with a live lease cannot be released.
///
/// The *resource* release is deferred — the buffer stays until the last lease goes — but the call
/// says so. An `Ok` that meant "noted, later" would be indistinguishable from an `Ok` that meant
/// "freed", and a caller would have no way to tell whether it may reuse the space.
#[derive(Clone, Debug, Default)]
pub struct LeaseLedger {
    buffers: BTreeMap<BufferId, BufferRecord>,
    leases: BTreeMap<BufferLeaseId, BufferLease>,
    by_buffer: BTreeMap<BufferId, BTreeSet<BufferLeaseId>>,
    completed_events: BTreeSet<EventId>,
    pending_events: BTreeSet<EventId>,
    next_lease: u64,
    next_event: u64,
    next_transfer: u64,
}

impl LeaseLedger {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records an allocation the ledger will be asked about later.
    pub fn record_buffer(
        &mut self,
        buffer: BufferId,
        space: MemorySpaceId,
        bytes: u64,
        reservation: Option<ReservationId>,
    ) -> MemoryResult<()> {
        if self.buffers.contains_key(&buffer) {
            return Err(MemoryRefusal::Duplicate {
                subject: Subject::Buffer(buffer),
            });
        }
        self.buffers.insert(
            buffer,
            BufferRecord {
                space,
                bytes,
                reservation,
                release_requested: false,
            },
        );
        Ok(())
    }

    /// What a buffer costs and where it lives, for the refund a release owes the admission control.
    pub fn buffer_charge(
        &self,
        buffer: BufferId,
    ) -> MemoryResult<(MemorySpaceId, u64, Option<ReservationId>)> {
        let record = self.buffers.get(&buffer).ok_or(MemoryRefusal::Unknown {
            subject: Subject::Buffer(buffer),
        })?;
        Ok((record.space, record.bytes, record.reservation))
    }

    /// Opens an event nothing has completed yet.
    pub fn open_event(&mut self) -> MemoryResult<EventId> {
        let next = self
            .next_event
            .checked_add(1)
            .ok_or(MemoryRefusal::Overflow {
                site: crate::error::ArithmeticSite::IdentityCounter,
            })?;
        let event = EventId::new(next)?;
        self.pending_events.insert(event);
        self.next_event = next;
        Ok(event)
    }

    /// Marks an event complete, refusing a second completion.
    ///
    /// Completing twice would retire a second lease's protection with one hardware signal, and the
    /// second lease would then be released while its own event was still outstanding.
    pub fn complete_event(&mut self, event: EventId) -> MemoryResult<()> {
        if self.completed_events.contains(&event) {
            return Err(MemoryRefusal::EventAlreadyCompleted { event });
        }
        if !self.pending_events.remove(&event) {
            return Err(MemoryRefusal::Unknown {
                subject: Subject::Event(event),
            });
        }
        self.completed_events.insert(event);
        Ok(())
    }

    #[must_use]
    pub fn event_completed(&self, event: EventId) -> bool {
        self.completed_events.contains(&event)
    }

    /// Takes a lease on a buffer, protected by zero or more events.
    pub fn take_lease(
        &mut self,
        buffer: BufferId,
        access: AccessMode,
        events: &[EventId],
    ) -> MemoryResult<BufferLease> {
        let record = *self.buffers.get(&buffer).ok_or(MemoryRefusal::Unknown {
            subject: Subject::Buffer(buffer),
        })?;
        for event in events {
            if !self.pending_events.contains(event) && !self.completed_events.contains(event) {
                return Err(MemoryRefusal::Unknown {
                    subject: Subject::Event(*event),
                });
            }
        }
        let next = self
            .next_lease
            .checked_add(1)
            .ok_or(MemoryRefusal::Overflow {
                site: crate::error::ArithmeticSite::IdentityCounter,
            })?;
        let id = BufferLeaseId::new(next)?;
        let lease = BufferLease {
            id,
            buffer,
            space: record.space,
            access,
            protecting_events: events.iter().copied().collect(),
        };
        self.leases.insert(id, lease.clone());
        self.by_buffer.entry(buffer).or_default().insert(id);
        self.next_lease = next;
        Ok(lease)
    }

    /// The lease as the ledger holds it.
    pub fn lease(&self, id: BufferLeaseId) -> MemoryResult<&BufferLease> {
        self.leases.get(&id).ok_or(MemoryRefusal::Unknown {
            subject: Subject::Lease(id),
        })
    }

    /// Whether any lease is still holding this buffer.
    #[must_use]
    pub fn buffer_is_leased(&self, buffer: BufferId) -> bool {
        self.by_buffer
            .get(&buffer)
            .is_some_and(|leases| !leases.is_empty())
    }

    /// Releases a lease, refusing while any of its events is outstanding.
    ///
    /// The refusal names the first outstanding event, so a caller knows what to wait on rather
    /// than being told to try again.
    pub fn release_lease(&mut self, id: BufferLeaseId) -> MemoryResult<()> {
        let lease = self.leases.get(&id).ok_or(MemoryRefusal::Unknown {
            subject: Subject::Lease(id),
        })?;
        for event in &lease.protecting_events {
            if !self.completed_events.contains(event) {
                return Err(MemoryRefusal::LeaseProtectedByEvent {
                    lease: id,
                    event: *event,
                });
            }
        }
        let buffer = lease.buffer;
        self.leases.remove(&id);
        if let Some(leases) = self.by_buffer.get_mut(&buffer) {
            leases.remove(&id);
            if leases.is_empty() {
                self.by_buffer.remove(&buffer);
            }
        }
        Ok(())
    }

    /// Releases a buffer, refusing while a lease still holds it.
    ///
    /// The request is remembered: [`Self::release_requested`] answers afterwards, so a caller that
    /// wanted the buffer gone can tell a refusal from a resource it never asked to free.
    pub fn release_buffer(&mut self, buffer: BufferId) -> MemoryResult<()> {
        if !self.buffers.contains_key(&buffer) {
            return Err(MemoryRefusal::Unknown {
                subject: Subject::Buffer(buffer),
            });
        }
        if let Some(lease) = self
            .by_buffer
            .get(&buffer)
            .and_then(|leases| leases.iter().next().copied())
        {
            if let Some(record) = self.buffers.get_mut(&buffer) {
                record.release_requested = true;
            }
            return Err(MemoryRefusal::ReleaseBlockedByLease { buffer, lease });
        }
        self.buffers.remove(&buffer);
        Ok(())
    }

    /// Whether somebody has already asked for this buffer to go away and been refused.
    #[must_use]
    pub fn release_requested(&self, buffer: BufferId) -> bool {
        self.buffers
            .get(&buffer)
            .is_some_and(|record| record.release_requested)
    }

    /// Issues a transfer ticket over two leases and one event.
    ///
    /// The cost is passed in already admitted: this function does not compute it and cannot be
    /// used to smuggle one past the admission control, because the reservation it names is inside
    /// the cost.
    #[allow(clippy::too_many_arguments)]
    pub fn issue_transfer(
        &mut self,
        kind: TransferKind,
        source: MemorySpaceId,
        target: MemorySpaceId,
        source_lease: BufferLeaseId,
        target_lease: BufferLeaseId,
        event: EventId,
        cost: TransferCost,
    ) -> MemoryResult<TransferTicket> {
        self.lease(source_lease)?;
        self.lease(target_lease)?;
        if !self.pending_events.contains(&event) {
            return Err(MemoryRefusal::Unknown {
                subject: Subject::Event(event),
            });
        }
        let next = self
            .next_transfer
            .checked_add(1)
            .ok_or(MemoryRefusal::Overflow {
                site: crate::error::ArithmeticSite::IdentityCounter,
            })?;
        let id = TransferId::new(next)?;
        self.next_transfer = next;
        Ok(TransferTicket {
            id,
            kind,
            source,
            target,
            event,
            source_lease,
            target_lease,
            cost,
        })
    }

    /// What this ledger says about a buffer, refusing one it does not know.
    ///
    /// Refusing the unknown buffer matters: an observation of a buffer nobody recorded would say
    /// "not leased", which is true and useless — it is the answer an attacker wants when the
    /// question is whether anything still protects the bytes.
    pub fn observe(&self, buffer: BufferId) -> MemoryResult<LeaseObservation> {
        if !self.buffers.contains_key(&buffer) {
            return Err(MemoryRefusal::Unknown {
                subject: Subject::Buffer(buffer),
            });
        }
        Ok(LeaseObservation {
            buffer,
            leased: self.buffer_is_leased(buffer),
        })
    }

    /// Every lease currently holding a buffer.
    #[must_use]
    pub fn leases_for(&self, buffer: BufferId) -> Vec<BufferLeaseId> {
        self.by_buffer
            .get(&buffer)
            .map(|leases| leases.iter().copied().collect())
            .unwrap_or_default()
    }

    /// Abandons an event nothing will ever signal.
    ///
    /// This is the unwind half of [`Self::open_event`]: a move that fails after opening its event
    /// must not leave a pending event behind, because a later lease could be taken against it and
    /// would then wait for a completion that is never coming. Refuses an event that has already
    /// completed — retiring a completed event is a different operation and would hide a bug.
    pub fn abandon_event(&mut self, event: EventId) -> MemoryResult<()> {
        if self.completed_events.contains(&event) {
            return Err(MemoryRefusal::EventAlreadyCompleted { event });
        }
        if !self.pending_events.remove(&event) {
            return Err(MemoryRefusal::Unknown {
                subject: Subject::Event(event),
            });
        }
        Ok(())
    }

    /// Releases a lease during an unwind, ignoring the events that still protect it.
    ///
    /// The ordinary [`Self::release_lease`] refuses while an event is outstanding, which is the
    /// rule. This is the exception the rule needs in exactly one place: a lease taken moments ago
    /// by an operation that is now failing, whose event is being abandoned in the same breath. It
    /// is `pub(crate)` because the only legitimate caller is the manager's own unwind.
    pub(crate) fn force_release_lease(&mut self, id: BufferLeaseId) -> MemoryResult<()> {
        let lease = self.leases.remove(&id).ok_or(MemoryRefusal::Unknown {
            subject: Subject::Lease(id),
        })?;
        if let Some(leases) = self.by_buffer.get_mut(&lease.buffer) {
            leases.remove(&id);
            if leases.is_empty() {
                self.by_buffer.remove(&lease.buffer);
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn live_leases(&self) -> usize {
        self.leases.len()
    }

    #[must_use]
    pub fn live_buffers(&self) -> usize {
        self.buffers.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer(raw: u64) -> BufferId {
        BufferId::new(raw).expect("non-zero")
    }

    fn space() -> MemorySpaceId {
        MemorySpaceId::new(1).expect("non-zero")
    }

    fn ledger_with_buffer() -> LeaseLedger {
        let mut ledger = LeaseLedger::new();
        ledger
            .record_buffer(buffer(1), space(), 4096, None)
            .expect("first record");
        ledger
    }

    #[test]
    fn release_blocked_by_active_lease() {
        let mut ledger = ledger_with_buffer();
        let event = ledger.open_event().expect("an event");
        let lease = ledger
            .take_lease(buffer(1), AccessMode::ReadOnly, &[event])
            .expect("a lease");

        // The buffer cannot go while the lease holds it, and the refusal names the lease.
        assert_eq!(
            ledger.release_buffer(buffer(1)),
            Err(MemoryRefusal::ReleaseBlockedByLease {
                buffer: buffer(1),
                lease: lease.id(),
            })
        );
        // The request is remembered, and the buffer is still there.
        assert!(ledger.release_requested(buffer(1)));
        assert_eq!(ledger.live_buffers(), 1);

        // The lease cannot go while the event is outstanding, and the refusal names the event.
        assert_eq!(
            ledger.release_lease(lease.id()),
            Err(MemoryRefusal::LeaseProtectedByEvent {
                lease: lease.id(),
                event,
            })
        );

        // The event completes; now the lease goes, and then the buffer.
        ledger.complete_event(event).expect("the event was pending");
        ledger.release_lease(lease.id()).expect("no events left");
        assert!(!ledger.buffer_is_leased(buffer(1)));
        ledger.release_buffer(buffer(1)).expect("no leases left");
        assert_eq!(ledger.live_buffers(), 0);
        assert_eq!(ledger.live_leases(), 0);
    }

    #[test]
    fn a_second_lease_keeps_the_buffer_after_the_first_goes() {
        // The attack this answers: release the buffer once every *one* lease has gone, rather than
        // every lease.
        let mut ledger = ledger_with_buffer();
        let first = ledger
            .take_lease(buffer(1), AccessMode::ReadOnly, &[])
            .expect("a lease");
        let second = ledger
            .take_lease(buffer(1), AccessMode::ReadOnly, &[])
            .expect("a second lease");
        ledger.release_lease(first.id()).expect("no events");
        assert_eq!(
            ledger.release_buffer(buffer(1)),
            Err(MemoryRefusal::ReleaseBlockedByLease {
                buffer: buffer(1),
                lease: second.id(),
            })
        );
        ledger.release_lease(second.id()).expect("no events");
        ledger.release_buffer(buffer(1)).expect("nothing holds it");
    }

    #[test]
    fn an_event_completes_once() {
        let mut ledger = ledger_with_buffer();
        let event = ledger.open_event().expect("an event");
        ledger.complete_event(event).expect("pending");
        assert_eq!(
            ledger.complete_event(event),
            Err(MemoryRefusal::EventAlreadyCompleted { event })
        );
        let ghost = EventId::new(99).expect("non-zero");
        assert_eq!(
            ledger.complete_event(ghost),
            Err(MemoryRefusal::Unknown {
                subject: Subject::Event(ghost)
            })
        );
        // A lease cannot be taken on an event nobody opened, either: the protection has to be
        // real before it can be relied on.
        assert_eq!(
            ledger.take_lease(buffer(1), AccessMode::ReadOnly, &[ghost]),
            Err(MemoryRefusal::Unknown {
                subject: Subject::Event(ghost)
            })
        );
    }

    #[test]
    fn a_lease_waits_on_every_one_of_its_events() {
        let mut ledger = ledger_with_buffer();
        let first = ledger.open_event().expect("an event");
        let second = ledger.open_event().expect("another event");
        let lease = ledger
            .take_lease(buffer(1), AccessMode::ReadWrite, &[first, second])
            .expect("a lease");
        ledger.complete_event(first).expect("pending");
        assert_eq!(
            ledger.release_lease(lease.id()),
            Err(MemoryRefusal::LeaseProtectedByEvent {
                lease: lease.id(),
                event: second,
            })
        );
        ledger.complete_event(second).expect("pending");
        ledger.release_lease(lease.id()).expect("both completed");
    }

    #[test]
    fn a_ticket_needs_two_leases_and_a_pending_event() {
        let mut ledger = ledger_with_buffer();
        ledger
            .record_buffer(buffer(2), space(), 4096, None)
            .expect("second record");
        let event = ledger.open_event().expect("an event");
        let source = ledger
            .take_lease(buffer(1), AccessMode::ReadOnly, &[event])
            .expect("a lease");
        let target = ledger
            .take_lease(buffer(2), AccessMode::WriteOnly, &[event])
            .expect("a lease");
        let cost = TransferCost {
            payload_bytes: 4096,
            staging: StagingPlan::None,
            reservation: ReservationId::new(1).expect("non-zero"),
            admitted_bytes: 4096,
        };
        let ticket = ledger
            .issue_transfer(
                TransferKind::Migration,
                space(),
                space(),
                source.id(),
                target.id(),
                event,
                cost,
            )
            .expect("both leases and the event exist");
        assert_eq!(ticket.event(), event);
        assert_eq!(ticket.cost().admitted_bytes, 4096);

        // Once the event has completed it is no longer something a new ticket can wait on.
        ledger.complete_event(event).expect("pending");
        assert_eq!(
            ledger.issue_transfer(
                TransferKind::Prefetch,
                space(),
                space(),
                source.id(),
                target.id(),
                event,
                cost,
            ),
            Err(MemoryRefusal::Unknown {
                subject: Subject::Event(event)
            })
        );
    }
}
