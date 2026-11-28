// =============================================================================
// File: admission.rs
// Description: Capacity admitted before anything is allocated. A request that cannot be served
//              without taking somebody else's reservation is refused here, not during a decode.
// Example: admission.reserve(ReservationRequest { .. })?
// =============================================================================

use crate::error::{ArithmeticSite, MemoryRefusal, MemoryResult, PoolKind, SizeSubject, Subject};
use crate::identity::ReservationId;
use crate::paging::ResourceClass;
use crate::space::MemorySpaceRegistry;
use std::collections::BTreeMap;
use std::num::NonZeroU64;
use tenta_core_types::MemorySpaceId;

/// What a caller asks the admission control to hold for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReservationRequest {
    pub space: MemorySpaceId,
    pub bytes: NonZeroU64,
    pub class: ResourceClass,
}

/// Capacity of one space, held for one caller.
///
/// The reservation holds its bytes whole from the moment it is admitted. It is not a hint and not
/// a high-water mark: an allocation by anybody else sees the reserved bytes as taken, which is
/// what makes the refusal happen before the allocation rather than during it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryReservation {
    id: ReservationId,
    space: MemorySpaceId,
    class: ResourceClass,
    bytes: u64,
    used: u64,
}

impl MemoryReservation {
    #[must_use]
    pub const fn id(&self) -> ReservationId {
        self.id
    }

    #[must_use]
    pub const fn space(&self) -> MemorySpaceId {
        self.space
    }

    #[must_use]
    pub const fn class(&self) -> ResourceClass {
        self.class
    }

    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    #[must_use]
    pub const fn used(&self) -> u64 {
        self.used
    }

    #[must_use]
    pub const fn remaining(&self) -> u64 {
        self.bytes.saturating_sub(self.used)
    }
}

/// What one space owes and to whom.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SpaceBudget {
    capacity: u64,
    reservations: BTreeMap<ReservationId, MemoryReservation>,
    unreserved_allocated: u64,
}

impl SpaceBudget {
    /// The sum of every reservation's whole size, refusing an overflow rather than wrapping into
    /// a small number that would make everything look available.
    fn reserved_total(&self) -> MemoryResult<u64> {
        let mut total = 0_u64;
        for reservation in self.reservations.values() {
            total = total
                .checked_add(reservation.bytes)
                .ok_or(MemoryRefusal::Overflow {
                    site: ArithmeticSite::ReservationTotal,
                })?;
        }
        Ok(total)
    }

    /// What is left for a caller holding no reservation.
    fn unreserved_available(&self) -> MemoryResult<u64> {
        let committed = self
            .reserved_total()?
            .checked_add(self.unreserved_allocated)
            .ok_or(MemoryRefusal::Overflow {
                site: ArithmeticSite::ReservationTotal,
            })?;
        Ok(self.capacity.saturating_sub(committed))
    }
}

/// The admission control of every space this runtime knows about.
///
/// One rule, stated once: nothing is handed out that would leave an admitted reservation unable to
/// be honoured. Both the reservation call and the allocation call go through it, and both refuse
/// with the numbers a caller needs to decide what to do next.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdmissionControl {
    budgets: BTreeMap<MemorySpaceId, SpaceBudget>,
    next_reservation: u64,
}

impl AdmissionControl {
    /// Builds the admission control over the registered spaces, taking each space's capacity from
    /// its descriptor. The capacities cannot drift from the spaces because they are not copied
    /// from anywhere else.
    pub fn over(spaces: &MemorySpaceRegistry) -> MemoryResult<Self> {
        let mut budgets = BTreeMap::new();
        for descriptor in spaces.iter() {
            budgets.insert(
                descriptor.id(),
                SpaceBudget {
                    capacity: descriptor.capacity_bytes(),
                    reservations: BTreeMap::new(),
                    unreserved_allocated: 0,
                },
            );
        }
        Ok(Self {
            budgets,
            next_reservation: 0,
        })
    }

    fn budget(&self, space: MemorySpaceId) -> MemoryResult<&SpaceBudget> {
        self.budgets.get(&space).ok_or(MemoryRefusal::Unknown {
            subject: Subject::Space(space),
        })
    }

    fn budget_mut(&mut self, space: MemorySpaceId) -> MemoryResult<&mut SpaceBudget> {
        self.budgets.get_mut(&space).ok_or(MemoryRefusal::Unknown {
            subject: Subject::Space(space),
        })
    }

    /// How much of a space is available to a caller holding no reservation.
    pub fn unreserved_available(&self, space: MemorySpaceId) -> MemoryResult<u64> {
        self.budget(space)?.unreserved_available()
    }

    /// Admits a reservation, or refuses with what is actually available.
    pub fn reserve(&mut self, request: ReservationRequest) -> MemoryResult<MemoryReservation> {
        let next = self
            .next_reservation
            .checked_add(1)
            .ok_or(MemoryRefusal::Overflow {
                site: ArithmeticSite::ReservationTotal,
            })?;
        let id = ReservationId::new(next)?;
        let budget = self.budget_mut(request.space)?;
        let available = budget.unreserved_available()?;
        if request.bytes.get() > available {
            return Err(MemoryRefusal::ReservationViolated {
                space: request.space,
                requested: request.bytes.get(),
                available,
            });
        }
        let reservation = MemoryReservation {
            id,
            space: request.space,
            class: request.class,
            bytes: request.bytes.get(),
            used: 0,
        };
        budget.reservations.insert(id, reservation);
        self.next_reservation = next;
        Ok(reservation)
    }

    /// The reservation as it stands now, refusing one nobody holds.
    pub fn reservation(&self, id: ReservationId) -> MemoryResult<MemoryReservation> {
        self.budgets
            .values()
            .find_map(|budget| budget.reservations.get(&id).copied())
            .ok_or(MemoryRefusal::Unknown {
                subject: Subject::Reservation(id),
            })
    }

    /// Gives a reservation back. Whatever it still holds returns to the space.
    pub fn release_reservation(&mut self, id: ReservationId) -> MemoryResult<()> {
        for budget in self.budgets.values_mut() {
            if budget.reservations.remove(&id).is_some() {
                return Ok(());
            }
        }
        Err(MemoryRefusal::Unknown {
            subject: Subject::Reservation(id),
        })
    }

    /// Charges bytes against a space, under a reservation or against what is unreserved.
    ///
    /// This is the call that has to refuse *before* the allocator runs. Three refusals: the
    /// reservation is held on another space, the reservation has less left than was asked for, or
    /// there is not enough unreserved capacity — and in the last case the number reported is what
    /// is genuinely free, not what would be free if reservations were ignored.
    pub fn charge(
        &mut self,
        space: MemorySpaceId,
        bytes: NonZeroU64,
        reservation: Option<ReservationId>,
    ) -> MemoryResult<()> {
        match reservation {
            Some(id) => {
                // Which space holds it is looked up before anything is borrowed mutably, because
                // "nobody holds it" and "somebody holds it on another space" are different
                // mistakes and must not collapse into one refusal.
                let holder = self
                    .budgets
                    .iter()
                    .find(|(_, budget)| budget.reservations.contains_key(&id))
                    .map(|(space, _)| *space)
                    .ok_or(MemoryRefusal::Unknown {
                        subject: Subject::Reservation(id),
                    })?;
                if holder != space {
                    return Err(MemoryRefusal::ReservationSpaceMismatch {
                        reservation: id,
                        expected: space,
                        found: holder,
                    });
                }
                let budget = self.budget_mut(space)?;
                let held = budget
                    .reservations
                    .get_mut(&id)
                    .ok_or(MemoryRefusal::Unknown {
                        subject: Subject::Reservation(id),
                    })?;
                let used = held
                    .used
                    .checked_add(bytes.get())
                    .ok_or(MemoryRefusal::Overflow {
                        site: ArithmeticSite::ReservationTotal,
                    })?;
                if used > held.bytes {
                    return Err(MemoryRefusal::ReservationOverdrawn {
                        reservation: id,
                        requested: bytes.get(),
                        remaining: held.remaining(),
                    });
                }
                held.used = used;
                Ok(())
            }
            None => {
                let budget = self.budget_mut(space)?;
                let available = budget.unreserved_available()?;
                if bytes.get() > available {
                    return Err(MemoryRefusal::ReservationViolated {
                        space,
                        requested: bytes.get(),
                        available,
                    });
                }
                budget.unreserved_allocated = budget
                    .unreserved_allocated
                    .checked_add(bytes.get())
                    .ok_or(MemoryRefusal::Overflow {
                        site: ArithmeticSite::ReservationTotal,
                    })?;
                Ok(())
            }
        }
    }

    /// Returns bytes charged earlier. A refund larger than what was charged is refused: it would
    /// invent capacity out of an accounting error.
    pub fn refund(
        &mut self,
        space: MemorySpaceId,
        bytes: u64,
        reservation: Option<ReservationId>,
    ) -> MemoryResult<()> {
        let budget = self.budgets.get_mut(&space).ok_or(MemoryRefusal::Unknown {
            subject: Subject::Space(space),
        })?;
        match reservation {
            Some(id) => {
                let held = budget
                    .reservations
                    .get_mut(&id)
                    .ok_or(MemoryRefusal::Unknown {
                        subject: Subject::Reservation(id),
                    })?;
                if bytes > held.used {
                    return Err(MemoryRefusal::Exhausted {
                        pool: PoolKind::Space(space),
                        requested: bytes,
                        available: held.used,
                    });
                }
                held.used -= bytes;
                Ok(())
            }
            None => {
                if bytes > budget.unreserved_allocated {
                    return Err(MemoryRefusal::Exhausted {
                        pool: PoolKind::Space(space),
                        requested: bytes,
                        available: budget.unreserved_allocated,
                    });
                }
                budget.unreserved_allocated -= bytes;
                Ok(())
            }
        }
    }

    /// Checks that a reservation has room for a number of bytes, without charging them.
    ///
    /// The whole cost of a transfer — payload *and* staging — goes through here before a ticket
    /// exists, and both halves are charged afterwards. An earlier version admitted the sum and
    /// charged only the payload, so two staged moves each passed a check neither of them paid for.
    pub fn admit_against(&self, reservation: ReservationId, bytes: u64) -> MemoryResult<()> {
        let held = self.reservation(reservation)?;
        if bytes == 0 {
            return Err(MemoryRefusal::ZeroSize {
                subject: SizeSubject::Transfer,
            });
        }
        if bytes > held.remaining() {
            return Err(MemoryRefusal::TransferCostNotReserved {
                reservation,
                required: bytes,
                remaining: held.remaining(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::{DurabilityClass, MemorySpaceDescriptor};

    fn space_id(raw: u64) -> MemorySpaceId {
        MemorySpaceId::new(raw).expect("non-zero")
    }

    fn bytes(raw: u64) -> NonZeroU64 {
        NonZeroU64::new(raw).expect("non-zero")
    }

    fn admission(capacity: u64) -> AdmissionControl {
        let mut spaces = MemorySpaceRegistry::new();
        spaces
            .register(
                MemorySpaceDescriptor::new(space_id(1), bytes(capacity))
                    .with_durability(DurabilityClass::Volatile),
            )
            .expect("first");
        spaces
            .register(
                MemorySpaceDescriptor::new(space_id(2), bytes(capacity))
                    .with_durability(DurabilityClass::Volatile),
            )
            .expect("second");
        AdmissionControl::over(&spaces).expect("budgets over registered spaces")
    }

    #[test]
    fn admission_refuses_before_oom() {
        let mut admission = admission(1000);
        let held = admission
            .reserve(ReservationRequest {
                space: space_id(1),
                bytes: bytes(750),
                class: ResourceClass::State,
            })
            .expect("three quarters is available");

        // An unreserved allocation of half the space is refused, and the number it is refused
        // with is what is genuinely free — not what would be free if the reservation were ignored.
        assert_eq!(
            admission.charge(space_id(1), bytes(500), None),
            Err(MemoryRefusal::ReservationViolated {
                space: space_id(1),
                requested: 500,
                available: 250,
            })
        );
        // Nothing was allocated by the refusal: the space is exactly as it was.
        assert_eq!(
            admission.unreserved_available(space_id(1)).expect("known"),
            250
        );
        // What does fit, fits.
        admission
            .charge(space_id(1), bytes(250), None)
            .expect("the last unreserved byte");
        assert_eq!(
            admission.unreserved_available(space_id(1)).expect("known"),
            0
        );
        // And the holder of the reservation can still use every byte of it: the refusal above
        // protected exactly this.
        admission
            .charge(space_id(1), bytes(750), Some(held.id()))
            .expect("the reservation is whole");
        assert_eq!(
            admission.reservation(held.id()).expect("held").remaining(),
            0
        );
    }

    #[test]
    fn a_reservation_cannot_be_overdrawn_or_spent_on_another_space() {
        let mut admission = admission(1000);
        let held = admission
            .reserve(ReservationRequest {
                space: space_id(1),
                bytes: bytes(100),
                class: ResourceClass::Weights,
            })
            .expect("available");
        assert_eq!(
            admission.charge(space_id(1), bytes(101), Some(held.id())),
            Err(MemoryRefusal::ReservationOverdrawn {
                reservation: held.id(),
                requested: 101,
                remaining: 100,
            })
        );
        // The same reservation, named against the other space, is a mismatch rather than an
        // unknown reservation: the two are different mistakes and lead to different fixes.
        assert_eq!(
            admission.charge(space_id(2), bytes(10), Some(held.id())),
            Err(MemoryRefusal::ReservationSpaceMismatch {
                reservation: held.id(),
                expected: space_id(2),
                found: space_id(1),
            })
        );
        // A reservation nobody holds is unknown.
        let ghost = ReservationId::new(99).expect("non-zero");
        assert_eq!(
            admission.charge(space_id(1), bytes(10), Some(ghost)),
            Err(MemoryRefusal::Unknown {
                subject: Subject::Reservation(ghost)
            })
        );
    }

    #[test]
    fn two_reservations_cannot_hold_the_same_bytes() {
        // The shape of the defect this exists to stop: two callers each admitted for most of one
        // space, both believing they can allocate.
        let mut admission = admission(1000);
        admission
            .reserve(ReservationRequest {
                space: space_id(1),
                bytes: bytes(600),
                class: ResourceClass::State,
            })
            .expect("first");
        assert_eq!(
            admission.reserve(ReservationRequest {
                space: space_id(1),
                bytes: bytes(600),
                class: ResourceClass::State,
            }),
            Err(MemoryRefusal::ReservationViolated {
                space: space_id(1),
                requested: 600,
                available: 400,
            })
        );
        // And releasing the first gives the capacity back.
        let first = ReservationId::new(1).expect("non-zero");
        admission.release_reservation(first).expect("held");
        assert_eq!(
            admission.unreserved_available(space_id(1)).expect("known"),
            1000
        );
        assert_eq!(
            admission.release_reservation(first),
            Err(MemoryRefusal::Unknown {
                subject: Subject::Reservation(first)
            })
        );
    }

    #[test]
    fn a_transfer_cost_that_is_not_reserved_is_refused() {
        let mut admission = admission(1000);
        let held = admission
            .reserve(ReservationRequest {
                space: space_id(1),
                bytes: bytes(100),
                class: ResourceClass::State,
            })
            .expect("available");
        // The sum of payload and staging is what is admitted, and staging is charged as well as
        // admitted — so a second staged move sees the first one's bytes gone.
        assert_eq!(
            admission.admit_against(held.id(), 120),
            Err(MemoryRefusal::TransferCostNotReserved {
                reservation: held.id(),
                required: 120,
                remaining: 100,
            })
        );
        assert_eq!(admission.admit_against(held.id(), 100), Ok(()));
        assert_eq!(
            admission.admit_against(held.id(), 0),
            Err(MemoryRefusal::ZeroSize {
                subject: SizeSubject::Transfer
            })
        );

        // Two staged moves of 60 each: the first charges, the second is refused. Before the
        // staging half was charged, both admitted and 120 bytes of cost lived in a 100-byte
        // reservation.
        admission
            .charge(space_id(1), bytes(60), Some(held.id()))
            .expect("the first move");
        assert_eq!(
            admission.admit_against(held.id(), 60),
            Err(MemoryRefusal::TransferCostNotReserved {
                reservation: held.id(),
                required: 60,
                remaining: 40,
            })
        );
    }

    #[test]
    fn a_refund_cannot_invent_capacity() {
        let mut admission = admission(1000);
        admission
            .charge(space_id(1), bytes(100), None)
            .expect("available");
        assert!(matches!(
            admission.refund(space_id(1), 101, None),
            Err(MemoryRefusal::Exhausted { .. })
        ));
        admission.refund(space_id(1), 100, None).expect("charged");
        assert_eq!(
            admission.unreserved_available(space_id(1)).expect("known"),
            1000
        );
    }
}
