// =============================================================================
// File: reservation.rs
// Description: The budget ledger admission reserves from, and the complete reservation a work item
//              carries.
// Example: let held = ledger.reserve(&request)?;
// =============================================================================

//! Chapter 24 says admission reserves the resources *before* the request is accepted. The failure
//! that sentence exists to prevent is a request that is accepted and discovers at its first step
//! that the budget it was accounted was already spent, so two properties are structural here.
//!
//! **A reservation is complete or it does not exist.** The five kinds are
//! [`tenta_request_runtime::ReservationKind::ALL`] — `TF-P02-019`'s list, not a second one — and
//! [`ResourceReservation::complete`] walks it and refuses the first kind that is absent. There is
//! no constructor that takes a subset, so a partial reservation has no representation.
//!
//! **A reservation is not copyable.** No `Clone`, no `Copy`. Two holders of one reservation are two
//! requests believing the same bytes are theirs, which is the double-spend the ledger exists to
//! prevent.
//!
//! The ledger itself is deliberately plain and synchronous. What makes the last unit of a budget
//! safe is not the ledger but the lock around it in [`crate::admission::RequestAdmission`]: the
//! check and the write are one critical section, so "there is enough" cannot be true at the moment
//! it is read and false at the moment it is acted on.

use crate::error::{OverflowSite, SchedulerRefusal, SchedulerResult};
use crate::objective::HardConstraint;
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;
use tenta_request_runtime::{Reservation, ReservationKind};

/// One reservation, as the ledger knows it.
///
/// It is the handle a release gives back, so a caller cannot return a reservation the ledger never
/// issued and inflate a budget by doing so.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReservationTicket(NonZeroU64);

impl ReservationTicket {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for ReservationTicket {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "reservation:{}", self.0.get())
    }
}

/// What a request asks the ledger for, one amount per kind.
///
/// The same completeness rule as the grant: a request that names four kinds is a request whose
/// fifth budget nobody decided, and the first step that needs it would be the one to find out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetRequest {
    amounts: BTreeMap<ReservationKind, u64>,
}

impl BudgetRequest {
    /// Builds a request, refusing an absent kind, a repeated one and an amount of nothing.
    pub fn of(amounts: &[(ReservationKind, u64)]) -> SchedulerResult<Self> {
        let mut map = BTreeMap::new();
        for (kind, amount) in amounts {
            if *amount == 0 {
                return Err(SchedulerRefusal::ReservationIncomplete { kind: *kind });
            }
            if map.insert(*kind, *amount).is_some() {
                return Err(SchedulerRefusal::ReservationRepeated { kind: *kind });
            }
        }
        for kind in ReservationKind::ALL {
            if !map.contains_key(kind) {
                return Err(SchedulerRefusal::ReservationIncomplete { kind: *kind });
            }
        }
        Ok(Self { amounts: map })
    }

    /// What this request asks of one kind.
    pub fn amount_of(&self, kind: ReservationKind) -> SchedulerResult<u64> {
        self.amounts
            .get(&kind)
            .copied()
            .ok_or(SchedulerRefusal::ReservationIncomplete { kind })
    }
}

/// Every reservation a work item holds, or none.
///
/// The grants are `TF-P02-019`'s [`Reservation`], so what the scheduler grants and what the request
/// flow requires are the same values rather than two lists that have to agree.
#[derive(Debug, PartialEq, Eq)]
pub struct ResourceReservation {
    ticket: ReservationTicket,
    grants: Vec<Reservation>,
}

impl ResourceReservation {
    /// Assembles the reservation, refusing the first kind that is absent or granted twice.
    ///
    /// The order of the refusal is [`ReservationKind::ALL`]'s, so the message does not depend on
    /// the order the grants happened to arrive in.
    pub fn complete(ticket: ReservationTicket, grants: Vec<Reservation>) -> SchedulerResult<Self> {
        for kind in ReservationKind::ALL {
            let count = grants.iter().filter(|grant| grant.kind() == *kind).count();
            match count {
                0 => return Err(SchedulerRefusal::ReservationIncomplete { kind: *kind }),
                1 => {}
                _ => return Err(SchedulerRefusal::ReservationRepeated { kind: *kind }),
            }
        }
        let mut grants = grants;
        grants.sort_by_key(|grant| grant.kind());
        Ok(Self { ticket, grants })
    }

    #[must_use]
    pub const fn ticket(&self) -> ReservationTicket {
        self.ticket
    }

    #[must_use]
    pub fn grants(&self) -> &[Reservation] {
        &self.grants
    }

    /// What one kind granted.
    pub fn amount_of(&self, kind: ReservationKind) -> SchedulerResult<u64> {
        self.grants
            .iter()
            .find(|grant| grant.kind() == kind)
            .map(|grant| grant.amount())
            .ok_or(SchedulerRefusal::ReservationIncomplete { kind })
    }

    /// The grants, for the request flow that turns them into its own complete set.
    ///
    /// It consumes the reservation because handing the grants on is handing the reservation on:
    /// two owners of one grant is the double-spend this type exists to make unrepresentable.
    #[must_use]
    pub fn into_grants(self) -> Vec<Reservation> {
        self.grants
    }
}

/// One budget, with what it holds and what is out on loan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Budget {
    capacity: u64,
    reserved: u64,
}

/// The budgets admission reserves from.
///
/// It is not internally synchronised on purpose. Locking belongs one layer up, around the *whole*
/// decision, because the property chapter 24 needs is that the check and the write are one
/// critical section — and a ledger with a lock per method cannot give that.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetLedger {
    budgets: BTreeMap<ReservationKind, Budget>,
    outstanding: BTreeMap<u64, BTreeMap<ReservationKind, u64>>,
    next_ticket: u64,
}

impl BudgetLedger {
    /// Declares the capacities, refusing an absent kind, a repeated one and a capacity of nothing.
    pub fn declared(capacities: &[(ReservationKind, u64)]) -> SchedulerResult<Self> {
        let mut budgets = BTreeMap::new();
        for (kind, capacity) in capacities {
            if *capacity == 0 {
                return Err(SchedulerRefusal::BudgetIsEmpty { kind: *kind });
            }
            if budgets
                .insert(
                    *kind,
                    Budget {
                        capacity: *capacity,
                        reserved: 0,
                    },
                )
                .is_some()
            {
                return Err(SchedulerRefusal::ReservationRepeated { kind: *kind });
            }
        }
        for kind in ReservationKind::ALL {
            if !budgets.contains_key(kind) {
                return Err(SchedulerRefusal::BudgetIsEmpty { kind: *kind });
            }
        }
        Ok(Self {
            budgets,
            outstanding: BTreeMap::new(),
            next_ticket: 1,
        })
    }

    /// What one kind still has free.
    pub fn available(&self, kind: ReservationKind) -> SchedulerResult<u64> {
        let budget = self
            .budgets
            .get(&kind)
            .ok_or(SchedulerRefusal::BudgetIsEmpty { kind })?;
        Ok(budget.capacity.saturating_sub(budget.reserved))
    }

    /// Takes the whole request or none of it.
    ///
    /// Every kind is checked before any kind is written, so a request that cannot be served leaves
    /// the ledger exactly as it found it. A partial reservation is what would let a request be
    /// accepted with four budgets and refused on the fifth, holding the four until somebody noticed.
    pub fn reserve(&mut self, request: &BudgetRequest) -> SchedulerResult<ResourceReservation> {
        for kind in ReservationKind::ALL {
            let requested = request.amount_of(*kind)?;
            let available = self.available(*kind)?;
            if requested > available {
                return Err(SchedulerRefusal::BudgetExhausted {
                    kind: *kind,
                    requested,
                    available,
                });
            }
        }
        let raw = self.next_ticket;
        let ticket =
            NonZeroU64::new(raw)
                .map(ReservationTicket)
                .ok_or(SchedulerRefusal::Overflow {
                    site: OverflowSite::IdentityCounter,
                })?;
        self.next_ticket = raw.checked_add(1).ok_or(SchedulerRefusal::Overflow {
            site: OverflowSite::IdentityCounter,
        })?;

        let mut grants = Vec::with_capacity(ReservationKind::ALL.len());
        let mut taken = BTreeMap::new();
        for kind in ReservationKind::ALL {
            let requested = request.amount_of(*kind)?;
            let budget = self
                .budgets
                .get_mut(kind)
                .ok_or(SchedulerRefusal::BudgetIsEmpty { kind: *kind })?;
            budget.reserved =
                budget
                    .reserved
                    .checked_add(requested)
                    .ok_or(SchedulerRefusal::Overflow {
                        site: OverflowSite::BudgetReservation,
                    })?;
            taken.insert(*kind, requested);
            grants.push(
                Reservation::granted(*kind, requested)
                    .map_err(|_| SchedulerRefusal::ReservationIncomplete { kind: *kind })?,
            );
        }
        self.outstanding.insert(ticket.get(), taken);
        ResourceReservation::complete(ticket, grants)
    }

    /// Gives a reservation back, refusing a ticket this ledger never issued.
    ///
    /// The amounts come from the ledger's own record rather than from the reservation handed back,
    /// so a caller cannot return more than it took.
    pub fn release(&mut self, reservation: ResourceReservation) -> SchedulerResult<()> {
        let taken = self.outstanding.remove(&reservation.ticket().get()).ok_or(
            SchedulerRefusal::UnknownReservationTicket {
                ticket: reservation.ticket().get(),
            },
        )?;
        for (kind, amount) in taken {
            let budget = self
                .budgets
                .get_mut(&kind)
                .ok_or(SchedulerRefusal::BudgetIsEmpty { kind })?;
            budget.reserved = budget.reserved.saturating_sub(amount);
        }
        Ok(())
    }

    /// How many reservations are outstanding. The race test counts these against the number of
    /// admissions that were accepted.
    #[must_use]
    pub fn outstanding(&self) -> usize {
        self.outstanding.len()
    }

    /// The hard constraint a request would violate on the memory budget, if any.
    ///
    /// It answers *without* reserving, so a scheduler can eliminate a candidate before it commits
    /// to it. Admission still checks every kind again under its own lock: an answer taken outside
    /// the critical section is a fact about the past.
    pub fn memory_constraint(
        &self,
        request: &BudgetRequest,
    ) -> SchedulerResult<Option<HardConstraint>> {
        let requested = request.amount_of(ReservationKind::Memory)?;
        let available = self.available(ReservationKind::Memory)?;
        if requested > available {
            return Ok(Some(HardConstraint::MemoryBudgetExceeded {
                requested,
                available,
            }));
        }
        Ok(None)
    }
}
