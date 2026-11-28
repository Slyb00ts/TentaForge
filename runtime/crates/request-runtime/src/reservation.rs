// =============================================================================
// File: reservation.rs
// Description: Five reservations, taken together or not at all.
// Example: let held = ReservationSet::complete(requested)?;
// =============================================================================

//! Chapter 38.1 step 9 reserves memory, state, the request slot lease and the device and network
//! budgets. `TF-P02-019` adds the rule that makes the list mean something: a request missing any one
//! of them is refused, rather than started with a partial set and left to discover the gap at the
//! step that needs it.
//!
//! The rule is in the type. [`ReservationSet`] has no constructor that takes a subset:
//! [`ReservationSet::complete`] walks [`ReservationKind::ALL`] and refuses the first one absent, so
//! a caller cannot build a set that is missing one and cannot forget to check.

use crate::error::{StepCommitRefusal, StepCommitResult};
use std::fmt;

/// One of the five things a request reserves before it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ReservationKind {
    /// Working memory for activations and staging.
    Memory,
    /// The state budget: the blocks the request's logical state will occupy.
    State,
    /// The request slot lease, from `TF-P02-017`'s registry.
    RequestSlot,
    /// The share of a device's execution budget the scheduler admitted.
    DeviceBudget,
    /// The share of the transport budget, for a request whose plan crosses a link.
    NetworkBudget,
}

impl ReservationKind {
    pub const ALL: &'static [Self] = &[
        Self::Memory,
        Self::State,
        Self::RequestSlot,
        Self::DeviceBudget,
        Self::NetworkBudget,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Memory => "memory",
            Self::State => "state",
            Self::RequestSlot => "request slot",
            Self::DeviceBudget => "device budget",
            Self::NetworkBudget => "network budget",
        }
    }

    /// This kind's position in [`Self::ALL`], and the only thing binding that hand-written array to
    /// the enum. The match is exhaustive, so a variant added to the enum does not compile until it
    /// is given an ordinal, and `all_tables_are_bound_to_their_enum_by_an_ordinal` then requires
    /// that ordinal to index `ALL` back to the variant — which the array cannot do unless it grew
    /// too.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Memory => 0,
            Self::State => 1,
            Self::RequestSlot => 2,
            Self::DeviceBudget => 3,
            Self::NetworkBudget => 4,
        }
    }

    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }
}

impl fmt::Display for ReservationKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One granted reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reservation {
    kind: ReservationKind,
    /// What the grantor gave. Bytes for memory and state, work units for the budgets — the flow
    /// carries it and does not interpret it, because the scheduler owns what it means.
    amount: u64,
}

impl Reservation {
    /// Records a grant, refusing an empty one: a reservation of nothing is not a reservation.
    pub fn granted(kind: ReservationKind, amount: u64) -> StepCommitResult<Self> {
        if amount == 0 {
            return Err(StepCommitRefusal::ReservationMissing { kind });
        }
        Ok(Self { kind, amount })
    }

    #[must_use]
    pub const fn kind(self) -> ReservationKind {
        self.kind
    }

    #[must_use]
    pub const fn amount(self) -> u64 {
        self.amount
    }
}

/// Every reservation a request holds, or none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReservationSet {
    held: Vec<Reservation>,
    released: bool,
}

impl ReservationSet {
    /// Takes the whole set, refusing the first kind that is absent or duplicated.
    ///
    /// The order of the refusal is [`ReservationKind::ALL`]'s, so the message a caller gets is
    /// stable rather than depending on how the grants happened to be ordered.
    pub fn complete(granted: Vec<Reservation>) -> StepCommitResult<Self> {
        for kind in ReservationKind::ALL {
            let count = granted
                .iter()
                .filter(|reservation| reservation.kind() == *kind)
                .count();
            match count {
                0 => return Err(StepCommitRefusal::ReservationMissing { kind: *kind }),
                1 => {}
                _ => return Err(StepCommitRefusal::ReservationAlreadyHeld { kind: *kind }),
            }
        }
        let mut held = granted;
        held.sort_by_key(|reservation| reservation.kind());
        Ok(Self {
            held,
            released: false,
        })
    }

    #[must_use]
    pub fn held(&self) -> &[Reservation] {
        &self.held
    }

    /// What one kind granted.
    pub fn amount_of(&self, kind: ReservationKind) -> StepCommitResult<u64> {
        self.held
            .iter()
            .find(|reservation| reservation.kind() == kind)
            .map(|reservation| reservation.amount())
            .ok_or(StepCommitRefusal::ReservationMissing { kind })
    }

    /// Gives every reservation back. Step 25, and it is one operation for the same reason taking
    /// them was: a half-released set is a leak with a receipt.
    pub fn release(&mut self) -> StepCommitResult<Vec<Reservation>> {
        if self.released {
            return Ok(Vec::new());
        }
        self.released = true;
        Ok(std::mem::take(&mut self.held))
    }

    /// Whether anything is still held. What the end-to-end test asserts on.
    #[must_use]
    pub fn is_released(&self) -> bool {
        self.released && self.held.is_empty()
    }
}
