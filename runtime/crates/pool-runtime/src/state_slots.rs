// =============================================================================
// File: state_slots.rs
// Description: The slots of the recurrent states of a model's seats, whose memory comes as seats fill: what a seat is promised, what is lent beyond that, and which slots go back to the pool.
// Example: let slot = slots.take_own(&mut memory, false)?.ok_or(short)?; let kept = slots.lend(&mut memory, &mut room)?;
// =============================================================================

//! **A seat that has a state never waits for another one.** Its prompt may stop on the way, so the state walks a slot of its own;
//! and its rows may be taken back, so they run beside the state that they began from. A seat is therefore given its own slot
//! together with the two that such work needs, for as many seats as work at once ([`SEATS_AT_ONCE`]), or it is given nothing and
//! waits like a seat without blocks.
//!
//! **Everything else is lent.** A slot behind every row that may be taken back saves a second pass, and a state that a prompt
//! keeps on its way saves the next question's rows. Neither is needed for an answer. They take memory that nobody was promised,
//! and give it back when positions want it ([`StateSlots::trim`]).
//!
//! A slot has memory on every card of the model or on none. The slots are the same on every card.

/// The seats whose work needs a slot beside their own at the same time: the runs of one pass, or the chunks of one prompt call.
pub const SEATS_AT_ONCE: usize = 16;

/// The slots that a working seat needs beside its own: one that its prompt walks, one that its rows run over.
const BESIDE: usize = 2;

/// The memory behind the slots, on every card of the model.
pub trait SlotMemory {
    type Error;

    /// Give `slot` memory on every card. `false`: a card or its budget has no room, and no card kept any.
    ///
    /// # Errors
    /// A failure that is not a want of room.
    fn map_slot(&mut self, slot: usize) -> Result<bool, Self::Error>;

    /// Take the memory of `slot` back on every card.
    ///
    /// # Errors
    /// A card's refusal.
    fn unmap_slot(&mut self, slot: usize) -> Result<(), Self::Error>;
}

/// What a slot is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    /// Without memory.
    Bare,
    /// With memory, and nobody's.
    Idle,
    /// A seat's state.
    Own,
    /// What a working seat was promised beside its own.
    Beside,
    /// Lent past every promise.
    Lent,
}

/// The slots of a model's seats.
#[derive(Debug)]
pub struct StateSlots {
    slots: Vec<Slot>,
    /// Promised seats that have yet to take their first state.
    waiting: usize,
}

/// The slots that so many seats are promised.
const fn promised(seats: usize) -> usize {
    let working = if seats < SEATS_AT_ONCE {
        seats
    } else {
        SEATS_AT_ONCE
    };
    seats + BESIDE * working
}

impl StateSlots {
    /// Slots for `seats` and for `lent` more at most, none of which has memory.
    #[must_use]
    pub fn new(seats: usize, lent: usize) -> Self {
        Self {
            slots: vec![Slot::Bare; Self::most(seats, lent)],
            waiting: 0,
        }
    }

    /// How many slots [`Self::new`] counts, which is what a card reserves addresses for.
    #[must_use]
    pub const fn most(seats: usize, lent: usize) -> usize {
        promised(seats) + lent
    }

    fn count(&self, what: Slot) -> usize {
        self.slots.iter().filter(|&&slot| slot == what).count()
    }

    /// The seats that have a state.
    #[must_use]
    pub fn seats(&self) -> usize {
        self.count(Slot::Own)
    }

    /// The slots with memory.
    #[must_use]
    pub fn mapped(&self) -> usize {
        self.slots.len() - self.count(Slot::Bare)
    }

    /// The slots that have to get memory before `more` seats have a state.
    #[must_use]
    pub fn missing(&self, more: usize) -> usize {
        let has = self.seats() + self.count(Slot::Beside) + self.count(Slot::Idle);
        if more == 0 {
            return 0;
        }
        promised(self.seats() + more).saturating_sub(has)
    }

    /// The slots that go back where one seat of those that have a state leaves.
    #[must_use]
    pub fn of_one_seat(&self) -> usize {
        let seats = self.seats();
        promised(seats) - promised(seats.saturating_sub(1))
    }

    /// Protect the idle slots counted by [`Self::missing`] for reservations that precede
    /// the first step. The owner updates this count on a promise, a take or a release.
    pub const fn protect(&mut self, waiting: usize) {
        self.waiting = waiting;
    }

    /// The idle slots past what the seats are promised.
    fn spare(&self) -> usize {
        let seats = self.seats();
        let needed = promised(seats + self.waiting) - seats;
        (self.count(Slot::Beside) + self.count(Slot::Idle))
            .saturating_sub(needed)
            .min(self.count(Slot::Idle))
    }

    fn first(&self, what: Slot) -> Option<usize> {
        self.slots.iter().position(|&slot| slot == what)
    }

    /// Make `slot` one of `what`. The answer is what it was: no slot past the last one has memory.
    fn set(&mut self, slot: usize, what: Slot) -> Slot {
        debug_assert!(slot < self.slots.len());
        let slot = self.slots.get_mut(slot);
        slot.map_or(Slot::Bare, |slot| std::mem::replace(slot, what))
    }

    fn take_idle(&mut self, what: Slot) -> Option<usize> {
        let slot = self.first(Slot::Idle)?;
        self.set(slot, what);
        Some(slot)
    }

    /// Slots needed to take a new seat without spending a prior reservation.
    #[must_use]
    pub fn missing_for_acquire(&self) -> usize {
        self.missing(self.waiting + 1)
    }

    /// Take a slot and the working room beside it. A seat with a reservation may
    /// draw on the protected slots. A new seat must leave enough for all of them.
    /// `None` means there is no room and nothing was taken.
    ///
    /// # Errors
    /// The memory's failure.
    pub fn take_own<M: SlotMemory>(
        &mut self,
        memory: &mut M,
        reserved: bool,
    ) -> Result<Option<usize>, M::Error> {
        let needed = if reserved {
            self.missing(1)
        } else {
            self.missing_for_acquire()
        };
        if !self.map_idle(memory, needed)? {
            return Ok(None);
        }
        Ok(self.take_idle(Slot::Own))
    }

    /// A failed take or loan must leave both the old slots and the ledger as they were.
    fn map_idle<M: SlotMemory>(&mut self, memory: &mut M, count: usize) -> Result<bool, M::Error> {
        if count == 0 {
            return Ok(true);
        }
        if count > self.count(Slot::Bare) {
            return Ok(false);
        }
        let mut mapped = Vec::with_capacity(count);
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if *slot != Slot::Bare {
                continue;
            }
            let result = memory.map_slot(index);
            if !matches!(result, Ok(true)) {
                let mut rollback = Ok(());
                for index in mapped.into_iter().rev() {
                    rollback = rollback.and(self.unmap(memory, index));
                }
                rollback?;
                return result;
            }
            *slot = Slot::Idle;
            mapped.push(index);
            if mapped.len() == count {
                break;
            }
        }
        Ok(true)
    }

    /// A slot that a working seat was promised. `None` where more seats work at once than [`SEATS_AT_ONCE`] or than have a
    /// state.
    pub fn take_beside(&mut self) -> Option<usize> {
        let most = promised(self.seats()) - self.seats();
        if self.count(Slot::Beside) >= most {
            return None;
        }
        self.take_idle(Slot::Beside)
    }

    /// The slots that [`Self::take_beside`] still gives.
    #[must_use]
    pub fn left_beside(&self) -> usize {
        let most = promised(self.seats()) - self.seats();
        most.saturating_sub(self.count(Slot::Beside))
    }

    /// Lend `count` slots, or none of them: spare ones, and then new ones of `room`, the slots that memory promised to nobody has
    /// left.
    ///
    /// # Errors
    /// The memory's failure.
    pub fn lend<M: SlotMemory>(
        &mut self,
        count: usize,
        memory: &mut M,
        room: &mut usize,
    ) -> Result<Option<Vec<usize>>, M::Error> {
        let new = count.saturating_sub(self.spare());
        if new > *room {
            return Ok(None);
        }
        if !self.map_idle(memory, new)? {
            *room = 0;
            return Ok(None);
        }
        *room -= new;
        Ok((0..count).map(|_| self.take_idle(Slot::Lent)).collect())
    }

    /// Nobody has the slot any more. It keeps its memory.
    pub fn give(&mut self, slot: usize) {
        let before = self.set(slot, Slot::Idle);
        debug_assert!(!matches!(before, Slot::Bare | Slot::Idle));
    }

    /// `slot`, which a seat had beside its state, has its state from now on, and nobody has `before`.
    pub fn adopt(&mut self, before: usize, slot: usize) {
        if before != slot {
            self.give(before);
            self.set(slot, Slot::Own);
        }
    }

    /// Whether [`Self::trim`] finds anything.
    #[must_use]
    pub fn trims(&self) -> bool {
        self.spare() > 0
    }

    /// Take the memory of every spare slot back. No work on a card may use one of them. The answer is how many went.
    ///
    /// # Errors
    /// The memory's failure.
    pub fn trim<M: SlotMemory>(&mut self, memory: &mut M) -> Result<usize, M::Error> {
        let count = self.spare();
        for _ in 0..count {
            // the highest first, so that the slots in use stay together
            let last = self.slots.iter().rposition(|&slot| slot == Slot::Idle);
            if let Some(slot) = last {
                self.unmap(memory, slot)?;
            }
        }
        Ok(count)
    }

    fn unmap<M: SlotMemory>(&mut self, memory: &mut M, slot: usize) -> Result<(), M::Error> {
        memory.unmap_slot(slot)?;
        self.set(slot, Slot::Bare);
        Ok(())
    }
}

#[cfg(test)]
#[path = "state_slots_tests.rs"]
mod tests;
