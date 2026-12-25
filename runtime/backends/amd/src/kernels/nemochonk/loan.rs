// =============================================================================
// File: loan.rs
// Description: Memory a card's byte budget lends the rows of a verify while no seat needs it: one address for good, with memory behind it only now and then.
// Example: if loan.take()? { loan.write(address, &bytes)?; .. loan.give_back()?; }
// =============================================================================

//! The rows of a verify wait in as much memory as the records of a dozen seats. A crowd of seats has no use for it, because
//! its steps are full without drafts, and a few seats leave it idle in the budget. So it is no part of what a load takes, and
//! goes back the moment a seat is short. A small part for a few seats is, because seats that have ended keep what they hold.

use super::refused;
use super::seats::short;
use crate::memory::{PoolLedger, SlotArena};
use crate::submit::NativeContext;
use std::io;
use std::mem::ManuallyDrop;

/// A loan is made of whole huge pages.
const HUGE_PAGE: u64 = 2 << 20;

/// What a card may lend, in one piece at one address.
pub(super) struct Loan {
    arena: ManuallyDrop<SlotArena>,
    context: NativeContext,
    /// The card that writes there too.
    peer: Option<NativeContext>,
}

/// The memory behind an address for `bytes`.
pub(super) const fn loan_bytes(bytes: u64) -> u64 {
    bytes.next_multiple_of(HUGE_PAGE)
}

impl Loan {
    /// Reserves the address of `bytes` that are drawn from `budget`, if there is one.
    pub(super) fn open(
        context: &NativeContext,
        peer: Option<&NativeContext>,
        bytes: u64,
        budget: Option<PoolLedger>,
    ) -> io::Result<Self> {
        let bytes = loan_bytes(bytes);
        let arena = match budget {
            Some(budget) => SlotArena::reserve_under(context, 1, bytes, budget)?,
            None => SlotArena::reserve(context, 1, bytes)?,
        };
        Ok(Self {
            arena: ManuallyDrop::new(arena),
            context: context.clone(),
            peer: peer.cloned(),
        })
    }

    pub(super) fn va(&self) -> u64 {
        self.arena.va()
    }

    /// What the card's budget grants for it.
    pub(super) fn charge(&self) -> u64 {
        self.arena.slot_charge()
    }

    /// Whether there is memory behind the address.
    pub(super) fn taken(&self) -> bool {
        self.arena.is_mapped(0)
    }

    /// Puts memory behind the address. The answer is false, with nothing taken, where the budget is short of it.
    pub(super) fn take(&mut self) -> io::Result<bool> {
        if self.taken() {
            return Ok(true);
        }
        if self.arena.holds_parked() {
            self.arena.trim(&self.context);
        }
        match self.arena.map(&self.context, 0) {
            Ok(_) => {}
            Err(error) if short(&error) => return Ok(false),
            Err(error) => return Err(error),
        }
        if let Some(peer) = &self.peer
            && let Err(error) = self.arena.share(0, peer)
        {
            // Memory the other card does not reach is no loan.
            self.arena.unmap(&self.context, 0)?;
            return Err(error);
        }
        Ok(true)
    }

    /// Gives the memory back. No packet in flight names it.
    pub(super) fn give_back(&mut self) -> io::Result<()> {
        if self.taken() {
            if let Some(peer) = &self.peer {
                self.arena.unshare(0, peer)?;
            }
            self.arena.unmap(&self.context, 0)?;
        }
        Ok(())
    }

    /// Writes bytes at an address of it, which no packet in flight reads.
    pub(super) fn write(&mut self, address: u64, bytes: &[u8]) -> io::Result<()> {
        let offset = address.checked_sub(self.va());
        let offset = offset.and_then(|offset| usize::try_from(offset).ok());
        let offset = offset.ok_or_else(|| refused("a write in front of a card's loan"))?;
        self.arena.write(0, offset, bytes)
    }
}

impl Drop for Loan {
    fn drop(&mut self) {
        // Memory another card may still reach stays with the process.
        if self.give_back().is_ok() {
            // SAFETY: dropped once, here, and never used behind it.
            unsafe { ManuallyDrop::drop(&mut self.arena) };
        }
    }
}
