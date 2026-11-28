// =============================================================================
// File: state_records.rs
// Description: The memory behind the hybrid engine's state records: one buffer backed at the cut under every pool kind on the wire today, or a reserved range whose records are mapped one at a time from the device's one byte budget (OneBudget(P)) and kept mapped after their holder is done until their bytes are wanted.
// Example: cargo test -p tenta-backend-amd --lib state_records
// =============================================================================

//! **Two backings, one layout.** Both hold the records at [`RecordLayout`]'s addresses, so a
//! dispatch reads a slot's state at the same offset from [`StateRecords::va`] whichever backs it;
//! only whether bytes sit behind a slot differs.
//!
//! - [`StateRecords::Whole`] is every slot of the state pool backed at the cut, the pool a figure
//!   of memory ([`super::state_pool_for`]): every pool kind on the wire today
//!   ([`tenta_cache::one_budget::PoolMode::Seats`]).
//! - [`StateRecords::Slots`] is the one byte budget's ([`tenta_cache::one_budget::PoolMode::OneBudget`],
//!   the memory plan's section 3.4): a range reserved for every id and every verify shadow, a
//!   record mapped from the budget when a seat is acquired or a verify run takes its shadow, and
//!   **kept mapped when its holder gives it back** (hysteresis): the next holder reuses it with no
//!   map, and it is unmapped only when a map finds the budget out of bytes and spare records hold
//!   them. A map the budget or the driver refuses takes nothing and is answered as a dry pool,
//!   never as a lost device.

use super::record_layout::RecordLayout;
use crate::memory::{MemoryBuffer, SlotArena};
use crate::submit::NativeContext;
use std::io;

/// The memory behind the state records of one engine on one card.
pub(crate) enum StateRecords {
    /// Every slot backed at the cut.
    Whole(MemoryBuffer),
    /// Slots mapped on demand from the device's one byte budget.
    Slots(SlotArena),
}

/// What [`StateRecords::back`] answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Backed {
    /// The slot has bytes behind it: it held them, or they were mapped now.
    Held,
    /// Mapped now: the caller zeroes what it reads before it is written.
    Mapped,
    /// Neither the budget nor the spare records hold a record's bytes now: nothing was taken.
    Dry,
}

impl StateRecords {
    /// The address slot zero's record starts at.
    #[must_use]
    pub(crate) fn va(&self) -> u64 {
        match self {
            Self::Whole(buffer) => buffer.va(),
            Self::Slots(arena) => arena.va(),
        }
    }

    /// Whether the records are mapped on demand (the one byte budget's).
    #[must_use]
    pub(crate) const fn on_demand(&self) -> bool {
        matches!(self, Self::Slots(_))
    }

    /// Whether slot `slot` has bytes behind it now.
    #[must_use]
    pub(crate) fn is_backed(&self, slot: usize) -> bool {
        match self {
            Self::Whole(_) => true,
            Self::Slots(arena) => arena.is_mapped(slot),
        }
    }

    /// **The bytes one record takes from the one byte budget when mapped** (its stride in whole
    /// granules); nothing for records backed at the cut, which a seat's acquire takes nothing from.
    #[must_use]
    pub(crate) fn record_charge(&self) -> u64 {
        match self {
            Self::Whole(_) => 0,
            Self::Slots(arena) => arena.slot_charge(),
        }
    }

    /// Records with bytes behind them now (every slot of a whole buffer).
    #[must_use]
    pub(crate) fn backed(&self, layout: &RecordLayout) -> usize {
        match self {
            Self::Whole(buffer) => {
                usize::try_from(buffer.size() as u64 / layout.stride().max(1)).unwrap_or(0)
            }
            Self::Slots(arena) => arena.mapped(),
        }
    }

    /// **Puts bytes behind slot `slot`**: a whole buffer and a mapped slot hold them; an unmapped
    /// slot is mapped from the budget once the records given back and retired since are settled
    /// ([`SlotArena::trim`]). A budget out of bytes, or a slot whose earlier memory is not retired
    /// yet, answers [`Backed::Dry`] with nothing taken: the spare records that make the room are given
    /// back by the engine's walk (`back_record`, ADR-0069 step 4), which asks again.
    ///
    /// # Errors
    ///
    /// A slot past the range, or a refusal of the driver that is not the pool's.
    pub(crate) fn back(&mut self, context: &NativeContext, slot: usize) -> io::Result<Backed> {
        let Self::Slots(arena) = self else {
            return Ok(Backed::Held);
        };
        if arena.is_mapped(slot) {
            return Ok(Backed::Held);
        }
        // records given back earlier and retired since return their bytes to the budget first
        let _ = arena.trim(context);
        match map_slot(arena, context, slot)? {
            true => Ok(Backed::Mapped),
            false => Ok(Backed::Dry),
        }
    }

    /// **[`Self::back`] with nothing settled first**: asked again right after a spare record was given
    /// back (its unmap settled it). `false` is a budget that holds no record now.
    ///
    /// # Errors
    ///
    /// As [`Self::back`].
    pub(crate) fn map_now(&mut self, context: &NativeContext, slot: usize) -> io::Result<bool> {
        let Self::Slots(arena) = self else {
            return Ok(true);
        };
        if arena.is_mapped(slot) {
            return Ok(true);
        }
        map_slot(arena, context, slot)
    }

    /// **Unmaps slot `slot`'s record** (a spare the engine's walk gives back); `false` for a slot with
    /// nothing behind it, and for records backed at the cut.
    ///
    /// # Errors
    ///
    /// A slot past the range.
    pub(crate) fn unmap(&mut self, context: &NativeContext, slot: usize) -> io::Result<bool> {
        match self {
            Self::Whole(_) => Ok(false),
            Self::Slots(arena) => arena.unmap(context, slot),
        }
    }

    /// **Credits the records given back and retired since** before the budget is read
    /// ([`SlotArena::credit_retired`]): what [`Self::back`] does before it maps, and the card's
    /// retired pieces another workspace's map would credit. Nothing for records backed at the cut.
    /// The records still waiting for a drain.
    pub(crate) fn credit_retired(&mut self, context: &NativeContext) -> usize {
        match self {
            Self::Whole(_) => 0,
            Self::Slots(arena) => arena.credit_retired(context),
        }
    }

    /// Whether a record given back still waits to be settled (its piece parked).
    #[must_use]
    pub(crate) fn holds_parked(&self) -> bool {
        match self {
            Self::Whole(_) => false,
            Self::Slots(arena) => arena.holds_parked(),
        }
    }

    /// **Unmaps every record of `spare`** (free slots, the holders gone); the records still
    /// waiting for a drain are retired by the next one.
    ///
    /// # Errors
    ///
    /// A slot past the range.
    pub(crate) fn give_back(&mut self, context: &NativeContext, spare: &[usize]) -> io::Result<()> {
        if let Self::Slots(arena) = self {
            for &slot in spare {
                arena.unmap(context, slot)?;
            }
            let _ = arena.trim(context);
        }
        Ok(())
    }

    /// Zeroes `length` bytes at `offset` of the records (inside one slot's record).
    ///
    /// # Errors
    ///
    /// A range past the records, across two records, or in a record with nothing behind it.
    pub(crate) fn zero_range(
        &mut self,
        layout: &RecordLayout,
        offset: usize,
        length: usize,
    ) -> io::Result<()> {
        match self {
            Self::Whole(buffer) => buffer.zero_range(offset, length),
            Self::Slots(arena) => {
                let (slot, at) = within(layout, offset, length)?;
                arena.zero_range(slot, at, length)
            }
        }
    }

    /// Writes `bytes` at `offset` of the records (inside one slot's record).
    ///
    /// # Errors
    ///
    /// As [`Self::zero_range`].
    #[cfg(test)]
    pub(crate) fn write(
        &mut self,
        layout: &RecordLayout,
        offset: usize,
        bytes: &[u8],
    ) -> io::Result<()> {
        match self {
            Self::Whole(buffer) => buffer.write(offset, bytes),
            Self::Slots(arena) => {
                let (slot, at) = within(layout, offset, bytes.len())?;
                arena.write(slot, at, bytes)
            }
        }
    }
}

/// **The bytes of zeros a record's clearing is seeded from** ([`zero_fill`]): one small device
/// buffer an engine zeroes once, from which the card doubles the zeros through the range.
pub(crate) const ZERO_SEED_BYTES: usize = 64 << 10;

/// **The card's clearing of `length` bytes at `va`** (a state record's states and windows), as copy
/// dispatches on the engine's queue, so a seat's first pass finds zeros with no host write through
/// the host mapping of card memory (whose first touch of a freshly mapped record cost a new seat's
/// first request about 200 ms): the first copy takes up to [`ZERO_SEED_BYTES`] of zeros from
/// `seed`, every later one copies the range's zeroed head over the next stretch, doubling, each
/// after the one before. `None` where `va`, `seed` or `length` is not whole copy quads (the caller
/// then clears on the host). The same bits as a host clearing: zeros, every byte of the range
/// written once, none past it.
#[must_use]
pub(crate) fn zero_fill(
    seed: u64,
    va: u64,
    length: usize,
) -> Option<Vec<crate::kernels::program::Dispatch>> {
    let quad = crate::kernels::chunk::COPY_QUAD_BYTES;
    if length == 0
        || !length.is_multiple_of(quad)
        || !va.is_multiple_of(quad as u64)
        || !seed.is_multiple_of(quad as u64)
    {
        return None;
    }
    let first = length.min(ZERO_SEED_BYTES);
    let mut plan = vec![crate::kernels::stage::copy_exact(va, seed, first)];
    let mut done = first;
    while done < length {
        let stretch = done.min(length - done);
        plan.push(crate::kernels::stage::copy_exact(
            va + done as u64,
            va,
            stretch,
        ));
        done += stretch;
    }
    Some(plan)
}

/// **Maps `slot` from the budget**: `false` for the pool's shortfall (`OutOfMemory`) or a slot whose
/// earlier memory is not retired yet (`ResourceBusy`), nothing taken.
fn map_slot(arena: &mut SlotArena, context: &NativeContext, slot: usize) -> io::Result<bool> {
    match arena.map(context, slot) {
        Ok(_) => Ok(true),
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::OutOfMemory | io::ErrorKind::ResourceBusy
            ) =>
        {
            Ok(false)
        }
        Err(error) => Err(error),
    }
}

/// The slot a range of the records lies in and its offset inside that slot's record.
fn within(layout: &RecordLayout, offset: usize, length: usize) -> io::Result<(usize, usize)> {
    let stride = usize::try_from(layout.stride())
        .map_err(|_| io::Error::other("a record past a machine word"))?
        .max(1);
    let (slot, at) = (offset / stride, offset % stride);
    if at + length > stride {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a range of the state records across two records",
        ));
    }
    Ok((slot, at))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The card's clearing writes every byte of the range once, from zeros, and none past it**
    /// (`zero_fill`): the 27B's one-card record (150 MiB of states and windows) is 13 copies, the
    /// first from the seed, each later one from the range's head, already zeroed by the copies
    /// before it, onto the stretch after it; a range shorter than the seed is one copy; a range or
    /// an address that is not whole quads is left to the host.
    ///
    /// **Mutation caught:** a stretch past the range's end, a copy read from a stretch not yet
    /// zeroed, a copy that does not wait for the one before it, or the seed read past its bytes.
    #[test]
    fn the_cards_clearing_writes_the_range_once_from_zeros() {
        let quad = crate::kernels::chunk::COPY_QUAD_BYTES as u64;
        let (seed, va) = (0x10_0000_u64, 0x8000_0000_u64);
        for length in [
            16_usize,
            4_096,
            64 << 10,
            (64 << 10) + 16,
            150 << 20,
            81_395_712,
        ] {
            let plan = zero_fill(seed, va, length).expect("whole quads");
            let mut zeroed = 0_u64;
            for (index, dispatch) in plan.iter().enumerate() {
                assert!(dispatch.barrier, "copy {index} waits for the one before it");
                let word = |at: usize| {
                    dispatch
                        .arguments
                        .iter()
                        .find(|(offset, _)| *offset == at)
                        .map(|(_, value)| *value)
                        .expect("a copy's words")
                };
                let (to, from, bytes) = (word(0), word(8), word(16) * quad);
                assert_eq!(to, va + zeroed, "copy {index} writes the next stretch");
                if index == 0 {
                    assert_eq!(from, seed);
                    assert!(bytes <= ZERO_SEED_BYTES as u64);
                } else {
                    assert_eq!(from, va);
                    assert!(bytes <= zeroed, "copy {index} reads only zeroed bytes");
                }
                zeroed += bytes;
            }
            assert_eq!(
                zeroed, length as u64,
                "every byte once, none past the range"
            );
        }
        assert_eq!(
            zero_fill(seed, va, 150 << 20).map(|plan| plan.len()),
            Some(13)
        );
        assert_eq!(zero_fill(seed, va, 4_096).map(|plan| plan.len()), Some(1));
        assert!(zero_fill(seed, va, 24).is_none());
        assert!(zero_fill(seed, va + 8, 4_096).is_none());
        assert!(zero_fill(seed, va, 0).is_none());
    }

    /// **A range of the records names one slot and its offset in that slot's record**; a range that
    /// runs into the next record is refused (every caller writes inside one record).
    #[test]
    fn a_range_of_the_records_lies_in_one_record() {
        let layout = RecordLayout::new(4, 2, 1_024, 256, 2 << 20);
        let stride = usize::try_from(layout.stride()).unwrap();
        assert_eq!(within(&layout, 0, 16).unwrap(), (0, 0));
        assert_eq!(within(&layout, 3 * stride + 64, 16).unwrap(), (3, 64));
        assert_eq!(within(&layout, stride - 16, 16).unwrap(), (0, stride - 16));
        assert!(within(&layout, stride - 16, 17).is_err());
    }
}
