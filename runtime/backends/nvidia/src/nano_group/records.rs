// =============================================================================
// File: records.rs
// Description: The memory of the recurrent states of a Nano tensor group: a range of addresses on every card, whose slots get memory on all of them or on none.
// Example: let records = SlotRanges::open(&cards, slots)?; let place = records.buffer(rank)?;
// =============================================================================

//! No card reads another one's states, so a slot is mapped for its own card alone. A slot is whole granules, so that it goes back
//! whichever ones beside it stay.

use super::error;
use super::places::{HEADS, record_bytes};
use crate::driver::{CLASS_GRANULE, Card, DeviceBuffer, DriverError, GrowableBuffer};
use crate::engine::EngineError;
use std::sync::Arc;
use tenta_cache::device_ledger::Account;
use tenta_pool_runtime::state_slots::{SlotMemory, StateSlots};

/// The bytes from one slot to the next on a card of so many heads.
pub(super) const fn slot_bytes(heads: usize) -> usize {
    record_bytes(heads).next_multiple_of(CLASS_GRANULE as usize)
}

/// What the first seat takes of each of `ranks` cards for its states, which no pool of blocks has room for without.
pub(crate) const fn first_seat_bytes(ranks: usize) -> usize {
    StateSlots::most(1, 0) * slot_bytes(HEADS / ranks)
}

/// The memory of the slots, by card.
pub(super) struct SlotRanges {
    maps: Vec<GrowableBuffer>,
    slot: usize,
}

impl SlotRanges {
    /// Reserve addresses for so many slots on each of the cards of a group.
    pub fn open(cards: &[Arc<Card>], slots: usize) -> Result<Self, EngineError> {
        let slot = slot_bytes(HEADS / cards.len());
        let open = |card: &Arc<Card>| {
            if !slot.is_multiple_of(card.growable_granule()?) {
                return Err("a card whose granule is no part of a Nano state's slot".into());
            }
            Ok(card.reserve_growable(slots * slot, slot)?)
        };
        let maps = cards.iter().map(open).collect::<Result<_, EngineError>>()?;
        Ok(Self { maps, slot })
    }

    /// The bytes of a slot on one card.
    pub const fn slot(&self) -> usize {
        self.slot
    }

    /// The slots of a card, as its passes read them. The records outlive every pass.
    pub fn buffer(&self, rank: usize) -> Result<DeviceBuffer, EngineError> {
        let map = self.maps.get(rank).ok_or("no such card of a Nano group")?;
        Ok(map.buffer())
    }

    /// Charge each card's memory to its account, what it has now among it.
    pub fn attach(&mut self, accounts: &[Arc<Account>]) -> Result<(), DriverError> {
        let mut maps = self.maps.iter_mut().zip(accounts);
        maps.try_for_each(|(map, account)| map.attach_account(Arc::clone(account)))
    }
}

/// Give these bytes of a range memory on every card. `false`: a card or its budget has no room, and no card kept any.
pub(super) fn map_on_all(
    maps: &mut [GrowableBuffer],
    at: usize,
    bytes: usize,
) -> Result<bool, EngineError> {
    map_cards(
        maps,
        |map| map.map(at, bytes),
        GrowableBuffer::undo_last_map,
    )
}

/// Slot and prompt loans both decline a short map without ending a pass. An
/// unsuccessful undo is always a hard failure, even when the map ran out of room.
fn map_cards<M>(
    maps: &mut [M],
    mut map: impl FnMut(&mut M) -> Result<usize, DriverError>,
    mut undo: impl FnMut(&mut M) -> Result<usize, DriverError>,
) -> Result<bool, EngineError> {
    let short = crate::engine::pool_device::try_maps(
        maps,
        &mut Vec::new(),
        |maps, done| {
            for (rank, buffer) in maps.iter_mut().enumerate() {
                match map(buffer) {
                    Ok(0) => {}
                    Ok(_) => done.push(rank),
                    Err(refused)
                        if refused.is_budget_short()
                            || refused.is_out_of_memory()
                            || refused.name == crate::driver::ROOM_PRECHECK_SHORT =>
                    {
                        return Ok(Some(()));
                    }
                    Err(refused) => return Err(error(refused)),
                }
            }
            Ok(None)
        },
        |maps, rank| undo(&mut maps[rank]).map(|_| ()).map_err(error),
    )?;
    Ok(short.is_none())
}

impl SlotMemory for SlotRanges {
    type Error = EngineError;

    fn map_slot(&mut self, slot: usize) -> Result<bool, EngineError> {
        map_on_all(&mut self.maps, slot * self.slot, self.slot)
    }

    fn unmap_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        for map in &mut self.maps {
            map.unmap(slot * self.slot, self.slot)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::ffi::{BUDGET_SHORT, CUDA_ERROR_OUT_OF_MEMORY, ROOM_PRECHECK_SHORT};

    /// The last rank refuses the map after two successes and a pre-existing map.
    /// The first two charges go back even when one undo fails.
    #[test]
    fn only_a_shortage_with_a_complete_rollback_declines_a_loan() {
        for (code, name, hard) in [
            (-1, BUDGET_SHORT, false),
            (-1, ROOM_PRECHECK_SHORT, false),
            (CUDA_ERROR_OUT_OF_MEMORY, "CUDA_ERROR_OUT_OF_MEMORY", false),
            (-1, "failed to query free bytes", true),
        ] {
            for failed_undo in [false, true] {
                let refusal = || DriverError {
                    call: "test",
                    code,
                    name: name.into(),
                    log: String::new(),
                };
                let mut cards = [(0, 0), (1, 1), (2, 0), (3, 0)];
                let mut undone = Vec::new();
                let result = map_cards(
                    &mut cards,
                    |(rank, mapped)| match rank {
                        1 => Ok(0),
                        3 => Err(refusal()),
                        _ => {
                            *mapped += 1;
                            Ok(1)
                        }
                    },
                    |(rank, mapped)| {
                        undone.push(*rank);
                        if *rank == 2 && failed_undo {
                            return Err(refusal());
                        }
                        *mapped -= 1;
                        Ok(1)
                    },
                );
                assert_eq!(undone, [2, 0]);
                assert_eq!(
                    cards.map(|(_, mapped)| mapped),
                    [0, 1, usize::from(failed_undo), 0]
                );
                assert_eq!(result.is_err(), hard || failed_undo);
                assert!(!result.unwrap_or(false));
            }
        }
    }
}
