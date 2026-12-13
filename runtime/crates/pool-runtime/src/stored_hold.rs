// =============================================================================
// File: stored_hold.rs
// Description: The card bytes a block in the host store keeps on its card (ADR-0069 amendment of 2026-12-13): a
//              device whose stored blocks leave part of themselves on the card (NVIDIA's Stream engine, each attention
//              layer's indexer lane) states it once, and the pool charges it to the one byte budget beside the records
//              the promised seats still want, so a spill frees a block's bytes less that figure.
// Example: pool.hold_for_stored_blocks(StoredHold::of(10_240, 2_048, 327_680)); let wanted = pool.stored_hold_wanted();
// =============================================================================

//! **The rule.** A device may keep `bytes` of every block that lies in the host store on its card (the `Stream`
//! engine's indexer lanes: the scores read every visible block's lane at each step, so a lane over the link costs a
//! token more than a block's keys and values read only where selected). Those bytes are records of `P`:
//!
//! - **What the pool holds room for** ([`SeatPool::stored_hold_slots`]): the store's slots up to its highest held one
//!   (`store_extent`), past the slots the card's own map covers already ([`StoredHold::covered_slots`], the device's
//!   last card granule), in whole granules of the device's map ([`StoredHold::granule_slots`]) counted from that same
//!   origin, so the bytes held are exactly the granules the device maps; and never more granules than the card blocks
//!   no promise needs (the card's blocks and the store's slots less every promised block, in bytes), so the hold never
//!   makes a promise the pool gave fail: past that the device reads the
//!   stored block's part where it lies. The room is held while a seat writes its prompt too (its spills store
//!   blocks as it goes, so the room road keeps the hold's bytes free among them); the device maps the parts and lands
//!   what the prompt stored only once it ends ([`crate::stored_lanes`]), so the map finds its room then.
//! - **What the device may map** ([`SeatPool::stored_hold_map_slots`]): the granules held, no more than it holds mapped
//!   and the budget's free bytes past every record the promised seats still want, so a map never takes a promised
//!   seat's state, shadow or ring.
//! - **What it still wants** ([`SeatPool::stored_hold_wanted`]): those granules' bytes less what the device holds mapped
//!   for them ([`SeatPool::note_stored_hold_backed`], charged to the account already), added to the records the
//!   promised seats still want wherever the shared roads read the one budget: the room road's free card blocks, the
//!   backing past the records, a store promise's records, the held-ahead records and an import's room.
//!
//! A device with no such part states nothing: every figure is zero, and every road reads what it read before (AMD and
//! the Apple GPU today; AMD's routed `qwen4-exp` engine adopts it where it is offered a host store).

use crate::SeatPool;
use tenta_cache::device_ledger::Account;

/// **The card bytes of one stored block, as the device states them** ([`SeatPool::hold_for_stored_blocks`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoredHold {
    /// The bytes one block in the host store keeps on the card; zero: none.
    pub bytes: u64,
    /// The store slots the device maps those bytes for at once (one extent of its map; zero read as one).
    pub granule_slots: usize,
    /// The store slots, from the first, whose card bytes the card's own map covers already (its last granule past the
    /// card's blocks): the origin the granules are counted from, never held room for.
    pub covered_slots: usize,
    /// The bytes one card block of the pool weighs against the budget (what a block the hold keeps from the card is).
    pub block_bytes: u64,
    /// The bytes the device holds mapped for stored blocks past [`Self::covered_slots`] now, charged to the account
    /// already.
    pub backed: u64,
}

impl StoredHold {
    /// `bytes` a stored block keeps on the card, mapped `granule_slots` slots at a time past the `covered_slots` the
    /// card's own map covers, beside card blocks of `block_bytes`; nothing mapped yet.
    #[must_use]
    pub const fn of(
        bytes: u64,
        granule_slots: usize,
        covered_slots: usize,
        block_bytes: u64,
    ) -> Self {
        Self {
            bytes,
            granule_slots,
            covered_slots,
            block_bytes,
            backed: 0,
        }
    }
}

impl SeatPool {
    /// **States the card bytes a stored block keeps** ([`StoredHold`]); a hold of zero bytes takes the rule off.
    pub fn hold_for_stored_blocks(&mut self, hold: StoredHold) {
        self.stored_hold = hold;
    }

    /// **The bytes the device holds mapped for stored blocks now** (charged to the account already, so no longer wanted).
    pub fn note_stored_hold_backed(&mut self, backed: u64) {
        self.stored_hold.backed = backed;
    }

    /// The hold the device stated ([`Self::hold_for_stored_blocks`]).
    #[must_use]
    pub const fn stored_hold(&self) -> StoredHold {
        self.stored_hold
    }

    /// **The granules past the card's own map whose card bytes the pool holds room for** (the module's rule): the
    /// store's extent past [`StoredHold::covered_slots`], in whole granules, no more than the card blocks no promise
    /// needs hold; zero with no hold or no store.
    #[must_use]
    pub fn stored_hold_granules(&self) -> usize {
        let hold = self.stored_hold;
        let slots = self.table.store_slots();
        if hold.bytes == 0 || slots == 0 {
            return 0;
        }
        let granule = hold.granule_slots.max(1);
        let wanted = self
            .table
            .store_extent()
            .min(slots)
            .saturating_sub(hold.covered_slots)
            .div_ceil(granule);
        let promised: usize = (0..self.granted.len())
            .map(|region| self.table.promised(region).unwrap_or(0))
            .sum();
        // the card blocks no promise needs, in granules of the hold's bytes
        let spare_blocks = (self.table.pool_blocks() + slots).saturating_sub(promised) as u64;
        let spare = spare_blocks
            .saturating_mul(hold.block_bytes)
            .checked_div(Self::granule_bytes(hold))
            .map_or(usize::MAX, |granules| {
                usize::try_from(granules).unwrap_or(usize::MAX)
            });
        wanted.min(spare)
    }

    /// **The store slots whose card bytes the pool holds room for**: those [`Self::stored_hold_granules`] reach from the
    /// store's first (the covered slots and the granules past them); zero with none held.
    #[must_use]
    pub fn stored_hold_slots(&self) -> usize {
        Self::slots_of(self.stored_hold, self.stored_hold_granules())
    }

    /// **The store slots the device may map now**: the granules held, no more than those it holds mapped and the ones
    /// the budget's free bytes (`account`) hold past `records`, every record the promised seats still want; so a map
    /// never takes another record's bytes. Zero with none held.
    #[must_use]
    pub fn stored_hold_map_slots(&self, account: Option<&Account>, records: u64) -> usize {
        let hold = self.stored_hold;
        let room = crate::budget_free(account)
            .saturating_sub(records)
            .saturating_add(hold.backed)
            .checked_div(Self::granule_bytes(hold))
            .map_or(usize::MAX, |granules| {
                usize::try_from(granules).unwrap_or(usize::MAX)
            });
        Self::slots_of(hold, self.stored_hold_granules().min(room))
    }

    /// The bytes of one granule of `hold` (every slot's card bytes).
    const fn granule_bytes(hold: StoredHold) -> u64 {
        let granule = if hold.granule_slots == 0 {
            1
        } else {
            hold.granule_slots
        };
        (granule as u64).saturating_mul(hold.bytes)
    }

    /// The slots `granules` granules past `hold`'s covered slots reach from the store's first; zero for none.
    fn slots_of(hold: StoredHold, granules: usize) -> usize {
        if granules == 0 {
            return 0;
        }
        hold.covered_slots + granules.saturating_mul(hold.granule_slots.max(1))
    }

    /// **The bytes the stored blocks' card parts still want of the budget**: [`Self::stored_hold_granules`]' bytes less
    /// what the device holds mapped for them.
    #[must_use]
    pub fn stored_hold_wanted(&self) -> u64 {
        (self.stored_hold_granules() as u64)
            .saturating_mul(Self::granule_bytes(self.stored_hold))
            .saturating_sub(self.stored_hold.backed)
    }

    /// **`wanted` records with the stored blocks' card parts beside them**: what every shared road reads the one
    /// budget's free bytes against.
    #[must_use]
    pub fn with_stored_hold(&self, wanted: u64) -> u64 {
        wanted.saturating_add(self.stored_hold_wanted())
    }
}

#[cfg(test)]
#[path = "stored_hold_tests.rs"]
mod tests;
