// =============================================================================
// File: parked.rs
// Description: A Nano seat on its way out of the cards of a tensor group and back: its state and its cache blocks, in one piece
//              of page-locked host memory.
// Example: group.move_seat(seat, &blocks, (&store, 0), CopyDirection::Out)?;
// =============================================================================

//! A seat that waits in host memory while others need its blocks keeps its page ([`super::pages`]) and, behind it, its blocks in
//! the order of its positions. Every card has the whole cache with the same bits, so on the way out each card brings an equal
//! part of the blocks, all links at once, and on the way in every card takes them all.

use super::NanoGroup;
use super::places::{BLOCK, HEADS, record_bytes};
use crate::driver::PinnedBuffer;
use crate::engine::EngineError;
use std::sync::Arc;
use tenta_pool_runtime::transfer::{CopyDirection, block_runs};

impl NanoGroup {
    /// Copy the seat between the cards and `store`, where it lies from `at` on, and wait for it, behind every pass that the cards
    /// were told. A seat that comes back stands where [`Self::start_at`] put it.
    ///
    /// # Errors
    /// A seat without a record, a block that the cache does not have or a place past the store, before any effect, or the failure
    /// of a card, which ends the group.
    pub(crate) fn move_seat(
        &self,
        seat: usize,
        blocks: &[u32],
        (store, at): (&Arc<PinnedBuffer>, usize),
        way: CopyDirection,
    ) -> Result<(), EngineError> {
        let slot = self.admit_page(seat, self.page_bytes())?;
        let end = at.checked_add(self.page_bytes() + blocks.len() * BLOCK);
        if end.is_none_or(|end| end > store.len()) {
            return Err("a parked Nano seat past its store".into());
        }
        let pool = self.pool()?;
        if blocks.iter().any(|&block| block as usize >= pool) {
            return Err("a parked Nano seat on blocks of another cache".into());
        }
        let moved = self.move_parts(slot, blocks, (store, at), way);
        self.or_lost(moved)
    }

    fn move_parts(
        &self,
        slot: usize,
        blocks: &[u32],
        (store, at): (&PinnedBuffer, usize),
        way: CopyDirection,
    ) -> Result<(), EngineError> {
        let state = record_bytes(HEADS / self.ranks.len());
        let behind = at + self.page_bytes();
        let part = blocks.len().div_ceil(self.ranks.len());
        for (index, rank) in self.ranks.iter().enumerate() {
            #[cfg(test)]
            rank.refuses()?;
            let own = rank.records.view(slot * state, state)?;
            let (place, stream) = (at + index * state, &rank.stream);
            let first = match way {
                CopyDirection::Out => {
                    own.read_async(store, place, stream)?;
                    (index * part).min(blocks.len())
                }
                CopyDirection::In => {
                    own.write_async(store, place, stream)?;
                    0
                }
            };
            let last = match way {
                CopyDirection::Out => (first + part).min(blocks.len()),
                CopyDirection::In => blocks.len(),
            };
            let mut place = behind + first * BLOCK;
            for (first, count) in block_runs(&blocks[first..last]) {
                let own = rank.cache.view(first as usize * BLOCK, count * BLOCK)?;
                match way {
                    CopyDirection::Out => own.read_async(store, place, stream)?,
                    CopyDirection::In => own.write_async(store, place, stream)?,
                }
                place += own.len();
            }
        }
        for rank in &self.ranks {
            rank.stream.synchronize()?;
        }
        Ok(())
    }
}
