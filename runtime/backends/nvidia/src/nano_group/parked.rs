// =============================================================================
// File: parked.rs
// Description: A Nano seat on its way out of the cards of a tensor group and back: its state and its cache blocks, in one piece
//              of page-locked host memory.
// Example: group.move_seat(seat, &blocks, (&store, 0), CopyDirection::Out)?;
// =============================================================================

//! A seat that waits in host memory while others need its blocks keeps its page ([`super::pages`]) and, behind it, its blocks in
//! the order of its positions, one card's pieces of all of them behind another's. So each card moves its own, all links at once.

use super::NanoGroup;
use super::places::BLOCK;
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
        let pieces = blocks.len() * BLOCK * self.ranks.len();
        let end = at.checked_add(self.page_bytes() + pieces);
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
        let behind = at + self.page_bytes();
        for (index, rank) in self.ranks.iter().enumerate() {
            #[cfg(test)]
            rank.refuses()?;
            let own = rank.state(slot)?;
            let (place, stream) = (at + index * rank.state, &rank.stream);
            match way {
                CopyDirection::Out => own.read_async(store, place, stream)?,
                CopyDirection::In => own.write_async(store, place, stream)?,
            }
            let mut place = behind + index * blocks.len() * BLOCK;
            for (first, count) in block_runs(blocks) {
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
