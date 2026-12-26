// =============================================================================
// File: nano_parked.rs
// Description: A Nano seat on its way out of the cards of its span and back: its record and its cache blocks, in one piece of
//              page-locked host memory.
// Example: span.move_seat(seat, &blocks, (&store, 0), CopyDirection::Out)?;
// =============================================================================

//! A seat that waits in host memory while others need its blocks keeps what it stands on, bit for bit: the record of its
//! recurrent layers and every block that it has. Each stage has its part, the parts lie behind one another in the order of
//! the layers, and a part has the record first and the blocks behind it, in the order of the seat's positions. So the seat
//! comes back into any blocks, and every card moves its part at once.

use super::{NanoSpan, Stage, StageCard, invalid, pages::part};
use crate::driver::PinnedBuffer;
use crate::engine::EngineError;
use crate::nano_arena::every_layer;
use crate::nano_seats::block_bytes;
use std::sync::Arc;
use tenta_pool_runtime::transfer::CopyDirection;

/// The blocks that follow one another on a card, as the first of each run, its place among all and its length.
fn runs(blocks: &[u32]) -> impl Iterator<Item = (usize, usize, usize)> {
    let next = |a: &u32, b: &u32| a.checked_add(1) == Some(*b);
    blocks.chunk_by(next).scan(0, |at, run| {
        let first = *at;
        *at += run.len();
        Some((run[0] as usize, first, run.len()))
    })
}

impl StageCard {
    /// Copy this card's part of a seat, and wait for it.
    fn move_seat(
        &mut self,
        (seat, position): (usize, usize),
        blocks: &[u32],
        (store, at): (&PinnedBuffer, usize),
        way: CopyDirection,
    ) -> Result<(), EngineError> {
        let layers = self.session.layers();
        let (record, block) = (part(&layers)?, block_bytes(&layers));
        let at = at + record.start + blocks.len() * block_bytes(&(0..layers.start));
        let link = &self.link;
        match way {
            CopyDirection::Out => self.session.state(seat)?.read_async(store, at, link)?,
            CopyDirection::In => {
                let state = self.session.state_at(seat, position)?;
                state.write_async(store, at, link)?;
            }
        }
        if let Some(cache) = self.session.seats().cache() {
            for (id, first, count) in runs(blocks) {
                let own = cache.view(id * block, count * block)?;
                let at = at + record.len() + first * block;
                match way {
                    CopyDirection::Out => own.read_async(store, at, link)?,
                    CopyDirection::In => own.write_async(store, at, link)?,
                }
            }
        }
        Ok(link.synchronize()?)
    }
}

impl NanoSpan {
    /// The bytes that a seat with so many blocks takes in host memory.
    pub(crate) fn seat_bytes(&self, blocks: usize) -> usize {
        self.page_bytes() + blocks * block_bytes(&every_layer())
    }

    /// Copy the seat between the cards and `store`, where it lies from `at` on, and wait for it. A seat that comes back stands
    /// where [`Self::start_at`] put it. Every pass before this one has ended with the blocks: a seat gives none away sooner.
    ///
    /// # Errors
    /// A seat without a record or a place past the store, before any effect, or the failure of a stage.
    pub(crate) fn move_seat(
        &self,
        seat: usize,
        blocks: &[u32],
        (store, at): (&Arc<PinnedBuffer>, usize),
        way: CopyDirection,
    ) -> Result<(), EngineError> {
        let known = self.admit_page(seat, self.page_bytes())?;
        let end = at.checked_add(self.seat_bytes(blocks.len()));
        if end.is_none_or(|end| end > store.len()) {
            return Err(invalid());
        }
        let (blocks, store): (Arc<[u32]>, _) = (blocks.into(), Arc::clone(store));
        self.queues.ask(move |stage: &mut Stage| {
            if stage.waits_for(known.behind).is_some() {
                stage.walk(None)?;
            }
            let stands = (seat, known.position);
            stage.card.move_seat(stands, &blocks, (&store, at), way)
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Neighbours go in one copy, wherever they lie among the seat's blocks.
    #[test]
    fn neighbours_go_together() {
        let found: Vec<_> = runs(&[7, 8, 9, 3, 5, 4, u32::MAX]).collect();
        let last = u32::MAX as usize;
        assert_eq!(
            found,
            [(7, 0, 3), (3, 3, 1), (5, 4, 1), (4, 5, 1), (last, 6, 1)]
        );
        assert_eq!(runs(&[]).count(), 0);
    }
}
