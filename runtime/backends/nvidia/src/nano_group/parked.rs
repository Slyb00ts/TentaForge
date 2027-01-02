// =============================================================================
// File: parked.rs
// Description: A Nano seat on its way out of the cards of a tensor group and back: its state and its cache blocks, in one piece
//              of page-locked host memory.
// Example: group.move_seat(seat, &blocks, (&store, 0), CopyDirection::Out)?;
// =============================================================================

//! A seat that waits in host memory while others need its blocks keeps its page ([`super::pages`]) and, behind it, its blocks in
//! the order of its positions, one card's pieces of all of them behind another's. So each card moves its own, all links at once.

use super::places::BLOCK;
use super::{NanoGroup, Rank};
use crate::driver::PinnedBuffer;
use crate::engine::EngineError;
use crate::engine::copy_queue::{CopyRefused, copy_admitted};
use std::sync::Arc;
use tenta_pool_runtime::transfer::{CopyDirection, block_runs};

/// Queue the copies of every card, first to last, and then wait for all of them. A card that refuses ends it at once, with the
/// copies of the cards before it on their way.
fn copy_on_every_card<C>(
    cards: &[C],
    queue: impl Fn(usize, &C) -> Result<(), EngineError>,
    wait: impl Fn(&C) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    for (index, card) in cards.iter().enumerate() {
        queue(index, card)?;
    }
    cards.iter().try_for_each(wait)
}

impl NanoGroup {
    /// Copy the seat between the cards and `store`, where it lies from `at` on, and wait for it, behind every pass that the cards
    /// were told. A seat that comes back stands where [`Self::start_at`] put it.
    ///
    /// # Errors
    /// [`CopyRefused::Before`] for a seat without a record, a block that the cache does not have, a place past the store and a
    /// group that is lost, [`CopyRefused::Begun`] for the failure of a card, which ends the group. The group then waits for its
    /// cards, but a card that does not answer that wait says nothing of its copies, so the wait is no proof that they ended.
    pub(crate) fn move_seat(
        &self,
        seat: usize,
        blocks: &[u32],
        (store, at): (&Arc<PinnedBuffer>, usize),
        way: CopyDirection,
    ) -> Result<(), CopyRefused> {
        copy_admitted(self.admit_move(seat, blocks, (store, at)), |slot| {
            self.or_lost(self.move_parts(slot, blocks, (store, at), way))
        })
    }

    /// The slot of the seat's state, where the move has its blocks and its place in the store.
    fn admit_move(
        &self,
        seat: usize,
        blocks: &[u32],
        (store, at): (&PinnedBuffer, usize),
    ) -> Result<usize, EngineError> {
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
        Ok(slot)
    }

    fn move_parts(
        &self,
        slot: usize,
        blocks: &[u32],
        (store, at): (&PinnedBuffer, usize),
        way: CopyDirection,
    ) -> Result<(), EngineError> {
        let behind = at + self.page_bytes();
        let queue = |index: usize, rank: &Rank| {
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
            Ok(())
        };
        copy_on_every_card(&self.ranks, queue, |rank| Ok(rank.stream.synchronize()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::thread::JoinHandle;

    /// A card whose copies run on their own, and end once they are let go.
    struct Card {
        gate: mpsc::Sender<()>,
        go: Mutex<Option<mpsc::Receiver<()>>>,
        copies: Mutex<Option<JoinHandle<()>>>,
    }

    /// **The refusal of one card says nothing of the others.** The first, the second or the last of four cards refuses its copies,
    /// or does not answer the wait behind them. The cards before it copy then, all of them in the second case, and end only later,
    /// so the answer has to be that copies began, for the first card too: it may have some of its own. A group that is lost
    /// refuses before any copy, however often it is asked. The cards are simulated.
    ///
    /// **Mutation.** Answer a card that refuses as a move that was refused before: this fails.
    #[test]
    fn a_card_that_refuses_leaves_the_others_copying() {
        const CARDS: usize = 4;
        for sick in [0, 1, CARDS - 1] {
            for waits in [false, true] {
                let case = format!("card {sick}, waits {waits}");
                let ended = Arc::new(AtomicUsize::new(0));
                let lost = AtomicBool::new(false);
                let told = AtomicUsize::new(0);
                let cards: Vec<Card> = (0..CARDS)
                    .map(|_| {
                        let (gate, go) = mpsc::channel();
                        let (go, copies) = (Mutex::new(Some(go)), Mutex::new(None));
                        Card { gate, go, copies }
                    })
                    .collect();
                let index_of = |card: &Card| cards.iter().position(|c| std::ptr::eq(c, card));
                let queue = |index: usize, card: &Card| {
                    told.fetch_add(1, Ordering::SeqCst);
                    if index == sick && !waits {
                        return Err("a card that refuses".into());
                    }
                    let go = card.go.lock().unwrap().take().unwrap();
                    let ended = Arc::clone(&ended);
                    let copies = std::thread::spawn(move || {
                        go.recv().unwrap();
                        ended.fetch_add(1, Ordering::SeqCst);
                    });
                    *card.copies.lock().unwrap() = Some(copies);
                    Ok(())
                };
                let wait = |card: &Card| {
                    if index_of(card) == Some(sick) {
                        return Err("a card that does not answer".into());
                    }
                    card.gate.send(()).unwrap();
                    card.copies.lock().unwrap().take().unwrap().join().unwrap();
                    Ok(())
                };
                let go = || {
                    let admitted = match lost.load(Ordering::SeqCst) {
                        true => Err("a group that is lost".into()),
                        false => Ok(()),
                    };
                    copy_admitted(admitted, |()| {
                        let moved = copy_on_every_card(&cards, queue, wait);
                        lost.store(moved.is_err(), Ordering::SeqCst);
                        moved
                    })
                };
                assert!(matches!(go(), Err(CopyRefused::Begun(_))), "{case}");
                let (begun, done) = match waits {
                    true => (CARDS, sick),
                    false => (sick, 0),
                };
                assert_eq!(ended.load(Ordering::SeqCst), done, "{case}: still copying");
                let heard = told.load(Ordering::SeqCst);
                for _ in 0..9 {
                    assert!(matches!(go(), Err(CopyRefused::Before(_))), "{case}");
                }
                assert_eq!(told.load(Ordering::SeqCst), heard, "{case}: no word more");
                for card in &cards {
                    let _ = card.gate.send(());
                    if let Some(copies) = card.copies.lock().unwrap().take() {
                        copies.join().unwrap();
                    }
                }
                assert_eq!(ended.load(Ordering::SeqCst), begun, "{case}");
            }
        }
    }
}
