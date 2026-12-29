// =============================================================================
// File: images.rs
// Description: Where the copies of a cached prefix find a tensor group's cards: the stream they run behind, the cache, and a
//              seat's record on every one.
// Example: for (card, stream, cache) in group.image_cards() { .. } let spots = group.record_spots(seat)?;
// =============================================================================

//! Every card has its own pieces of the cache's blocks, and its own heads' part of a record. A page is those parts one behind
//! another ([`super::pages`]), and each of them was written behind the passes of its own card's stream.

use super::{NanoGroup, Rank};
use crate::driver::{Card, Stream};
use crate::engine::EngineError;
use std::sync::Arc;

impl NanoGroup {
    /// Each card, the stream that its passes are queued on and where its cache starts.
    pub(crate) fn image_cards(&self) -> impl Iterator<Item = (&Arc<Card>, &Stream, u64)> {
        let place = |rank: &'_ Rank| rank.cache.address();
        self.ranks
            .iter()
            .map(move |rank| (rank.work.card(), &rank.stream, place(rank)))
    }

    /// Where each card has its part of the seat's record: the first byte and how many.
    ///
    /// # Errors
    /// A group that ended or a seat without a record.
    pub(crate) fn record_spots(&self, seat: usize) -> Result<Vec<(u64, u64)>, EngineError> {
        let slot = self.admit_page(seat, self.page_bytes())?;
        let spot = |rank: &Rank| {
            let own = rank.records.address() + (slot * rank.slot) as u64;
            (own, rank.state as u64)
        };
        Ok(self.ranks.iter().map(spot).collect())
    }
}
