// =============================================================================
// File: pages.rs
// Description: The recurrent state of a Nano seat between the cards of a tensor group and host memory: a snapshot of where the
//              seat stands or of a row that its prompt passed, and a seat that goes on from one.
// Example: let copy = group.read_page(seat, &page)?; group.start_at(other, 4096)?; group.write_page(other, &page)?;
// =============================================================================

//! **A page** is the seat's record on every card, one card's heads behind another's, so a card moves its part in one copy. A
//! group of another size has another page, and only the group that wrote a page reads it. The copies are queued on each card's
//! own stream behind the passes that made the state, and nobody waits for them.
//!
//! **The last row of a prompt is a decode row**, whose sums are not those that a longer prompt has there. So the seat's own state
//! at that row is no snapshot ([`NanoGroup::stands_in_a_prompt`]), and the one that the next question goes on from is a state
//! that the wide pass keeps on its way ([`NanoGroup::keeps_at`]).

use super::places::{HEADS, record_bytes};
use super::{NanoGroup, Rank};
use crate::driver::{DeviceView, Event, PinnedBuffer};
use crate::engine::EngineError;
use crate::engine::pages::PageTake;
use crate::nano_arena::PageCopy;
use std::sync::Arc;

impl NanoGroup {
    /// Queue a copy of every card between its part of a page and its part of the slot, which is where `copy` finds it. Where a card
    /// refuses, the copies of the others are over before the page goes back to who gave it.
    fn queue_page(
        &self,
        slot: usize,
        copy: impl Fn(&Rank, DeviceView<'_>, usize) -> Result<(), EngineError>,
    ) -> Result<PageCopy, EngineError> {
        let queued = self.queue_parts(slot, copy);
        self.or_lost(queued)
    }

    fn queue_parts(
        &self,
        slot: usize,
        copy: impl Fn(&Rank, DeviceView<'_>, usize) -> Result<(), EngineError>,
    ) -> Result<PageCopy, EngineError> {
        let bytes = record_bytes(HEADS / self.ranks.len());
        let mut ends: Vec<Event> = Vec::with_capacity(self.ranks.len());
        for (index, rank) in self.ranks.iter().enumerate() {
            let state = rank.records.view(slot * bytes, bytes)?;
            copy(rank, state, index * bytes)?;
            let end = rank.work.card().create_event()?;
            end.record(Some(&rank.stream))?;
            ends.push(end);
        }
        Ok(PageCopy::queued(ends))
    }

    /// The slot of a seat's state for a page of so many bytes.
    pub(super) fn admit_page(&self, seat: usize, bytes: usize) -> Result<usize, EngineError> {
        self.stands()?;
        if bytes != self.page_bytes() {
            return Err("a Nano page of another size".into());
        }
        self.seats()?.slot(seat)
    }

    fn read_slot(&self, slot: usize, page: &Arc<PinnedBuffer>) -> Result<PageCopy, EngineError> {
        self.queue_page(slot, |rank, state, at| {
            Ok(state.read_async(page, at, &rank.stream)?)
        })
    }

    /// Queue the copy of the seat's state into `page`: the state behind its last committed row.
    ///
    /// # Errors
    /// A page of another size or a seat without a record, before any effect, or a card's refusal.
    pub(crate) fn read_page(
        &self,
        seat: usize,
        page: &Arc<PinnedBuffer>,
    ) -> Result<PageCopy, EngineError> {
        self.read_slot(self.admit_page(seat, page.len())?, page)
    }

    /// The page that a slot's state makes, waited for.
    fn slot_page(&self, slot: usize) -> Result<Vec<u8>, EngineError> {
        let bytes = record_bytes(HEADS / self.ranks.len());
        let mut page = vec![0; self.page_bytes()];
        for (rank, part) in self.ranks.iter().zip(page.chunks_exact_mut(bytes)) {
            rank.stream.synchronize()?;
            rank.records.view(slot * bytes, bytes)?.read(part)?;
        }
        Ok(page)
    }

    /// The page that [`Self::read_page`] copies, waited for.
    ///
    /// # Errors
    /// As [`Self::read_page`].
    pub(crate) fn page(&self, seat: usize) -> Result<Vec<u8>, EngineError> {
        self.slot_page(self.admit_page(seat, self.page_bytes())?)
    }

    /// Let the prompt that the seat reads next, or goes on with, keep the state behind its first `at` positions, once one of
    /// its calls has passed them. Another place than before is another prompt's.
    pub(crate) fn keeps_at(&mut self, seat: usize, at: Option<usize>) {
        self.seats_mut().keeps_at(seat, at);
    }

    /// Whether the state behind the first `at` positions of the seat is kept.
    pub(crate) fn has_kept(&self, seat: usize, at: usize) -> bool {
        self.seats()
            .is_ok_and(|seats| seats.kept(seat, at).is_some())
    }

    fn kept_slot(&self, seat: usize, at: usize) -> Result<usize, EngineError> {
        let slot = self.seats()?.kept(seat, at);
        Ok(slot.ok_or("a state that no Nano prompt kept")?)
    }

    /// Queue the copy of the state behind the first `at` positions of the seat into `page`.
    ///
    /// # Errors
    /// A state that is not kept or a page of another size, before any effect, or a card's refusal.
    pub(crate) fn read_kept_page(
        &self,
        (seat, at): (usize, usize),
        page: &Arc<PinnedBuffer>,
    ) -> Result<PageCopy, EngineError> {
        self.admit_page(seat, page.len())?;
        self.read_slot(self.kept_slot(seat, at)?, page)
    }

    /// The page that [`Self::read_kept_page`] copies, waited for.
    ///
    /// # Errors
    /// As [`Self::read_kept_page`].
    pub(crate) fn kept_page(&self, seat: usize, at: usize) -> Result<Vec<u8>, EngineError> {
        self.slot_page(self.kept_slot(seat, at)?)
    }

    /// Whether the state behind the seat's last row is the one that a longer prompt has there.
    pub(crate) fn stands_in_a_prompt(&self, seat: usize) -> bool {
        self.seats()
            .is_ok_and(|seats| seats.stands_in_a_prompt(seat))
    }

    /// The state that the seat came back on is not the one that a longer prompt has there ([`Self::stands_in_a_prompt`]).
    ///
    /// # Errors
    /// A group that ended, or no such seat.
    pub(crate) fn ends_decoded(&mut self, seat: usize) -> Result<(), EngineError> {
        self.stands()?;
        self.seats_mut().ends_decoded(seat)
    }

    /// End what the seat was and let it stand at `position`, on the state that the next page brings.
    ///
    /// # Errors
    /// A position past the window, no record for the seat, or a card's refusal.
    pub(crate) fn start_at(
        &mut self,
        seat: usize,
        position: usize,
    ) -> Result<PageTake, EngineError> {
        if position > self.seats()?.window() {
            return Err("a Nano seat past its window".into());
        }
        self.leave_prompt(seat)?;
        self.seats_mut().begin(seat)?;
        let taken = self.take(seat)?;
        if matches!(taken, PageTake::Taken(_)) {
            self.seats_mut().starts_at(seat, position)?;
        }
        Ok(taken)
    }

    /// Queue the copy of `page` into the seat, which stands where [`Self::start_at`] put it. What is queued behind this goes
    /// on from there.
    ///
    /// # Errors
    /// As [`Self::read_page`].
    pub(crate) fn write_page(
        &self,
        seat: usize,
        page: &Arc<PinnedBuffer>,
    ) -> Result<PageCopy, EngineError> {
        let slot = self.admit_page(seat, page.len())?;
        self.queue_page(slot, |rank, state, at| {
            Ok(state.write_async(page, at, &rank.stream)?)
        })
    }

    /// Write `page` as [`Self::write_page`] does, and wait for it.
    ///
    /// # Errors
    /// As [`Self::read_page`].
    pub(crate) fn put_page(&self, seat: usize, page: &[u8]) -> Result<(), EngineError> {
        let slot = self.admit_page(seat, page.len())?;
        let bytes = record_bytes(HEADS / self.ranks.len());
        for (rank, part) in self.ranks.iter().zip(page.chunks_exact(bytes)) {
            rank.records
                .view(slot * bytes, bytes)?
                .write_on(part, &rank.stream)?;
        }
        Ok(())
    }

    /// Copy the state of one slot to another on every card, behind what the cards were told.
    pub(super) fn copy_slot(&self, from: usize, to: usize) -> Result<(), EngineError> {
        let bytes = record_bytes(HEADS / self.ranks.len());
        for rank in &self.ranks {
            let [from, to] = [from, to].map(|slot| rank.records.view(slot * bytes, bytes));
            from?.copy_to_async(&to?, &rank.stream)?;
        }
        Ok(())
    }
}
