// =============================================================================
// File: snapshots.rs
// Description: The prefix handles of the resident NemoChonk pair: a page of each card's record in host memory, and the blocks of the cache both cards number alike.
// Example: publish_across(&mut [&mut pair as &mut dyn SnapshotCard], seat, positions, handle)
// =============================================================================

//! The pair is one [`SnapshotCard`]: its cards keep their heads' part each, and a word moves both or none. A handle ends
//! at a multiple of [`SNAPSHOT_GRID`] positions, where its last block is full, so nobody writes a block it holds.

use super::super::snapshot_cards::SnapshotCard;
use super::{HOST_BLOCKS, NanoResidentPair};
use crate::kernels::chunk::Seat;
use crate::kernels::nemochonk::BLOCK_POSITIONS;
use crate::kernels::schedule::snapshot::SnapshotPages;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;

/// The positions a seat may be kept at: the multiples of a block. A prompt has the same bits whether it is cut there or not
/// (`a_seat_goes_on_from_a_handle_as_if_it_had_read_the_prefix`).
pub(crate) const SNAPSHOT_GRID: usize = BLOCK_POSITIONS;
// the host cuts a prompt at the shared grid, and a handle of another one would never be asked for
const _: () = assert!(SNAPSHOT_GRID as u64 == tenta_schedule::nemochonk::SNAPSHOT_GRID);

/// The host pages of the handles, a store a card.
#[derive(Debug, Default)]
pub(super) struct HandlePages(pub(super) Vec<SnapshotPages>);

impl HandlePages {
    pub(super) fn of(cards: usize) -> Self {
        Self((0..cards).map(|_| SnapshotPages::default()).collect())
    }

    /// The address of a handle's page on each card.
    fn places(&self, handle: u64) -> io::Result<Vec<u64>> {
        let places = self.0.iter().map(|pages| pages.va_of(handle));
        let places = places.collect::<Option<_>>();
        places.ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "a snapshot nobody holds"))
    }

    fn stand_at(&self, handle: u64, positions: usize) -> bool {
        let mut pages = self.0.iter();
        pages.all(|pages| pages.positions_of(handle) == Some(positions))
    }
}

fn page(card: &NativeContext, bytes: usize) -> io::Result<MemoryBuffer> {
    MemoryBuffer::allocate(card, bytes as u64, MemoryKind::HostData)
}

impl NanoResidentPair {
    /// The host bytes of one handle over both cards.
    pub(crate) fn snapshot_page_bytes(&self) -> u64 {
        let bytes = self.target.record_bytes();
        bytes.into_iter().map(|bytes| bytes as u64).sum()
    }

    /// Whether a prompt on the matrix units keeps its state inside the last pass, for the host has room for handles.
    pub(crate) fn keep_in_pass(&mut self, room: bool) -> io::Result<()> {
        self.keeps = room && self.codes_prompt();
        if self.keeps {
            self.target.open_landings()?;
        }
        Ok(())
    }

    /// Gives back the pages beyond `keep` that no handle has.
    pub(crate) fn trim_spare_pages(&mut self, keep: usize) {
        for pages in &mut self.pages.0 {
            pages.trim(keep);
        }
    }

    /// Allocates the pages of `count` handles, so that a prompt that makes a handle allocates none.
    pub(crate) fn fill_spare_pages(&mut self, count: usize) {
        let bytes = self.target.record_bytes();
        for ((pages, card), bytes) in self.pages.0.iter_mut().zip(&self.held.cards).zip(bytes) {
            pages.fill(count, bytes, |bytes| page(card, bytes));
        }
    }

    /// How many blocks of the host's size a handle's `blocks` and a seat's are each the last holder of.
    pub(crate) fn prefix_holding(&self, blocks: &[u32], seat: Seat) -> (usize, usize) {
        let [handle, seat] = self.target.held_alone(blocks, seat.index());
        (handle * HOST_BLOCKS, seat * HOST_BLOCKS)
    }
}

impl SnapshotCard for NanoResidentPair {
    fn admit_snapshot(&self, seat: Seat, positions: usize, handle: u64) -> io::Result<()> {
        if self
            .pages
            .0
            .iter()
            .any(|pages| pages.positions_of(handle).is_some())
        {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "a handle that holds a snapshot",
            ));
        }
        self.target.admit_shared(seat.index(), positions)
    }

    fn stage_snapshot_page(&mut self) -> io::Result<()> {
        let bytes = self.target.record_bytes();
        for ((pages, card), bytes) in self.pages.0.iter_mut().zip(&self.held.cards).zip(bytes) {
            pages.stage(bytes, |bytes| page(card, bytes))?;
        }
        Ok(())
    }

    fn share_prefix(&mut self, seat: Seat, positions: usize) -> io::Result<Vec<u32>> {
        // A handle has the head's rows of all its positions.
        self.store_owed(seat.index())
            .map_err(|refusal| io::Error::other(refusal.to_string()))?;
        self.target.share_prefix(seat.index(), positions)
    }

    fn take_snapshot(&mut self, seat: Seat, positions: usize, handle: u64) -> io::Result<()> {
        let bytes = self.target.record_bytes();
        let stores = self.pages.0.iter_mut().zip(&bytes);
        let taken = stores.map(|(pages, &bytes)| pages.take_spare(bytes));
        let taken = taken.collect::<Vec<_>>();
        let buffers = taken.into_iter().map(|page| page.map(|page| page.buffer));
        let buffers = buffers.collect::<Vec<_>>();
        let places = buffers
            .iter()
            .map(|page| page.as_ref().map(MemoryBuffer::va));
        let places = places.collect::<Option<Vec<_>>>();
        let kept = places
            .ok_or_else(|| io::Error::other("a snapshot was taken with no page staged for it"))
            .and_then(|places| self.target.save_record(seat.index(), positions, &places));
        for ((pages, buffer), bytes) in self.pages.0.iter_mut().zip(buffers).zip(bytes) {
            match buffer {
                Some(buffer) if kept.is_ok() => pages.hold(handle, buffer, positions, 0, bytes),
                Some(buffer) => pages.give_back(buffer, bytes, 0),
                None => {}
            }
        }
        kept
    }

    fn unshare_prefix(&mut self, blocks: &[u32]) -> io::Result<usize> {
        self.target.drop_prefix(blocks)
    }

    /// A seat that stores nothing may have the blocks of a promise. They go for the handle's.
    fn held_blocks(&self, seat: Seat) -> usize {
        match self.target.position(seat.index()) {
            0 => 0,
            _ => self.target.held_blocks(seat.index()),
        }
    }

    fn admit_restore(&self, seat: Seat, handle: u64, positions: usize) -> io::Result<()> {
        if !self.pages.stand_at(handle, positions) || self.target.position(seat.index()) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a snapshot of other positions, or a seat that holds some",
            ));
        }
        Ok(())
    }

    fn adopt_prefix(&mut self, seat: Seat, blocks: &[u32]) -> io::Result<()> {
        self.target.adopt_prefix(seat.index(), blocks)
    }

    fn restore_snapshot(&mut self, seat: Seat, handle: u64, positions: usize) -> io::Result<usize> {
        let places = self.pages.places(handle)?;
        self.target.load_record(seat.index(), positions, &places)?;
        // A request begins. The blocks have the head's rows of these positions. The target's hidden row of the last one is not
        // kept, so the head stores the next one beside zeros.
        self.drafting.begin(seat.index());
        Ok(positions)
    }

    /// Only a seat that a failed attach left half begun is cut, and always whole.
    fn truncate_sequence(&mut self, seat: Seat, _: usize) -> io::Result<usize> {
        self.target.reset(seat.index())
    }

    fn release_snapshot(&mut self, handle: u64) -> bool {
        // where the wait fails, the target answers nothing any more
        let _over = self.target.land();
        let mut held = true;
        for pages in &mut self.pages.0 {
            held &= pages.release(handle);
        }
        held
    }
}
