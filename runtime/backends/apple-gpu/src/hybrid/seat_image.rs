// =============================================================================
// File: seat_image.rs
// Description: The hybrid Metal engine's side of ABI 49 group 43 (seat images): a whole seat — its
//              attention key and value blocks and its recurrent state — read out in windows
//              straight from the paged caches and the seat's state buffers, and written back in
//              windows into an empty seat.
// Example: let blocks = engine.seat_range_blocks(seat, 0, held)?; engine.read_seat_body(seat, &blocks, 0, &mut window)?;
// =============================================================================

//! **A seat that cannot rewind moves only whole**: the range is `[0, positions)` where the seat
//! stands, and the image is the blocks' keys and values, then the state page at that position (the
//! recurrent buffers in layer order, state then window, as a snapshot page). A window is read from
//! the buffers as they stand after the seat's last pass; the seat's state is put into the resident
//! set first (handles move, no byte does). An import maps the blocks at its first window and writes
//! each window into them and into the seat's state buffers as it lands.

use super::{AppleResult, DflashDrive, HybridEngine};
use crate::device::{MetalBuffer, MetalDevice};
use tenta_device::plugin::repr::SeatAcquireRepr;

impl HybridEngine {
    /// **The physical blocks of `seat` when `[start, end)` is the seat whole** (`start == 0`, `end`
    /// where it stands, its state its own), or `None` for any other range.
    pub(crate) fn seat_range_blocks(
        &self,
        seat: usize,
        start: usize,
        end: usize,
    ) -> AppleResult<Option<Vec<u32>>> {
        self.pool.admit(seat)?;
        if start != 0 || end == 0 || end != self.pool.held(seat) || !self.owned[seat] {
            return Ok(None);
        }
        let count = end.div_ceil(crate::engine::CACHE_BLOCK_POSITIONS as usize);
        Ok(Some(self.pool.mapped_blocks(seat, count)?))
    }

    /// Reads the window at `offset` of the body of `seat`'s image of `blocks`: their keys and
    /// values, then the seat's state.
    pub(crate) fn read_seat_body(
        &mut self,
        seat: usize,
        blocks: &[u32],
        offset: usize,
        destination: &mut [u8],
    ) -> AppleResult<()> {
        self.bring(seat)?;
        let planes = self.transfer_shape()?.plane_bytes();
        let pick = |places: &[usize]| {
            places
                .iter()
                .map(|place| self.seat.get(*place).ok_or(super::AppleRefusal::OutOfRange))
                .collect::<AppleResult<Vec<&MetalBuffer>>>()
        };
        let caches = pick(&self.attention_places()?)?;
        let states = pick(&self.recurrent)?;
        crate::seats::read_body(&caches, blocks, planes, &states, offset, destination)
    }

    /// Writes `source` at `offset` of the body of `seat`'s image of `blocks`.
    pub(crate) fn write_seat_body(
        &mut self,
        seat: usize,
        blocks: &[u32],
        offset: usize,
        source: &[u8],
    ) -> AppleResult<()> {
        self.bring(seat)?;
        let planes = self.transfer_shape()?.plane_bytes();
        let attention = self.attention_places()?;
        let mut states: Vec<Option<&mut MetalBuffer>> = std::iter::repeat_with(|| None)
            .take(self.recurrent.len())
            .collect();
        let mut caches = Vec::with_capacity(attention.len());
        for (place, buffer) in self.seat.iter_mut().enumerate() {
            if let Some(index) = self.recurrent.iter().position(|state| *state == place) {
                states[index] = Some(buffer);
            } else if attention.binary_search(&place).is_ok() {
                caches.push(buffer);
            }
        }
        let mut states = states
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or(super::AppleRefusal::OutOfRange)?;
        crate::seats::write_body(&mut caches, blocks, planes, &mut states, offset, source)
    }

    /// **Whether `seat` stands at the start of a whole import**: it holds nothing and has no verify
    /// to commit.
    pub(crate) fn seat_stands_at(&self, seat: usize, start: usize) -> bool {
        start == 0
            && self.pool.held(seat) == 0
            && self.pool.held_blocks(seat) == 0
            && !self.verify_pending(seat)
    }

    /// **Maps fresh blocks for `[0, end)` into the empty `seat`**, with its recurrent buffers, and
    /// answers the blocks in order, or the pool's code (`SeatAcquireRepr`'s) with nothing mapped
    /// when the pool cannot hold them.
    pub(crate) fn begin_seat_import(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        end: usize,
    ) -> AppleResult<Result<Vec<u32>, u32>> {
        // (ABI 80) a word that moves the seat gives up a prompt pass a cut left on it
        self.drop_cut_of(seat);
        let owned = self.owned[seat];
        if self.own_state(device, seat).is_err() {
            return Ok(Err(SeatAcquireRepr::EXHAUSTED_STATE_PAGES));
        }
        // the caches are cut for the image's blocks before the table hands them out (ADR-0069 A2-3)
        // an import writes the empty seat from position 0
        if self.back_import(device, &[(seat, 0, end)]).is_err()
            || self.admit_import(&[(seat, end)]).is_err()
        {
            if !owned {
                self.disown(device, seat)?;
            }
            return Ok(Err(SeatAcquireRepr::EXHAUSTED_BLOCKS));
        }
        if self.map_seat(device, seat, 0, end).is_err() {
            self.pool.truncate(seat, 0)?;
            // a state taken for this import goes back with it: nothing is taken
            if !owned {
                self.disown(device, seat)?;
            }
            return Ok(Err(SeatAcquireRepr::EXHAUSTED_BLOCKS));
        }
        let count = end.div_ceil(crate::engine::CACHE_BLOCK_POSITIONS as usize);
        Ok(Ok(self.pool.mapped_blocks(seat, count)?))
    }

    /// Whether an import's `blocks` are still `seat`'s, mapped into it and written by no pass: the
    /// seat still holds no position and exactly them.
    pub(crate) fn seat_import_holds(
        &self,
        seat: usize,
        end: usize,
        blocks: &[u32],
    ) -> AppleResult<bool> {
        let count = end.div_ceil(crate::engine::CACHE_BLOCK_POSITIONS as usize);
        if self.pool.held(seat) != 0 || self.pool.held_blocks(seat) != count {
            return Ok(false);
        }
        Ok(self.pool.mapped_blocks(seat, count)? == blocks)
    }

    /// **The seat stands at `end`** with the imported state, its blocks its own, when the import's
    /// blocks are still the seat's; `false` (nothing changed) otherwise. Its drafters start as an
    /// attached seat's do.
    pub(crate) fn finish_seat_import(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        end: usize,
        blocks: &[u32],
    ) -> AppleResult<bool> {
        if !self.seat_import_holds(seat, end, blocks)? {
            return Ok(false);
        }
        self.pool.set_held(seat, end);
        self.mtp_start_at(seat, end);
        self.dflash_make_rings_for(device, &[seat]);
        self.dflash_start_at(seat, end);
        self.dspine_start_at(seat, end);
        Ok(true)
    }

    /// **Gives back what an import that will not complete mapped and wrote**, where its blocks are
    /// still the seat's: the blocks, and the state bytes written so far (cleared).
    pub(crate) fn abandon_seat_import(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        end: usize,
        blocks: &[u32],
    ) -> AppleResult<()> {
        if self.seat_import_holds(seat, end, blocks)? {
            self.pool.truncate(seat, 0)?;
            self.clear(device, seat)?;
        }
        Ok(())
    }
}
