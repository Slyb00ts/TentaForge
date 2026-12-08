// =============================================================================
// File: seat_image.rs
// Description: The dense Metal engine's side of ABI 49 group 43 (seat images): a block-aligned
//              range of a seat's key and value blocks read out in windows straight from the paged
//              caches, and written back in windows into fresh blocks of a seat standing at the
//              range's start.
// Example: let blocks = engine.seat_range_blocks(seat, 0, 512)?; engine.read_seat_body(&blocks, 0, &mut window)?;
// =============================================================================

//! **A seat that rewinds moves by ranges.** The range `[start, end)` starts on a block boundary
//! and ends on one or at the seat's own end; its image is every layer's keys then values of the
//! blocks that hold it, as a prefix image's. Nothing is staged: a window is read from the
//! shared-storage caches as they stand, and an import maps the range's blocks at its first window
//! and writes each window as it lands, so the host holds one window and the device the seat.

use super::{CACHE_BLOCK_POSITIONS, DenseEngine};
use crate::device::MetalDevice;
use crate::hybrid::DflashDrive;
use crate::refusal::AppleResult;
use tenta_device::plugin::repr::SeatAcquireRepr;

impl DenseEngine {
    /// **The physical blocks that hold `[start, end)` of `seat`**, in order, or `None` where the
    /// seat cannot give that range: a start off a block boundary, an end past what it holds, or an
    /// end inside a block that is not the seat's own end.
    pub(crate) fn seat_range_blocks(
        &self,
        seat: usize,
        start: usize,
        end: usize,
    ) -> AppleResult<Option<Vec<u32>>> {
        self.pool.admit(seat)?;
        let block = CACHE_BLOCK_POSITIONS as usize;
        let held = self.pool.held(seat);
        if start >= end
            || end > held
            || !start.is_multiple_of(block)
            || !(end.is_multiple_of(block) || end == held)
        {
            return Ok(None);
        }
        let blocks = self.pool.mapped_blocks(seat, end.div_ceil(block))?;
        Ok(Some(blocks[start / block..].to_vec()))
    }

    /// Reads the window at `offset` of the body of an image of `blocks`.
    pub(crate) fn read_seat_body(
        &self,
        blocks: &[u32],
        offset: usize,
        destination: &mut [u8],
    ) -> AppleResult<()> {
        let caches: Vec<_> = self.layer_caches().collect();
        let planes = self.transfer_shape()?.plane_bytes();
        crate::seats::read_body(&caches, blocks, planes, &[], offset, destination)
    }

    /// Writes `source` at `offset` of the body of an image of `blocks`.
    pub(crate) fn write_seat_body(
        &mut self,
        blocks: &[u32],
        offset: usize,
        source: &[u8],
    ) -> AppleResult<()> {
        let planes = self.transfer_shape()?.plane_bytes();
        let mut caches: Vec<_> = self.layer_caches_mut().collect();
        crate::seats::write_body(&mut caches, blocks, planes, &mut [], offset, source)
    }

    /// **Whether `seat` stands at exactly `start`**: it holds `start` positions in exactly the
    /// blocks that hold them, and has no verify to commit.
    pub(crate) fn seat_stands_at(&self, seat: usize, start: usize) -> bool {
        let block = CACHE_BLOCK_POSITIONS as usize;
        self.pool.held(seat) == start
            && self.pool.held_blocks(seat) == start.div_ceil(block)
            && !self.verify_pending(seat)
    }

    /// **Maps fresh blocks for `[start, end)` into `seat`, which stands at `start`**, and answers
    /// them in order, or the pool's code (`SeatAcquireRepr`'s) with the seat as it was when the
    /// pool cannot hold them.
    pub(crate) fn begin_seat_import(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        start: usize,
        end: usize,
    ) -> AppleResult<Result<Vec<u32>, u32>> {
        let block = CACHE_BLOCK_POSITIONS as usize;
        let dry = Ok(Err(SeatAcquireRepr::EXHAUSTED_BLOCKS));
        if self.pool.laned() && start != 0 {
            return Err(crate::refusal::AppleRefusal::NotComputed(
                crate::seats::RING_SEAT_ONE_ROW.to_owned(),
            ));
        }
        self.pool.recover(|| crate::seats::device_can_give(device));
        // the caches are cut for the image's blocks before the table hands them out (ADR-0069 A2-3)
        if crate::pool_view::back_for(self, device, &[(seat, start, end)]).is_err()
            || self.pool.admit_batch(&[(seat, end)]).is_err()
        {
            return dry;
        }
        // an empty seat of ring lanes claims its image lane by lane, each from the head a step at `end` reads
        if self.pool.laned() {
            return Ok(self
                .pool
                .claim_image(seat, end)
                .map_err(|_| SeatAcquireRepr::EXHAUSTED_BLOCKS));
        }
        if self.pool.map_through(seat, end).is_err() {
            self.pool.truncate(seat, start)?;
            return dry;
        }
        let blocks = self.pool.mapped_blocks(seat, end.div_ceil(block))?;
        Ok(Ok(blocks[start / block..].to_vec()))
    }

    /// Whether an import's `blocks` are still `seat`'s, mapped after its `start` positions and
    /// written by nothing: the seat still stands at `start` holding exactly them.
    pub(crate) fn seat_import_holds(
        &self,
        seat: usize,
        start: usize,
        end: usize,
        blocks: &[u32],
    ) -> AppleResult<bool> {
        let block = CACHE_BLOCK_POSITIONS as usize;
        if self.pool.laned() {
            return Ok(self.pool.held(seat) == start
                && self.pool.held_blocks(seat) == self.pool.image_block_count(end)
                && self.pool.image_blocks(seat, end)? == *blocks);
        }
        if self.pool.held(seat) != start || self.pool.held_blocks(seat) != end.div_ceil(block) {
            return Ok(false);
        }
        Ok(self.pool.mapped_blocks(seat, end.div_ceil(block))?[start / block..] == *blocks)
    }

    /// **The seat stands at `end`**, its blocks its own, when the import's blocks are still the
    /// seat's; `false` (nothing changed) otherwise. Its drafter context starts after the range.
    pub(crate) fn finish_seat_import(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        (start, end): (usize, usize),
        blocks: &[u32],
    ) -> AppleResult<bool> {
        if !self.seat_import_holds(seat, start, end, blocks)? {
            return Ok(false);
        }
        self.pool.set_held(seat, end);
        self.dflash_make_rings_for(device, &[seat]);
        self.dflash_start_at(seat, end);
        Ok(true)
    }

    /// **Gives back the blocks an import that will not complete mapped**, where they are still the
    /// seat's; the seat stands at `start` again.
    pub(crate) fn abandon_seat_import(
        &mut self,
        seat: usize,
        (start, end): (usize, usize),
        blocks: &[u32],
    ) -> AppleResult<()> {
        if self.seat_import_holds(seat, start, end, blocks)? {
            self.pool.truncate(seat, start)?;
        }
        Ok(())
    }
}
