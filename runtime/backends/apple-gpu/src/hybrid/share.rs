// =============================================================================
// File: share.rs
// Description: The hybrid Metal engine's share of ABI 26 group 28 and ABI 27 group 29 (ADR-0052,
//              ADR-0053): a prompt prefix of a recurrent seat is the shared key-value blocks of the
//              attention layers plus one snapshot page — every recurrent layer's state and window
//              at exactly the prefix's positions — copied out and back.
// Example: let page = engine.snapshot_state(0)?; engine.attach_state(1, &blocks, &page)?;
// =============================================================================

//! **Why a page and not a block.** A recurrent layer folds every position it takes into one state
//! and gives none back, so a seat attached to shared key-value blocks alone would stand at the hit
//! with the state of position zero. The page is the state and window the cold run held after the
//! pass that ended at the prefix; put back into another seat at that position, the seat continues
//! over the cold run's key-value bytes and from the cold run's state, which is the same arithmetic.
//! On unified memory both copies are memory writes: a page is `recurrent` buffers' bytes in layer
//! order, state then window.

use super::{AppleRefusal, AppleResult, DflashDrive, HybridEngine};
use crate::device::MetalDevice;

impl HybridEngine {
    /// **The bytes of one snapshot page**: every recurrent layer's state and window of one seat.
    pub(crate) fn snapshot_page_bytes(&self) -> usize {
        self.recurrent
            .iter()
            .map(|place| self.seat.get(*place).map_or(0, |buffer| buffer.byte_len()))
            .sum()
    }

    /// **Refuses a pass that would write below `seat`'s frozen blocks**, before anything moves: a
    /// shared block is read by other seats. A restart at zero over an attached prefix is the one
    /// way a recurrent seat gets there; the host cuts the seat to nothing first.
    pub(super) fn admit_unfrozen(&self, seat: usize, first: usize) -> AppleResult<()> {
        let frozen = self.pool.frozen_positions(seat);
        if first < frozen {
            return Err(AppleRefusal::NotComputed(format!(
                "a step from position {first} would write a shared prefix block (the first \
                 {frozen} positions of this seat are frozen)"
            )));
        }
        Ok(())
    }

    /// **The bytes a snapshot page is charged** under the pool's budget (`OneBudget(P)`, S5), the page
    /// in whole pages; `None` without a budget.
    pub(crate) fn snapshot_record_bytes(&self) -> Option<u64> {
        let page = self.pool.budget()?.granule();
        Some(crate::seats::paged(self.snapshot_page_bytes(), page))
    }

    /// **Charges a snapshot page of `bytes` as a record of the pool's budget**, its room made first.
    pub(crate) fn hold_snapshot_record(
        &mut self,
        device: &MetalDevice,
        bytes: u64,
    ) -> AppleResult<()> {
        self.room_for_record(device, bytes)?;
        self.pool.hold_record(bytes)
    }

    /// Gives a snapshot page's charge back to the pool's budget.
    pub(crate) fn release_snapshot_record(&mut self, bytes: u64) -> AppleResult<()> {
        self.pool.release_record(bytes)
    }

    /// **Copies `seat`'s recurrent state and windows into a page.** The passes are complete when
    /// they answer, so the buffers hold the state after the last pass.
    pub(crate) fn snapshot_state(&mut self, seat: usize) -> AppleResult<Vec<u8>> {
        self.bring(seat)?;
        let mut page = Vec::with_capacity(self.snapshot_page_bytes());
        for place in &self.recurrent {
            let buffer = self.seat.get(*place).ok_or(AppleRefusal::OutOfRange)?;
            page.extend_from_slice(buffer.as_bytes());
        }
        Ok(page)
    }

    /// **Maps `blocks` as the beginning of the empty `seat` and puts `page` into its recurrent
    /// buffers**, so the seat stands at the blocks' positions with its state folded there. Its
    /// DFlash context starts empty at that position (its window attends a bounded radius, so it
    /// drafts what a whole one does once the seat has run that many positions); the MTP head
    /// needs the hidden row of the position before and drafts again from the seat's next restart. A page of another size is refused before anything
    /// moves.
    pub(crate) fn attach_state(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        blocks: &[u32],
        page: &[u8],
    ) -> AppleResult<()> {
        // (ABI 80) a word that moves the seat gives up a prompt pass a cut left on it
        self.drop_cut_of(seat);
        if page.len() != self.snapshot_page_bytes() {
            return Err(AppleRefusal::NotComputed(
                "a snapshot page of another size than this model's recurrent state".to_owned(),
            ));
        }
        self.pool.admit(seat)?;
        if self.pending.get(seat).is_some_and(Option::is_some) {
            return Err(AppleRefusal::StillHeld(super::AppleHandleKind::Model));
        }
        self.own_state(device, seat)?;
        self.bring(seat)?;
        self.pool.adopt(seat, blocks)?;
        let mut at = 0;
        for place in &self.recurrent {
            let Some(buffer) = self.seat.get_mut(*place) else {
                continue;
            };
            let end = at + buffer.byte_len();
            buffer.as_bytes_mut().copy_from_slice(&page[at..end]);
            at = end;
        }
        self.mtp_start_at(seat, self.pool.held(seat));
        self.dflash_make_rings_for(device, &[seat]);
        self.dflash_start_at(seat, self.pool.held(seat));
        self.dspine_start_at(seat, self.pool.held(seat));
        Ok(())
    }

    /// Takes a prefix handle's reference on `seat`'s first `positions` positions.
    pub(crate) fn share(&mut self, seat: usize, positions: usize) -> AppleResult<Vec<u32>> {
        self.pool.share(seat, positions)
    }

    /// Gives a handle's references back; answers how many blocks reached the free list.
    pub(crate) fn unshare(&mut self, blocks: &[u32]) -> AppleResult<usize> {
        self.pool.unshare(blocks)
    }

    /// What a drop and a cut to nothing would free.
    pub(crate) fn prefix_holding(&self, blocks: &[u32], seat: usize) -> (usize, usize) {
        self.pool.prefix_holding(blocks, seat)
    }
}
