// =============================================================================
// File: row_staging.rs
// Description: Two pinned staging regions a step's row uploads go through, so the uploads are stream-ordered copies
//              that return at once while the step before still runs; a region is not written again while a copy it
//              feeds is queued.
// Example: staging.begin(&stream)?; staging.put(&buffer, &bytes, &stream)?; staging.seal(&stream)?;
// =============================================================================

//! **The uploads of a step's rows, stream-ordered.** A synchronous `cuMemcpyHtoD` runs on the legacy stream, which a
//! blocking stream waits for, so called while a step runs it blocks the host until that step ends. Here every upload
//! is copied into a page-locked region and queued as `cuMemcpyHtoDAsync` on the engine's stream: it runs after the
//! work already queued there and before the launches queued after it, exactly the order the synchronous copy gave.
//!
//! There are two regions, used by alternate uploads (an *epoch* is the uploads of one step). An epoch ends with a
//! fence event recorded behind its copies; the epoch two later waits for that fence before it writes the region, so a
//! copy still queued never reads bytes that are being replaced. An upload that does not fit the region is made
//! synchronously, as before.

use std::sync::Arc;

use crate::driver::{Card, DeviceView, DriverError, Event, PinnedBuffer, Stream};

/// Bytes a staged upload is aligned to inside a region.
const ALIGN: usize = 16;

/// Two pinned regions, each with the event that ends its last use.
pub(crate) struct RowStaging {
    regions: [PinnedBuffer; 2],
    fences: [Event; 2],
    epoch: usize,
    used: usize,
    queued: bool,
}

impl RowStaging {
    /// Two regions of `region_bytes` each.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn new(card: &Arc<Card>, region_bytes: usize) -> Result<Self, DriverError> {
        Ok(Self {
            regions: [
                card.alloc_pinned(region_bytes)?,
                card.alloc_pinned(region_bytes)?,
            ],
            fences: [card.create_event()?, card.create_event()?],
            epoch: 0,
            used: 0,
            queued: false,
        })
    }

    /// Starts the uploads of the next step in the other region, waiting for the copies the region fed two steps ago.
    /// Copies of the step before that were never sealed (an upload refused half way) are fenced first.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn begin(&mut self, stream: &Stream) -> Result<(), DriverError> {
        self.seal(stream)?;
        self.epoch = self.epoch.wrapping_add(1);
        self.used = 0;
        self.fences[self.epoch & 1].synchronize()
    }

    /// Uploads `bytes` into `view` (of their length) behind what is queued on `stream`: through the current region
    /// where they fit, else synchronously.
    ///
    /// # Errors
    /// A driver refusal, or `bytes` of another length than the view.
    pub(crate) fn put(
        &mut self,
        view: &DeviceView<'_>,
        bytes: &[u8],
        stream: &Stream,
    ) -> Result<(), DriverError> {
        let at = self.used.next_multiple_of(ALIGN);
        let region = &mut self.regions[self.epoch & 1];
        if at
            .checked_add(bytes.len())
            .is_none_or(|end| end > region.len())
        {
            return view.write(bytes);
        }
        region.copy_in(at, bytes)?;
        self.queued = true;
        view.write_async(region, at, stream)?;
        self.used = at + bytes.len();
        Ok(())
    }

    /// Ends the uploads made so far: records the fence behind their copies on `stream`.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn seal(&mut self, stream: &Stream) -> Result<(), DriverError> {
        if self.queued {
            self.queued = false;
            self.fences[self.epoch & 1].record(Some(stream))?;
        }
        Ok(())
    }
}

/// **The bytes of one pinned region**: room for the row arrays of a decode step of the most rows one call carries
/// (tokens, positions, lengths, slots, and a block-table row each) and the same again for its padding rows, at
/// most [`REGION_CAP`]; a larger upload goes synchronously.
pub(crate) fn region_bytes(max_rows: usize, max_blocks: usize) -> usize {
    let rows = max_rows.min(crate::engine::PASS_LOGIT_ROWS);
    let per_row = 16 + 4 * max_blocks;
    rows.saturating_mul(2)
        .saturating_mul(per_row)
        .saturating_add(ALIGN * 16)
        .min(REGION_CAP)
}

/// The most bytes one pinned region holds.
const REGION_CAP: usize = 16 << 20;

#[cfg(test)]
mod tests {
    use super::*;

    /// **Uploads through the regions land in order, a region is reused only after its fence, and an upload past the
    /// region is made synchronously**: 64 epochs of two arrays each write different bytes; at every seventh the
    /// device holds that epoch's bytes.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES"]
    fn staged_uploads_land_in_order_and_a_region_is_not_rewritten_in_flight() {
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let stream = card
            .create_stream(crate::driver::StreamKind::blocking())
            .expect("a stream");
        let mut staging = RowStaging::new(&card, 256).expect("staging");
        let small = card.alloc(64).expect("a buffer");
        let big = card.alloc(512).expect("a buffer");
        for epoch in 0..64_u8 {
            staging.begin(&stream).expect("a region");
            let a = vec![epoch; 64];
            let b = vec![epoch.wrapping_add(100); 512];
            staging
                .put(&small.view(0, 64).expect("a view"), &a, &stream)
                .expect("a staged upload");
            staging
                .put(&big.view(0, 512).expect("a view"), &b, &stream)
                .expect("a synchronous upload");
            staging.seal(&stream).expect("a fence");
            if epoch % 7 == 0 {
                stream.synchronize().expect("the stream");
                let mut back = vec![0_u8; 64];
                small.read(&mut back).expect("a read");
                assert_eq!(back, a, "epoch {epoch}");
                let mut back = vec![0_u8; 512];
                big.read(&mut back).expect("a read");
                assert_eq!(back, b, "epoch {epoch}");
            }
        }
    }
}
