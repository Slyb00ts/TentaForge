// =============================================================================
// File: transfer.rs
// Description: The hybrid Metal engine's side of ABI 28 group 30 (ADR-0054): a published prefix's
//              attention key and value blocks read out of the paged caches into a byte image, and
//              an image — blocks and snapshot page — written into fresh blocks and the recurrent
//              buffers of an empty seat.
// Example: let kv = engine.export_kv(&blocks)?; engine.import_state(&device, 1, 256, &kv, &page)?;
// =============================================================================

//! **The same two copies as the dense engine's, plus the page.** The attention layers' caches are
//! shared-storage buffers over the pool; a recurrent layer's state and window are the seat's own
//! buffers, which the snapshot page already carries ([`super::share`]). An import maps fresh
//! blocks, writes the keys and values, then puts the page where an attach does, so the seat
//! stands at the image's positions with the cold run's state, its blocks its own.

use super::{AppleRefusal, AppleResult, DflashDrive, HybridEngine, Seat};
use crate::device::{MetalBuffer, MetalDevice};
use crate::transfer_image::{ImageBytes, TransferShape};

impl HybridEngine {
    /// **The places of the attention layers' key and value caches in [`Self::seat`]**, in layer
    /// order, keys then values; they must be strictly ascending for the mutable borrow below.
    pub(super) fn attention_places(&self) -> AppleResult<Vec<usize>> {
        let places: Vec<usize> = self
            .seats
            .iter()
            .filter_map(|kind| match kind {
                Seat::Attention { keys, values } => Some([*keys, *values]),
                Seat::Recurrence { .. } => None,
            })
            .flatten()
            .collect();
        if places.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(AppleRefusal::NotComputed(
                "the attention caches are not in layer order".to_owned(),
            ));
        }
        Ok(places)
    }

    /// What one block of one attention layer's keys (or values) is, and how many such layers.
    pub(crate) fn transfer_shape(&self) -> AppleResult<TransferShape> {
        if self.runs_stream_program() {
            return Err(AppleRefusal::NotComputed(
                super::stream::STREAM_IMAGES_NOT_CARRIED.to_owned(),
            ));
        }
        let paging = self.pool.paging();
        Ok(TransferShape {
            layers: u32::try_from(self.attention_places()?.len() / 2)
                .map_err(|_| AppleRefusal::OutOfRange)?,
            key_block: u32::try_from(paging.key_block_bytes())
                .map_err(|_| AppleRefusal::OutOfRange)?,
            value_block: u32::try_from(paging.value_block_bytes())
                .map_err(|_| AppleRefusal::OutOfRange)?,
        })
    }

    /// **Appends every attention layer's keys then values of `blocks`** to `image`, in order.
    pub(crate) fn export_kv(&self, blocks: &[u32], image: &mut ImageBytes) -> AppleResult<()> {
        let buffers = self
            .attention_places()?
            .into_iter()
            .map(|place| self.seat.get(place).ok_or(AppleRefusal::OutOfRange))
            .collect::<AppleResult<Vec<&MetalBuffer>>>()?;
        crate::seats::read_blocks(
            &buffers,
            blocks,
            self.transfer_shape()?.plane_bytes(),
            image,
        )
    }

    /// **Reads the window at `offset` of the key/value part of an image of `blocks`** (every attention layer's keys then
    /// values, in order) straight from the caches: a prefix image's window, nothing staged.
    pub(crate) fn read_prefix_kv(
        &self,
        blocks: &[u32],
        offset: usize,
        destination: &mut [u8],
    ) -> AppleResult<()> {
        let caches = self
            .attention_places()?
            .into_iter()
            .map(|place| self.seat.get(place).ok_or(AppleRefusal::OutOfRange))
            .collect::<AppleResult<Vec<&MetalBuffer>>>()?;
        let planes = self.transfer_shape()?.plane_bytes();
        crate::seats::read_body(&caches, blocks, planes, &[], offset, destination)
    }

    /// **A copy of the whole of `seat`** (ADR-0055: a swap-out): the keys and values of every block
    /// it holds and the snapshot page of its recurrent state, taken only while the seat stands
    /// exactly at `positions` with no verify waiting. `None` otherwise, and where the host's
    /// memory refuses the copy.
    pub(crate) fn park_state(
        &mut self,
        seat: usize,
        positions: usize,
    ) -> AppleResult<Option<(ImageBytes, ImageBytes)>> {
        // (ABI 80) a word that moves the seat gives up a prompt pass a cut left on it
        self.drop_cut_of(seat);
        self.pool.admit(seat)?;
        // a Stream program's seat gives no image (`stream::STREAM_IMAGES_NOT_CARRIED`): a park is a miss
        if self.runs_stream_program() {
            crate::reason::note(
                tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
                super::stream::STREAM_IMAGES_NOT_CARRIED,
            );
            return Ok(None);
        }
        if positions == 0
            || self.pool.held(seat) != positions
            || self.pending.get(seat).is_some_and(Option::is_some)
        {
            return Ok(None);
        }
        let count = positions.div_ceil(crate::engine::CACHE_BLOCK_POSITIONS as usize);
        let blocks = self.pool.mapped_blocks(seat, count)?;
        let shape = self.transfer_shape()?;
        let Some(total) = shape
            .block_pair_bytes()
            .and_then(|pair| pair.checked_mul(blocks.len() as u64))
            .and_then(|total| usize::try_from(total).ok())
        else {
            return Ok(None);
        };
        let Some(mut kv) = ImageBytes::with_capacity(total) else {
            return Ok(None);
        };
        self.export_kv(&blocks, &mut kv)?;
        let page = ImageBytes::from_vec(self.snapshot_state(seat)?);
        Ok(Some((kv, page)))
    }

    /// **Maps `positions` positions of fresh blocks into the empty `seat`, writes `kv` there and
    /// puts `page` into its recurrent buffers.** Its drafters start as an attached seat's do. A
    /// page of another size is refused before anything moves; a pool that cannot hold the blocks
    /// is refused with the seat given back to nothing.
    pub(crate) fn import_state(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        positions: usize,
        kv: &[u8],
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
        if self.pool.held_blocks(seat) != 0 || self.pending.get(seat).is_some_and(Option::is_some) {
            return Err(AppleRefusal::StillHeld(super::AppleHandleKind::Model));
        }
        let block_bytes = self.transfer_shape()?.plane_bytes();
        let count = positions.div_ceil(crate::engine::CACHE_BLOCK_POSITIONS as usize);
        self.own_state(device, seat)?;
        self.bring(seat)?;
        // the empty seat is written from position 0
        self.map_seat(device, seat, 0, positions)?;
        let written = (|| {
            let blocks = self.pool.mapped_blocks(seat, count)?;
            let wanted = self.attention_places()?;
            let mut buffers: Vec<&mut MetalBuffer> = self
                .seat
                .iter_mut()
                .enumerate()
                .filter(|(place, _)| wanted.binary_search(place).is_ok())
                .map(|(_, buffer)| buffer)
                .collect();
            crate::seats::write_blocks(&mut buffers, &blocks, block_bytes, kv)
        })();
        if let Err(error) = written {
            self.pool.truncate(seat, 0)?;
            return Err(error);
        }
        self.pool.set_held(seat, positions);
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
}
