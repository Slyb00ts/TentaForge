// =============================================================================
// File: transfer.rs
// Description: The dense Metal engine's side of ABI 28 group 30 (ADR-0054): a published prefix's
//              key and value blocks read out of the paged caches into a byte image, and an image
//              written into fresh blocks of an empty seat.
// Example: let kv = engine.export_kv(&blocks)?; engine.import_kv(&device, seat, positions, &kv)?;
// =============================================================================

//! **The caches are shared-storage buffers**, so both copies are memory copies: no blit, no
//! second staging. A handle's blocks are frozen and never written, so an export reads bytes that
//! cannot change under it; an import maps the seat's own blocks inside its promise, grows the
//! buffers when a block past them was handed out, and writes every layer's keys and values. The
//! seat then stands at the image's positions as after an attach, but its blocks are its own: not
//! frozen, written by its next pass.

use super::{CACHE_BLOCK_POSITIONS, DenseEngine};
use crate::device::MetalDevice;
use crate::hybrid::DflashDrive;
use crate::refusal::{AppleHandleKind, AppleRefusal, AppleResult};
use crate::transfer_image::{ImageBytes, TransferShape};

impl DenseEngine {
    /// What one block of one pool row's keys (or values) is, and how many rows there are (a layer each of the
    /// Llama-family program, a `KvRows` row each of Gemma 4's).
    pub(crate) fn transfer_shape(&self) -> AppleResult<TransferShape> {
        let paging = self.pool.paging();
        Ok(TransferShape {
            layers: u32::try_from(self.pool_rows()).map_err(|_| AppleRefusal::OutOfRange)?,
            key_block: u32::try_from(paging.key_block_bytes())
                .map_err(|_| AppleRefusal::OutOfRange)?,
            value_block: u32::try_from(paging.value_block_bytes())
                .map_err(|_| AppleRefusal::OutOfRange)?,
        })
    }

    /// **The lanes an image of `positions` names** (ADR-0013 amendment of 2026-12-05, ring images): each lane's window,
    /// first row, rows and the block its part begins at; none on a pool of one lane, whose header is what it was.
    pub(crate) fn image_lanes(
        &self,
        positions: usize,
    ) -> AppleResult<Vec<tenta_pool_runtime::transfer::LaneLayout>> {
        let super::EngineProgram::Gemma4(program) = &self.program else {
            return Ok(Vec::new());
        };
        if !self.pool.laned() {
            return Ok(Vec::new());
        }
        let heads = self.pool.shared().lanes.image_heads(positions);
        let lanes = tenta_pool_runtime::image_lanes_of(program.lanes())
            .map_err(|error| AppleRefusal::NotComputed(error.to_string()))?;
        lanes
            .into_iter()
            .zip(heads)
            .map(|((window, first_row, rows), head)| {
                Ok(tenta_pool_runtime::transfer::LaneLayout {
                    window,
                    first_row,
                    rows,
                    head: u32::try_from(head).map_err(|_| AppleRefusal::OutOfRange)?,
                })
            })
            .collect()
    }

    /// **The blocks an image of `positions` holds** (`SeatPool::image_block_count`).
    pub(crate) fn image_block_count(&self, positions: usize) -> usize {
        self.pool.image_block_count(positions)
    }

    /// **Appends every layer's keys then values of `blocks`** to `image`, in order.
    pub(crate) fn export_kv(&self, blocks: &[u32], image: &mut ImageBytes) -> AppleResult<()> {
        let buffers: Vec<_> = self.layer_caches().collect();
        crate::seats::read_blocks(
            &buffers,
            blocks,
            self.transfer_shape()?.plane_bytes(),
            image,
        )
    }

    /// **Reads the window at `offset` of the key/value part of an image of `blocks`** (every layer's keys then values,
    /// in order) straight from the caches: a prefix image's window, nothing staged.
    pub(crate) fn read_prefix_kv(
        &self,
        blocks: &[u32],
        offset: usize,
        destination: &mut [u8],
    ) -> AppleResult<()> {
        let caches: Vec<_> = self.layer_caches().collect();
        let planes = self.transfer_shape()?.plane_bytes();
        crate::seats::read_body(&caches, blocks, planes, &[], offset, destination)
    }

    /// **A copy of `seat`'s first `positions` positions** (ADR-0055: a swap-out): every layer's
    /// keys then values of the blocks that hold them. `None` for a count that is not whole blocks
    /// or is past what the seat holds, and where the host's memory refuses the copy.
    pub(crate) fn park_kv(&self, seat: usize, positions: usize) -> AppleResult<Option<ImageBytes>> {
        self.pool.admit(seat)?;
        let block = CACHE_BLOCK_POSITIONS as usize;
        let blocks = if self.pool.laned() {
            // **a seat of ring lanes is parked at its own end** (ADR-0069 amendment of 2026-12-06): every lane's blocks
            // from the head a step there reads, the end anywhere in its block
            if positions == 0 || positions != self.pool.held(seat) {
                return Ok(None);
            }
            self.pool.image_blocks(seat, positions)?
        } else {
            if positions == 0
                || !positions.is_multiple_of(block)
                || positions / block > self.pool.held_blocks(seat)
            {
                return Ok(None);
            }
            self.pool.mapped_blocks(seat, positions / block)?
        };
        let shape = self.transfer_shape()?;
        let Some(total) = shape
            .block_pair_bytes()
            .and_then(|pair| pair.checked_mul(blocks.len() as u64))
            .and_then(|total| usize::try_from(total).ok())
        else {
            return Ok(None);
        };
        let Some(mut image) = ImageBytes::with_capacity(total) else {
            return Ok(None);
        };
        self.export_kv(&blocks, &mut image)?;
        Ok(Some(image))
    }

    /// **Maps `positions` positions of fresh blocks into the empty `seat` and writes `kv` there.**
    /// Refused, with the seat given back to nothing, when the pool cannot hold them.
    pub(crate) fn import_kv(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        positions: usize,
        kv: &[u8],
    ) -> AppleResult<()> {
        self.pool.admit(seat)?;
        if self.pool.held_blocks(seat) != 0 {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        let count = positions / CACHE_BLOCK_POSITIONS as usize;
        let block_bytes = self.transfer_shape()?.plane_bytes();
        self.pool.recover(|| crate::seats::device_can_give(device));
        // the caches are cut for the image's blocks before the table hands them out (ADR-0069 A2-3)
        // the seat holds no block: the image is written from position 0
        crate::pool_view::back_for(self, device, &[(seat, 0, positions)])?;
        // a seat of ring lanes takes its image lane by lane, each lane from the head a step at `positions` reads
        // (`SeatPool::claim_image`); a seat of one lane is mapped through the image's blocks
        let claimed = if self.pool.laned() {
            Some(self.pool.claim_image(seat, positions)?)
        } else {
            self.pool.map_through(seat, positions)?;
            None
        };
        let written = (|| {
            let blocks = match claimed {
                Some(blocks) => blocks,
                None => self.pool.mapped_blocks(seat, count)?,
            };
            let mut buffers: Vec<_> = self.layer_caches_mut().collect();
            crate::seats::write_blocks(&mut buffers, &blocks, block_bytes, kv)
        })();
        if let Err(error) = written {
            self.pool.truncate(seat, 0)?;
            return Err(error);
        }
        self.pool.set_held(seat, positions);
        // The drafter never saw the imported positions: its context starts after them.
        self.dflash_make_rings_for(device, &[seat]);
        self.dflash_start_at(seat, positions);
        Ok(())
    }
}
