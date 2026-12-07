// =============================================================================
// File: park.rs
// Description: ABI group 16's parked-seat store on NVIDIA (ADR-0055): a request swapped out for want of pool blocks
//              has its seat copied to host memory (its key/value blocks and its snapshot page, recurrent state and
//              drafter context included) and brought back, bit for bit, into an empty seat.
// Example: let landed = served.park_prefix(slot, positions, handle)?; let back = served.unpark_prefix(slot, handle)?;
// =============================================================================

//! **A swap is a copy, not a re-computation.** `park_prefix` reads the blocks the seat holds through the positions
//! it stands at and its whole snapshot page into host memory under the host's handle; the host then releases the
//! seat. `unpark_prefix` maps fresh blocks inside the promise the host made first, writes the same bytes back and
//! sets the seat to stand where it stood, so its next step continues as an uninterrupted one would: every format is
//! copied verbatim (recurrent state as stored, `f32`, `f16` or `bf16`; keys and values as `f16`), nothing is rounded
//! or recomputed. A parked copy stays until `drop_parked_prefix` (the host gives it back once the seat is restored).
//!
//! **Where the copy does not land it is a miss, never a truncation**: no budget (`set_prefix_store_budget`), a store
//! without the room, a seat that is not where the host says it is, a handle held already. A restore into a seat that
//! holds anything is a refusal. A seat that cannot rewind (the recurrence folded every position) is parked only
//! while it stands exactly where asked; a seat that rewinds (the dense engine) is parked through the block grid the
//! host rounds to and comes back standing where it stood.

use std::collections::BTreeMap;

use crate::engine::CUDA_POOL_BLOCK_POSITIONS;
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::serving::transfer::{IMAGE_ROWS, import_missed, missed};
use crate::plugin::serving::{ServedModel, StepEngine};
use tenta_pool_runtime::transfer::StreamOf;

/// The positions in one pool block.
const BLOCK: usize = CUDA_POOL_BLOCK_POSITIONS as usize;

/// One parked seat.
struct ParkedSeat {
    /// The positions the seat stood at.
    positions: usize,
    /// The key/value image of the blocks holding them.
    kv: Vec<u8>,
    /// The seat's whole snapshot page.
    page: Vec<u8>,
}

impl ParkedSeat {
    fn bytes(&self) -> u64 {
        (self.kv.len() + self.page.len()) as u64
    }
}

/// **The parked seats of a model**, by the host's handle.
#[derive(Default)]
pub(crate) struct NvidiaParkedStore {
    seats: BTreeMap<u64, ParkedSeat>,
    bytes: u64,
}

impl NvidiaParkedStore {
    /// Host bytes the parked copies hold.
    pub(crate) const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Copies held.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.seats.len()
    }
}

impl<E: StepEngine> ServedModel<E> {
    /// Whether a seat of this engine can be rewound: it folds no recurrence (the dense engine).
    pub(super) fn seats_rewind(&self) -> bool {
        self.engine.snapshot_page_bytes() == 0
    }

    /// The most bytes one parked seat takes: every block an image of a whole window holds (a ring's from its head) and a
    /// snapshot page.
    pub(crate) fn widest_parked_bytes(&self) -> u64 {
        self.engine
            .kv_image_bytes(self.seats.widest_image_blocks())
            .saturating_add(super::page_bytes(&self.engine))
    }

    /// **`park_prefix`**: copies seat `slot`, standing at `positions` (a rewinding seat: at most `positions`, on
    /// the block grid; a seat of ring lanes: exactly at `positions`, anywhere, its rings from the heads that end begins
    /// them at) to host memory under `handle`. `true` when the copy landed, `false` for a miss with nothing moved.
    pub(crate) fn park_prefix(
        &mut self,
        slot: u32,
        positions: u64,
        handle: u64,
    ) -> NvidiaResult<bool> {
        let seat = self.seat_admitted(slot)?;
        self.not_pending(seat)?;
        // a seat holding image runs is not parked: its rotary positions and rows are not in the copy
        if self.seat_has_images(seat) || self.engine.region_pooled() {
            return Ok(false);
        }
        let Ok(positions) = usize::try_from(positions) else {
            return Ok(false);
        };
        let held = self.seats.held(seat);
        let blocks_held = self.seats.held_blocks(seat);
        let standing = if self.seats.lanes() > 1 {
            // a ring holds only the window its own end reads (ADR-0069 amendment of 2026-12-05, decision 9)
            held == positions
        } else if self.seats_rewind() {
            // parked through the grid, standing where it stood
            positions.is_multiple_of(BLOCK)
                && held <= positions
                && held.div_ceil(BLOCK) * BLOCK == positions
        } else {
            held == positions
        };
        if positions == 0 || held == 0 || !standing || blocks_held < held.div_ceil(BLOCK) {
            return Ok(false);
        }
        if self.parked.seats.contains_key(&handle) {
            return Ok(false);
        }
        // a seat of one lane is copied through the block it stands in, its first blocks; a seat of ring lanes every lane
        // from the head its end begins it at
        let blocks = if self.seats.lanes() > 1 {
            let Some(blocks) = self.seats.image_block_count(held) else {
                return Ok(false);
            };
            blocks
        } else {
            held.div_ceil(BLOCK)
        };
        let wanted = self
            .engine
            .kv_image_bytes(blocks)
            .saturating_add(super::page_bytes(&self.engine));
        if self.parked.bytes.saturating_add(wanted) > self.prefix_budget {
            return Ok(false);
        }
        let ids = self.seats.image_blocks(seat, held)?;
        // a block of the host key/value store is no block of the card's pool: a seat that streams is not parked (the 3090's
        // two-model cell without the page fix: a streamed seat's park read a store id out of the pool, and the driver's
        // refusal poisoned the backend)
        if let Some(base) = self.seats.store_base()
            && ids.iter().any(|block| *block >= base)
        {
            return Ok(false);
        }
        let mut kv = vec![
            0u8;
            usize::try_from(self.engine.kv_image_bytes(blocks))
                .map_err(|_| NvidiaRefusal::TooLarge)?
        ];
        self.engine
            .export_blocks(&ids, 0, &mut kv)
            .map_err(super::engine_failed("engine-park-blocks"))?;
        let page = super::take_page(&self.engine, seat)
            .map_err(super::engine_failed("engine-park-page"))?;
        let parked = ParkedSeat {
            positions: held,
            kv,
            page,
        };
        self.parked.bytes += parked.bytes();
        self.parked.seats.insert(handle, parked);
        Ok(true)
    }

    /// **`unpark_prefix`**: writes the copy under `handle` into the empty seat `slot`, which then stands where it
    /// stood. Answers those positions, or 0 for a handle this model does not hold or a pool without the blocks
    /// (nothing moved, the copy kept). A seat that holds positions is refused.
    pub(crate) fn unpark_prefix(&mut self, slot: u32, handle: u64) -> NvidiaResult<u64> {
        let seat = self.seat_admitted(slot)?;
        self.not_pending(seat)?;
        if self.seat_has_images(seat) || self.engine.region_pooled() {
            missed(IMAGE_ROWS);
            return Ok(0);
        }
        let Some(positions) = self
            .parked
            .seats
            .get(&handle)
            .map(|parked| parked.positions)
        else {
            missed("the handle is no parked copy of this model's");
            return Ok(0);
        };
        if self.seats.held(seat) != 0 || self.seats.held_blocks(seat) != 0 {
            return Err(NvidiaRefusal::InvalidCall(
                "a parked seat is restored into a seat that holds positions",
            ));
        }
        // no room is a miss, with nothing mapped; a compaction the room asked for that the card or its row table refused
        // is the device's, never a miss
        match self.image_room(seat, positions, true) {
            Ok(()) => {}
            Err(
                refusal @ (NvidiaRefusal::Driver { .. }
                | NvidiaRefusal::NotComputed(_)
                | NvidiaRefusal::SeatPoisoned),
            ) => return Err(refusal),
            Err(refusal) => {
                import_missed(&refusal);
                return Ok(0);
            }
        }
        let Some(parked) = self.parked.seats.remove(&handle) else {
            missed("the handle is no parked copy of this model's");
            // what the room mapped (an image's lead placed in store slots) is given back with the miss
            let _ = self.seats.truncate(seat, 0);
            return Ok(0);
        };
        let restored = self.restore_parked(seat, positions, &parked);
        // the copy stays parked until the host drops it
        self.parked.seats.insert(handle, parked);
        restored
    }

    /// **Writes `parked` into the empty `seat`, its room made** ([`Self::unpark_prefix`]): the seat claimed for the image
    /// of `[0, positions)` (`NvidiaSeatPool::claim_image`: a ring's lanes from the heads that end begins them at) and every
    /// lane's row written, its key/value part written through the card's banks into the blocks where they lie (store slots
    /// included, the image's lead on a card that spills), then its page; the seat stands at `positions`. A mapping the pool
    /// refuses is a miss, what the room mapped given back; a write that fails ends the stream and gives the seat back.
    fn restore_parked(
        &mut self,
        seat: usize,
        positions: usize,
        parked: &ParkedSeat,
    ) -> NvidiaResult<u64> {
        let (rows, blocks) = match self.seats.claim_image(seat, positions) {
            Ok(claimed) => claimed,
            Err(NvidiaRefusal::OutOfDeviceMemory) => {
                import_missed(&self.blocks_short(seat, positions));
                let _ = self.seats.truncate(seat, 0);
                return Ok(0);
            }
            Err(refusal) => {
                import_missed(&refusal);
                let _ = self.seats.truncate(seat, 0);
                return Ok(0);
            }
        };
        let ringed = self.seats.lanes() > 1;
        let written = super::write_lane_rows(&mut self.engine, &rows, ringed)
            .map_err(|(_, error)| error)
            .and_then(|()| {
                self.begin_kv_import(StreamOf::Seat, (&blocks, parked.kv.len()))
                    .and_then(|()| self.write_kv(StreamOf::Seat, &blocks, 0, &parked.kv))
                    .and_then(|()| self.finish_kv_import(StreamOf::Seat, &blocks))
                    .map_err(|error| crate::engine::EngineError(error.to_string()))
            });
        let in_flight = self.pool_in_flight();
        let written = written.and_then(|()| {
            // the page starts the seat's drafter context, which takes a ring: its room first, the row's blocks written
            // (over the model's fields, the parked copy borrowed)
            super::make_ring_room_in(&mut self.engine, &mut self.seats, in_flight, [seat])
                .map_err(|refusal| crate::engine::EngineError(refusal.to_string()))?;
            super::put_page(&mut self.engine, seat, &parked.page, positions)
        });
        if written.is_err() {
            // no copy of the stream writes the blocks once they are given back
            self.end_kv(StreamOf::Seat);
            let _ = self.seats.release(seat);
            self.engine.dflash_admitted(self.seats.admitted());
            self.engine.dflash_release(seat);
            return Err(NvidiaRefusal::Driver {
                call: "engine-unpark",
                code: -1,
            });
        }
        self.seats.set_held(seat, positions);
        Ok(positions as u64)
    }

    /// **`drop_parked_prefix`**: forgets the copy under `handle`; `true` when this model held it.
    pub(crate) fn drop_parked_prefix(&mut self, slot: u32, handle: u64) -> NvidiaResult<bool> {
        self.seat_admitted(slot)?;
        Ok(self.parked.seats.remove(&handle).is_some_and(|parked| {
            self.parked.bytes = self.parked.bytes.saturating_sub(parked.bytes());
            true
        }))
    }
}
