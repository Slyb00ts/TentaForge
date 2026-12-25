// =============================================================================
// File: speech.rs
// Description: ABI 31 group 32 on a served model (ADR-0060): one window of log-mel frames through the speech encoder
//              into a seat's cross region, the region a seat of the model needs, and its release.
// Example: let positions = served.encode_features(slot, bins, frames, &values)?; served.drop_cross(slot)?;
// =============================================================================

//! **The encoder keeps its product in the engine's seat.** `encode_features` needs a seat that holds no cross region and
//! no positions (the retryable `BUSY` otherwise) and a window of the shape the model declares; the decoder's steps
//! attend to the region. A model with no cross-attention answers the region as none and refuses the encoder `INVALID`.

use crate::plugin::error::{NvidiaHandleKind, NvidiaRefusal, NvidiaResult};
use crate::plugin::serving::{ServedModel, StepEngine, engine_failed, index, malformed};
use tenta_device::plugin::repr::{
    CROSS_REGION_FLAG_IMAGE_WINDOWS, CROSS_REGION_FLAG_MULTI_WINDOW, CrossRegionRepr,
};
use tenta_schedule::image_rows::past_the_pool;

/// Whether every value is one a half can hold: a thousand read at a time, because each segment of a picture asks.
fn a_half_holds(values: &[f32]) -> bool {
    let within = |own: &[f32]| own.iter().fold(true, |ok, v| ok & (v.abs() <= 65_504.0));
    values.chunks(1024).all(within)
}

/// **The name a tower's pass that stopped at a block's end answers** (ABI 91): the shared sentence
/// ([`tenta_device::plugin::repr::TOWER_PASS_CUT`]) behind the step refusal's prefix.
pub(crate) const TOWER_PASS_CUT: &str = tenta_device::plugin::repr::TOWER_PASS_CUT
    .split_at("a step is in flight: ".len())
    .1;

/// What a seat of a speech model holds for the encoder's product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NvidiaSpeechRegion {
    /// The feature bins and frames the encoder expects, and the cross positions it leaves.
    pub(crate) bins: u32,
    pub(crate) frames: u32,
    pub(crate) positions: u32,
    /// The bytes the region takes a seat.
    pub(crate) bytes: u64,
    /// `CrossRegionRepr::flags`: zero for cross keys and values, else the embedding-rows kind of ABI 37.
    pub(crate) flags: u32,
    /// The elements one embedding row holds; zero without the rows flag.
    pub(crate) row_width: u32,
    /// The rows of the one pool every seat of a picture tower draws from; zero where a seat has a region of its own.
    pub(crate) pool_rows: usize,
}

impl NvidiaSpeechRegion {
    /// The rows a request's pictures leave and the pool's, where the whole pool holds fewer ([`past_the_pool`]).
    pub(crate) const fn never_fit(&self, rows: usize) -> Option<(usize, usize)> {
        if self.pool_rows == 0 {
            None
        } else {
            past_the_pool(rows, self.pool_rows)
        }
    }
}

impl<E: StepEngine> ServedModel<E> {
    /// **`get_cross_region`**: the region a seat of this model needs, zeros for a model that needs none.
    pub(crate) fn cross_region(&self) -> CrossRegionRepr {
        match self.engine.speech_region() {
            Some(region) => CrossRegionRepr {
                struct_size: std::mem::size_of::<CrossRegionRepr>(),
                needs_cross: 1,
                bins: region.bins,
                frames: region.frames,
                cross_positions: region.positions,
                bytes: region.bytes,
                flags: region.flags,
                row_width: region.row_width,
            },
            None => CrossRegionRepr {
                struct_size: std::mem::size_of::<CrossRegionRepr>(),
                needs_cross: 0,
                bins: 0,
                frames: 0,
                cross_positions: 0,
                bytes: 0,
                flags: 0,
                row_width: 0,
            },
        }
    }

    /// **`encode_features`** of a mel window: the cross positions written. Everything is admitted before the encoder runs.
    pub(crate) fn encode_features(
        &mut self,
        slot: u32,
        bins: u32,
        frames: u32,
        values: &[f32],
    ) -> NvidiaResult<u64> {
        let seat = self.seat_admitted(slot)?;
        self.not_pending(seat)?;
        let Some(region) = self.engine.speech_region() else {
            return Err(NvidiaRefusal::NotComputed(
                "this model has no speech encoder".to_owned(),
            ));
        };
        if region.flags & CROSS_REGION_FLAG_IMAGE_WINDOWS != 0 {
            return Err(malformed("a mel window for an encoder of image windows"));
        }
        // positions: blocks left mapped by a refused step are not positions, and a decode refused for want of a region is
        // how a host finds it has none
        if self.seats.held(seat) != 0 || self.engine.has_cross(seat) {
            return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Model));
        }
        if bins != region.bins
            || frames != region.frames
            || values.len() != bins as usize * frames as usize
        {
            return Err(malformed(
                "a feature window of another shape than the model's",
            ));
        }
        let written = self
            .engine
            .encode_features(seat, bins as usize, frames as usize, values)
            .map_err(engine_failed("engine-encode-features"))?;
        u64::try_from(written).map_err(|_| NvidiaRefusal::TooLarge)
    }

    /// **Gives back the blocks an image window mapped for `seat` and did not keep** (a refused table row or encode): a seat
    /// that held no rows is released whole, as if the window never came; one appending to its rows is cut back to the
    /// `held_rows` it stood at, so a refused window leaves nothing held.
    fn give_back_image_blocks(&mut self, seat: usize, held_rows: usize) {
        if held_rows == 0 {
            let _ = self.seats.release(seat);
            self.engine.dflash_admitted(self.seats.admitted());
            let _ = self.engine.drop_cross(seat);
        } else {
            let _ = self.seats.cut_to(seat, held_rows);
        }
    }

    /// **`encode_features`** of an image window (ABI 37, ADR-0065): the rows appended to the seat's region. The window
    /// is `frames` patches of `bins` values on a `grid_width x grid_height` grid; a region of several windows takes
    /// another while the seat holds no positions, any other region only an empty seat. **A window that stopped at a
    /// block's end within `budget`** answers the tower's own step in flight: its rows' blocks stay mapped, the seat holds
    /// what it held, and the same window goes on.
    pub(crate) fn encode_image(
        &mut self,
        slot: u32,
        (bins, frames): (u32, u32),
        (grid_width, grid_height): (u32, u32),
        (values, budget): (&[f32], Option<std::time::Duration>),
    ) -> NvidiaResult<u64> {
        let seat = self.seat_admitted(slot)?;
        self.not_pending(seat)?;
        let Some(region) = self.engine.speech_region() else {
            return Err(NvidiaRefusal::NotComputed(
                "this model has no image encoder".to_owned(),
            ));
        };
        if region.flags & CROSS_REGION_FLAG_IMAGE_WINDOWS == 0 {
            return Err(malformed("an image window for an encoder of mel windows"));
        }
        if self.tower_seat_consumed(seat) {
            return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Model));
        }
        let appends = region.flags & CROSS_REGION_FLAG_MULTI_WINDOW != 0;
        let pooled = self.engine.region_pooled();
        if (!pooled && self.seats.held(seat) != 0) || (!appends && self.engine.has_cross(seat)) {
            return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Model));
        }
        if bins != region.bins
            || frames == 0
            || frames > region.frames
            || u64::from(grid_width) * u64::from(grid_height) != u64::from(frames)
            || values.len() != bins as usize * frames as usize
        {
            return Err(malformed(
                "an image window of another shape than the model's",
            ));
        }
        // merged groups of 2 x 2 patches, values a half can hold, rows that fit what the seat's region has left: a
        // refusal of the engine's own would cross as a lost device
        let rows = self
            .engine
            .window_rows([grid_width as usize, grid_height as usize]);
        let held_rows = self.engine.region_rows(seat);
        if grid_width % 2 != 0
            || grid_height % 2 != 0
            || !a_half_holds(values)
            || held_rows + rows > self.engine.region_most_rows()
        {
            return Err(malformed(
                "an image window with an odd grid, a value outside half precision, or past the region's rows",
            ));
        }
        let reach = held_rows + rows;
        if pooled {
            // the rows' blocks come from the workspace's pool, mapped now: nothing is allocated while the window runs
            let blocks_needed = reach.div_ceil(crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize);
            if blocks_needed > self.seats.pool_blocks()
                || blocks_needed > self.seats.window_blocks()
            {
                return Err(malformed(
                    "tower-region-too-large: the rows need more blocks than the region pool holds or a seat may hold",
                ));
            }
            let blocks = reach.div_ceil(crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize);
            let needed = blocks.saturating_sub(self.seats.held_blocks(seat));
            if needed > self.seats.free_blocks() {
                return Err(NvidiaRefusal::TowerRegionExhausted {
                    wanted: needed,
                    free: self.seats.free_blocks(),
                });
            }
            let row = self.seats.map_and_row(seat, reach).map_err(|refusal| {
                // a pool the seats' promises hold dry is the same answer as one with too few free blocks
                if refusal == NvidiaRefusal::OutOfDeviceMemory {
                    NvidiaRefusal::TowerRegionExhausted {
                        wanted: needed,
                        free: self.seats.free_blocks(),
                    }
                } else {
                    refusal
                }
            })?;
            if let Err(error) = self.engine.set_table_row(seat, &row) {
                self.give_back_image_blocks(seat, held_rows);
                return Err(engine_failed("engine-set-table-row")(error));
            }
        }
        let grid = [grid_width as usize, grid_height as usize];
        let written = match self.engine.encode_image(seat, grid, values, budget) {
            Ok(Some(written)) => written,
            Ok(None) => return Err(NvidiaRefusal::StepInFlight(TOWER_PASS_CUT)),
            Err(error) => {
                if pooled {
                    self.give_back_image_blocks(seat, held_rows);
                }
                return Err(engine_failed("engine-encode-features")(error));
            }
        };
        if pooled {
            self.seats.set_held(seat, reach);
        }
        u64::try_from(written).map_err(|_| NvidiaRefusal::TooLarge)
    }

    /// **`drop_cross`**: releases the seat's cross region and the positions its decoder holds.
    pub(crate) fn drop_cross(&mut self, slot: u32) -> NvidiaResult<()> {
        let seat = index(slot)?;
        self.seats.admit(seat)?;
        self.not_pending(seat)?;
        self.seats.release(seat)?;
        self.engine.dflash_admitted(self.seats.admitted());
        // the rows a paired text seat consumed are gone with the region: the host reuses an imaged text seat only at its next
        // prompt, and encodes that request's windows (after this word) before the seat is reset
        self.forget_tower_consumed(seat);
        self.engine
            .drop_cross(seat)
            .map_err(engine_failed("engine-drop-cross"))
    }
}
