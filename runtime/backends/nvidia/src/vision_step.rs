// =============================================================================
// File: vision_step.rs
// Description: The serving step logic's engine calls (`plugin::StepEngine`) on the vision tower
//              (`vision_region::NvidiaVisionEngine`): it has no decoder, no key/value pool, no snapshot page and no drafter, so a
//              step, a logits read, an export and a verification are refused by name; the image words are `encode_image`
//              (rows appended to a seat's region), `get_cross_region`'s description of the region and `drop_cross`.
// Example: let served = ServedModel::new(NvidiaResidentEngine::Vision(Box::new(engine)), &shape, &limits)?;
// =============================================================================

use crate::engine::{EngineError, SpeculativeRun, StepRow};
use crate::plugin::{NvidiaSpeechRegion, StepEngine};
use crate::vision_region::{NvidiaVisionEngine, NvidiaVisionError, REGION_BLOCK_ROWS};
use tenta_device::plugin::repr::{
    CROSS_REGION_FLAG_EMBEDDING_ROWS, CROSS_REGION_FLAG_IMAGE_WINDOWS,
    CROSS_REGION_FLAG_MULTI_WINDOW, FEATURE_WINDOW_IMAGE_MAX_FRAMES,
};
use tenta_execution_artifact::DFlashShape;

/// The refusal of a word the tower has no part for.
fn vision_refuses(what: &str) -> EngineError {
    EngineError(format!("{what} is not built for the vision tower"))
}

fn refusal(error: NvidiaVisionError) -> EngineError {
    EngineError(error.to_string())
}

impl StepEngine for NvidiaVisionEngine {
    /// The pool blocks a seat's rows lie in, set before a window is encoded.
    fn set_table_row(&mut self, slot: usize, row: &[u32]) -> Result<(), EngineError> {
        self.set_table(slot, row).map_err(refusal)
    }

    fn region_pooled(&self) -> bool {
        true
    }

    fn pool_block_bytes(&self) -> Option<u64> {
        Some(self.frame().region_block_bytes())
    }

    /// A cut to nothing is `ServedModel::truncate_seat`'s, which gives the seat's blocks back and drops its windows.
    fn reset_slot(&self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.seats() {
            return Err(EngineError(format!("seat {slot} is outside the engine's")));
        }
        Ok(())
    }

    fn release_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.drop_region(slot).map_err(refusal)
    }

    fn step(&mut self, _rows: &[StepRow], _per_seat: usize) -> Result<(), EngineError> {
        Err(vision_refuses("a decode or prefill step"))
    }

    fn logits(&self, _row: usize) -> Result<Vec<f32>, EngineError> {
        Err(vision_refuses("a logits row"))
    }

    fn snapshot_page_bytes(&self) -> u64 {
        0
    }

    fn snapshot_slot(&self, _slot: usize) -> Result<Vec<u8>, EngineError> {
        Ok(Vec::new())
    }

    fn snapshot_slot_window(
        &self,
        _slot: usize,
        offset: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError> {
        crate::plugin::empty_page_window(offset, window)
    }

    fn restore_slot(&self, _slot: usize, page: &[u8]) -> Result<(), EngineError> {
        if page.is_empty() {
            Ok(())
        } else {
            Err(EngineError("a snapshot page of another size".into()))
        }
    }

    /// None: a tower answers `defers_steps` false, so every step and encode runs at its enqueue and none stays on the card.
    fn card_steps(&self) -> Option<&crate::driver::CardSteps> {
        None
    }

    fn speech_region(&self) -> Option<NvidiaSpeechRegion> {
        let frame = self.frame();
        Some(NvidiaSpeechRegion {
            bins: u32::try_from(frame.patch_values).ok()?,
            frames: u32::try_from(self.max_patches())
                .ok()?
                .min(FEATURE_WINDOW_IMAGE_MAX_FRAMES),
            positions: u32::try_from(frame.most_rows).ok()?,
            bytes: frame.region_bytes(),
            flags: CROSS_REGION_FLAG_EMBEDDING_ROWS
                | CROSS_REGION_FLAG_MULTI_WINDOW
                | CROSS_REGION_FLAG_IMAGE_WINDOWS,
            row_width: u32::try_from(frame.projection).ok()?,
            pool_rows: self.pool_blocks() * REGION_BLOCK_ROWS,
        })
    }

    fn encode_image(
        &mut self,
        slot: usize,
        grid: [usize; 2],
        values: &[f32],
        budget: Option<std::time::Duration>,
    ) -> Result<Option<usize>, EngineError> {
        self.encode_window(slot, grid, values, budget)
            .map_err(refusal)
    }

    fn region_windows(&self, slot: usize) -> Vec<(u32, u32)> {
        let breaks = self.frame().breaks;
        let lines = |&(across, down): &(u32, u32)| {
            if breaks {
                (across * down + down.saturating_sub(1), 1)
            } else {
                (across, down)
            }
        };
        self.window_grids(slot).iter().map(lines).collect()
    }

    fn region_places(
        &self,
        slot: usize,
        first: usize,
        count: usize,
    ) -> Result<Vec<u64>, EngineError> {
        self.row_places(slot, first, count).map_err(refusal)
    }

    fn region_memory(&self) -> Option<std::sync::Arc<crate::driver::DeviceBuffer>> {
        Some(self.region())
    }

    fn region_read(
        &self,
        slot: usize,
        first: usize,
        count: usize,
    ) -> Result<Vec<u16>, EngineError> {
        self.read_rows_range(slot, first, count).map_err(refusal)
    }

    fn window_rows(&self, grid: [usize; 2]) -> usize {
        self.frame().rows_of(grid)
    }

    fn region_most_rows(&self) -> usize {
        self.frame().seat_rows
    }

    fn region_rows(&self, slot: usize) -> usize {
        self.rows(slot)
    }

    fn has_cross(&self, slot: usize) -> bool {
        self.rows(slot) > 0
    }

    fn drop_cross(&mut self, slot: usize) -> Result<(), EngineError> {
        self.drop_region(slot).map_err(refusal)
    }

    fn kv_image_bytes(&self, _blocks: usize) -> u64 {
        0
    }

    fn export_blocks(
        &self,
        _blocks: &[u32],
        _start: usize,
        _window: &mut [u8],
    ) -> Result<(), EngineError> {
        Err(vision_refuses("a key/value export"))
    }

    fn spill_blocks(&mut self, _moves: &[(u32, u32)]) -> Result<(), EngineError> {
        Err(vision_refuses("a key/value spill"))
    }

    fn enable_verify(&mut self, _lanes: usize) -> Result<(), EngineError> {
        Err(vision_refuses("verification"))
    }

    fn verify_step(&mut self, _runs: &[SpeculativeRun]) -> Result<(), EngineError> {
        Err(vision_refuses("verification"))
    }

    fn commit_verified(&mut self, _commits: &[(u32, usize)]) -> Result<(), EngineError> {
        Err(vision_refuses("verification"))
    }

    fn cancel_verify(&mut self, _slot: u32) {}

    fn attach_dflash(
        &mut self,
        _shape: &DFlashShape,
        _projections: tenta_execution_artifact::DFlashEncoding,
        _image: &[u8],
    ) -> Result<(), EngineError> {
        Err(vision_refuses("the DFlash drafter"))
    }

    fn detach_dflash(&mut self) {}

    fn dflash_can_draft(&self, _slot: usize, _positions: usize) -> bool {
        false
    }

    fn dflash_block(&self) -> usize {
        0
    }

    fn dflash_start_at(&mut self, _slot: usize, _position: usize) {}

    fn dflash_draft(
        &mut self,
        _seat: u32,
        _anchor: u32,
        _want: usize,
        _held: &[usize],
    ) -> Result<Vec<u32>, EngineError> {
        Err(vision_refuses("the DFlash drafter"))
    }
}
