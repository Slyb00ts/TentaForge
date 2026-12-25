// =============================================================================
// File: whisper_step.rs
// Description: The serving step logic's engine calls (`plugin::StepEngine`) on the Whisper engine (`whisper::NvidiaWhisperEngine`):
//              the decoder's rows are the ordinary step and prompt words over the seat's self-attention cache and its cross
//              region, the speech words are `encode_features` and `drop_cross`; there is no key/value pool, no snapshot page,
//              no drafter and no verification.
// Example: let served = ServedModel::new(NvidiaResidentEngine::Whisper(Box::new(engine)), &shape, &limits)?;
// =============================================================================

use crate::engine::{EngineError, SpeculativeRun, StepRow};
use crate::plugin::{NvidiaSpeechRegion, StepEngine};
use crate::whisper::{NvidiaWhisperEngine, WhisperError};
use tenta_execution_artifact::DFlashShape;

/// The refusal of a word the Whisper engine has no part for.
fn whisper_refuses(what: &str) -> EngineError {
    EngineError(format!("{what} is not built for the Whisper engine"))
}

fn refusal(error: WhisperError) -> EngineError {
    EngineError(error.to_string())
}

impl StepEngine for NvidiaWhisperEngine {
    fn set_table_row(&mut self, _slot: usize, _row: &[u32]) -> Result<(), EngineError> {
        // the seat's rows live in the engine's own cache, addressed by seat and position
        Ok(())
    }

    /// A step from position zero starts a new decoder sequence; the cross region stays (the host retries a window's
    /// decode after a cut to zero, the encoder's product being the window's).
    fn reset_slot(&self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.seats() {
            return Err(EngineError(format!("seat {slot} is outside the engine's")));
        }
        Ok(())
    }

    fn release_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.drop_cross(slot).map_err(refusal)
    }

    fn step(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        Self::step(self, rows, per_seat).map_err(refusal)
    }

    fn logits(&self, row: usize) -> Result<Vec<f32>, EngineError> {
        Self::logits(self, row)
    }

    fn logits_into(&mut self, into: &mut [&mut [f32]]) -> Result<(), EngineError> {
        Self::logits_into(self, into)
    }

    fn greedy_picks(&mut self, rows: usize) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        Self::greedy_picks(self, rows).map(Some)
    }

    fn snapshot_page_bytes(&self) -> u64 {
        0
    }

    fn snapshot_slot(&self, slot: usize) -> Result<Vec<u8>, EngineError> {
        self.reset_slot(slot)?;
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

    fn restore_slot(&self, slot: usize, page: &[u8]) -> Result<(), EngineError> {
        self.reset_slot(slot)?;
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
        let shape = self.shape();
        Some(NvidiaSpeechRegion {
            bins: u32::try_from(shape.mel_bins).ok()?,
            frames: u32::try_from(shape.frames()).ok()?,
            positions: u32::try_from(shape.audio_context).ok()?,
            bytes: shape.cross_region_bytes() + shape.self_cache_bytes(shape.text_context),
            flags: 0,
            row_width: 0,
            pool_rows: 0,
        })
    }

    fn encode_features(
        &mut self,
        slot: usize,
        bins: usize,
        frames: usize,
        values: &[f32],
    ) -> Result<usize, EngineError> {
        Self::encode_features(self, slot, bins, frames, values).map_err(refusal)
    }

    fn has_cross(&self, slot: usize) -> bool {
        Self::has_cross(self, slot)
    }

    fn drop_cross(&mut self, slot: usize) -> Result<(), EngineError> {
        Self::drop_cross(self, slot).map_err(refusal)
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
        Err(whisper_refuses("a key/value export"))
    }

    fn spill_blocks(&mut self, _moves: &[(u32, u32)]) -> Result<(), EngineError> {
        Err(whisper_refuses("a key/value spill"))
    }

    fn enable_verify(&mut self, _lanes: usize) -> Result<(), EngineError> {
        Err(whisper_refuses("verification"))
    }

    fn verify_step(&mut self, _runs: &[SpeculativeRun]) -> Result<(), EngineError> {
        Err(whisper_refuses("verification"))
    }

    fn commit_verified(&mut self, _commits: &[(u32, usize)]) -> Result<(), EngineError> {
        Err(whisper_refuses("verification"))
    }

    fn cancel_verify(&mut self, _slot: u32) {}

    fn attach_dflash(
        &mut self,
        _shape: &DFlashShape,
        _projections: tenta_execution_artifact::DFlashEncoding,
        _image: &[u8],
    ) -> Result<(), EngineError> {
        Err(whisper_refuses("the DFlash drafter"))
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
        Err(whisper_refuses("the DFlash drafter"))
    }
}
