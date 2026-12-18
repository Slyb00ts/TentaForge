// =============================================================================
// File: voxcpm2/step.rs
// Description: The serving step logic's engine calls (`plugin::StepEngine`) on VoxCPM2's engine: the host's block rows and
//              a seat's stream state record (a state page of the shared page table) are the ordinary words; the speech
//              words are group 51's own; there is no text step, no snapshot page, no image, no drafter and no verification.
// Example: let served = ServedModel::new(NvidiaResidentEngine::VoxCpm2(Box::new(engine)), &shape, &limits)?;
// =============================================================================

use super::{VoxEngine, VoxPrompt, VoxRow};
use crate::engine::{EngineError, SpeculativeRun, StepRow};
use crate::plugin::SpeechSeat;
use crate::plugin::StepEngine;
use crate::plugin::error::NvidiaResult;
use tenta_device::plugin::repr::{SPEECH_POSITION_TEXT, SpeechPatchesInfoRepr, SpeechPrefill};
use tenta_execution_artifact::DFlashShape;
use tenta_tts::voxcpm2::flow::EulerStep;
use tenta_tts::voxcpm2::layout::Position;

/// The refusal of a word VoxCPM2's engine has no part for.
fn refuses(what: &str) -> EngineError {
    EngineError(format!(
        "{what} is not built for VoxCPM2's engine (group 51 speaks it)"
    ))
}

impl StepEngine for VoxEngine {
    fn set_table_row(&mut self, slot: usize, row: &[u32]) -> Result<(), EngineError> {
        Self::set_table_row(self, slot, row)
    }

    /// A seat's state is its record's, written whole by its prompt: nothing to zero.
    fn reset_slot(&self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.seats() {
            return Err(EngineError(format!("seat {slot} is outside the engine's")));
        }
        Ok(())
    }

    fn release_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.release(slot)
    }

    fn step(&mut self, _rows: &[StepRow], _per_seat: usize) -> Result<(), EngineError> {
        Err(refuses("a text step"))
    }

    fn logits(&self, _row: usize) -> Result<Vec<f32>, EngineError> {
        Err(refuses("a text step's logits"))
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

    /// None: the engine defers no step; a round's walk lands before its call answers.
    fn card_steps(&self) -> Option<&crate::driver::CardSteps> {
        None
    }

    fn acquire_state(&self, slot: usize) -> Result<(), EngineError> {
        Self::acquire_state(self, slot)
    }

    fn state_pages_missing(&self, seats: &[usize]) -> usize {
        self.records_missing(seats)
    }

    fn state_pages_free(&self) -> usize {
        self.records_free().0
    }

    fn state_pages_spare(&self) -> usize {
        self.records_free().1
    }

    fn state_page_bytes(&self) -> u64 {
        self.record_bytes()
    }

    fn one_budget_state_mapped(&self) -> u64 {
        self.records_mapped()
    }

    /// Every seat's record at its most: the pool's block limit is cut once under the budget, so the records' room is
    /// left beside it whole.
    fn one_budget_fixed_slack(&self) -> u64 {
        self.records_most()
    }

    fn trim_state_pages(&self) -> NvidiaResult<usize> {
        self.trim_records()
            .map_err(crate::plugin::engine_failed("engine-trim-state-pages"))
    }

    fn seat_record_bytes(&self, slot: usize) -> u64 {
        Self::seat_record_bytes(self, slot)
    }

    fn next_state_page_map_bytes(&self) -> u64 {
        self.next_record_map_bytes()
    }

    fn pool_mapped_blocks(&self) -> usize {
        self.pool_mapped()
    }

    fn speech_patches(&self) -> Option<SpeechPatchesInfoRepr> {
        self.info().ok()
    }

    fn encode_reference(&self, samples: &[f32]) -> Result<Vec<f32>, EngineError> {
        Self::encode_reference(self, samples)
    }

    fn speech_seat(&self, slot: usize) -> Option<SpeechSeat> {
        self.standing(slot)
            .map(|(prompt, spoken, max_patches, next)| SpeechSeat {
                prompt,
                spoken,
                max_patches,
                next,
            })
    }

    /// The wire's prompts (each its positions, latents and flow) mapped onto one [`VoxEngine::prefill`].
    fn prefill_speech(&mut self, rows: &[(usize, &SpeechPrefill)]) -> Result<(), EngineError> {
        let wire: Vec<(Vec<Position>, Vec<EulerStep>)> = rows
            .iter()
            .map(|(_, prefill)| {
                let positions = prefill
                    .positions
                    .iter()
                    .map(|position| {
                        if position.kind == SPEECH_POSITION_TEXT {
                            Position::Text(position.value)
                        } else {
                            Position::Audio(position.value)
                        }
                    })
                    .collect();
                let steps = prefill
                    .flow
                    .iter()
                    .map(|step| EulerStep {
                        t: step.t,
                        dt: step.dt,
                        guided: step.guided != 0,
                    })
                    .collect();
                (positions, steps)
            })
            .collect();
        let prompts: Vec<VoxPrompt<'_>> = rows
            .iter()
            .zip(&wire)
            .map(|(&(slot, prefill), (positions, steps))| VoxPrompt {
                slot,
                positions,
                latents: &prefill.latents,
                steps,
                cfg: prefill.cfg,
                patches: (prefill.min_patches, prefill.max_patches),
            })
            .collect();
        self.prefill(&prompts)
    }

    fn step_speech(
        &mut self,
        rows: &[(usize, u32, &[f32])],
    ) -> Result<Vec<Result<(Vec<f32>, bool), EngineError>>, EngineError> {
        let rows: Vec<VoxRow<'_>> = rows
            .iter()
            .map(|&(slot, patch, noise)| VoxRow { slot, patch, noise })
            .collect();
        Ok(self
            .step(&rows)?
            .into_iter()
            .map(|patch| patch.map(|patch| (patch.samples, patch.stop)))
            .collect())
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
        Err(refuses("a key/value export"))
    }

    fn spill_blocks(&mut self, _moves: &[(u32, u32)]) -> Result<(), EngineError> {
        Err(refuses("a key/value spill"))
    }

    fn enable_verify(&mut self, _lanes: usize) -> Result<(), EngineError> {
        Err(refuses("verification"))
    }

    fn verify_step(&mut self, _runs: &[SpeculativeRun]) -> Result<(), EngineError> {
        Err(refuses("verification"))
    }

    fn commit_verified(&mut self, _commits: &[(u32, usize)]) -> Result<(), EngineError> {
        Err(refuses("verification"))
    }

    fn cancel_verify(&mut self, _slot: u32) {}

    fn attach_dflash(&mut self, _shape: &DFlashShape, _image: &[u8]) -> Result<(), EngineError> {
        Err(refuses("the DFlash drafter"))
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
        Err(refuses("the DFlash drafter"))
    }
}
