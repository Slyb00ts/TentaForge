// =============================================================================
// File: post_norm_step.rs
// Description: The serving step logic's engine calls (`plugin::StepEngine`) on the post-norm cross-encoder
//              (`post_norm::NvidiaPostNormEngine`): it holds no seat state, no key/value pool and no drafter, so a seat word
//              is a bounds-free no-op, a step, a logits read, an export and a verification are refused by name, and
//              `encode` is its one job.
// Example: let served = ServedModel::new(NvidiaResidentEngine::PostNorm(Box::new(engine)), &shape, &limits)?;
// =============================================================================

use crate::engine::{EngineError, SpeculativeRun, StepRow};
use crate::plugin::StepEngine;
use crate::post_norm::NvidiaPostNormEngine;
use tenta_execution_artifact::DFlashShape;

/// The refusal of a word the post-norm encoder has no part for.
fn post_norm_refuses(what: &str) -> EngineError {
    EngineError(format!("{what} is not built for the post-norm encoder"))
}

impl StepEngine for NvidiaPostNormEngine {
    fn set_table_row(&mut self, _slot: usize, _row: &[u32]) -> Result<(), EngineError> {
        Ok(())
    }

    fn reset_slot(&self, _slot: usize) -> Result<(), EngineError> {
        Ok(())
    }

    fn step(&mut self, _rows: &[StepRow], _per_seat: usize) -> Result<(), EngineError> {
        Err(post_norm_refuses("a decode or prefill step"))
    }

    fn logits(&self, _row: usize) -> Result<Vec<f32>, EngineError> {
        Err(post_norm_refuses("a logits row"))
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

    /// None: the encoder answers `defers_steps` false, so every encode runs at its enqueue and none stays on the card.
    fn card_steps(&self) -> Option<&crate::driver::CardSteps> {
        None
    }

    fn encode_window(&self) -> usize {
        self.window()
    }

    fn encode(
        &mut self,
        tokens: &[u32],
        output: u32,
        select: &[u32],
    ) -> Result<Vec<f32>, EngineError> {
        if !select.is_empty() {
            return Err(post_norm_refuses("a selection of logits"));
        }
        Ok(self.answers(&[tokens], output)?.remove(0))
    }

    /// Consecutive inputs of one output and no selection share a pass while their rows fit a pass: each answer is
    /// the bits the input has alone (`post_norm`'s numerics).
    fn encode_many(
        &mut self,
        inputs: &[(&[u32], u32, &[u32])],
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let pass_rows = self.pass_rows();
        let mut answers = Vec::with_capacity(inputs.len());
        let mut at = 0;
        while at < inputs.len() {
            let (tokens, output, select) = inputs[at];
            if !select.is_empty() {
                return Err(post_norm_refuses("a selection of logits"));
            }
            let mut rows = tokens.len();
            let mut end = at + 1;
            while end < inputs.len()
                && inputs[end].1 == output
                && inputs[end].2.is_empty()
                && rows + inputs[end].0.len() <= pass_rows
            {
                rows += inputs[end].0.len();
                end += 1;
            }
            let group: Vec<&[u32]> = inputs[at..end].iter().map(|input| input.0).collect();
            answers.extend(self.answers(&group, output)?);
            at = end;
        }
        Ok(answers)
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
        Err(post_norm_refuses("a key/value export"))
    }

    fn spill_blocks(&mut self, _moves: &[(u32, u32)]) -> Result<(), EngineError> {
        Err(post_norm_refuses("a key/value spill"))
    }

    fn enable_verify(&mut self, _lanes: usize) -> Result<(), EngineError> {
        Err(post_norm_refuses("verification"))
    }

    fn verify_step(&mut self, _runs: &[SpeculativeRun]) -> Result<(), EngineError> {
        Err(post_norm_refuses("verification"))
    }

    fn commit_verified(&mut self, _commits: &[(u32, usize)]) -> Result<(), EngineError> {
        Err(post_norm_refuses("verification"))
    }

    fn cancel_verify(&mut self, _slot: u32) {}

    fn attach_dflash(
        &mut self,
        _shape: &DFlashShape,
        _projections: tenta_execution_artifact::DFlashEncoding,
        _image: &[u8],
    ) -> Result<(), EngineError> {
        Err(post_norm_refuses("the DFlash drafter"))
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
        Err(post_norm_refuses("the DFlash drafter"))
    }
}
