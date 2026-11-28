// =============================================================================
// File: encoder_step.rs
// Description: The serving step logic's engine calls (`plugin::StepEngine`) on the whole-input encoder
//              (`encoder::NvidiaEncoderEngine`): it holds no seat state, no key/value pool and no drafter, so a seat word is
//              a bounds-free no-op, a step, a logits read, an export and a verification are refused by name, and
//              `encode` is its one job.
// Example: let served = ServedModel::new(NvidiaResidentEngine::Encoder(Box::new(engine)), &shape, &limits)?;
// =============================================================================

use crate::encoder::{NvidiaEncoderEngine, PACKED_INPUTS};
use crate::engine::{EngineError, SpeculativeRun, StepRow};
use crate::plugin::StepEngine;
use tenta_execution_artifact::DFlashShape;

/// The refusal of a word the encoder has no part for.
fn encoder_refuses(what: &str) -> EngineError {
    EngineError(format!("{what} is not built for the encoder"))
}

impl StepEngine for NvidiaEncoderEngine {
    fn set_table_row(&mut self, _slot: usize, _row: &[u32]) -> Result<(), EngineError> {
        Ok(())
    }

    fn reset_slot(&self, _slot: usize) -> Result<(), EngineError> {
        Ok(())
    }

    fn step(&mut self, _rows: &[StepRow], _per_seat: usize) -> Result<(), EngineError> {
        Err(encoder_refuses("a decode or prefill step"))
    }

    fn logits(&self, _row: usize) -> Result<Vec<f32>, EngineError> {
        Err(encoder_refuses("a logits row"))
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

    fn encode_window(&self) -> usize {
        self.window() as usize
    }

    fn encode(
        &mut self,
        tokens: &[u32],
        output: u32,
        select: &[u32],
    ) -> Result<Vec<f32>, EngineError> {
        match output {
            1 if select.is_empty() => self.last_hidden(tokens),
            2 if !select.is_empty() => self.selected_logits(tokens, select),
            3 if select.is_empty() => self.mean_hidden(tokens),
            _ => Err(encoder_refuses("this output")),
        }
    }

    fn encode_many(
        &mut self,
        inputs: &[(&[u32], u32, &[u32])],
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let window = self.window() as usize;
        // inputs that end in their last position's state (outputs 1 and 2) share a pass, the mean (3) has its own
        let pooled = |output: u32, select: &[u32]| match output {
            1 => select.is_empty(),
            2 => !select.is_empty(),
            _ => false,
        };
        let mut answers = Vec::with_capacity(inputs.len());
        let mut at = 0;
        while at < inputs.len() {
            let (tokens, output, select) = inputs[at];
            let mut end = at + 1;
            if pooled(output, select) || (output == 3 && select.is_empty()) {
                let mut rows = tokens.len();
                let same_kind = |next: &(&[u32], u32, &[u32])| {
                    if output == 3 {
                        next.1 == 3 && next.2.is_empty()
                    } else {
                        pooled(next.1, next.2)
                    }
                };
                while end < inputs.len()
                    && end - at < PACKED_INPUTS
                    && same_kind(&inputs[end])
                    && rows + inputs[end].0.len() <= window
                {
                    rows += inputs[end].0.len();
                    end += 1;
                }
            }
            if end - at > 1 {
                let group = &inputs[at..end];
                let tokens: Vec<&[u32]> = group.iter().map(|input| input.0).collect();
                answers.extend(if output == 3 {
                    self.mean_hidden_many(&tokens)?
                } else {
                    let pairs: Vec<(&[u32], &[u32])> =
                        group.iter().map(|input| (input.0, input.2)).collect();
                    self.last_states_many(&pairs)?
                });
            } else {
                answers.push(self.encode(tokens, output, select)?);
            }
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
        Err(encoder_refuses("a key/value export"))
    }

    fn spill_blocks(&mut self, _moves: &[(u32, u32)]) -> Result<(), EngineError> {
        Err(encoder_refuses("a key/value spill"))
    }

    fn enable_verify(&mut self, _lanes: usize) -> Result<(), EngineError> {
        Err(encoder_refuses("verification"))
    }

    fn verify_step(&mut self, _runs: &[SpeculativeRun]) -> Result<(), EngineError> {
        Err(encoder_refuses("verification"))
    }

    fn commit_verified(&mut self, _commits: &[(u32, usize)]) -> Result<(), EngineError> {
        Err(encoder_refuses("verification"))
    }

    fn cancel_verify(&mut self, _slot: u32) {}

    fn attach_dflash(&mut self, _shape: &DFlashShape, _image: &[u8]) -> Result<(), EngineError> {
        Err(encoder_refuses("the DFlash drafter"))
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
        Err(encoder_refuses("the DFlash drafter"))
    }
}
