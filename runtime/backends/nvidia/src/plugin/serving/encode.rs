// =============================================================================
// File: encode.rs
// Description: ABI group 20 on NVIDIA (ADR-0043): each input a whole sequence run on a borrowed empty seat, each answer
//              into the caller's own storage, complete on return.
// Example: let written = served.encode(slot, &requests, &mut outputs)?;
// =============================================================================

//! **The seat is a borrowed scratch, never state.** The encoder keeps its own working memory, so the seat is only
//! checked: it must hold no positions on entry (a seat that does is refused with the retryable `BUSY`), and it holds
//! none on return. Every input is computed before any destination is written, so a refusal part-way leaves the
//! caller's rows as they were.

use crate::plugin::error::{NvidiaHandleKind, NvidiaRefusal, NvidiaResult};
use crate::plugin::serving::{ServedModel, StepEngine};

/// One input of an `encode` word, owned.
pub(crate) struct NvidiaEncodeRequest {
    pub(crate) tokens: Vec<u32>,
    pub(crate) select: Vec<u32>,
    pub(crate) output: u32,
}

impl<E: StepEngine> ServedModel<E> {
    /// The longest input the engine encodes (zero for an engine that does not), and whether it answers the first
    /// position.
    pub(crate) fn encode_window(&self) -> (usize, bool) {
        (
            self.engine.encode_window(),
            self.engine.encodes_first_position(),
        )
    }

    /// **`encode`**: answers one destination per input, in order; the count written.
    pub(crate) fn encode(
        &mut self,
        slot: u32,
        inputs: &[NvidiaEncodeRequest],
        outputs: &mut [&mut [f32]],
    ) -> NvidiaResult<u64> {
        let seat = self.seat_admitted(slot)?;
        self.not_pending(seat)?;
        if self.seats.held(seat) != 0 || self.seats.held_blocks(seat) != 0 {
            return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Model));
        }
        if self.engine.encode_window() == 0 {
            return Err(NvidiaRefusal::NotComputed(
                "this model does not encode".to_owned(),
            ));
        }
        if inputs.len() != outputs.len() {
            return Err(NvidiaRefusal::InvalidCall(
                "an encode names one destination an input",
            ));
        }
        if crate::diagnostics::encode_trace_on() {
            for input in inputs {
                eprintln!(
                    "tenta-backend-nvidia encode output={} tokens={} head={:?}",
                    input.output,
                    input.tokens.len(),
                    &input.tokens[..input.tokens.len().min(6)]
                );
            }
        }
        for input in inputs {
            if input.tokens.is_empty() || input.tokens.len() > self.engine.encode_window() {
                return Err(NvidiaRefusal::InvalidCall(
                    "an encode input empty or past the window",
                ));
            }
        }
        let batch: Vec<(&[u32], u32, &[u32])> = inputs
            .iter()
            .map(|input| {
                (
                    input.tokens.as_slice(),
                    input.output,
                    input.select.as_slice(),
                )
            })
            .collect();
        if self.engine.admit_encode(&batch).is_err() {
            return Err(NvidiaRefusal::InvalidCall(
                "an encode input the model does not answer",
            ));
        }
        let answers = self.engine.encode_many(&batch).map_err(|error| {
            if error.0.starts_with(crate::engine::POOL_FULL) {
                // a long input's key/value region the budget cannot map (another model holds part of `P`): memory,
                // refused before any pass ran, which room cures
                NvidiaRefusal::OutOfDeviceMemory
            } else {
                super::engine_failed("engine-encode")(error)
            }
        })?;
        if answers.len() != inputs.len() {
            return Err(NvidiaRefusal::InvalidCall(
                "an encode answered another number of rows than it has inputs",
            ));
        }
        for (answer, destination) in answers.iter().zip(outputs.iter_mut()) {
            if destination.len() != answer.len() {
                return Err(NvidiaRefusal::InvalidCall(
                    "an encode destination of another width than its answer",
                ));
            }
        }
        for (answer, destination) in answers.iter().zip(outputs.iter_mut()) {
            destination.copy_from_slice(answer);
        }
        Ok(inputs.len() as u64)
    }
}
