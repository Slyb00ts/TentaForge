// =============================================================================
// File: encode_words.rs
// Description: Bound synchronous whole-input Metal encode with full admission before execution.
// Example: backend.encode(executable, seat, inputs, destinations)?;
// =============================================================================

use super::{AppleBackend, AppleHandleKind, AppleRefusal, AppleResult};
use crate::encoder_layout::ENCODER_PACK_MAX_INPUTS;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ENCODE_MAX_INPUTS, ENCODE_MAX_SELECTED, ExecutableHandle, SeatContextRepr,
};

pub(crate) struct MetalEncodeRequest {
    pub(crate) tokens: Vec<u32>,
    pub(crate) selected: Vec<u32>,
    pub(crate) output: u32,
}

impl AppleBackend {
    pub(super) fn encode_model(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        function: GroupFunction,
    ) -> AppleResult<(u64, u64)> {
        let model = self.admit_seat(seat, function)?;
        let raw = self.executable_raw(executable)?;
        let device = self
            .executables
            .get(&raw)
            .filter(|record| !record.invalidated)
            .map(|record| record.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Executable))?;
        if self.model_bindings.get(&raw) != Some(&(model, seat.workspace.0.raw)) {
            return Err(AppleRefusal::NoEngine(
                "this executable is not bound to the model the seat names",
            ));
        }
        self.admit_binding(model, seat.workspace.0.raw, device)?;
        Ok((model, device))
    }

    pub(crate) fn encode_window(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
    ) -> AppleResult<u64> {
        let (model, _) = self.encode_model(executable, seat, GroupFunction::Encode)?;
        let record = self
            .engines
            .get(&model)
            .ok_or(AppleRefusal::NoEngine("the model has no Metal engine"))?;
        let window = record.engine.encode_window();
        if window == 0 {
            return Err(AppleRefusal::NoEngine(
                "this Metal decoder has no encode path",
            ));
        }
        Ok(record.window.min(window as u64))
    }

    /// **Whether the model's engine lays out the first position** (ABI 68): the post-norm encoder alone.
    pub(crate) fn lays_out_first(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
    ) -> AppleResult<bool> {
        let (model, _) = self.encode_model(executable, seat, GroupFunction::Encode)?;
        Ok(self
            .engines
            .get(&model)
            .is_some_and(|record| record.engine.lays_out_first()))
    }

    pub(crate) fn encode(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        inputs: &[MetalEncodeRequest],
        destinations: &mut [&mut [f32]],
    ) -> AppleResult<u64> {
        let (model, device) = self.encode_model(executable, seat, GroupFunction::Encode)?;
        if inputs.is_empty()
            || inputs.len() > ENCODE_MAX_INPUTS
            || inputs.len() != destinations.len()
        {
            return Err(AppleRefusal::MalformedStepPayload(
                "encode input and destination counts",
            ));
        }
        let index = seat.slot as usize;
        let engine = self
            .engines
            .get(&model)
            .ok_or(AppleRefusal::NoEngine("the model has no Metal engine"))?;
        let hidden = engine.engine.hidden()?;
        for (input, into) in inputs.iter().zip(destinations.iter()) {
            if input.tokens.len() as u64 > engine.window
                || input.selected.len() > ENCODE_MAX_SELECTED
            {
                return Err(AppleRefusal::MalformedStepPayload(
                    "encode input exceeds its admitted bound",
                ));
            }
            engine
                .engine
                .check_encode(index, &input.tokens, input.output, &input.selected)?;
            let width = if input.output == 2 {
                input.selected.len()
            } else {
                hidden
            };
            if into.len() != width {
                return Err(AppleRefusal::MalformedStepPayload(
                    "encode destination width",
                ));
            }
        }
        let mut answers: Vec<Vec<f32>> = Vec::with_capacity(inputs.len());
        let packable: Vec<bool> = inputs
            .iter()
            .map(|input| {
                self.engines
                    .get(&model)
                    .is_some_and(|engine| engine.engine.packs(input.tokens.len()))
            })
            .collect();
        let mut first = 0;
        while first < inputs.len() {
            // The longest run of short inputs with one output form that one pass holds.
            let mut end = first + 1;
            if packable[first] {
                // Every input's keys start at a whole cache block, so the reach counts blocks.
                let block = crate::placement::METAL_BLOCK_POSITIONS as usize;
                let room = self
                    .engines
                    .get(&model)
                    .map_or(0, |engine| engine.engine.pack_rows(engine.window as usize));
                let blocked =
                    |input: &MetalEncodeRequest| input.tokens.len().div_ceil(block) * block;
                let mut reach = blocked(&inputs[first]);
                while end < inputs.len()
                    && packable[end]
                    && inputs[end].output == inputs[first].output
                    && end - first < ENCODER_PACK_MAX_INPUTS
                    && reach + blocked(&inputs[end]) <= room
                {
                    reach += blocked(&inputs[end]);
                    end += 1;
                }
            }
            let device = self
                .devices
                .get(&device)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
            let arena = &self
                .models
                .get(&model)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?
                .arena;
            let engine = self.engines.get_mut(&model).ok_or(AppleRefusal::NoEngine(
                "the engine was released inside this call",
            ))?;
            if end - first > 1 {
                let group: Vec<&[u32]> = inputs[first..end]
                    .iter()
                    .map(|input| input.tokens.as_slice())
                    .collect();
                answers.extend(
                    engine.engine.encode_packed(
                        &device.device,
                        arena,
                        index,
                        &group,
                        inputs[first].output,
                        &inputs[first..end]
                            .iter()
                            .map(|input| input.selected.as_slice())
                            .collect::<Vec<_>>(),
                    )?,
                );
            } else {
                answers.push(engine.engine.encode(
                    &device.device,
                    arena,
                    index,
                    &inputs[first].tokens,
                    inputs[first].output,
                    &inputs[first].selected,
                )?);
            }
            first = end;
        }
        for (into, answer) in destinations.iter_mut().zip(answers) {
            into.copy_from_slice(&answer);
        }
        Ok(inputs.len() as u64)
    }
}
