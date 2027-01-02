// =============================================================================
// File: nano/mixer/attached.rs
// Description: Keep the sealed BF16 draft and its two readout buffers beside a Nano pass.
// Example: engine.attach_mixer((device, target), (shared, span), false)?;
// =============================================================================

use super::{FEATURES, HIDDEN, MixerDraft, MixerRows, MixerVocabulary, MixerWords, VOCABULARY};
use crate::device::{MetalBuffer, MetalDevice};
use crate::nano::{NanoEngine, on_device::most_rows, plan::NanoPlace, turns::RowKind};
use crate::platform::PlatformBuffer;
use crate::refusal::{AppleRefusal, AppleResult};
use std::sync::Arc;
use tenta_pool_runtime::weights::StreamArena;

pub(in crate::nano) struct Attachment {
    arena: Arc<StreamArena<PlatformBuffer>>,
    embedding: NanoPlace,
    output: NanoPlace,
    words: MixerWords,
    // The host can run any number of decode calls during a suspended prompt.
    prompt: Vec<MetalBuffer>,
    decode: Vec<MetalBuffer>,
    pub(in crate::nano) mixer: MixerDraft,
}

impl Attachment {
    pub(in crate::nano) fn lend(&mut self, kind: RowKind) -> &mut Vec<MetalBuffer> {
        match kind {
            RowKind::Prompt => &mut self.prompt,
            RowKind::Decode => &mut self.decode,
        }
    }

    pub(in crate::nano) fn record(
        &mut self,
        device: &MetalDevice,
        kind: RowKind,
        segments: &[MixerRows],
    ) -> AppleResult<f64> {
        let taps = match kind {
            RowKind::Prompt => &self.prompt,
            RowKind::Decode => &self.decode,
        };
        let taps = taps.first().ok_or(AppleRefusal::OutOfRange)?;
        let payload = self.arena.resident().metal();
        Ok(self.mixer.capture(device, payload, taps, segments)?)
    }

    pub(in crate::nano) fn draft(
        &mut self,
        device: &MetalDevice,
        target: &MetalBuffer,
        ask: MixerRows,
        token: u32,
    ) -> AppleResult<Vec<u32>> {
        // A restored prefix has no corresponding mixer keys. Its missing rows must
        // age out of the sliding window before it can have a proposal again.
        if !self.mixer.ready(ask.seat, ask.position) {
            return Ok(Vec::new());
        }
        let tables = MixerVocabulary {
            words: self.words,
            embedding: self.embedding.view(target)?,
            output: self.output.view(target)?,
        };
        Ok(self
            .mixer
            .propose(device, self.arena.resident().metal(), tables, ask, token)?)
    }
}

impl NanoEngine {
    /// Norms at both ends of a single prompt pass, before the draft projection.
    #[cfg(test)]
    pub(crate) fn mixer_prompt_norms(&self, rows: usize) -> [[f64; 2]; FEATURES] {
        let readouts = self.mixer.as_ref().expect("attached mixer").prompt[0].as_bytes();
        std::array::from_fn(|tap| {
            [0, rows - 1].map(|row| {
                let at = (tap * rows + row) * HIDDEN * 4;
                readouts[at..at + HIDDEN * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f64::from(f32::from_le_bytes(*word)).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
        })
    }

    /// Bind one sealed draft, using both original target matrices in place.
    pub(crate) fn attach_mixer(
        &mut self,
        (device, target): (&MetalDevice, &MetalBuffer),
        (arena, (base, length)): (&Arc<StreamArena<PlatformBuffer>>, (usize, usize)),
        affine: bool,
    ) -> AppleResult<()> {
        let busy = self
            .seats
            .iter()
            .any(|own| own.written || !own.waiting.room.is_empty());
        if !self.prompts_on_units()
            || self.has_head()
            || self.cut.is_some()
            || self.loan.is_some()
            || busy
        {
            return Err(AppleRefusal::NotComputed(
                "the Nano mixer needs an idle target with matrix-unit prompts and no other draft"
                    .into(),
            ));
        }
        let embedding = self.embedding.place();
        let output = self.parts.plan.output;
        let words = match (embedding.code, output.code) {
            (30, 30) if !affine => MixerWords::Bf16,
            (8, 8) => MixerWords::Q8,
            _ => {
                return Err(AppleRefusal::NotComputed(
                    "the Nano mixer needs a matching BF16 or Q8_0 vocabulary pair".into(),
                ));
            }
        };
        for place in [embedding, output] {
            if !place.at.is_multiple_of(2)
                || place.width != HIDDEN
                || place.rows != VOCABULARY
                || place.stride != words.stride()
            {
                return Err(AppleRefusal::NotComputed(
                    "the Nano mixer needs the original 262144 by 3072 vocabulary tables".into(),
                ));
            }
            place.view(target)?;
        }
        let needed = if affine {
            tenta_execution_artifact::NanoMixer::AFFINE_BYTES
        } else {
            tenta_execution_artifact::NanoMixer::BYTES
        };
        if length as u64 != needed
            || !base.is_multiple_of(4)
            || arena.bytes(base as u64, length as u64).is_none()
        {
            return Err(AppleRefusal::ModelManifest(
                "invalid Nano mixer span".into(),
            ));
        }
        let taps = |kind| -> Result<_, crate::error::MetalError> {
            Ok(vec![
                device.allocate(most_rows(kind) * FEATURES * HIDDEN * 4)?,
            ])
        };
        let attached = Attachment {
            arena: Arc::clone(arena),
            embedding,
            output,
            words,
            prompt: taps(RowKind::Prompt)?,
            decode: taps(RowKind::Decode)?,
            mixer: MixerDraft::new(device, self.seats.len(), base, affine)?,
        };
        self.mixer = Some(Box::new(attached));
        Ok(())
    }
}
