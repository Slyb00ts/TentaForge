// =============================================================================
// File: voice_words.rs
// Description: ABI 35 group 34 on Metal (ADR-0013 amendment of 2026-11-01): what a resident Piper voice is, and one request of phoneme ids turned into mono samples.
// Example: let info = backend.get_voice(model, &context)?; let written = backend.synthesize(model, &context, &request, &mut samples)?;
// =============================================================================

//! **A voice is a sealed model with no seat.** `get_voice` states what the resident voice is
//! (its rate, alphabet, duration bound, upsample factor and defaults); `synthesize` runs one request
//! to completion and writes the samples into the caller's destination, which the host sized from
//! `ids x max_frames_per_id x hop`. Every rule is admitted before any work, and a refusal has no effect.

use super::{AppleBackend, AppleHandleKind, AppleRefusal, AppleResult};
use crate::model_load::VOICE_MAX_IDS;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ModelHandle, ModelLoadContextRepr, SynthesisInput, VoiceInfoRepr,
};

/// The length scales a request may carry: a quarter to four times the voice's natural pace.
const LENGTH_SCALE_MIN: f32 = 0.25;
const LENGTH_SCALE_MAX: f32 = 4.0;

impl AppleBackend {
    /// The sealed model a voice word names, held to the envelope it was begun under.
    pub(super) fn voice_model(
        &self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> AppleResult<u64> {
        self.admit_context(context, function)?;
        self.fence(model.generation())?;
        let raw = model.0.raw;
        // the word is this model's device's (its refusal record, group 39)
        self.word_of_model(raw);
        if self.model_host_released(raw) {
            return Err(AppleRefusal::ModelAlreadyReleased);
        }
        let owner = self
            .models
            .get(&raw)
            .map(|sealed| sealed.security)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        Self::same_envelope(owner, context)?;
        Ok(raw)
    }

    /// Whether the lifecycle serves a synthesis: new work, refused while draining before any handle is read.
    pub(crate) fn admit_synthesis(&self) -> AppleResult<()> {
        self.admit_call(GroupFunction::Synthesize)
    }

    /// What the resident voice is.
    pub(crate) fn get_voice(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> AppleResult<VoiceInfoRepr> {
        let raw = self.voice_model(model, context, GroupFunction::GetVoice)?;
        let facts = self.engine_of(raw)?.voice_facts()?;
        Ok(VoiceInfoRepr {
            struct_size: std::mem::size_of::<VoiceInfoRepr>(),
            sample_rate: facts.sample_rate,
            id_count: facts.id_count,
            max_ids: VOICE_MAX_IDS,
            max_frames_per_id: facts.max_frames_per_id,
            hop: facts.hop,
            max_in_flight: 1,
            working_set_bytes: facts.working_set_bytes,
            noise_scale_default: facts.noise_scale,
            length_scale_default: facts.length_scale,
            noise_w_default: facts.noise_w,
            length_scale_min: LENGTH_SCALE_MIN,
            length_scale_max: LENGTH_SCALE_MAX,
            reserved: 0,
        })
    }

    /// **One request, complete on return**: the samples written into `samples` and their count. A
    /// destination below `ids x max_frames_per_id x hop`, an id outside the alphabet or a scale
    /// outside the voice's range is refused before any work.
    pub(crate) fn synthesize(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        request: &SynthesisInput<'_>,
        samples: &mut [f32],
    ) -> AppleResult<u64> {
        let raw = self.voice_model(model, context, GroupFunction::Synthesize)?;
        let facts = self.engine_of(raw)?.voice_facts()?;
        let ids = request.ids.len();
        // **By name, which bound** (2026-11-19): a request outside the voice's bounds is the same at every call, so
        // its record says so (`INVALID`, `OTHER`) and the host does not read an older refusal's text for it. The
        // declared working set is the scratch of the widest request these bounds admit (`VOICE_MAX_IDS x
        // max_frames_per_id`, `crate::vits`), so a request within them is within the working set, and one the device
        // cannot back now is `BUSY` + `MEMORY`.
        let refuse = |why: String| Err(AppleRefusal::VoiceRefused(why));
        if ids == 0 {
            return refuse("a request of no ids".to_owned());
        }
        if ids > VOICE_MAX_IDS as usize {
            return refuse(format!(
                "a request of {ids} ids, more than the {VOICE_MAX_IDS} a request may hold"
            ));
        }
        if let Some(id) = request.ids.iter().find(|id| **id >= facts.id_count) {
            return refuse(format!(
                "id {id} is outside the voice's alphabet of {} ids",
                facts.id_count
            ));
        }
        // (after the count is held to `VOICE_MAX_IDS`, so the product cannot pass a word)
        let bound = (ids as u64)
            .checked_mul(u64::from(facts.max_frames_per_id))
            .and_then(|frames| frames.checked_mul(u64::from(facts.hop)))
            .ok_or(AppleRefusal::OutOfRange)?;
        if (samples.len() as u64) < bound {
            return refuse(format!(
                "a destination of {} samples, below the {bound} that {ids} ids may speak ({} frames an id, {} \
                 samples a frame)",
                samples.len(),
                facts.max_frames_per_id,
                facts.hop
            ));
        }
        if !(LENGTH_SCALE_MIN..=LENGTH_SCALE_MAX).contains(&request.length_scale) {
            return refuse(format!(
                "a length scale of {} outside {LENGTH_SCALE_MIN} to {LENGTH_SCALE_MAX}",
                request.length_scale
            ));
        }
        if !request.noise_scale.is_finite()
            || request.noise_scale < 0.0
            || !request.noise_w.is_finite()
            || request.noise_w < 0.0
        {
            return refuse(format!(
                "noise scales of {} and {}: each is a finite number of at least zero",
                request.noise_scale, request.noise_w
            ));
        }
        let device = &self
            .devices
            .get(
                &self
                    .models
                    .get(&raw)
                    .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?
                    .device,
            )
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?
            .device;
        let engine = self.engines.get_mut(&raw).ok_or(AppleRefusal::NoEngine(
            "the engine was released inside this call",
        ))?;
        engine
            .engine
            .synthesize_voice(
                device,
                request.ids,
                [request.noise_scale, request.length_scale, request.noise_w],
                request.seed,
                samples,
            )
            .map(|written| written as u64)
    }
}
