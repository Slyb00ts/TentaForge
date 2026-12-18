// =============================================================================
// File: patch_words.rs
// Description: ABI 87 group 51 on Metal (ADR-0013 amendment of 2026-12-17, ADR-0071): what a resident VoxCPM2 is, a reference's latents, a seat's prompt and one round of seats' next patches.
// Example: let info = backend.get_speech_patches(model, &context)?; backend.prefill_speech(executable, &seat, &prompt)?;
// =============================================================================

//! **A speech model speaks a patch a row.** `get_speech_patches` states what the resident model is, `encode_reference`
//! writes a reference's latents (a function of its samples alone), `prefill_speech` runs a seat's prompt through both
//! LMs into its blocks of `P`, and `step_speech_rows` answers every row's next patch, each row's answer its own: a row
//! naming a seat with no prompt, one that stopped or a patch that is not the seat's next is that row's `INVALID`, a row
//! whose promise the pool cannot top up now its `BUSY`, and the call is refused whole only for its shape. A device
//! failure after the rows began answers `PARTIAL`.

use super::seat_words::PrefillRowsFailure;
use super::{AppleBackend, AppleHandleKind, AppleRefusal, AppleResult};
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ExecutableHandle, ModelHandle, ModelLoadContextRepr, SeatContextRepr, SpeechPatchesInfoRepr,
    SpeechPrefillAnswerRepr, SpeechPrefillRow, SpeechStepAnswerRepr, SpeechStepRow,
};

impl AppleBackend {
    /// **What the resident speech model is** (`get_speech_patches`): its rates, its patch, its bounds, its defaults,
    /// its markers and the bytes of a seat's stream state.
    pub(crate) fn get_speech_patches(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> AppleResult<SpeechPatchesInfoRepr> {
        let raw = self.voice_model(model, context, GroupFunction::GetSpeechPatches)?;
        self.engine_of(raw)?.speech_patches_info()
    }

    /// **What the model a seat context names is** (the prompt's and the rows' admission, before any pointer of theirs
    /// is followed): the seat context admitted as every seat word admits it.
    pub(crate) fn speech_patches_of_seat(
        &mut self,
        seat: &SeatContextRepr,
        function: GroupFunction,
    ) -> AppleResult<SpeechPatchesInfoRepr> {
        let raw = self.admit_seat(seat, function)?;
        self.engine_of(raw)?.speech_patches_info()
    }

    /// **A reference's latents** (`encode_reference`): `samples` at the reference rate, whole patches, written
    /// frame-major into `latents`; answers the patches written.
    pub(crate) fn encode_reference(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        samples: &[f32],
        latents: &mut [f32],
    ) -> AppleResult<u64> {
        let info = self.get_speech_patches(model, context)?;
        let patches = info
            .admit_reference(samples.len(), latents.len())
            .map_err(|_| AppleRefusal::MalformedStruct("encode_reference"))?;
        let written = self.with_patches(model.0.raw, |engine, device, arena| {
            engine.encode_reference(device, arena, samples)
        })?;
        latents
            .get_mut(..written.len())
            .ok_or(AppleRefusal::OutOfRange)?
            .copy_from_slice(&written);
        Ok(patches)
    }

    /// **Each row's prompt in one packed pass** (`prefill_speech`, ABI 88): both LMs over the rows' prompts into their
    /// seats' blocks, each seat's stream state record charged and its promise made in row order (`records-short` or
    /// `pool_room_short`, `BUSY`, from the first row the pool cannot hold now on); every row answered with its own
    /// status.
    pub(crate) fn prefill_speech(
        &mut self,
        executable: ExecutableHandle,
        workspace: &SeatContextRepr,
        rows: &[SpeechPrefillRow],
    ) -> Result<Vec<SpeechPrefillAnswerRepr>, PrefillRowsFailure> {
        let (model, _) = self
            .encode_model(executable, workspace, GroupFunction::PrefillSpeech)
            .map_err(PrefillRowsFailure::Refused)?;
        // a model that speaks no patches is refused before the rows run; only the rows' own run fails partly
        self.engine_of(model)
            .and_then(crate::platform::PlatformEngine::speech_patches_info)
            .map_err(PrefillRowsFailure::Refused)?;
        self.with_patches(model, |engine, device, arena| {
            engine.prefill_speech(device, arena, rows)
        })
        .map_err(PrefillRowsFailure::Partial)
    }

    /// **One round of seats' next patches** (`step_speech_rows`): each admitted row's samples written into its
    /// destination and answered with its stop flag; every other row answered with its own refusal.
    pub(crate) fn step_speech_rows(
        &mut self,
        executable: ExecutableHandle,
        workspace: &SeatContextRepr,
        rows: &[SpeechStepRow],
        destinations: &mut [&mut [f32]],
    ) -> Result<Vec<SpeechStepAnswerRepr>, PrefillRowsFailure> {
        let (model, _) = self
            .encode_model(executable, workspace, GroupFunction::StepSpeechRows)
            .map_err(PrefillRowsFailure::Refused)?;
        if destinations.len() != rows.len() {
            return Err(PrefillRowsFailure::Refused(AppleRefusal::OutOfRange));
        }
        // a model that speaks no patches is refused before the rows run; only the rows' own run fails partly
        self.engine_of(model)
            .and_then(crate::platform::PlatformEngine::speech_patches_info)
            .map_err(PrefillRowsFailure::Refused)?;
        self.with_patches(model, |engine, device, arena| {
            engine.step_speech_rows(device, arena, rows, destinations)
        })
        .map_err(PrefillRowsFailure::Partial)
    }

    /// Runs `word` on the resident model `raw`'s engine beside its device and its sealed arena.
    fn with_patches<T>(
        &mut self,
        raw: u64,
        word: impl FnOnce(
            &mut crate::platform::PlatformEngine,
            &crate::platform::PlatformDevice,
            &tenta_pool_runtime::weights::StreamArena<crate::platform::PlatformBuffer>,
        ) -> AppleResult<T>,
    ) -> AppleResult<T> {
        let sealed = self
            .models
            .get(&raw)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        let device = &self
            .devices
            .get(&sealed.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?
            .device;
        let engine = &mut self
            .engines
            .get_mut(&raw)
            .ok_or(AppleRefusal::NoEngine(
                "the engine was released inside this call",
            ))?
            .engine;
        word(engine, device, &sealed.arena)
    }
}
