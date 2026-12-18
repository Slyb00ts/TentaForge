// =============================================================================
// File: speech_patches.rs
// Description: ABI 87 group 51 `SpeechPatches` on NVIDIA (ADR-0013 amendment of 2026-12-17, ADR-0071): what a resident
//              VoxCPM2 is (`get_speech_patches`), a reference's latents (`encode_reference`), a call of seats' prompts
//              (`prefill_speech`, ABI 88) and a round of seats' next patches (`step_speech_rows`), each complete on return.
// Example: let table = speech_patches::speech_patches_table();
// =============================================================================

//! **A speech model is seated** (`crate::voxcpm2`): its two model words carry the model's load context, held to the
//! envelope and device incarnation it was sealed under; its two seat words carry a seat context, as every step word
//! does. Every rule is admitted before any work: a call of prompts and a round against the model's own facts
//! (`admit_speech_prefill_rows`, `admit_speech_rows`) and each call's answer destination, a reference against its patch. The served words are
//! `ServedModel`'s (`serving::speech_patches`).

use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::ffi;
use crate::plugin::model_tables::admitted;
use crate::plugin::models::on_served;
use tenta_device::plugin::api::SpeechPatchesApi;
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ExecutableHandle, ModelHandle, ModelLoadContextRepr, MutSliceRepr, SeatContextRepr, SliceRepr,
    SpeechPatchesInfoRepr, SpeechPrefillAnswerRepr, SpeechPrefillRowRepr, SpeechStepAnswerRepr,
    SpeechStepRow, SpeechStepRowRepr,
};
use tenta_device::plugin::status::Status;

/// The facts of the model `model` names, under its load context.
fn model_info(
    model: ModelHandle,
    context: &ModelLoadContextRepr,
    function: GroupFunction,
) -> NvidiaResult<SpeechPatchesInfoRepr> {
    admitted(function).and_then(|()| {
        on_served(
            function,
            |state| Ok((state.model_served(model, context, function)?, ())),
            |served, ()| served.speech_patches_info(),
        )
    })
}

/// The facts of the model a seat context names.
fn seat_info(
    seat: &SeatContextRepr,
    function: GroupFunction,
) -> NvidiaResult<SpeechPatchesInfoRepr> {
    admitted(function).and_then(|()| {
        on_served(
            function,
            |state| {
                let dev = state.device_of_model(seat.model)?;
                Ok((state.served(&dev, seat, function)?, ()))
            },
            |served, ()| served.speech_patches_info(),
        )
    })
}

/// **ABI 87 group 51 `get_speech_patches`**: what the resident speech model is.
extern "C" fn get_speech_patches(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    out: *mut SpeechPatchesInfoRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Some(context) = ffi::read_in(context) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match model_info(model, &context, GroupFunction::GetSpeechPatches) {
            Ok(info) if ffi::write_out(out, info) => Status::OK,
            Ok(_) => {
                NvidiaRefusal::InvalidCall("SpeechPatchesInfoRepr: the answer cannot be written")
                    .cross()
            }
            Err(refusal) => refusal.cross(),
        }
    })
}

/// **ABI 87 group 51 `encode_reference`**: a reference's samples to latent patches, frame-major; complete on return.
extern "C" fn encode_reference(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    samples: SliceRepr<f32>,
    latents: MutSliceRepr<f32>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let function = GroupFunction::EncodeReference;
        let Some(context) = ffi::read_in(context) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let info = match model_info(model, &context, function) {
            Ok(info) => info,
            Err(refusal) => return refusal.cross(),
        };
        if info.admit_reference(samples.len, latents.len).is_err() {
            return Status::INVALID;
        }
        let Ok(samples) = core_ffi::read_slice(function, samples) else {
            return Status::INVALID;
        };
        let written = ffi::with_out_values(latents, |latents| {
            on_served(
                function,
                |state| Ok((state.model_served(model, &context, function)?, ())),
                |served, ()| served.encode_reference(&samples, latents),
            )
        });
        match written {
            Some(Ok(floats)) if ffi::write_out(out, floats) => Status::OK,
            Some(Ok(_)) | None => Status::INVALID,
            Some(Err(refusal)) => refusal.cross(),
        }
    })
}

/// **ABI 88 group 51 `prefill_speech`**: every row's prompt through both LMs into its seat's blocks of `P`, in row order,
/// each row's answer its own; complete on return. The answers' destination is checked before any effect.
extern "C" fn prefill_speech(
    executable: ExecutableHandle,
    workspace: *const SeatContextRepr,
    rows: SliceRepr<SpeechPrefillRowRepr>,
    answers: MutSliceRepr<SpeechPrefillAnswerRepr>,
) -> Status {
    crate::plugin::reason::word(|| {
        let function = GroupFunction::PrefillSpeech;
        let Some(workspace) = ffi::read_in(workspace) else {
            return Status::INVALID;
        };
        let info = match seat_info(&workspace, function) {
            Ok(info) => info,
            Err(refusal) => return refusal.cross(),
        };
        let Ok(rows) = core_ffi::read_speech_prefill_rows(rows, &info) else {
            return Status::INVALID;
        };
        if !tenta_device::plugin::ffi::can_write_slice(answers, rows.len()) {
            return Status::INVALID;
        }
        let ran = on_served(
            function,
            |state| {
                let dev = state.device_of_model(workspace.model)?;
                state.admit_binding(executable, &workspace)?;
                Ok((state.served(&dev, &workspace, function)?, ()))
            },
            |served, ()| served.prefill_speech(&rows),
        );
        match ran {
            Ok(written) => {
                let copied = ffi::with_out_values(answers, |out| {
                    out.copy_from_slice(&written);
                });
                if copied.is_some() {
                    Status::OK
                } else {
                    Status::INVALID
                }
            }
            Err(refusal) => refusal.cross(),
        }
    })
}

/// **ABI 87 group 51 `step_speech_rows`**: one round of seats' next patches, each row's answer its own; complete on
/// return.
extern "C" fn step_speech_rows(
    executable: ExecutableHandle,
    workspace: *const SeatContextRepr,
    rows: SliceRepr<SpeechStepRowRepr>,
    destinations: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<SpeechStepAnswerRepr>,
) -> Status {
    crate::plugin::reason::word(|| {
        let function = GroupFunction::StepSpeechRows;
        let Some(workspace) = ffi::read_in(workspace) else {
            return Status::INVALID;
        };
        let info = match seat_info(&workspace, function) {
            Ok(info) => info,
            Err(refusal) => return refusal.cross(),
        };
        let Ok(rows) = core_ffi::read_speech_rows(rows, &info) else {
            return Status::INVALID;
        };
        let Ok(destinations) = core_ffi::read_slice(function, destinations) else {
            return Status::INVALID;
        };
        // the answers' destination is checked before any seat moves
        if !tenta_device::plugin::ffi::can_write_slice(answers, rows.len()) {
            return Status::INVALID;
        }
        let inputs: Vec<_> = rows.iter().map(SpeechStepRow::input).collect();
        let Some(ran) = ffi::with_out_rows(&destinations, |words| {
            on_served(
                function,
                |state| {
                    let dev = state.device_of_model(workspace.model)?;
                    state.admit_binding(executable, &workspace)?;
                    Ok((state.served(&dev, &workspace, function)?, ()))
                },
                |served, ()| served.step_speech_rows(&inputs, words),
            )
        }) else {
            return Status::INVALID;
        };
        match ran {
            Ok(written) => {
                let copied = ffi::with_out_values(answers, |out| {
                    out.copy_from_slice(&written);
                });
                if copied.is_some() {
                    Status::OK
                } else {
                    Status::INVALID
                }
            }
            Err(refusal) => refusal.cross(),
        }
    })
}

/// The speech patches group (ABI 87 group 51, ADR-0071): VoxCPM2's engine.
pub(crate) fn speech_patches_table() -> SpeechPatchesApi {
    SpeechPatchesApi {
        struct_size: std::mem::size_of::<SpeechPatchesApi>(),
        get_speech_patches: Some(get_speech_patches),
        encode_reference: Some(encode_reference),
        prefill_speech: Some(prefill_speech),
        step_speech_rows: Some(step_speech_rows),
    }
}
