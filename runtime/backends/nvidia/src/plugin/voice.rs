// =============================================================================
// File: voice.rs
// Description: ABI 35 group 34 `SpeechSynthesis` on NVIDIA (ADR-0013 amendment of 2026-11-01, TF-P02-082): what a resident
//              Piper voice is (`get_voice`), and one request of phoneme ids turned into mono samples in the caller's
//              destination (`synthesize`), complete on return.
// Example: let table = voice::speech_synthesis_table();
// =============================================================================

//! **A voice is a sealed model with no seat** (`crate::piper`). Both words carry the model's load context, held to the
//! envelope and device incarnation the voice was sealed under. `synthesize` is new work: a draining backend refuses it
//! before any handle is read. Every rule is admitted before any work: the request against the voice's own answer (ids,
//! scales, the length scale's range), every id inside the alphabet, and a destination of at least `ids x
//! max_frames_per_id x hop` samples; a refusal has no effect.

use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::ffi;
use crate::plugin::model_tables::admitted;
use crate::plugin::models::models;
use tenta_device::plugin::api::SpeechSynthesisApi;
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ModelHandle, ModelLoadContextRepr, MutSliceRepr, SynthesisRequestRepr, VoiceInfoRepr,
};
use tenta_device::plugin::status::Status;

/// What the voice `facts` describe, as `get_voice` answers it.
pub(crate) fn voice_info(facts: &crate::piper::NvidiaVoiceFacts) -> VoiceInfoRepr {
    VoiceInfoRepr {
        struct_size: std::mem::size_of::<VoiceInfoRepr>(),
        sample_rate: facts.sample_rate,
        id_count: facts.id_count,
        max_ids: crate::piper::NVIDIA_VOICE_MAX_IDS,
        max_frames_per_id: facts.max_frames_per_id,
        hop: facts.hop,
        max_in_flight: 1,
        working_set_bytes: facts.working_set_bytes,
        noise_scale_default: facts.noise_scale,
        length_scale_default: facts.length_scale,
        noise_w_default: facts.noise_w,
        length_scale_min: crate::piper::NVIDIA_LENGTH_SCALE_MIN,
        length_scale_max: crate::piper::NVIDIA_LENGTH_SCALE_MAX,
        reserved: 0,
    }
}

/// **ABI 35 group 34 `get_voice`**: what the resident voice is.
extern "C" fn get_voice(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    out: *mut VoiceInfoRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Some(context) = ffi::read_in(context) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let answer = admitted(GroupFunction::GetVoice).and_then(|()| {
            models()
                .voice(model, &context, GroupFunction::GetVoice)
                .map(|(_, facts)| voice_info(&facts))
        });
        match answer {
            Ok(info) if ffi::write_out(out, info) => Status::OK,
            // the voice was found and its device named: the caller's error is noted, so the record is this word's
            // (NONE), not an earlier word's
            Ok(_) => {
                NvidiaRefusal::InvalidCall("VoiceInfoRepr: the answer cannot be written").cross()
            }
            Err(refusal) => refusal.cross(),
        }
    })
}

/// The samples a request of `ids` ids may write: `ids x max_frames_per_id x hop`, or `None` past `u64`.
fn sample_bound(ids: usize, info: &VoiceInfoRepr) -> Option<u64> {
    (ids as u64)
        .checked_mul(u64::from(info.max_frames_per_id))?
        .checked_mul(u64::from(info.hop))
}

/// **ABI 35 group 34 `synthesize`**: one request of phoneme ids to mono samples, complete on return.
extern "C" fn synthesize(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    request: *const SynthesisRequestRepr,
    destination: MutSliceRepr<f32>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| synthesize_word(model, context, request, destination, out))
}

/// [`synthesize`]'s body: every refusal after the voice is found is the voice's device's, with its own record, so a
/// client never reads an earlier word's sentence beside this word's status.
fn synthesize_word(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    request: *const SynthesisRequestRepr,
    destination: MutSliceRepr<f32>,
    out: *mut u64,
) -> Status {
    {
        // new work: a draining backend refuses it before any handle is read
        if let Err(refusal) = admitted(GroupFunction::Synthesize) {
            return refusal.cross();
        }
        let (Some(context), Some(request)) = (ffi::read_in(context), ffi::read_in(request)) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let (voice, facts) = match models().voice(model, &context, GroupFunction::Synthesize) {
            Ok(found) => found,
            Err(refusal) => return refusal.cross(),
        };
        let info = voice_info(&facts);
        // the request's own bounds: the caller's input, each with its sentence
        let input = |sentence: &str| NvidiaRefusal::SpeechInputRefused(sentence.to_owned()).cross();
        if request.admit(&info).is_err() {
            return input(
                "voice_request_refused: the request is not one this voice's description admits",
            );
        }
        let Ok(ids) = core_ffi::read_slice(GroupFunction::Synthesize, request.ids) else {
            return input("voice_request_refused: the request's ids cannot be read");
        };
        let Some(bound) = sample_bound(ids.len(), &info) else {
            return input(
                "voice_request_refused: ids x max_frames_per_id x hop is past a 64-bit count",
            );
        };
        if ids.iter().any(|id| *id >= info.id_count) {
            return input("voice_request_refused: an id past the voice's alphabet");
        }
        let spoken = ffi::with_out_values(destination, |samples| -> NvidiaResult<u64> {
            if (samples.len() as u64) < bound {
                return Err(NvidiaRefusal::SpeechInputRefused(
                    "voice_request_refused: a destination below ids x max_frames_per_id x hop"
                        .to_owned(),
                ));
            }
            let mut voice = voice.lock().map_err(|_| NvidiaRefusal::Driver {
                call: "synthesize",
                code: -1,
            })?;
            voice
                .synthesize(
                    &ids,
                    [request.noise_scale, request.length_scale, request.noise_w],
                    request.seed,
                    samples,
                )
                .map(|written| written as u64)
                .map_err(|error| {
                    if let Some(refusal) = crate::piper::input_refusal(&error) {
                        return refusal;
                    }
                    // the card had no memory for the run's scratch: its room, not its state
                    if let Some(refusal) = crate::piper::room_refusal(&error) {
                        eprintln!("tenta-backend-nvidia synthesize: {refusal}");
                        return refusal;
                    }
                    eprintln!("tenta-backend-nvidia synthesize: {error:?}");
                    NvidiaRefusal::Driver {
                        call: "synthesize",
                        code: -1,
                    }
                })
        });
        match spoken {
            Some(Ok(written)) if ffi::write_out(out, written) => Status::OK,
            Some(Ok(_)) => input("voice_request_refused: the answer's count cannot be written"),
            None => input("voice_request_refused: the destination cannot be written"),
            Some(Err(refusal)) => refusal.cross(),
        }
    }
}

/// The two-word speech-synthesis group (ABI 35).
pub(crate) fn speech_synthesis_table() -> SpeechSynthesisApi {
    SpeechSynthesisApi {
        struct_size: std::mem::size_of::<SpeechSynthesisApi>(),
        get_voice: Some(get_voice),
        synthesize: Some(synthesize),
    }
}
