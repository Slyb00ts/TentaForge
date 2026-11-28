// =============================================================================
// File: voice.rs
// Description: ABI 35 group 34 `SpeechSynthesis` on AMD (ADR-0013 amendment of 2026-11-01, TF-P02-082): what a resident Piper voice is (`get_voice`), and one request of phoneme ids turned into mono samples in the caller's destination (`synthesize`), complete on return.
// Example: let table = voice::speech_synthesis_table();
// =============================================================================

//! **A voice is a sealed model with no seat** (`kernels::piper`). Both words carry the model's load
//! context, held to the envelope and device incarnation the voice was sealed under. `synthesize` is
//! new work: a draining backend refuses it before any handle is read. Every rule is admitted before
//! any work — the request against the voice's own answer (ids, scales, the length scale's range),
//! every id inside the alphabet, and a destination of at least `ids × max_frames_per_id × hop`
//! samples — so a refusal has no effect. The request runs under the voice's own lock, not the
//! backend's: a voice speaking does not hold another model's step.

use crate::kernels::piper::{
    AMD_LENGTH_SCALE_MAX, AMD_LENGTH_SCALE_MIN, AMD_VOICE_MAX_IDS, AmdVoiceFacts, KernelWordPast,
};
use crate::plugin::error::{AmdPluginRefusal, device_refusal};
use crate::plugin::{executor, ffi};
use tenta_device::plugin::api::SpeechSynthesisApi;
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ModelHandle, ModelLoadContextRepr, MutSliceRepr, SynthesisRequestRepr, VoiceInfoRepr,
};
use tenta_device::plugin::status::Status;

/// What the voice `facts` describe, as `get_voice` answers it.
pub(crate) fn voice_info(facts: &AmdVoiceFacts) -> VoiceInfoRepr {
    VoiceInfoRepr {
        struct_size: std::mem::size_of::<VoiceInfoRepr>(),
        sample_rate: facts.sample_rate,
        id_count: facts.id_count,
        max_ids: AMD_VOICE_MAX_IDS,
        max_frames_per_id: facts.max_frames_per_id,
        hop: facts.hop,
        max_in_flight: 1,
        working_set_bytes: facts.working_set_bytes,
        noise_scale_default: facts.noise_scale,
        length_scale_default: facts.length_scale,
        noise_w_default: facts.noise_w,
        length_scale_min: AMD_LENGTH_SCALE_MIN,
        length_scale_max: AMD_LENGTH_SCALE_MAX,
        reserved: 0,
    }
}

/// **ABI 35 group 34 `get_voice`** (function 500): what the resident voice is.
extern "C" fn get_voice(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    out: *mut VoiceInfoRepr,
) -> Status {
    core_ffi::guard(|| {
        let Some(context) = ffi::read_in(context) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let answer = executor::backend()
            .word_noted(executor::DeviceNamedBy::Model(model.0.raw), |backend| {
                backend.voice(model, &context, GroupFunction::GetVoice)
            })
            .map(|(_, facts)| voice_info(&facts));
        match answer {
            Ok(info) if ffi::write_out(out, info) => Status::OK,
            Ok(_) => Status::INVALID,
            Err(refusal) => refusal.status(),
        }
    })
}

/// The samples a request of `ids` ids may write: `ids × max_frames_per_id × hop`, or `None` past
/// `u64`.
pub(crate) fn sample_bound(ids: usize, info: &VoiceInfoRepr) -> Option<u64> {
    (ids as u64)
        .checked_mul(u64::from(info.max_frames_per_id))?
        .checked_mul(u64::from(info.hop))
}

/// **A voice's refusal of a request as the plugin's**: the request's own value no kernel word
/// holds (the engine's typed [`KernelWordPast`]) crosses `INVALID` by name with the fixed code
/// `OTHER` ([`AmdPluginRefusal::SpeechInputRefused`]: its sentence says "does not fit", which the
/// word rules read as memory); every other refusal the engine built itself, of the shared input
/// kinds (`InputKinds::InvalidInput`) with no OS error behind it, crosses `INVALID` with the code
/// its words name ([`AmdPluginRefusal::SpeechRefused`]: a program-building sentence such as "a VITS
/// dispatch past the grid's width" keeps its worded `UNSUPPORTED_WIDTH`); a card's error, a
/// driver's `EINVAL` included (an invalid-input kind with its errno behind it, as the shared
/// `refused_before_moving` reads it), crosses as the device error it is (a card's failure is not
/// the room a host word found, so the shared `room_word_class` is not this backend's rule).
pub(crate) fn synthesis_refusal(error: &std::io::Error) -> AmdPluginRefusal {
    if error
        .get_ref()
        .is_some_and(|inner| inner.is::<KernelWordPast>())
    {
        return AmdPluginRefusal::SpeechInputRefused(error.to_string());
    }
    if error.raw_os_error().is_none()
        && tenta_device::plugin::refusal::InputKinds::InvalidInput.names(error.kind())
    {
        AmdPluginRefusal::SpeechRefused(error.to_string())
    } else {
        device_refusal(error)
    }
}

/// **ABI 35 group 34 `synthesize`** (function 501): one request of phoneme ids to mono samples,
/// complete on return.
extern "C" fn synthesize(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    request: *const SynthesisRequestRepr,
    destination: MutSliceRepr<f32>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let (Some(context), Some(request)) = (ffi::read_in(context), ffi::read_in(request)) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        // the backend's lock only for the admission: the voice runs under its own
        let found = executor::backend()
            .word_noted(executor::DeviceNamedBy::Model(model.0.raw), |backend| {
                backend.voice(model, &context, GroupFunction::Synthesize)
            });
        let (voice, facts) = match found {
            Ok(found) => found,
            Err(refusal) => return refusal.status(),
        };
        let info = voice_info(&facts);
        if request.admit(&info).is_err() {
            return refused(model, None, Status::INVALID);
        }
        let Ok(ids) = core_ffi::read_slice(GroupFunction::Synthesize, request.ids) else {
            return refused(model, None, Status::INVALID);
        };
        let Some(bound) = sample_bound(ids.len(), &info) else {
            return refused(model, None, Status::INVALID);
        };
        if ids.iter().any(|id| *id >= info.id_count) {
            return refused(model, None, Status::INVALID);
        }
        let spoken =
            ffi::with_out_values(destination, |samples| -> Result<u64, AmdPluginRefusal> {
                if (samples.len() as u64) < bound {
                    return Err(AmdPluginRefusal::SpeechRefused(
                        "a destination below ids x max_frames_per_id x hop".to_owned(),
                    ));
                }
                let mut voice = voice.lock().map_err(|_| {
                    AmdPluginRefusal::SpeechRefused("the voice was poisoned".to_owned())
                })?;
                voice
                    .synthesize(
                        &ids,
                        [request.noise_scale, request.length_scale, request.noise_w],
                        request.seed,
                        samples,
                    )
                    .map(|written| written as u64)
                    .map_err(|error| synthesis_refusal(&error))
            });
        match spoken {
            Some(Ok(written)) if ffi::write_out(out, written) => Status::OK,
            Some(Ok(_)) => Status::INVALID,
            None => refused(model, None, Status::INVALID),
            Some(Err(refusal)) => refused(model, Some(&refusal), refusal.status()),
        }
    })
}

/// **A request the voice refused after its admission sets the voice's device's record** (ABI 42
/// group 39; the speech route returns the record's text with its `500`): the refusal's own record,
/// or none for a request its description refuses with a bare `INVALID`, noted under the lock the
/// admission took (the voice runs under its own). Answers `status`.
fn refused(model: ModelHandle, refusal: Option<&AmdPluginRefusal>, status: Status) -> Status {
    let mut backend = executor::backend();
    let device = backend.device_named(executor::DeviceNamedBy::Model(model.0.raw));
    match refusal {
        Some(refusal) => backend.note_refusal(device, refusal),
        None => backend.note_no_record(device),
    }
    status
}

/// The two-word speech-synthesis group (ABI 35).
#[must_use]
pub fn speech_synthesis_table() -> SpeechSynthesisApi {
    SpeechSynthesisApi {
        struct_size: std::mem::size_of::<SpeechSynthesisApi>(),
        get_voice: Some(get_voice),
        synthesize: Some(synthesize),
    }
}

/// **A voice's refusals cross by their type and their kind** ([`synthesis_refusal`]): the request's
/// value no kernel word holds by a fixed rule, the engine's program-building refusals by their
/// words, a driver's error as the device's.
#[cfg(test)]
mod synthesis_refusal_tests {
    use super::{KernelWordPast, synthesis_refusal};
    use crate::emitter::vits_program::VitsKernel;
    use crate::kernels::piper::{admit_dispatch, block};
    use crate::plugin::error::AmdPluginRefusal;
    use crate::plugin::reason::record_of;
    use std::io;
    use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
    use tenta_device::plugin::status::Status;

    fn code(refusal: &AmdPluginRefusal) -> u32 {
        record_of(refusal).map_or(Reason::NONE, |record| record.code)
    }

    /// **The kernel-word sentence records `OTHER` and every other engine refusal its worded code**:
    /// "does not fit a kernel word" crosses as `SpeechInputRefused` (`OTHER`, never `MEMORY`), "a VITS
    /// dispatch past the grid's width" and "an argument block past its bytes", raised by the engine's
    /// own checks, as `SpeechRefused` (`UNSUPPORTED_WIDTH` and `OTHER`), all `INVALID`, the sentence
    /// unchanged.
    ///
    /// **Mutation.** Raise `SpeechRefused` for the kernel word (the road before 57a8f9503): its code is
    /// `MEMORY` and the first assertion fails; raise `SpeechInputRefused` for every invalid input (the
    /// road of 57a8f9503): the grid's width records `OTHER` and the second fails.
    #[test]
    fn the_kernel_word_is_fixed_and_a_program_refusal_keeps_its_words() {
        let word = synthesis_refusal(&KernelWordPast::error(4_294_967_296));
        assert_eq!(
            word,
            AmdPluginRefusal::SpeechInputRefused(
                "piper voice: 4294967296 does not fit a kernel word".to_owned()
            )
        );
        assert_eq!(code(&word), Reason::OTHER);
        let args = vec![0_u8; usize::from(VitsKernel::Conv.kernarg_bytes())];
        let grid = synthesis_refusal(
            &admit_dispatch(VitsKernel::Conv, u32::MAX, &args).expect_err("past the grid's width"),
        );
        assert_eq!(
            grid,
            AmdPluginRefusal::SpeechRefused(
                "piper voice: a VITS dispatch past the grid's width".to_owned()
            )
        );
        assert_eq!(code(&grid), Reason::UNSUPPORTED_WIDTH);
        let arguments = synthesis_refusal(
            &block(VitsKernel::Conv, &[0; 64], &[]).expect_err("past the block's bytes"),
        );
        assert!(
            matches!(&arguments, AmdPluginRefusal::SpeechRefused(why)
                if why.ends_with(": an argument block past its bytes")),
            "{arguments:?}"
        );
        assert_eq!(code(&arguments), Reason::OTHER);
        for refusal in [&word, &grid, &arguments] {
            assert_eq!(refusal.status(), Status::INVALID, "{refusal:?}");
        }
    }

    /// **A driver's `EINVAL` is the device's, an engine's invalid input the call's** (the
    /// behaviour change of 2026-11-19): an invalid-input error with an OS error behind it (a scratch
    /// buffer's allocation the driver refused, `ensure`) crosses as the device error, fenced, not as
    /// an unfenced `INVALID`; one the engine built, with no OS error, stays `INVALID`.
    ///
    /// **Mutation.** Classify by the kind alone (the road before): the driver's `EINVAL` crosses as
    /// `SpeechRefused` and the first assertion fails.
    #[test]
    fn a_drivers_einval_is_the_devices_and_an_engines_invalid_input_the_calls() {
        let einval = io::Error::from_raw_os_error(22);
        assert_eq!(einval.kind(), io::ErrorKind::InvalidInput);
        let driver = synthesis_refusal(&einval);
        assert!(matches!(driver, AmdPluginRefusal::Device(_)), "{driver:?}");
        assert_eq!(driver.status(), Status::DEVICE_LOST);
        let engine = synthesis_refusal(&io::Error::new(
            io::ErrorKind::InvalidInput,
            "piper voice: a phoneme sequence this voice does not run",
        ));
        assert_eq!(
            engine,
            AmdPluginRefusal::SpeechRefused(
                "piper voice: a phoneme sequence this voice does not run".to_owned()
            )
        );
        assert_eq!(engine.status(), Status::INVALID);
    }
}
