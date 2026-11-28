// =============================================================================
// File: piper_words.rs
// Description: ABI 35 group 34 `SpeechSynthesis` on the CPU (ADR-0013 amendment of 2026-11-01): what a resident Piper voice is (`get_voice`), and one request of phoneme ids turned into mono samples in the caller's destination (`synthesize`), complete on return.
// Example: let table = piper_words::speech_synthesis_table();
// =============================================================================

//! **A voice is a sealed model with no seat** (`piper_voice`). Both words carry the model's load
//! context, held to the envelope and device incarnation the voice was sealed under. `synthesize` is
//! new work: a draining backend refuses it before any handle is read. Every rule is admitted before
//! any work (the request against the voice's own answer, every id inside the alphabet, a destination
//! of at least `ids x max_frames_per_id x hop` samples), so a refusal has no effect. The request runs
//! on the shared pool without the backend's lock: a voice speaking does not hold another model's step.

use crate::executor;
use crate::ffi;
use crate::piper_voice::{
    CPU_LENGTH_SCALE_MAX, CPU_LENGTH_SCALE_MIN, CPU_VOICE_MAX_IDS, CpuVoiceFacts, RowRequest,
    VOICE_WORKING_BYTES,
};
use tenta_device::plugin::api::{SpeechBatchApi, SpeechSynthesisApi};
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ModelHandle, ModelLoadContextRepr, MutSliceRepr, SYNTHESIS_ROWS_MAX, SliceRepr,
    SynthesisAnswerRepr, SynthesisRequestRepr, VoiceInfoRepr,
};
use tenta_device::plugin::status::Status;

/// What the voice `facts` describe, as `get_voice` answers it.
fn voice_info(facts: &CpuVoiceFacts) -> VoiceInfoRepr {
    VoiceInfoRepr {
        struct_size: std::mem::size_of::<VoiceInfoRepr>(),
        sample_rate: facts.sample_rate,
        id_count: facts.id_count,
        max_ids: CPU_VOICE_MAX_IDS,
        max_frames_per_id: facts.max_frames_per_id,
        hop: facts.hop,
        max_in_flight: 1,
        working_set_bytes: VOICE_WORKING_BYTES,
        noise_scale_default: facts.noise_scale,
        length_scale_default: facts.length_scale,
        noise_w_default: facts.noise_w,
        length_scale_min: CPU_LENGTH_SCALE_MIN,
        length_scale_max: CPU_LENGTH_SCALE_MAX,
        reserved: 0,
    }
}

/// The context of a group 34 word, read and admitted for `function`.
fn load_context(
    context: *const ModelLoadContextRepr,
    function: GroupFunction,
) -> Option<ModelLoadContextRepr> {
    let value = ffi::read_in(context)?;
    value.admit(function).ok()?;
    Some(value)
}

/// **ABI 35 group 34 `get_voice`** (function 500): what the resident voice is.
extern "C" fn get_voice(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    out: *mut VoiceInfoRepr,
) -> Status {
    crate::plugin::word(|| {
        if let Some(status) = crate::plugin::drain_gate(GroupFunction::GetVoice) {
            return status;
        }
        let Some(context) = load_context(context, GroupFunction::GetVoice) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let found = crate::encoder_load::voice_of(
            &executor::backend(),
            model,
            &context,
            GroupFunction::GetVoice,
        );
        match found {
            Ok(voice) if ffi::write_out(out, voice_info(&voice.facts)) => Status::OK,
            Ok(_) => Status::INVALID,
            Err(refusal) => refusal.status(),
        }
    })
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
    crate::plugin::word(|| {
        if let Some(status) = crate::plugin::drain_gate(GroupFunction::Synthesize) {
            return status;
        }
        let Some(context) = load_context(context, GroupFunction::Synthesize) else {
            return Status::INVALID;
        };
        let Some(request) = ffi::read_in(request) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        // the backend's lock only for the admission: the voice runs without it
        let found = crate::encoder_load::voice_of(
            &executor::backend(),
            model,
            &context,
            GroupFunction::Synthesize,
        );
        let voice = match found {
            Ok(voice) => voice,
            Err(refusal) => return refusal.status(),
        };
        let info = voice_info(&voice.facts);
        if request.admit(&info).is_err() {
            return Status::INVALID;
        }
        let Ok(ids) = core_ffi::read_slice(GroupFunction::Synthesize, request.ids) else {
            return Status::INVALID;
        };
        let Some(bound) = info.samples_bound(ids.len()) else {
            return Status::INVALID;
        };
        if ids.iter().any(|id| *id >= info.id_count) {
            return Status::INVALID;
        }
        let spoken = ffi::with_out_values(destination, |samples| {
            if (samples.len() as u64) < bound {
                return Err(Status::INVALID);
            }
            voice
                .synthesize(
                    &ids,
                    [request.noise_scale, request.length_scale, request.noise_w],
                    request.seed,
                    samples,
                )
                .map(|written| written as u64)
                .map_err(|error| synthesis_status(&error))
        });
        match spoken {
            Some(Ok(written)) if ffi::write_out(out, written) => Status::OK,
            Some(Ok(_)) | None => Status::INVALID,
            Some(Err(status)) => status,
        }
    })
}

/// **ABI 43 group 40 `synthesize_rows`** (function 560): up to [`SYNTHESIS_ROWS_MAX`] requests of one voice in one call, run side by side on the pool, each row exactly what
/// `synthesize` makes of it alone, into its own destination with its own answer. The call is refused whole for its own shape (handle, context, row count, the arrays, destinations
/// that overlap); a row the single word would refuse is answered with that status and the others run. Complete on return.
extern "C" fn synthesize_rows(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    requests: SliceRepr<SynthesisRequestRepr>,
    destinations: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<SynthesisAnswerRepr>,
) -> Status {
    crate::plugin::word(|| {
        let function = GroupFunction::SynthesizeRows;
        if let Some(status) = crate::plugin::drain_gate(function) {
            return status;
        }
        let Some(context) = load_context(context, function) else {
            return Status::INVALID;
        };
        // the backend's lock only for the admission: the rows run without it
        let found = crate::encoder_load::voice_of(&executor::backend(), model, &context, function);
        let voice = match found {
            Ok(voice) => voice,
            Err(refusal) => return refusal.status(),
        };
        let info = voice_info(&voice.facts);
        let (Ok(requests), Ok(destinations)) = (
            core_ffi::read_slice(function, requests),
            core_ffi::read_slice(function, destinations),
        ) else {
            return Status::INVALID;
        };
        let count = requests.len();
        if count == 0
            || count > SYNTHESIS_ROWS_MAX
            || destinations.len() != count
            || answers.len != count
        {
            return Status::INVALID;
        }
        // each row admitted as the single word admits it; a refused row is answered, not run
        let mut verdicts: Vec<Result<Vec<u32>, Status>> = Vec::with_capacity(count);
        for (request, destination) in requests.iter().zip(&destinations) {
            let admitted = (|| -> Result<Vec<u32>, Status> {
                request.admit(&info).map_err(|_| Status::INVALID)?;
                let ids = core_ffi::read_slice(GroupFunction::Synthesize, request.ids)
                    .map_err(|_| Status::INVALID)?;
                let bound = info.samples_bound(ids.len()).ok_or(Status::INVALID)?;
                if ids.iter().any(|id| *id >= info.id_count) || (destination.len as u64) < bound {
                    return Err(Status::INVALID);
                }
                Ok(ids)
            })();
            verdicts.push(admitted);
        }
        let spoken = ffi::with_out_rows(&destinations, |rows| {
            // only the admitted rows run, in their order; the others keep their destination untouched
            let mut order = Vec::with_capacity(count);
            let mut batch = Vec::with_capacity(count);
            let mut slots: Vec<&mut [f32]> = Vec::with_capacity(count);
            for (index, (verdict, row)) in verdicts.iter().zip(rows.iter_mut()).enumerate() {
                if let (Ok(ids), Some(request)) = (verdict, requests.get(index)) {
                    order.push(index);
                    batch.push((ids.as_slice(), request));
                    slots.push(&mut **row);
                }
            }
            let rows_in: Vec<RowRequest<'_>> = batch
                .iter()
                .map(|(ids, request)| RowRequest {
                    ids,
                    scales: [request.noise_scale, request.length_scale, request.noise_w],
                    seed: request.seed,
                })
                .collect();
            let results = voice.synthesize_rows(&rows_in, &mut slots);
            let mut written: Vec<Option<std::io::Result<usize>>> =
                (0..count).map(|_| None).collect();
            for (index, result) in order.into_iter().zip(results) {
                if let Some(slot) = written.get_mut(index) {
                    *slot = Some(result);
                }
            }
            written
        });
        let Some(written) = spoken else {
            return Status::INVALID;
        };
        let records: Vec<SynthesisAnswerRepr> = verdicts
            .iter()
            .zip(written)
            .map(|(verdict, result)| match (verdict, result) {
                (Err(status), _) => SynthesisAnswerRepr {
                    written: 0,
                    status: status.0,
                    reserved: 0,
                },
                (Ok(_), Some(Ok(samples))) => SynthesisAnswerRepr {
                    written: samples as u64,
                    status: Status::OK.0,
                    reserved: 0,
                },
                (Ok(_), Some(Err(error))) => SynthesisAnswerRepr {
                    written: 0,
                    status: synthesis_status(&error).0,
                    reserved: 0,
                },
                (Ok(_), None) => SynthesisAnswerRepr {
                    written: 0,
                    status: Status::BUSY.0,
                    reserved: 0,
                },
            })
            .collect();
        match ffi::with_out_values(answers, |out| {
            if out.len() == records.len() {
                out.copy_from_slice(&records);
                true
            } else {
                false
            }
        }) {
            Some(true) => Status::OK,
            _ => Status::INVALID,
        }
    })
}

/// The one-word speech-batch group (ABI 43).
#[must_use]
pub fn speech_batch_table() -> SpeechBatchApi {
    SpeechBatchApi {
        struct_size: std::mem::size_of::<SpeechBatchApi>(),
        synthesize_rows: Some(synthesize_rows),
    }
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

/// **A synthesis's error, answered and recorded** (ADR-0069 step 1; group 39): the shared rule's status
/// (`room_word_class`: the caller's input `INVALID`, every other error the ordinary `BUSY`, named on stderr) and the
/// device's record through the encode word's rule (`plugin::engine_word_refusal`).
///
/// - **The request's own fault** is `INVALID`: an id outside the alphabet, or a request past the voice's working set
///   (recorded `OTHER` with its own sentence, `WorkingBudget::claim`: no retry serves it). Only these of a synthesis
///   are built as the caller's input (`piper_voice::invalid`, which the load uses for a malformed voice artifact).
/// - **Working bytes the system refuses the request** (`piper_voice::probe_room`) are `BUSY` recorded `MEMORY`, which
///   the host waits on. A worker thread that cannot start is no refusal: the rows run on the threads that did.
/// - **A fault that is not the request's** (`piper_voice::fault`: a tensor the voice file lacks, a block the engine
///   does not compute, a row or a destination the plugin's own admission should have made impossible) is `BUSY`
///   recorded `OTHER`: the voice's or the host's defect, never answered as the client's.
///
/// **The batched word's rows write the device's one record in row order**, so after a call the record is its last
/// refused row's while the call itself answers `OK`: a row's reason is its own status, and the record explains at
/// most one of them. A row the word's own admission refuses (a field of the row the host built) is `INVALID` by the
/// ABI's rule for a malformed call and writes no record.
fn synthesis_status(error: &std::io::Error) -> Status {
    let status = crate::plugin::engine_word_refusal(error);
    if status == Status::BUSY {
        eprintln!("CPU voice refusal: {error}");
    }
    status
}
