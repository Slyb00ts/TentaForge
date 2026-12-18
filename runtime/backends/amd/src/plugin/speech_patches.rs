// =============================================================================
// File: speech_patches.rs
// Description: ABI 87/88 group 51 `SpeechPatches` on AMD (ADR-0013 amendments of 2026-12-17 and 2026-12-18, ADR-0071): what a resident VoxCPM2 is (`get_speech_patches`), a reference's latents (`encode_reference`), a call of seats' prompts (`prefill_speech`) and a round of seats' next patches (`step_speech_rows`), each complete on return, on the dense engine's VoxCPM2 program (`kernels::chunk::vox_program`).
// Example: let table = speech_patches::speech_patches_table();
// =============================================================================

//! **A speech model is seated.** Its two model words carry the model's load context, held to the envelope of the device
//! it was sealed on; its two seat words carry a seat context and an executable bound to it, as every step word does.
//! Every rule is admitted before any work: a call of prompts and a round against the model's own facts (the shared
//! `admit_speech_prefill_rows` and `admit_speech_rows`) and each call's answer destination. The pool is the shared
//! rule's (`tenta_pool_runtime::speech_seats::speech_promise`): a prompt is promised its positions and one quantum of
//! patches before it runs, and a seat is topped up before each row to the position its walk writes; a promise the pool
//! cannot make is that row's `BUSY` (a prompt's, and every prompt after it, untried), a row's own refusal its `INVALID`.
//! A seat's stream state is a record of `P` taken at its prompt (a seat lent again without an acquire takes one too)
//! and zeroed by the prompt pass, given back at its release.

use crate::plugin::error::{AmdPluginRefusal, AmdPluginResult, device_refusal};
use crate::plugin::executor;
use crate::plugin::ffi;
use crate::plugin::resident::{LoadedModel, ResidentEngine};
use tenta_device::plugin::api::SpeechPatchesApi;
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ExecutableHandle, ModelHandle, ModelLoadContextRepr, MutSliceRepr, SeatContextRepr, SliceRepr,
    SpeechPatchesInfoRepr, SpeechPrefillAnswerRepr, SpeechPrefillRow, SpeechPrefillRowInput,
    SpeechPrefillRowRepr, SpeechStepAnswerRepr, SpeechStepInput, SpeechStepRow, SpeechStepRowRepr,
    admit_speech_prefill_rows, admit_speech_rows,
};
use tenta_device::plugin::status::Status;
use tenta_pool_runtime::speech_seats::speech_promise;
use tenta_voxcpm2::served::{VoxRequest, frame_major};

/// The refusal of a group 51 word on a model that speaks no patches.
fn not_speech() -> AmdPluginRefusal {
    AmdPluginRefusal::SpeechRefused(
        "the model speaks no patches: group 51 runs a sealed voxcpm2 model".to_owned(),
    )
}

impl LoadedModel {
    /// The dense engine running VoxCPM2's program, or the refusal of a model that speaks no patches.
    fn vox_engine(&mut self) -> AmdPluginResult<&mut crate::kernels::chunk::NativePrefillEngine> {
        match &mut self.engine {
            ResidentEngine::Dense(engine) if engine.vox_info().is_some() => Ok(engine),
            _ => Err(not_speech()),
        }
    }

    /// **`get_speech_patches`**: what the resident speech model is.
    pub(crate) fn speech_patches_info(&self) -> AmdPluginResult<SpeechPatchesInfoRepr> {
        match &self.engine {
            ResidentEngine::Dense(engine) => engine.vox_info().ok_or_else(not_speech),
            _ => Err(not_speech()),
        }
    }

    /// **`encode_reference`**: a reference's samples to latent patches, frame-major, written into `latents`; the patches
    /// written.
    pub(crate) fn encode_reference(
        &mut self,
        samples: &[f32],
        latents: &mut [f32],
    ) -> AmdPluginResult<u64> {
        let info = self.speech_patches_info()?;
        let patches = info
            .admit_reference(samples.len(), latents.len())
            .map_err(|_| {
                AmdPluginRefusal::MalformedStepPayload(
                    "a reference of no whole patch, or a short destination",
                )
            })?;
        let encoded = self
            .vox_engine()?
            .vox_encode_reference(samples)
            .map_err(|error| device_refusal(&error))?;
        let into = usize::try_from(patches)
            .ok()
            .and_then(|patches| patches.checked_mul(info.patch_floats()))
            .filter(|floats| *floats == encoded.len())
            .and_then(|floats| latents.get_mut(..floats))
            .ok_or(AmdPluginRefusal::MalformedStepPayload(
                "a reference's latents of another length",
            ))?;
        into.copy_from_slice(&encoded);
        Ok(patches)
    }

    /// **Promises `slot` the positions its next word writes**: a shortfall is the pool's `BUSY` naming the bytes of the
    /// blocks it lacks, nothing kept promised past what stood.
    fn promise_speech(&mut self, slot: u32, positions: usize) -> AmdPluginResult<()> {
        let block = self.vox_engine()?.vox_block_bytes();
        match self.reserve_seat(slot, positions as u64)? {
            None => Ok(()),
            Some((wanted, room)) => Err(AmdPluginRefusal::PoolRoomShort(format!(
                "a speech seat's {positions} positions: {wanted} blocks asked, {room} free bytes_short={}",
                (wanted.saturating_sub(room).max(1) as u64).saturating_mul(block)
            ))),
        }
    }

    /// **Gives `slot`'s request, record and promise back** (a prompt that did not stand).
    fn drop_speech(&mut self, slot: u32) {
        if let Ok(engine) = self.vox_engine() {
            let _ = engine.vox_release(slot as usize);
        }
        let _ = self.reserve_seat(slot, 0);
    }

    /// **One row of `prefill_speech` up to its pass**: seat `slot` admitted (a seat that holds positions is `INVALID`,
    /// never `BUSY`), its prompt held to the program, its record taken (a budget that cannot back it is `BUSY`
    /// `records-short`), and its prompt and one quantum of patches promised.
    fn seat_speech_prompt(&mut self, slot: u32, request: &VoxRequest) -> AmdPluginResult<()> {
        let seat = self.seat_of(slot)?.index();
        self.admit_not_pending(slot)?;
        self.ensure_seat(slot)?;
        {
            let engine = self.vox_engine()?;
            if engine.vox_seat(seat).is_some()
                || engine.held_blocks(crate::kernels::chunk::Seat::admitted(seat)) > 0
            {
                return Err(AmdPluginRefusal::MalformedStepPayload(
                    "a speech seat that already holds positions",
                ));
            }
            engine.vox_admit_prompt(seat, request).map_err(|error| {
                AmdPluginRefusal::SpeechRefused(format!(
                    "a speech prompt the program refuses: {error}"
                ))
            })?;
            let record = engine.vox_record_bytes();
            if let Err(error) = engine.vox_take_record(seat) {
                return Err(match error.kind() {
                    std::io::ErrorKind::OutOfMemory | std::io::ErrorKind::ResourceBusy => {
                        AmdPluginRefusal::RecordsShort {
                            bytes: record,
                            need: "state",
                        }
                    }
                    _ => device_refusal(&error),
                });
            }
        }
        let positions = request.prompt.positions.len();
        if let Err(refusal) = self.promise_speech(
            slot,
            speech_promise(positions, 0, request.max_patches as usize),
        ) {
            self.drop_speech(slot);
            return Err(refusal);
        }
        Ok(())
    }

    /// **`prefill_speech`** (ABI 88): each row's seat run over its prompt, the rows' answers in row order. The call's
    /// shape is admitted whole first; the seats are then promised in row order (a row the pool cannot promise now
    /// answers `BUSY` and so does every row after it, untried; a row's own refusal is the row's), and the promised
    /// seats' prompts run as one call of the program's passes, each seat's state bit for bit its row's alone. A device
    /// failure is the call's `PARTIAL`, every seat the call promised given back.
    pub(crate) fn prefill_speech(
        &mut self,
        rows: &[SpeechPrefillRow],
    ) -> AmdPluginResult<Vec<SpeechPrefillAnswerRepr>> {
        let info = self.speech_patches_info()?;
        let inputs: Vec<SpeechPrefillRowInput<'_>> =
            rows.iter().map(SpeechPrefillRow::input).collect();
        admit_speech_prefill_rows(&info, &inputs).map_err(|_| {
            AmdPluginRefusal::MalformedStepPayload("a call of prompts this model's facts refuse")
        })?;
        let answer = |status: Status| SpeechPrefillAnswerRepr {
            status: status.0,
            reserved: 0,
        };
        let requests: Vec<VoxRequest> = rows
            .iter()
            .map(|row| VoxRequest::of_wire(&row.prompt))
            .collect();
        let mut answers = Vec::with_capacity(rows.len());
        let mut seated: Vec<(u32, usize)> = Vec::new();
        let mut busy = false;
        for (at, row) in rows.iter().enumerate() {
            if busy {
                answers.push(answer(Status::BUSY));
                continue;
            }
            match self.seat_speech_prompt(row.slot, &requests[at]) {
                Ok(()) => {
                    seated.push((row.slot, at));
                    answers.push(answer(Status::OK));
                }
                Err(refusal) => {
                    let status = refusal.status();
                    eprintln!(
                        "tenta-backend-amd speech prompt of seat {} refused: {refusal}",
                        row.slot
                    );
                    busy = status == Status::BUSY;
                    answers.push(answer(if busy { Status::BUSY } else { Status::INVALID }));
                }
            }
        }
        if seated.is_empty() {
            return Ok(answers);
        }
        let pass: Vec<(usize, &VoxRequest)> = seated
            .iter()
            .map(|&(slot, at)| (slot as usize, &requests[at]))
            .collect();
        let ran = self.vox_engine()?.vox_prefill(&pass);
        if let Err(error) = ran {
            for &(slot, _) in &seated {
                self.drop_speech(slot);
            }
            return Err(AmdPluginRefusal::PrefillRowsPartial(format!(
                "prefill_speech: the device failed after the rows began ({error})"
            )));
        }
        Ok(answers)
    }

    /// **`step_speech_rows`**: each admitted row's samples written into its destination and answered with its stop flag;
    /// a row naming a seat that does not speak that patch is its own `INVALID`, a row the pool cannot top up its own
    /// `BUSY`, both before any work. A device error after the rows began is the call's (`PARTIAL`).
    pub(crate) fn step_speech_rows(
        &mut self,
        rows: &[SpeechStepInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> AmdPluginResult<Vec<SpeechStepAnswerRepr>> {
        let info = self.speech_patches_info()?;
        let lengths: Vec<usize> = destinations.iter().map(|row| row.len()).collect();
        admit_speech_rows(&info, rows, &lengths).map_err(|_| {
            AmdPluginRefusal::MalformedStepPayload("a call of rows this model's facts refuse")
        })?;
        let refused = |status: Status| SpeechStepAnswerRepr {
            samples: 0,
            stop: 0,
            status: status.0,
        };
        let (latent, frames) = (info.latent_width as usize, info.patch_frames as usize);
        let mut answers = vec![refused(Status::INVALID); rows.len()];
        let mut chosen: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(rows.len());
        for (at, row) in rows.iter().enumerate() {
            let Ok(seat) = self.seat_of(row.slot).map(|seat| seat.index()) else {
                continue;
            };
            if self.admit_not_pending(row.slot).is_err() {
                continue;
            }
            let Some(promise) = self
                .vox_engine()?
                .vox_seat(seat)
                .filter(|standing| standing.patch == row.patch && !standing.done)
                .map(crate::kernels::voxcpm2::VoxSeat::next_promise)
            else {
                continue;
            };
            let Some(noise) = frame_major(row.noise, latent, frames) else {
                continue;
            };
            if let Err(refusal) = self.promise_speech(row.slot, promise) {
                eprintln!(
                    "tenta-backend-amd speech row of seat {} refused: {refusal}",
                    row.slot
                );
                answers[at] = refused(refusal.status());
                continue;
            }
            chosen.push((at, seat, noise));
        }
        if chosen.is_empty() {
            return Ok(answers);
        }
        let round: Vec<crate::kernels::voxcpm2::VoxRow<'_>> = chosen
            .iter()
            .map(|(_, seat, noise)| crate::kernels::voxcpm2::VoxRow { seat: *seat, noise })
            .collect();
        let patches = self.vox_engine()?.vox_round(&round).map_err(|error| {
            AmdPluginRefusal::PrefillRowsPartial(format!(
                "step_speech_rows: the device failed after the rows began ({error})"
            ))
        })?;
        for ((at, _, _), patch) in chosen.iter().zip(patches) {
            // **a row with no number** (ABI 89): its seat ended in the round, and none of its samples is written
            if patch.holds_no_number() {
                answers[*at] = SpeechStepAnswerRepr::NO_NUMBER;
                continue;
            }
            let written = destinations
                .get_mut(*at)
                .and_then(|destination| destination.get_mut(..patch.samples.len()))
                .ok_or(AmdPluginRefusal::MalformedStepPayload(
                    "a destination shorter than its patch",
                ))?;
            written.copy_from_slice(&patch.samples);
            answers[*at] = SpeechStepAnswerRepr {
                samples: patch.samples.len() as u64,
                stop: u32::from(patch.stop),
                status: Status::OK.0,
            };
        }
        Ok(answers)
    }
}

/// The facts of the model `model` names, under its load context.
fn model_info(
    model: ModelHandle,
    context: &ModelLoadContextRepr,
    function: GroupFunction,
) -> AmdPluginResult<SpeechPatchesInfoRepr> {
    let (answer, _guard) = executor::step_unlocked(
        model.0.raw,
        |backend| backend.admit_speech_model(model, context, function),
        |loaded| loaded.speech_patches_info(),
    );
    answer
}

/// The facts of the model a seat context names.
fn seat_info(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    function: GroupFunction,
) -> AmdPluginResult<SpeechPatchesInfoRepr> {
    let (answer, _guard) = executor::step_unlocked(
        seat.model.0.raw,
        |backend| backend.admit_speech_seat(executable, seat, function),
        |loaded| loaded.speech_patches_info(),
    );
    answer
}

/// **ABI 87 group 51 `get_speech_patches`**: what the resident speech model is.
extern "C" fn get_speech_patches(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    out: *mut SpeechPatchesInfoRepr,
) -> Status {
    core_ffi::guard(|| {
        let Some(context) = ffi::read_in(context) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match model_info(model, &context, GroupFunction::GetSpeechPatches) {
            Ok(info) if ffi::write_out(out, info) => Status::OK,
            Ok(_) => Status::INVALID,
            Err(refusal) => refusal.status(),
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
    core_ffi::guard(|| {
        let function = GroupFunction::EncodeReference;
        let Some(context) = ffi::read_in(context) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let info = match model_info(model, &context, function) {
            Ok(info) => info,
            Err(refusal) => return refusal.status(),
        };
        if info.admit_reference(samples.len, latents.len).is_err() {
            return Status::INVALID;
        }
        let Ok(samples) = core_ffi::read_slice(function, samples) else {
            return Status::INVALID;
        };
        let written = ffi::with_out_values(latents, |latents| {
            executor::step_unlocked(
                model.0.raw,
                |backend| backend.admit_speech_model(model, &context, function),
                |loaded| loaded.encode_reference(&samples, latents),
            )
            .0
        });
        match written {
            Some(Ok(patches)) if ffi::write_out(out, patches) => Status::OK,
            Some(Ok(_)) | None => Status::INVALID,
            Some(Err(refusal)) => refusal.status(),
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
    core_ffi::guard(|| {
        let function = GroupFunction::PrefillSpeech;
        let Some(workspace) = ffi::read_in(workspace) else {
            return Status::INVALID;
        };
        let info = match seat_info(executable, &workspace, function) {
            Ok(info) => info,
            Err(refusal) => return refusal.status(),
        };
        let Ok(rows) = core_ffi::read_speech_prefill_rows(rows, &info) else {
            return Status::INVALID;
        };
        if !core_ffi::can_write_slice(answers, rows.len()) {
            return Status::INVALID;
        }
        let (ran, _guard) = executor::step_unlocked(
            workspace.model.0.raw,
            |backend| backend.admit_speech_seat(executable, &workspace, function),
            |loaded| loaded.prefill_speech(&rows),
        );
        match ran {
            Ok(written) => {
                if ffi::with_out_values(answers, |out| out.copy_from_slice(&written)).is_some() {
                    Status::OK
                } else {
                    Status::INVALID
                }
            }
            Err(refusal) => refusal.status(),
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
    core_ffi::guard(|| {
        let function = GroupFunction::StepSpeechRows;
        let Some(workspace) = ffi::read_in(workspace) else {
            return Status::INVALID;
        };
        let info = match seat_info(executable, &workspace, function) {
            Ok(info) => info,
            Err(refusal) => return refusal.status(),
        };
        let Ok(rows) = core_ffi::read_speech_rows(rows, &info) else {
            return Status::INVALID;
        };
        let Ok(destinations) = core_ffi::read_slice(function, destinations) else {
            return Status::INVALID;
        };
        // the answers' destination is checked before any seat moves
        if !core_ffi::can_write_slice(answers, rows.len()) {
            return Status::INVALID;
        }
        let inputs: Vec<SpeechStepInput<'_>> = rows.iter().map(SpeechStepRow::input).collect();
        let Some(ran) = ffi::with_out_rows(&destinations, |words| {
            executor::step_unlocked(
                workspace.model.0.raw,
                |backend| backend.admit_speech_seat(executable, &workspace, function),
                |loaded| loaded.step_speech_rows(&inputs, words),
            )
            .0
        }) else {
            return Status::INVALID;
        };
        match ran {
            Ok(written) => {
                if ffi::with_out_values(answers, |out| out.copy_from_slice(&written)).is_some() {
                    Status::OK
                } else {
                    Status::INVALID
                }
            }
            Err(refusal) => refusal.status(),
        }
    })
}

/// The speech patches group (ABI 87/88 group 51, ADR-0071): VoxCPM2 on the dense engine.
pub(crate) fn speech_patches_table() -> SpeechPatchesApi {
    SpeechPatchesApi {
        struct_size: std::mem::size_of::<SpeechPatchesApi>(),
        get_speech_patches: Some(get_speech_patches),
        encode_reference: Some(encode_reference),
        prefill_speech: Some(prefill_speech),
        step_speech_rows: Some(step_speech_rows),
    }
}
