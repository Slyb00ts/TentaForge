// =============================================================================
// File: patch_model.rs
// Description: A resident speech model that speaks a patch a step (ABI 87 group 51, ADR-0071) behind the speech route: text to ids on the host, every waiting prompt one row of one prefill_speech call (ABI 88), every live request's next patch one row of one step_speech_rows call, the samples to a WAVE file or raw PCM.
// Example: let mut model = PatchSpeechModel::new("voxcpm2", speaker, Box::new(|text, _| ids_of(text)));
// =============================================================================

//! **The host half of a patch-speaking model**, the same for every backend. Requests are seated in arrival order: every
//! waiting request that takes a seat id and fits the call's positions (`max_prompt_positions`, all rows together) has
//! its prompt run in one packed call between two rounds (`prefill_speech`, ABI 88: a seat's state bit for bit its row's
//! alone), and from then on its next patch is one row of the round, every live request's row in one call
//! (`step_speech_rows`, at most [`SPEECH_STEP_MAX_ROWS`] rows). A long prompt is not cut: one packed call holds at most
//! one call's positions, the most a lone prompt ever held, and a round runs between two calls. The seat's memory is the
//! device's pool `P` (ADR-0071 §4): the seats are promised in row order, and a prompt the pool cannot promise now is the
//! ordinary `BUSY` (with every row behind it) and the request waits at the head of the queue, nothing held, until a
//! request ends; a row whose top-up the pool cannot give
//! now waits a round; a round in which every row waits gives the youngest request's seat back and seats it again later
//! from its first patch, the same bits, since a request's patches are a function of its prompt, its seed and its own
//! patch index alone. A request the pool cannot hold even alone is refused.
//!
//! [`SpeakPatches`] is the one place that reaches the backend, so this module names no backend and no session.

use std::collections::VecDeque;

use tenta_device::plugin::Status;
use tenta_device::plugin::error::PluginRefusal;
use tenta_device::plugin::repr::{
    SPEECH_POSITION_AUDIO, SPEECH_POSITION_TEXT, SPEECH_STEP_MAX_ROWS, SpeechFlowStepRepr,
    SpeechPatchesInfoRepr, SpeechPositionRepr, SpeechPrefillAnswerRepr, SpeechPrefillInput,
    SpeechPrefillRowInput, SpeechStepAnswerRepr, SpeechStepInput,
};
use tenta_tts::voxcpm2::flow;

use crate::error::{ServingRefusal, ServingResult, SpeechCode};
use crate::speech_route::{
    OwnedVoiceRequest, SpeechAnswer, SpeechModel, SpeechRequest, VoiceAnswer, VoiceRequest,
};

/// **The words of a seated speech model** (ABI 87 group 51 and the seat lifecycle), as the road that loaded it reaches
/// them.
pub trait SpeakPatches {
    /// What the model is (`get_speech_patches`, asked once at the load).
    fn info(&self) -> &SpeechPatchesInfoRepr;

    /// The seat ids the model was cut for.
    fn seats(&self) -> usize;

    /// **A reference recording's latent patches** (`encode_reference`): `samples` whole patches at the model's
    /// reference rate, `latents` their patches frame-major; answers the patch count. The default clones no voice.
    ///
    /// # Errors
    ///
    /// The backend's refusal; the default's that the model clones no voice.
    fn encode(&mut self, samples: &[f32], latents: &mut [f32]) -> ServingResult<u64> {
        let _ = (samples, latents);
        Err(ServingRefusal::Speech {
            code: SpeechCode::InputInvalid,
        })
    }

    /// **Takes a seat id** (`acquire_seat`), `None` where every id is taken.
    ///
    /// # Errors
    ///
    /// The backend's refusal.
    fn acquire(&mut self) -> ServingResult<Option<u32>>;

    /// **Runs each row's prompt in one call** (`prefill_speech`, ABI 88), one answer a row. A row's `BUSY` is the
    /// pool's: its seat holds nothing, every row after it is `BUSY` too, and the same prompts may run later.
    ///
    /// # Errors
    ///
    /// The backend's refusal of the call; a `PARTIAL` one leaves every named seat to be given back.
    fn prefill(
        &mut self,
        rows: &[SpeechPrefillRowInput<'_>],
    ) -> Result<Vec<SpeechPrefillAnswerRepr>, PluginRefusal>;

    /// **Every row's next patch** (`step_speech_rows`), each row's samples into its destination.
    ///
    /// # Errors
    ///
    /// The backend's refusal of the call; a `PARTIAL` one leaves every named seat to be given back.
    fn step(
        &mut self,
        rows: &[SpeechStepInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> Result<Vec<SpeechStepAnswerRepr>, PluginRefusal>;

    /// **Gives a seat back whole** (`retire_seat`): its blocks, its record and its id.
    ///
    /// # Errors
    ///
    /// The backend's refusal.
    fn retire(&mut self, slot: u32) -> ServingResult<()>;
}

/// **A model's `encode_reference`** as the road that loaded it reaches it (a model word, beside the executor's seat
/// words): `(samples, latents)` to the patch count.
pub type ReferenceEncoder<'a> = Box<dyn FnMut(&[f32], &mut [f32]) -> ServingResult<u64> + 'a>;

/// **The words over the serving executor** (`ModelStepExecutor`): the seat lifecycle's acquire and retire and group 51's
/// prompt and rows, every backend's road alike, and the model's reference encoder where the road gives one; the model's
/// facts are asked once by the road that loaded it.
pub struct ExecutorPatches<'a, E> {
    executor: E,
    info: SpeechPatchesInfoRepr,
    seats: usize,
    encoder: Option<ReferenceEncoder<'a>>,
}

impl<'a, E: crate::execute::ModelStepExecutor> ExecutorPatches<'a, E> {
    /// The words of the model `info` describes, cut for `seats` seat ids, over `executor`.
    #[must_use]
    pub fn new(executor: E, info: SpeechPatchesInfoRepr, seats: usize) -> Self {
        Self {
            executor,
            info,
            seats,
            encoder: None,
        }
    }

    /// The same words, a reference recording encoded by `encoder`.
    #[must_use]
    pub fn with_encoder(mut self, encoder: ReferenceEncoder<'a>) -> Self {
        self.encoder = Some(encoder);
        self
    }
}

impl<E: crate::execute::ModelStepExecutor> SpeakPatches for ExecutorPatches<'_, E> {
    fn info(&self) -> &SpeechPatchesInfoRepr {
        &self.info
    }

    fn encode(&mut self, samples: &[f32], latents: &mut [f32]) -> ServingResult<u64> {
        match self.encoder.as_mut() {
            Some(encoder) => encoder(samples, latents),
            None => Err(ServingRefusal::Speech {
                code: SpeechCode::InputInvalid,
            }),
        }
    }

    fn seats(&self) -> usize {
        self.seats
    }

    fn acquire(&mut self) -> ServingResult<Option<u32>> {
        match self.executor.acquire_seat() {
            Ok(slot) => Ok(Some(slot.get())),
            // every id is taken: the request waits for one, nothing was held
            Err(ServingRefusal::SeatPoolExhausted { .. }) => Ok(None),
            Err(refusal) => Err(refusal),
        }
    }

    fn prefill(
        &mut self,
        rows: &[SpeechPrefillRowInput<'_>],
    ) -> Result<Vec<SpeechPrefillAnswerRepr>, PluginRefusal> {
        self.executor.prefill_speech(rows)
    }

    fn step(
        &mut self,
        rows: &[SpeechStepInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> Result<Vec<SpeechStepAnswerRepr>, PluginRefusal> {
        self.executor.step_speech_rows(rows, destinations)
    }

    fn retire(&mut self, slot: u32) -> ServingResult<()> {
        // the device's release first: it gives back the seat's blocks, promise and record on every seat, the
        // workspace's anchor too, whose retire stays on this side (the executor keeps the anchor acquired)
        let slot = tenta_executor::slot::RequestSlotId::new(slot);
        self.executor.release_seat(slot)?;
        self.executor.retire_seat(slot)
    }
}

/// **A request's text as the model's ids**: the road's normaliser and tokenizer, given the text and the request's
/// language (`None`: the model's own).
pub type TextIds = Box<dyn Fn(&str, Option<&str>) -> ServingResult<Vec<u32>>>;

/// A request ready to seat: its prompt, its flow and how it is answered.
#[derive(Clone, Debug)]
struct Prepared {
    positions: Vec<SpeechPositionRepr>,
    /// The reference's latent patches its audio positions name, frame-major (none without a reference).
    latents: Vec<f32>,
    flow: Vec<SpeechFlowStepRepr>,
    cfg: f32,
    min_patches: u32,
    max_patches: u32,
    seed: u64,
    raw_pcm: bool,
    /// Whether its audio is handed out a patch at a time as it is spoken.
    stream: bool,
    /// The patches already handed out: a request seated again speaks them again, the same bits, and hands out none of
    /// them twice.
    sent: u32,
}

/// A request on a seat.
struct Live {
    tag: usize,
    slot: u32,
    patch: u32,
    /// Its samples, kept for the whole answer (none for a streamed request).
    samples: Vec<f32>,
    /// How many samples it has spoken.
    spoken: u64,
    prepared: Prepared,
}

/// **What one packed prompt call left** ([`SpeakPatches`]'s intake).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seating {
    /// Nothing waits on the pool: every row named was seated or ended.
    Done,
    /// A row behind the head waits on the pool, with every row after it.
    Waits,
    /// The head waits on the pool beside other rows: it is offered again alone.
    HeadWaitsInCompany,
}

impl Seating {
    /// The head of a call of `rows` rows waits on the pool.
    const fn waits(rows: usize) -> Self {
        if rows > 1 {
            Self::HeadWaitsInCompany
        } else {
            Self::Waits
        }
    }
}

/// A request waiting for a seat.
struct Waiting {
    tag: usize,
    prepared: Prepared,
}

/// **A resident patch-speaking model behind the speech route.**
pub struct PatchSpeechModel<P> {
    name: String,
    speaker: P,
    text_ids: TextIds,
    license: Option<&'static str>,
    seed: u64,
}

impl<P: SpeakPatches> PatchSpeechModel<P> {
    /// A model served as `name`, reached through `speaker`, its texts read by `text_ids`.
    #[must_use]
    pub fn new(name: &str, speaker: P, text_ids: TextIds, license: Option<&'static str>) -> Self {
        Self {
            name: name.to_owned(),
            speaker,
            text_ids,
            license,
            seed: 0,
        }
    }

    /// The words it speaks through.
    pub const fn speaker_mut(&mut self) -> &mut P {
        &mut self.speaker
    }

    /// **A request's prompt and flow**: the text's ids closed by the audio start, the flow of the request's steps (the
    /// model's default where it names none), the model's guidance and least patches, and as many patches as the seat's
    /// positions leave.
    fn prepare(&mut self, request: &VoiceRequest<'_>) -> ServingResult<Prepared> {
        let invalid = || ServingRefusal::Speech {
            code: SpeechCode::InputInvalid,
        };
        let info = *self.speaker.info();
        let text = request
            .input
            .filter(|text| !text.trim().is_empty())
            .ok_or_else(invalid)?;
        let ids = (self.text_ids)(text, request.language)?;
        let latents = match request.reference {
            Some(recording) => self.reference_latents(recording)?,
            None => Vec::new(),
        };
        let text_at = |value| SpeechPositionRepr {
            kind: SPEECH_POSITION_TEXT,
            value,
        };
        // upstream's reference layout: the reference start, its patches, the reference end, then the text
        let mut positions = Vec::new();
        if !latents.is_empty() {
            let patches = latents.len() / info.patch_floats().max(1);
            positions.push(text_at(info.ref_start));
            positions.extend((0..patches).map(|patch| SpeechPositionRepr {
                kind: SPEECH_POSITION_AUDIO,
                value: u32::try_from(patch).unwrap_or(u32::MAX),
            }));
            positions.push(text_at(info.ref_end));
        }
        positions.extend(ids.iter().map(|&value| text_at(value)));
        positions.push(SpeechPositionRepr {
            kind: SPEECH_POSITION_TEXT,
            value: info.audio_start,
        });
        // the prompt fits one call and leaves the window at least one patch
        if ids.is_empty()
            || positions.len() > info.max_prompt_positions as usize
            || positions.len() >= info.max_positions as usize
        {
            return Err(invalid());
        }
        let steps = request
            .steps
            .unwrap_or(info.default_steps)
            .clamp(1, info.max_steps.min(flow::MAX_STEPS));
        let flow = flow::schedule(steps)
            .into_iter()
            .map(|step| SpeechFlowStepRepr {
                t: step.t,
                dt: step.dt,
                guided: u32::from(step.guided),
                reserved: 0,
            })
            .collect();
        let room = u32::try_from(info.max_positions as usize - positions.len()).unwrap_or(u32::MAX);
        let max_patches = info.max_patches.min(room).max(1);
        let seed = request.seed.unwrap_or_else(|| {
            self.seed = self.seed.wrapping_add(1);
            self.seed
        });
        Ok(Prepared {
            positions,
            latents,
            flow,
            cfg: info.default_cfg,
            min_patches: info.default_min_patches.min(max_patches),
            max_patches,
            seed,
            raw_pcm: request.raw_pcm,
            stream: false,
            sent: 0,
        })
    }

    /// **A reference recording's latent patches**: the file's samples taken to mono at the model's reference rate,
    /// padded with zeros on the right to whole patches (upstream's `_encode_wav`), encoded by the model.
    fn reference_latents(&mut self, recording: &[u8]) -> ServingResult<Vec<f32>> {
        let invalid = || ServingRefusal::Speech {
            code: SpeechCode::InputInvalid,
        };
        let info = *self.speaker.info();
        if info.reference_sample_rate != 16_000 {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "a reference recording",
                reason: format!(
                    "the model encodes references at {} Hz, the host reads them at 16 kHz",
                    info.reference_sample_rate
                ),
            });
        }
        let mut samples = tenta_voxcpm2::reference_16k(recording).map_err(|_| invalid())?;
        let unit = (info.reference_patch_samples as usize).max(1);
        if samples.is_empty() {
            return Err(invalid());
        }
        samples.resize(samples.len().div_ceil(unit) * unit, 0.0);
        let patches = samples.len() / unit;
        if patches >= info.max_patches as usize {
            return Err(invalid());
        }
        let mut latents = vec![0.0_f32; patches * info.patch_floats()];
        let encoded = self.speaker.encode(&samples, &mut latents)?;
        if encoded != patches as u64 {
            return Err(ServingRefusal::ExecutorRefused {
                subject: "a reference recording",
                reason: format!("{patches} patches were encoded as {encoded}"),
            });
        }
        // a prompt call refuses latents that are not finite whole (ABI 88's admission): such a request is refused alone
        // here, never beside the prompts it would be packed with
        if !latents.iter().all(|latent| latent.is_finite()) {
            return Err(refused(PluginRefusal::NonFiniteSpeechLatents));
        }
        Ok(latents)
    }

    /// The answer of a request whose `spoken` samples were made, `body` its bytes: a WAVE file or raw PCM, whole, or
    /// for a streamed request empty at its end and a part of the body as it is spoken.
    fn answer(&self, prepared: &Prepared, body: Vec<u8>, spoken: Option<u64>) -> VoiceAnswer {
        let rate = u64::from(self.speaker.info().out_sample_rate.max(1));
        VoiceAnswer {
            content_type: if prepared.raw_pcm {
                "audio/pcm"
            } else {
                "audio/wav"
            },
            body,
            license: self.license,
            seed: Some(prepared.seed),
            audio_millis: spoken.map(|samples| samples * 1000 / rate),
        }
    }

    /// The whole answer of a request whose samples were made.
    fn render(&self, prepared: &Prepared, samples: &[f32]) -> VoiceAnswer {
        let rate = self.speaker.info().out_sample_rate;
        let body = if prepared.raw_pcm {
            let mut body = Vec::new();
            tenta_tts::wav::append_pcm16(samples, &mut body);
            body
        } else {
            tenta_tts::wav::encode_pcm16(samples, rate)
        };
        self.answer(prepared, body, Some(samples.len() as u64))
    }

    /// **A streamed request's patch `patch` as a part of its body**: the WAVE file's open head before the first
    /// patch's samples (none for raw PCM).
    fn part(&self, prepared: &Prepared, patch: u32, samples: &[f32]) -> VoiceAnswer {
        let mut body = Vec::with_capacity(44 + samples.len() * 2);
        if patch == 0 && !prepared.raw_pcm {
            body.extend_from_slice(&tenta_tts::wav::header_pcm16(
                None,
                self.speaker.info().out_sample_rate,
            ));
        }
        tenta_tts::wav::append_pcm16(samples, &mut body);
        self.answer(prepared, body, None)
    }

    /// **Takes what arrived** into the queue's tail, at most a round's rows so arrivals never starve the rows in hand;
    /// blocks only when nothing is in hand (`idle` and an empty queue), and an intake that ends while blocked closes it.
    fn take_arrivals(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(OwnedVoiceRequest, usize)>,
        streams: bool,
        queue: &mut VecDeque<Waiting>,
        idle: bool,
        open: &mut bool,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
    ) {
        let mut taken = 0;
        while *open && taken < SPEECH_STEP_MAX_ROWS {
            taken += 1;
            let block = idle && queue.is_empty();
            let Some((request, tag)) = intake(block) else {
                if block {
                    *open = false;
                }
                break;
            };
            match self.prepare(&request.borrowed()) {
                Ok(mut prepared) => {
                    prepared.stream = request.stream && streams;
                    queue.push_back(Waiting { tag, prepared });
                }
                Err(refusal) => finish(tag, Err(refusal)),
            }
        }
    }

    /// **Seats the heads of the queue in one packed call**: every head, in arrival order, that takes a seat id and
    /// fits the call (at most [`SPEECH_STEP_MAX_ROWS`] rows, `max_prompt_positions` positions together). Answers
    /// whether the head waits on the pool: the first row the pool could not promise and every row after it give their
    /// ids back and stay at the head of the queue, in order. A head the pool could not promise beside other rows is
    /// offered again alone: the seats acquired beside it may hold the room it needs (a device that charges a seat's
    /// record at its acquire), and only a head refused alone waits on the pool.
    fn seat_waiting(
        &mut self,
        queue: &mut VecDeque<Waiting>,
        live: &mut Vec<Live>,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
    ) -> ServingResult<bool> {
        match self.seat_heads(queue, live, finish, SPEECH_STEP_MAX_ROWS)? {
            Seating::HeadWaitsInCompany => {
                Ok(self.seat_heads(queue, live, finish, 1)? != Seating::Done)
            }
            seating => Ok(seating != Seating::Done),
        }
    }

    /// One packed call of at most `most_rows` heads (see [`Self::seat_waiting`]).
    fn seat_heads(
        &mut self,
        queue: &mut VecDeque<Waiting>,
        live: &mut Vec<Live>,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
        most_rows: usize,
    ) -> ServingResult<Seating> {
        let bound = self.speaker.info().max_prompt_positions as usize;
        let mut slots: Vec<u32> = Vec::new();
        let mut positions = 0_usize;
        for head in queue.iter() {
            let length = head.prepared.positions.len();
            if slots.len() == most_rows || positions + length > bound {
                break;
            }
            let Some(slot) = self.speaker.acquire()? else {
                break;
            };
            slots.push(slot);
            positions += length;
        }
        if slots.is_empty() {
            return Ok(Seating::Done);
        }
        let rows: Vec<SpeechPrefillRowInput<'_>> = queue
            .iter()
            .zip(&slots)
            .map(|(head, &slot)| {
                let prepared = &head.prepared;
                SpeechPrefillRowInput {
                    slot,
                    prompt: SpeechPrefillInput {
                        positions: &prepared.positions,
                        latents: &prepared.latents,
                        flow: &prepared.flow,
                        cfg: prepared.cfg,
                        min_patches: prepared.min_patches,
                        max_patches: prepared.max_patches,
                    },
                }
            })
            .collect();
        let answers = self.speaker.prefill(&rows);
        drop(rows);
        let answers = match answers {
            Ok(answers) => answers,
            Err(refusal) => {
                // the call failed whole: every named seat goes back; a pool's `BUSY` leaves the requests waiting
                for slot in &slots {
                    self.speaker.retire(*slot)?;
                }
                if refusal.status() == Status::BUSY {
                    return Ok(Seating::waits(slots.len()));
                }
                for _ in &slots {
                    if let Some(head) = queue.pop_front() {
                        finish(head.tag, Err(refused(refusal.clone())));
                    }
                }
                return Ok(Seating::Done);
            }
        };
        for (index, (slot, answer)) in slots.iter().zip(&answers).enumerate() {
            if answer.status == Status::BUSY.0 {
                // this row and every row behind it hold nothing: their ids go back and they wait in order
                for slot in slots.get(index..).unwrap_or_default() {
                    self.speaker.retire(*slot)?;
                }
                return Ok(if index == 0 {
                    Seating::waits(slots.len())
                } else {
                    Seating::Waits
                });
            }
            let Some(head) = queue.pop_front() else {
                break;
            };
            if answer.status == Status::OK.0 {
                live.push(Live {
                    tag: head.tag,
                    slot: *slot,
                    patch: 0,
                    samples: Vec::new(),
                    spoken: 0,
                    prepared: head.prepared,
                });
            } else {
                self.speaker.retire(*slot)?;
                finish(
                    head.tag,
                    Err(ServingRefusal::ExecutorRefused {
                        subject: "a speech request",
                        reason: format!(
                            "the backend refused its prompt with status {}",
                            answer.status
                        ),
                    }),
                );
            }
        }
        Ok(Seating::Done)
    }

    /// **One round**: every live request's next patch, the requests that stopped answered and their seats given back.
    /// Answers whether any row moved.
    fn round(
        &mut self,
        live: &mut Vec<Live>,
        part: &mut dyn FnMut(usize, VoiceAnswer) -> bool,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
    ) -> ServingResult<bool> {
        let info = *self.speaker.info();
        let count = live.len().min(SPEECH_STEP_MAX_ROWS);
        let floats = info.patch_floats();
        let mut noises = vec![0.0_f32; count * floats];
        for (row, noise) in live.iter().zip(noises.chunks_exact_mut(floats)) {
            flow::patch_noise(row.prepared.seed, row.patch, noise);
        }
        let rows: Vec<SpeechStepInput<'_>> = live
            .iter()
            .zip(noises.chunks_exact(floats))
            .map(|(row, noise)| SpeechStepInput {
                slot: row.slot,
                patch: row.patch,
                noise,
            })
            .collect();
        let patch = info.patch_samples as usize;
        let mut written = vec![0.0_f32; count * patch];
        let mut destinations: Vec<&mut [f32]> = written.chunks_exact_mut(patch).collect();
        let answers = match self.speaker.step(&rows, &mut destinations) {
            Ok(answers) => answers,
            Err(refusal) => {
                // the call failed: every named request ends, its seat given back
                for row in live.drain(..count) {
                    drop(self.speaker.retire(row.slot));
                    finish(row.tag, Err(refused(refusal.clone())));
                }
                return Ok(true);
            }
        };
        drop(rows);
        let call: Vec<(u32, u64)> = live
            .iter()
            .take(count)
            .map(|row| (row.slot, u64::from(row.patch)))
            .collect();
        let mut moved = false;
        let mut kept = Vec::with_capacity(live.len());
        let rest = live.split_off(count);
        for (index, ((row, answer), samples)) in live
            .drain(..)
            .zip(answers)
            .zip(written.chunks_exact(patch))
            .enumerate()
        {
            let mut row = row;
            if answer.holds_no_number() {
                // a patch with no number in it ends its request with an error, named where the word answered it; a
                // streamed request's body is cut short (its head went out with its first part). Its seat given back is
                // the round's progress: a row that waited on the pool beside it may fit now (the review of `ddd0a4424`)
                moved = true;
                crate::no_number_rows::speech(index, row.slot, row.patch, || {
                    crate::no_number_rows::steps(call.iter().copied())
                });
                drop(self.speaker.retire(row.slot));
                finish(
                    row.tag,
                    Err(ServingRefusal::ExecutorRefused {
                        subject: "a speech request",
                        reason: format!(
                            "its patch {} held no number (its stop logits or samples were not finite)",
                            row.patch
                        ),
                    }),
                );
                continue;
            }
            if answer.status == Status::OK.0 {
                moved = true;
                // the device answered at most its patch (admitted at the bridge), so a longer count is a broken answer
                let written = usize::try_from(answer.samples)
                    .ok()
                    .and_then(|count| samples.get(..count))
                    .ok_or_else(|| ServingRefusal::ExecutorRefused {
                        subject: "a speech row",
                        reason: format!("{} samples past a patch of {patch}", answer.samples),
                    })?;
                row.spoken += written.len() as u64;
                if !row.prepared.stream {
                    row.samples.extend_from_slice(written);
                } else if row.patch >= row.prepared.sent {
                    if !part(row.tag, self.part(&row.prepared, row.patch, written)) {
                        // its client took no more: the request ends here, its seat given back
                        self.speaker.retire(row.slot)?;
                        finish(
                            row.tag,
                            Err(ServingRefusal::ClientDeparted {
                                during: "while its speech was streamed to it",
                            }),
                        );
                        continue;
                    }
                    row.prepared.sent = row.patch + 1;
                }
                row.patch += 1;
                if answer.stop != 0 {
                    self.speaker.retire(row.slot)?;
                    let answer = if row.prepared.stream {
                        self.answer(&row.prepared, Vec::new(), Some(row.spoken))
                    } else {
                        self.render(&row.prepared, &row.samples)
                    };
                    finish(row.tag, Ok(answer));
                } else {
                    kept.push(row);
                }
            } else if answer.status == Status::BUSY.0 {
                kept.push(row);
            } else {
                // a refused row's seat given back is progress too
                moved = true;
                drop(self.speaker.retire(row.slot));
                finish(
                    row.tag,
                    Err(ServingRefusal::ExecutorRefused {
                        subject: "a speech request",
                        reason: format!(
                            "the backend refused its patch with status {}",
                            answer.status
                        ),
                    }),
                );
            }
        }
        kept.extend(rest);
        *live = kept;
        Ok(moved)
    }
}

/// A plugin refusal as the route answers it.
fn refused(refusal: PluginRefusal) -> ServingRefusal {
    ServingRefusal::ExecutorRefused {
        subject: "a speech request",
        reason: refusal.to_string(),
    }
}

impl<P: SpeakPatches> SpeechModel for PatchSpeechModel<P> {
    fn model(&self) -> &str {
        &self.name
    }

    fn reads_text(&self) -> bool {
        true
    }

    fn voice_concurrency(&self) -> usize {
        self.speaker.seats().clamp(1, SPEECH_STEP_MAX_ROWS)
    }

    fn synthesize(&mut self, request: &VoiceRequest<'_>) -> ServingResult<VoiceAnswer> {
        let owned = OwnedVoiceRequest {
            input: request.input.unwrap_or_default().to_owned(),
            speed: request.speed,
            raw_pcm: request.raw_pcm,
            seed: request.seed,
            voice: request.voice.map(str::to_owned),
            language: request.language.map(str::to_owned),
            steps: request.steps,
            phonemes: None,
            reference: request.reference.map(<[u8]>::to_vec),
            stream: false,
        };
        let mut pending = Some((owned, 0));
        let mut answer = None;
        self.synthesize_stream(&mut |_| pending.take(), &mut |_, result| {
            answer = Some(result)
        })?;
        answer.unwrap_or_else(|| {
            Err(ServingRefusal::ExecutorRefused {
                subject: "a speech request",
                reason: "the request was never answered".to_owned(),
            })
        })
    }

    /// Every request answered whole.
    fn synthesize_stream(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(OwnedVoiceRequest, usize)>,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
    ) -> ServingResult<()> {
        self.speak(intake, None, finish)
    }

    /// A request that asked to stream handed each patch as it is spoken.
    fn synthesize_stream_parts(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(OwnedVoiceRequest, usize)>,
        part: &mut dyn FnMut(usize, VoiceAnswer) -> bool,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
    ) -> ServingResult<()> {
        self.speak(intake, Some(part), finish)
    }

    fn transcribe(&mut self, _request: &SpeechRequest<'_>) -> ServingResult<SpeechAnswer> {
        Err(ServingRefusal::Speech {
            code: SpeechCode::ModelNotSpeech,
        })
    }
}

impl<P: SpeakPatches> PatchSpeechModel<P> {
    /// **Speaks every request it is given, a patch a round**: new requests are taken whenever they arrive, seated in
    /// arrival order where an id and the pool allow, and every live request's next patch is one row of the round. A
    /// request that asked to stream hands its patches to `part` where there is one.
    fn speak(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(OwnedVoiceRequest, usize)>,
        mut part: Option<&mut dyn FnMut(usize, VoiceAnswer) -> bool>,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
    ) -> ServingResult<()> {
        let mut no_part = |_: usize, _: VoiceAnswer| true;
        let mut queue: VecDeque<Waiting> = VecDeque::new();
        let mut live: Vec<Live> = Vec::new();
        let mut open = true;
        // after a seat was given back for want of room, nothing is seated until a row moves again (else the request
        // seated anew takes back the room the others wait for)
        let mut held = false;
        let streams = part.is_some();
        loop {
            self.take_arrivals(
                intake,
                streams,
                &mut queue,
                live.is_empty(),
                &mut open,
                finish,
            );
            if live.is_empty() && queue.is_empty() {
                if open {
                    continue;
                }
                return Ok(());
            }
            held &= !live.is_empty();
            let seated = live.len();
            let mut waits = !held && self.seat_waiting(&mut queue, &mut live, finish)?;
            // **the prompts that arrived while a prompt pass ran ride one more prompt call before the round**, and only
            // one: a burst of clients that lands over a pass is seated before the round instead of waiting out a lone
            // round of the first ones, and a live stream's round waits at most two prompt calls. A lone client, with
            // nobody arriving, takes no second call
            if !waits && live.len() > seated {
                let before = queue.len();
                self.take_arrivals(intake, streams, &mut queue, false, &mut open, finish);
                if queue.len() > before {
                    waits = self.seat_waiting(&mut queue, &mut live, finish)?;
                }
            }
            if live.is_empty() {
                if waits {
                    // the pool cannot hold the head even alone
                    if let Some(head) = queue.pop_front() {
                        finish(
                            head.tag,
                            Err(ServingRefusal::ExecutorRefused {
                                subject: "a speech request",
                                reason: "the pool cannot hold its prompt even alone".to_owned(),
                            }),
                        );
                    }
                }
                continue;
            }
            if live.is_empty() {
                continue;
            }
            let part: &mut dyn FnMut(usize, VoiceAnswer) -> bool = match part.as_mut() {
                Some(part) => &mut **part,
                None => &mut no_part,
            };
            held = !self.round(&mut live, part, finish)?;
            if held {
                // every row waited on the pool: the youngest request gives its seat back and is seated again later,
                // unless it was alone: then nothing else holds the room it waits for, and seated again it would speak
                // its patches again to the same top-up and wait there for ever
                if let Some(youngest) = live.pop() {
                    self.speaker.retire(youngest.slot)?;
                    if live.is_empty() {
                        finish(
                            youngest.tag,
                            Err(ServingRefusal::ExecutorRefused {
                                subject: "a speech request",
                                reason: format!(
                                    "the pool cannot hold its answer past patch {} even alone",
                                    youngest.patch
                                ),
                            }),
                        );
                    } else {
                        queue.push_front(Waiting {
                            tag: youngest.tag,
                            prepared: youngest.prepared,
                        });
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A speaker whose rows answer `BUSY` from patch `busy_from` on and stop at `stop_at`, counting its words.
    struct Fake {
        info: SpeechPatchesInfoRepr,
        free: Vec<u32>,
        busy_from: u32,
        stop_at: u32,
        no_number_at: u32,
        /// The one slot whose patch `no_number_at` holds no number (every slot's where `None`).
        no_number_slot: Option<u32>,
        /// `(waiter, holder)`: the waiter's rows answer `BUSY` while the holder's seat is held (its room the waiter's).
        room_held_by: Option<(u32, u32)>,
        steps: usize,
        retired: Vec<u32>,
        /// Each prompt call's slots, in row order.
        calls: Vec<Vec<u32>>,
        /// The rows of a prompt call the pool promises; the rest answer `BUSY`.
        prompts_room: usize,
        /// Every row of a call of more than one row answers `BUSY` (the seats acquired beside the head hold its room).
        busy_in_company: bool,
        /// Every word in order: a prompt call's row count, or `0` for a round.
        words: Vec<usize>,
        /// The prompt calls made so far, read by an intake that lets requests arrive during a pass.
        passes: std::rc::Rc<std::cell::Cell<usize>>,
    }

    impl Fake {
        fn new(busy_from: u32, stop_at: u32) -> Self {
            Self::with_no_number(busy_from, stop_at, u32::MAX)
        }

        /// A fake whose patch `no_number_at` holds no number.
        fn with_no_number(busy_from: u32, stop_at: u32, no_number_at: u32) -> Self {
            let info = SpeechPatchesInfoRepr {
                out_sample_rate: 48_000,
                patch_samples: 4,
                patch_frames: 1,
                latent_width: 2,
                reference_sample_rate: 16_000,
                reference_patch_samples: 4,
                max_patches: 64,
                max_positions: 256,
                max_prompt_positions: 128,
                max_steps: 10,
                default_steps: 2,
                default_cfg: 2.0,
                default_min_patches: 1,
                text_vocab: 100,
                audio_start: 101,
                audio_end: 102,
                ref_start: 103,
                ref_end: 104,
                ..SpeechPatchesInfoRepr::UNWRITTEN
            };
            Self {
                info,
                free: (0..8).rev().collect(),
                busy_from,
                stop_at,
                no_number_at,
                no_number_slot: None,
                room_held_by: None,
                steps: 0,
                retired: Vec::new(),
                calls: Vec::new(),
                prompts_room: usize::MAX,
                busy_in_company: false,
                words: Vec::new(),
                passes: std::rc::Rc::default(),
            }
        }
    }

    impl SpeakPatches for Fake {
        fn info(&self) -> &SpeechPatchesInfoRepr {
            &self.info
        }
        fn seats(&self) -> usize {
            8
        }
        fn acquire(&mut self) -> ServingResult<Option<u32>> {
            Ok(self.free.pop())
        }
        fn prefill(
            &mut self,
            rows: &[SpeechPrefillRowInput<'_>],
        ) -> Result<Vec<SpeechPrefillAnswerRepr>, PluginRefusal> {
            self.calls.push(rows.iter().map(|row| row.slot).collect());
            self.words.push(rows.len());
            self.passes.set(self.passes.get() + 1);
            Ok(rows
                .iter()
                .enumerate()
                .map(|(index, _)| SpeechPrefillAnswerRepr {
                    status: if index >= self.prompts_room
                        || (self.busy_in_company && rows.len() > 1)
                    {
                        Status::BUSY.0
                    } else {
                        Status::OK.0
                    },
                    reserved: 0,
                })
                .collect())
        }
        fn step(
            &mut self,
            rows: &[SpeechStepInput<'_>],
            destinations: &mut [&mut [f32]],
        ) -> Result<Vec<SpeechStepAnswerRepr>, PluginRefusal> {
            self.steps += 1;
            self.words.push(0);
            assert!(self.steps < 200, "the rows were stepped without end");
            Ok(rows
                .iter()
                .zip(destinations.iter_mut())
                .map(|(row, samples)| {
                    if row.patch >= self.busy_from {
                        return SpeechStepAnswerRepr {
                            samples: 0,
                            stop: 0,
                            status: Status::BUSY.0,
                        };
                    }
                    if let Some((waiter, holder)) = self.room_held_by
                        && row.slot == waiter
                        && !self.free.contains(&holder)
                    {
                        return SpeechStepAnswerRepr {
                            samples: 0,
                            stop: 0,
                            status: Status::BUSY.0,
                        };
                    }
                    if row.patch == self.no_number_at
                        && self.no_number_slot.is_none_or(|slot| slot == row.slot)
                    {
                        samples.fill(f32::NAN);
                        return SpeechStepAnswerRepr::NO_NUMBER;
                    }
                    samples.fill(0.25);
                    SpeechStepAnswerRepr {
                        samples: samples.len() as u64,
                        stop: u32::from(row.patch + 1 >= self.stop_at),
                        status: Status::OK.0,
                    }
                })
                .collect())
        }
        fn retire(&mut self, slot: u32) -> ServingResult<()> {
            self.retired.push(slot);
            self.free.push(slot);
            Ok(())
        }
    }

    fn model(fake: Fake) -> PatchSpeechModel<Fake> {
        PatchSpeechModel::new("voxcpm2", fake, Box::new(|_, _| Ok(vec![1, 2, 3])), None)
    }

    fn ask(stream: bool) -> OwnedVoiceRequest {
        OwnedVoiceRequest {
            input: "dzień dobry".to_owned(),
            speed: None,
            raw_pcm: true,
            seed: Some(7),
            voice: None,
            language: Some("pl".to_owned()),
            steps: None,
            phonemes: None,
            reference: None,
            stream,
        }
    }

    /// One request, then nothing more.
    fn one(request: OwnedVoiceRequest) -> impl FnMut(bool) -> Option<(OwnedVoiceRequest, usize)> {
        let mut request = Some(request);
        move |_| request.take().map(|request| (request, 0))
    }

    #[test]
    fn a_lone_request_the_pool_cannot_top_up_is_refused_once_not_spoken_again() {
        let mut speech = model(Fake::new(3, 64));
        let mut answers = Vec::new();
        speech
            .synthesize_stream(&mut one(ask(false)), &mut |tag, answer| {
                answers.push((tag, answer.is_ok()));
            })
            .expect("the loop ends");
        assert_eq!(answers, vec![(0, false)]);
        let fake = speech.speaker_mut();
        // patches 0, 1 and 2 spoke, the fourth round waited, and the seat went back once
        assert_eq!(fake.steps, 4);
        assert_eq!(fake.retired, vec![0]);
    }

    #[test]
    fn a_stream_whose_client_took_no_more_ends_and_gives_its_seat_back() {
        let mut speech = model(Fake::new(u32::MAX, 20));
        let mut parts = 0;
        let mut answers = Vec::new();
        speech
            .synthesize_stream_parts(
                &mut one(ask(true)),
                &mut |_, _| {
                    parts += 1;
                    parts < 3
                },
                &mut |tag, answer| {
                    answers.push((
                        tag,
                        matches!(answer, Err(ServingRefusal::ClientDeparted { .. })),
                    ));
                },
            )
            .expect("the loop ends");
        assert_eq!(parts, 3, "no part is handed after one did not arrive");
        assert_eq!(answers, vec![(0, true)]);
        let fake = speech.speaker_mut();
        assert_eq!(fake.steps, 3);
        assert_eq!(fake.retired, vec![0]);
    }

    #[test]
    fn a_patch_with_no_number_ends_its_request_with_an_error_and_gives_its_seat_back() {
        let mut speech = model(Fake::with_no_number(u32::MAX, 10, 2));
        let mut answers = Vec::new();
        speech
            .synthesize_stream(&mut one(ask(false)), &mut |tag, answer| {
                answers.push((tag, answer.err().map(|refusal| refusal.to_string())));
            })
            .expect("the loop ends");
        assert_eq!(answers.len(), 1);
        assert_eq!(answers[0].0, 0);
        let reason = answers[0].1.as_deref().expect("an error, not an answer");
        assert!(reason.contains("patch 2 held no number"), "{reason}");
        let fake = speech.speaker_mut();
        // patches 0 and 1 spoke, patch 2 held no number, and the seat was not stepped again
        assert_eq!(fake.steps, 3);
        assert_eq!(fake.retired, vec![0]);
    }

    /// **A row with no number gives its seat back as the round's progress** (the review of `ddd0a4424`): the older
    /// request waits on the pool while the younger holds its room, the younger's patch holds no number in that round, and
    /// the older steps again once its room is back, never refused as a request the pool cannot hold alone.
    #[test]
    fn a_row_with_no_number_beside_a_waiting_row_lets_the_waiting_row_go_on() {
        let mut fake = Fake::with_no_number(u32::MAX, 6, 2);
        fake.no_number_slot = Some(1);
        fake.room_held_by = Some((0, 1));
        let mut speech = model(fake);
        let mut answers = Vec::new();
        speech
            .synthesize_stream(&mut many(2), &mut |tag, answer| {
                answers.push((tag, answer.err().map(|refusal| refusal.to_string())));
            })
            .expect("the loop ends");
        answers.sort_by_key(|(tag, _)| *tag);
        assert_eq!(answers.len(), 2, "{answers:?}");
        assert_eq!(answers[0].1, None, "the waiting request is answered whole");
        let reason = answers[1].1.as_deref().expect("an error, not an answer");
        assert!(reason.contains("patch 2 held no number"), "{reason}");
        assert_eq!(speech.speaker_mut().retired, vec![1, 0]);
    }

    #[test]
    fn a_streamed_patch_with_no_number_cuts_its_stream_after_the_parts_it_spoke() {
        let mut speech = model(Fake::with_no_number(u32::MAX, 10, 2));
        let mut parts = Vec::new();
        let mut answers = Vec::new();
        speech
            .synthesize_stream_parts(
                &mut one(ask(true)),
                &mut |_, part| {
                    parts.push(part.body);
                    true
                },
                &mut |tag, answer| answers.push((tag, answer.is_err())),
            )
            .expect("the loop ends");
        assert_eq!(answers, vec![(0, true)], "the stream ends in an error");
        assert_eq!(
            parts.len(),
            2,
            "patches 0 and 1 went out, no part of patch 2"
        );
        let fake = speech.speaker_mut();
        assert_eq!(fake.steps, 3);
        assert_eq!(fake.retired, vec![0]);
    }

    /// Requests `count`, all at once, then nothing more.
    fn many(count: usize) -> impl FnMut(bool) -> Option<(OwnedVoiceRequest, usize)> {
        let mut next = 0;
        move |_| {
            (next < count).then(|| {
                next += 1;
                (ask(false), next - 1)
            })
        }
    }

    /// **Every waiting prompt rides one packed call**: five requests that arrive together are seated by one
    /// `prefill_speech` call of five rows, in arrival order, and each is answered.
    ///
    /// **Mutation caught.** A call a request (five calls), or rows out of arrival order.
    #[test]
    fn waiting_prompts_are_seated_by_one_packed_call_in_arrival_order() {
        let mut speech = model(Fake::new(u32::MAX, 2));
        let mut answers = Vec::new();
        speech
            .synthesize_stream(&mut many(5), &mut |tag, answer| {
                answers.push((tag, answer.is_ok()));
            })
            .expect("the loop ends");
        answers.sort_unstable();
        assert_eq!(answers, (0..5).map(|tag| (tag, true)).collect::<Vec<_>>());
        assert_eq!(speech.speaker_mut().calls, vec![vec![0, 1, 2, 3, 4]]);
    }

    /// **A packed call stops at the call's positions**: a request's prompt is five positions (three ids, the audio
    /// start, and nothing else), so a bound of twelve positions packs two prompts a call.
    ///
    /// **Mutation caught.** The positions bound not held (one call of four rows).
    #[test]
    fn a_packed_call_holds_at_most_the_calls_positions() {
        let mut fake = Fake::new(u32::MAX, 2);
        fake.info.max_prompt_positions = 9;
        let mut speech = model(fake);
        let mut answered = 0;
        speech
            .synthesize_stream(&mut many(4), &mut |_, answer| {
                assert!(answer.is_ok());
                answered += 1;
            })
            .expect("the loop ends");
        assert_eq!(answered, 4);
        assert_eq!(speech.speaker_mut().calls, vec![vec![0, 1], vec![2, 3]]);
    }

    /// **The rows the pool could not promise wait in order**: of four prompts the pool promises two; the other two give
    /// their ids back, wait at the head of the queue and ride the next call, in arrival order.
    ///
    /// **Mutation caught.** A `BUSY` row's request finished as refused, or its id kept.
    #[test]
    fn rows_the_pool_could_not_promise_wait_in_order() {
        let mut fake = Fake::new(u32::MAX, 2);
        fake.prompts_room = 2;
        let mut speech = model(fake);
        let mut answers = Vec::new();
        speech
            .synthesize_stream(&mut many(4), &mut |tag, answer| {
                answers.push((tag, answer.is_ok()));
            })
            .expect("the loop ends");
        answers.sort_unstable();
        assert_eq!(answers, (0..4).map(|tag| (tag, true)).collect::<Vec<_>>());
        let fake = speech.speaker_mut();
        assert_eq!(fake.calls[0], vec![0, 1, 2, 3]);
        // the fake hands its ids out as a stack: the two waiting requests ride the next call
        assert_eq!(fake.calls[1].len(), 2);
        assert!(fake.retired.starts_with(&[2, 3]), "{:?}", fake.retired);
    }

    /// A head the pool cannot promise beside other rows is offered again alone, never ended as one the pool could not
    /// hold.
    #[test]
    fn a_head_refused_in_company_is_offered_alone() {
        let mut fake = Fake::new(u32::MAX, 2);
        fake.busy_in_company = true;
        let mut speech = model(fake);
        let mut answers = Vec::new();
        speech
            .synthesize_stream(&mut many(3), &mut |tag, answer| {
                answers.push((tag, answer.is_ok()));
            })
            .expect("the loop ends");
        answers.sort_unstable();
        assert_eq!(answers, (0..3).map(|tag| (tag, true)).collect::<Vec<_>>());
        let fake = speech.speaker_mut();
        let rows: Vec<usize> = fake.calls.iter().map(Vec::len).collect();
        assert_eq!(rows.first(), Some(&3), "{rows:?}");
        assert_eq!(rows.get(1), Some(&1), "{rows:?}");
        assert_eq!(
            rows.iter().filter(|&&rows| rows == 1).count(),
            3,
            "{rows:?}"
        );
    }

    /// **The prompts that arrive during a prompt pass ride one more call before the round, and never a second**: one
    /// request seats alone; two arrive during its pass and ride a second call before the first round; one arrives during
    /// that second pass and waits for the round (no third call before it).
    ///
    /// **Mutation caught.** No extra call (a round between the first two calls), or extra calls while arrivals continue
    /// (a third call before the first round).
    #[test]
    fn prompts_arriving_during_a_pass_ride_one_more_call_before_the_round() {
        let fake = Fake::new(u32::MAX, 4);
        let passes = std::rc::Rc::clone(&fake.passes);
        let mut speech = model(fake);
        let mut next = 0_usize;
        // request 0 at once, 1 and 2 once the first pass ran, 3 once the second did
        let mut intake = move |_block: bool| {
            let ready = match passes.get() {
                0 => 1,
                1 => 3,
                _ => 4,
            };
            (next < ready).then(|| {
                next += 1;
                (ask(false), next - 1)
            })
        };
        let mut answers = Vec::new();
        speech
            .synthesize_stream(&mut intake, &mut |tag, answer| {
                answers.push((tag, answer.is_ok()));
            })
            .expect("the loop ends");
        answers.sort_unstable();
        assert_eq!(answers, (0..4).map(|tag| (tag, true)).collect::<Vec<_>>());
        let words = &speech.speaker_mut().words;
        assert_eq!(words.get(..5), Some(&[1, 2, 0, 1, 0][..]), "{words:?}");
    }

    /// **A lone client, nobody arriving, takes one prompt call**, then its rounds.
    #[test]
    fn a_lone_client_takes_no_second_prompt_call() {
        let mut speech = model(Fake::new(u32::MAX, 3));
        speech
            .synthesize_stream(&mut one(ask(false)), &mut |_, answer| {
                assert!(answer.is_ok());
            })
            .expect("the loop ends");
        assert_eq!(speech.speaker_mut().words, vec![1, 0, 0, 0]);
    }
}
