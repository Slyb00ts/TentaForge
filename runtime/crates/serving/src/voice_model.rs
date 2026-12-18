// =============================================================================
// File: voice_model.rs
// Description: A resident Piper voice behind the speech route: phoneme string to ids on the host, ids to samples through ABI 35 group 34, samples to a WAVE file or raw PCM.
// Example: let mut model = VoiceSpeechModel::new("ljspeech", voice.clone(), info, |input, samples| session.speak(input, samples));
// =============================================================================

//! **The host half of a voice.** The backend speaks ids (`synthesize`, group 34); the phoneme
//! alphabet is the voice block's, so every backend is given the same ids for the same phonemes.
//! `speak` is the one word that reaches the backend, so this module names no backend and no session.

use std::collections::BTreeMap;

use tenta_device::plugin::repr::{
    SYNTHESIS_ROWS_MAX, SynthesisAnswerRepr, SynthesisInput, VoiceInfoRepr,
};
use tenta_execution_artifact::VoiceMetadata;

use crate::error::{ServingRefusal, ServingResult, SpeechCode};

/// **What a row of a batched voice call (`synthesize_rows`, ABI 43) refused with `status` is answered**: the
/// executor's refusal, whatever the status. A row's status alone cannot tell the client's fault from the server's
/// (the review of 683915e6a: the CPU's `INVALID` is every invalid-input error of its voice, which also covers
/// internal faults and its re-check of fields the host built, and a server's fault must not be reported as the
/// client's); and the device's one reason record describes only the last refused row of a call. The day a row carries
/// a reason of its own (`SynthesisAnswerRepr` has no field for one), an `INVALID` row with it is the request at fault
/// ([`ServingRefusal::SpeechRequestRefused`], `400` with the sentence), as the single word's verdict already is.
fn refused_row(status: u32) -> ServingRefusal {
    ServingRefusal::ExecutorRefused {
        subject: "a voice request",
        reason: format!("the backend refused it with status {status}"),
    }
}
use crate::speech_route::{
    OwnedVoiceRequest, SpeechAnswer, SpeechModel, SpeechRequest, VoiceAnswer, VoiceRequest,
};

/// One request of ids spoken: the samples are written into the slice, the count is answered.
pub trait Speak {
    /// # Errors
    ///
    /// The backend's refusal.
    fn speak(&mut self, input: &SynthesisInput<'_>, samples: &mut [f32]) -> ServingResult<u64>;

    /// How many requests one [`Self::speak_rows`] call carries: one unless the backend speaks several at once (ABI 43, group 40).
    fn rows(&self) -> usize {
        1
    }

    /// **Several requests as one call** (ABI 43): `destinations[i]` receives request `i`'s samples, answered with the count written and the status the single word would have
    /// answered. The default speaks them one after another with [`Self::speak`], which gives the same answers.
    ///
    /// # Errors
    ///
    /// The backend's refusal of the call as a whole.
    fn speak_rows(
        &mut self,
        inputs: &[SynthesisInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> ServingResult<Vec<SynthesisAnswerRepr>> {
        let mut answers = Vec::with_capacity(inputs.len());
        for (input, destination) in inputs.iter().zip(destinations.iter_mut()) {
            answers.push(match self.speak(input, destination) {
                Ok(written) => SynthesisAnswerRepr {
                    written,
                    status: 0,
                    reserved: 0,
                },
                Err(_) => SynthesisAnswerRepr {
                    written: 0,
                    status: 1,
                    reserved: 0,
                },
            });
        }
        Ok(answers)
    }
}

impl<F: FnMut(&SynthesisInput<'_>, &mut [f32]) -> ServingResult<u64>> Speak for F {
    fn speak(&mut self, input: &SynthesisInput<'_>, samples: &mut [f32]) -> ServingResult<u64> {
        self(input, samples)
    }
}

/// A resident voice behind the speech route.
pub struct VoiceSpeechModel<S> {
    name: String,
    language: String,
    info: VoiceInfoRepr,
    ids: BTreeMap<char, Vec<u32>>,
    speaker: S,
    seed: u64,
}

impl<S: Speak> VoiceSpeechModel<S> {
    /// A voice named `name`, its alphabet and defaults from `voice` and its limits from `info`.
    #[must_use]
    pub fn new(name: &str, voice: &VoiceMetadata, info: VoiceInfoRepr, speaker: S) -> Self {
        let ids = voice
            .phonemes
            .iter()
            .filter_map(|(scalar, ids)| char::from_u32(*scalar).map(|c| (c, ids.clone())))
            .collect();
        Self {
            name: name.to_owned(),
            language: voice.language.clone(),
            info,
            ids,
            speaker,
            seed: 0,
        }
    }

    /// The sample rate of the audio this voice answers.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.info.sample_rate
    }

    /// BOS, then each phoneme's ids each followed by the pad, then EOS; a phoneme the voice has no id
    /// for is the client's input refused.
    fn ids_of(&self, phonemes: &str) -> Option<Vec<u32>> {
        let one = |symbol: char| self.ids.get(&symbol);
        let (bos, pad, eos) = (one('^')?, one('_')?, one('$')?);
        let mut ids = bos.clone();
        for symbol in phonemes.chars() {
            ids.extend(one(symbol)?);
            ids.extend(pad);
        }
        ids.extend(eos);
        Some(ids)
    }
}

impl<S: Speak> SpeechModel for VoiceSpeechModel<S> {
    fn model(&self) -> &str {
        &self.name
    }

    fn voice_language(&self) -> Option<&str> {
        Some(&self.language)
    }

    fn transcribe(&mut self, _request: &SpeechRequest<'_>) -> ServingResult<SpeechAnswer> {
        Err(ServingRefusal::Speech {
            code: SpeechCode::ModelNotSpeech,
        })
    }

    fn synthesize(&mut self, request: &VoiceRequest<'_>) -> ServingResult<VoiceAnswer> {
        let invalid = || ServingRefusal::Speech {
            code: SpeechCode::InputInvalid,
        };
        let prepared = self.prepare(request)?;
        let mut samples = vec![0.0_f32; prepared.room];
        let written = self.speaker.speak(
            &SynthesisInput {
                ids: &prepared.ids,
                noise_scale: self.info.noise_scale_default,
                length_scale: prepared.length_scale,
                noise_w: self.info.noise_w_default,
                seed: prepared.seed,
            },
            &mut samples,
        )?;
        let written = usize::try_from(written).map_err(|_| invalid())?;
        self.render_as(
            &prepared,
            samples.get(..written).ok_or_else(invalid)?,
            request.raw_pcm,
        )
    }

    fn voice_concurrency(&self) -> usize {
        self.speaker.rows().min(SYNTHESIS_ROWS_MAX)
    }

    /// **Speaks the requests that are waiting as one call** (ABI 43, group 40): blocks for the first request, takes whatever else is waiting without waiting for more (up to
    /// the backend's rows), speaks them side by side and answers each as it would have been alone. A request that cannot be prepared is answered at once; one the backend refuses
    /// is answered with its own refusal.
    fn synthesize_stream(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(OwnedVoiceRequest, usize)>,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
    ) -> ServingResult<()> {
        let rows = self.voice_concurrency().max(1);
        let invalid = || ServingRefusal::Speech {
            code: SpeechCode::InputInvalid,
        };
        while let Some(first) = intake(true) {
            let mut waiting = vec![first];
            while waiting.len() < rows {
                let Some(next) = intake(false) else { break };
                waiting.push(next);
            }
            let mut ready: Vec<(usize, Prepared, bool)> = Vec::with_capacity(waiting.len());
            for (request, tag) in waiting {
                let mut borrowed = request.borrowed();
                // text to phonemes is the host's, as on the single road
                let made;
                if borrowed.phonemes.is_none() {
                    match crate::speech_route::phonemes_for(&self.language, &request.input) {
                        Some(phonemes) => {
                            made = phonemes;
                            borrowed.phonemes = Some(&made);
                        }
                        None => {
                            finish(
                                tag,
                                Err(ServingRefusal::Speech {
                                    code: SpeechCode::PhonemizerUnavailable,
                                }),
                            );
                            continue;
                        }
                    }
                }
                match self.prepare(&borrowed) {
                    Ok(prepared) => ready.push((tag, prepared, borrowed.raw_pcm)),
                    Err(refusal) => finish(tag, Err(refusal)),
                }
            }
            if ready.is_empty() {
                continue;
            }
            let mut stores: Vec<Vec<f32>> = ready
                .iter()
                .map(|(_, prepared, _)| vec![0.0_f32; prepared.room])
                .collect();
            let inputs: Vec<SynthesisInput<'_>> = ready
                .iter()
                .map(|(_, prepared, _)| SynthesisInput {
                    ids: &prepared.ids,
                    noise_scale: self.info.noise_scale_default,
                    length_scale: prepared.length_scale,
                    noise_w: self.info.noise_w_default,
                    seed: prepared.seed,
                })
                .collect();
            let mut destinations: Vec<&mut [f32]> =
                stores.iter_mut().map(Vec::as_mut_slice).collect();
            let answers = self.speaker.speak_rows(&inputs, &mut destinations);
            drop(destinations);
            drop(inputs);
            match answers {
                Err(refusal) => {
                    for (tag, _, _) in &ready {
                        finish(
                            *tag,
                            Err(ServingRefusal::ExecutorRefused {
                                subject: "a voice request",
                                reason: refusal.to_string(),
                            }),
                        );
                    }
                }
                Ok(answers) => {
                    for (((tag, prepared, raw_pcm), answer), store) in
                        ready.iter().zip(&answers).zip(&stores)
                    {
                        let rendered = if answer.status == 0 {
                            usize::try_from(answer.written)
                                .ok()
                                .and_then(|written| store.get(..written))
                                .ok_or_else(invalid)
                                .and_then(|samples| self.render_as(prepared, samples, *raw_pcm))
                        } else {
                            Err(refused_row(answer.status))
                        };
                        finish(*tag, rendered);
                    }
                }
            }
        }
        Ok(())
    }
}

/// What a request needs spoken, once it is checked against the voice: its ids, the length scale, the seed and the room its samples can take.
struct Prepared {
    ids: Vec<u32>,
    length_scale: f32,
    seed: u64,
    room: usize,
}

impl<S: Speak> VoiceSpeechModel<S> {
    /// The request checked against the voice: its phonemes to ids, the length scale in the voice's range, the seed (the request's, else the voice's next) and the room.
    fn prepare(&mut self, request: &VoiceRequest<'_>) -> ServingResult<Prepared> {
        let invalid = || ServingRefusal::Speech {
            code: SpeechCode::InputInvalid,
        };
        let Some(phonemes) = request.phonemes else {
            return Err(ServingRefusal::Speech {
                code: SpeechCode::PhonemizerUnavailable,
            });
        };
        let ids = self.ids_of(phonemes).ok_or_else(invalid)?;
        let info = &self.info;
        if ids.is_empty() || ids.len() > info.max_ids as usize {
            return Err(invalid());
        }
        let length_scale = request
            .speed
            .filter(|speed| speed.is_finite() && *speed > 0.0)
            .map_or(info.length_scale_default, |speed| (1.0 / speed) as f32)
            .clamp(info.length_scale_min, info.length_scale_max);
        // the request's own seed when it names one (the same seed, the same bytes whatever came before); else the next of the voice's counter
        let seed = request.seed.unwrap_or_else(|| {
            self.seed = self.seed.wrapping_add(1);
            self.seed
        });
        let room = (ids.len() as u64)
            .checked_mul(u64::from(info.max_frames_per_id))
            .and_then(|frames| frames.checked_mul(u64::from(info.hop)))
            .and_then(|samples| usize::try_from(samples).ok())
            .ok_or_else(invalid)?;
        Ok(Prepared {
            ids,
            length_scale,
            seed,
            room,
        })
    }

    /// The answer of a request whose samples were made: a WAVE file or raw PCM.
    fn render_as(
        &self,
        prepared: &Prepared,
        samples: &[f32],
        raw_pcm: bool,
    ) -> ServingResult<VoiceAnswer> {
        let info = &self.info;
        let body = if raw_pcm {
            samples
                .iter()
                .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32_767.0).round() as i16).to_le_bytes())
                .collect()
        } else {
            tenta_tts::wav::encode_pcm16(samples, info.sample_rate)
        };
        Ok(VoiceAnswer {
            content_type: if raw_pcm { "audio/pcm" } else { "audio/wav" },
            body,
            license: None,
            seed: Some(prepared.seed),
            audio_millis: Some(samples.len() as u64 * 1000 / u64::from(info.sample_rate.max(1))),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A refused row of a batched voice call is the executor's, whatever its status** (the review of 683915e6a: a
    /// row's `INVALID` was answered `400`, and the CPU's `INVALID` also covers its own faults, so the server's fault
    /// was reported as the client's): `500`, never told to retry.
    ///
    /// **Mutation.** Answer an `INVALID` row as the request's: this fails.
    #[test]
    fn a_refused_row_is_the_executors_whatever_its_status() {
        use tenta_device::plugin::Status;
        for status in [Status::INVALID.0, Status::BUSY.0, Status::UNSUPPORTED.0] {
            let refused = refused_row(status);
            assert!(
                matches!(refused, ServingRefusal::ExecutorRefused { .. }),
                "{refused:?}"
            );
            assert_eq!(
                (refused.http_status(), refused.retry_after_seconds()),
                (500, None)
            );
        }
    }

    fn model() -> VoiceSpeechModel<impl Speak> {
        let voice = VoiceMetadata {
            sample_rate: 22_050,
            hop: 1,
            max_frames_per_id: 1,
            symbol_count: 4,
            speaker_count: 1,
            noise_scale_bits: 0,
            length_scale_bits: 0,
            noise_w_bits: 0,
            language: "en-us".to_owned(),
            license: "cc0".to_owned(),
            phonemes: vec![
                ('$' as u32, vec![2]),
                ('^' as u32, vec![1]),
                ('_' as u32, vec![0]),
                ('a' as u32, vec![3]),
            ],
            convs: Vec::new(),
        };
        let info = VoiceInfoRepr {
            struct_size: std::mem::size_of::<VoiceInfoRepr>(),
            sample_rate: 22_050,
            id_count: 4,
            max_ids: 16,
            max_frames_per_id: 1,
            hop: 1,
            max_in_flight: 1,
            working_set_bytes: 0,
            noise_scale_default: 0.667,
            length_scale_default: 1.0,
            noise_w_default: 0.8,
            length_scale_min: 0.5,
            length_scale_max: 2.0,
            reserved: 0,
        };
        // a voice whose samples are a function of the seed it is given, as a real voice's noise is
        VoiceSpeechModel::new(
            "test",
            &voice,
            info,
            |input: &SynthesisInput<'_>, samples: &mut [f32]| {
                for (at, sample) in samples.iter_mut().take(4).enumerate() {
                    *sample = (input.seed % 97) as f32 / 100.0 + at as f32 / 1000.0;
                }
                Ok(4)
            },
        )
    }

    fn ask(seed: Option<u64>) -> VoiceRequest<'static> {
        VoiceRequest {
            input: None,
            phonemes: Some("a"),
            speed: None,
            raw_pcm: true,
            seed,
            voice: None,
            language: None,
            steps: None,
            reference: None,
        }
    }

    /// **A request's seed is the voice's noise, whatever the process has done before** (a defect of the first voice route: a counter was used whatever the
    /// request said, so four identical requests with `seed` 1 gave four answers): the same seed gives the same bytes after any history, the answer names the
    /// seed it used, and requests that name none draw the next of the counter.
    ///
    /// **Mutation caught:** the seed taken from the counter (or never read) whatever the request holds.
    #[test]
    fn the_same_seed_gives_the_same_bytes_after_any_history() {
        let mut voice = model();
        let first = voice.synthesize(&ask(Some(1))).expect("spoken");
        let _ = voice.synthesize(&ask(None)).expect("spoken");
        let _ = voice.synthesize(&ask(Some(5))).expect("spoken");
        let again = voice.synthesize(&ask(Some(1))).expect("spoken");
        assert_eq!(first.body, again.body);
        assert_eq!(first.seed, Some(1));
        let other = voice.synthesize(&ask(Some(2))).expect("spoken");
        assert_ne!(first.body, other.body);
        // no seed: the counter, which moves a request at a time (it was at one after the unseeded request above)
        let a = voice.synthesize(&ask(None)).expect("spoken");
        let b = voice.synthesize(&ask(None)).expect("spoken");
        assert_eq!((a.seed, b.seed), (Some(2), Some(3)));
        assert_ne!(a.body, b.body);
        // four samples of 22.05 kHz audio, in milliseconds
        assert_eq!(first.audio_millis, Some(0));
    }

    /// A speaker that speaks several requests at once, as the CPU backend does (ABI 43): four a call, four samples a row from its seed; it records the size of each call.
    struct Batching {
        calls: std::rc::Rc<std::cell::RefCell<Vec<usize>>>,
    }

    impl Speak for Batching {
        fn speak(&mut self, input: &SynthesisInput<'_>, samples: &mut [f32]) -> ServingResult<u64> {
            for (at, sample) in samples.iter_mut().take(4).enumerate() {
                *sample = (input.seed % 97) as f32 / 100.0 + at as f32 / 1000.0;
            }
            Ok(4)
        }

        fn rows(&self) -> usize {
            4
        }

        fn speak_rows(
            &mut self,
            inputs: &[SynthesisInput<'_>],
            destinations: &mut [&mut [f32]],
        ) -> ServingResult<Vec<SynthesisAnswerRepr>> {
            self.calls.borrow_mut().push(inputs.len());
            let mut answers = Vec::new();
            for (input, destination) in inputs.iter().zip(destinations.iter_mut()) {
                let written = self.speak(input, destination)?;
                answers.push(SynthesisAnswerRepr {
                    written,
                    status: 0,
                    reserved: 0,
                });
            }
            Ok(answers)
        }
    }

    fn batching_model(
        calls: &std::rc::Rc<std::cell::RefCell<Vec<usize>>>,
    ) -> VoiceSpeechModel<Batching> {
        let plain = model();
        VoiceSpeechModel::new(
            "test",
            &VoiceMetadata {
                sample_rate: 22_050,
                hop: 1,
                max_frames_per_id: 1,
                symbol_count: 4,
                speaker_count: 1,
                noise_scale_bits: 0,
                length_scale_bits: 0,
                noise_w_bits: 0,
                language: "en-us".to_owned(),
                license: "cc0".to_owned(),
                phonemes: vec![
                    ('$' as u32, vec![2]),
                    ('^' as u32, vec![1]),
                    ('_' as u32, vec![0]),
                    ('a' as u32, vec![3]),
                ],
                convs: Vec::new(),
            },
            plain.info,
            Batching {
                calls: std::rc::Rc::clone(calls),
            },
        )
    }

    fn owned(phonemes: &str, seed: u64) -> OwnedVoiceRequest {
        OwnedVoiceRequest {
            input: String::new(),
            speed: None,
            raw_pcm: true,
            seed: Some(seed),
            voice: None,
            language: None,
            steps: None,
            phonemes: Some(phonemes.to_owned()),
            reference: None,
            stream: false,
        }
    }

    /// **The requests waiting are spoken as calls of up to the backend's rows, each answered as it would have been alone** (ABI 43 group 40): seven waiting requests (one the voice cannot take) are taken four at a time and make
    /// two calls of three rows, every answer is the single road's, and a request the voice cannot take (a phoneme it has no id for) is answered at once without taking a row.
    ///
    /// **Mutation caught:** a call that takes more than the backend's rows, a request waited for beyond the ones already there, a refused request spoken, or an answer taken from the
    /// wrong row.
    #[test]
    fn the_waiting_requests_are_spoken_as_calls_and_answered_as_they_would_be_alone() {
        let calls = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut voice = batching_model(&calls);
        assert_eq!(voice.voice_concurrency(), 4);
        let mut waiting: std::collections::VecDeque<(OwnedVoiceRequest, usize)> = (1..=6_u64)
            .map(|seed| (owned("a", seed), seed as usize))
            .collect();
        waiting.insert(2, (owned("z", 9), 99));
        let mut answers: Vec<(usize, ServingResult<VoiceAnswer>)> = Vec::new();
        voice
            .synthesize_stream(&mut |_block| waiting.pop_front(), &mut |tag, answer| {
                answers.push((tag, answer));
            })
            .expect("a stream");
        assert_eq!(
            *calls.borrow(),
            vec![3, 3],
            "four requests are taken at a time, the refused one takes no row"
        );
        assert_eq!(answers.len(), 7);
        for (tag, answer) in &answers {
            if *tag == 99 {
                assert!(matches!(
                    answer,
                    Err(ServingRefusal::Speech {
                        code: SpeechCode::InputInvalid
                    })
                ));
                continue;
            }
            let alone = voice
                .synthesize(&VoiceRequest {
                    input: None,
                    phonemes: Some("a"),
                    speed: None,
                    raw_pcm: true,
                    seed: Some(*tag as u64),
                    voice: None,
                    language: None,
                    steps: None,
                    reference: None,
                })
                .expect("alone");
            let batched = answer.as_ref().expect("a batched answer");
            assert_eq!(batched.body, alone.body, "request {tag}");
            assert_eq!(batched.seed, Some(*tag as u64));
        }
    }
}
