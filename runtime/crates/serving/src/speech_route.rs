// =============================================================================
// File: speech_route.rs
// Description: The speech route's port and its answer: the SpeechModel a loop owns, the read of a /v1/audio/transcriptions form under its bounds, and the typed refusals.
// Example: let answer = HttpServer::serve_speech(ask, Ok(()), &mut models);
// =============================================================================

//! **`POST /v1/audio/transcriptions`, backend-neutral** (`TF-P02-081`, slice 5). The route reads one
//! bounded multipart form, authenticates before it looks inside it, finds the named model among the
//! speech models the loop holds, and hands it the audio and the options. What a model does with them
//! (decode, resample, log-mel, the decision loops over its backend's group 32 words) is behind
//! [`SpeechModel`]; nothing here knows a backend.
//!
//! The answer is one body in one of five formats; a refusal is the OpenAI error object with the
//! typed code of [`ServingRefusal::Speech`].

use std::net::TcpStream;

use tenta_whisper::Task;
use tenta_whisper::format::TranscriptionFormat;

use crate::auth::PresentedCredential;
use crate::error::{ServingRefusal, ServingResult, SpeechCode};
use crate::http::HttpResponse;
use crate::keepalive::KeptConnection;
use crate::multipart::SpeechForm;

/// The route.
pub const TRANSCRIPTIONS_ROUTE: (&str, &str) = ("POST", "/v1/audio/transcriptions");

/// The same loop with the task `translate`: the speech into English text.
pub const TRANSLATIONS_ROUTE: (&str, &str) = ("POST", "/v1/audio/translations");

/// **The text-to-speech route** (`TF-P02-082`): a JSON body `{"model", "input" | "phonemes",
/// "response_format", "speed", "reference_audio", "stream"}`, answered with audio.
pub const SPEECH_ROUTE: (&str, &str) = ("POST", "/v1/audio/speech");

/// **The most bytes a `/v1/audio/speech` body may have**: 16 MiB, a minute's reference recording of 48 kHz stereo
/// 16-bit samples sent base64 (`reference_audio`) beside its text.
pub const SPEECH_REQUEST_BYTES: u64 = 16 << 20;

/// The default bound on an upload's `Content-Length`: 64 MiB, a little over half an hour of 16 kHz
/// 16-bit mono. A deployment lowers it; a server without speech models does not serve the route.
pub const DEFAULT_SPEECH_UPLOAD_BYTES: u64 = 64 << 20;

/// What a speech model is asked.
#[derive(Clone, Debug)]
pub struct SpeechRequest<'a> {
    /// The uploaded file's bytes.
    pub audio: &'a [u8],
    /// The `language` field, when given.
    pub language: Option<&'a str>,
    /// The `prompt` field, when given.
    pub prompt: Option<&'a str>,
    /// The `temperature` field, when given.
    pub temperature: Option<f64>,
    /// The format the answer is rendered in.
    pub format: TranscriptionFormat,
    /// Transcribe in the spoken language, or translate into English.
    pub task: Task,
}

/// **A [`SpeechRequest`] that owns its fields**, for a request that is read on one thread and
/// transcribed on another.
#[derive(Clone, Debug)]
pub struct OwnedSpeechRequest {
    /// The uploaded file's bytes.
    pub audio: Vec<u8>,
    /// The `language` field, when given.
    pub language: Option<String>,
    /// The `prompt` field, when given.
    pub prompt: Option<String>,
    /// The `temperature` field, when given.
    pub temperature: Option<f64>,
    /// The format the answer is rendered in.
    pub format: TranscriptionFormat,
    /// Transcribe in the spoken language, or translate into English.
    pub task: Task,
}

impl OwnedSpeechRequest {
    /// The same request, borrowed.
    #[must_use]
    pub fn borrowed(&self) -> SpeechRequest<'_> {
        SpeechRequest {
            audio: &self.audio,
            language: self.language.as_deref(),
            prompt: self.prompt.as_deref(),
            temperature: self.temperature,
            format: self.format,
            task: self.task,
        }
    }
}

/// A rendered answer: its media type and its body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeechAnswer {
    /// The `Content-Type`.
    pub content_type: &'static str,
    /// The body.
    pub body: String,
}

/// What a voice is asked.
#[derive(Clone, Debug, PartialEq)]
pub struct VoiceRequest<'a> {
    /// The text to speak, when the request gave text.
    pub input: Option<&'a str>,
    /// The phoneme string to speak, when the request gave one (the voice's own phoneme alphabet).
    pub phonemes: Option<&'a str>,
    /// The `speed` field: 1.0 is the voice's own pace; above it is faster.
    pub speed: Option<f64>,
    /// Whether the answer is raw 16-bit PCM (`pcm`) rather than a WAVE file (`wav`).
    pub raw_pcm: bool,
    /// The `seed` field: the voice's noise is a function of it (a voice that draws noise; others ignore it).
    pub seed: Option<u64>,
    /// The `voice` field: the name of a style the voice model holds (a voice with styles; others ignore it).
    pub voice: Option<&'a str>,
    /// The `language` field: the language the text is in (a voice that reads several; others ignore it).
    pub language: Option<&'a str>,
    /// The `steps` field: the voice's refinement steps (a voice with steps; others ignore it).
    pub steps: Option<u32>,
    /// **The `reference_audio` field**, a recording's file bytes (a WAVE file, sent base64 or as a `data:` URL): the
    /// voice a voice that clones speaks in (others ignore it).
    pub reference: Option<&'a [u8]>,
}

/// **A [`VoiceRequest`] that owns its fields**, for a request that is read on the loop and spoken while others are read (a voice that
/// speaks several requests at once, [`SpeechModel::voice_concurrency`]). Only a voice that reads text (`reads_text`) takes this road.
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedVoiceRequest {
    /// The text to speak.
    pub input: String,
    /// The `speed` field.
    pub speed: Option<f64>,
    /// Whether the answer is raw 16-bit PCM.
    pub raw_pcm: bool,
    /// The `seed` field.
    pub seed: Option<u64>,
    /// The `voice` field.
    pub voice: Option<String>,
    /// The `language` field.
    pub language: Option<String>,
    /// The `steps` field.
    pub steps: Option<u32>,
    /// The `phonemes` field: the voice's own alphabet, which a voice that is given phonemes (Piper) takes in place of text.
    pub phonemes: Option<String>,
    /// The `reference_audio` field's recording, decoded.
    pub reference: Option<Vec<u8>>,
    /// **The `stream` field** (`true`): the client takes the audio as it is spoken, the head and the first part as soon
    /// as there is one, the connection's close its end. A voice that speaks a request whole answers it whole.
    pub stream: bool,
}

impl OwnedVoiceRequest {
    /// The same request, borrowed.
    #[must_use]
    pub fn borrowed(&self) -> VoiceRequest<'_> {
        VoiceRequest {
            input: Some(&self.input),
            phonemes: self.phonemes.as_deref(),
            speed: self.speed,
            raw_pcm: self.raw_pcm,
            seed: self.seed,
            voice: self.voice.as_deref(),
            language: self.language.as_deref(),
            steps: self.steps,
            reference: self.reference.as_deref(),
        }
    }
}

/// A rendered audio answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiceAnswer {
    /// The `Content-Type`.
    pub content_type: &'static str,
    /// The audio bytes.
    pub body: Vec<u8>,
    /// The licence of the model that made it, named in the `X-Tenta-Model-License` header (`None`: no notice).
    pub license: Option<&'static str>,
    /// The seed the noise was drawn from (`X-Tenta-Seed`): the request's, else the one the voice chose; `None` for a voice that draws none.
    pub seed: Option<u64>,
    /// The length of the audio in milliseconds (`X-Tenta-Audio-Seconds`, written in seconds).
    pub audio_millis: Option<u64>,
}

/// **A loaded speech model**, owned by the loop that serves it.
pub trait SpeechModel {
    /// The catalog name it is served under.
    fn model(&self) -> &str;

    /// Speaks `request` (a voice model). A model that is not a voice refuses it as `model_not_speech`.
    ///
    /// # Errors
    ///
    /// [`ServingRefusal::Speech`] for the client's input; any other refusal for the server's.
    fn synthesize(&mut self, request: &VoiceRequest<'_>) -> ServingResult<VoiceAnswer> {
        let _ = request;
        Err(ServingRefusal::Speech {
            code: SpeechCode::ModelNotSpeech,
        })
    }

    /// The espeak-style language of a voice (`en-us`), which picks the phonemizer the host runs on
    /// `input`. `None` for a model that is not a voice.
    fn voice_language(&self) -> Option<&str> {
        None
    }

    /// Whether the voice reads `input` itself (its own indexer, no phonemes): the route then hands it the text
    /// as it came, and the host runs no phonemizer.
    fn reads_text(&self) -> bool {
        false
    }

    /// How many voice requests this model speaks at once. One unless the model batches them; above one the loop reads a request
    /// whenever one arrives and hands it to [`Self::synthesize_stream`] (only for a voice that [`Self::reads_text`]).
    fn voice_concurrency(&self) -> usize {
        1
    }

    /// **Speaks a stream of requests, as many at once as [`Self::voice_concurrency`] allows.** `intake(block)` answers the next request
    /// and the tag it is finished under, or `None` when there is none right now (with `block`, when there will be none); `finish` is called
    /// once a request, in the order requests complete. The default speaks them one after another.
    ///
    /// # Errors
    ///
    /// The model's own, for a failure that ends the stream; a request's refusal goes to `finish`.
    fn synthesize_stream(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(OwnedVoiceRequest, usize)>,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
    ) -> ServingResult<()> {
        while let Some((request, tag)) = intake(true) {
            let answer = self.synthesize(&request.borrowed());
            finish(tag, answer);
        }
        Ok(())
    }

    /// **[`Self::synthesize_stream`] for clients that take their audio as it is spoken**: `part(tag, answer)` hands a
    /// request that asked to stream ([`OwnedVoiceRequest::stream`]) a part of its audio as soon as it is made, the first
    /// part carrying the answer's head (its content type, licence and seed) and its bytes the start of the body, every
    /// later part only bytes; such a request's `finish` then carries its length and no body. A request that was handed no
    /// part is answered whole by `finish`. `part` answers whether the part reached its client: a part that did not (the
    /// client went away, or a write timed out part way through) ends its request, its seat given back, and `finish` is
    /// handed `ClientDeparted`, never a later part (a missing piece would misalign every sample after it). The
    /// default hands no part.
    ///
    /// # Errors
    ///
    /// As [`Self::synthesize_stream`].
    fn synthesize_stream_parts(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(OwnedVoiceRequest, usize)>,
        part: &mut dyn FnMut(usize, VoiceAnswer) -> bool,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
    ) -> ServingResult<()> {
        let _ = part;
        self.synthesize_stream(intake, finish)
    }

    /// Transcribes `request` end to end.
    ///
    /// # Errors
    ///
    /// [`ServingRefusal::Speech`] for the client's input; any other refusal for the server's.
    fn transcribe(&mut self, request: &SpeechRequest<'_>) -> ServingResult<SpeechAnswer>;

    /// How many requests this model transcribes at once. One unless the model batches them.
    fn concurrency(&self) -> usize {
        1
    }

    /// **Transcribes a stream of requests, as many at once as [`Self::concurrency`] allows.**
    /// `intake(block)` answers the next request and the tag it is finished under, or `None` when
    /// there is none (with `block`, when there will be none); `finish` is called once a request, in
    /// the order requests complete. The default runs them one after another.
    ///
    /// # Errors
    ///
    /// The model's own, for a failure that ends the stream; a request's refusal goes to `finish`.
    fn transcribe_stream(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(OwnedSpeechRequest, usize)>,
        finish: &mut dyn FnMut(usize, ServingResult<SpeechAnswer>),
    ) -> ServingResult<()> {
        while let Some((request, tag)) = intake(true) {
            let answer = self.transcribe(&request.borrowed());
            finish(tag, answer);
        }
        Ok(())
    }
}

/// **A transcription request that was read and not yet answered**: the credential it presented, its
/// whole form, and the connection to answer on. The loop that owns the entry authenticates it and
/// calls [`crate::server::HttpServer::serve_speech`].
pub struct SpeechAsk {
    /// What the request presented.
    pub credential: PresentedCredential,
    pub(crate) body: Vec<u8>,
    pub(crate) boundary: String,
    /// Whether the route was the translations one.
    pub(crate) translate: bool,
    /// Whether the body is a `/v1/audio/speech` JSON request.
    pub(crate) voice: bool,
    /// The connection to answer on.
    pub stream: TcpStream,
    /// Its keep-alive state.
    pub connection: KeptConnection,
}

impl SpeechAsk {
    /// The model this form names among `names` and the request it makes ([`read_form`], under the
    /// task the route stands for).
    ///
    /// # Errors
    ///
    /// [`read_form`]'s.
    pub fn read(&self, names: &[&str]) -> ServingResult<(usize, OwnedSpeechRequest)> {
        let task = if self.translate {
            Task::Translate
        } else {
            Task::Transcribe
        };
        read_form(&self.body, &self.boundary, task, names)
    }
}

impl SpeechAsk {
    /// **The voice this `/v1/audio/speech` ask names among `names` and the request it makes**, for a voice that reads text
    /// ([`answer_voice`]'s checks, in the same order).
    ///
    /// # Errors
    ///
    /// `model_not_speech` for an ask that is not a voice request or names no model of `names`; `input_invalid` for a body that is not UTF-8 or has
    /// no `input`; `response_format_unknown` for a format other than `wav` and `pcm`.
    pub fn read_voice(&self, names: &[&str]) -> ServingResult<(usize, OwnedVoiceRequest)> {
        if !self.voice {
            return Err(ServingRefusal::Speech {
                code: SpeechCode::ModelNotSpeech,
            });
        }
        read_voice_text(&self.body, names)
    }
}

/// The model of `names` and the text request a `/v1/audio/speech` body makes (the checks of [`answer_voice`] for a voice that reads text).
///
/// # Errors
///
/// See [`SpeechAsk::read_voice`].
pub fn read_voice_text(body: &[u8], names: &[&str]) -> ServingResult<(usize, OwnedVoiceRequest)> {
    let invalid = || ServingRefusal::Speech {
        code: SpeechCode::InputInvalid,
    };
    let text = std::str::from_utf8(body).map_err(|_| invalid())?;
    let model_name = json_string(text, "model").ok_or_else(invalid)?;
    let phonemes = json_string(text, "phonemes").filter(|s| !s.is_empty());
    // text, or phonemes alone (a voice given phonemes takes them in place of the text)
    let input = json_string(text, "input")
        .filter(|s| !s.is_empty())
        .or_else(|| phonemes.as_ref().map(|_| String::new()))
        .ok_or_else(invalid)?;
    let raw_pcm = match json_string(text, "response_format").as_deref() {
        None | Some("wav") => false,
        Some("pcm") => true,
        Some(_) => {
            return Err(ServingRefusal::Speech {
                code: SpeechCode::ResponseFormatUnknown,
            });
        }
    };
    let index =
        names
            .iter()
            .position(|name| *name == model_name)
            .ok_or(ServingRefusal::Speech {
                code: SpeechCode::ModelNotSpeech,
            })?;
    Ok((
        index,
        OwnedVoiceRequest {
            input,
            speed: json_number(text, "speed"),
            raw_pcm,
            seed: json_number(text, "seed")
                .filter(|n| n.is_finite() && *n >= 0.0)
                .map(|n| n as u64),
            voice: json_string(text, "voice"),
            language: json_string(text, "language"),
            steps: json_number(text, "steps")
                .filter(|n| n.is_finite() && *n >= 1.0)
                .map(|n| n as u32),
            phonemes,
            reference: json_reference(text)?,
            stream: json_bool(text, "stream").unwrap_or(false),
        },
    ))
}

/// **The `reference_audio` member's recording**: its base64 text, or a `data:` URL whose payload is base64, decoded.
///
/// # Errors
///
/// `input_invalid` for a member that is not base64.
fn json_reference(body: &str) -> ServingResult<Option<Vec<u8>>> {
    let Some(text) = json_string(body, "reference_audio").filter(|text| !text.is_empty()) else {
        return Ok(None);
    };
    let payload = match text.strip_prefix("data:") {
        Some(url) => url
            .split_once(";base64,")
            .map(|(_, payload)| payload)
            .unwrap_or_default(),
        None => &text,
    };
    crate::image_input::base64_decode(payload)
        .filter(|bytes| !bytes.is_empty())
        .map(Some)
        .ok_or(ServingRefusal::Speech {
            code: SpeechCode::InputInvalid,
        })
}

/// **The phonemes of `text` for a voice of `language`** (the host's, so every backend speaks the same ids; ADR-0013, group 34): English, Polish and German, `None` for any other.
#[must_use]
pub fn phonemes_for(language: &str, text: &str) -> Option<String> {
    if language.starts_with("en") {
        Some(english_phonemizer().phonemize(text))
    } else if language.starts_with("pl") {
        Some(tenta_tts::polish::PolishPhonemizer.phonemize(text))
    } else if language.starts_with("de") {
        Some(tenta_tts::german::GermanPhonemizer.phonemize(text))
    } else {
        None
    }
}

impl std::fmt::Debug for SpeechAsk {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SpeechAsk")
            .field("body_bytes", &self.body.len())
            .finish_non_exhaustive()
    }
}

/// **A form read into the model it names and the request it makes**: the form is read in place,
/// the options are checked and the model is found by name among `names` (a name no speech model
/// holds is `model_not_speech`).
///
/// # Errors
///
/// The form's refusals, `model_not_speech`, an unknown `response_format` or `language`.
pub fn read_form(
    body: &[u8],
    boundary: &str,
    task: Task,
    names: &[&str],
) -> ServingResult<(usize, OwnedSpeechRequest)> {
    let form = SpeechForm::read(body, boundary)?;
    let format = match form.response_format {
        None => TranscriptionFormat::Json,
        Some(word) => TranscriptionFormat::named(word).ok_or(ServingRefusal::Speech {
            code: SpeechCode::ResponseFormatUnknown,
        })?,
    };
    if let Some(language) = form.language
        && !tenta_whisper::tokens::LANGUAGES.contains(&language)
    {
        return Err(ServingRefusal::Speech {
            code: SpeechCode::LanguageUnknown,
        });
    }
    let index =
        names
            .iter()
            .position(|name| *name == form.model)
            .ok_or(ServingRefusal::Speech {
                code: SpeechCode::ModelNotSpeech,
            })?;
    let audio = body.get(form.file.clone()).unwrap_or_default().to_vec();
    Ok((
        index,
        OwnedSpeechRequest {
            audio,
            language: form.language.map(str::to_owned),
            prompt: form.prompt.map(str::to_owned),
            temperature: form.temperature,
            format,
            task,
        },
    ))
}

/// The answer a form earns from `models`: [`read_form`], then the model runs.
///
/// # Errors
///
/// The form's refusals, `model_not_speech`, an unknown `response_format` or `language`, and the
/// model's own.
pub fn answer_form(
    body: &[u8],
    boundary: &str,
    task: Task,
    models: &mut [&mut dyn SpeechModel],
) -> ServingResult<SpeechAnswer> {
    let names: Vec<String> = models
        .iter()
        .map(|model| model.model().to_owned())
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let (index, request) = read_form(body, boundary, task, &names)?;
    models
        .get_mut(index)
        .ok_or(ServingRefusal::Speech {
            code: SpeechCode::ModelNotSpeech,
        })?
        .transcribe(&request.borrowed())
}

/// The string member `key` of a flat JSON object, with the escapes JSON allows; `None` when absent or
/// not a string.
fn json_string(body: &str, key: &str) -> Option<String> {
    let pattern = format!("\"{key}\"");
    let mut from = 0;
    while let Some(found) = body.get(from..)?.find(&pattern) {
        let after = from + found + pattern.len();
        let rest = body.get(after..)?.trim_start();
        if let Some(rest) = rest.strip_prefix(':') {
            let rest = rest.trim_start();
            let mut chars = rest.strip_prefix('"')?.chars();
            let mut out = String::new();
            while let Some(c) = chars.next() {
                match c {
                    '"' => return Some(out),
                    '\\' => match chars.next()? {
                        'n' => out.push('\n'),
                        't' => out.push('\t'),
                        'r' => out.push('\r'),
                        'u' => {
                            let hex: String = chars.by_ref().take(4).collect();
                            out.push(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?);
                        }
                        other => out.push(other),
                    },
                    other => out.push(other),
                }
            }
            return None;
        }
        from = after;
    }
    None
}

/// The boolean member `key` of a flat JSON object.
fn json_bool(body: &str, key: &str) -> Option<bool> {
    let pattern = format!("\"{key}\"");
    let after = body.find(&pattern)? + pattern.len();
    let rest = body
        .get(after..)?
        .trim_start()
        .strip_prefix(':')?
        .trim_start();
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

/// The number member `key` of a flat JSON object.
fn json_number(body: &str, key: &str) -> Option<f64> {
    let pattern = format!("\"{key}\"");
    let after = body.find(&pattern)? + pattern.len();
    let rest = body
        .get(after..)?
        .trim_start()
        .strip_prefix(':')?
        .trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(rest.len());
    rest.get(..end)?.parse().ok()
}

/// The answer a `/v1/audio/speech` body earns from `models`.
///
/// # Errors
///
/// `input_invalid` for a body that is not UTF-8 or names neither `input` nor `phonemes`,
/// `response_format_unknown` for a format other than `wav` and `pcm`, `model_not_speech` for a name no
/// speech model holds, and the model's own.
pub fn answer_voice(
    body: &[u8],
    models: &mut [&mut dyn SpeechModel],
) -> ServingResult<VoiceAnswer> {
    let text = std::str::from_utf8(body).map_err(|_| ServingRefusal::Speech {
        code: SpeechCode::InputInvalid,
    })?;
    let model_name = json_string(text, "model").ok_or(ServingRefusal::Speech {
        code: SpeechCode::InputInvalid,
    })?;
    let input = json_string(text, "input");
    let phonemes = json_string(text, "phonemes");
    if input.as_deref().is_none_or(str::is_empty) && phonemes.as_deref().is_none_or(str::is_empty) {
        return Err(ServingRefusal::Speech {
            code: SpeechCode::InputInvalid,
        });
    }
    let raw_pcm = match json_string(text, "response_format").as_deref() {
        None | Some("wav") => false,
        Some("pcm") => true,
        Some(_) => {
            return Err(ServingRefusal::Speech {
                code: SpeechCode::ResponseFormatUnknown,
            });
        }
    };
    let model = models
        .iter_mut()
        .find(|model| model.model() == model_name)
        .ok_or(ServingRefusal::Speech {
            code: SpeechCode::ModelNotSpeech,
        })?;
    let input = input.as_deref().filter(|s| !s.is_empty());
    let mut phonemes = phonemes.filter(|s| !s.is_empty());
    let voice = json_string(text, "voice");
    let spoken_language = json_string(text, "language");
    let reference = json_reference(text)?;
    let extras = (
        json_number(text, "seed")
            .filter(|n| n.is_finite() && *n >= 0.0)
            .map(|n| n as u64),
        json_number(text, "steps")
            .filter(|n| n.is_finite() && *n >= 1.0)
            .map(|n| n as u32),
    );
    if model.reads_text() {
        // a voice that reads text (Supertonic): the text goes as it is; phonemes are not its alphabet
        let Some(input) = input else {
            return Err(ServingRefusal::Speech {
                code: SpeechCode::InputInvalid,
            });
        };
        return model.synthesize(&VoiceRequest {
            input: Some(input),
            phonemes: None,
            speed: json_number(text, "speed"),
            raw_pcm,
            seed: extras.0,
            voice: voice.as_deref(),
            language: spoken_language.as_deref(),
            steps: extras.1,
            reference: reference.as_deref(),
        });
    }
    if phonemes.is_none() {
        // Text to phonemes is the host's, so every backend speaks the same ids (ADR-0013, group 34).
        let language = model.voice_language().unwrap_or("");
        match input.and_then(|text| phonemes_for(language, text)) {
            Some(made) => phonemes = Some(made),
            None => {
                return Err(ServingRefusal::Speech {
                    code: SpeechCode::PhonemizerUnavailable,
                });
            }
        }
    }
    model.synthesize(&VoiceRequest {
        input,
        phonemes: phonemes.as_deref(),
        speed: json_number(text, "speed"),
        raw_pcm,
        seed: extras.0,
        voice: voice.as_deref(),
        language: spoken_language.as_deref(),
        steps: extras.1,
        reference: reference.as_deref(),
    })
}

fn english_phonemizer() -> &'static tenta_tts::english::EnglishPhonemizer {
    static ENGLISH: std::sync::OnceLock<tenta_tts::english::EnglishPhonemizer> =
        std::sync::OnceLock::new();
    ENGLISH.get_or_init(tenta_tts::english::EnglishPhonemizer::bundled)
}

/// A speech refusal as the OpenAI error object its clients read.
#[must_use]
pub fn refusal_body(code: &str) -> String {
    format!(
        "{{\"error\":{{\"message\":\"{code}\",\"type\":\"invalid_request_error\",\"code\":\"{code}\"}}}}"
    )
}

/// The refusal as a response: a typed body for a speech refusal, the ordinary one otherwise.
#[must_use]
pub fn refusal_response(refusal: &ServingRefusal) -> HttpResponse {
    match refusal {
        ServingRefusal::Speech { code } => HttpResponse::json(
            refusal.http_status(),
            refusal.public_reason(),
            refusal_body(code.name()),
        ),
        other => crate::server::refusal_response(other, crate::wire::WireDialect::ChatCompletions),
    }
}

#[cfg(test)]
mod tests;
