// =============================================================================
// File: transcribe.rs
// Description: The window loop and the decoding loop of Whisper over a SpeechBackend: language detection, per-window greedy or sampled decoding with logit filters, temperature fallback, silence skipping, previous-text carry, and long-form seeking.
// Example: let transcript = transcribe(&mut backend, &text, &layout, &spectrogram, &options, &mut draw)?;
// =============================================================================

use tenta_audio::mel::Spectrogram;

use crate::decision::{
    FallbackThresholds, TEMPERATURES, average_log_probability, detect_language, needs_fallback,
    no_speech_probability, sample, skip_as_silence,
};
use crate::filters::Filters;
use crate::segments::{WINDOW_FRAMES, split};
use crate::tokens::{DECODER_CONTEXT, LayoutError, Task, TokenLayout};

/// **What a backend does for the loop**: the encoder on a mel window and a decoder that keeps its own tokens. No tensor
/// crosses this boundary, only a window in and logits rows out.
pub trait SpeechBackend {
    /// The backend's refusal.
    type Error: core::fmt::Debug;

    /// Runs the encoder on `mel` (`bins x 3000`, row-major) and keeps its product for the decoder's cross-attention.
    ///
    /// # Errors
    ///
    /// The backend's own.
    fn encode(&mut self, mel: &[f32]) -> Result<(), Self::Error>;

    /// Forgets the decoder's own tokens; the encoder product stays.
    ///
    /// # Errors
    ///
    /// The backend's own.
    fn reset_decoder(&mut self) -> Result<(), Self::Error>;

    /// Feeds `tokens` after those already fed and returns the logits rows (the whole vocabulary) at `rows`, indices
    /// into `tokens`.
    ///
    /// # Errors
    ///
    /// The backend's own.
    fn feed(&mut self, tokens: &[u32], rows: &[usize]) -> Result<Vec<Vec<f32>>, Self::Error>;
}

/// **The host's text side**: tokens to text, and the compressed size of text for the compression ratio.
pub trait TextCodec {
    /// The text of `tokens`.
    fn decode(&self, tokens: &[u32]) -> String;
    /// The length of `bytes` after zlib compression (the reference measures repetition with it).
    fn compressed_len(&self, bytes: &[u8]) -> usize;
}

/// **What a request asks for.**
#[derive(Clone, Debug)]
pub struct TranscribeOptions {
    /// A language code, or `None` to detect it on the first window.
    pub language: Option<String>,
    /// Transcribe or translate.
    pub task: Task,
    /// Whether timestamps are decoded (segments need them).
    pub timestamps: bool,
    /// The temperatures tried in turn.
    pub temperatures: Vec<f32>,
    /// The fallback and skip thresholds.
    pub thresholds: FallbackThresholds,
    /// Whether each window is prompted with the previous text.
    pub condition_on_previous_text: bool,
    /// Tokens the first window is prompted with.
    pub initial_prompt: Vec<u32>,
    /// The always-suppressed tokens (see `filters::always_suppressed`) plus the tokenizer's non-speech symbols.
    pub suppress: Vec<u32>,
    /// The tokens suppressed at the first position: a single space, and the end of text.
    pub blank: Vec<u32>,
    /// The latest first timestamp, in 0.02 s steps.
    pub max_initial_timestamp_index: Option<usize>,
}

impl TranscribeOptions {
    /// The reference's defaults for `layout`.
    #[must_use]
    pub fn defaults(layout: &TokenLayout, blank: Vec<u32>) -> Self {
        Self {
            language: None,
            task: Task::Transcribe,
            timestamps: true,
            temperatures: TEMPERATURES.to_vec(),
            thresholds: FallbackThresholds::default(),
            condition_on_previous_text: true,
            initial_prompt: Vec::new(),
            suppress: crate::filters::always_suppressed(layout),
            blank,
            max_initial_timestamp_index: Some(50),
        }
    }
}

/// One segment of the answer.
#[derive(Clone, Debug, PartialEq)]
pub struct Transcribed {
    /// Its position in the answer.
    pub id: usize,
    /// Seconds.
    pub start: f64,
    /// Seconds.
    pub end: f64,
    /// Its text.
    pub text: String,
    /// Its tokens, timestamps included.
    pub tokens: Vec<u32>,
    /// The window's average log-probability.
    pub average_log_probability: f32,
    /// The window's no-speech probability.
    pub no_speech_probability: f32,
    /// The window's compression ratio.
    pub compression_ratio: f32,
    /// The temperature the window was decoded at.
    pub temperature: f32,
}

/// The answer.
#[derive(Clone, Debug, PartialEq)]
pub struct Transcript {
    /// The language used or detected.
    pub language: Option<String>,
    /// The segments, in order.
    pub segments: Vec<Transcribed>,
    /// The seconds of audio.
    pub duration: f64,
}

impl Transcript {
    /// The segments' text, joined as the reference joins it.
    #[must_use]
    pub fn text(&self) -> String {
        self.segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect()
    }
}

/// Why a transcription stopped.
#[derive(Debug)]
pub enum TranscribeError<E> {
    /// The backend refused.
    Backend(E),
    /// The prompt could not be built (an unknown language, a translation asked of an English-only model).
    Layout(LayoutError),
    /// The backend answered a row that is not the whole vocabulary.
    BadRow,
    /// Every logit of a row was masked: no token can be chosen.
    NoToken,
}

impl<E> From<LayoutError> for TranscribeError<E> {
    fn from(error: LayoutError) -> Self {
        Self::Layout(error)
    }
}

/// **The uniform draws of one request's sampling at a temperature above zero**: xorshift64* from a constant seed, so
/// the draws are a function of the request alone, never of the batch it runs in, the other requests or the step order.
pub fn request_draw() -> impl FnMut() -> f32 {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1_u64 << 24) as f32
    }
}

/// One finished decoding of one window.
struct Attempt {
    tokens: Vec<u32>,
    average_log_probability: f32,
    no_speech: Option<f32>,
    compression_ratio: f32,
    /// The bytes the decoded text compresses to.
    compressed_bytes: usize,
    temperature: f32,
    /// Whether no attempt passed its checks and this one was picked among those made.
    exhausted: bool,
    /// Whether the decoding ended with the end of text rather than the length limit.
    finished: bool,
}

/// **Transcribes a spectrogram that was computed over the audio with 30 s of zeros appended**: every window is the
/// padded audio's own log-mel, the frames past the clip that silence's (see `window_of`). `content_frames` is the real audio's frames (`samples / 160`); `draw` yields uniform values
/// in `[0, 1)` for sampling at a temperature above zero, from the project's seeded sampler.
///
/// # Errors
///
/// [`TranscribeError`].
pub fn transcribe<B: SpeechBackend>(
    backend: &mut B,
    text: &dyn TextCodec,
    layout: &TokenLayout,
    spectrogram: &Spectrogram,
    content_frames: usize,
    options: &TranscribeOptions,
    draw: &mut dyn FnMut() -> f32,
) -> Result<Transcript, TranscribeError<B::Error>> {
    let hop_seconds = 160.0 / 16_000.0;
    let mut language = options.language.clone();
    let mut segments: Vec<Transcribed> = Vec::new();
    let mut all_tokens: Vec<u32> = options.initial_prompt.clone();
    let mut prompt_reset_since = 0_usize;
    let mut seek = 0_usize;
    let mut detected = false;
    while seek < content_frames {
        let window_frames = WINDOW_FRAMES.min(content_frames - seek);
        let time_offset = seek as f64 * hop_seconds;
        let window_seconds = window_frames as f64 * hop_seconds;
        backend
            .encode(&window_of(spectrogram, seek))
            .map_err(TranscribeError::Backend)?;
        if language.is_none() && layout.is_multilingual() && !detected {
            detected = true;
            language = detect(backend, layout)?;
        }
        let start = layout.start_sequence(language.as_deref(), options.task, options.timestamps)?;
        let previous = all_tokens.get(prompt_reset_since..).unwrap_or_default();
        let prompt = if previous.is_empty() {
            start.clone()
        } else {
            layout.with_previous_text(previous, &start)
        };
        let attempt = decode_with_fallback(backend, text, layout, options, &prompt, draw)?;
        if skip_as_silence(
            &options.thresholds,
            attempt.average_log_probability,
            attempt.no_speech,
        ) {
            seek += window_frames;
            continue;
        }
        let cut = split(
            &attempt.tokens,
            layout,
            time_offset,
            window_frames,
            window_seconds,
        );
        let first_new = segments.len();
        for piece in &cut.segments {
            let words: Vec<u32> = piece
                .tokens
                .iter()
                .copied()
                .filter(|t| *t < layout.eot)
                .collect();
            let empty = piece.start == piece.end || words.is_empty();
            segments.push(Transcribed {
                id: segments.len(),
                start: piece.start,
                end: piece.end,
                text: if empty {
                    String::new()
                } else {
                    text.decode(&words)
                },
                tokens: if empty {
                    Vec::new()
                } else {
                    piece.tokens.clone()
                },
                average_log_probability: attempt.average_log_probability,
                no_speech_probability: attempt.no_speech.unwrap_or(0.0),
                compression_ratio: attempt.compression_ratio,
                temperature: attempt.temperature,
            });
        }
        for segment in segments.iter().skip(first_new) {
            all_tokens.extend_from_slice(&segment.tokens);
        }
        if !options.condition_on_previous_text
            || attempt.temperature > 0.5
            || attempt.exhausted
            || attempt.compression_ratio > options.thresholds.compression_ratio
        {
            prompt_reset_since = all_tokens.len();
        }
        seek += cut.advance_frames.max(1);
    }
    segments.retain(|segment| !segment.text.is_empty());
    for (id, segment) in segments.iter_mut().enumerate() {
        segment.id = id;
    }
    Ok(Transcript {
        language,
        segments,
        duration: content_frames as f64 * hop_seconds,
    })
}

/// **A window's mel, `bins x 3000`: the padded audio's own log-mel** (the coordinator's decision of
/// 2026-10-27, TF-P02-118). The spectrogram is computed over the audio with 30 s of zeros appended,
/// so the frames past the clip are the log-mel of that silence, as whisper.cpp and the Hugging Face
/// processor feed them (and as the model was trained, on 30 s of padded audio). openai/whisper's
/// `transcribe` (20250625, lines 283-286) instead cuts the segment to the content and pads the
/// *log-mel* with zeros; that is a deliberate departure. Only frames past the spectrogram's own end
/// are zero (`Spectrogram::window`).
fn window_of(spectrogram: &Spectrogram, seek: usize) -> Vec<f32> {
    spectrogram.window(seek)
}

/// **Language detection**: one decoder step over `<|startoftranscript|>` alone, the argmax over the language tokens.
fn detect<B: SpeechBackend>(
    backend: &mut B,
    layout: &TokenLayout,
) -> Result<Option<String>, TranscribeError<B::Error>> {
    backend.reset_decoder().map_err(TranscribeError::Backend)?;
    let rows = backend
        .feed(&[layout.sot], &[0])
        .map_err(TranscribeError::Backend)?;
    let row = rows.first().ok_or(TranscribeError::BadRow)?;
    Ok(detect_language(row, layout)
        .and_then(|(token, _)| layout.language_code(token))
        .map(str::to_owned))
}

/// **Decodes a window at each temperature in turn until one passes the fallback checks, or the ladder stops early
/// ([`FallbackThresholds::stops_after`])** (see
/// [`better`] for what is kept when none does, the one departure from the reference).
fn decode_with_fallback<B: SpeechBackend>(
    backend: &mut B,
    text: &dyn TextCodec,
    layout: &TokenLayout,
    options: &TranscribeOptions,
    prompt: &[u32],
    draw: &mut dyn FnMut() -> f32,
) -> Result<Attempt, TranscribeError<B::Error>> {
    let mut best: Option<Attempt> = None;
    let (mut attempts_made, mut only_unsure) = (0_usize, true);
    for &temperature in &options.temperatures {
        let attempt = decode_once(backend, text, layout, options, prompt, temperature, draw)?;
        if !needs_fallback(
            &options.thresholds,
            attempt.compression_ratio,
            attempt.compressed_bytes,
            attempt.average_log_probability,
            attempt.no_speech,
            attempt.finished,
        ) {
            return Ok(attempt);
        }
        only_unsure &=
            attempt.finished && attempt.compression_ratio <= options.thresholds.compression_ratio;
        attempts_made += 1;
        best = Some(match best {
            Some(held) if !better(&attempt, &held) => held,
            _ => attempt,
        });
        if options.thresholds.stops_after(attempts_made, only_unsure) {
            break;
        }
    }
    best.map(|attempt| Attempt {
        exhausted: true,
        ..attempt
    })
    .ok_or(TranscribeError::NoToken)
}

/// **Whether `candidate` beats `held` when every temperature failed its checks**: a higher average log-probability
/// (a tie keeps the earlier, cooler attempt; a `NaN` never wins and is replaced by any number). The reference keeps the
/// last attempt, the hottest and so the least reliable one: speech that merely repeats itself (a sentence said twice in
/// a window passes the compression threshold at no temperature) would be answered by a random draw at temperature 1.
/// The cost: a confident repetition loop can outscore its cooler retries; the compression check that flagged it
/// is not consulted again.
fn better(candidate: &Attempt, held: &Attempt) -> bool {
    candidate.average_log_probability > held.average_log_probability
        || (held.average_log_probability.is_nan() && !candidate.average_log_probability.is_nan())
}

fn decode_once<B: SpeechBackend>(
    backend: &mut B,
    text: &dyn TextCodec,
    layout: &TokenLayout,
    options: &TranscribeOptions,
    prompt: &[u32],
    temperature: f32,
    draw: &mut dyn FnMut() -> f32,
) -> Result<Attempt, TranscribeError<B::Error>> {
    backend.reset_decoder().map_err(TranscribeError::Backend)?;
    let sot_index = prompt.iter().position(|t| *t == layout.sot).unwrap_or(0);
    let last_index = prompt.len().saturating_sub(1);
    let rows = backend
        .feed(prompt, &[sot_index, last_index])
        .map_err(TranscribeError::Backend)?;
    let (at_sot, mut row) = match (rows.first(), rows.get(1)) {
        (Some(a), Some(b)) => (a.clone(), b.clone()),
        _ => return Err(TranscribeError::BadRow),
    };
    if row.len() != layout.n_vocab {
        return Err(TranscribeError::BadRow);
    }
    let no_speech = no_speech_probability(&at_sot, layout);
    let filters = Filters::new(
        layout,
        &options.suppress,
        &options.blank,
        options.timestamps,
        options.max_initial_timestamp_index,
    );
    let sample_len = DECODER_CONTEXT / 2;
    let mut sampled: Vec<u32> = Vec::new();
    let mut sum_logprob = 0.0_f32;
    let mut finished = false;
    loop {
        let known = filters.apply(&mut row, &sampled);
        let (token, logprob) = if temperature > 0.0 {
            sample(&row, temperature, draw(), known)
        } else {
            crate::decision::greedy_known(&row, known)
        }
        .ok_or(TranscribeError::NoToken)?;
        sum_logprob += logprob;
        if token == layout.eot {
            finished = true;
            break;
        }
        sampled.push(token);
        if sampled.len() >= sample_len || prompt.len() + sampled.len() >= DECODER_CONTEXT {
            break;
        }
        let rows = backend
            .feed(&[token], &[0])
            .map_err(TranscribeError::Backend)?;
        row = rows.into_iter().next().ok_or(TranscribeError::BadRow)?;
        if row.len() != layout.n_vocab {
            return Err(TranscribeError::BadRow);
        }
    }
    let words: Vec<u32> = sampled
        .iter()
        .copied()
        .filter(|t| *t < layout.eot)
        .collect();
    let decoded = text.decode(&words);
    let trimmed = decoded.trim();
    let compressed = text.compressed_len(trimmed.as_bytes()).max(1);
    Ok(Attempt {
        average_log_probability: average_log_probability(sum_logprob, sampled.len()),
        no_speech,
        compression_ratio: trimmed.len() as f32 / compressed as f32,
        compressed_bytes: compressed,
        temperature,
        exhausted: false,
        finished,
        tokens: sampled,
    })
}
