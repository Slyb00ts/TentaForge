// =============================================================================
// File: supertonic.rs
// Description: The host half of a Supertonic-3 voice (TF-P02-082): the text to ids and masks, the voice style, the duration to a latent bucket, the seeded prior, the flow-matching loop over four graphs a backend runs, and the trimmed audio.
// Example: let audio = tenta_tts::supertonic::synthesize(&mut runner, &indexer, &style, "Hello.", &SynthesisOptions::default())?;
// =============================================================================

//! **What this module is.** Supertonic-3 is four ONNX graphs (`duration_predictor`, `text_encoder`, `vector_estimator`, `vocoder`) that a tensor-graph
//! backend runs (ADR-0045); everything between them is this module's, the same on every backend: the unicode indexer's ids and the masks, the style the
//! voice carries, the duration (seconds) to latent frames and the length bucket the graphs are loaded at, the noise the flow starts from, the loop of
//! `total_step` calls of the estimator, and the cut of the vocoder's audio to the duration. The graphs are reached through [`GraphRunner`], so a test runs the
//! whole host without a card.
//!
//! **Buckets.** The graphs are specialised at load (ADR-0045 amendment of 2026-11-01): the text graphs and the estimator at one of [`TEXT_BUCKETS`] ids (the
//! smallest that holds the text, padded and masked; a longer text is the caller's to split at sentence boundaries), the estimator and the vocoder at one of
//! [`LATENT_BUCKETS`] latent frames (the smallest that holds the duration, at least the text bucket's floor). The prior beyond the real frames and the masks
//! beyond the real ids and frames are zero; on the GB10 a text answered the same bits in either text bucket (the note of 2026-12-03).
//!
//! **The prior.** Element `c * frames + l` of the prior is [`crate::noise::normal`] `(seed, draw, c * frames + l)`: a function of the seed, the draw (the
//! first is stream 0; a paced chunk that ends loud is spoken again over stream 1) and of the real frame count alone, not of the bucket, so the same
//! sentence draws the same prior whichever bucket holds it.

use crate::config::{ConfigJson, parse_json};
use crate::noise::normal;
use crate::timescale::hasten;
use crate::unicode::nfkd;
use crate::{TtsRefusal, refuse};

/// The sample rate of the vocoder's audio.
pub const SAMPLE_RATE: u32 = 44_100;
/// Samples one latent frame lasts: `base_chunk_size` 512 times `chunk_compress_factor` 6.
pub const SAMPLES_PER_FRAME: usize = 3_072;
/// The channels of the latent: `latent_dim` 24 times `chunk_compress_factor` 6.
pub const LATENT_CHANNELS: usize = 144;
/// **The ids the text graphs and the estimator are specialised at**, ascending, each with the smallest latent bucket the estimator is loaded at beside
/// it. The long bucket's estimator is loaded from 128 frames, which a text of more than 128 ids nearly fills at its usual pace (the Polish cell's 205
/// ids speak 13.6 s at speed 1.2): a faster chunk pads to it, and eight graphs fewer are loaded. The longest chunk is the last bucket's: one sentence
/// of the Polish standing cell is one chunk, as in the release's own chunking, where 128 ids cut it in two
/// (`evidence/TF-P02-104/gb10-supertonic-buckets-20261203.md`). A chunk of several sentences near 256 ids can pass the largest latent bucket at the
/// default speed; it is cut again by [`split_in_half`], at a sentence mark first.
pub const TEXT_BUCKETS: [(usize, usize); 2] = [(128, 64), (256, 128)];
/// The ids of the longest chunk: the last of [`TEXT_BUCKETS`].
pub const MAX_CHUNK_IDS: usize = match TEXT_BUCKETS.last() {
    Some((ids, _)) => *ids,
    None => 0,
};
/// The latent lengths the estimator and the vocoder are specialised at, ascending: every 32 frames (2.2 s), so a chunk pads by at most 31.
pub const LATENT_BUCKETS: [usize; 7] = [64, 96, 128, 160, 192, 224, 256];
/// Elements of the text-to-latent style (`[1, 50, 256]`).
pub const STYLE_TTL_LEN: usize = 50 * 256;
/// Elements of the duration style (`[1, 8, 16]`).
pub const STYLE_DP_LEN: usize = 8 * 16;
/// The steps of the flow the voice is tuned for.
pub const DEFAULT_STEPS: usize = 5;
/// The speaking rate the voice is tuned for (the duration is divided by it).
pub const DEFAULT_SPEED: f32 = 1.05;

/// The languages a Supertonic-3 voice reads. A text reaches the graphs inside its language's tag (`<pl>Dzień dobry.</pl>`), the tag's characters ids like
/// any other: the model has no other word for how a text is to be pronounced. `na` is the release's tag for a text of no named language.
pub const LANGUAGES: [&str; 32] = [
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu",
    "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na",
];

/// One of [`LANGUAGES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Language(&'static str);

impl Language {
    /// English.
    pub const ENGLISH: Self = Self("en");
    /// No named language (`na`), what a request that names none is read as: the voice reads the text as it finds it. Measured on the built-in
    /// voice, a Polish and an English text spoken under it are transcribed word for word (`evidence/TF-P02-082/built-in-voice-20261128.md`).
    pub const UNNAMED: Self = Self("na");

    /// The language of a code (`pl`), `None` for a code the voice has no tag for.
    #[must_use]
    pub fn named(code: &str) -> Option<Self> {
        LANGUAGES
            .iter()
            .find(|known| **known == code)
            .map(|known| Self(known))
    }

    /// The code the tag is written with.
    #[must_use]
    pub fn code(self) -> &'static str {
        self.0
    }
}

/// A voice's style: the two tensors the graphs read, from its `.json` (`style_ttl` and `style_dp`, each `{"data": nested lists, "dims": [...]}`).
#[derive(Clone, Debug, PartialEq)]
pub struct VoiceStyle {
    /// `[1, 50, 256]`, row-major.
    pub ttl: Vec<f32>,
    /// `[1, 8, 16]`, row-major.
    pub dp: Vec<f32>,
    /// The pace the style is spoken at, as a multiple of the model's own: 1.0 for a style file, a built-in style's is its row's of
    /// [`BUILT_IN_STYLES`]. [`synthesize`] asks it of the graphs with [`PACE_SPARE_SECONDS`] to spare, and speaks a chunk that still ends
    /// while it sounds again ([`PACED_DRAWS`], then the model's pace shortened by [`crate::timescale::hasten`]).
    pub pace: f32,
}

fn flatten(value: &ConfigJson, out: &mut Vec<f32>) {
    match value {
        ConfigJson::Array(items) => {
            for item in items {
                flatten(item, out);
            }
        }
        ConfigJson::Number(n) => out.push(*n as f32),
        _ => {}
    }
}

fn dims_of(value: &ConfigJson) -> Vec<u64> {
    match value.get("dims") {
        Some(ConfigJson::Array(items)) => items
            .iter()
            .filter_map(ConfigJson::number)
            .map(|n| n as u64)
            .collect(),
        _ => Vec::new(),
    }
}

impl VoiceStyle {
    /// Parses a style file. Both tensors must carry their declared dims and exactly that many numbers.
    ///
    /// # Errors
    /// A file that is not JSON, or whose tensors are not `[1, 50, 256]` and `[1, 8, 16]`.
    pub fn parse(text: &str) -> Result<Self, TtsRefusal> {
        let root = parse_json(text)?;
        let tensor = |name: &str, dims: &[u64], len: usize| -> Result<Vec<f32>, TtsRefusal> {
            let Some(entry) = root.get(name) else {
                return refuse(format!("the style has no `{name}`"));
            };
            if dims_of(entry) != dims {
                return refuse(format!("the style's `{name}` is not {dims:?}"));
            }
            let mut values = Vec::with_capacity(len);
            if let Some(data) = entry.get("data") {
                flatten(data, &mut values);
            }
            if values.len() != len || values.iter().any(|v| !v.is_finite()) {
                return refuse(format!(
                    "the style's `{name}` holds {} finite numbers of {len}",
                    values.len()
                ));
            }
            Ok(values)
        };
        Ok(Self {
            ttl: tensor("style_ttl", &[1, 50, 256], STYLE_TTL_LEN)?,
            dp: tensor("style_dp", &[1, 8, 16], STYLE_DP_LEN)?,
            pace: 1.0,
        })
    }
}

/// **The voice a Supertonic bundle speaks with where neither the request nor the operator names one** (owner, 2026-11-28).
pub const DEFAULT_VOICE: &str = "jarvis";

/// **The styles built into the engine**, by name, as the text of their file, and with the pace each is spoken at: a bundle's own styles are
/// read beside them. One today, the owner's Jarvis style (`data/supertonic/jarvis.json`, its two tensors and nothing else), spoken at 1.2
/// times the model's pace (owner, 2026-11-28, 1.5 after hearing it at the model's; lowered to 1.2 on 2026-12-17, after long Polish answers
/// came out rushed and clipped at 1.5).
pub const BUILT_IN_STYLES: [(&str, &str, f32); 1] = [(
    DEFAULT_VOICE,
    include_str!("../data/supertonic/jarvis.json"),
    1.2,
)];

impl VoiceStyle {
    /// The styles of [`BUILT_IN_STYLES`], parsed.
    ///
    /// # Errors
    /// A built-in file that is not a style: a defect of this crate's data, refused by name instead of spoken with.
    pub fn built_in() -> Result<Vec<(&'static str, Self)>, TtsRefusal> {
        BUILT_IN_STYLES
            .iter()
            .map(|(name, text, pace)| {
                Self::parse(text)
                    .map(|style| {
                        (
                            *name,
                            Self {
                                pace: *pace,
                                ..style
                            },
                        )
                    })
                    .or_else(|error| refuse(format!("the built-in style `{name}`: {error}")))
            })
            .collect()
    }
}

/// The unicode indexer: the id of each code point (`-1`, here `None`, for one the voice does not know).
#[derive(Clone, Debug, PartialEq)]
pub struct UnicodeIndexer {
    ids: Vec<i64>,
}

impl UnicodeIndexer {
    /// Parses `unicode_indexer.json`, a list of ids indexed by code point.
    ///
    /// # Errors
    /// A file that is not a list of numbers.
    pub fn parse(text: &str) -> Result<Self, TtsRefusal> {
        let ConfigJson::Array(items) = parse_json(text)? else {
            return refuse("the unicode indexer is not a list");
        };
        let ids: Vec<i64> = items
            .iter()
            .map(|item| item.number().map_or(-1, |n| n as i64))
            .collect();
        if ids.is_empty() {
            return refuse("the unicode indexer is empty");
        }
        Ok(Self { ids })
    }

    /// The id of a character, `None` when the voice has none.
    #[must_use]
    pub fn id(&self, c: char) -> Option<i64> {
        usize::try_from(u32::from(c))
            .ok()
            .and_then(|at| self.ids.get(at))
            .copied()
            .filter(|id| *id >= 0)
    }
}

/// Symbols the release's pipeline takes out of a text before the voice reads it: the emoji blocks, the miscellaneous symbols and the dingbats.
fn is_pictograph(c: char) -> bool {
    matches!(
        u32::from(c),
        0x1F1E6..=0x1F1FF
            | 0x1F300..=0x1F64F
            | 0x1F680..=0x1F8FF
            | 0x1F900..=0x1FAFF
            | 0x2600..=0x27BF
    )
}

/// **The text as the voice reads it**, the release's own preparation step for step: the compatibility decomposition (the indexer holds a letter and its
/// marks apart: `ą` is `a` and an ogonek), pictographs out, typographic dashes, quotes and brackets made plain, a space before a mark closed, whitespace
/// collapsed, a closing full stop when the text ends in no mark, and the whole inside the language's tag. An empty text stays empty (no tag).
#[must_use]
pub fn normalise(text: &str, language: Language) -> String {
    let mut text: String = nfkd(text).chars().filter(|c| !is_pictograph(*c)).collect();
    for (from, to) in [
        ("\u{2013}", "-"),
        ("\u{2011}", "-"),
        ("\u{2014}", "-"),
        ("_", " "),
        ("\u{201C}", "\""),
        ("\u{201D}", "\""),
        ("\u{2018}", "'"),
        ("\u{2019}", "'"),
        ("\u{B4}", "'"),
        ("`", "'"),
        ("[", " "),
        ("]", " "),
        ("|", " "),
        ("/", " "),
        ("#", " "),
        ("\u{2192}", " "),
        ("\u{2190}", " "),
        ("\u{A9}", ""),
        ("\\", ""),
        ("@", " at "),
        ("e.g.,", "for example, "),
        ("i.e.,", "that is, "),
        (" ,", ","),
        (" .", "."),
        (" !", "!"),
        (" ?", "?"),
        (" ;", ";"),
        (" :", ":"),
        (" '", "'"),
    ] {
        if text.contains(from) {
            text = text.replace(from, to);
        }
    }
    for doubled in ["\"\"", "''"] {
        while text.contains(doubled) {
            text = text.replace(doubled, doubled.get(..1).unwrap_or(""));
        }
    }
    let mut out = String::with_capacity(text.len() + 12);
    // the release's `\s` is Python's, which also counts the four information separators
    for word in text
        .split(|c: char| c.is_whitespace() || ('\u{1C}'..='\u{1F}').contains(&c))
        .filter(|word| !word.is_empty())
    {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    if out.is_empty() {
        return out;
    }
    const CLOSING: [char; 23] = [
        '.', '!', '?', ';', ':', ',', '\'', '"', '\u{201C}', '\u{201D}', '\u{2018}', '\u{2019}',
        ')', ']', '}', '\u{2026}', '\u{3002}', '\u{300D}', '\u{300F}', '\u{3011}', '\u{3009}',
        '\u{300B}', '\u{203A}',
    ];
    if !out.ends_with(CLOSING) && !out.ends_with('\u{BB}') {
        out.push('.');
    }
    let code = language.code();
    format!("<{code}>{out}</{code}>")
}

/// The text graphs' inputs: ids padded with zeros to the smallest of [`TEXT_BUCKETS`] that holds them, the mask (1 for a real id) and the real length.
#[derive(Clone, Debug, PartialEq)]
pub struct TextInputs {
    pub ids: Vec<i64>,
    pub mask: Vec<f32>,
    pub length: usize,
}

impl TextInputs {
    /// The text bucket the ids are padded to.
    #[must_use]
    pub fn bucket(&self) -> usize {
        self.ids.len()
    }
}

/// The smallest of [`TEXT_BUCKETS`] that holds `ids`, `None` past the largest.
#[must_use]
pub fn text_bucket_for(ids: usize) -> Option<usize> {
    TEXT_BUCKETS
        .iter()
        .map(|(text, _)| *text)
        .find(|b| *b >= ids)
}

/// The smallest latent bucket the estimator is loaded at beside the text bucket `text` (0 for a length that is no text bucket).
#[must_use]
pub fn latent_floor(text: usize) -> usize {
    TEXT_BUCKETS
        .iter()
        .find(|(ids, _)| *ids == text)
        .map_or(0, |(_, floor)| *floor)
}

/// The lengths one graph call is specialised at: the text's ids (0 for the vocoder) and the latent frames (0 for the text graphs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CallShape {
    pub text: usize,
    pub latent: usize,
}

impl CallShape {
    /// Every shape `graph` is loaded at: the text graphs at each text bucket, the estimator at each text bucket and each latent bucket from its floor, the
    /// vocoder at each latent bucket.
    #[must_use]
    pub fn loads(graph: Graph) -> Vec<Self> {
        let texts = TEXT_BUCKETS.iter().map(|(text, _)| *text);
        match graph {
            Graph::DurationPredictor | Graph::TextEncoder => {
                texts.map(|text| Self { text, latent: 0 }).collect()
            }
            Graph::VectorEstimator => texts
                .flat_map(|text| {
                    LATENT_BUCKETS
                        .iter()
                        .filter(move |latent| **latent >= latent_floor(text))
                        .map(move |latent| Self {
                            text,
                            latent: *latent,
                        })
                })
                .collect(),
            Graph::Vocoder => LATENT_BUCKETS
                .iter()
                .map(|latent| Self {
                    text: 0,
                    latent: *latent,
                })
                .collect(),
        }
    }
}

/// The ids and mask of a text.
///
/// # Errors
/// No character the voice knows, or more than [`MAX_CHUNK_IDS`] ids (the caller splits at sentence boundaries).
pub fn prepare(
    indexer: &UnicodeIndexer,
    text: &str,
    language: Language,
) -> Result<TextInputs, TtsRefusal> {
    let mut ids: Vec<i64> = normalise(text, language)
        .chars()
        .filter_map(|c| indexer.id(c))
        .collect();
    if ids.is_empty() {
        return refuse("the text has no character the voice knows");
    }
    let length = ids.len();
    let Some(bucket) = text_bucket_for(length) else {
        return refuse(format!(
            "the text is {length} ids and a chunk holds {MAX_CHUNK_IDS}: split it at sentence boundaries"
        ));
    };
    ids.resize(bucket, 0);
    let mask = (0..bucket)
        .map(|k| if k < length { 1.0 } else { 0.0 })
        .collect();
    Ok(TextInputs { ids, mask, length })
}

/// The latent frames a duration needs: `ceil(seconds * sample_rate / SAMPLES_PER_FRAME)`, at least one.
#[must_use]
pub fn latent_frames(seconds: f32) -> usize {
    let samples = f64::from(seconds.max(0.0)) * f64::from(SAMPLE_RATE);
    ((samples / SAMPLES_PER_FRAME as f64).ceil() as usize).max(1)
}

/// The smallest bucket that holds `frames`, `None` past the largest.
#[must_use]
pub fn bucket_for(frames: usize) -> Option<usize> {
    LATENT_BUCKETS.iter().copied().find(|b| *b >= frames)
}

/// The graphs of a voice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Graph {
    /// `text_ids`, `style_dp`, `text_mask` to the duration in seconds (`[1]`).
    DurationPredictor,
    /// `text_ids`, `style_ttl`, `text_mask` to `text_emb` (`[1, 256, ids]`, at the text bucket).
    TextEncoder,
    /// `noisy_latent`, `text_emb`, `style_ttl`, `latent_mask`, `text_mask`, `current_step`, `total_step` to `denoised_latent` (`[1, 144, bucket]`).
    VectorEstimator,
    /// `latent` to `wav_tts` (`[1, bucket * 3072]`).
    Vocoder,
}

/// One input of a graph call: its extents and elements.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub dims: Vec<u64>,
    pub data: TensorData,
}

/// The elements of a [`Tensor`].
#[derive(Clone, Debug, PartialEq)]
pub enum TensorData {
    F32(Vec<f32>),
    I64(Vec<i64>),
}

impl Tensor {
    fn floats(dims: &[u64], data: Vec<f32>) -> Self {
        Self {
            dims: dims.to_vec(),
            data: TensorData::F32(data),
        }
    }
}

/// What runs the graphs. `shape` is the text and latent lengths the graph was specialised at ([`CallShape`]). The first output of the graph is returned, flat and
/// row-major.
pub trait GraphRunner {
    /// Runs `graph` on `inputs` (in port order).
    ///
    /// # Errors
    /// Whatever the backend refuses.
    fn run(
        &mut self,
        graph: Graph,
        shape: CallShape,
        inputs: &[Tensor],
    ) -> Result<Vec<f32>, TtsRefusal>;
}

/// **The time a paced chunk is given past its own duration.** Asked to speak faster than it was tuned for, the model fills its whole window and
/// is cut at the window's end while it still sounds; with this to spare most chunks end before the cut (measured, and the owner's choice by
/// ear: `evidence/TF-P02-082/built-in-voice-20261128.md`).
pub const PACE_SPARE_SECONDS: f32 = 0.3;
/// **The draws of the noise a paced chunk is spoken with** before it is spoken at the model's pace: which chunks end loud moves with the noise,
/// so the next draw usually ends quiet. A draw is a stream of the request's own seed, so the answer is still the request's alone.
pub const PACED_DRAWS: u32 = 2;
/// The stretch at a chunk's end that is weighed: 50 ms.
const END_SAMPLES: usize = SAMPLE_RATE as usize * 50 / 1_000;
/// A chunk ends loud where its last stretch holds more than this share of the chunk's own level (at the model's pace a chunk's end holds at
/// most 4 % of it, a cut word 10 to 110 %).
const LOUD_END: f64 = 0.1;

/// Whether a chunk's audio ends while it still sounds: the level (root mean square) of its last [`END_SAMPLES`] against the whole chunk's.
#[must_use]
pub fn ends_loud(samples: &[f32]) -> bool {
    let level = |part: &[f32]| -> f64 {
        if part.is_empty() {
            return 0.0;
        }
        let squares: f64 = part.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
        (squares / part.len() as f64).sqrt()
    };
    let end = samples
        .get(samples.len().saturating_sub(END_SAMPLES)..)
        .unwrap_or(&[]);
    level(end) > LOUD_END * level(samples)
}

/// The knobs of one synthesis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SynthesisOptions {
    pub seed: u64,
    /// The flow's steps.
    pub steps: usize,
    /// The speaking rate: the duration is divided by it.
    pub speed: f32,
    /// The language the text is read in.
    pub language: Language,
    /// The smallest bucket to run at (0: the smallest that holds the duration). A larger one only pads: the graphs mask the padding, and a
    /// measurement of that asks for it.
    pub min_bucket: usize,
}

impl Default for SynthesisOptions {
    fn default() -> Self {
        Self {
            seed: 0,
            steps: DEFAULT_STEPS,
            speed: DEFAULT_SPEED,
            language: Language::UNNAMED,
            min_bucket: 0,
        }
    }
}

/// The audio of one chunk and how it was made.
#[derive(Clone, Debug, PartialEq)]
pub struct Synthesis {
    /// Mono samples at [`SAMPLE_RATE`], cut to the time asked (and shortened by the style's pace where the chunk was spoken at the model's).
    pub samples: Vec<f32>,
    /// The time the graphs were asked for: the duration the predictor gave, divided by the speed, and for a paced chunk by the pace, with the
    /// spare time.
    pub seconds: f32,
    /// The latent frames the duration needs.
    pub frames: usize,
    /// The bucket the estimator and the vocoder ran at.
    pub bucket: usize,
    /// The times the flow and the vocoder ran: more than one where a paced chunk ended loud.
    pub flows: usize,
}

/// The prior: `[1, 144, bucket]` row-major, element `(c, l)` for `l < frames` the Philox normal of index `c * frames + l` in the seed's stream
/// `draw`, zero beyond the real frames.
#[must_use]
pub fn prior(seed: u64, draw: u32, frames: usize, bucket: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; LATENT_CHANNELS * bucket];
    for channel in 0..LATENT_CHANNELS {
        for frame in 0..frames.min(bucket) {
            if let Some(slot) = out.get_mut(channel * bucket + frame) {
                *slot = normal(seed, draw, (channel * frames + frame) as u64);
            }
        }
    }
    out
}

/// The latent mask `[1, 1, bucket]`: 1 for a real frame.
#[must_use]
pub fn latent_mask(frames: usize, bucket: usize) -> Vec<f32> {
    (0..bucket)
        .map(|l| if l < frames { 1.0 } else { 0.0 })
        .collect()
}

fn finite(values: &[f32], what: &str, len: usize) -> Result<(), TtsRefusal> {
    if values.len() != len || values.iter().any(|v| !v.is_finite()) {
        return refuse(format!(
            "{what} came back as {} values of {len}, or not finite",
            values.len()
        ));
    }
    Ok(())
}

/// The latent frames a time needs and the bucket that holds them.
fn frames_and_bucket(seconds: f32, min_bucket: usize) -> Result<(usize, usize), TtsRefusal> {
    if seconds <= 0.0 {
        return refuse("the duration predictor gave no time");
    }
    let frames = latent_frames(seconds);
    match bucket_for(frames.max(min_bucket)) {
        Some(bucket) => Ok((frames, bucket)),
        None => refuse(format!(
            "{seconds:.2} s is {frames} latent frames and the largest bucket is {}: split the text",
            LATENT_BUCKETS.last().copied().unwrap_or(0)
        )),
    }
}

/// What the text's graphs gave: every flow of one chunk reads the same.
struct Encoded {
    text_emb: Tensor,
    style_ttl: Tensor,
    text_mask: Tensor,
    /// The text bucket the ids were padded to.
    text_bucket: usize,
    /// The smallest latent bucket to run at: the options' and the text bucket's floor.
    min_bucket: usize,
}

/// **The flow and the vocoder over one draw of the noise**: `seconds` of audio, cut to that time.
fn speak<R: GraphRunner>(
    runner: &mut R,
    encoded: &Encoded,
    options: &SynthesisOptions,
    seconds: f32,
    draw: u32,
) -> Result<Synthesis, TtsRefusal> {
    let (frames, bucket) = frames_and_bucket(seconds, encoded.min_bucket)?;
    let mask = Tensor::floats(&[1, 1, bucket as u64], latent_mask(frames, bucket));
    let mut latent = prior(options.seed, draw, frames, bucket);
    let latent_len = LATENT_CHANNELS * bucket;
    for step in 0..options.steps {
        let noisy = Tensor::floats(&[1, LATENT_CHANNELS as u64, bucket as u64], latent);
        latent = runner.run(
            Graph::VectorEstimator,
            CallShape {
                text: encoded.text_bucket,
                latent: bucket,
            },
            &[
                noisy,
                encoded.text_emb.clone(),
                encoded.style_ttl.clone(),
                mask.clone(),
                encoded.text_mask.clone(),
                Tensor::floats(&[1], vec![step as f32]),
                Tensor::floats(&[1], vec![options.steps as f32]),
            ],
        )?;
        finite(&latent, "the denoised latent", latent_len)?;
    }
    let wav = runner.run(
        Graph::Vocoder,
        CallShape {
            text: 0,
            latent: bucket,
        },
        &[Tensor::floats(
            &[1, LATENT_CHANNELS as u64, bucket as u64],
            latent,
        )],
    )?;
    finite(&wav, "the audio", bucket * SAMPLES_PER_FRAME)?;
    let keep = ((f64::from(seconds) * f64::from(SAMPLE_RATE)) as usize).min(wav.len());
    let mut samples = wav;
    samples.truncate(keep);
    Ok(Synthesis {
        samples,
        seconds,
        frames,
        bucket,
        flows: 1,
    })
}

/// Synthesises one chunk of text.
///
/// A style of the model's pace is one flow. **A style with a pace of its own** is asked of the graphs at that pace with
/// [`PACE_SPARE_SECONDS`] to spare; a chunk that ends while it still sounds ([`ends_loud`]) is spoken again over the next draw of the noise,
/// [`PACED_DRAWS`] in all, and then at the model's pace, where a chunk ends quiet, its audio shortened by the pace
/// ([`crate::timescale::hasten`]). The answer is a function of the request alone: each draw is a stream of its seed.
///
/// # Errors
/// A text the voice cannot read, a duration past the largest bucket, a graph the backend refuses, or an output that is the wrong size or not finite.
pub fn synthesize<R: GraphRunner>(
    runner: &mut R,
    indexer: &UnicodeIndexer,
    style: &VoiceStyle,
    text: &str,
    options: &SynthesisOptions,
) -> Result<Synthesis, TtsRefusal> {
    if options.steps == 0 || !options.speed.is_finite() || options.speed <= 0.0 {
        return refuse("a synthesis needs at least one step and a positive speed");
    }
    let inputs = prepare(indexer, text, options.language)?;
    let text_bucket = inputs.bucket();
    let text_shape = CallShape {
        text: text_bucket,
        latent: 0,
    };
    // the estimator is loaded beside the text bucket from its floor up
    let min_bucket = options.min_bucket.max(latent_floor(text_bucket));
    let ids = Tensor {
        dims: vec![1, text_bucket as u64],
        data: TensorData::I64(inputs.ids.clone()),
    };
    let text_mask = Tensor::floats(&[1, 1, text_bucket as u64], inputs.mask.clone());
    let style_dp = Tensor::floats(&[1, 8, 16], style.dp.clone());
    let style_ttl = Tensor::floats(&[1, 50, 256], style.ttl.clone());

    // 1. the duration: at the model's pace, and at the style's own with the spare time
    let duration = runner.run(
        Graph::DurationPredictor,
        text_shape,
        &[ids.clone(), style_dp, text_mask.clone()],
    )?;
    finite(&duration, "the duration", 1)?;
    let unhurried = duration.first().copied().unwrap_or(0.0) / options.speed;
    let paced = style.pace.is_finite() && style.pace > 1.0;
    let first = if paced && unhurried > 0.0 {
        unhurried / style.pace + PACE_SPARE_SECONDS
    } else {
        unhurried
    };
    // a paced chunk has to fit at the model's pace too, where its last way is spoken: a text is split by its length, never by its noise
    frames_and_bucket(unhurried, min_bucket)?;
    frames_and_bucket(first, min_bucket)?;

    // 2. the text encoding
    let embedding = runner.run(
        Graph::TextEncoder,
        text_shape,
        &[ids, style_ttl.clone(), text_mask.clone()],
    )?;
    finite(&embedding, "the text embedding", 256 * text_bucket)?;
    let encoded = Encoded {
        text_emb: Tensor::floats(&[1, 256, text_bucket as u64], embedding),
        style_ttl,
        text_mask,
        text_bucket,
        min_bucket,
    };

    // 3. the flow and the audio
    if !paced {
        return speak(runner, &encoded, options, unhurried, 0);
    }
    for draw in 0..PACED_DRAWS {
        let spoken = speak(runner, &encoded, options, first, draw)?;
        if !ends_loud(&spoken.samples) {
            return Ok(Synthesis {
                flows: draw as usize + 1,
                ..spoken
            });
        }
    }
    // every draw at the pace ended loud: the model's pace, where a chunk ends quiet, and the audio shortened
    let spoken = speak(runner, &encoded, options, unhurried, 0)?;
    Ok(Synthesis {
        samples: hasten(&spoken.samples, SAMPLE_RATE, style.pace),
        flows: PACED_DRAWS as usize + 1,
        ..spoken
    })
}

/// The silence between two chunks of one answer: 120 ms (design note of 2026-11-02).
pub const CHUNK_SILENCE_SAMPLES: usize = SAMPLE_RATE as usize * 120 / 1_000;

/// The ids a text becomes (the unknown characters dropped, the closing full stop and the language's tag counted).
#[must_use]
pub fn id_count(indexer: &UnicodeIndexer, text: &str, language: Language) -> usize {
    normalise(text, language)
        .chars()
        .filter(|c| indexer.id(*c).is_some())
        .count()
}

/// Cuts a text into chunks of at most `max_ids` ids: at sentence marks first (`.`, `!`, `?`, `;`, a line end), several short sentences to a chunk; a sentence
/// longer than a chunk at its commas and colons, then at its spaces. A chunk keeps its own mark; empty chunks are dropped.
///
/// # Errors
/// A word longer than `max_ids` ids, or more than `max_chunks` chunks.
pub fn split_chunks(
    indexer: &UnicodeIndexer,
    text: &str,
    language: Language,
    max_ids: usize,
    max_chunks: usize,
) -> Result<Vec<String>, TtsRefusal> {
    // the pieces a text is made of, in order, each ending at the strongest mark it holds
    fn pieces<'t>(text: &'t str, marks: &[char]) -> Vec<&'t str> {
        let mut out = Vec::new();
        let mut start = 0;
        for (at, c) in text.char_indices() {
            if marks.contains(&c) {
                let end = at + c.len_utf8();
                out.push(text.get(start..end).unwrap_or(""));
                start = end;
            }
        }
        if let Some(rest) = text.get(start..) {
            out.push(rest);
        }
        out.into_iter()
            .filter(|piece| !piece.trim().is_empty())
            .collect()
    }
    // a piece that fits, or the pieces of its weaker marks, down to the words
    fn fit(
        indexer: &UnicodeIndexer,
        piece: &str,
        language: Language,
        max_ids: usize,
        level: usize,
        out: &mut Vec<String>,
    ) -> Result<(), TtsRefusal> {
        const LEVELS: [&[char]; 3] = [&[',', ':', '\u{2014}'], &[' '], &[]];
        if id_count(indexer, piece, language) <= max_ids {
            out.push(piece.trim().to_owned());
            return Ok(());
        }
        let Some(marks) = LEVELS.get(level) else {
            return refuse(format!("a word of more than {max_ids} ids"));
        };
        let parts = pieces(piece, marks);
        if parts.len() < 2 {
            return fit(indexer, piece, language, max_ids, level + 1, out);
        }
        // greedy: join neighbours while they fit
        let mut current = String::new();
        for part in parts {
            if !current.is_empty()
                && id_count(indexer, &format!("{current}{part}"), language) > max_ids
            {
                fit(indexer, &current, language, max_ids, level + 1, out)?;
                current.clear();
            }
            current.push_str(part);
        }
        if !current.trim().is_empty() {
            fit(indexer, &current, language, max_ids, level + 1, out)?;
        }
        Ok(())
    }
    // the two abbreviations the preparation spells out are spelled out before the cut, which would otherwise cut them at their own full stops
    let text = text
        .replace("e.g.,", "for example, ")
        .replace("i.e.,", "that is, ");
    let mut chunks: Vec<String> = Vec::new();
    let mut current = String::new();
    for sentence in pieces(&text, &['.', '!', '?', ';', '\n']) {
        if !current.is_empty()
            && id_count(indexer, &format!("{current}{sentence}"), language) > max_ids
        {
            fit(indexer, &current, language, max_ids, 0, &mut chunks)?;
            current.clear();
        }
        current.push_str(sentence);
    }
    if !current.trim().is_empty() {
        fit(indexer, &current, language, max_ids, 0, &mut chunks)?;
    }
    chunks.retain(|chunk| !chunk.is_empty());
    if chunks.is_empty() {
        return refuse("the text has no character the voice knows");
    }
    if chunks.len() > max_chunks {
        return refuse(format!(
            "the text is {} chunks and at most {max_chunks} are spoken at once",
            chunks.len()
        ));
    }
    Ok(chunks)
}

/// A text cut in two at the space nearest its middle, for a chunk whose duration overflows the largest bucket. A space after a sentence mark (`.`, `!`,
/// `?`) is preferred over one after a comma, colon or semicolon, and that over a bare space: a chunk of several sentences (up to [`MAX_CHUNK_IDS`] ids,
/// more than the largest latent bucket holds at the default speed) is cut where the chunker would have cut it.
#[must_use]
pub fn split_in_half(text: &str) -> Option<(String, String)> {
    let middle = text.len() / 2;
    let best = text
        .char_indices()
        .filter(|(_, c)| *c == ' ')
        .min_by_key(|(at, _)| {
            let head = text.get(..*at).unwrap_or("");
            let weight = if head.ends_with(['.', '!', '?']) {
                6
            } else if head.ends_with([',', ':', ';']) {
                3
            } else {
                1
            };
            at.abs_diff(middle) / weight
        })?
        .0;
    let (head, tail) = (text.get(..best)?.trim(), text.get(best..)?.trim());
    (!head.is_empty() && !tail.is_empty()).then(|| (head.to_owned(), tail.to_owned()))
}

/// Whether a refusal of [`synthesize`] is a duration past the largest bucket (the caller may cut the chunk and try again).
#[must_use]
pub fn is_chunk_too_long(refusal: &TtsRefusal) -> bool {
    refusal.0.contains(CHUNK_TOO_LONG)
}

/// The words of a refusal that name a duration past the largest bucket.
pub const CHUNK_TOO_LONG: &str = "latent frames and the largest bucket";

/// A canonical `TFTRFRM1` frame (ADR-0047) for model `model`: each tensor's descriptor, then each payload on an 8-byte boundary.
#[must_use]
pub fn tensor_frame(model: &str, inputs: &[Tensor]) -> Vec<u8> {
    fn align8(buffer: &mut Vec<u8>) {
        while !buffer.len().is_multiple_of(8) {
            buffer.push(0);
        }
    }
    let mut body = Vec::new();
    body.extend_from_slice(b"TFTRFRM1");
    body.extend_from_slice(&1_u32.to_le_bytes());
    body.extend_from_slice(&0_u32.to_le_bytes());
    body.extend_from_slice(&(model.len() as u32).to_le_bytes());
    body.extend_from_slice(model.as_bytes());
    align8(&mut body);
    body.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
    body.extend_from_slice(&0_u32.to_le_bytes());
    let payloads: Vec<Vec<u8>> = inputs
        .iter()
        .map(|tensor| match &tensor.data {
            TensorData::F32(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            TensorData::I64(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        })
        .collect();
    for (port, (tensor, payload)) in inputs.iter().zip(&payloads).enumerate() {
        // the ADR-0045 dtype codes: 66 is binary32, 98 is int64
        let dtype: u32 = match tensor.data {
            TensorData::F32(_) => 66,
            TensorData::I64(_) => 98,
        };
        body.extend_from_slice(&(port as u32).to_le_bytes());
        body.extend_from_slice(&dtype.to_le_bytes());
        body.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
        body.extend_from_slice(&0_u32.to_le_bytes());
        for axis in 0..8 {
            body.extend_from_slice(&tensor.dims.get(axis).copied().unwrap_or(0).to_le_bytes());
        }
        body.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    }
    for payload in &payloads {
        align8(&mut body);
        body.extend_from_slice(payload);
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;

    fn indexer() -> UnicodeIndexer {
        // 'a'..='z' are 1..=26, space 27, '.' 28, everything else unknown
        let mut ids = vec![-1_i64; 128];
        for (k, c) in ('a'..='z').enumerate() {
            ids[c as usize] = k as i64 + 1;
        }
        ids[' ' as usize] = 27;
        ids['.' as usize] = 28;
        let text = format!(
            "[{}]",
            ids.iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
        UnicodeIndexer::parse(&text).unwrap_or_else(|e| panic!("{e}"))
    }

    /// A runner that answers shapes and records the calls.
    struct Fake {
        seconds: f32,
        calls: Vec<(Graph, CallShape, Vec<Vec<u64>>)>,
        steps_seen: Vec<(f32, f32)>,
        /// The vocoder calls still to answer audio that sounds to its very end.
        loud: usize,
    }

    impl GraphRunner for Fake {
        fn run(
            &mut self,
            graph: Graph,
            shape: CallShape,
            inputs: &[Tensor],
        ) -> Result<Vec<f32>, TtsRefusal> {
            self.calls.push((
                graph,
                shape,
                inputs.iter().map(|t| t.dims.clone()).collect(),
            ));
            let bucket = shape.latent;
            Ok(match graph {
                Graph::DurationPredictor => vec![self.seconds],
                Graph::TextEncoder => vec![0.25; 256 * shape.text],
                Graph::VectorEstimator => {
                    let float = |t: &Tensor| match &t.data {
                        TensorData::F32(v) => v.clone(),
                        TensorData::I64(_) => Vec::new(),
                    };
                    self.steps_seen
                        .push((float(&inputs[5])[0], float(&inputs[6])[0]));
                    // the identity on the latent, so the prior reaches the vocoder
                    float(&inputs[0])
                }
                Graph::Vocoder => {
                    let TensorData::F32(latent) = &inputs[0].data else {
                        return refuse("a latent that is not floats");
                    };
                    if self.loud > 0 {
                        self.loud -= 1;
                        return Ok(vec![0.3; bucket * SAMPLES_PER_FRAME]);
                    }
                    // one sample per latent element of channel 0: the first frame values, then zeros
                    let mut wav = vec![0.0; bucket * SAMPLES_PER_FRAME];
                    for (k, slot) in wav.iter_mut().enumerate().take(bucket) {
                        *slot = latent[k];
                    }
                    wav
                }
            })
        }
    }

    fn fake(seconds: f32) -> Fake {
        Fake {
            seconds,
            calls: Vec::new(),
            steps_seen: Vec::new(),
            loud: 0,
        }
    }

    fn style() -> VoiceStyle {
        VoiceStyle {
            ttl: vec![0.1; STYLE_TTL_LEN],
            dp: vec![0.2; STYLE_DP_LEN],
            pace: 1.0,
        }
    }

    #[test]
    fn text_becomes_padded_ids_and_a_mask() {
        let english = Language::ENGLISH;
        let inputs = prepare(&indexer(), "Hello  there", english).unwrap_or_else(|e| panic!("{e}"));
        // "<en>Hello there.</en>": the capital H and the tag's brackets are unknown to this indexer and are dropped, a full stop is added, the double
        // space is one
        assert_eq!(inputs.length, "enello there.en".len());
        assert_eq!(inputs.ids.len(), 128);
        assert_eq!(inputs.bucket(), 128);
        assert_eq!(&inputs.ids[..6], &[5, 14, 5, 12, 12, 15]);
        assert_eq!(
            inputs.mask.iter().filter(|m| **m == 1.0).count(),
            inputs.length
        );
        assert!(inputs.ids[inputs.length..].iter().all(|id| *id == 0));
        assert!(prepare(&indexer(), "   ", english).is_err());
        assert_eq!(
            prepare(&indexer(), "ÄÖ", english).map(|t| t.length),
            Ok(5),
            "the full stop and the tag's letters are known"
        );
        // the tag's two letters on each side and the added full stop: 5 ids past the text's own
        let padded =
            |len: usize| prepare(&indexer(), &"a".repeat(len), english).map(|t| t.ids.len());
        assert_eq!(padded(128 - 5), Ok(128));
        assert_eq!(
            padded(128 - 4),
            Ok(256),
            "a text past the first bucket pads to the second"
        );
        assert_eq!(padded(MAX_CHUNK_IDS - 5), Ok(256));
        assert!(padded(MAX_CHUNK_IDS - 4).is_err());
    }

    /// **A text is prepared as the release prepares it.** The expected strings are the release's own preparation of these texts (its reference
    /// pipeline, read step for step): decomposed, plain marks, one space, a closing mark, the language's tag.
    ///
    /// **Mutations (run):** the decomposition left out: the Polish text keeps `ń` whole and fails. The tag left out: every line fails.
    #[test]
    fn a_text_is_prepared_as_the_release_prepares_it() {
        let polish = Language::named("pl").unwrap_or(Language::ENGLISH);
        assert_eq!(polish.code(), "pl");
        assert_eq!(
            normalise("Dzień dobry, mówi głos", polish),
            "<pl>Dzien\u{301} dobry, mo\u{301}wi głos.</pl>"
        );
        let english = Language::ENGLISH;
        assert_eq!(
            normalise("a \u{2014} \u{201C}b\u{201D}  c", english),
            "<en>a - \"b\" c.</en>"
        );
        assert_eq!(normalise("done!", english), "<en>done!</en>");
        assert_eq!(
            normalise("mail@x \u{1F600} [note] a_b , ok ?", english),
            "<en>mail at x note a b, ok?</en>"
        );
        assert_eq!(normalise("wait\u{2026}", english), "<en>wait...</en>");
        assert_eq!(
            normalise("e.g., this", english),
            "<en>for example, this.</en>"
        );
        assert_eq!(normalise(" \n ", english), "");
        assert_eq!(
            normalise("a\u{1C}b\u{1F}\u{A0}c", english),
            "<en>a b c.</en>"
        );
        // a letter of a mathematical alphabet is its plain letter; an ornament the release keeps is kept (the indexer drops it later)
        assert_eq!(
            normalise("\u{1D407}\u{1D422} \u{1F650}", english),
            "<en>Hi \u{1F650}.</en>"
        );
        assert_eq!(normalise("\u{2665}", english), "");
        assert!(Language::named("xx").is_none());
        assert_eq!(SynthesisOptions::default().language, Language::UNNAMED);
        assert_eq!(normalise("ok", Language::UNNAMED), "<na>ok.</na>");
        assert!(LANGUAGES.iter().all(|code| Language::named(code).is_some()));
    }

    #[test]
    fn a_duration_picks_the_smallest_bucket_that_holds_it() {
        assert_eq!(latent_frames(0.0), 1);
        assert_eq!(latent_frames(0.0696), 1);
        assert_eq!(latent_frames(0.0697), 2);
        assert_eq!(latent_frames(5.071 / 1.05), 70);
        assert_eq!(bucket_for(1), Some(64));
        assert_eq!(bucket_for(70), Some(96));
        assert_eq!(bucket_for(96), Some(96));
        assert_eq!(bucket_for(97), Some(128));
        assert_eq!(bucket_for(200), Some(224));
        assert_eq!(bucket_for(256), Some(256));
        assert_eq!(bucket_for(257), None);
        assert_eq!(text_bucket_for(1), Some(128));
        assert_eq!(text_bucket_for(129), Some(256));
        assert_eq!(text_bucket_for(257), None);
        assert_eq!(
            (latent_floor(128), latent_floor(256), latent_floor(7)),
            (64, 128, 0)
        );
    }

    /// **Every shape a call can ask is loaded**: the text graphs at both text buckets, the estimator at each text bucket from its latent floor, the
    /// vocoder at each latent bucket.
    #[test]
    fn the_loads_are_every_shape_a_call_asks() {
        let shapes = |graph| CallShape::loads(graph);
        let texts = [128, 256]
            .map(|text| CallShape { text, latent: 0 })
            .to_vec();
        assert_eq!(shapes(Graph::DurationPredictor), texts);
        assert_eq!(shapes(Graph::TextEncoder), texts);
        let estimator = shapes(Graph::VectorEstimator);
        assert_eq!(estimator.len(), 7 + 5);
        assert!(estimator.contains(&CallShape {
            text: 128,
            latent: 64
        }));
        assert!(!estimator.contains(&CallShape {
            text: 256,
            latent: 96
        }));
        assert!(estimator.contains(&CallShape {
            text: 256,
            latent: 128
        }));
        assert_eq!(shapes(Graph::Vocoder).len(), LATENT_BUCKETS.len());
        assert!(shapes(Graph::Vocoder).iter().all(|shape| shape.text == 0));
    }

    /// **Every call a synthesis asks is a loaded shape**: texts of 1, 128, 129 and 256 ids, durations from 1 to 17 s, at the model's pace and at a
    /// faster one (two draws and the last way), each call's shape is one of its graph's [`CallShape::loads`].
    ///
    /// **Mutations (run):** the text bucket's floor not applied; the long bucket's estimator loaded from a higher floor.
    #[test]
    fn every_call_asks_a_loaded_shape() {
        let english = Language::ENGLISH;
        for ids in [1_usize, 128, 129, 256] {
            // the tag's letters on each side and the added full stop are five ids
            let text = "a".repeat(ids.saturating_sub(5).max(1));
            assert_eq!(
                prepare(&indexer(), &text, english).map(|t| t.length),
                Ok(ids.max(6))
            );
            for seconds in [1.0_f32, 5.0, 9.0, 13.0, 17.0] {
                for (pace, loud) in [(1.0_f32, 0_usize), (1.5, 0), (1.5, PACED_DRAWS as usize)] {
                    let mut runner = fake(seconds);
                    runner.loud = loud;
                    let options = SynthesisOptions {
                        language: english,
                        ..SynthesisOptions::default()
                    };
                    // a duration past the largest bucket is refused by name; every call made before it is checked too
                    drop(synthesize(
                        &mut runner,
                        &indexer(),
                        &VoiceStyle { pace, ..style() },
                        &text,
                        &options,
                    ));
                    for (graph, shape, _) in &runner.calls {
                        assert!(
                            CallShape::loads(*graph).contains(shape),
                            "{ids} ids, {seconds} s, pace {pace}: {graph:?} at {shape:?} is not loaded"
                        );
                    }
                }
            }
        }
    }

    /// **A text past the first text bucket** is read at the second, and its flow runs at that bucket's latent floor or above.
    ///
    /// **Mutations (run):** the ids padded to the first bucket; the floor not applied (the estimator asked at 96 beside 256 ids).
    #[test]
    fn a_long_text_runs_at_the_long_bucket_from_its_floor() {
        let mut runner = fake(5.0);
        let long = "a ".repeat(70);
        let out = synthesize(
            &mut runner,
            &indexer(),
            &style(),
            &long,
            &SynthesisOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        // 5.0 s / 1.05: 69 frames, padded to the long bucket's floor
        assert_eq!((out.frames, out.bucket), (69, 128));
        let text = CallShape {
            text: 256,
            latent: 0,
        };
        assert_eq!(runner.calls[0].1, text);
        assert_eq!(runner.calls[0].2[0], vec![1, 256]);
        assert_eq!(runner.calls[1].1, text);
        assert_eq!(
            runner.calls[2].1,
            CallShape {
                text: 256,
                latent: 128
            }
        );
        assert_eq!(
            runner.calls[2].2[1],
            vec![1, 256, 256],
            "the text embedding at 256 ids"
        );
        assert_eq!(
            runner.calls.last().map(|call| call.1),
            Some(CallShape {
                text: 0,
                latent: 128
            })
        );
    }

    #[test]
    fn the_prior_is_the_seeds_and_zero_beyond_the_frames() {
        let a = prior(7, 0, 70, 96);
        let b = prior(7, 0, 70, 160);
        // the same draws whichever bucket holds them
        for c in [0, 5, 143] {
            for l in [0, 1, 69] {
                assert_eq!(a[c * 96 + l], b[c * 160 + l]);
            }
        }
        assert!(a.iter().skip(70).take(26).all(|v| *v == 0.0));
        assert_ne!(prior(8, 0, 70, 96), a);
        let mean = a.iter().sum::<f32>() / (LATENT_CHANNELS * 70) as f32;
        assert!(mean.abs() < 0.05, "mean {mean}");
    }

    /// **A style's own pace is asked of the graphs with time to spare, and a chunk that ends loud is spoken again**: over the next draw of
    /// the noise, then at the model's pace with its audio shortened.
    ///
    /// **Mutations (run):** the pace not divided into the time asked; the spare time left out; an end never weighed (`ends_loud` answering
    /// no); the second draw reading the first's stream; the shortening left out of the last way.
    #[test]
    fn a_styles_pace_is_asked_with_time_to_spare_and_a_loud_end_is_spoken_again() {
        let options = SynthesisOptions {
            seed: 3,
            ..SynthesisOptions::default()
        };
        let faster = VoiceStyle {
            pace: 1.5,
            ..style()
        };
        let speak = |style: &VoiceStyle, loud: usize| {
            let mut runner = fake(5.0);
            runner.loud = loud;
            let out = synthesize(&mut runner, &indexer(), style, "hello there", &options)
                .unwrap_or_else(|e| panic!("{e}"));
            let flows = runner
                .calls
                .iter()
                .filter(|call| call.0 == Graph::Vocoder)
                .count();
            let texts = runner
                .calls
                .iter()
                .filter(|call| call.0 == Graph::TextEncoder)
                .count();
            assert_eq!((out.flows, texts), (flows, 1));
            assert_eq!(runner.steps_seen.len(), flows * DEFAULT_STEPS);
            out
        };
        let plain = speak(&style(), 0);
        assert_eq!(plain.flows, 1);

        // the pace, with the spare time: one flow where the chunk ends quiet
        let asked = 5.0 / DEFAULT_SPEED / 1.5 + PACE_SPARE_SECONDS;
        let paced = speak(&faster, 0);
        assert_eq!((paced.flows, paced.seconds), (1, asked));
        assert_eq!(paced.frames, latent_frames(asked));
        assert_eq!(
            paced.samples.len(),
            (f64::from(asked) * f64::from(SAMPLE_RATE)) as usize
        );
        assert_eq!(
            &paced.samples[..10],
            &prior(3, 0, paced.frames, paced.bucket)[..10]
        );

        // a loud end: the next draw of the noise, the same time
        let again = speak(&faster, 1);
        assert_eq!((again.flows, again.seconds), (2, asked));
        assert_eq!(
            &again.samples[..10],
            &prior(3, 1, again.frames, again.bucket)[..10]
        );
        assert_ne!(&again.samples[..10], &paced.samples[..10]);

        // every draw loud: the model's pace, shortened
        let last = speak(&faster, PACED_DRAWS as usize);
        assert_eq!(last.flows, PACED_DRAWS as usize + 1);
        assert_eq!(
            (last.frames, last.bucket, last.seconds),
            (plain.frames, plain.bucket, plain.seconds)
        );
        let expected = (plain.samples.len() as f64 / 1.5).round() as usize;
        assert!(
            last.samples.len().abs_diff(expected) <= 1_322,
            "{} of {expected}",
            last.samples.len()
        );

        // a pace that is no number, or the model's, is the model's pace: one flow, the plain answer
        for pace in [f32::NAN, 1.0, 0.5] {
            let same = speak(&VoiceStyle { pace, ..style() }, 0);
            assert_eq!(same, plain, "{pace}");
        }
    }

    /// **A paced chunk that does not fit at the model's pace is refused before anything is spoken**, whatever its paced time fits: its last
    /// way is spoken there, and a text is split by its length, never by how its noise fell.
    ///
    /// **Mutation (run):** the model's pace not checked first: the chunk is spoken.
    #[test]
    fn a_paced_chunk_has_to_fit_at_the_models_pace() {
        // 20 s of the predictor is 19.0 s at the model's pace (past the 17.8 s of the largest bucket) and 13.0 s at the style's
        let faster = VoiceStyle {
            pace: 1.5,
            ..style()
        };
        let mut runner = fake(20.0);
        let refused = synthesize(
            &mut runner,
            &indexer(),
            &faster,
            "hello there",
            &SynthesisOptions::default(),
        );
        assert!(
            refused.is_err_and(|e| e.to_string().contains("the largest bucket")),
            "spoken"
        );
        assert_eq!(runner.calls.len(), 1);
    }

    /// **A chunk ends loud where its last 50 ms hold more than a tenth of its own level.**
    ///
    /// **Mutation (run):** the end weighed against nothing (any sound at the end is loud): the quiet tail fails.
    #[test]
    fn an_end_is_weighed_against_its_chunk() {
        let rate = SAMPLE_RATE as usize;
        let mut chunk = vec![0.3_f32; rate];
        assert!(ends_loud(&chunk));
        // a tail at a twentieth of the level is the model's own quiet end
        chunk.extend(std::iter::repeat_n(0.01, rate / 10));
        assert!(!ends_loud(&chunk));
        chunk.extend(std::iter::repeat_n(0.1, rate / 10));
        assert!(ends_loud(&chunk));
        assert!(!ends_loud(&vec![0.0; rate]));
        assert!(!ends_loud(&[]));
    }

    #[test]
    fn a_synthesis_runs_the_four_graphs_in_order_and_cuts_the_audio() {
        let mut runner = fake(5.0);
        let out = synthesize(
            &mut runner,
            &indexer(),
            &style(),
            "hello there",
            &SynthesisOptions {
                seed: 3,
                ..SynthesisOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let order: Vec<Graph> = runner.calls.iter().map(|c| c.0).collect();
        assert_eq!(
            order,
            [
                Graph::DurationPredictor,
                Graph::TextEncoder,
                Graph::VectorEstimator,
                Graph::VectorEstimator,
                Graph::VectorEstimator,
                Graph::VectorEstimator,
                Graph::VectorEstimator,
                Graph::Vocoder
            ]
        );
        // 5.0 s / 1.05 = 4.76 s: 69 frames, the 96 bucket
        assert_eq!((out.frames, out.bucket), (69, 96));
        assert_eq!(
            out.samples.len(),
            (f64::from(5.0_f32 / 1.05) * 44_100.0) as usize
        );
        assert_eq!(
            runner.steps_seen,
            vec![(0.0, 5.0), (1.0, 5.0), (2.0, 5.0), (3.0, 5.0), (4.0, 5.0)]
        );
        // the estimator saw [1,144,96] and the masks; the text graphs saw the text bucket
        assert_eq!(
            runner.calls[0].2,
            vec![vec![1, 128], vec![1, 8, 16], vec![1, 1, 128]]
        );
        assert_eq!(
            runner.calls[2].1,
            CallShape {
                text: 128,
                latent: 96
            }
        );
        assert_eq!(runner.calls[2].2[0], vec![1, 144, 96]);
        assert_eq!(runner.calls[2].2[3], vec![1, 1, 96]);
        // the prior reached the vocoder through the identity estimator: sample k is element (0, k)
        let expected = prior(3, 0, 69, 96);
        assert_eq!(&out.samples[..10], &expected[..10]);
        // the same request is the same audio
        let again = synthesize(
            &mut fake(5.0),
            &indexer(),
            &style(),
            "hello there",
            &SynthesisOptions {
                seed: 3,
                ..SynthesisOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(again, out);
    }

    #[test]
    fn a_chunk_too_long_for_the_largest_bucket_is_refused_by_name() {
        let refused = synthesize(
            &mut fake(40.0),
            &indexer(),
            &style(),
            "hello",
            &SynthesisOptions::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(refused.contains("split the text"), "{refused}");
        assert!(
            synthesize(
                &mut fake(1.0),
                &indexer(),
                &style(),
                "hello",
                &SynthesisOptions {
                    steps: 0,
                    ..SynthesisOptions::default()
                }
            )
            .is_err()
        );
        assert!(
            synthesize(
                &mut fake(-1.0),
                &indexer(),
                &style(),
                "hello",
                &SynthesisOptions::default()
            )
            .is_err()
        );
    }

    /// FNV-1a over the little-endian bits of a tensor's numbers.
    fn digest(values: &[f32]) -> u64 {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
            })
    }

    /// **The built-in voice is the default one and is the file it was taken from, number for number.**
    ///
    /// The digests are of the style the owner supplied on 2026-11-28 (12,800 and 128 numbers).
    ///
    /// **Mutations (run):** one number of `data/supertonic/jarvis.json` changed in its sixth decimal place: the first digest fails. The built-in
    /// styles parsed without their row's pace: the pace is a style file's.
    #[test]
    fn the_built_in_voice_is_the_default_and_holds_its_numbers() {
        let styles = VoiceStyle::built_in().unwrap_or_else(|e| panic!("{e}"));
        let (name, style) = &styles[0];
        assert_eq!(*name, DEFAULT_VOICE);
        assert_eq!(style.ttl.len(), STYLE_TTL_LEN);
        assert_eq!(style.dp.len(), STYLE_DP_LEN);
        assert_eq!(digest(&style.ttl), 0x0bed_032b_fdcc_0143);
        assert_eq!(digest(&style.dp), 0x4ba7_7fd3_6e6b_e062);
        // the owner's pace for it; a style read from a file is spoken at the model's; every row's pace is one the shortening is tested at
        assert_eq!(style.pace, 1.2);
        assert!(
            BUILT_IN_STYLES
                .iter()
                .all(|row| (1.0..=crate::timescale::MOST_PACE).contains(&row.2))
        );
        assert_eq!(
            VoiceStyle::parse(BUILT_IN_STYLES[0].1).map(|style| style.pace),
            Ok(1.0)
        );
        // the file carries the two tensors and no note of where it was made
        assert!(!BUILT_IN_STYLES[0].1.contains("metadata"));
    }

    #[test]
    fn a_style_file_is_read_and_its_dims_checked() {
        let tensor = |name: &str, dims: &[usize], count: usize| {
            format!(
                "\"{name}\": {{\"data\": [{}], \"dims\": [{}], \"type\": \"float32\"}}",
                vec!["0.5"; count].join(", "),
                dims.iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let good = format!(
            "{{{}, {}}}",
            tensor("style_ttl", &[1, 50, 256], STYLE_TTL_LEN),
            tensor("style_dp", &[1, 8, 16], STYLE_DP_LEN)
        );
        let style = VoiceStyle::parse(&good).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            (style.ttl.len(), style.dp.len()),
            (STYLE_TTL_LEN, STYLE_DP_LEN)
        );
        let wrong = format!(
            "{{{}, {}}}",
            tensor("style_ttl", &[1, 50, 128], STYLE_TTL_LEN),
            tensor("style_dp", &[1, 8, 16], STYLE_DP_LEN)
        );
        assert!(VoiceStyle::parse(&wrong).is_err());
        assert!(VoiceStyle::parse("{}").is_err());
    }
}

#[cfg(test)]
mod chunk_tests {
    use super::*;

    fn indexer() -> UnicodeIndexer {
        let mut ids = vec![-1_i64; 128];
        for (k, c) in (b' '..=b'~').enumerate() {
            ids[c as usize] = k as i64 + 1;
        }
        let text = format!(
            "[{}]",
            ids.iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
        UnicodeIndexer::parse(&text).unwrap_or_else(|e| panic!("{e}"))
    }

    #[test]
    fn short_sentences_share_a_chunk_and_long_ones_are_cut_at_their_marks() {
        let index = indexer();
        // a chunk's ids count its language's tag, nine ids here
        let en = Language::ENGLISH;
        let chunks = split_chunks(&index, "One. Two! Three?", en, 128, 8).unwrap_or_default();
        assert_eq!(chunks, ["One. Two! Three?"]);
        // eleven ids hold "Hello there." and not a second sentence
        let chunks =
            split_chunks(&index, "Hello there. How are you? Fine.", en, 29, 8).unwrap_or_default();
        assert_eq!(chunks, ["Hello there.", "How are you? Fine."]);
        // a sentence of its own longer than a chunk: at the commas, then the spaces
        let long = "alpha beta gamma, delta epsilon zeta, eta theta iota";
        let chunks = split_chunks(&index, long, en, 33, 8).unwrap_or_default();
        assert!(
            chunks.len() >= 2 && chunks.iter().all(|c| id_count(&index, c, en) <= 33),
            "{chunks:?}"
        );
        assert_eq!(
            chunks.join(" ").replace(", ", " ").replace(',', ""),
            long.replace(',', "")
        );
        // the bounds
        assert!(split_chunks(&index, long, en, 33, 1).is_err());
        assert!(split_chunks(&index, &"x".repeat(40), en, 33, 8).is_err());
        assert!(split_chunks(&index, "  ", en, 33, 8).is_err());
        // an abbreviation the preparation spells out is not cut at its own full stops
        let chunks =
            split_chunks(&index, "Fruit, e.g., plums. More fruit.", en, 36, 8).unwrap_or_default();
        assert_eq!(chunks, ["Fruit, for example,  plums.", "More fruit."]);
    }

    #[test]
    fn a_chunk_is_cut_in_two_near_its_middle() {
        let (a, b) = split_in_half("one two three four").unwrap_or_default();
        assert_eq!((a.as_str(), b.as_str()), ("one two", "three four"));
        let (a, b) = split_in_half("aaa bbb, ccc ddd eee").unwrap_or_default();
        assert_eq!(a, "aaa bbb,");
        assert_eq!(b, "ccc ddd eee");
        assert!(split_in_half("word").is_none());
        // a sentence mark is preferred over a nearer comma: the cut where the chunker cuts
        let (a, b) = split_in_half("First sentence here. Then a second, longer one follows it.")
            .unwrap_or_default();
        assert_eq!(a, "First sentence here.");
        assert_eq!(b, "Then a second, longer one follows it.");
        assert!(is_chunk_too_long(&TtsRefusal(format!(
            "9 s is 300 {CHUNK_TOO_LONG} is 256"
        ))));
    }

    #[test]
    fn a_frame_carries_the_model_the_descriptors_and_aligned_payloads() {
        let inputs = [
            Tensor {
                dims: vec![1, 3],
                data: TensorData::I64(vec![1, 2, 3]),
            },
            Tensor {
                dims: vec![1],
                data: TensorData::F32(vec![0.5]),
            },
        ];
        let frame = tensor_frame("m", &inputs);
        assert_eq!(&frame[..8], b"TFTRFRM1");
        let word = |at: usize| {
            u32::from_le_bytes([frame[at], frame[at + 1], frame[at + 2], frame[at + 3]])
        };
        assert_eq!((word(8), word(12), word(16)), (1, 0, 1));
        // the name padded to 8, then the count and the reserved word
        assert_eq!(word(24), 2);
        // descriptors of 88 bytes from 32: port, dtype, rank
        assert_eq!((word(32), word(36), word(40)), (0, 98, 2));
        assert_eq!((word(32 + 88), word(36 + 88), word(40 + 88)), (1, 66, 1));
        // payloads on 8-byte boundaries, nothing after the last
        assert_eq!(frame.len(), 32 + 2 * 88 + 24 + 4);
    }
}
