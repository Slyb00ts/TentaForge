// =============================================================================
// File: hf.rs
// Description: Typed facts from a Hugging Face model directory's JSON files — config.json, tokenizer.json and tokenizer_config.json — read through this crate's bounded JSON reader, for converting a pinned safetensors release (TF-P02-079 slice 4).
// Example: let config = read_hf_config(&std::fs::read(dir.join("config.json"))?)?;
// =============================================================================

//! **What is read, and what is refused.** Only the fields a conversion needs, each with its type
//! checked: a field of the wrong type is a refusal, never a default. A field that is absent is
//! `None` only where the published files really do omit it (`head_dim`, the special-token
//! strings); everything a model's shape needs is required.
//!
//! The tokenizer facts follow the conversion `llama.cpp` applies to a byte-level BPE tokenizer
//! (`convert_hf_to_gguf.py`, `get_vocab_base`), so a file this runtime converts declares its
//! vocabulary the way every GGUF of the same model does:
//!
//! - ids `0..vocab_size`; an id no token holds is `[PAD<id>]`, type 5 (unused);
//! - an added token marked special, or spelled like a control token (`<|…|>`), is type 3
//!   (control); any other added token type 4 (user defined); every other token type 1 (normal);
//! - merges as `"left right"` strings, from either spelling `tokenizer.json` uses.

use crate::json::{JsonBudget, JsonError, JsonLimits, JsonValue, member, read_json};

/// Why a directory's JSON was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HfDirectoryError {
    Json(JsonError),
    /// A required field is absent.
    Missing(&'static str),
    /// A field holds a value of another type or out of range.
    Invalid(&'static str),
}

impl std::fmt::Display for HfDirectoryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(error) => write!(formatter, "{error}"),
            Self::Missing(field) => write!(formatter, "the file declares no `{field}`"),
            Self::Invalid(field) => write!(formatter, "`{field}` holds a value this cannot read"),
        }
    }
}

impl std::error::Error for HfDirectoryError {}

impl From<JsonError> for HfDirectoryError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

/// The bounds one directory file is read under: a `tokenizer.json` holds about 150,000 tokens and
/// 150,000–300,000 merges, so a few million values.
const LIMITS: JsonLimits = JsonLimits {
    depth: 64,
    string_bytes: 1 << 20,
    values: 8_000_000,
    number_bytes: 1 << 26,
};

/// A configuration document under the same limits as every Hugging Face file here.
pub(crate) fn parse(bytes: &[u8]) -> Result<JsonValue, HfDirectoryError> {
    let mut budget = JsonBudget::new(LIMITS.values, 1 << 28, LIMITS.number_bytes);
    Ok(read_json(bytes, LIMITS, &mut budget)?)
}

fn object(value: &JsonValue) -> Result<&[(String, JsonValue)], HfDirectoryError> {
    value
        .as_object()
        .ok_or(HfDirectoryError::Invalid("the document"))
}

fn unsigned(
    members: &[(String, JsonValue)],
    key: &'static str,
) -> Result<Option<u64>, HfDirectoryError> {
    match member(members, key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(value) => value
            .as_unsigned()
            .map_err(|_| HfDirectoryError::Invalid(key))?
            .map(Some)
            .ok_or(HfDirectoryError::Invalid(key)),
    }
}

fn required(members: &[(String, JsonValue)], key: &'static str) -> Result<u64, HfDirectoryError> {
    unsigned(members, key)?.ok_or(HfDirectoryError::Missing(key))
}

fn float(value: &JsonValue, key: &'static str) -> Result<f64, HfDirectoryError> {
    let JsonValue::Number(number) = value else {
        return Err(HfDirectoryError::Invalid(key));
    };
    number
        .lexeme()
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or(HfDirectoryError::Invalid(key))
}

fn boolean(
    members: &[(String, JsonValue)],
    key: &'static str,
) -> Result<Option<bool>, HfDirectoryError> {
    match member(members, key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Bool(flag)) => Ok(Some(*flag)),
        Some(_) => Err(HfDirectoryError::Invalid(key)),
    }
}

/// **A model's `config.json`**: the shape a conversion writes into the converted file.
#[derive(Clone, Debug, PartialEq)]
pub struct HfConfig {
    pub model_type: String,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_hidden_layers: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    /// Absent in a Llama configuration, where it is `hidden_size / num_attention_heads`.
    pub head_dim: Option<u64>,
    pub max_position_embeddings: u64,
    pub vocab_size: u64,
    pub rms_norm_eps: f64,
    /// `rope_theta`, at the top level or under `rope_parameters` (a newer spelling).
    pub rope_theta: f64,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u64>,
    pub eos_token_id: Option<u64>,
    /// `rope_scaling` with `rope_type: "llama3"`; `None` when the configuration declares none.
    pub rope_scaling: Option<HfLlama3Scaling>,
}

/// **Llama-3 rotary scaling**, as `rope_scaling` declares it (`rope_type: "llama3"`): frequencies
/// whose wavelength is below `original / high` are kept, above `original / low` divided by
/// `factor`, and the band between interpolated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HfLlama3Scaling {
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_position_embeddings: f64,
}

impl HfLlama3Scaling {
    /// **The divisor of each of a head's `head_dim / 2` rotary frequencies**, as llama.cpp's
    /// converter writes `rope_freqs.weight`: 1 below the band, `factor` above it, and between them
    /// `1 / ((1 - smooth) / factor + smooth)`, so `frequency / divisor` is Hugging Face's
    /// interpolated frequency. Computed in `f64` and rounded once to `f32`.
    #[must_use]
    pub fn divisors(&self, rope_theta: f64, head_dim: u64) -> Vec<f32> {
        let low_wavelength = self.original_max_position_embeddings / self.low_freq_factor;
        let high_wavelength = self.original_max_position_embeddings / self.high_freq_factor;
        (0..head_dim / 2)
            .map(|index| {
                let frequency = rope_theta.powf(-2.0 * index as f64 / head_dim as f64);
                let wavelength = 2.0 * std::f64::consts::PI / frequency;
                let divisor = if wavelength < high_wavelength {
                    1.0
                } else if wavelength > low_wavelength {
                    self.factor
                } else {
                    let smooth = (self.original_max_position_embeddings / wavelength
                        - self.low_freq_factor)
                        / (self.high_freq_factor - self.low_freq_factor);
                    1.0 / ((1.0 - smooth) / self.factor + smooth)
                };
                divisor as f32
            })
            .collect()
    }
}

/// **A Hugging Face JSON file as its document**, under the bounds every file here is read under,
/// for a converter whose configuration no typed reader of this module describes (Qwen3.8-Flash-Next's
/// nested `text_config`, TF-P02-138).
pub fn read_hf_json(bytes: &[u8]) -> Result<JsonValue, HfDirectoryError> {
    parse(bytes)
}

/// Reads a `config.json`.
pub fn read_hf_config(bytes: &[u8]) -> Result<HfConfig, HfDirectoryError> {
    let document = parse(bytes)?;
    config_of(object(&document)?)
}

fn config_of(members: &[(String, JsonValue)]) -> Result<HfConfig, HfDirectoryError> {
    let model_type = member(members, "model_type")
        .and_then(JsonValue::as_text)
        .ok_or(HfDirectoryError::Missing("model_type"))?
        .to_owned();
    let rope_theta = match member(members, "rope_theta") {
        Some(value) => float(value, "rope_theta")?,
        None => {
            let parameters = member(members, "rope_parameters")
                .and_then(JsonValue::as_object)
                .ok_or(HfDirectoryError::Missing("rope_theta"))?;
            float(
                member(parameters, "rope_theta").ok_or(HfDirectoryError::Missing("rope_theta"))?,
                "rope_theta",
            )?
        }
    };
    // A single end-of-sequence id; a list of them is a generator's concern this does not read.
    let eos_token_id = match member(members, "eos_token_id") {
        Some(JsonValue::Array(_)) => None,
        _ => unsigned(members, "eos_token_id")?,
    };
    let rope_scaling = match member(members, "rope_scaling") {
        None | Some(JsonValue::Null) => None,
        // `default` is no scaling (Qwen3-ASR declares it beside its interleaved multi-section rotary,
        // which text-only positions reduce to the ordinary one)
        Some(JsonValue::Object(scaling))
            if member(scaling, "rope_type").and_then(JsonValue::as_text) == Some("default") =>
        {
            None
        }
        Some(JsonValue::Object(scaling)) => {
            if member(scaling, "rope_type").and_then(JsonValue::as_text) != Some("llama3") {
                return Err(HfDirectoryError::Invalid("rope_scaling"));
            }
            let field = |key: &'static str| {
                float(
                    member(scaling, key).ok_or(HfDirectoryError::Missing(key))?,
                    key,
                )
            };
            Some(HfLlama3Scaling {
                factor: field("factor")?,
                low_freq_factor: field("low_freq_factor")?,
                high_freq_factor: field("high_freq_factor")?,
                original_max_position_embeddings: field("original_max_position_embeddings")?,
            })
        }
        Some(_) => return Err(HfDirectoryError::Invalid("rope_scaling")),
    };
    Ok(HfConfig {
        rope_scaling,
        model_type,
        hidden_size: required(members, "hidden_size")?,
        intermediate_size: required(members, "intermediate_size")?,
        num_hidden_layers: required(members, "num_hidden_layers")?,
        num_attention_heads: required(members, "num_attention_heads")?,
        num_key_value_heads: required(members, "num_key_value_heads")?,
        head_dim: unsigned(members, "head_dim")?,
        max_position_embeddings: required(members, "max_position_embeddings")?,
        vocab_size: required(members, "vocab_size")?,
        rms_norm_eps: float(
            member(members, "rms_norm_eps").ok_or(HfDirectoryError::Missing("rms_norm_eps"))?,
            "rms_norm_eps",
        )?,
        rope_theta,
        tie_word_embeddings: boolean(members, "tie_word_embeddings")?.unwrap_or(false),
        bos_token_id: unsigned(members, "bos_token_id")?,
        eos_token_id,
    })
}

/// **A `tokenizer_config.json`**: the special tokens by spelling and the chat template.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HfTokenizerConfig {
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub pad_token: Option<String>,
    pub add_bos_token: Option<bool>,
    pub chat_template: Option<String>,
}

/// A special token is a string, or an object whose `content` is the string.
fn token_spelling(
    members: &[(String, JsonValue)],
    key: &'static str,
) -> Result<Option<String>, HfDirectoryError> {
    match member(members, key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Text(text)) => Ok(Some(text.clone())),
        Some(JsonValue::Object(inner)) => member(inner, "content")
            .and_then(JsonValue::as_text)
            .map(|text| Some(text.to_owned()))
            .ok_or(HfDirectoryError::Invalid(key)),
        Some(_) => Err(HfDirectoryError::Invalid(key)),
    }
}

/// Reads a `tokenizer_config.json`.
pub fn read_hf_tokenizer_config(bytes: &[u8]) -> Result<HfTokenizerConfig, HfDirectoryError> {
    let document = parse(bytes)?;
    let members = object(&document)?;
    let chat_template = match member(members, "chat_template") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Text(text)) => Some(text.clone()),
        Some(_) => return Err(HfDirectoryError::Invalid("chat_template")),
    };
    Ok(HfTokenizerConfig {
        bos_token: token_spelling(members, "bos_token")?,
        eos_token: token_spelling(members, "eos_token")?,
        pad_token: token_spelling(members, "pad_token")?,
        add_bos_token: boolean(members, "add_bos_token")?,
        chat_template,
    })
}

/// GGUF token types, as `llama.cpp` writes them.
pub const TOKEN_TYPE_NORMAL: i32 = 1;
pub const TOKEN_TYPE_CONTROL: i32 = 3;
pub const TOKEN_TYPE_USER_DEFINED: i32 = 4;
pub const TOKEN_TYPE_UNUSED: i32 = 5;

/// **A byte-level BPE `tokenizer.json`**, laid out as a GGUF vocabulary of `vocab_size` ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HfTokenizer {
    /// One spelling per id.
    pub tokens: Vec<String>,
    /// One GGUF token type per id.
    pub token_types: Vec<i32>,
    /// `"left right"`, in rank order.
    pub merges: Vec<String>,
    /// The pre-tokenizer's split pattern: the regex of its one `Split` step.
    pub split_pattern: String,
}

impl HfTokenizer {
    /// The id spelled `text`, if one is.
    #[must_use]
    pub fn id_of(&self, text: &str) -> Option<u32> {
        self.tokens
            .iter()
            .position(|token| token == text)
            .and_then(|id| u32::try_from(id).ok())
    }
}

/// `llama.cpp`'s `does_token_look_special` for the spellings these vocabularies use.
fn looks_special(text: &str) -> bool {
    matches!(text, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
        || (text.starts_with("<|") && text.ends_with("|>"))
        || (text.starts_with("<\u{ff5c}") && text.ends_with("\u{ff5c}>"))
        || (text.starts_with("<unused") && text.ends_with('>'))
}

/// The regex of the pre-tokenizer's split step, from either layout `tokenizers` writes: a `Split`
/// directly, or a `Sequence` whose first step is a `Split` (followed by `ByteLevel`).
fn split_pattern(pre: &JsonValue) -> Result<String, HfDirectoryError> {
    let members = object(pre)?;
    let kind = member(members, "type").and_then(JsonValue::as_text);
    let split = match kind {
        Some("Split") => members,
        Some("Sequence") => member(members, "pretokenizers")
            .and_then(JsonValue::as_array)
            .and_then(|steps| {
                steps
                    .iter()
                    .filter_map(JsonValue::as_object)
                    .find(|step| member(step, "type").and_then(JsonValue::as_text) == Some("Split"))
            })
            .ok_or(HfDirectoryError::Missing("pre_tokenizer Split"))?,
        _ => return Err(HfDirectoryError::Invalid("pre_tokenizer")),
    };
    member(split, "pattern")
        .and_then(JsonValue::as_object)
        .and_then(|pattern| member(pattern, "Regex"))
        .and_then(JsonValue::as_text)
        .map(str::to_owned)
        .ok_or(HfDirectoryError::Missing("pre_tokenizer pattern"))
}

/// What a byte-level BPE tokenizer is made of, whichever files spell it.
struct TokenizerParts {
    vocabulary: Vec<(String, u64)>,
    /// `(id, spelling, special)`.
    added: Vec<(u64, String, bool)>,
    merges: Vec<String>,
    split_pattern: String,
}

/// Lays the parts out as a GGUF vocabulary of `vocab_size` ids.
fn lay_out(parts: TokenizerParts, vocab_size: u64) -> Result<HfTokenizer, HfDirectoryError> {
    let size = usize::try_from(vocab_size).map_err(|_| HfDirectoryError::Invalid("vocab_size"))?;
    let mut tokens: Vec<Option<String>> = vec![None; size];
    let mut token_types = vec![TOKEN_TYPE_NORMAL; size];
    let mut place = |id: u64, text: &str| -> Result<usize, HfDirectoryError> {
        let id = usize::try_from(id).map_err(|_| HfDirectoryError::Invalid("a token id"))?;
        let slot = tokens
            .get_mut(id)
            .ok_or(HfDirectoryError::Invalid("a token id"))?;
        if slot.as_deref().is_some_and(|held| held != text) {
            return Err(HfDirectoryError::Invalid(
                "a token id held by two spellings",
            ));
        }
        *slot = Some(text.to_owned());
        Ok(id)
    };
    for (text, id) in &parts.vocabulary {
        place(*id, text)?;
    }
    for (id, text, special) in &parts.added {
        let id = place(*id, text)?;
        let kind = if *special || looks_special(text) {
            TOKEN_TYPE_CONTROL
        } else {
            TOKEN_TYPE_USER_DEFINED
        };
        if let Some(slot) = token_types.get_mut(id) {
            *slot = kind;
        }
    }
    let tokens = tokens
        .into_iter()
        .zip(token_types.iter_mut())
        .enumerate()
        .map(|(id, (token, kind))| {
            token.unwrap_or_else(|| {
                *kind = TOKEN_TYPE_UNUSED;
                format!("[PAD{id}]")
            })
        })
        .collect();
    Ok(HfTokenizer {
        tokens,
        token_types,
        merges: parts.merges,
        split_pattern: parts.split_pattern,
    })
}

/// **A Unigram `tokenizer.json`** (`sdadas/polish-reranker-roberta-v3`): the pieces with their
/// log-probabilities in id order, the unknown piece, the added tokens, and the one pipeline this
/// reader admits around them: an `NFKC` normalizer, a `Metaspace` pre-tokenizer writing spaces as
/// U+2581 that splits before each one and prepends nothing, and no byte fallback. Anything else
/// is refused by name: a pipeline this crate has not compared against the model's own tokenizer
/// has no ids to agree with.
#[derive(Clone, Debug, PartialEq)]
pub struct HfUnigramTokenizer {
    /// `(spelling, score)` an id, the file's order.
    pub pieces: Vec<(String, f64)>,
    /// The id a character no piece covers becomes.
    pub unk_id: u32,
    /// `(id, spelling, special)` of every added token.
    pub added: Vec<(u32, String, bool)>,
}

/// Reads a Unigram `tokenizer.json` ([`HfUnigramTokenizer`]).
pub fn read_hf_unigram_tokenizer(bytes: &[u8]) -> Result<HfUnigramTokenizer, HfDirectoryError> {
    let document = parse(bytes)?;
    let members = object(&document)?;
    let model = member(members, "model")
        .and_then(JsonValue::as_object)
        .ok_or(HfDirectoryError::Missing("model"))?;
    if member(model, "type").and_then(JsonValue::as_text) != Some("Unigram") {
        return Err(HfDirectoryError::Invalid("model.type"));
    }
    if boolean(model, "byte_fallback")?.unwrap_or(false) {
        return Err(HfDirectoryError::Invalid("model.byte_fallback"));
    }
    let normalizer = member(members, "normalizer")
        .and_then(JsonValue::as_object)
        .ok_or(HfDirectoryError::Missing("normalizer"))?;
    if member(normalizer, "type").and_then(JsonValue::as_text) != Some("NFKC") {
        return Err(HfDirectoryError::Invalid("normalizer"));
    }
    let pre = member(members, "pre_tokenizer")
        .and_then(JsonValue::as_object)
        .ok_or(HfDirectoryError::Missing("pre_tokenizer"))?;
    if member(pre, "type").and_then(JsonValue::as_text) != Some("Metaspace")
        || member(pre, "replacement").and_then(JsonValue::as_text) != Some("\u{2581}")
        || member(pre, "prepend_scheme").and_then(JsonValue::as_text) != Some("never")
        || boolean(pre, "split")? != Some(true)
    {
        return Err(HfDirectoryError::Invalid("pre_tokenizer"));
    }
    let unk_id = u32::try_from(required(model, "unk_id")?)
        .map_err(|_| HfDirectoryError::Invalid("model.unk_id"))?;
    let mut pieces = Vec::new();
    for piece in member(model, "vocab")
        .and_then(JsonValue::as_array)
        .ok_or(HfDirectoryError::Missing("model.vocab"))?
    {
        let [JsonValue::Text(text), score] = piece.as_array().unwrap_or_default() else {
            return Err(HfDirectoryError::Invalid("model.vocab"));
        };
        pieces.push((text.clone(), float(score, "model.vocab")?));
    }
    if unk_id as usize >= pieces.len() {
        return Err(HfDirectoryError::Invalid("model.unk_id"));
    }
    let mut added = Vec::new();
    for token in member(members, "added_tokens")
        .and_then(JsonValue::as_array)
        .ok_or(HfDirectoryError::Missing("added_tokens"))?
    {
        let token = object(token)?;
        let text = member(token, "content")
            .and_then(JsonValue::as_text)
            .ok_or(HfDirectoryError::Missing("added_tokens.content"))?;
        let id =
            u32::try_from(unsigned(token, "id")?.ok_or(HfDirectoryError::Invalid("a token id"))?)
                .map_err(|_| HfDirectoryError::Invalid("a token id"))?;
        added.push((
            id,
            text.to_owned(),
            boolean(token, "special")?.unwrap_or(false),
        ));
    }
    Ok(HfUnigramTokenizer {
        pieces,
        unk_id,
        added,
    })
}

/// Reads a byte-level BPE `tokenizer.json` into `vocab_size` ids.
pub fn read_hf_tokenizer(bytes: &[u8], vocab_size: u64) -> Result<HfTokenizer, HfDirectoryError> {
    let document = parse(bytes)?;
    let members = object(&document)?;
    let model = member(members, "model")
        .and_then(JsonValue::as_object)
        .ok_or(HfDirectoryError::Missing("model"))?;
    if member(model, "type").and_then(JsonValue::as_text) != Some("BPE") {
        return Err(HfDirectoryError::Invalid("model.type"));
    }
    let mut vocabulary = Vec::new();
    for (text, id) in member(model, "vocab")
        .and_then(JsonValue::as_object)
        .ok_or(HfDirectoryError::Missing("model.vocab"))?
    {
        let id = id
            .as_unsigned()
            .map_err(|_| HfDirectoryError::Invalid("model.vocab"))?
            .ok_or(HfDirectoryError::Invalid("a token id"))?;
        vocabulary.push((text.clone(), id));
    }
    let mut added = Vec::new();
    for token in member(members, "added_tokens")
        .and_then(JsonValue::as_array)
        .ok_or(HfDirectoryError::Missing("added_tokens"))?
    {
        let token = object(token)?;
        let text = member(token, "content")
            .and_then(JsonValue::as_text)
            .ok_or(HfDirectoryError::Missing("added_tokens.content"))?;
        let id = unsigned(token, "id")?.ok_or(HfDirectoryError::Invalid("a token id"))?;
        added.push((
            id,
            text.to_owned(),
            boolean(token, "special")?.unwrap_or(false),
        ));
    }
    let merges = member(model, "merges")
        .and_then(JsonValue::as_array)
        .ok_or(HfDirectoryError::Missing("model.merges"))?
        .iter()
        .map(|merge| match merge {
            JsonValue::Text(text) => Ok(text.clone()),
            JsonValue::Array(pair) => match pair.as_slice() {
                [JsonValue::Text(left), JsonValue::Text(right)] => Ok(format!("{left} {right}")),
                _ => Err(HfDirectoryError::Invalid("model.merges")),
            },
            _ => Err(HfDirectoryError::Invalid("model.merges")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let split_pattern = split_pattern(
        member(members, "pre_tokenizer").ok_or(HfDirectoryError::Missing("pre_tokenizer"))?,
    )?;
    lay_out(
        TokenizerParts {
            vocabulary,
            added,
            merges,
            split_pattern,
        },
        vocab_size,
    )
}

/// **A byte-level BPE tokenizer from a release that ships no `tokenizer.json`** (`Qwen2Tokenizer`):
/// `vocab.json` (spelling to id), `merges.txt` (a `#version` line, then one `left right` a line,
/// in rank order) and the `added_tokens_decoder` of `tokenizer_config.json` (id to
/// `{content, special}`), with the split pattern the caller declares for the family.
pub fn read_hf_bpe_files(
    vocab_json: &[u8],
    merges_txt: &[u8],
    tokenizer_config: &[u8],
    split_pattern: &str,
    vocab_size: u64,
) -> Result<HfTokenizer, HfDirectoryError> {
    let vocabulary_document = parse(vocab_json)?;
    let mut vocabulary = Vec::new();
    for (text, id) in object(&vocabulary_document)? {
        let id = id
            .as_unsigned()
            .map_err(|_| HfDirectoryError::Invalid("vocab.json"))?
            .ok_or(HfDirectoryError::Invalid("a token id"))?;
        vocabulary.push((text.clone(), id));
    }
    let merges_text =
        std::str::from_utf8(merges_txt).map_err(|_| HfDirectoryError::Invalid("merges.txt"))?;
    let merges = merges_text
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with("#version"))
        .map(str::to_owned)
        .collect();
    let configuration = parse(tokenizer_config)?;
    let mut added = Vec::new();
    for (key, token) in member(object(&configuration)?, "added_tokens_decoder")
        .and_then(JsonValue::as_object)
        .ok_or(HfDirectoryError::Missing("added_tokens_decoder"))?
    {
        let id = key
            .parse::<u64>()
            .map_err(|_| HfDirectoryError::Invalid("added_tokens_decoder"))?;
        let token = object(token)?;
        let text = member(token, "content")
            .and_then(JsonValue::as_text)
            .ok_or(HfDirectoryError::Missing("added_tokens_decoder.content"))?;
        added.push((
            id,
            text.to_owned(),
            boolean(token, "special")?.unwrap_or(false),
        ));
    }
    lay_out(
        TokenizerParts {
            vocabulary,
            added,
            merges,
            split_pattern: split_pattern.to_owned(),
        },
        vocab_size,
    )
}

/// **The audio facts of a Qwen3-ASR `config.json`**: the tower's geometry and the three tokens that
/// frame audio in a prompt, with the text model's configuration beside them.
#[derive(Clone, Debug, PartialEq)]
pub struct HfQwen3AsrConfig {
    pub text: HfConfig,
    pub mel_bins: u64,
    pub tower_layers: u64,
    pub tower_heads: u64,
    pub tower_state: u64,
    pub tower_feed_forward: u64,
    pub conv_channels: u64,
    pub n_window: u64,
    pub n_window_infer: u64,
    pub output_dim: u64,
    pub audio_start_token: u64,
    pub audio_end_token: u64,
    pub audio_pad_token: u64,
}

/// Reads a Qwen3-ASR `config.json` (`thinker_config.audio_config`, `.text_config` and the audio
/// token ids).
pub fn read_hf_qwen3_asr_config(bytes: &[u8]) -> Result<HfQwen3AsrConfig, HfDirectoryError> {
    let document = parse(bytes)?;
    let thinker = object(
        member(object(&document)?, "thinker_config")
            .ok_or(HfDirectoryError::Missing("thinker_config"))?,
    )?;
    let audio =
        object(member(thinker, "audio_config").ok_or(HfDirectoryError::Missing("audio_config"))?)?;
    let text = config_of(object(
        member(thinker, "text_config").ok_or(HfDirectoryError::Missing("text_config"))?,
    )?)?;
    Ok(HfQwen3AsrConfig {
        text,
        mel_bins: required(audio, "num_mel_bins")?,
        tower_layers: required(audio, "encoder_layers")?,
        tower_heads: required(audio, "encoder_attention_heads")?,
        tower_state: required(audio, "d_model")?,
        tower_feed_forward: required(audio, "encoder_ffn_dim")?,
        conv_channels: required(audio, "downsample_hidden_size")?,
        n_window: required(audio, "n_window")?,
        n_window_infer: required(audio, "n_window_infer")?,
        output_dim: required(audio, "output_dim")?,
        audio_start_token: required(thinker, "audio_start_token_id")?,
        audio_end_token: required(thinker, "audio_end_token_id")?,
        audio_pad_token: required(thinker, "audio_token_id")?,
    })
}

#[cfg(test)]
mod tests {

    /// **The Llama-3 divisors are llama.cpp's**, at Nemotron's configuration (base 5e5, head 64,
    /// factor 32, low 1, high 4, original 8192): pairs 0 to 14 keep their frequency (divisor 1),
    /// pairs 18 and above are divided by 32, and the band between interpolates — pair 16's divisor
    /// is `1 / ((1 - s) / 32 + s)` for its smoothing `s`.
    #[test]
    fn llama3_divisors_keep_divide_and_interpolate() {
        let scaling = super::HfLlama3Scaling {
            factor: 32.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 8192.0,
        };
        let divisors = scaling.divisors(500_000.0, 64);
        assert_eq!(divisors.len(), 32);
        assert!(divisors[..15].iter().all(|divisor| *divisor == 1.0));
        assert!(divisors[18..].iter().all(|divisor| *divisor == 32.0));
        let frequency = 500_000.0_f64.powf(-32.0 / 64.0);
        let smooth = (8192.0 / (2.0 * std::f64::consts::PI / frequency) - 1.0) / 3.0;
        assert_eq!(
            divisors[16],
            (1.0 / ((1.0 - smooth) / 32.0 + smooth)) as f32
        );
        assert!(divisors[15] > 1.0 && divisors[17] < 32.0);
    }
    use super::{
        HfDirectoryError, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL, TOKEN_TYPE_UNUSED,
        TOKEN_TYPE_USER_DEFINED, read_hf_config, read_hf_tokenizer, read_hf_tokenizer_config,
    };

    /// **`rope_theta` is read at the top level or under `rope_parameters`**, an absent `head_dim`
    /// is `None`, and a shape field of the wrong type is refused rather than defaulted.
    #[test]
    fn a_config_reads_its_shape_in_either_spelling() {
        let top = br#"{"model_type":"qwen3","hidden_size":1024,"intermediate_size":3072,
            "num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,
            "max_position_embeddings":40960,"vocab_size":151669,"rms_norm_eps":1e-06,
            "rope_theta":1000000,"tie_word_embeddings":true,"bos_token_id":151643,
            "eos_token_id":151645}"#;
        let config = read_hf_config(top).expect("a config");
        assert_eq!(config.rope_theta, 1_000_000.0);
        assert_eq!(config.rms_norm_eps, 1e-6);
        assert_eq!(config.head_dim, Some(128));
        assert!(config.tie_word_embeddings);
        let nested = br#"{"model_type":"qwen3","hidden_size":1,"intermediate_size":1,
            "num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,
            "max_position_embeddings":1,"vocab_size":1,"rms_norm_eps":1e-6,
            "rope_parameters":{"rope_theta":3500000.0,"rope_type":"default"}}"#;
        let config = read_hf_config(nested).expect("a config");
        assert_eq!(config.rope_theta, 3_500_000.0);
        assert_eq!(config.head_dim, None);
        let wrong = br#"{"model_type":"qwen3","hidden_size":"1024","rope_theta":1}"#;
        assert_eq!(
            read_hf_config(wrong),
            Err(HfDirectoryError::Invalid("hidden_size"))
        );
    }

    /// **The vocabulary is laid out the way `llama.cpp` lays it out**: an id with no token is
    /// `[PAD<id>]` and unused, an added special token is control, an added token spelled `<|…|>`
    /// is control even when not marked special, any other added token is user defined; merges in
    /// both spellings become `"left right"`.
    #[test]
    fn a_tokenizer_lays_out_ids_types_and_merges() {
        let json = r#"{"added_tokens":[
              {"id":3,"content":"<|end|>","special":true},
              {"id":4,"content":"<think>","special":false},
              {"id":5,"content":"<|tool|>","special":false}],
            "pre_tokenizer":{"type":"Sequence","pretokenizers":[
              {"type":"Split","pattern":{"Regex":"\\p{N}"},"behavior":"Isolated"},
              {"type":"ByteLevel"}]},
            "model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":[["a","b"],"ab ab"]}}"#;
        let tokenizer = read_hf_tokenizer(json.as_bytes(), 7).expect("a tokenizer");
        assert_eq!(
            tokenizer.tokens,
            ["a", "b", "ab", "<|end|>", "<think>", "<|tool|>", "[PAD6]"]
        );
        assert_eq!(
            tokenizer.token_types,
            [
                TOKEN_TYPE_NORMAL,
                TOKEN_TYPE_NORMAL,
                TOKEN_TYPE_NORMAL,
                TOKEN_TYPE_CONTROL,
                TOKEN_TYPE_USER_DEFINED,
                TOKEN_TYPE_CONTROL,
                TOKEN_TYPE_UNUSED
            ]
        );
        assert_eq!(tokenizer.merges, ["a b", "ab ab"]);
        assert_eq!(tokenizer.split_pattern, "\\p{N}");
        assert_eq!(tokenizer.id_of("<think>"), Some(4));
        assert!(
            read_hf_tokenizer(json.as_bytes(), 5).is_err(),
            "an id past the vocabulary"
        );
    }

    /// Special tokens are read as strings or as `{"content": …}` objects.
    #[test]
    fn a_tokenizer_config_reads_both_token_spellings() {
        let json = br#"{"bos_token":null,"eos_token":"<|im_end|>",
            "pad_token":{"content":"<|endoftext|>","special":true},"add_bos_token":false,
            "chat_template":"{{ x }}"}"#;
        let config = read_hf_tokenizer_config(json).expect("a config");
        assert_eq!(config.bos_token, None);
        assert_eq!(config.eos_token.as_deref(), Some("<|im_end|>"));
        assert_eq!(config.pad_token.as_deref(), Some("<|endoftext|>"));
        assert_eq!(config.add_bos_token, Some(false));
        assert_eq!(config.chat_template.as_deref(), Some("{{ x }}"));
    }
}
