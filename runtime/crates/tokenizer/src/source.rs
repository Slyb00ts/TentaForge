// =============================================================================
// File: source.rs
// Description: The vocabulary arrays, lifted out of the admitted GGUF document.
// Example: read_vocabulary(&mut original, &document, VocabularyLimits::default())
// =============================================================================

//! There is one walk over a model file in this workspace, and it is `tenta_model_formats`'.
//!
//! Until `TF-P02-023` this module carried a second one: `GgufDocument` counted array elements and
//! walked past their contents, so encoding — which needs the contents — had to read the metadata
//! block again and then prove, entry by entry and tensor by tensor, that the two walks had seen the
//! same bytes. That proof worked, and it was still two parsers over one file, which is the shape
//! that has cost this tree six defects. The reader now keeps the elements of every array it admits,
//! so this module reads nothing: it lifts the four tokenizer arrays out of the document that was
//! already admitted, and there is nothing left for a second parser to disagree with.
//!
//! What stays here is the tokenizer's own bounds. `GgufLimits` says what a *file* may cost to
//! admit; [`VocabularyLimits`] says what a *vocabulary* may be, which is a smaller question with a
//! different answer, and a caller sets both.

use crate::error::TokenizerError;
use tenta_model_formats::{GgufDocument, MetadataArray, MetadataValue};

const KEY_TOKENS: &str = "tokenizer.ggml.tokens";
const KEY_SCORES: &str = "tokenizer.ggml.scores";
const KEY_TOKEN_TYPE: &str = "tokenizer.ggml.token_type";
const KEY_MERGES: &str = "tokenizer.ggml.merges";
const KEY_ADD_BOS: &str = "tokenizer.ggml.add_bos_token";
const KEY_ADD_EOS: &str = "tokenizer.ggml.add_eos_token";
const KEY_ADD_SPACE_PREFIX: &str = "tokenizer.ggml.add_space_prefix";

/// What a vocabulary is allowed to be.
///
/// These are the tokenizer's bounds, checked against the counts the admitted document holds. The
/// bounds that guard the *reading* — how many bytes of metadata may be consumed, how long one
/// string may be on the way in — belong to `GgufLimits`, because reading is what that crate does;
/// duplicating them here would be two allowances for one file with nothing keeping them equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VocabularyLimits {
    /// Most tokens a vocabulary may declare.
    pub tokens: u64,
    /// Most merge rules a vocabulary may declare.
    pub merges: u64,
    /// Most bytes one token or one merge rule may spell.
    pub entry_bytes: u64,
}

impl Default for VocabularyLimits {
    fn default() -> Self {
        Self {
            tokens: 1_000_000,
            merges: 1_000_000,
            // 4 KiB: OLMo's vocabulary spells a token of 1,025 bytes (a run of spaces); the bound is a
            // hostile-input guard, not a property of any model.
            entry_bytes: 4096,
        }
    }
}

/// The tokenizer arrays exactly as the file spells them, before any interpretation.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RawVocabulary {
    pub(crate) tokens: Vec<Box<[u8]>>,
    pub(crate) token_types: Vec<i32>,
    /// Empty when the file declares no scores; never zero-filled to match the token count.
    pub(crate) scores: Vec<f32>,
    /// Empty when the file declares no merges.
    pub(crate) merges: Vec<Box<[u8]>>,
    /// `None` means the key is absent, which is not the same as the key saying `false`.
    pub(crate) declared_add_bos: Option<bool>,
    /// `None` means the key is absent, which is not the same as the key saying `false`.
    pub(crate) declared_add_eos: Option<bool>,
    /// `None` means the key is absent, which is not the same as the key saying `false`.
    pub(crate) declared_add_space_prefix: Option<bool>,
}

pub(crate) struct RawVocabularyConstruction {
    pub(crate) entered: bool,
    pub(crate) returned: bool,
    pub(crate) raw: Option<RawVocabulary>,
    pub(crate) pending_string: Option<Box<[u8]>>,
    pub(crate) refusal: Option<TokenizerError>,
}

impl RawVocabularyConstruction {
    pub(crate) const fn prepare() -> Self {
        Self {
            entered: false,
            returned: false,
            raw: Some(RawVocabulary {
                tokens: Vec::new(),
                token_types: Vec::new(),
                scores: Vec::new(),
                merges: Vec::new(),
                declared_add_bos: None,
                declared_add_eos: None,
                declared_add_space_prefix: None,
            }),
            pending_string: None,
            refusal: None,
        }
    }
}

/// Lifts the arrays into the original retained destination in their declared order.
pub(crate) fn read_vocabulary(
    original: &mut RawVocabularyConstruction,
    document: &GgufDocument,
    limits: VocabularyLimits,
) -> bool {
    if original.entered || original.refusal.is_some() {
        return false;
    }
    original.entered = true;
    let reply = (|| -> Result<(), TokenizerError> {
        let raw = original
            .raw
            .as_mut()
            .ok_or(TokenizerError::MalformedSource(
                "the original raw vocabulary destination is absent",
            ))?;
        required_strings(
            &mut raw.tokens,
            &mut original.pending_string,
            document,
            KEY_TOKENS,
            "tokens",
            limits.tokens,
            limits,
        )?;
        required_int32(
            &mut raw.token_types,
            document,
            KEY_TOKEN_TYPE,
            limits.tokens,
        )?;
        // Tekken GGUFs store a zero i32 placeholder per token. These are not
        // scores. Validate them before leaving the ranked BPE score list empty.
        if matches!(document.metadata("tokenizer.ggml.model"),Some(MetadataValue::String(model)) if model=="gpt2")
            && matches!(document.metadata("tokenizer.ggml.pre"),Some(MetadataValue::String(pre)) if pre=="tekken-num3")
            && let Some(MetadataArray::Int32(values)) = document.array(KEY_SCORES)
        {
            if values.len() != raw.tokens.len() || values.iter().any(|&value| value != 0) {
                return Err(TokenizerError::MalformedSource(
                    "invalid Tekken score placeholders",
                ));
            }
        } else {
            optional_float32(&mut raw.scores, document, KEY_SCORES, limits.tokens)?;
        }
        optional_strings(
            &mut raw.merges,
            &mut original.pending_string,
            document,
            KEY_MERGES,
            "merges",
            limits.merges,
            limits,
        )?;
        raw.declared_add_bos = declared_bool(document, KEY_ADD_BOS)?;
        raw.declared_add_eos = declared_bool(document, KEY_ADD_EOS)?;
        raw.declared_add_space_prefix = declared_bool(document, KEY_ADD_SPACE_PREFIX)?;
        Ok(())
    })();
    if let Err(cause) = reply {
        original.refusal = Some(cause);
    }
    original.returned = true;
    original.refusal.is_none()
}

/// The byte strings of an array the vocabulary requires.
///
/// The absent key is checked here rather than by testing the vector for emptiness, because an
/// absent array and an array of no elements are different files and must get different refusals.
fn required_strings(
    destination: &mut Vec<Box<[u8]>>,
    pending: &mut Option<Box<[u8]>>,
    document: &GgufDocument,
    key: &'static str,
    what: &'static str,
    allowance: u64,
    limits: VocabularyLimits,
) -> Result<(), TokenizerError> {
    if document.array(key).is_none() {
        return Err(TokenizerError::MissingKey(key));
    }
    optional_strings(destination, pending, document, key, what, allowance, limits)
}

/// The byte strings of an array the vocabulary may or may not declare.
///
/// An absent key is an empty vector, which is what "the model declares none" means for merges and
/// is caught for tokens by [`required_strings`].
fn optional_strings(
    destination: &mut Vec<Box<[u8]>>,
    pending: &mut Option<Box<[u8]>>,
    document: &GgufDocument,
    key: &'static str,
    what: &'static str,
    allowance: u64,
    limits: VocabularyLimits,
) -> Result<(), TokenizerError> {
    let Some(array) = document.array(key) else {
        return Ok(());
    };
    let MetadataArray::String(values) = array else {
        return Err(TokenizerError::WrongType(key));
    };
    admit_count(what, array.len(), allowance)?;
    for value in values {
        let bytes = value.len() as u64;
        if bytes > limits.entry_bytes {
            return Err(TokenizerError::LimitExceeded {
                what: "string bytes",
                limit: limits.entry_bytes,
                observed: bytes,
            });
        }
    }
    *destination = Vec::with_capacity(values.len());
    for value in values {
        *pending = Some(value.clone());
        let Some(value) = pending.take() else {
            return Err(TokenizerError::MalformedSource(
                "the original string reply is absent",
            ));
        };
        destination.push(value);
    }
    Ok(())
}

fn required_int32(
    destination: &mut Vec<i32>,
    document: &GgufDocument,
    key: &'static str,
    allowance: u64,
) -> Result<(), TokenizerError> {
    let array = document.array(key).ok_or(TokenizerError::MissingKey(key))?;
    let MetadataArray::Int32(values) = array else {
        return Err(TokenizerError::WrongType(key));
    };
    admit_count("tokens", array.len(), allowance)?;
    *destination = values.clone();
    Ok(())
}

fn optional_float32(
    destination: &mut Vec<f32>,
    document: &GgufDocument,
    key: &'static str,
    allowance: u64,
) -> Result<(), TokenizerError> {
    let Some(array) = document.array(key) else {
        return Ok(());
    };
    let MetadataArray::Float32(values) = array else {
        return Err(TokenizerError::WrongType(key));
    };
    admit_count("tokens", array.len(), allowance)?;
    *destination = values.clone();
    Ok(())
}

/// What the file says about an added token, where saying nothing is its own answer.
fn declared_bool(
    document: &GgufDocument,
    key: &'static str,
) -> Result<Option<bool>, TokenizerError> {
    match document.metadata(key) {
        None => Ok(None),
        Some(MetadataValue::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(TokenizerError::WrongType(key)),
    }
}

fn admit_count(what: &'static str, observed: u64, limit: u64) -> Result<(), TokenizerError> {
    if observed > limit {
        return Err(TokenizerError::LimitExceeded {
            what,
            limit,
            observed,
        });
    }
    Ok(())
}
