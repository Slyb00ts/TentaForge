// =============================================================================
// File: release_nemochonk_tekken.rs
// Description: NemoChonk Nano's tokenizer read from its original release's `tekken.json`, under the byte-level keys the tokenizer crate reads (ADR-0016 amendment of 2026-12-31).
// Example: tekken_tokenizer(&bytes, &mut metadata)?;
// =============================================================================

//! **What is read.** Version 15 of the file: 1,000 reserved tokens with the ids `0..1000`, and 261,144 byte strings whose
//! ids follow in the order of their ranks, the first 256 of them single bytes. Every reserved token is a control token,
//! whatever its `is_control` says: the producer's encoder never finds one in a text. The split must be the one of the
//! `tekken-num3` algorithm.
//!
//! **What is not.** `image` and `model_settings_builder` belong to a chat's encoder. The door names that format
//! ([`CHAT_FORMAT`]) and renders nothing. The file's identity covers them.

use crate::gguf::{MetadataArray, ValueType};
use crate::json::{JsonValue, member};

use crate::release::tiktoken::{alphabet_spelling, base64, merges_of};
use crate::release::{
    Metadata, ReleaseError, TOKEN_CONTROL, TOKEN_NORMAL, json_of, object, refused,
};

/// The chat format of the release, whose encoder is a program and no template.
pub(super) const CHAT_FORMAT: &str = "mistral-tekken-v15";

const FILE: &str = "tekken.json";
const RESERVED: usize = 1_000;
const VOCABULARY: usize = 262_144;

/// The split expression of `tekken-num3`: a run of digits is cut in threes from its end.
const SPLIT: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
    r"|\p{N}{1,2}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// The reserved tokens a text or its end needs, by their key and id.
const NAMED: [(&str, &str, u32); 4] = [
    ("bos", "<s>", 1),
    ("eos", "</s>", 2),
    ("unknown", "<unk>", 0),
    ("padding", "<pad>", 11),
];

/// **Reads `tekken.json` into `metadata`.**
///
/// # Errors
/// Another version, count, split or key; an id or rank out of order; a token that is empty, not base64 or spelled twice.
pub(super) fn tekken_tokenizer(bytes: &[u8], metadata: &mut Metadata) -> Result<(), ReleaseError> {
    let file = json_of(bytes, FILE)?;
    let [config, vocabulary, reserved, _, _] = members(
        &file,
        FILE,
        [
            "config",
            "vocab",
            "special_tokens",
            "image",
            "model_settings_builder",
        ],
    )?;
    let [split, count, default_count, reserved_count, version] = members(
        config,
        "tekken.json's `config`",
        [
            "pattern",
            "num_vocab_tokens",
            "default_vocab_size",
            "default_num_special_tokens",
            "version",
        ],
    )?;
    if version.as_text() != Some("v15") || split.as_text() != Some(SPLIT) {
        return Err(refused(
            "tekken.json is not version v15 with the tekken-num3 split",
        ));
    }
    for (value, expected) in [
        (count, VOCABULARY),
        (default_count, VOCABULARY),
        (reserved_count, RESERVED),
    ] {
        if value.as_unsigned().ok().flatten() != Some(expected as u64) {
            return Err(refused("tekken.json declares another vocabulary size"));
        }
    }
    let entries = |value: &'_ JsonValue, expected: usize| {
        let count = value.as_array().map(<[_]>::len);
        if count == Some(expected) {
            Ok(())
        } else {
            Err(refused(format!(
                "tekken.json lists {count:?} tokens, not {expected}"
            )))
        }
    };
    entries(vocabulary, VOCABULARY - RESERVED)?;
    entries(reserved, RESERVED)?;

    let mut tokens = Vec::with_capacity(VOCABULARY);
    let mut spelled = std::collections::HashSet::new();
    for (id, entry) in reserved.as_array().unwrap_or_default().iter().enumerate() {
        let what = format!("tekken.json's reserved token {id}");
        let [rank, spelling, control] = members(entry, &what, ["rank", "token_str", "is_control"])?;
        let spelling = spelling
            .as_text()
            .filter(|text| !text.is_empty() && spelled.insert(*text));
        let ordered = rank.as_unsigned().ok().flatten() == Some(id as u64);
        let (Some(spelling), true, JsonValue::Bool(_)) = (spelling, ordered, control) else {
            return Err(refused(format!(
                "{what} is out of order, unnamed or named twice"
            )));
        };
        tokens.push(spelling.as_bytes().to_vec().into_boxed_slice());
    }
    let mut ranks = Vec::with_capacity(VOCABULARY - RESERVED);
    for (at, entry) in vocabulary.as_array().unwrap_or_default().iter().enumerate() {
        let what = format!("tekken.json's rank {at}");
        let [rank, bytes, _] = members(entry, &what, ["rank", "token_bytes", "token_str"])?;
        let bytes = bytes
            .as_text()
            .and_then(base64)
            .filter(|bytes| !bytes.is_empty());
        let ordered = rank.as_unsigned().ok().flatten() == Some(at as u64);
        let (Some(bytes), true) = (bytes, ordered) else {
            return Err(refused(format!("{what} is out of order or not base64")));
        };
        if at < 256 && bytes.len() != 1 {
            return Err(refused(format!("{what} is not a single byte")));
        }
        ranks.push(bytes);
    }
    let merges = merges_of(&ranks)
        .map_err(|rank| refused(format!("tekken.json spells rank {rank}'s bytes twice")))?;
    for (_, spelling, id) in NAMED {
        if tokens
            .get(id as usize)
            .is_none_or(|token| **token != *spelling.as_bytes())
        {
            return Err(refused(format!(
                "tekken.json's token {id} is not {spelling}"
            )));
        }
    }
    tokens.extend(
        ranks
            .iter()
            .map(|token| alphabet_spelling(token).into_boxed_slice()),
    );

    let mut types = vec![TOKEN_CONTROL; RESERVED];
    types.resize(VOCABULARY, TOKEN_NORMAL);
    metadata.text("tokenizer.ggml.model", "gpt2");
    metadata.text("tokenizer.ggml.pre", "tekken-num3");
    let tokens = MetadataArray::String(tokens);
    metadata.array("tokenizer.ggml.tokens", ValueType::String, tokens);
    let types = MetadataArray::Int32(types);
    metadata.array("tokenizer.ggml.token_type", ValueType::Int32, types);
    let merges = MetadataArray::String(merges);
    metadata.array("tokenizer.ggml.merges", ValueType::String, merges);
    for (key, _, id) in NAMED {
        metadata.unsigned(&format!("tokenizer.ggml.{key}_token_id"), id);
    }
    metadata.flag("tokenizer.ggml.add_bos_token", true);
    metadata.flag("tokenizer.ggml.add_eos_token", false);
    metadata.text("tokenizer.chat_format", CHAT_FORMAT);
    Ok(())
}

/// The values of an object's members under `keys`, which are all it may hold.
fn members<'a, const N: usize>(
    value: &'a JsonValue,
    what: &str,
    keys: [&str; N],
) -> Result<[&'a JsonValue; N], ReleaseError> {
    let held = object(value, what)?;
    if let Some((unknown, _)) = held.iter().find(|(key, _)| !keys.contains(&key.as_str())) {
        return Err(refused(format!("{what} holds an unknown key {unknown:?}")));
    }
    let mut found = [value; N];
    for (slot, key) in found.iter_mut().zip(keys) {
        *slot = member(held, key).ok_or_else(|| refused(format!("{what} holds no {key:?}")))?;
    }
    Ok(found)
}
