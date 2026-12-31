// =============================================================================
// File: release_tiktoken.rs
// Description: The release door's tiktoken road: a release that ships `tiktoken.model` (a rank file) and no `tokenizer.json` has its tokenizer read from the ranks, the special tokens of `tokenizer_config.json` and the vocabulary size of `config.json`, under the byte-level keys the tokenizer crate reads.
// Example: let sources = tiktoken_tokenizer(directory, 248_320, &mut metadata)?;
// =============================================================================

//! **What is read** (the bar release `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, its remote code `tokenization_qwen4.py`
//! read on 2026-12-10): the release's tokenizer is tiktoken over `tiktoken.model`, a line a token (its bytes in
//! base64, a space, its rank), the ranks `0..n` in order; the ids `n..vocab_size` are its special tokens, each named
//! by `tokenizer_config.json`'s `added_tokens_decoder` or `<|reserved_token_<id>|>`, every one of them special to
//! tiktoken (parsed only where the encoder allows specials); the split is `tokenizer_config.json`'s
//! `pretokenize_regex`.
//!
//! **What is written**, the keys the tokenizer crate reads for a byte-level vocabulary: `tokenizer.ggml.model`
//! `gpt2`; `tokenizer.ggml.pre` `qwen4`, the name of the one expression this road admits (Qwen 3.5's, which a
//! `pretokenize_regex` must spell byte for byte, else the release is refused by name) joined by tiktoken's rule (a
//! word the ranks hold whole is that token, else the pair whose join is the lowest rank, `tenta_tokenizer`'s
//! `MergeRule::Joined`); each rank's bytes in the byte-level alphabet as its token, kind normal, each special
//! token's spelling as its token, kind control; the merges as `transformers`' `TikTokenConverter` derives them
//! (every split of a token into two tokens, ordered by the token's rank, then the left's, then the right's), which
//! the join rule does not read and a list reader may; the end and padding ids by `tokenizer_config.json`'s
//! `eos_token` and `pad_token`, no beginning token. A release whose `tokenizer_class` is `Qwen4Tokenizer` renders its
//! chats by its own Python encoder (`Qwen4ChatEncoder`, no Jinja), so the door names that format
//! (`tokenizer.chat_format` `qwen4-chat`) and writes no template.

use std::collections::HashMap;
use std::path::Path;

use crate::gguf::{MetadataArray, ValueType};
use crate::json::{JsonValue, member};

use super::{
    Metadata, ReleaseError, TOKEN_CONTROL, TOKEN_NORMAL, json_of, object, read_file, refused,
    text_of,
};

/// The rank file's name.
pub(super) const RANK_FILE: &str = "tiktoken.model";

/// The one split expression this road admits, as `tokenizer_config.json`'s `pretokenize_regex` spells it: Qwen
/// 3.5's (`tenta_tokenizer`'s `qwen35` pre-tokenizer), which `tokenization_qwen4.py`'s `pat_str` spells too.
const QWEN35_SPLIT: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// The tokenizer classes whose chats are rendered by a format of `tenta-templates`, and the format's name.
const CHAT_FORMATS: [(&str, &str); 1] = [("Qwen4Tokenizer", "qwen4-chat")];

/// **Reads the release's tiktoken tokenizer into `metadata`**, answering the files it read (the content identity's
/// sources).
///
/// # Errors
///
/// A rank file that is not base64 tokens ranked `0..n` in order, a token spelled twice, a vocabulary size below the
/// ranks, a special token outside `n..vocab_size` or spelled as a rank, a split expression other than Qwen 3.5's, or an
/// end or padding spelling that is no special token: each refused by name.
pub(super) fn tiktoken_tokenizer(
    directory: &Path,
    vocabulary_size: u64,
    metadata: &mut Metadata,
) -> Result<Vec<(&'static str, Vec<u8>)>, ReleaseError> {
    let ranks_bytes = read_file(directory, RANK_FILE)?;
    let config_bytes = read_file(directory, "tokenizer_config.json")?;
    let ranks = ranks_of(&ranks_bytes)?;
    let configuration = json_of(&config_bytes, "tokenizer_config.json")?;
    let configuration = object(&configuration, "tokenizer_config.json")?;
    let split = text_of(configuration, "pretokenize_regex").ok_or_else(|| {
        refused("tokenizer_config.json declares no `pretokenize_regex` beside tiktoken.model")
    })?;
    if split != QWEN35_SPLIT {
        return Err(refused(format!(
            "tokenizer_config.json's `pretokenize_regex` {split:?} is not the one split this road reads"
        )));
    }

    let first_special = ranks.len() as u64;
    let total = usize::try_from(vocabulary_size)
        .ok()
        .filter(|total| *total as u64 >= first_special)
        .ok_or_else(|| {
            refused(format!(
                "config.json's `vocab_size` {vocabulary_size} is below tiktoken.model's {first_special} ranks"
            ))
        })?;
    let mut specials: Vec<Option<String>> = vec![None; total - ranks.len()];
    if let Some(declared) = member(configuration, "added_tokens_decoder") {
        let declared = object(declared, "tokenizer_config.json's `added_tokens_decoder`")?;
        for (id, token) in declared {
            let content = object(token, "an added token")
                .ok()
                .and_then(|token| text_of(token, "content"))
                .ok_or_else(|| refused(format!("added token {id} has no `content`")))?;
            let slot = id
                .parse::<u64>()
                .ok()
                .and_then(|id| id.checked_sub(first_special))
                .and_then(|index| usize::try_from(index).ok())
                .and_then(|index| specials.get_mut(index))
                .ok_or_else(|| {
                    refused(format!(
                        "added token {id} ({content:?}) is no id past the ranks and below `vocab_size`"
                    ))
                })?;
            *slot = Some(content.to_owned());
        }
    }
    let specials: Vec<String> = specials
        .into_iter()
        .enumerate()
        .map(|(index, name)| {
            name.unwrap_or_else(|| format!("<|reserved_token_{}|>", first_special + index as u64))
        })
        .collect();

    let merges = merges_of(&ranks)
        .map_err(|rank| refused(format!("tiktoken.model spells rank {rank}'s bytes twice")))?;
    let mut tokens: Vec<Box<[u8]>> = ranks
        .iter()
        .map(|token| alphabet_spelling(token).into_boxed_slice())
        .collect();
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for special in &specials {
        if !seen.insert(special.as_str()) {
            return Err(refused(format!(
                "tokenizer_config.json names {special:?} twice"
            )));
        }
    }
    tokens.extend(
        specials
            .iter()
            .map(|special| special.as_bytes().to_vec().into_boxed_slice()),
    );
    let types: Vec<i32> = (0..total)
        .map(|id| {
            if id < ranks.len() {
                TOKEN_NORMAL
            } else {
                TOKEN_CONTROL
            }
        })
        .collect();

    let id_of = |key: &str| -> Result<Option<u32>, ReleaseError> {
        let Some(spelling) = text_of(configuration, key) else {
            return Ok(None);
        };
        let index = specials
            .iter()
            .position(|special| special == spelling)
            .ok_or_else(|| {
                refused(format!(
                    "tokenizer_config.json's `{key}` {spelling:?} is no special token of the release"
                ))
            })?;
        u32::try_from(ranks.len() + index)
            .map(Some)
            .map_err(|_| refused("a token id past 32 bits"))
    };
    let eos = id_of("eos_token")?
        .ok_or_else(|| refused("tokenizer_config.json declares no `eos_token`"))?;
    let padding = id_of("pad_token")?;
    if member(configuration, "bos_token").is_some_and(|bos| !matches!(bos, JsonValue::Null)) {
        return Err(refused(
            "tokenizer_config.json declares a `bos_token`, which tiktoken.model's encoder never adds",
        ));
    }
    let chat_format = text_of(configuration, "tokenizer_class").and_then(|class| {
        CHAT_FORMATS
            .iter()
            .find(|(name, _)| *name == class)
            .map(|(_, format)| *format)
    });

    metadata.text("tokenizer.ggml.model", "gpt2");
    metadata.text("tokenizer.ggml.pre", "qwen4");
    metadata.array(
        "tokenizer.ggml.tokens",
        ValueType::String,
        MetadataArray::String(tokens),
    );
    metadata.array(
        "tokenizer.ggml.token_type",
        ValueType::Int32,
        MetadataArray::Int32(types),
    );
    metadata.array(
        "tokenizer.ggml.merges",
        ValueType::String,
        MetadataArray::String(merges),
    );
    metadata.unsigned("tokenizer.ggml.eos_token_id", eos);
    if let Some(padding) = padding {
        metadata.unsigned("tokenizer.ggml.padding_token_id", padding);
    }
    metadata.flag("tokenizer.ggml.add_bos_token", false);
    if let Some(format) = chat_format {
        metadata.text("tokenizer.chat_format", format);
    }
    Ok(vec![
        (RANK_FILE, ranks_bytes),
        ("tokenizer_config.json", config_bytes),
    ])
}

/// **Every split of a token into two tokens**, `TikTokenConverter`'s merges in its order: the token's rank, the left's, the
/// right's. Refused with the rank of a token whose bytes an earlier one spells.
pub(super) fn merges_of(ranks: &[Vec<u8>]) -> Result<Vec<Box<[u8]>>, usize> {
    let mut by_bytes: HashMap<&[u8], u32> = HashMap::with_capacity(ranks.len());
    for (rank, token) in ranks.iter().enumerate() {
        if by_bytes.insert(token.as_slice(), rank as u32).is_some() {
            return Err(rank);
        }
    }
    let mut merges = Vec::new();
    for token in ranks {
        let mut splits: Vec<(u32, u32, usize)> = (1..token.len())
            .filter_map(|at| {
                let left = *by_bytes.get(&token[..at])?;
                let right = *by_bytes.get(&token[at..])?;
                Some((left, right, at))
            })
            .collect();
        splits.sort_unstable();
        merges.extend(splits.into_iter().map(|(_, _, at)| {
            let mut rule = alphabet_spelling(&token[..at]);
            rule.push(b' ');
            rule.extend_from_slice(&alphabet_spelling(&token[at..]));
            rule.into_boxed_slice()
        }));
    }
    Ok(merges)
}

/// The rank file's tokens by rank: a line `<base64> <rank>`, the ranks `0..n` in order.
fn ranks_of(bytes: &[u8]) -> Result<Vec<Vec<u8>>, ReleaseError> {
    let text = std::str::from_utf8(bytes).map_err(|_| refused("tiktoken.model is not text"))?;
    let mut ranks = Vec::new();
    for (line, entry) in text.lines().enumerate() {
        if entry.is_empty() {
            continue;
        }
        let (token, rank) = entry.split_once(' ').ok_or_else(|| {
            refused(format!(
                "tiktoken.model's line {} is no token and rank",
                line + 1
            ))
        })?;
        if rank.parse::<usize>().ok() != Some(ranks.len()) {
            return Err(refused(format!(
                "tiktoken.model's line {} ranks its token {rank:?}, not {}",
                line + 1,
                ranks.len()
            )));
        }
        let token = base64(token)
            .ok_or_else(|| refused(format!("tiktoken.model's line {} is not base64", line + 1)))?;
        if token.is_empty() {
            return Err(refused(format!(
                "tiktoken.model's line {} spells no byte",
                line + 1
            )));
        }
        ranks.push(token);
    }
    if ranks.is_empty() {
        return Err(refused("tiktoken.model holds no rank"));
    }
    Ok(ranks)
}

/// Standard base64 with its padding, refusing anything else.
pub(super) fn base64(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let value = |byte: u8| -> Option<u32> {
        Some(match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let quads = bytes.len() / 4;
    for (index, quad) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let padding = quad.iter().rev().take_while(|byte| **byte == b'=').count();
        if padding > 2 || (padding > 0 && index + 1 != quads) {
            return None;
        }
        let mut word = 0_u32;
        for byte in &quad[..4 - padding] {
            word = (word << 6) | value(*byte)?;
        }
        word <<= 6 * padding as u32;
        let decoded = [(word >> 16) as u8, (word >> 8) as u8, word as u8];
        out.extend_from_slice(&decoded[..3 - padding]);
    }
    Some(out)
}

/// A token's bytes spelled in the byte-level alphabet (GPT-2's `bytes_to_unicode`, as `tenta_tokenizer` reads it):
/// a printable ASCII or Latin-1 byte stands for itself, the 68 others are lifted to U+0100 and up in byte order.
pub(super) fn alphabet_spelling(token: &[u8]) -> Vec<u8> {
    let mut spelled = String::with_capacity(token.len() * 2);
    for byte in token {
        let direct = matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        let value = if direct {
            u32::from(*byte)
        } else {
            256 + match byte {
                0x00..=0x20 => u32::from(*byte),
                0x7F..=0xA0 => 33 + u32::from(*byte - 0x7F),
                _ => 67,
            }
        };
        spelled.push(char::from_u32(value).unwrap_or(char::REPLACEMENT_CHARACTER));
    }
    spelled.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::{alphabet_spelling, base64, ranks_of};

    /// **The rank file reads as tiktoken writes it**: base64 with padding, ranks in order; a rank out of order, a line
    /// that is not base64 and an empty token are refused.
    #[test]
    fn the_rank_file_reads_as_tiktoken_writes_it() {
        assert_eq!(base64("IQ=="), Some(b"!".to_vec()));
        assert_eq!(base64("aGk="), Some(b"hi".to_vec()));
        assert_eq!(base64("aGlq"), Some(b"hij".to_vec()));
        assert_eq!(base64("aG=k"), None);
        assert_eq!(base64("aGk"), None);
        assert_eq!(base64("a*k="), None);
        let ranks = ranks_of(b"IQ== 0\naGk= 1\n").expect("two ranks");
        assert_eq!(ranks, vec![b"!".to_vec(), b"hi".to_vec()]);
        assert!(ranks_of(b"IQ== 1\n").is_err());
        assert!(ranks_of(b"IQ== 0\nIQ 1\n").is_err());
        assert!(ranks_of(b"").is_err());
    }

    /// **A token is spelled in the byte-level alphabet**: a space is `Ġ` (U+0120), a newline `Ċ` (U+010A), a byte
    /// `0xAD` U+0143, a printable byte itself.
    #[test]
    fn a_token_is_spelled_in_the_byte_level_alphabet() {
        assert_eq!(alphabet_spelling(b" a\n"), "\u{120}a\u{10A}".as_bytes());
        assert_eq!(
            alphabet_spelling(&[0xAD, 0xFF, 0x7F]),
            "\u{143}\u{FF}\u{121}".as_bytes()
        );
    }
}
