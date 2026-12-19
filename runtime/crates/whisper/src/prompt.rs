// =============================================================================
// File: prompt.rs
// Description: The `prompt` text of a transcription request as Whisper's tokenizer encodes it: the reference's pre-split pattern over Unicode classes, then byte-pair merging by rank, where a token's rank is its id in the model's byte vocabulary; text spelling a special token is refused by name.
// Example: let tokens = WhisperPromptEncoder::new(&vocabulary, &layout)?.encode(" Kraków, 2024.")?;
// =============================================================================

//! **What this is.** openai/whisper's `transcribe` encodes `initial_prompt` as
//! `tokenizer.encode(" " + initial_prompt.strip())`, a tiktoken `Encoding` whose pattern is
//! `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+` and whose mergeable ranks
//! are the vocabulary's byte strings in token-id order (the GGML file's vocabulary is that list). This
//! module is that encoding: the pattern walked as guarded branches over `tenta-tokenizer`'s Unicode
//! classes (the workspace has no regex crate), then tiktoken's byte-pair rule on each piece: merge the
//! adjacent pair whose concatenation has the lowest rank, leftmost first, until none is in the
//! vocabulary. tiktoken refuses text containing a special token's spelling; so does this, by name.

use std::collections::HashMap;

use tenta_tokenizer::{UnicodeClass, class_of, is_pre_tokenizer_whitespace};

use crate::TokenLayout;

/// Why a prompt could not be encoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromptError {
    /// The text spells a special token (`<|endoftext|>`, a language, a timestamp, ...), which the
    /// reference refuses rather than encode as text.
    SpecialToken(String),
    /// A byte of the text has no token: the vocabulary is not a whole byte-level vocabulary.
    UnencodableByte(u8),
}

/// **The model's prompt encoder**: the byte vocabulary's ranks and the special spellings refused.
#[derive(Debug)]
pub struct WhisperPromptEncoder {
    ranks: HashMap<Vec<u8>, u32>,
    specials: Vec<String>,
}

impl WhisperPromptEncoder {
    /// The encoder of `vocabulary` (token-id order, raw bytes) under `layout`'s special tokens.
    #[must_use]
    pub fn new(vocabulary: &[Vec<u8>], layout: &TokenLayout) -> Self {
        let mut ranks = HashMap::with_capacity(vocabulary.len());
        for (id, entry) in vocabulary.iter().enumerate() {
            if let Ok(id) = u32::try_from(id) {
                // the first id of a repeated entry is its rank, as a rank table holds one
                ranks.entry(entry.clone()).or_insert(id);
            }
        }
        Self {
            ranks,
            specials: special_spellings(layout),
        }
    }

    /// **The tokens of `text`**, exactly as the reference's `encode(text)` answers them.
    ///
    /// # Errors
    ///
    /// [`PromptError`]: a special token's spelling in the text, or a byte the vocabulary lacks.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, PromptError> {
        if let Some(special) = self.specials.iter().find(|s| text.contains(s.as_str())) {
            return Err(PromptError::SpecialToken(special.clone()));
        }
        let mut out = Vec::new();
        for piece in pre_split(text) {
            self.merge(piece.as_bytes(), &mut out)?;
        }
        Ok(out)
    }

    /// **The prompt of a transcription request**: `" " + text.strip()`, as `transcribe` builds it.
    ///
    /// # Errors
    ///
    /// As [`Self::encode`].
    pub fn initial_prompt(&self, text: &str) -> Result<Vec<u32>, PromptError> {
        self.encode(&format!(
            " {}",
            text.trim_matches(is_python_strip_whitespace)
        ))
    }

    /// tiktoken's `byte_pair_encode` of one piece.
    fn merge(&self, piece: &[u8], out: &mut Vec<u32>) -> Result<(), PromptError> {
        if let Some(rank) = self.ranks.get(piece) {
            out.push(*rank);
            return Ok(());
        }
        // parts as byte ranges, merged until no adjacent pair is a token
        let mut parts: Vec<(usize, usize)> = (0..piece.len()).map(|i| (i, i + 1)).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for (index, pair) in parts.windows(2).enumerate() {
                if let [left, right] = pair
                    && let Some(bytes) = piece.get(left.0..right.1)
                    && let Some(rank) = self.ranks.get(bytes)
                    && best.is_none_or(|(lowest, _)| *rank < lowest)
                {
                    best = Some((*rank, index));
                }
            }
            let Some((_, index)) = best else { break };
            if let (Some(left), Some(right)) =
                (parts.get(index).copied(), parts.get(index + 1).copied())
            {
                if let Some(slot) = parts.get_mut(index) {
                    *slot = (left.0, right.1);
                }
                parts.remove(index + 1);
            }
        }
        for (start, end) in parts {
            let bytes = piece.get(start..end).unwrap_or_default();
            let rank = self
                .ranks
                .get(bytes)
                .copied()
                .ok_or(PromptError::UnencodableByte(
                    bytes.first().copied().unwrap_or(0),
                ))?;
            out.push(rank);
        }
        Ok(())
    }
}

/// Python's `str.strip()` with no argument: what `str.isspace()` holds, Unicode whitespace and the
/// four separators U+001C to U+001F.
#[must_use]
pub fn is_python_strip_whitespace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// The special tokens' spellings tiktoken refuses in text: the specials of every Whisper
/// vocabulary and `layout`'s languages and timestamps.
fn special_spellings(layout: &TokenLayout) -> Vec<String> {
    let mut out: Vec<String> = [
        "endoftext",
        "startoftranscript",
        "translate",
        "transcribe",
        "startoflm",
        "startofprev",
        "nospeech",
        "notimestamps",
    ]
    .iter()
    .map(|name| format!("<|{name}|>"))
    .collect();
    // every encoding carries the 99 languages' specials, an English-only one too; large-v3's adds `yue`
    let languages = crate::tokens::LANGUAGES
        .iter()
        .take(99.max(layout.languages));
    for code in languages {
        out.push(format!("<|{code}|>"));
    }
    for index in 0..=1500_u32 {
        out.push(format!("<|{}.{:02}|>", index / 50, (index % 50) * 2));
    }
    out
}

/// What a codepoint is to the pattern.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Letter,
    Number,
    Space,
    Other,
}

fn kind(c: char) -> Kind {
    if is_pre_tokenizer_whitespace(c) {
        Kind::Space
    } else {
        match class_of(c) {
            Some(class) if class.is_letter() => Kind::Letter,
            Some(UnicodeClass::Number) => Kind::Number,
            _ => Kind::Other,
        }
    }
}

/// **The reference's pre-split**, alternation by alternation, first match wins:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
#[must_use]
pub fn pre_split(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let at = |i: usize| chars.get(i).map(|(_, c)| *c);
    let offset = |i: usize| chars.get(i).map_or(text.len(), |(o, _)| *o);
    let mut pieces = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let start = i;
        // contractions, case-sensitive
        if at(i) == Some('\'') {
            let contraction = ["s", "t", "re", "ve", "m", "ll", "d"]
                .iter()
                .find_map(|suffix| {
                    let ok = suffix
                        .chars()
                        .enumerate()
                        .all(|(k, c)| at(i + 1 + k) == Some(c));
                    ok.then_some(1 + suffix.chars().count())
                });
            if let Some(length) = contraction {
                i += length;
                pieces.push(text.get(offset(start)..offset(i)).unwrap_or_default());
                continue;
            }
        }
        // ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`: an optional single space, then a run
        let lead = usize::from(at(i) == Some(' '));
        let run_kind = at(i + lead).map(kind);
        if let Some(run) = run_kind.filter(|k| *k != Kind::Space) {
            let mut j = i + lead;
            while at(j).map(kind) == Some(run) {
                j += 1;
            }
            i = j;
            pieces.push(text.get(offset(start)..offset(i)).unwrap_or_default());
            continue;
        }
        // `\s+(?!\S)` then `\s+`: whitespace, leaving the last one to a following non-space
        let mut j = i;
        while at(j).map(kind) == Some(Kind::Space) {
            j += 1;
        }
        if j > i {
            if at(j).is_some() && j - i > 1 {
                j -= 1;
            }
            i = j;
            pieces.push(text.get(offset(start)..offset(i)).unwrap_or_default());
            continue;
        }
        // unreachable in practice (every codepoint is one of the kinds); take it alone
        i += 1;
        pieces.push(text.get(offset(start)..offset(i)).unwrap_or_default());
    }
    pieces
}
