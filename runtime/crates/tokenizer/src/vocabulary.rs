// =============================================================================
// File: vocabulary.rs
// Description: The model's own token list, kinds, scores and merge ranks, checked on the way in.
// Example: vocabulary.token_bytes(263)
// =============================================================================

//! What a tokenizer knows about a model: which id spells which bytes, which ids are not text at
//! all, how good each piece is (SentencePiece) or how early each pair merges (byte-pair), and
//! which id catches a byte no piece covers.
//!
//! Everything here comes out of the model file. Nothing is inferred from a name, and no missing
//! piece is filled in with a plausible one: a vocabulary that cannot answer refuses.

use crate::contract::{TokenizerContract, TokenizerKind};
use crate::error::TokenizerError;
use crate::source::RawVocabulary;
use std::collections::HashMap;

/// What kind of thing a token id is, as the model's `token_type` array declares it.
///
/// The GGUF enumeration is closed and this mirrors it exactly. A value outside it is a refusal
/// rather than a sixth kind, because a token this crate cannot classify is a token it cannot
/// decide whether to render, split on, or merge across.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    /// Ordinary text.
    Normal,
    /// The unknown-token placeholder.
    Unknown,
    /// A marker the model emits but which spells no text of its own.
    Control,
    /// A piece the model's own tooling added, always split out of input text.
    UserDefined,
    /// A slot the vocabulary reserves and never uses.
    Unused,
    /// A single raw byte, spelled `<0xNN>`.
    Byte,
}

impl TokenKind {
    fn from_gguf(value: i32) -> Result<Self, TokenizerError> {
        match value {
            1 => Ok(Self::Normal),
            2 => Ok(Self::Unknown),
            3 => Ok(Self::Control),
            4 => Ok(Self::UserDefined),
            5 => Ok(Self::Unused),
            6 => Ok(Self::Byte),
            other => Err(TokenizerError::UnknownTokenKind(other)),
        }
    }

    /// Whether this kind is pulled out of raw text before the encoder ever sees it.
    ///
    /// `UserDefined` is split out whatever the caller asks, and `Control`/`Unknown` only when the
    /// caller asks for special tokens to be parsed. That split is the model's, not a convenience.
    const fn is_split_from_text(self) -> bool {
        matches!(self, Self::Control | Self::Unknown | Self::UserDefined)
    }

    /// Whether parsing this kind out of text is gated on the caller asking for it.
    const fn needs_parse_special(self) -> bool {
        matches!(self, Self::Control | Self::Unknown)
    }
}

/// A model's vocabulary: the pieces, their kinds, and whatever the algorithm ranks them by.
#[derive(Clone, Debug)]
pub struct Vocabulary {
    tokens: Vec<Box<[u8]>>,
    kinds: Vec<TokenKind>,
    scores: Vec<f32>,
    by_text: HashMap<Box<[u8]>, u32>,
    merge_ranks: HashMap<Box<[u8]>, u32>,
    byte_fallback: Box<[Option<u32>; 256]>,
    specials_longest_first: Vec<u32>,
    bos: Option<u32>,
    eos: u32,
}

pub(crate) struct VocabularyConstruction {
    pub(crate) entered: bool,
    pub(crate) returned: bool,
    pub(crate) raw: Option<RawVocabulary>,
    pub(crate) kinds: Vec<TokenKind>,
    pub(crate) by_text: Option<HashMap<Box<[u8]>, u32>>,
    pub(crate) merge_ranks: Option<HashMap<Box<[u8]>, u32>>,
    pub(crate) byte_fallback: Option<Box<[Option<u32>; 256]>>,
    pub(crate) specials_longest_first: Vec<u32>,
    pub(crate) pending_key: Option<Box<[u8]>>,
    pub(crate) spelling_reply: Option<String>,
    pub(crate) completed: Option<Vocabulary>,
    pub(crate) refusal: Option<TokenizerError>,
}

impl VocabularyConstruction {
    pub(crate) const fn prepare() -> Self {
        Self {
            entered: false,
            returned: false,
            raw: None,
            kinds: Vec::new(),
            by_text: None,
            merge_ranks: None,
            byte_fallback: None,
            specials_longest_first: Vec::new(),
            pending_key: None,
            spelling_reply: None,
            completed: None,
            refusal: None,
        }
    }
}

impl Vocabulary {
    pub(crate) fn build(
        original: &mut VocabularyConstruction,
        contract: &TokenizerContract,
    ) -> bool {
        if original.entered || original.refusal.is_some() {
            return false;
        }
        original.entered = true;
        let reply = (|| -> Result<Self, TokenizerError> {
            let raw = original
                .raw
                .as_ref()
                .ok_or(TokenizerError::MalformedSource(
                    "the original vocabulary input is absent",
                ))?;
            if raw.tokens.len() as u64 != contract.vocabulary_size
                || raw.token_types.len() as u64 != contract.token_type_count
            {
                return Err(TokenizerError::InvalidCardinality("vocabulary"));
            }
            match contract.score_count {
                Some(count) if raw.scores.len() as u64 == count => {}
                None if raw.scores.is_empty() => {}
                _ => return Err(TokenizerError::InvalidCardinality("scores")),
            }
            match contract.merge_count {
                Some(count) if raw.merges.len() as u64 == count => {}
                None if raw.merges.is_empty() => {}
                _ => return Err(TokenizerError::InvalidCardinality("merges")),
            }
            // A NaN score is not a low score: it makes the merge order it takes part in depend on the
            // comparison order, so the same text would tokenize two ways on two runs.
            if raw.scores.iter().any(|score| score.is_nan()) {
                return Err(TokenizerError::InvalidCardinality("scores"));
            }

            original.kinds = Vec::with_capacity(raw.token_types.len());
            for declared in &raw.token_types {
                original.kinds.push(TokenKind::from_gguf(*declared)?);
            }

            original.by_text = Some(HashMap::with_capacity(raw.tokens.len()));
            let by_text = original
                .by_text
                .as_mut()
                .ok_or(TokenizerError::MalformedSource(
                    "the original token map reply is absent",
                ))?;
            for (index, token) in raw.tokens.iter().enumerate() {
                let id = u32::try_from(index)
                    .map_err(|_| TokenizerError::MalformedSource("token id does not fit"))?;
                if token.is_empty() {
                    return Err(TokenizerError::EmptyToken(id));
                }
                original.pending_key = Some(token.clone());
                if let Some(first) = by_text.get(token.as_ref()) {
                    return Err(TokenizerError::DuplicateToken {
                        text: String::from_utf8_lossy(token).into_owned(),
                        first: *first,
                        second: id,
                    });
                }
                let key = original
                    .pending_key
                    .take()
                    .ok_or(TokenizerError::MalformedSource(
                        "the original token key reply is absent",
                    ))?;
                by_text.insert(key, id);
            }

            original.merge_ranks = Some(HashMap::with_capacity(raw.merges.len()));
            let merge_ranks =
                original
                    .merge_ranks
                    .as_mut()
                    .ok_or(TokenizerError::MalformedSource(
                        "the original merge map reply is absent",
                    ))?;
            for (index, merge) in raw.merges.iter().enumerate() {
                let rank = u32::try_from(index)
                    .map_err(|_| TokenizerError::MalformedSource("merge rank does not fit"))?;
                let Some(separator) = merge.iter().skip(1).position(|byte| *byte == b' ') else {
                    return Err(TokenizerError::MalformedMerge(index as u64));
                };
                let separator = separator + 1;
                let left = &merge[..separator];
                let right = &merge[separator + 1..];
                if left.is_empty() || right.is_empty() || right.contains(&b' ') {
                    return Err(TokenizerError::MalformedMerge(index as u64));
                }
                // The earliest rule wins, as the file's order intends: a later duplicate would move
                // the merge later and change the split.
                original.pending_key = Some(merge.clone());
                let key = original
                    .pending_key
                    .take()
                    .ok_or(TokenizerError::MalformedSource(
                        "the original merge key reply is absent",
                    ))?;
                merge_ranks.entry(key).or_insert(rank);
            }

            original.byte_fallback = Some(Box::new([None; 256]));
            let byte_fallback =
                original
                    .byte_fallback
                    .as_mut()
                    .ok_or(TokenizerError::MalformedSource(
                        "the original byte fallback reply is absent",
                    ))?;
            match contract.kind {
                TokenizerKind::SentencePiece => {
                    for byte in 0u16..256 {
                        original.spelling_reply = Some(format!("<0x{:02X}>", byte));
                        let spelling = original.spelling_reply.as_ref().ok_or(
                            TokenizerError::MalformedSource(
                                "the original byte spelling reply is absent",
                            ),
                        )?;
                        if let Some(id) = by_text.get(spelling.as_bytes()) {
                            byte_fallback[byte as usize] = Some(*id);
                        }
                    }
                }
                TokenizerKind::BytePairEncoding => {
                    for byte in 0u16..256 {
                        let spelling = crate::bpe::byte_to_alphabet(byte as u8);
                        let mut encoded = [0u8; 4];
                        let encoded = spelling.encode_utf8(&mut encoded);
                        if let Some(id) = by_text.get(encoded.as_bytes()) {
                            byte_fallback[byte as usize] = Some(*id);
                        }
                    }
                }
            }

            original.specials_longest_first = Vec::with_capacity(original.kinds.len());
            for (index, kind) in original.kinds.iter().enumerate() {
                if kind.is_split_from_text() {
                    original.specials_longest_first.push(index as u32);
                }
            }
            // Longest first, so `<|im_start|>` wins over any shorter marker inside it; ties by id so
            // the order is the file's and not the allocator's.
            original.specials_longest_first.sort_by(|left, right| {
                raw.tokens[*right as usize]
                    .len()
                    .cmp(&raw.tokens[*left as usize].len())
                    .then(left.cmp(right))
            });

            let parts = (
                original.by_text.take(),
                original.merge_ranks.take(),
                original.byte_fallback.take(),
            );
            let (by_text, merge_ranks, byte_fallback) = match parts {
                (Some(by_text), Some(merge_ranks), Some(byte_fallback)) => {
                    (by_text, merge_ranks, byte_fallback)
                }
                (by_text, merge_ranks, byte_fallback) => {
                    original.by_text = by_text;
                    original.merge_ranks = merge_ranks;
                    original.byte_fallback = byte_fallback;
                    return Err(TokenizerError::MalformedSource(
                        "original vocabulary backing is absent",
                    ));
                }
            };
            let Some(raw) = original.raw.as_mut() else {
                original.by_text = Some(by_text);
                original.merge_ranks = Some(merge_ranks);
                original.byte_fallback = Some(byte_fallback);
                return Err(TokenizerError::MalformedSource(
                    "the original vocabulary input moved before completion",
                ));
            };
            Ok(Self {
                tokens: std::mem::take(&mut raw.tokens),
                kinds: std::mem::take(&mut original.kinds),
                scores: std::mem::take(&mut raw.scores),
                by_text,
                merge_ranks,
                byte_fallback,
                specials_longest_first: std::mem::take(&mut original.specials_longest_first),
                bos: contract.special_tokens.bos,
                eos: contract.special_tokens.eos,
            })
        })();
        match reply {
            Ok(vocabulary) => original.completed = Some(vocabulary),
            Err(cause) => original.refusal = Some(cause),
        }
        original.returned = true;
        original.refusal.is_none()
    }

    /// How many tokens the vocabulary holds.
    #[must_use]
    pub fn token_count(&self) -> u32 {
        // The count fits: `build` refuses a vocabulary whose last index does not fit a `u32`.
        self.tokens.len() as u32
    }

    /// The raw bytes of one token's piece, exactly as the file spells it.
    ///
    /// This is the file's spelling, not the text the token stands for: a SentencePiece byte token
    /// reads back as the five characters `<0x0A>`, and a byte-level piece reads back in its own
    /// alphabet. `crate::decode` is what turns a piece into the bytes a reader sees.
    pub fn token_spelling(&self, token: u32) -> Result<&[u8], TokenizerError> {
        self.tokens.get(token as usize).map(|piece| &**piece).ok_or(
            TokenizerError::TokenOutsideVocabulary {
                token,
                vocabulary: self.token_count(),
            },
        )
    }

    /// What kind of thing a token id is.
    pub fn kind(&self, token: u32) -> Result<TokenKind, TokenizerError> {
        self.kinds
            .get(token as usize)
            .copied()
            .ok_or(TokenizerError::TokenOutsideVocabulary {
                token,
                vocabulary: self.token_count(),
            })
    }

    /// The id spelling exactly these bytes, if the vocabulary holds one.
    #[must_use]
    pub fn token_for(&self, spelling: &[u8]) -> Option<u32> {
        self.by_text.get(spelling).copied()
    }

    /// The SentencePiece score of a token, or `None` when the model declares no scores.
    #[must_use]
    pub fn score(&self, token: u32) -> Option<f32> {
        self.scores.get(token as usize).copied()
    }

    /// The merge rank of a `left`/`right` pair, or `None` when the model merges no such pair.
    #[must_use]
    pub fn merge_rank(&self, left: &[u8], right: &[u8]) -> Option<u32> {
        let mut key = Vec::with_capacity(left.len() + right.len() + 1);
        key.extend_from_slice(left);
        key.push(b' ');
        key.extend_from_slice(right);
        self.merge_ranks.get(key.as_slice()).copied()
    }

    /// The token that catches one raw byte, or `None` when the model declares no fallback for it.
    #[must_use]
    pub fn byte_fallback(&self, byte: u8) -> Option<u32> {
        self.byte_fallback[byte as usize]
    }

    /// The ids that are split out of raw text before encoding, longest spelling first.
    pub(crate) fn specials_longest_first(&self) -> &[u32] {
        &self.specials_longest_first
    }

    pub(crate) fn is_parse_special_gated(&self, token: u32) -> bool {
        self.kinds
            .get(token as usize)
            .is_some_and(|kind| kind.needs_parse_special())
    }

    /// The id the model declares as beginning-of-sequence, if it declares one.
    #[must_use]
    pub const fn beginning_of_sequence(&self) -> Option<u32> {
        self.bos
    }

    /// The id the model declares as end-of-sequence.
    #[must_use]
    pub const fn end_of_sequence(&self) -> u32 {
        self.eos
    }
}
