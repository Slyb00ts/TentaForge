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
use crate::fx_hash::FxBuildHasher;
use crate::source::RawVocabulary;
use std::collections::HashMap;
use std::ops::Range;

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

/// A merge rule as the rank merge reads it: how early it merges, and the spelling it makes.
///
/// Spellings are numbered: a token's spelling by its token id, and a spelling a merge rule names
/// that no token spells by an id from [`Vocabulary::token_count`] up, so the rank merge compares
/// and looks up integers and never text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Merge {
    pub(crate) rank: u32,
    pub(crate) merged: u32,
}

/// A model's vocabulary: the pieces, their kinds, and whatever the algorithm ranks them by.
#[derive(Clone, Debug)]
pub struct Vocabulary {
    tokens: Vec<Box<[u8]>>,
    kinds: Vec<TokenKind>,
    scores: Vec<f32>,
    by_text: HashMap<Box<[u8]>, u32, FxBuildHasher>,
    /// The merge rules by the pair of spellings they join, `left << 32 | right`; the earliest rule
    /// of a pair.
    merges: HashMap<u64, Merge, FxBuildHasher>,
    /// The spelling of every one-character piece, a token's or a merge rule's.
    char_spellings: HashMap<char, u32, FxBuildHasher>,
    byte_fallback: Box<[Option<u32>; 256]>,
    specials_longest_first: Vec<u32>,
    /// Those of [`Self::specials_longest_first`] one pass over a text looks for ([`WALKED_BYTES`]).
    specials_walked: SpellingIndex,
    /// The same without the ones a caller has to ask for ([`TokenKind::needs_parse_special`]).
    unasked_walked: SpellingIndex,
    bos: Option<u32>,
    eos: u32,
}

pub(crate) struct VocabularyConstruction {
    pub(crate) entered: bool,
    pub(crate) returned: bool,
    pub(crate) raw: Option<RawVocabulary>,
    pub(crate) kinds: Vec<TokenKind>,
    pub(crate) by_text: Option<HashMap<Box<[u8]>, u32, FxBuildHasher>>,
    pub(crate) merges: Option<HashMap<u64, Merge, FxBuildHasher>>,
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
            merges: None,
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

            original.by_text = Some(HashMap::with_capacity_and_hasher(
                raw.tokens.len(),
                FxBuildHasher,
            ));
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

            original.merges = Some(HashMap::with_capacity_and_hasher(
                raw.merges.len(),
                FxBuildHasher,
            ));
            let merges = original
                .merges
                .as_mut()
                .ok_or(TokenizerError::MalformedSource(
                    "the original merge map reply is absent",
                ))?;
            let mut rule_spellings = RuleSpellings::past(by_text.len())?;
            let mut joined = Vec::new();
            for (index, merge) in raw.merges.iter().enumerate() {
                let rank = u32::try_from(index)
                    .map_err(|_| TokenizerError::MalformedSource("merge rank does not fit"))?;
                let Some((left, right)) = split_rule(merge) else {
                    return Err(TokenizerError::MalformedMerge(index as u64));
                };
                joined.clear();
                joined.extend_from_slice(left);
                joined.extend_from_slice(right);
                let merged = rule_spellings.of(by_text, &joined)?;
                let pair = pair_key(
                    rule_spellings.of(by_text, left)?,
                    rule_spellings.of(by_text, right)?,
                );
                // The earliest rule wins, as the file's order intends: a later duplicate would move
                // the merge later and change the split. A pair of spellings is one rule's text.
                merges.entry(pair).or_insert(Merge { rank, merged });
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

            let char_spellings = char_spellings(by_text, &rule_spellings);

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

            let specials_walked =
                SpellingIndex::of(&raw.tokens, &original.specials_longest_first, |_| true);
            let unasked_walked =
                SpellingIndex::of(&raw.tokens, &original.specials_longest_first, |special| {
                    !original.kinds[special as usize].needs_parse_special()
                });

            let parts = (
                original.by_text.take(),
                original.merges.take(),
                original.byte_fallback.take(),
            );
            let (by_text, merges, byte_fallback) = match parts {
                (Some(by_text), Some(merges), Some(byte_fallback)) => {
                    (by_text, merges, byte_fallback)
                }
                (by_text, merges, byte_fallback) => {
                    original.by_text = by_text;
                    original.merges = merges;
                    original.byte_fallback = byte_fallback;
                    return Err(TokenizerError::MalformedSource(
                        "original vocabulary backing is absent",
                    ));
                }
            };
            let Some(raw) = original.raw.as_mut() else {
                original.by_text = Some(by_text);
                original.merges = Some(merges);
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
                merges,
                char_spellings,
                byte_fallback,
                specials_longest_first: std::mem::take(&mut original.specials_longest_first),
                specials_walked,
                unasked_walked,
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

    /// **Whether `marker` is one token that marks and spells no text**: a control token or one the file adds of its own. Such a
    /// token arrives whole, and no ordinary tokens are it, whatever they spell.
    #[must_use]
    pub fn holds_marker(&self, marker: &str) -> bool {
        self.token_for(marker.as_bytes())
            .and_then(|token| self.kind(token).ok())
            .is_some_and(|kind| matches!(kind, TokenKind::Control | TokenKind::UserDefined))
    }

    /// The SentencePiece score of a token, or `None` when the model declares no scores.
    #[must_use]
    pub fn score(&self, token: u32) -> Option<f32> {
        self.scores.get(token as usize).copied()
    }

    /// The earliest merge rule joining the spellings `left` and `right`, or `None` when the model
    /// merges no such pair.
    #[inline]
    pub(crate) fn merge(&self, left: u32, right: u32) -> Option<Merge> {
        self.merges.get(&pair_key(left, right)).copied()
    }

    /// The spelling of one character, or `None` when no token and no merge rule spells it alone.
    #[inline]
    pub(crate) fn char_spelling(&self, character: char) -> Option<u32> {
        self.char_spellings.get(&character).copied()
    }

    /// Whether a spelling is a token's (an id below [`Self::token_count`]), not a merge rule's
    /// alone.
    #[inline]
    pub(crate) fn is_token(&self, spelling: u32) -> bool {
        (spelling as usize) < self.tokens.len()
    }

    /// The token that catches one raw byte, or `None` when the model declares no fallback for it.
    #[must_use]
    pub fn byte_fallback(&self, byte: u8) -> Option<u32> {
        self.byte_fallback[byte as usize]
    }

    /// The ids that are split out of raw text before encoding, longest spelling first.
    #[cfg(test)]
    pub(crate) fn specials_longest_first(&self) -> &[u32] {
        &self.specials_longest_first
    }

    /// **Which of the ids that are split out of raw text may be spelled whole inside one of `parts` of `text`**, longest
    /// spelling first; without `asked` none that a caller has to ask for.
    ///
    /// One pass over the parts for every spelling of at most [`WALKED_BYTES`] together: at each byte the spellings that go
    /// on as the text does are narrowed byte by byte, each such step told to `step`. A text costs at most so many steps a
    /// byte, whatever a file spells. A longer spelling is answered without a look, for its own search to find or not.
    pub(crate) fn specials_standing_in(
        &self,
        text: &[u8],
        parts: impl Iterator<Item = Range<usize>>,
        asked: bool,
        mut step: impl FnMut(),
    ) -> Vec<u32> {
        let index = if asked {
            &self.specials_walked
        } else {
            &self.unasked_walked
        };
        let spelling = |place: u32| {
            let special = self.specials_longest_first[place as usize];
            &self.tokens[special as usize]
        };
        let mut stands = vec![false; self.specials_longest_first.len()];
        for part in parts {
            let part = &text[part];
            for (at, first) in part.iter().enumerate() {
                let mut going_on = index.beginning_with(*first);
                let mut read = 1;
                // a spelling that ends here stands before every longer one it begins
                while let Some((place, longer)) = going_on.split_first() {
                    if spelling(*place).len() == read {
                        stands[*place as usize] = true;
                        going_on = longer;
                        continue;
                    }
                    let Some(next) = part.get(at + read) else {
                        break;
                    };
                    step();
                    let from = going_on.partition_point(|place| spelling(*place)[read] < *next);
                    let to = going_on.partition_point(|place| spelling(*place)[read] <= *next);
                    going_on = &going_on[from..to];
                    read += 1;
                }
            }
        }
        self.specials_longest_first
            .iter()
            .zip(stands)
            .filter(|(special, stands)| {
                *stands
                    || self.tokens[**special as usize].len() > WALKED_BYTES
                        && (asked || !self.is_parse_special_gated(**special))
            })
            .map(|(special, _)| *special)
            .collect()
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

/// A merge rule's two sides, split at its first space after the first byte, or `None` when the
/// rule is not two non-empty sides of which the right holds no space.
fn split_rule(rule: &[u8]) -> Option<(&[u8], &[u8])> {
    let separator = rule.iter().skip(1).position(|byte| *byte == b' ')? + 1;
    let left = &rule[..separator];
    let right = &rule[separator + 1..];
    if left.is_empty() || right.is_empty() || right.contains(&b' ') {
        return None;
    }
    Some((left, right))
}

/// The key of the merge table: the left spelling in the high half, the right in the low.
#[inline]
pub(crate) fn pair_key(left: u32, right: u32) -> u64 {
    u64::from(left) << 32 | u64::from(right)
}

/// The spellings a merge rule names that no token spells, numbered past the tokens.
///
/// A rule's sides and its result are numbered as spellings: a token's text by its id, and a text no
/// token spells by an id past the tokens, the same id wherever it recurs. Merging such ids is
/// merging texts, rule for rule, so a rule whose side or result is no token keeps the reading it has
/// by text: its result can be merged on by a later rule, and a piece left holding it is spelled out
/// by its caller. No vocabulary read so far has such a rule (Gemma 4's, EmbeddingGemma 2's, Qwen
/// 2's, Qwen 3.5's and Llama 3's files), so this stays empty there.
struct RuleSpellings {
    by_text: HashMap<Box<[u8]>, u32, FxBuildHasher>,
    next: u32,
}

impl RuleSpellings {
    /// No spelling yet, the first to be numbered `token_count`.
    fn past(token_count: usize) -> Result<Self, TokenizerError> {
        Ok(Self {
            by_text: HashMap::default(),
            next: u32::try_from(token_count)
                .map_err(|_| TokenizerError::MalformedSource("token id does not fit"))?,
        })
    }

    /// The spelling of `text`: its token's id, or the id it is numbered by here.
    fn of(
        &mut self,
        tokens: &HashMap<Box<[u8]>, u32, FxBuildHasher>,
        text: &[u8],
    ) -> Result<u32, TokenizerError> {
        if let Some(id) = tokens.get(text).or_else(|| self.by_text.get(text)) {
            return Ok(*id);
        }
        let id = self.next;
        self.next = id
            .checked_add(1)
            .ok_or(TokenizerError::MalformedSource("spelling id does not fit"))?;
        self.by_text.insert(text.into(), id);
        Ok(id)
    }
}

/// The longest special spelling one pass over a text looks for. A file may spell one of any length, and the pass begins
/// anew at every byte of the text, so this bounds what a byte costs; a longer spelling is searched for alone.
pub(crate) const WALKED_BYTES: usize = 64;

/// The special spellings of at most [`WALKED_BYTES`] in the order of their bytes.
#[derive(Clone, Debug)]
struct SpellingIndex {
    /// Their places in the list, longest first, they were taken from.
    places: Vec<u32>,
    /// Which of [`Self::places`] begin with each byte, from and to.
    from: Box<[(u32, u32); 256]>,
}

impl SpellingIndex {
    /// Those of `longest_first` that `takes` takes.
    fn of(tokens: &[Box<[u8]>], longest_first: &[u32], takes: impl Fn(u32) -> bool) -> Self {
        let spelling = |place: u32| &tokens[longest_first[place as usize] as usize];
        let mut places: Vec<u32> = (0_u32..)
            .zip(longest_first)
            .filter(|(place, special)| spelling(*place).len() <= WALKED_BYTES && takes(**special))
            .map(|(place, _)| place)
            .collect();
        places.sort_by(|left, right| spelling(*left).cmp(spelling(*right)));
        let mut from = Box::new([(0, 0); 256]);
        for (at, place) in (0_u32..).zip(&places) {
            let Some(first) = spelling(*place).first() else {
                continue;
            };
            let range = &mut from[usize::from(*first)];
            if range.1 == 0 {
                range.0 = at;
            }
            range.1 = at + 1;
        }
        Self { places, from }
    }

    fn beginning_with(&self, first: u8) -> &[u32] {
        let (from, to) = self.from[usize::from(first)];
        &self.places[from as usize..to as usize]
    }
}

/// Every one-character spelling, a token's or a merge rule's.
fn char_spellings(
    tokens: &HashMap<Box<[u8]>, u32, FxBuildHasher>,
    rule_spellings: &RuleSpellings,
) -> HashMap<char, u32, FxBuildHasher> {
    let mut char_spellings = HashMap::with_capacity_and_hasher(tokens.len(), FxBuildHasher);
    for (text, id) in tokens.iter().chain(rule_spellings.by_text.iter()) {
        let Ok(text) = std::str::from_utf8(text) else {
            continue;
        };
        let mut characters = text.chars();
        if let (Some(character), None) = (characters.next(), characters.next()) {
            char_spellings.insert(character, *id);
        }
    }
    char_spellings
}
