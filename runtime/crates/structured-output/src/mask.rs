// =============================================================================
// File: mask.rs
// Description: The set of tokens a constraint allows at one position, as a bitset that starts
//              empty and is never widened to let generation finish.
// Example: let mask = TokenMask::deny_all(size); mask.allow(token)?;
// =============================================================================

//! A mask starts at **deny all**. That is the whole design decision: a bitset that starts empty and
//! is opened one token at a time cannot be produced by a code path that forgot to constrain
//! something, whereas one that starts full can.
//!
//! There is no `allow_everything_after_all`, no `clear`, and no `Default`. The only widening
//! operation is [`TokenMask::allow`], which takes one token and bounds-checks it.
//!
//! [`TokenMask::allow_all`] is a *constructor*, not an exception to that. It builds a full mask
//! from a vocabulary size, exactly as [`TokenMask::deny_all`] builds an empty one; there is still
//! no operation that takes a mask somebody narrowed and hands it back full. It exists because the
//! sampler needs the full mask once per decode step and building it by calling `allow` a quarter of
//! a million times cost 1.33 ms per step at `qwen38-27b-Q4_K_M`'s vocabulary — see
//! `evidence/TF-P02-034/step19-sampling-cost.md`.

use crate::error::{ConstraintRefusal, ConstraintResult};
use crate::vocabulary::VocabularySize;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_request_runtime::TokenId;
use tenta_request_runtime::canonical::CanonicalWriter;

/// The schema version of the mask encoding. Part of every mask digest, so a change to the encoding
/// is a change to every digest rather than a silent reinterpretation of the old ones.
pub const TOKEN_MASK_SCHEMA_VERSION: u32 = 1;

const BITS_PER_WORD: u32 = 64;

/// Which tokens a constraint allows at one position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenMask {
    size: VocabularySize,
    words: Vec<u64>,
    allowed: u32,
}

impl TokenMask {
    /// A mask that allows nothing.
    #[must_use]
    pub fn deny_all(size: VocabularySize) -> Self {
        let words = size.get().div_ceil(BITS_PER_WORD) as usize;
        Self {
            size,
            words: vec![0; words],
            allowed: 0,
        }
    }

    /// A mask that allows every token of the vocabulary.
    ///
    /// A constructor and not a widening operation: it takes a [`VocabularySize`] and never an
    /// existing mask, so a narrowed candidate set still has no way back to a full one. The bits
    /// past the vocabulary stay clear, which is what every other method here already assumes.
    #[must_use]
    pub fn allow_all(size: VocabularySize) -> Self {
        let tokens = size.get();
        let words = tokens.div_ceil(BITS_PER_WORD) as usize;
        let mut mask = Self {
            size,
            words: vec![u64::MAX; words],
            allowed: tokens,
        };
        // The tail of the last word names tokens the vocabulary does not have. `digest` hashes the
        // words, `intersect` counts them and `allowed_tokens` walks them, so a stray bit there
        // would be a token that does not exist appearing in three different answers.
        let tail = tokens % BITS_PER_WORD;
        if tail != 0
            && let Some(last) = mask.words.last_mut()
        {
            *last = (1_u64 << tail) - 1;
        }
        mask
    }

    /// Allows one token, refusing one outside the vocabulary.
    #[inline]
    pub fn allow(&mut self, token: TokenId) -> ConstraintResult<()> {
        self.size.admit(token)?;
        let (word, bit) = Self::position(token);
        let slot = self
            .words
            .get_mut(word)
            .ok_or(ConstraintRefusal::TokenOutsideVocabulary {
                token: token.get(),
                vocabulary: self.size.get(),
            })?;
        if *slot & bit == 0 {
            *slot |= bit;
            self.allowed =
                self.allowed
                    .checked_add(1)
                    .ok_or(ConstraintRefusal::ArithmeticOverflow {
                        subject: "the allowed-token count",
                    })?;
        }
        Ok(())
    }

    /// Whether one token is allowed, refusing one outside the vocabulary.
    #[inline]
    pub fn is_allowed(&self, token: TokenId) -> ConstraintResult<bool> {
        self.size.admit(token)?;
        let (word, bit) = Self::position(token);
        Ok(self.words.get(word).is_some_and(|slot| slot & bit != 0))
    }

    /// Narrows this mask to the tokens both masks allow.
    ///
    /// Intersection only. Two constraints on one request are both in force, and a union would be
    /// the "turn one off so it can finish" path this crate does not have.
    pub fn intersect(&mut self, other: &Self) -> ConstraintResult<()> {
        if self.size != other.size {
            return Err(ConstraintRefusal::MaskVocabularyMismatch {
                left: self.size.get(),
                right: other.size.get(),
            });
        }
        let mut allowed = 0_u32;
        for (index, word) in self.words.iter_mut().enumerate() {
            let mate = other.words.get(index).copied().unwrap_or(0);
            *word &= mate;
            allowed = allowed.checked_add(word.count_ones()).ok_or(
                ConstraintRefusal::ArithmeticOverflow {
                    subject: "the allowed-token count",
                },
            )?;
        }
        self.allowed = allowed;
        Ok(())
    }

    /// How many tokens the mask allows.
    #[must_use]
    pub const fn allowed_count(&self) -> u32 {
        self.allowed
    }

    /// Whether the mask allows nothing.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.allowed == 0
    }

    /// The vocabulary this mask is over.
    #[must_use]
    pub const fn vocabulary(&self) -> VocabularySize {
        self.size
    }

    /// The allowed tokens, in order.
    ///
    /// Walks the words and not the vocabulary: the sequence is the same one a per-token
    /// `is_allowed` filter yields — `allowed_tokens_are_the_tokens_is_allowed_admits` pins that —
    /// and it is what the sampler reads once per stage per decode step.
    #[inline]
    pub fn allowed_tokens(&self) -> impl Iterator<Item = TokenId> + '_ {
        AllowedTokens {
            words: &self.words,
            word: 0,
            rest: self.words.first().copied().unwrap_or(0),
        }
    }

    /// The digest of the mask, for a constraint snapshot.
    pub fn digest(&self) -> ConstraintResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.u32(TOKEN_MASK_SCHEMA_VERSION);
        writer.u32(self.size.get());
        writer.u32(self.allowed);
        writer.list(self.words.len());
        for word in &self.words {
            writer.u64(*word);
        }
        let domain = SchemaId::new("structured-output-token-mask", TOKEN_MASK_SCHEMA_VERSION)?;
        Ok(writer.hash(domain)?)
    }

    #[inline]
    const fn position(token: TokenId) -> (usize, u64) {
        let index = token.get();
        (
            (index / BITS_PER_WORD) as usize,
            1_u64 << (index % BITS_PER_WORD),
        )
    }
}

/// The set bits of a [`TokenMask`], lowest token first.
///
/// One `trailing_zeros` per allowed token instead of one bounds-checked `is_allowed` per token of
/// the vocabulary. The sequence is identical; only the work per token that is *not* allowed is
/// gone.
struct AllowedTokens<'mask> {
    words: &'mask [u64],
    word: usize,
    rest: u64,
}

impl Iterator for AllowedTokens<'_> {
    type Item = TokenId;

    #[inline]
    fn next(&mut self) -> Option<TokenId> {
        loop {
            if self.rest != 0 {
                let bit = self.rest.trailing_zeros();
                self.rest &= self.rest - 1;
                let index = self.word as u64 * u64::from(BITS_PER_WORD) + u64::from(bit);
                // The words are sized from a `u32` vocabulary, so an index past `u32::MAX` cannot
                // be reached from a mask this crate builds. It ends the walk rather than wrapping.
                return u32::try_from(index).ok().map(TokenId::new);
            }
            self.word += 1;
            self.rest = *self.words.get(self.word)?;
        }
    }
}
