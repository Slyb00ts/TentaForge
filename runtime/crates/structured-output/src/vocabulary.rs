// =============================================================================
// File: vocabulary.rs
// Description: What a constraint needs of a vocabulary — how many tokens, which bytes each one
//              spells, and which one ends the sequence.
// Example: let bytes = vocabulary.token_bytes(TokenId::new(3))?;
// =============================================================================

//! A constraint over tokens is a constraint over the *bytes* those tokens spell: `{"` is one token
//! in some vocabularies and two in others, and a JSON constraint has to admit both. So the only
//! thing this crate asks of a vocabulary is the byte string of each token.
//!
//! The trait is here rather than a concrete type because more than one thing answers it: the
//! production tokenizer of `TF-P02-033`, a vocabulary given directly as byte strings for tests that
//! need a piece to straddle a JSON boundary, and `tenta_request_runtime::StubVocabulary`. All three
//! implement it below; none of them is copied.
//!
//! ## A marker is not content
//!
//! A real vocabulary holds tokens that are not text: `<|im_end|>`, an unknown-token placeholder,
//! the framing markers a chat template writes. `tenta_tokenizer` renders those two kinds according
//! to [`tenta_tokenizer::SpecialTokenRendering`] — spelled out for a byte-exact transcript,
//! suppressed for the text a reader of the answer sees — and every other kind identically under
//! both.
//!
//! That is the whole decision. A constraint is a statement about the bytes the client receives, so
//! it may only be made over tokens whose bytes **do not depend on how the answer is rendered**. A
//! `CONTROL` or `UNKNOWN` token has no such byte string: admitting it as content would let a
//! recognizer validate `<|im_end|>` inside a JSON string that the client then receives with those
//! eleven characters missing — the constraint would have held over a document nobody was sent.
//!
//! So [`TokenVocabulary::token_bytes`] refuses them with
//! [`ConstraintRefusal::TokenSpellsNoContent`], and
//! [`crate::constraint::RecognizerConstraint::allowed_tokens`] answers that refusal by leaving the
//! token out of the mask. Not by widening anything, and not by choosing a spelling for it: a
//! constrained region never admits a marker, at any position, under any grammar. The end-of-sequence
//! token is the one marker a constrained region does admit, it is asked for by
//! [`TokenVocabulary::end_of_sequence`] rather than by its bytes, and it is admitted only where the
//! recognizer is already accepting.

use crate::error::{ConstraintRefusal, ConstraintResult};
use crate::limits::{GrammarLimits, LimitKind};
use tenta_request_runtime::{StubVocabulary, TokenId, TokenPiece};
use tenta_tokenizer::{TokenKind, Tokenizer, TokenizerError};

/// The number of tokens a mask is built over.
///
/// Non-zero and bounded, both checked on the way in: a zero-size vocabulary makes every mask empty
/// and every request fail with the wrong reason, and an unbounded one makes a mask an allocation a
/// caller chooses the size of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VocabularySize(u32);

impl VocabularySize {
    /// Takes a size, refusing zero and anything past [`LimitKind::VocabularyTokens`].
    pub fn new(tokens: u32, limits: &GrammarLimits) -> ConstraintResult<Self> {
        if tokens == 0 {
            return Err(ConstraintRefusal::EmptyVocabulary);
        }
        let allowed = limits.allowance(LimitKind::VocabularyTokens);
        if u64::from(tokens) > allowed {
            return Err(ConstraintRefusal::VocabularyTooLarge {
                tokens: u64::from(tokens),
                limit: allowed,
            });
        }
        Ok(Self(tokens))
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Checks that a token is inside this vocabulary.
    #[inline]
    pub fn admit(self, token: TokenId) -> ConstraintResult<()> {
        if token.get() >= self.0 {
            return Err(ConstraintRefusal::TokenOutsideVocabulary {
                token: token.get(),
                vocabulary: self.0,
            });
        }
        Ok(())
    }

    /// Every token of the vocabulary, in order.
    pub fn tokens(self) -> impl Iterator<Item = TokenId> {
        (0..self.0).map(TokenId::new)
    }
}

/// What a constraint needs to know about a vocabulary.
pub trait TokenVocabulary {
    /// How many tokens the vocabulary holds.
    fn size(&self, limits: &GrammarLimits) -> ConstraintResult<VocabularySize>;

    /// The bytes one token spells.
    ///
    /// A byte-fallback piece spells its one byte, not the five characters `<0xNN>`; that decision
    /// belongs to `tenta_request_runtime::TokenPiece` and is not made a second time here.
    ///
    /// A token that spells no content of its own — a marker, see the module comment — is
    /// [`ConstraintRefusal::TokenSpellsNoContent`] and never a byte string a recognizer could
    /// accept.
    fn token_bytes(&self, token: TokenId) -> ConstraintResult<Vec<u8>>;

    /// The token that ends a sequence.
    ///
    /// A constraint allows it only where the recognizer is in an accepting state, which is how a
    /// structured answer cannot be truncated into an invalid one.
    fn end_of_sequence(&self) -> TokenId;
}

/// Whether a token carries content a constraint can be a statement about.
///
/// Derived from one property of the model's own decoder and not from a taste about which tokens
/// look special: a token is content exactly when the bytes it delivers are the same under both
/// [`tenta_tokenizer::SpecialTokenRendering`] settings. `examples/real-vocabulary-conformance.rs`
/// checks that equivalence against the tokenizer itself, for every id of the three frozen models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenContentRole {
    /// The token's bytes are the same however the answer is rendered. A constraint may admit it.
    Content,
    /// The token's bytes depend on the rendering, so there is no byte string to constrain.
    Marker(&'static str),
}

/// Which role a token kind has inside a constraint.
///
/// Exhaustive over [`TokenKind`] on purpose: a seventh kind would be a compilation error here
/// rather than a token that quietly became content.
#[must_use]
pub const fn content_role(kind: TokenKind) -> TokenContentRole {
    match kind {
        // Text, a raw byte, an added piece and a reserved slot all decode to the same bytes under
        // both renderings, so each of them is a byte string a constraint can be a statement about.
        TokenKind::Normal | TokenKind::Byte | TokenKind::UserDefined | TokenKind::Unused => {
            TokenContentRole::Content
        }
        TokenKind::Control => TokenContentRole::Marker("a control marker"),
        TokenKind::Unknown => TokenContentRole::Marker("the unknown-token marker"),
    }
}

impl TokenVocabulary for Tokenizer {
    fn size(&self, limits: &GrammarLimits) -> ConstraintResult<VocabularySize> {
        VocabularySize::new(self.token_count(), limits)
    }

    fn token_bytes(&self, token: TokenId) -> ConstraintResult<Vec<u8>> {
        let kind = self.vocabulary().kind(token.get()).map_err(refusal_of)?;
        match content_role(kind) {
            TokenContentRole::Marker(what) => Err(ConstraintRefusal::TokenSpellsNoContent {
                token: token.get(),
                what,
            }),
            TokenContentRole::Content => {
                Tokenizer::token_bytes(self, token.get()).map_err(refusal_of)
            }
        }
    }

    fn end_of_sequence(&self) -> TokenId {
        TokenId::new(Tokenizer::end_of_sequence(self))
    }
}

/// What the constraint engine makes of a refusal from the tokenizer.
///
/// A token past the end of the vocabulary is the one case this crate already names. Everything else
/// is the vocabulary saying it cannot read one of its own pieces — a byte token whose spelling is
/// not `<0xNN>`, a byte-level piece carrying a character the alphabet does not define — and the
/// refusal is carried across verbatim rather than being flattened into a nearest match.
fn refusal_of(error: TokenizerError) -> ConstraintRefusal {
    match error {
        TokenizerError::TokenOutsideVocabulary { token, vocabulary } => {
            ConstraintRefusal::TokenOutsideVocabulary { token, vocabulary }
        }
        other => ConstraintRefusal::VocabularyPieceUnreadable {
            refusal: other.to_string(),
        },
    }
}

impl TokenVocabulary for StubVocabulary {
    fn size(&self, limits: &GrammarLimits) -> ConstraintResult<VocabularySize> {
        let tokens =
            u32::try_from(self.len()).map_err(|_| ConstraintRefusal::VocabularyTooLarge {
                tokens: self.len() as u64,
                limit: limits.allowance(LimitKind::VocabularyTokens),
            })?;
        VocabularySize::new(tokens, limits)
    }

    fn token_bytes(&self, token: TokenId) -> ConstraintResult<Vec<u8>> {
        Ok(self.piece(token.get())?.bytes())
    }

    fn end_of_sequence(&self) -> TokenId {
        TokenId::new(self.end_of_sequence())
    }
}

/// A vocabulary given directly as byte strings.
///
/// It exists because a constraint test needs a vocabulary whose pieces are chosen to split a JSON
/// token across a boundary, and because a real tokenizer will hand this crate byte strings and
/// nothing else. It validates what it is given: no empty piece, and a declared end-of-sequence
/// inside the vocabulary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteVocabulary {
    pieces: Vec<Vec<u8>>,
    end_of_sequence: TokenId,
}

impl ByteVocabulary {
    /// Builds a vocabulary, refusing an empty piece and an out-of-range end-of-sequence token.
    ///
    /// An empty piece is refused because a token that spells nothing can be appended for ever
    /// without advancing the recognizer, which is an unbounded loop with a token id.
    pub fn new(
        pieces: Vec<Vec<u8>>,
        end_of_sequence: u32,
        limits: &GrammarLimits,
    ) -> ConstraintResult<Self> {
        let tokens =
            u32::try_from(pieces.len()).map_err(|_| ConstraintRefusal::VocabularyTooLarge {
                tokens: pieces.len() as u64,
                limit: limits.allowance(LimitKind::VocabularyTokens),
            })?;
        let size = VocabularySize::new(tokens, limits)?;
        for (index, piece) in pieces.iter().enumerate() {
            if piece.is_empty() {
                return Err(ConstraintRefusal::Malformed {
                    kind: crate::constraint::ConstraintKind::JsonMode,
                    at: index,
                    reason: "spells a token with no bytes, which never advances a recognizer",
                });
            }
        }
        let end_of_sequence = TokenId::new(end_of_sequence);
        size.admit(end_of_sequence)?;
        Ok(Self {
            pieces,
            end_of_sequence,
        })
    }

    /// A vocabulary from `&str` pieces, using the byte-fallback spelling of
    /// [`tenta_request_runtime::TokenPiece`] so `<0xNN>` means one byte here too.
    pub fn spelled(
        entries: &[&str],
        end_of_sequence: u32,
        limits: &GrammarLimits,
    ) -> ConstraintResult<Self> {
        let mut pieces = Vec::with_capacity(entries.len());
        for entry in entries {
            pieces.push(TokenPiece::parse(entry)?.bytes());
        }
        Self::new(pieces, end_of_sequence, limits)
    }
}

impl TokenVocabulary for ByteVocabulary {
    fn size(&self, limits: &GrammarLimits) -> ConstraintResult<VocabularySize> {
        let tokens = u32::try_from(self.pieces.len()).map_err(|_| {
            ConstraintRefusal::VocabularyTooLarge {
                tokens: self.pieces.len() as u64,
                limit: limits.allowance(LimitKind::VocabularyTokens),
            }
        })?;
        VocabularySize::new(tokens, limits)
    }

    fn token_bytes(&self, token: TokenId) -> ConstraintResult<Vec<u8>> {
        self.pieces.get(token.get() as usize).cloned().ok_or(
            ConstraintRefusal::TokenOutsideVocabulary {
                token: token.get(),
                vocabulary: self.pieces.len() as u32,
            },
        )
    }

    fn end_of_sequence(&self) -> TokenId {
        self.end_of_sequence
    }
}
