// =============================================================================
// File: error.rs
// Description: The one refusal type of the tokenizer: contract, vocabulary, encode and decode.
// Example: Err(TokenizerError::ByteWithoutFallback(0xC3))
// =============================================================================

//! One error type, not four. A caller that encodes a prompt reads the same enum as a caller that
//! admits a contract, because both are the same question — *did the model say this was allowed* —
//! and splitting it would have produced two vocabularies of refusal reasons for one tokenizer.

use std::fmt;

/// Every way this crate refuses.
///
/// Nothing here has a "recovered" or "substituted" shape: a byte with no home in the vocabulary,
/// a token kind the model did not declare, a codepoint the algorithm does not accept — each is a
/// refusal. A tokenizer that guesses produces a prompt the model never saw.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenizerError {
    /// The document handed in is not the frozen file the profile names.
    SourceIdentityMismatch,
    /// A metadata key the contract requires is absent.
    MissingKey(&'static str),
    /// A metadata key is present with a type the contract does not accept.
    WrongType(&'static str),
    /// A required string is present but empty.
    EmptyRequiredString,
    /// Two counts that must agree do not.
    InvalidCardinality(&'static str),
    /// A declared special token id is past the end of the vocabulary.
    SpecialTokenOutOfRange(u32),

    /// The admitted file carries a vocabulary this crate cannot make sense of.
    MalformedSource(&'static str),
    /// A bounded read would have exceeded its declared allowance.
    LimitExceeded {
        /// What was being counted.
        what: &'static str,
        /// The allowance.
        limit: u64,
        /// What the file asked for.
        observed: u64,
    },

    /// A token type value the GGUF token-type enumeration does not define.
    UnknownTokenKind(i32),
    /// A token whose text is empty; an empty piece can be appended forever without advancing.
    EmptyToken(u32),
    /// A merge entry that is not `left<space>right`.
    MalformedMerge(u64),
    /// The vocabulary declares two tokens with the same text.
    DuplicateToken {
        /// The text spelled twice.
        text: String,
        /// The id that already held it.
        first: u32,
        /// The id that repeated it.
        second: u32,
    },

    /// The model's own metadata names an algorithm this crate does not implement.
    ///
    /// Never a fallback to the nearest implemented one: a different pre-tokenizer is a different
    /// token sequence, and a different token sequence is a different prompt.
    UnsupportedAlgorithm {
        /// `tokenizer.ggml.model` as the file spells it.
        model: String,
        /// `tokenizer.ggml.pre` as the file spells it.
        pre_tokenizer: String,
    },
    /// The algorithm read from the metadata is not the one the frozen profile expects.
    AlgorithmDisagreesWithProfile {
        /// What the metadata says.
        from_metadata: &'static str,
        /// What the frozen profile says.
        from_profile: &'static str,
    },
    /// A byte has no token and the vocabulary declares no byte fallback for it.
    ByteWithoutFallback(u8),
    /// The input is not valid UTF-8 and the algorithm requires codepoints.
    InvalidUtf8 {
        /// Byte offset of the first byte that could not begin or continue a scalar value.
        offset: usize,
    },
    /// The input is longer than the encoder's declared allowance.
    TextTooLong {
        /// Input length in bytes.
        bytes: usize,
        /// The allowance.
        limit: usize,
    },
    /// The model does not declare whether this token is added, and the caller did not resolve it.
    UndeclaredAddedToken {
        /// `"BOS"` or `"EOS"`.
        which: &'static str,
    },

    /// The model's algorithm turns text into ids here, but ids back into text are refused.
    ///
    /// `gemma4` (EmbeddingGemma 2, TF-P02-089) is the case: its serving path is an embedding
    /// model's, which never decodes, and the one decoding rule that would fall out of its
    /// SentencePiece spelling disagrees with the model's own decoder on byte tokens that spell
    /// U+2581 (the model reads them back as `▁`, a sequence-level unescape as a space). A decoder
    /// nobody has compared is not offered.
    UnsupportedDecode {
        /// `tokenizer.ggml.model` of the algorithm whose decoding is refused.
        model: &'static str,
    },

    /// A token id past the end of the vocabulary.
    TokenOutsideVocabulary {
        /// The id asked for.
        token: u32,
        /// The number of tokens the vocabulary holds.
        vocabulary: u32,
    },
    /// A byte-kind token whose text is not the `<0xNN>` spelling a byte token must have.
    MalformedByteToken(u32),
    /// A decoded piece carries a character the byte-level alphabet does not define.
    UndecodableToken {
        /// The token whose piece could not be turned back into bytes.
        token: u32,
        /// The character with no byte.
        character: char,
    },
    /// Bytes that are not a UTF-8 sequence at all, in a stream that must produce text.
    ///
    /// This is reachable on a real model: a byte-fallback token spells one raw byte, so a model
    /// that was given input which was not UTF-8 can emit tokens whose bytes are not UTF-8 either.
    /// Whole-sequence decoding hands those bytes back unchanged; a stream of *text* cannot, and
    /// refuses with everything it was still holding rather than substituting U+FFFD for it.
    ///
    /// **Both fields are load-bearing and both were added on 2026-08-22.** The payload used to be
    /// the bytes from the failure point onwards, which silently dropped the whole characters in
    /// front of them — text the stream had decoded and not yet released. `TF-P02-033`'s own
    /// `Outcome` said a refusal carries *everything* that was held; that was true of
    /// `tenta_request_runtime::StreamingDetokenizer` and false here, in the card that wrote it.
    /// The token id is the other half: a refusal that could only say *which byte* leaves an
    /// operator with no way back to the vocabulary entry that produced it.
    UndecodableStream {
        /// The token whose bytes made the held sequence impossible.
        token: u32,
        /// Every byte the stream still held, in the order they arrived: the whole text in front of
        /// the failure, the bytes that failed, and the bytes after them.
        pending: Vec<u8>,
    },
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for TokenizerError {}
