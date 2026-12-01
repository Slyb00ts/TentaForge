// =============================================================================
// File: lib.rs
// Description: The frozen models' tokenizer: contract, vocabulary, encoding and decoding.
// Example: Tokenizer::open_frozen(&mut original)
// =============================================================================
#![forbid(unsafe_code)]

//! Step five of `ARCH-REQUEST-FLOW` — text into tokens — and its inverse.
//!
//! Two algorithms, because the frozen models declare two: Bielik's files say `llama`/`default`,
//! which is SentencePiece over raw bytes, and Qwen's say `gpt2`/`qwen35`, which is byte-level
//! byte-pair encoding behind a pre-tokenizer specific to that family. Both were read out of the
//! files rather than assumed; `evidence/TF-P02-033/tokenizer-metadata.md` records the reading.
//! A third, `gemma4` (EmbeddingGemma 2, TF-P02-089), merges SentencePiece spellings by rank;
//! `evidence/TF-P02-089/tokenizer-gemma4-20261007.md` records its reading and its differential
//! corpus.
//!
//! What this crate will not do:
//!
//! - Guess. An algorithm it does not implement, a token kind the GGUF enumeration does not define,
//!   a byte with no fallback and a framing token the model does not mention are all refusals.
//! - Invent a byte. A token that carries half a character produces nothing until the rest arrives,
//!   and a stream that ends mid-character hands back the bytes it is holding.
//! - Prove itself with a round trip. `decode(encode(t)) == t` holds for a tokenizer that is wrong
//!   in both directions; the proof is the id sequence against an external reference, and it lives
//!   in `evidence/TF-P02-033/differential-correctness.md`.

mod bpe;
mod contract;
mod decode;
mod error;
mod gemma4;
mod source;
mod spm;
mod tokenizer;
mod unicode_class;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the Polish reranker's tokenizer contract wires it (TF-P02-104, the reranker series' next slice)"
    )
)]
mod unigram;
mod vocabulary;

#[cfg(test)]
mod tests;

pub use contract::{SpecialTokenIds, TokenizerContract, TokenizerKind};
pub use decode::{DecodeOptions, DecodeStream, LeadingSpace, SpecialTokenRendering};
pub use error::TokenizerError;
pub use source::VocabularyLimits;
pub use tokenizer::{
    AddedTokenDeclaration, AddedTokens, EncodeOptions, MAX_ENCODE_BYTES, PromptText,
    SpecialTokenParsing, Tokenizer, TokenizerAlgorithm, TokenizerConstruction,
    TokenizerConstructionCause, TokenizerConstructionOutcome, TokenizerConstructionPurpose,
    TokenizerContractReady, TokenizerDocumentSource, TokenizerOpenInput, TokenizerReady,
};
pub use unicode_class::{UnicodeClass, class_of, is_pre_tokenizer_whitespace};
pub use vocabulary::{TokenKind, Vocabulary};

#[cfg(feature = "fixture")]
pub use tokenizer::test_support;
