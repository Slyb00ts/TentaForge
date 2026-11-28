// =============================================================================
// File: gemma4.rs
// Description: The gemma4 encoder: spaces as U+2581, no pre-split, merges by rank, <0xNN> fallback.
// Example: gemma4::encode(&vocabulary, b"Ala ma kota", 0, &mut tokens)
// =============================================================================

//! `gemma4` — EmbeddingGemma 2's `tokenizer.ggml.model` (TF-P02-089) — is byte-pair encoding over
//! SentencePiece spellings. The model's own `tokenizer.json` does four things to the text between
//! two markers, in this order:
//!
//! 1. its normalizer replaces every ASCII space with U+2581 and adds no prefix space;
//! 2. its pre-tokenizer splits on `" "` with `MergedWithPrevious` — but step 1 has already removed
//!    every space, so there is nothing to split on and the whole fragment is **one word**, merges
//!    crossing `▁` included;
//! 3. byte-pair encoding over the word's characters: the adjacent pair the merge list ranks
//!    earliest merges first, the leftmost one on a tie, until no ranked pair is left;
//! 4. a character that is not a token is spelled by the `<0xNN>` tokens of its UTF-8 bytes.
//!
//! Step 4 happens here after the merges rather than before them, as `tokenizers` does it, and the
//! two orders give the same ids: a merge rule names two tokens, so a character that is no token can
//! never be absorbed by one and survives the merges alone, to be spelled out byte by byte.
//!
//! llama.cpp (`llama-vocab.cpp`, `LLAMA_VOCAB_PRE_TYPE_GEMMA4`) also splits the text at runs of
//! newlines before merging. In this vocabulary no token joins a newline to anything but more
//! newlines, so no merge can cross that boundary and both readings give the same ids; this crate
//! follows the model's own pipeline and does not split. The differential corpus in
//! `tests/fixtures/` holds both oracles' ids and checks every string against each.
//!
//! The scores the file carries are never read. Every one of them is −1000 in EmbeddingGemma 2's
//! file, so the SentencePiece algorithm (`spm.rs`), which merges by score, would merge in position
//! order instead of rank order and produce a different, valid-looking sequence.

use crate::bpe::{Symbols, merge_by_rank};
use crate::error::TokenizerError;
use crate::spm;
use crate::vocabulary::Vocabulary;

/// Encodes one text fragment — the bytes between two markers — appending its tokens.
///
/// `offset` is where the fragment starts in the caller's text, so that a refusal names a byte of
/// the text the caller passed rather than of the fragment.
pub(crate) fn encode(
    vocabulary: &Vocabulary,
    fragment: &[u8],
    offset: usize,
    output: &mut Vec<u32>,
) -> Result<(), TokenizerError> {
    // The model's tokenizer takes text, not bytes, so a byte sequence that is not UTF-8 has no
    // tokenization to agree with. It is refused rather than replaced: U+FFFD is a character the
    // input did not contain.
    if let Err(error) = std::str::from_utf8(fragment) {
        return Err(TokenizerError::InvalidUtf8 {
            offset: offset + error.valid_up_to(),
        });
    }
    let escaped = spm::escape_spaces(fragment);
    // One symbol per character: the escape only replaced one ASCII byte with a whole UTF-8
    // sequence, so every lead byte still claims exactly its character.
    let mut symbols = Symbols::over_lead_bytes(&escaped);
    merge_by_rank(vocabulary, &mut symbols, &escaped);

    for index in symbols.chain() {
        let piece = symbols.slice(&escaped, index);
        if let Some(token) = vocabulary.token_for(piece) {
            output.push(token);
            continue;
        }
        for byte in piece {
            let token = vocabulary
                .byte_fallback(*byte)
                .ok_or(TokenizerError::ByteWithoutFallback(*byte))?;
            output.push(token);
        }
    }
    Ok(())
}
