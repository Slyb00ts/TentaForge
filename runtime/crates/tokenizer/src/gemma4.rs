// =============================================================================
// File: gemma4.rs
// Description: The gemma4 encoder: U+2581 spaces, llama.cpp's newline cut, rank merges, <0xNN> bytes.
// Example: gemma4::encode(&vocabulary, b"Ala ma kota", 0, false, &mut tokens)
// =============================================================================

//! `gemma4` — EmbeddingGemma 2's and Gemma 4's `tokenizer.ggml.model` (TF-P02-089) — is byte-pair
//! encoding over SentencePiece spellings. The text between two markers goes through four steps, in
//! this order:
//!
//! 1. every ASCII space becomes U+2581, and a prefix U+2581 is added only where the file declares
//!    `tokenizer.ggml.add_space_prefix` (VoxCPM2's `Prepend` normalizer; Gemma 4 adds none);
//! 2. the text is cut into runs of newlines and runs of anything else, exactly as llama.cpp's
//!    Gemma 4 pre-tokenizer cuts it: the expression `[^\n]+|[\n]+` (`src/llama-vocab.cpp`, the
//!    `LLAMA_VOCAB_PRE_TYPE_GEMMA4` case of `llm_tokenizer_bpe`'s constructor, llama.cpp
//!    `a274a3948`). A run of newlines that is one token is that token and is not merged
//!    (`llm_tokenizer_bpe_session::tokenize`, the `GEMMA4` branch beside `ignore_merges`); `\r` is
//!    not a newline here and stays in its run;
//! 3. byte-pair encoding over each run's characters on its own: the adjacent pair the merge list
//!    ranks earliest merges first, the leftmost one on a tie, until no ranked pair is left;
//! 4. a piece that is not a token is spelled by the `<0xNN>` tokens of its UTF-8 bytes.
//!
//! The model's own `tokenizer.json` skips step 2: its pre-tokenizer splits on `" "`, which step 1
//! has already removed, so it merges the whole text as one word. Both readings give the same ids on
//! this vocabulary, for every input, because no token and no merge rule mixes a newline with
//! another character (no merge can cross a run's edge, so each run merges as it would alone) and
//! every newline token is what the merges make of its run. The proof is
//! `gemma4_e2b_merges_never_cross_a_newline_run_and_make_every_newline_token`, which checks both
//! over all 262,144 tokens and 514,906 rules of Gemma 4 E2B's file. Gemma 4 E2B's newline corpus
//! (`tests/fixtures/gemma4-e2b-newline-corpus-v1.tsv`: newline runs of every length, `\r\n`,
//! spaces, tabs and other scripts at either side, code, a long document) holds both oracles' ids
//! and the two agree on every string. The cut is taken for its cost: a long prompt merges as many
//! short words instead of one heap the length of the text.
//!
//! Step 4 happens after the merges rather than before them, as `tokenizers` does it, and the two
//! orders give the same ids: a merge rule names two tokens, so a character that is no token can
//! never be absorbed by one and survives the merges alone, to be spelled out byte by byte.
//!
//! The scores the file carries are never read. Every one of them is −1000 in EmbeddingGemma 2's
//! file, so the SentencePiece algorithm (`spm.rs`), which merges by score, would merge in position
//! order instead of rank order and produce a different, valid-looking sequence.

use crate::bpe::RankMerge;
use crate::error::TokenizerError;
use crate::vocabulary::Vocabulary;

/// Encodes one text fragment — the bytes between two markers — appending its tokens, a U+2581
/// before them where `space_prefix` says the file's pipeline prepends one.
///
/// `offset` is where the fragment starts in the caller's text, so that a refusal names a byte of
/// the text the caller passed rather than of the fragment.
pub(crate) fn encode(
    vocabulary: &Vocabulary,
    fragment: &[u8],
    offset: usize,
    space_prefix: bool,
    output: &mut Vec<u32>,
) -> Result<(), TokenizerError> {
    // The model's tokenizer takes text, not bytes, so a byte sequence that is not UTF-8 has no
    // tokenization to agree with. It is refused rather than replaced: U+FFFD is a character the
    // input did not contain.
    let text = std::str::from_utf8(fragment).map_err(|error| TokenizerError::InvalidUtf8 {
        offset: offset + error.valid_up_to(),
    })?;
    // `spm::escape_spaces` on text: every ASCII space becomes U+2581.
    let mut escaped = text.replace(' ', "\u{2581}");
    if space_prefix {
        escaped.insert(0, '\u{2581}');
    }

    let mut merge = RankMerge::new();
    for run in newline_runs(&escaped) {
        if run.starts_with('\n')
            && let Some(token) = vocabulary.token_for(run.as_bytes())
        {
            output.push(token);
            continue;
        }
        merge.merge(vocabulary, run);
        for (range, spelling) in merge.pieces() {
            if let Some(token) = spelling.filter(|spelling| vocabulary.is_token(*spelling)) {
                output.push(token);
                continue;
            }
            for byte in &run.as_bytes()[range] {
                let token = vocabulary
                    .byte_fallback(*byte)
                    .ok_or(TokenizerError::ByteWithoutFallback(*byte))?;
                output.push(token);
            }
        }
    }
    Ok(())
}

/// The maximal runs of `\n` and of everything else, in text order: llama.cpp's `[^\n]+|[\n]+`.
fn newline_runs(text: &str) -> impl Iterator<Item = &str> {
    let bytes = text.as_bytes();
    let mut start = 0usize;
    std::iter::from_fn(move || {
        let first = *bytes.get(start)?;
        let newline = first == b'\n';
        let length = bytes[start..]
            .iter()
            .position(|byte| (*byte == b'\n') != newline)
            .unwrap_or(bytes.len() - start);
        // `\n` is one byte, so a cut beside it always falls between two characters.
        let run = &text[start..start + length];
        start += length;
        Some(run)
    })
}

#[cfg(test)]
mod tests {
    use super::newline_runs;

    #[test]
    fn newline_runs_cut_where_llama_cpp_cuts() {
        fn runs(text: &str) -> Vec<&str> {
            newline_runs(text).collect()
        }
        assert_eq!(runs(""), Vec::<&str>::new());
        assert_eq!(runs("\n"), vec!["\n"]);
        assert_eq!(runs("ab"), vec!["ab"]);
        assert_eq!(runs("\n\nab\n"), vec!["\n\n", "ab", "\n"]);
        assert_eq!(runs("a\r\nb"), vec!["a\r", "\n", "b"]);
        assert_eq!(runs("a\n \n\tb"), vec!["a", "\n", " ", "\n", "\tb"]);
        assert_eq!(runs("é\n日"), vec!["é", "\n", "日"]);
    }
}
