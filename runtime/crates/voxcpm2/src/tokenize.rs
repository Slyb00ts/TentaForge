// =============================================================================
// File: tokenize.rs
// Description: VoxCPM2's text tokens: upstream's tokenizer.json (the workspace's rank-merged SentencePiece encoder with its prefix U+2581), no framing token, and upstream's split of a multi-character CJK token into its characters.
// Example: let ids = VoxTokenizer::open(&json, &config)?.encode("Dzień dobry.")?;
// =============================================================================

//! Upstream wraps `LlamaTokenizerFast` in `mask_multichar_chinese_tokens`: the text is tokenized without a
//! beginning token, and a token whose spelling without U+2581 is two or more characters, each a CJK unified
//! ideograph (U+4E00 to U+9FFF), is replaced by its characters' own tokens (the U+2581 dropped), an absent
//! character the unknown token. Every release is read through that `tokenizer.json` (ADR-0071 as corrected on
//! 2026-12-17): the GGUF releases keep no merges that agree with it. A client's text is content (ADR-0051):
//! a marker spelled in it is text.

use std::collections::HashSet;
use std::sync::Arc;

use tenta_tokenizer::{
    AddedTokens, EncodeOptions, SpecialTokenParsing, Tokenizer, TokenizerConstruction,
    TokenizerConstructionPurpose, VocabularyLimits,
};

use tenta_tts::TtsRefusal;

/// SentencePiece's space.
const SENTENCEPIECE_SPACE: char = '\u{2581}';

fn refused(text: impl Into<String>) -> TtsRefusal {
    TtsRefusal(text.into())
}

/// Whether a character is a CJK unified ideograph, as upstream's test reads it.
fn ideograph(character: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&character)
}

/// **VoxCPM2's text tokenizer.**
#[derive(Clone)]
pub struct VoxTokenizer {
    tokenizer: Arc<Tokenizer>,
    /// The tokens upstream splits into characters.
    multichar: HashSet<u32>,
    unknown: u32,
}

impl VoxTokenizer {
    /// Builds the tokenizer from the release's `tokenizer.json` and `tokenizer_config.json`.
    ///
    /// # Errors
    ///
    /// A file the release door or the tokenizer refuses.
    pub fn open(tokenizer_json: &[u8], tokenizer_config: &[u8]) -> Result<Self, TtsRefusal> {
        let document =
            tenta_model_formats::read_rank_merged_tokenizer(tokenizer_json, tokenizer_config)
                .map_err(|error| refused(format!("tokenizer.json is refused: {error}")))?;
        let mut original = TokenizerConstruction::prepare(
            document,
            TokenizerConstructionPurpose::Tokenizer {
                vocabulary_limits: VocabularyLimits::default(),
            },
        );
        if !Tokenizer::from_admitted_document(&mut original) {
            return Err(refused(format!(
                "tokenizer.json builds no tokenizer: {:?}",
                original.refusal()
            )));
        }
        let tokenizer = original
            .shared_tokenizer()
            .ok_or_else(|| refused("tokenizer.json builds no tokenizer"))?;
        let vocabulary = tokenizer.vocabulary();
        let multichar = (0..tokenizer.token_count())
            .filter(|id| {
                vocabulary
                    .token_spelling(*id)
                    .ok()
                    .and_then(|bytes| std::str::from_utf8(bytes).ok())
                    .is_some_and(|spelling| {
                        let clean: Vec<char> = spelling
                            .chars()
                            .filter(|c| *c != SENTENCEPIECE_SPACE)
                            .collect();
                        clean.len() >= 2 && clean.iter().all(|c| ideograph(*c))
                    })
            })
            .collect();
        let unknown = vocabulary
            .token_for(b"<unk>")
            .ok_or_else(|| refused("tokenizer.json holds no `<unk>`"))?;
        Ok(Self {
            tokenizer,
            multichar,
            unknown,
        })
    }

    /// **The text's tokens as upstream's `text_tokenizer(text)` gives them.**
    ///
    /// # Errors
    ///
    /// Text the tokenizer refuses (not UTF-8, past its length bound).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TtsRefusal> {
        let ids = self
            .tokenizer
            .encode(
                text.as_bytes(),
                EncodeOptions {
                    special_tokens: SpecialTokenParsing::AsText,
                    added: AddedTokens::None,
                },
            )
            .map_err(|error| refused(format!("the text is refused: {error:?}")))?;
        let vocabulary = self.tokenizer.vocabulary();
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if !self.multichar.contains(&id) {
                out.push(id);
                continue;
            }
            let spelling = vocabulary
                .token_spelling(id)
                .ok()
                .and_then(|bytes| std::str::from_utf8(bytes).ok())
                .unwrap_or_default();
            let mut buffer = [0u8; 4];
            for character in spelling.chars().filter(|c| *c != SENTENCEPIECE_SPACE) {
                let piece = character.encode_utf8(&mut buffer);
                out.push(
                    vocabulary
                        .token_for(piece.as_bytes())
                        .unwrap_or(self.unknown),
                );
            }
        }
        Ok(out)
    }

    /// The shared tokenizer, for a decode or a count.
    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
}

#[cfg(test)]
mod tests {
    use super::VoxTokenizer;

    /// **Upstream's ids for a Polish sentence** (`LlamaTokenizerFast` over the release's `tokenizer.json` with its CJK
    /// split, no beginning token; the reference dumps' `text.pl03-station.s1234`), and a CJK word split into its
    /// characters.
    #[test]
    #[ignore = "reads the voxcpm2-tokenizer release from the engine's model cache"]
    fn voxcpm2_tokenizes_as_upstream() {
        let read = |name: &str| {
            std::fs::read(tenta_test_models::cached(&format!(
                "voxcpm2-tokenizer/{name}"
            )))
            .expect("the release's file")
        };
        let tokenizer = VoxTokenizer::open(&read("tokenizer.json"), &read("tokenizer_config.json"))
            .expect("a tokenizer");
        let ids = tokenizer
            .encode(
                "Pociąg do Krakowa odjeżdża z peronu trzeciego, przy torze drugim, za pięć minut.",
            )
            .expect("ids");
        assert_eq!(
            ids,
            vec![
                1452, 2239, 62333, 59338, 1675, 16358, 1622, 15346, 26425, 14670, 62500, 59332,
                62500, 59324, 2540, 1703, 1350, 59334, 1560, 59398, 1501, 1778, 3128, 59342, 1820,
                12455, 10391, 3846, 4485, 1400, 59342, 55000, 8011, 62214, 61645, 2204, 1403, 72
            ]
        );
        let chinese = tokenizer.encode("你好世界").expect("ids");
        assert!(
            chinese.len() >= 4,
            "every ideograph its own token: {chinese:?}"
        );
    }
}
