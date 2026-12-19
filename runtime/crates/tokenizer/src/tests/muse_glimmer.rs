// =============================================================================
// File: muse_glimmer.rs
// Description: Muse Glimmer 1.5 30B's tokenizer (`gpt2` + `inkling2`) read from its GGUF, held token for token to the release's own `tokenizer.json` through Hugging Face `tokenizers`.
// Example: cargo test --release -p tenta-tokenizer muse_glimmer -- --ignored
// =============================================================================

//! **The fixture** (`tests/fixtures/muse-glimmer-tokenizer-v1.json`) is written by
//! `evidence/TF-P02-141/scripts/muse_glimmer_tokenizer_fixture.py`: `tokenizers` 0.23.3 over the release's
//! `tokenizer.json` (`meta-models/Muse-Glimmer-1.5-30B` revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`), each
//! text's ids as data (`encode_special_tokens = True`) and as markup, no special tokens added, and four decodes. The
//! texts hold what GPT-4o's pattern splits on: capitals before small letters in several scripts (llama.cpp gives case to
//! ASCII letters alone there), title-case digraphs, contractions in either case, marks, digits three at a time,
//! slashes after punctuation, whitespace and line-break runs, emoji and the release's special-token spellings.
//!
//! **The release declares `ignore_merges`** (a word the vocabulary holds whole taken whole), and llama.cpp reads it so;
//! the list is merged here as it is for every byte-level vocabulary, because on this vocabulary the two are one answer:
//! `tokenizers` with `ignore_merges` turned off encodes each of the 200,000 ordinary tokens' own text as that one token,
//! as with it on (scanned on 2026-12-19).

use crate::decode::DecodeOptions;
use crate::source::VocabularyLimits;
use crate::tokenizer::{
    AddedTokens, EncodeOptions, SpecialTokenParsing, Tokenizer, TokenizerAlgorithm,
    TokenizerConstruction, TokenizerConstructionOutcome, TokenizerConstructionPurpose,
    TokenizerOpenInput,
};
use tenta_model_formats::{GgufLimits, JsonValue, read_hf_json};

const FIXTURE: &str = include_str!("../../tests/fixtures/muse-glimmer-tokenizer-v1.json");

fn ids_of(value: Option<&JsonValue>) -> Vec<u32> {
    value
        .and_then(JsonValue::as_array)
        .expect("an id list")
        .iter()
        .map(|id| {
            id.as_unsigned()
                .ok()
                .flatten()
                .and_then(|id| u32::try_from(id).ok())
                .expect("an id")
        })
        .collect()
}

fn field<'a>(members: &'a [(String, JsonValue)], key: &str) -> Option<&'a JsonValue> {
    members
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
}

/// **The GGUF's tokenizer, encoded and decoded token for token against the release's own**: every fixture text's ids
/// as data and as markup, the round trip of each, and every decode's text (bytes no text can be read as U+FFFD).
#[test]
#[ignore = "reads the Muse Glimmer GGUF from the test-models directory"]
fn muse_glimmer_tokenizer_matches_the_releases_token_for_token() {
    let path = tenta_test_models::path("muse-glimmer/gguf/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf");
    let mut body = TokenizerConstruction::prepare(
        TokenizerOpenInput::prepare(path.into(), GgufLimits::default()),
        TokenizerConstructionPurpose::Tokenizer {
            vocabulary_limits: VocabularyLimits::default(),
        },
    );
    assert!(
        Tokenizer::open_frozen(&mut body),
        "the tokenizer: {:?}",
        body.refusal()
    );
    let TokenizerConstructionOutcome::TokenizerReady(ready) = body.into_ready() else {
        panic!("the tokenizer did not become ready");
    };
    let tokenizer = ready.tokenizer().expect("the ready tokenizer").clone();
    assert_eq!(tokenizer.algorithm(), TokenizerAlgorithm::Gpt4oByteLevel);
    assert_eq!(tokenizer.token_count(), 202_048);

    let fixture = read_hf_json(FIXTURE.as_bytes()).expect("the fixture");
    let fixture = fixture.as_object().expect("an object");
    let options = |special_tokens| EncodeOptions {
        special_tokens,
        added: AddedTokens::None,
    };
    let texts = field(fixture, "texts")
        .and_then(JsonValue::as_array)
        .expect("texts");
    let mut differing = Vec::new();
    for case in texts {
        let case = case.as_object().expect("a case");
        let text = field(case, "text")
            .and_then(JsonValue::as_text)
            .expect("a text");
        let as_text = tokenizer
            .encode(text.as_bytes(), options(SpecialTokenParsing::AsText))
            .expect("an encode");
        let as_markers = tokenizer
            .encode(text.as_bytes(), options(SpecialTokenParsing::AsMarkers))
            .expect("an encode");
        if as_text != ids_of(field(case, "ids")) || as_markers != ids_of(field(case, "marker_ids"))
        {
            differing.push((text.to_owned(), as_text.clone(), ids_of(field(case, "ids"))));
        }
        let decoded = tokenizer
            .decode(&as_text, DecodeOptions::verbatim())
            .expect("a decode");
        assert_eq!(decoded, text.as_bytes(), "the round trip of {text:?}");
    }
    for (text, ours, theirs) in &differing {
        eprintln!("{text:?}\n  ours   {ours:?}\n  theirs {theirs:?}");
    }
    assert!(differing.is_empty(), "{} texts differ", differing.len());
    let decodes = field(fixture, "decode")
        .and_then(JsonValue::as_array)
        .expect("decodes");
    for case in decodes {
        let case = case.as_object().expect("a case");
        let ids = ids_of(field(case, "ids"));
        let expected = field(case, "text")
            .and_then(JsonValue::as_text)
            .expect("a text");
        let bytes = tokenizer
            .decode(&ids, DecodeOptions::verbatim())
            .expect("a decode");
        assert_eq!(
            String::from_utf8_lossy(&bytes),
            expected,
            "the decode of {ids:?}"
        );
    }
    eprintln!(
        "{} texts and {} decodes held to the release's tokenizer",
        texts.len(),
        decodes.len()
    );
}
