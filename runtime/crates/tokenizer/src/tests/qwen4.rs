// =============================================================================
// File: qwen4.rs
// Description: Qwen4-35B-A3B's tokenizer through the release door's tiktoken road, held token for token to the release's own Python tokenizer.
// Example: cargo test --release -p tenta-tokenizer qwen4 -- --ignored
// =============================================================================

//! **The fixture** (`tests/fixtures/qwen4-tiktoken-v1.json`) is the release's own `Qwen4Tokenizer`
//! (`tokenization_qwen4.py` over `tiktoken.model`, loaded by `AutoTokenizer.from_pretrained(.., trust_remote_code=True)`
//! on 2026-12-10): for each text its ids as data (`tokenize_segment(text, allow_special=False)`) and as markup
//! (`allow_special=True`), and for each id list its `decode`. The texts: English, code, Polish, Chinese, Japanese,
//! Korean, Greek, Russian, Arabic, emoji with joiners and flags, whitespace runs, long numbers, special-token
//! spellings, combining marks, a piece the release's merge list reaches differently from its ranks, and an empty text;
//! the decodes: bytes that are no text (U+FFFD where the release's decoder replaces) and special tokens.

use crate::decode::DecodeOptions;
use crate::source::VocabularyLimits;
use crate::tokenizer::{
    AddedTokens, EncodeOptions, SpecialTokenParsing, Tokenizer, TokenizerAlgorithm,
    TokenizerConstruction, TokenizerConstructionPurpose,
};
use tenta_model_formats::{JsonValue, read_hf_json, read_release_tokenizer};

const FIXTURE: &str = include_str!("../../tests/fixtures/qwen4-tiktoken-v1.json");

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

/// **The release's tokenizer, encoded and decoded token for token against its own Python**: every fixture text's
/// ids as data and as markup, and every decode's text, the bytes no text can be read as U+FFFD.
#[test]
#[ignore = "reads the release's tiktoken.model from the test-models directory"]
fn qwen4_release_tokenizer_matches_its_python_token_for_token() {
    let directory = tenta_test_models::path("mlx/Qwen4-35B-A3B-oQ4e-mtp");
    let document =
        read_release_tokenizer(std::path::Path::new(&directory)).expect("the release's tokenizer");
    let mut original = TokenizerConstruction::prepare(
        document,
        TokenizerConstructionPurpose::Tokenizer {
            vocabulary_limits: VocabularyLimits::default(),
        },
    );
    assert!(
        Tokenizer::from_admitted_document(&mut original),
        "the tokenizer opens"
    );
    let tokenizer = original.tokenizer().expect("a tokenizer");
    assert_eq!(tokenizer.algorithm(), TokenizerAlgorithm::Qwen4ByteLevel);
    assert_eq!(tokenizer.token_count(), 248_320);
    assert_eq!(tokenizer.end_of_sequence(), 248_046);
    assert_eq!(tokenizer.contract().chat_format, "qwen4-chat");

    let fixture = read_hf_json(FIXTURE.as_bytes()).expect("the fixture");
    let fixture = fixture.as_object().expect("an object");
    let options = |special_tokens| EncodeOptions {
        special_tokens,
        added: AddedTokens::None,
    };
    let texts = field(fixture, "texts")
        .and_then(JsonValue::as_array)
        .expect("texts");
    for case in texts {
        let case = case.as_object().expect("a case");
        let text = field(case, "text")
            .and_then(JsonValue::as_text)
            .expect("a text");
        let as_text = tokenizer
            .encode(text.as_bytes(), options(SpecialTokenParsing::AsText))
            .expect("an encode");
        assert_eq!(as_text, ids_of(field(case, "ids")), "data ids of {text:?}");
        let as_markers = tokenizer
            .encode(text.as_bytes(), options(SpecialTokenParsing::AsMarkers))
            .expect("an encode");
        assert_eq!(
            as_markers,
            ids_of(field(case, "marker_ids")),
            "markup ids of {text:?}"
        );
        let decoded = tokenizer
            .decode(&as_text, DecodeOptions::verbatim())
            .expect("a decode");
        assert_eq!(decoded, text.as_bytes(), "the round trip of {text:?}");
    }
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
        "{} texts and {} decodes held to the release's Python",
        texts.len(),
        decodes.len()
    );
}
