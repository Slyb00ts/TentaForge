// =============================================================================
// File: tekken.rs
// Description: Compare ordinary Tekken v15 IDs against the upstream byte ranks.
// Example: cargo test -p tenta-tokenizer tekken -- --ignored
// =============================================================================

use crate::{
    AddedTokens, DecodeOptions, EncodeOptions, SpecialTokenParsing, Tokenizer,
    TokenizerConstruction, TokenizerConstructionPurpose, TokenizerOpenInput, VocabularyLimits,
};
use tenta_model_formats::{GgufLimits, read_hf_json, read_release_tokenizer, vocabulary_digest};

#[test]
#[ignore = "reads the Nano Preview GGUF vocabulary"]
fn tekken_ordinary_ids_match_the_upstream_byte_ranks() {
    let path = tenta_test_models::path("nemochonk/target.gguf");
    let mut source = TokenizerConstruction::prepare(
        TokenizerOpenInput::prepare(path.into(), GgufLimits::default()),
        TokenizerConstructionPurpose::Tokenizer {
            vocabulary_limits: VocabularyLimits::default(),
        },
    );
    assert!(
        Tokenizer::open_frozen(&mut source),
        "{:?}",
        source.refusal()
    );
    answers_the_upstream_ids(source.tokenizer().unwrap());
}

/// The original release's `tekken.json` gives the ids its GGUF files give, the vocabulary they declare, and a chat
/// format in place of a template.
#[test]
#[ignore = "reads the tokenizer of NemoChonk Nano's original release"]
fn the_original_releases_tokenizer_is_the_files() {
    let release = tenta_test_models::path("whole/release");
    let document = read_release_tokenizer(std::path::Path::new(release)).unwrap();
    let vocabulary = vocabulary_digest(&document).map(|byte| format!("{byte:02x}"));
    // what `tenta-speculative` knows every file of the model by
    assert_eq!(
        vocabulary.concat(),
        "2fc8d80c260b029acb031b49ba5c9d76eeb332476f0cee891ee7bb5fb41f5fa0"
    );
    let mut source = TokenizerConstruction::prepare(
        document,
        TokenizerConstructionPurpose::Tokenizer {
            vocabulary_limits: VocabularyLimits::default(),
        },
    );
    assert!(
        Tokenizer::from_admitted_document(&mut source),
        "{:?}",
        source.refusal()
    );
    let t = source.tokenizer().unwrap();
    assert_eq!(t.contract().chat_format, "mistral-tekken-v15");
    assert_eq!(t.contract().chat_template, "");
    answers_the_upstream_ids(t);
}

fn answers_the_upstream_ids(t: &Tokenizer) {
    assert_eq!(t.token_count(), 262144);
    let options = EncodeOptions {
        special_tokens: SpecialTokenParsing::AsText,
        added: AddedTokens::None,
    };
    let mut count = 0;
    for line in include_str!("../../tests/fixtures/tekken-num3.jsonl").lines() {
        let case = read_hf_json(line.as_bytes()).unwrap();
        let field = |key| {
            &case
                .as_object()
                .unwrap()
                .iter()
                .find(|(k, _)| k == key)
                .unwrap()
                .1
        };
        let input = field("text").as_text().unwrap().as_bytes();
        let ids: Vec<_> = field("ids")
            .as_array()
            .unwrap()
            .iter()
            .map(|id| u32::try_from(id.as_unsigned().unwrap().unwrap()).unwrap())
            .collect();
        let actual = t.encode(input, options).unwrap();
        assert_eq!(actual, ids, "{line}");
        assert_eq!(t.decode(&actual, DecodeOptions::verbatim()).unwrap(), input);
        count += 1;
    }
    assert_eq!(count, 32);

    // These are markup only when the processor supplies them. A literal in
    // user content must not inject a new image or terminate the instruction.
    let markers = "<s>[INST][IMG][IMG_BREAK][IMG_END][/INST]</s>";
    assert_eq!(
        t.encode_prompt(&crate::PromptText::markup(markers), AddedTokens::None)
            .unwrap(),
        [1, 3, 10, 12, 13, 4, 2]
    );
    let literal = t
        .encode_prompt(&crate::PromptText::content(markers), AddedTokens::None)
        .unwrap();
    assert!(literal.iter().all(|&id| id >= 1000));
    assert_eq!(
        t.decode(&literal, DecodeOptions::verbatim()).unwrap(),
        markers.as_bytes()
    );
}
