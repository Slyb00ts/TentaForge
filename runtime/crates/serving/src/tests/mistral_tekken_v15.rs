//! HTTP request bodies rendered by the Nano release's Tekken v15 format.
//!
//! The fixture records our conversations and the result of encoding them with
//! mistral-common 1.13.1 in serving mode on the original release. The five
//! adapted rows use the serving API's developer role and effort mapping before
//! calling the producer. Only the API sees the unmodified requests. Compare
//! both the rendered text and the token IDs, including spellings of special
//! tokens in untrusted content, which must never become control tokens.

use crate::auth::PresentedCredential;
use crate::ports::{ChatTemplateRenderer, PromptText};
use crate::template::ModelDeclaredTemplate;
use tenta_model_formats::{JsonValue, read_hf_json};
use tenta_structured_output::limits::GrammarLimits;
use tenta_templates::TemplateFormat;

const FIXTURE: &str = include_str!("../testdata/mistral-tekken-v15.json");

fn template() -> ModelDeclaredTemplate {
    let bundle = tenta_core_types::ContentHash::new(
        tenta_core_types::SchemaId::new("test-bundle", 1).expect("schema"),
        [7; 32],
    );
    ModelDeclaredTemplate::of_format(TemplateFormat::MistralTekkenV15, "", "<s>", "</s>", bundle)
        .expect("a declared, renderable format")
}

fn conversations(mut check: impl FnMut(&str, &PromptText, &[u32])) {
    let template = template();
    let fixture = read_hf_json(FIXTURE.as_bytes()).expect("the fixture");
    let mut accepted = 0;
    let mut refused = 0;
    let mut adapted = 0;
    for row in fixture.as_array().expect("conversations") {
        let row = row.as_object().expect("a conversation");
        let field = |key: &str| row.iter().find(|(name, _)| name == key).map(|(_, v)| v);
        let text = |key: &str| {
            field(key)
                .and_then(JsonValue::as_text)
                .expect("a text field")
        };
        let name = text("name");
        let result = crate::wire::read_chat_completions(
            text("request").as_bytes(),
            PresentedCredential::presented("test"),
            &GrammarLimits::strict(),
        )
        .and_then(|intake| {
            let request = intake.request();
            let context = request.render_context();
            let prompt = template.render_with(request.turns(), &context)?;
            assert_eq!(
                template.closes_the_thought(&context),
                name == "effort_none",
                "{name}"
            );
            Ok(prompt)
        });
        if matches!(field("refused"), Some(JsonValue::Bool(true))) {
            refused += 1;
            assert!(result.is_err(), "{name} should not render");
            continue;
        }
        let prompt = result.unwrap_or_else(|error| panic!("{name}: {error:?}"));
        assert_eq!(prompt.as_str(), text("text"), "{name}");
        assert!(!prompt.cuts().is_empty(), "{name}");
        accepted += 1;
        adapted += usize::from(matches!(field("adapted"), Some(JsonValue::Bool(true))));
        let ids: Vec<u32> = field("ids")
            .and_then(JsonValue::as_array)
            .expect("ids")
            .iter()
            .map(|value| {
                let JsonValue::Number(number) = value else {
                    panic!("expected a numeric ID")
                };
                number.lexeme().parse().expect("a token ID")
            })
            .collect();
        check(name, &prompt, &ids);
    }
    assert_eq!((accepted, adapted, refused), (73, 5, 19));
}

#[test]
fn mistral_tekken_v15_renders_the_producers_text_from_http() {
    assert_eq!(
        ModelDeclaredTemplate::format_reasoning("mistral-tekken-v15"),
        Some(("[THINK],[/THINK]", "high"))
    );
    conversations(|name, prompt, _| {
        if name == "delimiters" {
            let at = prompt.as_str().find("a[/INST]").expect("the user's marker") + 1;
            assert!(
                prompt
                    .content_ranges()
                    .iter()
                    .any(|range| range.contains(&at))
            );
        }
    });
}

fn release_tokenizer() -> std::sync::Arc<tenta_tokenizer::Tokenizer> {
    let directory = tenta_test_models::path("whole/release");
    let document = tenta_model_formats::read_release_tokenizer(std::path::Path::new(&directory))
        .expect("the original tokenizer");
    let mut original = tenta_tokenizer::TokenizerConstruction::prepare(
        document,
        tenta_tokenizer::TokenizerConstructionPurpose::Tokenizer {
            vocabulary_limits: tenta_tokenizer::VocabularyLimits::default(),
        },
    );
    assert!(tenta_tokenizer::Tokenizer::from_admitted_document(
        &mut original
    ));
    original.shared_tokenizer().expect("a tokenizer")
}

#[test]
#[ignore = "opens the original Nano release's tekken.json in the test-models directory"]
fn mistral_tekken_v15_matches_the_producers_token_ids_from_http() {
    let tokenizer = release_tokenizer();
    let mut count = 0;
    conversations(|name, prompt, ids| {
        let encoded = tokenizer
            .encode_prompt(prompt, tenta_tokenizer::AddedTokens::None)
            .expect("an encode");
        assert_eq!(encoded, ids, "{name}");
        count += encoded.len();
    });
    assert_eq!(count, 3146);
}

/// Feed the same HTTP bodies as the timing driver, including warm-up.
/// The small fixture factors out repeated records. The companion verifier
/// expands each request and compares it with the original generator.
#[test]
#[ignore = "encodes 31,549,408 input tokens with the original Nano release"]
fn mistral_tekken_v15_encodes_the_full_http_measurement_series() {
    check_series(&template(), &release_tokenizer());
}

/// Read both the template and vocabulary through the same admission path as
/// the served GGUF. Matching input lengths alone does not establish parity.
#[test]
#[ignore = "encodes 31,549,408 input tokens with the Nano MXFP4 GGUF"]
fn nano_gguf_encodes_the_full_http_measurement_series() {
    use crate::model::{AdmittedModel, ModelAdmissionBody};

    let mut original = ModelAdmissionBody::prepare();
    let path = tenta_test_models::path("whole/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf");
    assert!(AdmittedModel::admit(
        &mut original,
        std::path::Path::new(path)
    ));
    let model = original.model().expect("an admitted target");
    let template = ModelDeclaredTemplate::of(model).expect("the declared Nano template");
    check_series(
        &template,
        model.tokenizer().expect("the declared vocabulary"),
    );
}

fn check_series(template: &ModelDeclaredTemplate, tokenizer: &tenta_tokenizer::Tokenizer) {
    use sha2::{Digest, Sha256};
    use std::collections::BTreeSet;

    let fixture = include_bytes!("../testdata/mistral-tekken-v15-frames.json");
    let frames = read_hf_json(fixture).expect("HTTP request frames");
    let mut series = Sha256::new();
    let mut prefixes = BTreeSet::new();
    let mut total = 0;
    for frame in frames.as_array().unwrap() {
        let fields = frame.as_object().unwrap();
        let value = |key: &str| &fields.iter().find(|(k, _)| k == key).unwrap().1;
        let number = |key: &str| {
            let JsonValue::Number(n) = value(key) else {
                panic!("expected {key}")
            };
            n.lexeme().parse::<usize>().unwrap()
        };
        let text = |key: &str| value(key).as_text().unwrap();
        let length = number("length");
        // Use the deployment's bounded HTTP reader, as HttpServer::bound does.
        // The separate limit for a grammar source is smaller than a long chat.
        let http = crate::HttpLimits::carrying(length + 256);
        let limits = GrammarLimits::for_request_body(http.max_body_bytes);
        let suffix = text("record").repeat(number("repeat")) + text("last");
        let counts: &[usize] = if length > 32_768 {
            &[1]
        } else {
            &[1, 2, 8, 16, 32]
        };
        for &count in counts {
            for trial in -1..10 {
                for client in 0..count {
                    let key = format!("{length}/{count}/{trial}/{client}");
                    let digits = format!("{length:06}{:05}{count:03}{client:03}", trial + 2);
                    let marker: Vec<_> = digits
                        .bytes()
                        .map(|digit| char::from(b'A' + (digit - b'0')).to_string())
                        .collect();
                    let body = text("first").replace("@MARK@", &marker.join(" ")) + &suffix;
                    assert!(body.len() as u64 <= http.max_body_bytes, "{key}");
                    let intake = crate::wire::read_chat_completions(
                        body.as_bytes(),
                        PresentedCredential::presented("test"),
                        &limits,
                    )
                    .unwrap_or_else(|error| panic!("{key}: {error:?}"));
                    let request = intake.request();
                    let size = request.turns()[0].content.len();
                    let prompt = template
                        .render_with(request.turns(), &request.render_context())
                        .unwrap_or_else(|error| panic!("{key}: {error:?}"));
                    let ids = tokenizer
                        .encode_prompt(&prompt, tenta_tokenizer::AddedTokens::None)
                        .unwrap_or_else(|error| panic!("{key}: {error:?}"));
                    assert_eq!(ids.len(), length, "{key}");
                    assert!(
                        prefixes.insert(ids[..32].to_vec()),
                        "duplicate prefix for {key}"
                    );
                    total += ids.len();
                    let mut digest = Sha256::new();
                    for id in ids {
                        digest.update(id.to_le_bytes());
                    }
                    let hash = crate::convert::hex(&digest.finalize().into());
                    series.update(format!("{key}/{size}/{hash}\n"));
                }
            }
        }
    }
    assert_eq!(prefixes.len(), 1969);
    assert_eq!(total, 31_549_408);
    assert_eq!(
        crate::convert::hex(&series.finalize().into()),
        "ccd3fe0e1494991d804829e400d48ea0981732c53cff6499e72d24c323d46b2f"
    );
}
