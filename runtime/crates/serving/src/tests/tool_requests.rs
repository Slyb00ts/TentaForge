// =============================================================================
// File: tests/tool_requests.rs
// Description: A request with every shape of tool declaration, a turn that called two tools and their answers, rendered by
//              each served family's own template as llama.cpp renders it.
// Example: cargo test -p tenta-serving --features fixture tool_requests
// =============================================================================

//! `testdata/tool-request-v1.json` holds the messages (a turn of two calls, their results, an answer and a question), the
//! tools (required names, an enumeration, a nested object, an array of objects, a nullable flag, one of no parameters),
//! `bare_tools` whose declarations leave out what a client may leave out (a description, a property's `type`) or write in
//! another shape (`anyOf`, a list of types, `additionalProperties: false`), and what llama.cpp `8f3abefc7`'s
//! `/apply-template` writes for each of [`CONVERSATIONS`] with each template, thinking off where the template's own
//! default has it off.
//!
//! A template a model's file declares and this repository does not carry is read from the file, by an ignored test.

use crate::error::ServingResult;
use crate::fixture::{MODEL, SECRET};
use crate::gather::{GatherLimits, GatheredBytes, MAX_GATHERED_BYTES};
use crate::gathered_prompt::PromptMakers;
use crate::http::HttpLimits;
use crate::model::{AdmittedModel, ModelAdmissionBody};
use crate::ports::ChatTemplateRenderer;
use crate::request::ServingRequest;
use crate::server::HttpServer;
use crate::template::ModelDeclaredTemplate;
use std::time::Duration;
use tenta_core_types::ContentHash;
use tenta_structured_output::json::{JsonValue, parse_json};
use tenta_structured_output::limits::GrammarLimits;

const REQUEST: &str = include_str!("../testdata/tool-request-v1.json");

/// The templates this repository carries: a name, the text, the begin and the end token's spelling.
const CARRIED: [(&str, &str, &str, &str); 6] = [
    (
        "olmoe",
        include_str!("../testdata/olmoe-1b-7b-0924-instruct.chat_template.jinja"),
        "<|endoftext|>",
        "<|endoftext|>",
    ),
    (
        "qwen3.5-0.8b",
        include_str!("../testdata/qwen3.5-0.8b.chat_template.jinja"),
        "",
        "<|im_end|>",
    ),
    (
        "bielik-7b",
        include_str!("../testdata/bielik-7b.chat_template.jinja"),
        "<s>",
        "<|im_end|>",
    ),
    (
        "qwen3.8-27b",
        include_str!("../testdata/qwen3.8-27b.chat_template.jinja"),
        "",
        "<|im_end|>",
    ),
    (
        "qwen4-35b-a3b",
        include_str!("../testdata/qwen4-35b-a3b.chat_template.jinja"),
        "",
        "<|im_end|>",
    ),
    (
        "muse-glimmer-1.5-30b",
        include_str!("../testdata/muse-glimmer-1.5-30b.chat_template.jinja"),
        "<|begin_of_text|>",
        "<|eot|>",
    ),
];

/// Each conversation by its renderings' name: the messages it takes of the seven, and the tools it declares.
const CONVERSATIONS: [(&str, usize, &str); 3] = [
    ("answered", 7, "tools"),
    ("calling", 5, "tools"),
    ("asked", 2, "bare_tools"),
];

fn document() -> JsonValue {
    parse_json(REQUEST, &GrammarLimits::strict()).expect("the pinned request")
}

/// The request a client sends for the first `turns` messages and `tools`, read off its bytes as a server reads it.
fn asking(template: &str, turns: usize, tools: &str) -> ServingRequest {
    let document = document();
    let member = |name| document.get(name).unwrap_or_else(|| panic!("{name}"));
    let messages = member("messages").as_array().expect("messages");
    let messages = JsonValue::Array(messages[..turns].to_vec()).to_compact_json();
    let tools = member(tools).to_compact_json();
    // the one template that writes the day
    let day = if template.starts_with("muse-glimmer") {
        r#","chat_template_kwargs":{"current_date":"2026-01-02"}"#
    } else {
        ""
    };
    carried(&format!(
        r#"{{"model":"{MODEL}","messages":{messages},"tools":{tools}{day}}}"#
    ))
    .expect("a request")
}

/// The request a server reads off the bytes a client sends for `body`.
fn carried(body: &str) -> ServingResult<ServingRequest> {
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {SECRET}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let server = HttpServer::bound("127.0.0.1:0", HttpLimits::strict()).expect("a listener");
    let limits = GatherLimits::of(&server, Duration::from_secs(5));
    let budget = GatheredBytes::new(MAX_GATHERED_BYTES);
    crate::server::read_carried(request.as_bytes(), &limits, &PromptMakers::none(), &budget)
        .expect("the whole request")
        .into_request()
}

fn rendered(template: &ModelDeclaredTemplate, request: &ServingRequest) -> ServingResult<String> {
    let prompt = template.render_with(request.turns(), &request.render_context())?;
    Ok(prompt.as_str().to_owned())
}

/// Where `template` renders a conversation otherwise than llama.cpp does.
fn differences(name: &str, template: &ModelDeclaredTemplate) -> Vec<String> {
    let document = document();
    let expected = document.get("rendered").and_then(|all| all.get(name));
    let expected = expected.unwrap_or_else(|| panic!("no rendering of {name}"));
    let differs = |(conversation, turns, tools): (&str, usize, &str)| {
        let expected = expected.get(conversation).and_then(JsonValue::as_str);
        let expected = expected.unwrap_or_else(|| panic!("no {conversation} of {name}"));
        match rendered(template, &asking(name, turns, tools)) {
            Ok(own) if own == expected => None,
            Ok(own) => Some(format!(
                "{name}, {conversation}:\n{own}\n--- expected\n{expected}"
            )),
            Err(refusal) => Some(format!("{name}, {conversation}: {refusal}")),
        }
    };
    CONVERSATIONS.into_iter().filter_map(differs).collect()
}

fn bundle() -> ContentHash {
    let schema = tenta_core_types::SchemaId::new("test-bundle", 1).expect("schema");
    ContentHash::new(schema, [7; 32])
}

/// **Each template renders the tools a client declares, and the calls and results that follow, as llama.cpp does**; one
/// that never reads tools refuses them by name. Gemma 4's template refused every function with a `required` list until
/// 2026-12-25 (`{{- ',' if not loop.last -}}`, an `if` without its `else`) and every one without a description, and a
/// decimal among a call's arguments was written as text.
///
/// **Mutations.** Carry a decimal as text, or hand a declaration on as the client wrote it: a conversation of every
/// template here fails.
#[test]
fn every_template_renders_a_full_tool_request_as_llama_cpp() {
    let mut differences_met = Vec::new();
    for (name, source, begin, end) in CARRIED {
        let template = ModelDeclaredTemplate::from_source(source, begin, end, bundle())
            .unwrap_or_else(|refusal| panic!("{name}: {refusal}"));
        if ["olmoe", "bielik-7b"].contains(&name) {
            let refusal = rendered(&template, &asking(name, 7, "tools")).expect_err(name);
            let refusal = refusal.to_string();
            assert!(refusal.contains("has no tool support"), "{name}: {refusal}");
        } else {
            differences_met.extend(differences(name, &template));
        }
    }
    assert!(
        differences_met.is_empty(),
        "{}",
        differences_met.join("\n\n")
    );
}

/// [`every_template_renders_a_full_tool_request_as_llama_cpp`], for the templates read from their models' files.
#[test]
#[ignore = "reads two files of Gemma 4 and two of NemoChonk Nano from <test models>"]
fn the_templates_of_model_files_render_a_full_tool_request_as_llama_cpp() {
    let mut differences_met = Vec::new();
    for (name, path) in [
        ("gemma-4-e2b", "bench/gemma-4-E2B_q4_0-it.gguf"),
        ("gemma-4-31b", "bench/gemma-4-31B_q4_0-it.gguf"),
        (
            "nemochonk-nano",
            "whole/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
        ),
        (
            "nemochonk-nano-ud",
            "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf",
        ),
    ] {
        let mut original = ModelAdmissionBody::prepare();
        let path = std::path::Path::new(tenta_test_models::path(path));
        assert!(AdmittedModel::admit(&mut original, path), "{name}");
        let model = original.model().expect("admitted");
        let template = ModelDeclaredTemplate::of(model).expect("the file's template");
        differences_met.extend(differences(name, &template));
    }
    assert!(
        differences_met.is_empty(),
        "{}",
        differences_met.join("\n\n")
    );
}
