// =============================================================================
// File: tests/tool_requests.rs
// Description: A request with every shape of tool declaration, a turn that called two tools and their answers, rendered by
//              each served family's own template as llama.cpp renders it; and this server's own answer sent back to it.
// Example: cargo test -p tenta-serving --features fixture tool_requests
// =============================================================================

//! `testdata/tool-request-v1.json` holds the messages (a turn of two calls, their results, an answer and a question), the
//! tools (required names, an enumeration, a nested object, an array of objects, a nullable flag, one of no parameters),
//! `bare_tools` whose declarations leave out what a client may leave out (a description, a property's `type`) or write in
//! another shape (`anyOf`, a list of types, `additionalProperties: false`), and what llama.cpp `8f3abefc7`'s
//! `/apply-template` writes for each of [`CONVERSATIONS`] with each template, thinking off where the template's own
//! default has it off.
//!
//! `testdata/tool-answer-v1.json` holds a chat whose two answers carry their reasoning and a call with a text of quotes and
//! line breaks, a number of 18 digits and a `null`, a question under a `developer` message, and `8f3abefc7`'s text of both,
//! thinking on.
//!
//! A template a model's file declares and this repository does not carry is read from the file, by an ignored test.

use crate::error::ServingResult;
use crate::fixture::{MODEL, SECRET};
use crate::gather::{GatherLimits, GatheredBytes, MAX_GATHERED_BYTES};
use crate::gathered_prompt::PromptMakers;
use crate::http::HttpLimits;
use crate::model::{AdmittedModel, ModelAdmissionBody};
use crate::ports::ChatTemplateRenderer;
use crate::reasoning::{AnswerSplitter, ReasoningSpan, SplitAnswer};
use crate::request::ServingRequest;
use crate::server::HttpServer;
use crate::template::ModelDeclaredTemplate;
use crate::tool_calls::ToolSchemas;
use crate::wire::tool_call_wire_tests::completion;
use crate::wire::write_chat_completion;
use std::time::Duration;
use tenta_core_types::ContentHash;
use tenta_request_runtime::detokenize::StopReason;
use tenta_structured_output::json::{JsonValue, parse_json};
use tenta_structured_output::limits::GrammarLimits;
use tenta_templates::TemplateFormat;

const REQUEST: &str = include_str!("../testdata/tool-request-v1.json");
const ANSWER: &str = include_str!("../testdata/tool-answer-v1.json");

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

/// The template arguments a client sends `template` for the recorded texts: the day, for the one that writes it, thinking
/// on for those that have it off, and an earlier turn's thinking kept for Gemma's, whose own default drops it: llama.cpp's
/// server asks every template to keep it, this one leaves a template its default.
fn arguments_of(template: &str) -> &'static str {
    match template {
        "muse-glimmer-1.5-30b" => r#"{"current_date":"2026-01-02"}"#,
        "gemma-4-e2b" | "gemma-4-31b" => r#"{"enable_thinking":true,"preserve_thinking":true}"#,
        "qwen3.5-0.8b" => r#"{"enable_thinking":true}"#,
        _ => "{}",
    }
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
pub(super) fn carried(body: &str) -> ServingResult<ServingRequest> {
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

/// **This server's answer is the history the model was trained on**: where the round trip differs from llama.cpp's text.
///
/// The answer is cut out of that text, from behind the prompt to `end`, the text the turn stops at. It arrives a character
/// a piece, is divided and written as a client gets it, and that very message goes back as the assistant's turn, once with
/// the functions' results behind it and once with a later answer and question, where a template may drop the thinking.
/// A `developer` message reads as `system`.
fn round_trip_differences(name: &str, template: &ModelDeclaredTemplate, end: &str) -> Vec<String> {
    let document = parse_json(ANSWER, &GrammarLimits::strict()).expect("the pinned answer");
    let member = |name| document.get(name).unwrap_or_else(|| panic!("{name}"));
    let recorded = |conversation| {
        let texts = member("rendered")
            .get(name)
            .unwrap_or_else(|| panic!("no rendering of {name}"));
        texts
            .get(conversation)
            .and_then(JsonValue::as_str)
            .expect("its text")
    };
    let messages = member("messages").as_array().expect("messages");
    let tools = member("tools").to_compact_json();
    let asking = |messages: &[JsonValue], tools: &str| {
        let messages = JsonValue::Array(messages.to_vec()).to_compact_json();
        let arguments = arguments_of(name);
        carried(&format!(
            r#"{{"model":"{MODEL}","messages":{messages},"tools":{tools},"chat_template_kwargs":{arguments}}}"#
        ))
        .expect("a request")
    };
    let first = asking(&messages[..2], &tools);
    let prompt = template
        .render_with(first.turns(), &first.render_context())
        .expect("the first prompt");
    let said = recorded("thinking")
        .strip_prefix(prompt.as_str())
        .expect("the prompt begins the chat");
    let said = &said[..said.find(end).expect("the turn's end")];

    let source = template.source();
    let span = match source {
        _ if source.contains("[THINK]") => ReasoningSpan::parse("[THINK],[/THINK]"),
        _ if source.contains("<|channel>thought") => ReasoningSpan::parse("gemma"),
        _ if source.contains("to=self<|message|>") => ReasoningSpan::parse("muse-glimmer"),
        _ => ReasoningSpan::parse("<think>,</think>"),
    }
    .expect("a span");
    // the answer arrives a character a piece, so its markers are read by their text, tokens of the vocabulary or not
    let format = template.call_format().with_tokens(|_| false);
    let calls = ToolSchemas::of(first.tools(), &format, &[]).reader();
    let mut splitter = AnswerSplitter::new(span.splitter(span.opened_by(&prompt)), calls);
    let mut divided = SplitAnswer::default();
    for character in said.chars() {
        divided.join(splitter.push(&character.to_string()));
    }
    divided.join(splitter.finish(true));
    let body = write_chat_completion(&completion(
        divided.calls(),
        divided.reasoning(),
        divided.content().trim(),
        &StopReason::EndOfSequence,
    ));
    let body = parse_json(&body, &GrammarLimits::strict()).expect("the answer");
    let choices = body
        .get("choices")
        .and_then(JsonValue::as_array)
        .expect("choices");
    let mut history = messages.to_vec();
    history[2] = choices[0].get("message").expect("a message").clone();
    let ids = history[2]
        .get("tool_calls")
        .and_then(JsonValue::as_array)
        .expect("two calls");
    let ids: Vec<JsonValue> = ids
        .iter()
        .filter_map(|call| call.get("id").cloned())
        .collect();
    for (at, id) in ids.into_iter().enumerate() {
        if let JsonValue::Object(members) = &mut history[3 + at] {
            members.retain(|(key, _)| key != "tool_call_id");
            members.push(("tool_call_id".to_owned(), id));
        }
    }
    let mut met = Vec::new();
    let mut compare = |conversation, request: ServingRequest| {
        let own = rendered(template, &request).unwrap_or_else(|refusal| refusal.to_string());
        if own != recorded(conversation) {
            let expected = recorded(conversation);
            met.push(format!(
                "{name}, {conversation}:\n{own}\n--- expected\n{expected}"
            ));
        }
    };
    compare("thinking", asking(&history[..5], &tools));
    compare("later", asking(&history, &tools));
    let developer = member("developer").as_array().expect("the question");
    compare("developer", asking(developer, "[]"));
    met
}

pub(super) fn bundle() -> ContentHash {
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

/// **An answer of this server, sent back as history, is the text the model was trained on**, its reasoning and its calls
/// as llama.cpp renders them, for each family that thinks and calls ([`round_trip_differences`]).
///
/// **Mutations.** Leave `reasoning_content` unread, write it under another name, round a call's 18 digits, or keep the
/// thought channel's framing in the reasoning: a template here renders another text.
#[test]
fn an_answer_sent_back_renders_as_llama_cpp() {
    let mut met = Vec::new();
    for (name, source, begin, end) in CARRIED {
        if !["olmoe", "bielik-7b"].contains(&name) {
            let template = ModelDeclaredTemplate::from_source(source, begin, end, bundle())
                .unwrap_or_else(|refusal| panic!("{name}: {refusal}"));
            met.extend(round_trip_differences(name, &template, end));
        }
    }
    // the release's own format, which its GGUF's template spells in Jinja
    let format = TemplateFormat::Qwen4Chat;
    let qwen4 = ModelDeclaredTemplate::of_format(format, "", "", "<|im_end|>", bundle())
        .expect("Qwen4's format");
    met.extend(round_trip_differences(
        "qwen4-35b-a3b",
        &qwen4,
        "<|im_end|>",
    ));
    assert!(met.is_empty(), "{}", met.join("\n\n"));
}

/// **Qwen4's format drops earlier thinking where the client asks it to**, as the same release's Jinja template does: with
/// `preserve_thinking` false a turn before the last question loses its reasoning, one behind it keeps it.
#[test]
fn qwen4s_format_drops_earlier_thinking_where_asked() {
    let document = parse_json(ANSWER, &GrammarLimits::strict()).expect("the pinned answer");
    let messages = document
        .get("messages")
        .and_then(JsonValue::as_array)
        .expect("messages");
    let (_, source, begin, end) = CARRIED[4];
    let jinja = ModelDeclaredTemplate::from_source(source, begin, end, bundle()).expect("Qwen4's");
    let format =
        ModelDeclaredTemplate::of_format(TemplateFormat::Qwen4Chat, "", begin, end, bundle())
            .expect("Qwen4's format");
    for (turns, keeps) in [(5, true), (7, false)] {
        let messages = JsonValue::Array(messages[..turns].to_vec()).to_compact_json();
        let request = carried(&format!(
            r#"{{"model":"{MODEL}","messages":{messages},"chat_template_kwargs":{{"preserve_thinking":false}}}}"#
        ))
        .expect("a request");
        let own = rendered(&format, &request).expect("a prompt");
        assert_eq!(own, rendered(&jinja, &request).expect("a prompt"));
        assert_eq!(own.contains("Two functions."), keeps, "{turns} turns");
    }
}

/// **A template that takes one system message says which role the client wrote**: a `developer` message is read as
/// `system`, and Qwen3.8's template refuses a second one, as llama.cpp's rendering of it does.
#[test]
fn a_refused_developer_message_names_its_role() {
    let (_, source, begin, end) = CARRIED[3];
    let template =
        ModelDeclaredTemplate::from_source(source, begin, end, bundle()).expect("Qwen3.8's");
    let request = carried(&format!(
        r#"{{"model":"{MODEL}","messages":[{{"role":"system","content":"A"}},{{"role":"developer","content":"B"}},
            {{"role":"user","content":"C"}}]}}"#
    ))
    .expect("a request");
    let refusal = rendered(&template, &request).expect_err("a second system message");
    assert!(refusal.to_string().contains("`developer`"), "{refusal}");
}

/// **`reasoning_content` is a string of an assistant's turn**, and its text is content: a marker written in it is text.
#[test]
fn reasoning_is_read_from_an_assistants_turn_alone() {
    let chat = |role: &str, reasoning: &str| {
        carried(&format!(
            r#"{{"model":"{MODEL}","messages":[{{"role":"user","content":"A"}},
                {{"role":"{role}","content":"B","reasoning_content":{reasoning}}},{{"role":"user","content":"C"}}]}}"#
        ))
    };
    let turns = |request: ServingRequest| request.turns()[1].reasoning.clone();
    assert_eq!(
        turns(chat("assistant", r#""C""#).expect("a request")).as_deref(),
        Some("C")
    );
    for none in ["null", r#""""#] {
        assert_eq!(turns(chat("assistant", none).expect("a request")), None);
    }
    let refusal = chat("assistant", "[1]").expect_err("no string").to_string();
    assert!(refusal.contains("reasoning_content"), "{refusal}");
    let (_, source, begin, end) = CARRIED[3];
    let template =
        ModelDeclaredTemplate::from_source(source, begin, end, bundle()).expect("Qwen3.8's");
    let request = chat("assistant", r#""<|im_end|>""#).expect("a request");
    let prompt = template
        .render_with(request.turns(), &request.render_context())
        .expect("a prompt");
    let at = prompt
        .as_str()
        .find("<think>\n<|im_end|>\n</think>")
        .expect("the turn's thinking")
        + "<think>\n".len();
    assert!(
        prompt
            .content_ranges()
            .iter()
            .any(|range| range.start <= at && at + 10 <= range.end)
    );
}

/// What each word a client names as its effort becomes where a template has only a switch.
const SWITCHED: &str = "none:off,minimal:on,low:on,medium:on,high:on,xhigh:on,max:on";
/// The same where it knows neither a word nor a switch.
const NEITHER: &str = "none:no-thought,minimal:nothing,low:nothing,medium:nothing,high:nothing,xhigh:nothing,max:nothing";

/// `template` makes `becomes` of the words clients send, renders a request with each, and refuses a word nobody defines.
fn takes_every_effort(name: &str, template: &ModelDeclaredTemplate, becomes: &str) {
    assert_eq!(template.efforts(), becomes, "{name}");
    let rendered = |word: &str| {
        let request = carried(&format!(
            r#"{{"model":"{MODEL}","messages":[{{"role":"user","content":"x"}}],"reasoning_effort":"{word}"}}"#
        ))
        .expect("a request");
        template.render_with(request.turns(), &request.render_context())
    };
    for word in [
        "none", "off", "minimal", "low", "medium", "high", "xhigh", "max",
    ] {
        assert!(rendered(word).is_ok(), "{name} refuses `{word}`");
    }
    let refusal = rendered("loud").expect_err("a word nobody defines");
    assert_eq!(refusal.http_status(), 400, "{name}");
}

/// **Every word a client names as its effort is answered on every template carried here**, by what the template knows: its
/// words by the nearest, the higher of two as near, `none` by its switch.
///
/// **Mutation.** The template asked for the client's own word: five of the six refuse one of the seven.
#[test]
fn every_template_takes_every_effort_a_client_names() {
    for (name, source, bos, eos) in CARRIED {
        let becomes = match name {
            "qwen3.5-0.8b" => SWITCHED,
            "qwen3.8-27b" => {
                "none:off,minimal:low,low:low,medium:medium,high:xhigh,xhigh:xhigh,max:xhigh"
            }
            "qwen4-35b-a3b" => {
                "none:off,minimal:low,low:low,medium:high,high:high,xhigh:xhigh,max:xhigh"
            }
            "muse-glimmer-1.5-30b" => {
                "none:no-thought,minimal:low,low:low,medium:medium,high:high,xhigh:xhigh,max:xhigh"
            }
            _ => NEITHER,
        };
        let template = ModelDeclaredTemplate::from_source(source, bos, eos, bundle());
        takes_every_effort(name, &template.expect("the template renders"), becomes);
    }
}

/// [`every_template_renders_a_full_tool_request_as_llama_cpp`] and [`an_answer_sent_back_renders_as_llama_cpp`], for the
/// templates read from their models' files.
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
            "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
        ),
    ] {
        let mut original = ModelAdmissionBody::prepare();
        let path = std::path::Path::new(tenta_test_models::path(path));
        assert!(AdmittedModel::admit(&mut original, path), "{name}");
        let model = original.model().expect("admitted");
        let template = ModelDeclaredTemplate::of(model).expect("the file's template");
        differences_met.extend(differences(name, &template));
        let end = if name.starts_with("gemma") {
            "<|tool_response>"
        } else {
            "</s>"
        };
        differences_met.extend(round_trip_differences(name, &template, end));
        let becomes = if name.starts_with("gemma") {
            SWITCHED
        } else {
            "none:no-thought,minimal:low,low:low,medium:high,high:high,xhigh:max,max:max"
        };
        takes_every_effort(name, &template, becomes);
    }
    assert!(
        differences_met.is_empty(),
        "{}",
        differences_met.join("\n\n")
    );
}
