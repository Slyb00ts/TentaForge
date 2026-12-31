// =============================================================================
// File: wire.rs
// Description: The JSON body of a request, read with the workspace's own bounded reader, and the
//              JSON body of an answer, written by hand.
// Example: let request = read_request(body, &HttpLimits::strict())?;
// =============================================================================

//! There is no JSON library in this workspace and there is not going to be: it has two external
//! crates, `sha2` and `libc`. There is, however, already a bounded, hand-written JSON reader —
//! `tenta_structured_output::json` — written for JSON Schema documents that arrive with a request,
//! to the same rules this body needs: every bound checked before the allocation it describes, a
//! step budget so a legal but pathological document stops inside a declared number, and no
//! `unwrap` and no indexing anywhere in it.
//!
//! So this module reads with that one. A second JSON reader here would be a second set of limits
//! to keep in agreement by hand, which is the shape this tree keeps paying for.
//!
//! **Every field is validated, an unknown variant is a refusal, and — since 2026-08-26 — so is an
//! unknown field.** A `service` this build does not know, a `role` the renderer does not know, a
//! `max_tokens` outside its range: each is a named refusal carrying what was compared, never a
//! value quietly replaced by a default. The sentence used to stop at *variant*, and the gap that
//! left was the larger half: the reader asked for the keys it wanted and never asked what else the
//! object held, so a body carrying `"n": 4` or a misspelled `"max_token"` was answered `200` with
//! an answer that ignored it. [`refuse_fields_this_build_does_not_implement`] closes it for both
//! dialects at once.
//!
//! ## Two dialects
//!
//! This module reads and writes **two** shapes, and [`WireDialect`] names them. The native one is
//! this server's own. The other is the chat-completions shape every client library already speaks,
//! and it exists because an inference engine no client can call is not an inference engine anybody
//! can use. They are two parsers and two writers over one request type and one answer type; there
//! is no second entry, no second composition and no second measurement point behind either of them.
//!
//! The writer is by hand because writing JSON is a hundred lines and reading it safely is a
//! thousand. It escapes what RFC 8259 requires and nothing else.

use crate::auth::PresentedCredential;
use crate::config::ConfigKey;
use crate::entry::ServingAnswer;
use crate::error::{ServingRefusal, ServingResult};
use crate::image_input::{MAX_IMAGES_PER_REQUEST, bytes_of_image_url};
use crate::ports::{PromptTurn, TurnImage};
use crate::request::{ServiceClass, ServingRequest};
use crate::tool_calls::{ForcedCall, written_numbers};
use std::sync::LazyLock;
use tenta_request_runtime::detokenize::StopReason;
use tenta_request_runtime::intake::{GrammarDialect, PromptWindowPolicy, ResponseFormat};
use tenta_structured_output::json::{JsonValue, parse_json};
use tenta_structured_output::limits::GrammarLimits;

/// The names a `window_policy` may take, so a refusal can list them.
///
/// **Computed from the enum, not written beside it (2026-08-25, `TF-P02-024` round 9).** This was
/// a literal `&["full", "truncate-left", "sliding-window"]` while the *accepted* set was already
/// [`PromptWindowPolicy::ALL`] — two lists, one deciding what the server takes and one telling the
/// client what it takes, kept in agreement by hand across a crate boundary. Renaming a variant's
/// `as_str` would have made the refusal advertise, as a known value, the exact string it had just
/// rejected. Now one list answers both questions, and there is nothing to keep in agreement.
static WINDOW_POLICIES: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    PromptWindowPolicy::ALL
        .iter()
        .copied()
        .map(PromptWindowPolicy::as_str)
        .collect()
});

/// Every field the native route reads. A body carrying anything else is refused by name.
///
/// **The list exists because the sentence at the top of this module was false.** It said "every
/// field is validated, and an unknown variant is a refusal", and the second half was true only of
/// *variants* — a `service` this build does not know, a `window_policy` it does not know. A whole
/// *field* it did not know was never looked at: the reader asked for the keys it wanted and never
/// asked what else was in the object. A body carrying `"n": 4`, `"logprobs": true` or a
/// misspelled `"max_token"` was answered `200` with an answer that ignored it, which is the
/// "accepted and ignored" this tree hunts, and which is exactly how a client learns its parameter
/// did nothing: from the bill, or from an answer that is quietly the wrong shape.
const NATIVE_FIELDS: &[&str] = &[
    "service",
    "model",
    "messages",
    "input",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "stop",
    "response_format",
    "window_policy",
];

/// Refuses a body carrying a field this build does not implement, naming it.
///
/// One function for both dialects, so "an unknown field is a refusal" is one rule with one
/// encoding rather than a policy each reader keeps for itself.
///
/// The name in the refusal is the client's own key and nothing else. It is not a probe oracle —
/// the client already knows what it sent — and it is the difference between a `400` a client can
/// act on and a `400` it can only guess at.
fn refuse_fields_this_build_does_not_implement(
    document: &JsonValue,
    implemented: &[&str],
) -> ServingResult<()> {
    let JsonValue::Object(members) = document else {
        return Err(ServingRefusal::RequestFieldWrongType {
            field: "body",
            expected: "an object",
        });
    };
    for (name, _) in members {
        if !implemented.contains(&name.as_str()) {
            return Err(ServingRefusal::RequestFieldNotImplemented {
                field: name.clone(),
            });
        }
    }
    Ok(())
}

/// Reads one request body into the one request type the entry takes.
///
/// The credential arrives separately, from the `Authorization` header, and is never read out of the
/// body: a credential in a body is a credential in every access log that records bodies.
pub fn read_request(
    body: &[u8],
    credential: PresentedCredential,
    limits: &GrammarLimits,
) -> ServingResult<ServingRequest> {
    let text = std::str::from_utf8(body).map_err(|_| ServingRefusal::RequestFieldWrongType {
        field: "body",
        expected: "UTF-8 text",
    })?;
    let document = parse_json(text, limits)?;
    refuse_fields_this_build_does_not_implement(&document, NATIVE_FIELDS)?;

    let service = ServiceClass::parse(required_string(&document, "service")?)?;
    let model = required_string(&document, "model")?.to_owned();

    let mut request = match service {
        ServiceClass::Generation => {
            let turns = read_turns(&document, limits)?;
            ServingRequest::generation(credential, &model, turns)
        }
        ServiceClass::Embedding | ServiceClass::Reranking => {
            let inputs = read_inputs(&document)?;
            ServingRequest::encoder(credential, service, &model, inputs)
        }
        // ADR-0047: a graph request is one canonical binary frame, never JSON numbers. This text
        // grammar refuses the class before reading turns, inputs or generation fields.
        ServiceClass::TensorGraph => {
            return Err(ServingRefusal::RequestFieldWrongType {
                field: "service",
                expected: "a text service; a tensor graph is one canonical binary tensor frame",
            });
        }
    };

    if let Some(value) = document.get("max_tokens") {
        request = request.overriding(ConfigKey::MaxTokens, read_count(value, "max_tokens")?);
    }
    if let Some(value) = document.get("temperature") {
        request = request.overriding(ConfigKey::TemperatureMilli, read_temperature(value)?);
    }
    if let Some(value) = document.get("top_p") {
        request = request.overriding(ConfigKey::TopPMilli, read_milli(value, "top_p", 1.0)?);
    }
    if let Some(value) = document.get("top_k") {
        request = request.overriding(ConfigKey::TopK, read_top_k(value)?);
    }
    if let Some(value) = document.get("seed") {
        request = request.with_seed(read_count(value, "seed")?);
    }
    if let Some(value) = document.get("stop") {
        request = request.with_stop(read_stop(value)?);
    }
    if let Some(value) = document.get("response_format") {
        request = request.with_response_format(read_response_format(value)?);
    }
    if let Some(value) = document.get("window_policy") {
        let Some(named) = value.as_str() else {
            return Err(ServingRefusal::RequestFieldWrongType {
                field: "window_policy",
                expected: "a string",
            });
        };
        let policy = PromptWindowPolicy::ALL
            .iter()
            .copied()
            .find(|policy| policy.as_str() == named)
            .ok_or_else(|| ServingRefusal::RequestFieldUnknownVariant {
                field: "window_policy",
                named: named.to_owned(),
                known: WINDOW_POLICIES
                    .iter()
                    .map(|word| (*word).to_owned())
                    .collect(),
            })?;
        request = request.with_window_policy(policy);
    }
    Ok(request)
}

/// The shapes a `response_format` object may name, for the refusal that lists them.
const RESPONSE_FORMAT_TYPES: &[&str] = &[
    "text",
    "json_object",
    "json_schema",
    "regex",
    "grammar_bnf",
    "grammar_ebnf",
];

/// Reads a `response_format` object into the shape a request declares for its answer.
///
/// **One reader for both dialects**, because it is one field with one meaning and a second copy is
/// how two routes come to disagree about what `json_object` is. The three the chat-completions
/// shape defines — `text`, `json_object`, `json_schema` — are spelled exactly as that shape spells
/// them, including `json_schema.schema` being the document; the three this build adds are named
/// after the forms `tenta-structured-output` compiles and carry their text under `pattern` or
/// `grammar`.
///
/// Nothing here parses the document. An unparseable schema, a pattern past a grammar limit and a
/// grammar nothing satisfies are all refused where the constraint is compiled — against the
/// model's own vocabulary, under the grammar limits — because that is the only place those
/// questions have an answer.
fn read_response_format(value: &JsonValue) -> ServingResult<ResponseFormat> {
    let Some(named) = value.get("type").and_then(JsonValue::as_str) else {
        return Err(ServingRefusal::RequestFieldWrongType {
            field: "response_format",
            expected: "an object with a string \"type\"",
        });
    };
    let text = |field: &'static str, holder: Option<&JsonValue>| -> ServingResult<String> {
        holder.and_then(JsonValue::as_str).map(str::to_owned).ok_or(
            ServingRefusal::RequestFieldWrongType {
                field,
                expected: "a string",
            },
        )
    };
    match named {
        "text" => Ok(ResponseFormat::Text),
        "json_object" => Ok(ResponseFormat::JsonObject),
        // The chat-completions shape nests the document one level down, under a `json_schema`
        // object whose `schema` is the document. Read where that shape puts it, so a client that
        // works against the shape works here.
        "json_schema" => {
            let holder = value
                .get("json_schema")
                .ok_or(ServingRefusal::RequestFieldMissing {
                    field: "response_format.json_schema",
                })?;
            Ok(ResponseFormat::JsonSchema {
                document: text("response_format.json_schema.schema", holder.get("schema"))?,
            })
        }
        "regex" => Ok(ResponseFormat::Regex {
            pattern: text("response_format.pattern", value.get("pattern"))?,
        }),
        "grammar_bnf" => Ok(ResponseFormat::Grammar {
            source: text("response_format.grammar", value.get("grammar"))?,
            syntax: GrammarDialect::Bnf,
        }),
        "grammar_ebnf" => Ok(ResponseFormat::Grammar {
            source: text("response_format.grammar", value.get("grammar"))?,
            syntax: GrammarDialect::Ebnf,
        }),
        other => Err(ServingRefusal::RequestFieldUnknownVariant {
            field: "response_format.type",
            named: other.to_owned(),
            known: RESPONSE_FORMAT_TYPES
                .iter()
                .map(|word| (*word).to_owned())
                .collect(),
        }),
    }
}

fn read_turns(document: &JsonValue, limits: &GrammarLimits) -> ServingResult<Vec<PromptTurn>> {
    let messages = document
        .get("messages")
        .ok_or(ServingRefusal::RequestFieldMissing { field: "messages" })?;
    let Some(entries) = messages.as_array() else {
        return Err(ServingRefusal::RequestFieldWrongType {
            field: "messages",
            expected: "an array of objects",
        });
    };
    if entries.is_empty() {
        return Err(ServingRefusal::RequestFieldMissing { field: "messages" });
    }
    let mut turns = Vec::with_capacity(entries.len());
    // Every call an assistant turn made so far, so a `tool` turn that names only the call it
    // answers (`tool_call_id`, the OpenAI spelling) can be given the function's name.
    let mut known_calls: Vec<(String, String)> = Vec::new();
    let mut image_count = 0_usize;
    for entry in entries {
        let role = entry
            .get("role")
            .and_then(JsonValue::as_str)
            .ok_or(ServingRefusal::RequestFieldMissing { field: "role" })?;
        let calls = match entry.get("tool_calls") {
            None | Some(JsonValue::Null) => Vec::new(),
            Some(value) => read_tool_calls(value, limits)?,
        };
        for call in &calls {
            if !call.id.is_empty() {
                known_calls.push((call.id.clone(), call.name.clone()));
            }
        }
        // An assistant turn that made calls may carry no content at all (`null` or absent).
        let (content, images) =
            if !calls.is_empty() && matches!(entry.get("content"), None | Some(JsonValue::Null)) {
                (String::new(), Vec::new())
            } else {
                read_content(entry)?
            };
        image_count += images.len();
        if image_count > MAX_IMAGES_PER_REQUEST {
            return Err(ServingRefusal::RequestFieldOutOfRange {
                field: "content[].image_url",
                value: image_count as f64,
                lowest: 0.0,
                highest: MAX_IMAGES_PER_REQUEST as f64,
            });
        }
        let mut turn = PromptTurn::of(role, &content);
        turn.images = images;
        turn.tool_calls = calls;
        if role == "assistant" {
            // the name this server's own answers carry a turn's thinking under ([`reasoning_field`])
            turn.reasoning = match entry.get("reasoning_content") {
                None | Some(JsonValue::Null) => None,
                Some(JsonValue::String(text)) => Some(text.clone()).filter(|text| !text.is_empty()),
                Some(_) => {
                    return Err(ServingRefusal::RequestFieldWrongType {
                        field: "messages[].reasoning_content",
                        expected: "a string",
                    });
                }
            };
        }
        if role == "tool" {
            turn.tool_call_id = entry
                .get("tool_call_id")
                .and_then(JsonValue::as_str)
                .map(str::to_owned);
            let by_id = turn
                .tool_call_id
                .as_deref()
                .and_then(|id| known_calls.iter().find(|(known, _)| known == id))
                .map(|(_, name)| name.clone());
            let named = entry
                .get("name")
                .and_then(JsonValue::as_str)
                .map(str::to_owned);
            // A result whose call cannot be found is still a result: the template renders the
            // content and does not read the name.
            turn.tool_name = Some(named.or(by_id).unwrap_or_else(|| "tool".to_owned()));
        }
        turns.push(turn);
    }
    Ok(turns)
}

/// The most functions one request may declare, and the most calls one turn may carry.
const MAX_TOOLS: usize = 128;

/// An assistant turn's `tool_calls`: `[{"id","type":"function","function":{"name","arguments"}}]`,
/// `arguments` being a JSON object serialized to a string (an object is accepted too).
fn read_tool_calls(
    value: &JsonValue,
    limits: &GrammarLimits,
) -> ServingResult<Vec<tenta_templates::ToolCall>> {
    let wrong = |expected| ServingRefusal::RequestFieldWrongType {
        field: "tool_calls",
        expected,
    };
    let Some(entries) = value.as_array() else {
        return Err(wrong("an array of function calls"));
    };
    if entries.len() > MAX_TOOLS {
        return Err(ServingRefusal::RequestFieldOutOfRange {
            field: "tool_calls",
            value: entries.len() as f64,
            lowest: 0.0,
            highest: MAX_TOOLS as f64,
        });
    }
    let mut calls = Vec::with_capacity(entries.len());
    for entry in entries {
        let function = entry
            .get("function")
            .ok_or_else(|| wrong("objects with a `function`"))?;
        let name = function
            .get("name")
            .and_then(JsonValue::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| wrong("calls whose function has a name"))?;
        let arguments = match function.get("arguments") {
            None | Some(JsonValue::Null) => tenta_templates::TemplateData::Map(Vec::new()),
            Some(JsonValue::String(text)) if text.trim().is_empty() => {
                tenta_templates::TemplateData::Map(Vec::new())
            }
            Some(JsonValue::String(text)) => {
                let object = parse_json(text, limits)?;
                numbered_data(&object, &mut written_numbers(text).into_iter())
            }
            Some(object) => template_data(object),
        };
        if !matches!(arguments, tenta_templates::TemplateData::Map(_)) {
            return Err(wrong("calls whose arguments are a JSON object"));
        }
        // An invented ID could alias a later real call and repeat its result.
        let id = match entry.get("id") {
            None | Some(JsonValue::Null) => String::new(),
            Some(value) => value
                .as_str()
                .filter(|id| !id.is_empty())
                .ok_or_else(|| wrong("a nonempty string for a supplied call ID"))?
                .to_owned(),
        };
        calls.push(tenta_templates::ToolCall {
            id,
            name: name.to_owned(),
            arguments,
        });
    }
    Ok(calls)
}

/// A JSON value as the structured value a chat template is given.
fn template_data(value: &JsonValue) -> tenta_templates::TemplateData {
    numbered_data(value, &mut std::iter::empty())
}

/// A declarative chat encoder can include the same schema the sampler enforces.
/// Keep the original order of keys and the written precision of integer values.
pub(crate) fn prompt_schema(
    format: &ResponseFormat,
) -> ServingResult<Option<tenta_templates::TemplateData>> {
    let source = match format {
        ResponseFormat::JsonObject => r#"{"anyOf":[{"type":"object"},{"type":"array"}]}"#,
        ResponseFormat::JsonSchema { document } => document.as_str(),
        _ => return Ok(None),
    };
    let value = parse_json(source, &GrammarLimits::strict())?;
    if !matches!(&value, JsonValue::Object(_)) {
        return Err(ServingRefusal::RequestFieldWrongType {
            field: "response_format.json_schema.schema",
            expected: "a JSON object",
        });
    }
    Ok(Some(numbered_data(
        &value,
        &mut written_numbers(source).into_iter(),
    )))
}

/// [`template_data`], its numbers read off `written`, the document's own spellings in its order, where the text is at
/// hand: the digits of a long identifier in a call's arguments are the client's, past what an `f64` holds, and `16.0`
/// stays a decimal, as `json.dumps` writes it again.
fn numbered_data<'text>(
    value: &JsonValue,
    written: &mut impl Iterator<Item = &'text str>,
) -> tenta_templates::TemplateData {
    use tenta_templates::TemplateData;
    match value {
        JsonValue::Null => TemplateData::Null,
        JsonValue::Bool(flag) => TemplateData::Bool(*flag),
        JsonValue::Number(number) => {
            let whole = value.is_integral() && number.abs() < 9.0e15;
            match written.next() {
                Some(text) if !text.contains(['.', 'e', 'E']) => text.parse().map_or_else(
                    |_| TemplateData::Decimal(text.to_owned()),
                    TemplateData::Integer,
                ),
                Some(_) if whole => TemplateData::Decimal(format!("{number:.1}")),
                None if whole => TemplateData::Integer(*number as i64),
                _ => TemplateData::Decimal(decimal(*number)),
            }
        }
        JsonValue::String(text) => TemplateData::Text(text.clone()),
        JsonValue::Array(items) => {
            let mut list = Vec::with_capacity(items.len());
            for item in items {
                list.push(numbered_data(item, written));
            }
            TemplateData::List(list)
        }
        JsonValue::Object(members) => {
            let mut map = Vec::with_capacity(members.len());
            for (key, item) in members {
                map.push((key.clone(), numbered_data(item, written)));
            }
            TemplateData::Map(map)
        }
    }
}

/// `number` as Python's `json.dumps` writes it: the fewest digits that read back, and an exponent under a ten thousandth.
fn decimal(number: f64) -> String {
    if number.abs() >= 1e-4 {
        return number.to_string();
    }
    let text = format!("{number:e}");
    match text.split_once("e-") {
        Some((digits, exponent)) => format!("{digits}e-{exponent:0>2}"),
        None => text,
    }
}

/// The `tools` of a chat-completions body; none under the `tool_choice` `none`, as if `tools` were absent.
fn read_tools(document: &JsonValue) -> ServingResult<Vec<tenta_templates::TemplateData>> {
    if document.get("tool_choice").and_then(JsonValue::as_str) == Some("none") {
        return Ok(Vec::new());
    }
    let Some(value) = document.get("tools") else {
        return Ok(Vec::new());
    };
    let wrong = |expected| ServingRefusal::RequestFieldWrongType {
        field: "tools",
        expected,
    };
    let Some(entries) = value.as_array() else {
        return Err(wrong("an array of function declarations"));
    };
    if entries.len() > MAX_TOOLS {
        return Err(ServingRefusal::RequestFieldOutOfRange {
            field: "tools",
            value: entries.len() as f64,
            lowest: 0.0,
            highest: MAX_TOOLS as f64,
        });
    }
    let mut tools = Vec::with_capacity(entries.len());
    for entry in entries {
        if entry.get("type").and_then(JsonValue::as_str) != Some("function") {
            return Err(wrong("objects of type \"function\""));
        }
        let function = entry.get("function").filter(|function| {
            let name = function.get("name").and_then(JsonValue::as_str);
            name.is_some_and(|name| !name.is_empty())
        });
        let Some(function) = function else {
            return Err(wrong("declarations whose function has a name"));
        };
        tools.push(declaration(entry, function));
    }
    Ok(tools)
}

/// **The call a chat-completions body demands of its answer**, of the functions `tools` it declares.
///
/// `tool_choice` a declared function's name demands that one and `required` any of them; `auto`, the default, leaves it to
/// the model. The call is made without thinking, and its arguments are the model's own, held to no schema.
/// `parallel_tool_calls: false` ends the answer behind the call demanded; where the model chooses for itself nothing here
/// could hold it to one call, so there the field is refused.
fn read_forced_call(
    document: &JsonValue,
    tools: &[tenta_templates::TemplateData],
) -> ServingResult<Option<ForcedCall>> {
    let alone = match document.get("parallel_tool_calls") {
        None | Some(JsonValue::Null) => false,
        Some(value) => !value
            .as_bool()
            .ok_or(ServingRefusal::RequestFieldWrongType {
                field: "parallel_tool_calls",
                expected: "a boolean",
            })?,
    };
    let word = document.get("tool_choice").map(|choice| match choice {
        JsonValue::Null => Some("auto"),
        choice => choice.as_str(),
    });
    let names = || {
        tools.iter().filter_map(|tool| {
            let name = tool.get("function")?.get("name")?;
            name.as_text().map(str::to_owned)
        })
    };
    let function = match word {
        None | Some(Some("auto" | "none")) => {
            if alone && !tools.is_empty() {
                return Err(ServingRefusal::RequestFieldNotImplemented {
                    field:
                        "parallel_tool_calls (false beside a `tool_choice` that demands no call)"
                            .to_owned(),
                });
            }
            return Ok(None);
        }
        Some(Some("required")) => names().next().filter(|_| tools.len() == 1),
        Some(_) => {
            let named = document
                .get("tool_choice")
                .filter(|choice| choice.get("type").and_then(JsonValue::as_str) == Some("function"))
                .and_then(|choice| choice.get("function")?.get("name")?.as_str())
                .ok_or(ServingRefusal::RequestFieldWrongType {
                    field: "tool_choice",
                    expected: "\"auto\", \"none\", \"required\" or \
                               {\"type\":\"function\",\"function\":{\"name\":\"…\"}}",
                })?;
            if !tools.is_empty() && !names().any(|name| name == named) {
                return Err(ServingRefusal::RequestFieldUnknownVariant {
                    field: "tool_choice",
                    named: named.to_owned(),
                    known: names().collect(),
                });
            }
            Some(named.to_owned())
        }
    };
    if tools.is_empty() {
        return Err(ServingRefusal::RequestFieldNeedsAnother {
            field: "tool_choice",
            needs: "`tools` declares the functions it may name",
        });
    }
    Ok(Some(ForcedCall { function, alone }))
}

/// **A function's declaration as every template is handed it**: its name, its description and its parameters in that
/// order, then what else the client wrote. The last two are the client's to leave out, and a template may read them
/// unasked (Gemma 4's reads the description), so they are empty where they are absent, as llama.cpp hands them on.
fn declaration(entry: &JsonValue, function: &JsonValue) -> tenta_templates::TemplateData {
    use tenta_templates::TemplateData;
    fn beside(value: &JsonValue, named: &[&str]) -> Vec<(String, TemplateData)> {
        let members = value.as_object().unwrap_or_default().iter();
        members
            .filter(|(key, _)| !named.contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), template_data(value)))
            .collect()
    }
    let or = |key, absent| match function.get(key) {
        None | Some(JsonValue::Null) => absent,
        Some(value) => template_data(value),
    };
    let empty = || TemplateData::Text(String::new());
    let mut own = vec![
        ("name".to_owned(), or("name", empty())),
        ("description".to_owned(), or("description", empty())),
        (
            "parameters".to_owned(),
            or("parameters", TemplateData::Map(Vec::new())),
        ),
    ];
    own.extend(beside(function, &["name", "description", "parameters"]));
    let mut whole = vec![
        ("type".to_owned(), TemplateData::Text("function".to_owned())),
        ("function".to_owned(), TemplateData::Map(own)),
    ];
    whole.extend(beside(entry, &["type", "function"]));
    TemplateData::Map(whole)
}

/// `reasoning_effort` and `chat_template_kwargs` as the variables a chat template reads.
fn read_template_variables(
    document: &JsonValue,
) -> ServingResult<Vec<(String, tenta_templates::TemplateData)>> {
    use tenta_templates::TemplateData;
    let mut variables: Vec<(String, TemplateData)> = Vec::new();
    if let Some(kwargs) = document.get("chat_template_kwargs") {
        let Some(members) = kwargs.as_object() else {
            return Err(ServingRefusal::RequestFieldWrongType {
                field: "chat_template_kwargs",
                expected: "an object",
            });
        };
        for (name, value) in members {
            if matches!(value, JsonValue::Array(_) | JsonValue::Object(_)) {
                return Err(ServingRefusal::RequestFieldWrongType {
                    field: "chat_template_kwargs",
                    expected: "an object of strings, booleans and numbers",
                });
            }
            variables.push((name.clone(), template_data(value)));
        }
    }
    if let Some(effort) = document.get("reasoning_effort") {
        let Some(word) = effort.as_str() else {
            return Err(ServingRefusal::RequestFieldWrongType {
                field: "reasoning_effort",
                expected: "a string",
            });
        };
        if variables.iter().any(|(name, _)| name == "reasoning_effort") {
            return Err(ServingRefusal::RequestFieldSpelledTwice {
                field: "reasoning_effort",
                also: "chat_template_kwargs",
            });
        }
        variables.push((
            "reasoning_effort".to_owned(),
            TemplateData::Text(word.to_owned()),
        ));
    }
    Ok(variables)
}

/// One turn's content, in either of the two spellings the shape has.
///
/// A string is the ordinary one. An **array of typed parts** is the other, and it is what a client
/// building a conversation programmatically sends: `[{"type":"text","text":"…"}]`. Both spell the
/// same thing here, so both are read, and the parts are joined in the order they arrived.
///
/// A part of any other type — an image, an audio clip, a file — is a **refusal naming its type**,
/// not a part quietly skipped. This build has no vision and no audio tower; answering a request
/// that carried a picture with an answer that never saw it is the worst of the three possible
/// behaviours, because the client cannot tell it happened.
fn read_content(entry: &JsonValue) -> ServingResult<(String, Vec<TurnImage>)> {
    let content = entry
        .get("content")
        .ok_or(ServingRefusal::RequestFieldMissing { field: "content" })?;
    if let Some(text) = content.as_str() {
        return Ok((text.to_owned(), Vec::new()));
    }
    let Some(parts) = content.as_array() else {
        return Err(ServingRefusal::RequestFieldWrongType {
            field: "content",
            expected: "a string or an array of content parts",
        });
    };
    let mut joined = String::new();
    let mut images = Vec::new();
    for part in parts {
        let kind = part
            .get("type")
            .and_then(JsonValue::as_str)
            .ok_or(ServingRefusal::RequestFieldMissing { field: "type" })?;
        match kind {
            "text" => {
                let text = part
                    .get("text")
                    .and_then(JsonValue::as_str)
                    .ok_or(ServingRefusal::RequestFieldMissing { field: "text" })?;
                joined.push_str(text);
            }
            "image_url" => {
                // `{"image_url":{"url":…}}` is the shape; the bare string is the same thing spelt
                // by clients whose helper flattens it.
                let url = part.get("image_url").and_then(|value| {
                    value
                        .as_str()
                        .or_else(|| value.get("url").and_then(JsonValue::as_str))
                });
                let url = url.ok_or(ServingRefusal::RequestFieldMissing { field: "image_url" })?;
                images.push(TurnImage {
                    offset: joined.len(),
                    bytes: bytes_of_image_url(url)?,
                });
            }
            _ => {
                return Err(ServingRefusal::RequestFieldNotImplemented {
                    field: format!("content[].type={kind}"),
                });
            }
        }
    }
    Ok((joined, images))
}

/// The stop strings of a request, in either of the two spellings the shape has.
///
/// One string or an array of them. Both are read for the same reason both content spellings are:
/// the client did not choose between them arbitrarily, its own helper did, and refusing one of
/// them would refuse half the clients for a difference that means nothing here.
fn read_stop(value: &JsonValue) -> ServingResult<Vec<String>> {
    if let Some(single) = value.as_str() {
        return Ok(vec![single.to_owned()]);
    }
    let Some(entries) = value.as_array() else {
        return Err(ServingRefusal::RequestFieldWrongType {
            field: "stop",
            expected: "a string or an array of strings",
        });
    };
    let mut stop = Vec::with_capacity(entries.len());
    for entry in entries {
        let Some(text) = entry.as_str() else {
            return Err(ServingRefusal::RequestFieldWrongType {
                field: "stop",
                expected: "a string or an array of strings",
            });
        };
        stop.push(text.to_owned());
    }
    Ok(stop)
}

fn read_inputs(document: &JsonValue) -> ServingResult<Vec<String>> {
    let inputs = document
        .get("input")
        .ok_or(ServingRefusal::RequestFieldMissing { field: "input" })?;
    let Some(entries) = inputs.as_array() else {
        return Err(ServingRefusal::RequestFieldWrongType {
            field: "input",
            expected: "an array of strings",
        });
    };
    if entries.is_empty() {
        return Err(ServingRefusal::RequestFieldMissing { field: "input" });
    }
    let mut collected = Vec::with_capacity(entries.len());
    for entry in entries {
        let Some(text) = entry.as_str() else {
            return Err(ServingRefusal::RequestFieldWrongType {
                field: "input",
                expected: "an array of strings",
            });
        };
        collected.push(text.to_owned());
    }
    Ok(collected)
}

fn required_string<'document>(
    document: &'document JsonValue,
    field: &'static str,
) -> ServingResult<&'document str> {
    let value = document
        .get(field)
        .ok_or(ServingRefusal::RequestFieldMissing { field })?;
    value.as_str().ok_or(ServingRefusal::RequestFieldWrongType {
        field,
        expected: "a string",
    })
}

/// A whole, non-negative count. A fractional `max_tokens` is a refusal, not a rounding.
/// **The most tokens a `top_k` may name**: a bound past every vocabulary this build serves.
pub const TOP_K_MOST: u64 = 1 << 20;

/// **A `top_k`** (the OpenAI and vLLM extra field): a whole number; `-1` and `0` are no bound (vLLM's
/// two spellings of it), `1..=TOP_K_MOST` keeps that many of the largest logits. Anything else is
/// refused by name.
fn read_top_k(value: &JsonValue) -> ServingResult<u64> {
    let JsonValue::Number(number) = value else {
        return Err(ServingRefusal::RequestFieldWrongType {
            field: "top_k",
            expected: "a whole number",
        });
    };
    if !value.is_integral() || *number < -1.0 || *number > TOP_K_MOST as f64 {
        return Err(ServingRefusal::RequestFieldOutOfRange {
            field: "top_k",
            value: *number,
            lowest: -1.0,
            highest: TOP_K_MOST as f64,
        });
    }
    // -1 and 0 are both no bound; the guard proves the rest a whole number in range
    Ok(if *number < 0.0 { 0 } else { *number as u64 })
}

fn read_count(value: &JsonValue, field: &'static str) -> ServingResult<u64> {
    let JsonValue::Number(number) = value else {
        return Err(ServingRefusal::RequestFieldWrongType {
            field,
            expected: "a number",
        });
    };
    if !value.is_integral() || *number < 0.0 {
        return Err(ServingRefusal::RequestFieldOutOfRange {
            field,
            value: *number,
            lowest: 0.0,
            highest: u64::MAX as f64,
        });
    }
    // The guard above proves the value is a non-negative whole number inside `f64`'s exact range.
    Ok(*number as u64)
}

/// A non-negative number no greater than `highest`, carried as thousandths so the configuration
/// has one integer type.
///
/// Rounding a fraction to thousandths is a narrowing the caller can see: `0.0005` becomes `0` and
/// the answer changes. It is written down here rather than left implicit, and the range check is
/// against the value the caller sent, not against the rounded one.
///
/// **`highest` is an argument since 2026-08-26, and the reason is a layering one.** It was `1.0`
/// for every field, which is right for a nucleus mass — a probability mass greater than one is not
/// a mass — and wrong for a temperature. The bound here is the one the **shape** defines and nothing
/// else; what a deployment will run is `HardSecurityLimits`' answer, and
/// `OverrideExceedsSecurityLimit` names the limit it compared. `tenta` runs what the shape names
/// ([`TEMPERATURE_MILLI_MOST`]).
/// A request's `temperature`, a JSON number, read by [`temperature_milli`].
fn read_temperature(value: &JsonValue) -> ServingResult<u64> {
    let JsonValue::Number(number) = value else {
        return Err(ServingRefusal::RequestFieldWrongType {
            field: "temperature",
            expected: "a number",
        });
    };
    temperature_milli(*number)
}

/// **A request's temperature in the thousandths `ConfigKey::TemperatureMilli` carries**, the one definition every
/// road reads it by (HTTP's `temperature`, `tenta run`'s `--temperature`): a finite number from 0 to
/// [`TEMPERATURE_CEILING`], rounded to the thousandth. **Zero is the greedy pick**
/// (`SamplingProgram::is_greedy`, OpenAI's meaning of `temperature: 0`), whatever the model file's
/// `general.sampling.*` defaults name; a negative, non-finite or hotter value is refused by name.
///
/// # Errors
///
/// [`ServingRefusal::RequestFieldOutOfRange`] for a value outside `[0, TEMPERATURE_CEILING]` or not finite.
pub fn temperature_milli(number: f64) -> ServingResult<u64> {
    milli_within(number, "temperature", TEMPERATURE_CEILING)
}

fn read_milli(value: &JsonValue, field: &'static str, highest: f64) -> ServingResult<u64> {
    let JsonValue::Number(number) = value else {
        return Err(ServingRefusal::RequestFieldWrongType {
            field,
            expected: "a number",
        });
    };
    milli_within(*number, field, highest)
}

fn milli_within(number: f64, field: &'static str, highest: f64) -> ServingResult<u64> {
    if !number.is_finite() || number < 0.0 || number > highest {
        return Err(ServingRefusal::RequestFieldOutOfRange {
            field,
            value: number,
            lowest: 0.0,
            highest,
        });
    }
    Ok((number * 1000.0).round() as u64)
}

/// Escapes one string as RFC 8259 requires and nothing more.
pub(crate) fn escape(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            '\u{08}' => escaped.push_str("\\b"),
            '\u{0c}' => escaped.push_str("\\f"),
            other if (other as u32) < 0x20 => {
                escaped.push_str(&format!("\\u{:04x}", other as u32));
            }
            other => escaped.push(other),
        }
    }
    escaped
}

/// **The most bytes [`write_detection`] can write** for a model name of `model_len` bytes and
/// `detections` detections (S4d step 4): a fixed envelope, the name escaped at most six bytes a
/// byte, and per detection a budget of 64 characters for each of twenty numbers plus 256 for
/// their keys and punctuation. Rust's `Display` of a binary32 (shortest round-trip digits, no
/// exponent) is at most 48 characters: measured over all 2³² bit patterns on 2026-10-09, the
/// longest finite value is `-1e-45`, written `-0.` and 44 zeros and `1`. The 64 per number is that
/// 48 with headroom. Reserved before the answer is written.
#[must_use]
pub const fn detection_json_bound(model_len: usize, detections: usize) -> usize {
    4096 + 6 * model_len + detections * (20 * 64 + 256)
}

/// **The `/v1/vision/detect` answer** (S4d step 4, the task-level vision amendment §4): fixed key
/// order, detections in NMS order (score descending, ties in decode order), coordinates in the
/// upright image's pixels, every binary32 value written by Rust's shortest round-trip formatter
/// (no exponent, `+0` written `0`, never NaN or infinity — the profile refuses a non-finite answer
/// before it exists), integers without a fraction. The four `*_wall_us` timings are the only
/// fields that differ between two runs of one image.
///
/// ```text
/// {"object":"vision.detection","model":M,"request":N,"profile":"yunet-v1",
///  "image":{"format":"jpeg","width":W,"height":H,"orientation":1},
///  "detections":[{"score":S,"box":[X1,Y1,X2,Y2],"landmarks":[[X,Y],…]}],
///  "candidates_before_nms":C,"truncated":false,"thresholds":{"score":S,"iou":I},
///  "timings":{"decode_wall_us":…,"preprocess_wall_us":…,"run_wall_us":…,"postprocess_wall_us":…}}
/// ```
///
/// A detection carries `landmarks` (YuNet, SCRFD: `[x, y]`, `null` when absent; YOLO pose:
/// `[x, y, score]`), `class` (YOLOX), or neither.
///
/// # Errors
/// A `fmt::Error` from the string writer, which cannot occur.
pub fn write_detection(
    model: &str,
    request: u64,
    detected: &crate::entry::Detected,
    run_wall: std::time::Duration,
    into: &mut String,
) -> std::fmt::Result {
    use std::fmt::Write as _;
    use tenta_tensor_processors::DetectionPayload;
    let answer = detected.answer();
    let (width, height) = detected.size();
    write!(
        into,
        "{{\"object\":\"vision.detection\",\"model\":\"{}\",\"request\":{request},\"profile\":\"{}\",\
         \"image\":{{\"format\":\"{}\",\"width\":{width},\"height\":{height},\"orientation\":{}}},\
         \"detections\":[",
        escape(model),
        detected.profile().name,
        detected.format().name(),
        detected.orientation(),
    )?;
    for (index, detection) in answer.detections.iter().enumerate() {
        if index > 0 {
            into.push(',');
        }
        let [x1, y1, x2, y2] = detection.bbox;
        write!(
            into,
            "{{\"score\":{},\"box\":[{x1},{y1},{x2},{y2}]",
            detection.score
        )?;
        match &detection.payload {
            DetectionPayload::None => {}
            DetectionPayload::Class(class) => write!(into, ",\"class\":{class}")?,
            DetectionPayload::Keypoints(points) => {
                into.push_str(",\"landmarks\":[");
                for (at, point) in points.iter().enumerate() {
                    if at > 0 {
                        into.push(',');
                    }
                    match point {
                        None => into.push_str("null"),
                        Some(point) => match point.score {
                            Some(score) => write!(into, "[{},{},{score}]", point.x, point.y)?,
                            None => write!(into, "[{},{}]", point.x, point.y)?,
                        },
                    }
                }
                into.push(']');
            }
        }
        into.push('}');
    }
    write!(
        into,
        "],\"candidates_before_nms\":{},\"truncated\":{},\"thresholds\":{{\"score\":{},\"iou\":{}}},\
         \"timings\":{{\"decode_wall_us\":{},\"preprocess_wall_us\":{},\"run_wall_us\":{},\
         \"postprocess_wall_us\":{}}}}}",
        answer.candidates,
        answer.cut > 0,
        answer.thresholds.score(),
        answer.thresholds.iou(),
        detected.decode_wall().as_micros(),
        detected.preprocess_wall().as_micros(),
        run_wall.as_micros(),
        detected.postprocess_wall().as_micros(),
    )
}

/// The answer body for a generation request.
///
/// **No `unfinished_bytes` since the owner's decision of 2026-11-20**: bytes the model produced that can never be text,
/// and a character a run ended in the middle of, are U+FFFD in the text (by substitution of maximal subparts), so the
/// field the body carried for them (TF-P02-024 round 5, the critic panel's C-6) was empty at the end of every stream
/// and is deleted, the native body's and the chat shape's `tentaforge` object's alike.
#[must_use]
pub fn write_generation(
    request: u64,
    reasoning: &str,
    text: &str,
    prompt_tokens: usize,
    generated_tokens: usize,
    trace: &str,
    measurement_point: &str,
) -> String {
    format!(
        "{{\"request\":{request},\"text\":\"{}\"{},\
         \"prompt_tokens\":{prompt_tokens},\"generated_tokens\":{generated_tokens},\
         \"trace\":\"{}\",\"measurement_point\":\"{}\"}}",
        escape(text),
        reasoning_field(reasoning),
        escape(trace),
        escape(measurement_point)
    )
}

/// The body of one streamed fragment: the pair a receiver deduplicates on, and the text.
///
/// **`request` and `sequence` are in it because the outbox rule is defined on them.** Chapter 21.2
/// makes output at-least-once and deduplicated by `(RequestId, OutputSequence)`; a fragment written
/// without them would be a fragment a client could not deduplicate, which is the property the
/// outbox exists to give it. The sequence is repeated in the event stream's own `id:` field, and
/// it is repeated on purpose: a client that reassembles from the JSON alone has it, and so does one
/// that reads the `id:` and never parses a body.
///
/// One line, always: every control character JSON requires escaping is escaped by [`escape`], so
/// the rendered value cannot carry a newline into a `data:` field that a newline would terminate.
#[must_use]
pub fn write_fragment(request: u64, sequence: u64, reasoning: &str, text: &str) -> String {
    format!(
        "{{\"request\":{request},\"sequence\":{sequence},\"text\":\"{}\"{}}}",
        escape(text),
        reasoning_field(reasoning)
    )
}

/// The answer body for an encoder request.
#[must_use]
/// The measurement point is an `Option` because chapter 38.2 has no point defined for it: the
/// field is rendered as `null` rather than dropped, so a client learns that this flow's number has
/// no instrument name instead of learning nothing. See `EncoderAnswer::measurement_point`.
pub fn write_encoder(
    request: u64,
    pooled: &[Vec<f32>],
    scores: &[f32],
    trace: &str,
    measurement_point: Option<&str>,
) -> String {
    let vectors = pooled
        .iter()
        .map(|vector| {
            let values = vector
                .iter()
                .map(|value| format!("{value:.6}"))
                .collect::<Vec<_>>()
                .join(",");
            format!("[{values}]")
        })
        .collect::<Vec<_>>()
        .join(",");
    let rendered_scores = scores
        .iter()
        .map(|score| format!("{score:.6}"))
        .collect::<Vec<_>>()
        .join(",");
    let point = match measurement_point {
        Some(named) => format!("\"{}\"", escape(named)),
        None => "null".to_owned(),
    };
    format!(
        "{{\"request\":{request},\"embeddings\":[{vectors}],\"scores\":[{rendered_scores}],\
         \"trace\":\"{}\",\"measurement_point\":{point}}}",
        escape(trace),
    )
}

/// The answer body for a refusal.
///
/// It carries the public reason and nothing else. The refusal's own message often names a limit or
/// a level, which is exactly what an operator needs and exactly what a client should not be told:
/// the message goes to the audit and the log, and the client gets the class.
///
/// The one exception is a context window exceeded, whose message names the input and the model's
/// window ([`ServingRefusal::context_length_message`], TF-P02-079 review MEDIUM-1): the window is
/// the model's, advertised at start-up, and a client cannot shorten its input without it. The
/// plugin's refusal reason is the other ([`ServingRefusal::plugin_reason_message`], ABI 42).
#[must_use]
pub fn write_refusal(refusal: &ServingRefusal) -> String {
    let message = refusal
        .context_length_message()
        .or_else(|| refusal.pool_message())
        .or_else(|| refusal.plugin_reason_message())
        .unwrap_or_else(|| refusal.public_reason().to_owned());
    let code = refusal
        .machine_code()
        .map_or_else(String::new, |code| format!(",\"code\":\"{code}\""));
    format!(
        "{{\"error\":\"{}\",\"status\":{}{code}}}",
        escape(&message),
        refusal.http_status()
    )
}

// ---------------------------------------------------------------------------
// The chat-completions dialect
// ---------------------------------------------------------------------------

/// Which wire format a request arrived in, and therefore which one its answer is written in.
///
/// **Two dialects, one composition.** This value selects a *reader* and a *writer* and nothing
/// else: both arms of [`crate::server::HttpServer::serve_stream`] build the same
/// [`ServingRequest`], call the same `ServingEntry::serve`, and read the same
/// [`crate::entry::ServingOutcome`]. `ADR-0004` point 1 requires one public entry called by the
/// same code whichever transport the request arrived on; it says nothing about how many shapes that
/// transport may parse, and the property it protects — no second path through admission,
/// tokenization, the scheduler, sampling and detokenization — is unaffected by a second parser
/// that produces the identical request value.
///
/// `the_two_dialects_are_one_composition` proves it against a run rather than against this comment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireDialect {
    /// This server's own shape: `service`, `messages`, and an answer carrying the trace, the
    /// measurement point and the bytes step 21 was still holding.
    Native,
    /// The chat-completions shape every client library already speaks.
    ChatCompletions,
    /// The OpenAI embeddings shape, `POST /v1/embeddings` (TF-P02-079): `model`, `input` as a
    /// string or an array of strings, `dimensions`, `encoding_format`. Like `top_n` below, the
    /// encoding is presentation and travels here, not in the request.
    Embeddings { encoding: EmbeddingEncoding },
    /// The Jina/Cohere rerank shape, `POST /v1/rerank` (TF-P02-079): `model`, `query`,
    /// `documents`, `top_n`. `top_n` travels here rather than in the request, because how many
    /// results the answer lists is presentation and not anything the entry computes.
    Rerank { top_n: Option<u32> },
}

/// **How the embeddings answer writes each vector**, `encoding_format` on the wire.
///
/// The stock OpenAI client sends `"base64"` by default, so a server that answered only `"float"`
/// would refuse the most common client unless its caller knew to override it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddingEncoding {
    /// A JSON array of numbers, each the shortest text that reads back as the same `f32`.
    Float,
    /// One string: the vector's `f32` values as little-endian bytes, in standard base64 with
    /// padding (RFC 4648 section 4), which is what OpenAI answers and its client decodes.
    Base64,
}

/// Every field the embeddings route reads. `user` is refused for the chat route's reason; any
/// other field is refused by name.
pub const EMBEDDINGS_FIELDS: &[&str] = &["model", "input", "dimensions", "encoding_format"];

/// Every field the rerank route reads. `return_documents` is accepted at `false` only: the answer
/// does not echo the documents back, and a client that asked for them is told so.
pub const RERANK_FIELDS: &[&str] = &["model", "query", "documents", "top_n", "return_documents"];

/// Refuses, at the wire, more inputs than one encoder request may carry — before any of them is
/// copied. The entry refuses the same count again, for the CLI's road.
fn refuse_too_many_encoder_inputs(count: usize, field: &'static str) -> ServingResult<()> {
    if count > crate::encoder_model::ENCODER_MAX_INPUTS {
        return Err(ServingRefusal::RequestFieldOutOfRange {
            field,
            value: count as f64,
            lowest: 1.0,
            highest: crate::encoder_model::ENCODER_MAX_INPUTS as f64,
        });
    }
    Ok(())
}

/// **Reads an OpenAI embeddings body** into the one request type the entry takes.
pub fn read_embeddings(
    body: &[u8],
    credential: PresentedCredential,
    limits: &GrammarLimits,
) -> ServingResult<(ServingRequest, EmbeddingEncoding)> {
    let text = std::str::from_utf8(body).map_err(|_| ServingRefusal::RequestFieldWrongType {
        field: "body",
        expected: "UTF-8 text",
    })?;
    let document = parse_json(text, limits)?;
    refuse_fields_this_build_does_not_implement(&document, EMBEDDINGS_FIELDS)?;
    let model = required_string(&document, "model")?.to_owned();
    let input = document
        .get("input")
        .ok_or(ServingRefusal::RequestFieldMissing { field: "input" })?;
    // A string is one input; an array is several. Token arrays are a shape this build does not
    // read, refused by the array reader as an array that is not of strings.
    let inputs = match input.as_str() {
        Some(one) => vec![one.to_owned()],
        None => read_inputs(&document)?,
    };
    refuse_too_many_encoder_inputs(inputs.len(), "input")?;
    let encoding = match document.get("encoding_format").map(JsonValue::as_str) {
        None | Some(Some("float")) => EmbeddingEncoding::Float,
        Some(Some("base64")) => EmbeddingEncoding::Base64,
        Some(_) => {
            return Err(ServingRefusal::RequestFieldWrongType {
                field: "encoding_format",
                expected: "\"float\" or \"base64\"",
            });
        }
    };
    let mut request = ServingRequest::encoder(credential, ServiceClass::Embedding, &model, inputs);
    if let Some(value) = document.get("dimensions") {
        let dimensions = read_count(value, "dimensions")?;
        let dimensions =
            u32::try_from(dimensions).map_err(|_| ServingRefusal::RequestFieldOutOfRange {
                field: "dimensions",
                value: dimensions as f64,
                lowest: 1.0,
                highest: f64::from(u32::MAX),
            })?;
        request = request.with_dimensions(dimensions);
    }
    Ok((request, encoding))
}

/// **Reads a Jina/Cohere rerank body**: the query first, then every document, as the encoder
/// request's inputs, and `top_n` for the answer.
pub fn read_rerank(
    body: &[u8],
    credential: PresentedCredential,
    limits: &GrammarLimits,
) -> ServingResult<(ServingRequest, Option<u32>)> {
    let text = std::str::from_utf8(body).map_err(|_| ServingRefusal::RequestFieldWrongType {
        field: "body",
        expected: "UTF-8 text",
    })?;
    let document = parse_json(text, limits)?;
    refuse_fields_this_build_does_not_implement(&document, RERANK_FIELDS)?;
    let model = required_string(&document, "model")?.to_owned();
    let query = required_string(&document, "query")?.to_owned();
    let documents = document
        .get("documents")
        .ok_or(ServingRefusal::RequestFieldMissing { field: "documents" })?;
    let Some(entries) = documents.as_array() else {
        return Err(ServingRefusal::RequestFieldWrongType {
            field: "documents",
            expected: "an array of strings",
        });
    };
    if entries.is_empty() {
        return Err(ServingRefusal::RequestFieldMissing { field: "documents" });
    }
    refuse_too_many_encoder_inputs(entries.len(), "documents")?;
    let mut inputs = Vec::with_capacity(entries.len() + 1);
    inputs.push(query);
    for entry in entries {
        let Some(text) = entry.as_str() else {
            return Err(ServingRefusal::RequestFieldWrongType {
                field: "documents",
                expected: "an array of strings",
            });
        };
        inputs.push(text.to_owned());
    }
    if let Some(value) = document.get("return_documents")
        && *value != JsonValue::Bool(false)
    {
        return Err(ServingRefusal::RequestFieldWrongType {
            field: "return_documents",
            expected: "false: this build lists indices and scores",
        });
    }
    let top_n = match document.get("top_n") {
        Some(value) => {
            let count = read_count(value, "top_n")?;
            Some(u32::try_from(count).unwrap_or(u32::MAX))
        }
        None => None,
    };
    Ok((
        ServingRequest::encoder(credential, ServiceClass::Reranking, &model, inputs),
        top_n,
    ))
}

/// **The OpenAI embeddings answer**: one object per input in order, each vector written as
/// `encoding` asks — at full precision either way.
#[must_use]
pub fn write_embeddings(
    model: &str,
    pooled: &[Vec<f32>],
    prompt_tokens: usize,
    encoding: EmbeddingEncoding,
) -> String {
    let data = pooled
        .iter()
        .enumerate()
        .map(|(index, vector)| {
            let embedding = match encoding {
                EmbeddingEncoding::Float => format!(
                    "[{}]",
                    vector
                        .iter()
                        .map(|value| format!("{value}"))
                        .collect::<Vec<_>>()
                        .join(",")
                ),
                EmbeddingEncoding::Base64 => format!("\"{}\"", base64_of_le_f32(vector)),
            };
            format!("{{\"object\":\"embedding\",\"index\":{index},\"embedding\":{embedding}}}")
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"object\":\"list\",\"data\":[{data}],\"model\":\"{}\",\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"total_tokens\":{prompt_tokens}}}}}",
        escape(model)
    )
}

/// The vector's `f32` values as little-endian bytes, in standard base64 with padding.
fn base64_of_le_f32(vector: &[f32]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes: Vec<u8> = vector
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let mut word = 0u32;
        for (position, byte) in chunk.iter().enumerate() {
            word |= u32::from(*byte) << (16 - 8 * position);
        }
        // A chunk of n bytes writes n + 1 characters, then pads to four.
        for position in 0..4 {
            let sextet = (word >> (18 - 6 * position)) & 63;
            match ALPHABET.get(sextet as usize) {
                Some(character) if position <= chunk.len() => text.push(char::from(*character)),
                _ => text.push('='),
            }
        }
    }
    text
}

/// **The rerank answer**: the documents' indices in descending score order — ties kept in
/// submitted order — cut to `top_n` when the client named one.
///
/// **What `relevance_score` is depends on the model, and is the model card's own number**
/// (Nemotron review L-6): a yes/no cross-encoder (Qwen3-Reranker) answers `σ(ℓ_yes − ℓ_no)`, a
/// probability in [0, 1]; a listwise reranker (jina-reranker-v3) a cosine in [−1, 1]; a score-row
/// reranker (Nemotron rerank) the raw logit, unbounded (−28.5 to 20.6 on the review's pairs), as its
/// model card prints it. A client of the Jina or Cohere shape that assumes [0, 1] must apply its
/// own logistic to the last kind. Only the order is comparable across models.
#[must_use]
pub fn write_rerank(
    model: &str,
    scores: &[f32],
    top_n: Option<u32>,
    prompt_tokens: usize,
) -> String {
    let mut order: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    // Stable, so documents of one score keep their submitted order.
    order.sort_by(|left, right| right.1.total_cmp(&left.1));
    let kept = top_n.map_or(order.len(), |count| {
        order
            .len()
            .min(usize::try_from(count).unwrap_or(usize::MAX))
    });
    let results = order
        .iter()
        .take(kept)
        .map(|(index, score)| format!("{{\"index\":{index},\"relevance_score\":{score}}}"))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"model\":\"{}\",\"results\":[{results}],\"usage\":{{\"total_tokens\":{prompt_tokens}}}}}",
        escape(model)
    )
}

/// Every field the chat-completions route reads.
///
/// Three classes, and the third is the whole of the relaxation this round allows:
///
/// - **implemented** — `model`, `messages`, `max_tokens`, `max_completion_tokens`, `temperature`,
///   `top_p`, `top_k`, `seed`, `stop`, `response_format`, `stream`, `stream_options`, `tools`,
///   `tool_choice`, `parallel_tool_calls`, `reasoning_effort` and `chat_template_kwargs`. Each one reaches the
///   request and changes the answer. `tool_choice` `required` or a declared function's name has the answer begin
///   inside that call: it is made without thinking, and its arguments are held to no schema. `parallel_tool_calls:
///   false` ends such an answer behind its one call and is refused where no call is demanded. `stream_options` is read as `{"include_usage": bool}` and nothing
///   else: another key inside it is refused by name (`stream_options.<key>`), and so is the
///   field itself on a body that does not say `"stream": true`. With `include_usage: true` the
///   stream's frames carry `"usage":null` and one frame with `"choices":[]` and the counts closes
///   it before the sentinel; without it the stream is what it was before the field existed.
/// - **not implemented** — everything else, refused by name: `logprobs`, `logit_bias`, `presence_penalty`, `frequency_penalty`, `user`, `metadata`,
///   a misspelling, anything a shape this server does not own adds next year.
///   The list is closed and this constant is it.
/// - **accepted only at the value that means nothing** — `n`, which this build answers one of.
///   `n: 1` is accepted because it asks for exactly what happens; `n: 2` is refused with the range
///   it was compared against. That is the *only* field in this class, it is named here, and
///   `only_the_value_that_asks_for_what_happens_is_accepted` is the test that keeps it to one.
///
/// **`user` is in the second class on purpose, and it is the entry a lenient server would have
/// waved through.** It carries no meaning for the answer, so accepting it would cost nothing — and
/// it is an abuse-tracking label the caller believes is being recorded. Nothing here records it.
/// A `400` naming the field is the true answer; `200` with the label discarded is a promise this
/// deployment did not keep.
pub const CHAT_COMPLETIONS_FIELDS: &[&str] = &[
    "model",
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "stop",
    "response_format",
    "stream",
    "stream_options",
    "n",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning_effort",
    "chat_template_kwargs",
];

/// The upper bound the chat-completions shape puts on `temperature`.
///
/// The shape's own bound, not this deployment's. What this deployment will actually run is a hard
/// security limit in the configuration hierarchy, and the two are different questions: the reader
/// refuses a value the *shape* has no meaning for, and the hierarchy refuses a value the
/// *deployment* will not run, naming the limit it compared. A reader that also enforced the
/// deployment's cap would be the second encoding of a rule chapter 40 owns — and it would answer
/// "your request is malformed" to a request that is exactly well formed and merely too hot for
/// this server.
const TEMPERATURE_CEILING: f64 = 2.0;

/// [`TEMPERATURE_CEILING`] in the thousandths `ConfigKey::TemperatureMilli` carries: the hottest request `tenta` answers.
pub const TEMPERATURE_MILLI_MOST: u64 = (TEMPERATURE_CEILING * 1000.0) as u64;

/// One chat-completions request, read.
///
/// `stream` is beside the request rather than inside it, and that is the same layering the
/// `Accept` header answers to. [`ServingRequest`] describes what the **core** is to compute, and
/// the core cannot act on a streaming flag at all — the entry hands each fragment to whatever
/// transport it was given, identically, whichever answer shape the socket is going to write. So the
/// flag never enters the request type; it is read here and acted on in
/// [`crate::server::HttpServer::serve_stream`], which is the one place that chooses a transport.
#[derive(Clone, Debug)]
pub struct ChatCompletionsIntake {
    request: ServingRequest,
    stream: bool,
    include_usage: bool,
}

impl ChatCompletionsIntake {
    /// Whether the body asked, in `stream_options`, for the stream to end with a frame carrying
    /// the usage. Only ever true on a body that also asked for a stream.
    #[must_use]
    pub const fn include_usage(&self) -> bool {
        self.include_usage
    }

    #[must_use]
    pub const fn request(&self) -> &ServingRequest {
        &self.request
    }

    /// Whether the body asked for the answer as it is produced.
    ///
    /// **The body, and on this route only the body.** The shape defines `stream` as a field, so a
    /// client that sets it expects a stream and a client that does not expects one object — and
    /// answering an event stream to a client that merely advertised `Accept: text/event-stream`
    /// while asking for `stream: false` would break the shape's own contract. The native route
    /// keeps deciding on `Accept`, because that route has no such field.
    #[must_use]
    pub const fn stream(&self) -> bool {
        self.stream
    }
}

/// Reads one chat-completions body.
///
/// The route is the service class: this shape has no `service` field and never had one, so
/// `POST /v1/chat/completions` **is** the statement that this is chapter 38.1's generation flow. A
/// body that could name a service class would be a body that could name `embedding` on the chat
/// route, which is a request nobody can mean.
pub fn read_chat_completions(
    body: &[u8],
    credential: PresentedCredential,
    limits: &GrammarLimits,
) -> ServingResult<ChatCompletionsIntake> {
    let text = std::str::from_utf8(body).map_err(|_| ServingRefusal::RequestFieldWrongType {
        field: "body",
        expected: "UTF-8 text",
    })?;
    let document = parse_json(text, limits)?;
    refuse_fields_this_build_does_not_implement(&document, CHAT_COMPLETIONS_FIELDS)?;

    let model = required_string(&document, "model")?.to_owned();
    let turns = read_turns(&document, limits)?;
    let tools = read_tools(&document)?;
    let forced = read_forced_call(&document, &tools)?;
    let mut request = ServingRequest::generation(credential, &model, turns)
        .with_tools(tools)
        .with_forced_call(forced)
        .with_template_variables(read_template_variables(&document)?);

    // Two names for one budget. The newer spelling is what a current client sends and the older one
    // is what every local-inference client still sends, so both are read — and a body carrying both
    // is refused rather than resolved by a precedence nobody wrote down.
    match (
        document.get("max_tokens"),
        document.get("max_completion_tokens"),
    ) {
        (Some(_), Some(_)) => {
            return Err(ServingRefusal::RequestFieldSpelledTwice {
                field: "max_tokens",
                also: "max_completion_tokens",
            });
        }
        (Some(value), None) => {
            request = request.overriding(ConfigKey::MaxTokens, read_count(value, "max_tokens")?);
        }
        (None, Some(value)) => {
            request = request.overriding(
                ConfigKey::MaxTokens,
                read_count(value, "max_completion_tokens")?,
            );
        }
        (None, None) => {}
    }

    if let Some(value) = document.get("temperature") {
        request = request.overriding(ConfigKey::TemperatureMilli, read_temperature(value)?);
    }
    if let Some(value) = document.get("top_p") {
        request = request.overriding(ConfigKey::TopPMilli, read_milli(value, "top_p", 1.0)?);
    }
    if let Some(value) = document.get("top_k") {
        request = request.overriding(ConfigKey::TopK, read_top_k(value)?);
    }
    if let Some(value) = document.get("seed") {
        request = request.with_seed(read_count(value, "seed")?);
    }
    if let Some(value) = document.get("stop") {
        request = request.with_stop(read_stop(value)?);
    }
    if let Some(value) = document.get("response_format") {
        request = request.with_response_format(read_response_format(value)?);
    }
    // The one field accepted only at the value that asks for what already happens. See
    // `CHAT_COMPLETIONS_FIELDS`.
    if let Some(value) = document.get("n") {
        let asked = read_count(value, "n")?;
        if asked != 1 {
            return Err(ServingRefusal::RequestFieldOutOfRange {
                field: "n",
                value: asked as f64,
                lowest: 1.0,
                highest: 1.0,
            });
        }
    }
    if request.forced_call().is_some() && *request.response_format() != ResponseFormat::Text {
        return Err(ServingRefusal::RequestFieldNotImplemented {
            field: "response_format (beside a `tool_choice` that demands a call)".to_owned(),
        });
    }
    let stream = match document.get("stream") {
        None => false,
        Some(value) => value
            .as_bool()
            .ok_or(ServingRefusal::RequestFieldWrongType {
                field: "stream",
                expected: "a boolean",
            })?,
    };

    let include_usage = match document.get("stream_options") {
        None => false,
        Some(value) => {
            if !stream {
                return Err(ServingRefusal::RequestFieldNeedsAnother {
                    field: "stream_options",
                    needs: "`stream` is true",
                });
            }
            read_stream_options(value)?
        }
    };

    Ok(ChatCompletionsIntake {
        request,
        stream,
        include_usage,
    })
}

/// Reads `stream_options`: an object whose only key is a boolean `include_usage`.
///
/// A key of any other name is refused by name, `stream_options.<key>`, for the reason the whole
/// body's field list is closed. A `null` value is not an object and is refused as one.
fn read_stream_options(value: &JsonValue) -> ServingResult<bool> {
    let JsonValue::Object(members) = value else {
        return Err(ServingRefusal::RequestFieldWrongType {
            field: "stream_options",
            expected: "an object",
        });
    };
    let mut include_usage = false;
    for (name, member) in members {
        if name != "include_usage" {
            return Err(ServingRefusal::RequestFieldNotImplemented {
                field: format!("stream_options.{name}"),
            });
        }
        include_usage = member
            .as_bool()
            .ok_or(ServingRefusal::RequestFieldWrongType {
                field: "stream_options.include_usage",
                expected: "a boolean",
            })?;
    }
    Ok(include_usage)
}

/// One generation answer, ready to be written in the chat-completions shape.
///
/// It exists so the single body and the stream's closing frame are built from **one** value read
/// off **one** answer: `write_chat_completion` and `write_chat_final_chunk` are two renderings of
/// this struct, not two readings of a [`ServingAnswer`]. That is the same rule the native dialect
/// keeps by having `EventStreamTransport::finish` call [`write_generation`] itself.
#[derive(Clone, Copy, Debug)]
pub struct ChatCompletion<'answer> {
    request: u64,
    model: &'answer str,
    created: u64,
    text: &'answer str,
    /// The model's thinking, when a declared reasoning span divided this answer.
    reasoning: &'answer str,
    /// The thinking no output sequence carried, for the closing frame of a stream.
    reasoning_tail: &'answer str,
    /// The function calls the model made, when the request declared functions.
    tool_calls: &'answer [crate::tool_calls::ParsedToolCall],
    /// How many of them, the last ones, no fragment of a stream carried.
    calls_in_tail: usize,
    /// Reply text a stream was still holding at the end of the run.
    content_tail: &'answer str,
    prompt_tokens: usize,
    /// The prompt tokens the seat already held, or a cached prefix brought.
    cached_tokens: usize,
    generated_tokens: usize,
    stop_reason: Option<&'answer StopReason>,
    trace: &'answer str,
    measurement_point: &'answer str,
    speculation: Option<crate::execute::RequestSpeculation>,
    /// The named reason the pool ended this request early with `length`, when it did.
    capacity_stop: Option<&'answer str>,
}

impl<'answer> ChatCompletion<'answer> {
    /// Reads everything the shape needs off one answer.
    ///
    /// `model` is the name the request asked for and is echoed back, because the shape says the
    /// answer names the model that produced it and this server has one. `created` is seconds from
    /// the **secure** clock the entry was already authorised against — not the process clock: this
    /// tree has one time source it will decide against and a second one here would be a second
    /// answer to what time it is.
    #[must_use]
    pub fn of(
        answer: &'answer ServingAnswer,
        model: &'answer str,
        created: u64,
        trace: &'answer str,
    ) -> Self {
        Self {
            request: answer.request().get(),
            reasoning: answer.reasoning(),
            reasoning_tail: answer.reasoning_tail(),
            tool_calls: answer.tool_calls(),
            calls_in_tail: answer.calls_in_tail(),
            content_tail: answer.content_tail(),
            model,
            created,
            text: answer.text(),
            prompt_tokens: answer.prompt_tokens(),
            cached_tokens: answer.reused_prefix_tokens(),
            generated_tokens: answer.generated_tokens(),
            stop_reason: answer.stop_reason(),
            // Rendered by the caller and borrowed, not rendered here: `ServingTrace::render`
            // allocates, and this type is what both the single body and the stream's closing frame
            // are built from — rendering it twice would be one request's trace built twice from
            // one answer.
            trace,
            measurement_point: answer.measurement_point(),
            speculation: answer.speculation(),
            capacity_stop: answer.capacity_stop(),
        }
    }

    /// The identifier the shape puts on an answer, carrying this server's own request number.
    ///
    /// Not a new identifier minted for the occasion: the number in it is the `RequestId` the
    /// native body carries in `"request"`, so an operator reading a client's log and an operator
    /// reading this server's log are reading the same number.
    #[must_use]
    pub fn identifier(&self) -> String {
        format!("chatcmpl-{}", self.request)
    }

    /// Whether the answer is complete, in the one word the shape has for it.
    ///
    /// Six conditions in `tenta-request-runtime` map onto two words here, and the mapping is a
    /// **narrowing** rather than a translation: the shape asks "did the model finish, or was it
    /// cut off", and three of the six are one answer and three are the other.
    ///
    /// - the end-of-sequence token, a configured stop token and a stop string → `stop`. The model
    ///   or the caller's own boundary ended it, which is what `stop` means.
    /// - the token budget, the time budget and a cancellation → `length`. The shape has no word
    ///   for a time budget and none for a cancellation, and `length` is the only one of its words
    ///   that says *this text is not all there was*. Calling any of them `stop` would tell a client
    ///   the model had nothing more to say.
    ///
    /// `None` — no reason recorded, or a reason a later version of the core adds that this mapping
    /// has never seen — is written as `null`. The wildcard is forced: [`StopReason`] is
    /// `#[non_exhaustive]` and belongs to another crate. What it must never do is guess, so an
    /// unrecognised reason makes no claim at all rather than the commoner of the two claims.
    ///
    /// The exact reason is never lost: it is in `tentaforge.stop_reason` in every body this module
    /// writes, in the core's own words.
    #[must_use]
    pub fn finish_reason(&self) -> Option<&'static str> {
        match self.stop_reason? {
            // A run that ended on its own with function calls in it ends in `tool_calls`.
            reason if reason.is_an_end() => Some(if self.tool_calls.is_empty() {
                "stop"
            } else {
                "tool_calls"
            }),
            StopReason::TokenBudget | StopReason::TimeBudget { .. } | StopReason::Cancelled => {
                Some("length")
            }
            _ => None,
        }
    }

    fn rendered_finish_reason(&self) -> String {
        match self.finish_reason() {
            Some(named) => format!("\"{named}\""),
            None => "null".to_owned(),
        }
    }

    /// The counts, in the shape's own names. `prompt_tokens_details.cached_tokens` is how many of the prompt's tokens this
    /// request did not prefill, zero on a cold seat: it stands in every body, whichever road brought them.
    fn usage(&self) -> String {
        let total = self.prompt_tokens.saturating_add(self.generated_tokens);
        format!(
            "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{total},\
             \"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}",
            self.prompt_tokens, self.generated_tokens, self.cached_tokens
        )
    }

    /// The three facts the chat-completions shape has nowhere to put, under one name it does not
    /// use.
    ///
    /// **Always written, every key of it, in every body.** A field that appears only when it is
    /// non-empty is a field a client learns about the first time it loses data, and that rule does not weaken
    /// because the object it sits in belongs to somebody else's shape.
    ///
    /// - `stop_reason` — which of the six conditions ended the run, in the core's own words, since
    ///   `finish_reason` above narrows six to two.
    /// - `trace` and `measurement_point` — which of `ARCH-REQUEST-FLOW`'s twenty-six steps this
    ///   request went through and which instant its numbers were taken against. The shape has no
    ///   field for either and no client asks for them; they are here because the native body
    ///   carries them, and a client that moved to this route to gain a library should not lose the
    ///   ability to see what the request did.
    ///
    /// A namespaced object rather than four sibling keys: a top-level `trace` would sit beside
    /// `choices` as though the shape defined it, and the next version of that shape is entitled to
    /// define a `trace` of its own.
    fn extension(&self) -> String {
        let stop_reason = match self.stop_reason {
            Some(reason) => format!("\"{}\"", escape(reason.as_str())),
            None => "null".to_owned(),
        };
        // **The speculation decision**, always present once the composition root recorded it:
        // why a request did not draft, or how its rounds went (accepted draft tokens per round).
        let speculation = match self.speculation {
            None => "null".to_owned(),
            Some(record) => match record.off_reason {
                Some(reason) => format!("{{\"mode\":\"off\",\"reason\":\"{}\"}}", escape(reason)),
                None => format!(
                    "{{\"mode\":\"drafting\",\"verify_steps\":{},\"drafted\":{},\"accepted\":{},\
                     \"lookup_steps\":{},\"tokens_per_round\":{},\"drafter_attached\":{}}}",
                    record.verify_steps,
                    record.drafted,
                    record.accepted,
                    record.lookup_steps,
                    record
                        .tokens_per_round()
                        .map_or_else(|| "null".to_owned(), |value| format!("{value:.2}")),
                    record.drafter,
                ),
            },
        };
        // **Why the pool ended the request, when it did**: `finish_reason` is `length` either way,
        // and this says it was the shared key and value pool and not the client's own bound.
        let capacity_stop = self.capacity_stop.map_or_else(
            || "null".to_owned(),
            |reason| format!("\"{}\"", escape(reason)),
        );
        format!(
            "{{\"request\":{},\"stop_reason\":{stop_reason},\
             \"trace\":\"{}\",\"measurement_point\":\"{}\",\"speculation\":{speculation},\
             \"capacity_stop\":{capacity_stop}}}",
            self.request,
            escape(self.trace),
            escape(self.measurement_point)
        )
    }

    fn head(&self, object: &str) -> String {
        format!(
            "\"id\":\"{}\",\"object\":\"{object}\",\"created\":{},\"model\":\"{}\"",
            escape(&self.identifier()),
            self.created,
            escape(self.model)
        )
    }
}

/// The single body of a chat-completions answer.
#[must_use]
pub fn write_chat_completion(completion: &ChatCompletion<'_>) -> String {
    // `content` is `null` when the turn is only calls, which is what the shape says.
    let content = if completion.text.is_empty() && !completion.tool_calls.is_empty() {
        "null".to_owned()
    } else {
        format!("\"{}\"", escape(completion.text))
    };
    let calls = if completion.tool_calls.is_empty() {
        String::new()
    } else {
        let rendered: Vec<String> = completion
            .tool_calls
            .iter()
            .enumerate()
            .map(|(index, call)| tool_call_json(completion.request, index, call, false))
            .collect();
        format!(",\"tool_calls\":[{}]", rendered.join(","))
    };
    format!(
        "{{{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\"{}\
         ,\"content\":{content}{calls}}},\
         \"finish_reason\":{}}}],\"usage\":{},\"tentaforge\":{}}}",
        completion.head("chat.completion"),
        reasoning_field(completion.reasoning),
        completion.rendered_finish_reason(),
        completion.usage(),
        completion.extension()
    )
}

/// One function call in the shape's spelling: `{"id","type":"function","function":{"name",
/// "arguments"}}` with `arguments` a JSON object **as a string**, as the shape has it. A streamed
/// delta also carries the call's `index`.
fn tool_call_json(
    request: u64,
    index: usize,
    call: &crate::tool_calls::ParsedToolCall,
    delta: bool,
) -> String {
    let position = if delta {
        format!("\"index\":{index},")
    } else {
        String::new()
    };
    format!(
        "{{{position}\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\
         \"arguments\":\"{}\"}}}}",
        crate::tool_calls::call_identifier(request, index),
        escape(&call.name),
        escape(&call.arguments)
    )
}

/// The streamed frame that delivers one completed function call: a `delta` carrying a one-element
/// `tool_calls` array whose `function.arguments` is the whole arguments string.
#[must_use]
pub fn write_chat_tool_call_chunk(
    request: u64,
    model: &str,
    created: u64,
    index: usize,
    call: &crate::tool_calls::ParsedToolCall,
    include_usage: bool,
) -> String {
    format!(
        "{{\"id\":\"chatcmpl-{request}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\
         \"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{}]}},\
         \"finish_reason\":null}}]{}}}",
        escape(model),
        tool_call_json(request, index, call, true),
        usage_slot(include_usage)
    )
}

/// The frames of the calls no fragment carried, which a stream sends before its closing frame.
pub(crate) fn write_chat_tail_calls(
    completion: &ChatCompletion<'_>,
    include_usage: bool,
) -> Vec<String> {
    let calls = completion.tool_calls;
    let sent = calls.len().saturating_sub(completion.calls_in_tail);
    let frame = |(index, call)| {
        let (request, model, created) = (completion.request, completion.model, completion.created);
        write_chat_tool_call_chunk(request, model, created, index, call, include_usage)
    };
    calls.iter().enumerate().skip(sent).map(frame).collect()
}

/// `,"usage":null` on a frame of a stream that asked for its usage (`stream_options`), and nothing
/// on a stream that did not. The shape puts the key on every frame but the usage frame itself.
fn usage_slot(include_usage: bool) -> &'static str {
    if include_usage { ",\"usage\":null" } else { "" }
}

/// `,"reasoning_content":"…"` when there is thinking to carry, and nothing at all when there is not.
///
/// **Absent rather than `null` or `""`.** A field this shape does not define is one an unaware
/// client ignores; a field carrying an empty string is one that makes every answer of every
/// non-thinking model look like a thought that was empty. The spelling is `reasoning_content`
/// because that is the one the clients that read this field already read — it is the field the
/// model's own template names, `message.reasoning_content`, and this build answers on the same name
/// it is asked on.
fn reasoning_field(reasoning: &str) -> String {
    if reasoning.is_empty() {
        return String::new();
    }
    format!(",\"reasoning_content\":\"{}\"", escape(reasoning))
}

/// One streamed fragment, in the chat-completions shape.
///
/// `first` puts `"role":"assistant"` on the opening delta and nowhere else, which is where the
/// shape puts it: a client assembling a message reads the role once and the content many times.
#[must_use]
pub fn write_chat_chunk(
    request: u64,
    model: &str,
    created: u64,
    reasoning: &str,
    text: &str,
    first: bool,
    include_usage: bool,
) -> String {
    let role = if first { "\"role\":\"assistant\"," } else { "" };
    format!(
        "{{\"id\":\"chatcmpl-{request}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\
         \"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{{role}\"content\":\"{}\"{}}},\
         \"finish_reason\":null}}]{}}}",
        escape(model),
        escape(text),
        reasoning_field(reasoning),
        usage_slot(include_usage)
    )
}

/// The closing frame of a streamed chat-completions answer.
///
/// It carries the empty delta and the finish reason the shape ends a stream with, and beside them
/// the usage and the same `tentaforge` object the single body carries — built from the same
/// [`ChatCompletion`], so a streaming client and a non-streaming client are told the same things
/// about the same run. Where the shape makes usage optional, dropping it would be dropping the
/// token counts a client is billed on.
///
/// With `include_usage` the counts are not on this frame: it carries `"usage":null` like every
/// other frame and [`write_chat_usage_chunk`] follows it, which is where the shape puts them.
#[must_use]
pub fn write_chat_final_chunk(completion: &ChatCompletion<'_>, include_usage: bool) -> String {
    // The delta is empty in the ordinary case and carries the tail in the one case where text
    // exists that no fragment could ride on: a run cut off inside a partial closing marker. The
    // shape permits a delta beside a finish reason, and dropping the tail here would lose text the
    // model produced — which is the silence this tree spends its time removing.
    let mut parts = Vec::new();
    if !completion.reasoning_tail.is_empty() {
        parts.push(
            reasoning_field(completion.reasoning_tail)
                .trim_start_matches(',')
                .to_owned(),
        );
    }
    if !completion.content_tail.is_empty() {
        parts.push(format!(
            "\"content\":\"{}\"",
            escape(completion.content_tail)
        ));
    }
    let delta = parts.join(",");
    format!(
        "{{{},\"choices\":[{{\"index\":0,\"delta\":{{{delta}}},\"finish_reason\":{}}}],\"usage\":{},\
         \"tentaforge\":{}}}",
        completion.head("chat.completion.chunk"),
        completion.rendered_finish_reason(),
        if include_usage {
            "null".to_owned()
        } else {
            completion.usage()
        },
        completion.extension()
    )
}

/// The frame a stream that asked for its usage (`stream_options.include_usage`) ends with, between
/// the closing chunk and the sentinel: no choices and the counts, built from the same
/// [`ChatCompletion`] as the single body's `usage`.
#[must_use]
pub fn write_chat_usage_chunk(completion: &ChatCompletion<'_>) -> String {
    format!(
        "{{{},\"choices\":[],\"usage\":{}}}",
        completion.head("chat.completion.chunk"),
        completion.usage()
    )
}

/// The sentinel that ends a chat-completions event stream.
pub const CHAT_STREAM_SENTINEL: &str = "data: [DONE]\n\n";

/// The class name the chat-completions shape gives a refusal, from the status it already has.
///
/// Derived from [`ServingRefusal::http_status`] rather than written per variant, for the same
/// reason [`ServingRefusal::public_reason`] is: one exhaustive match over the enum exists, in
/// `error.rs`, and a second one here would be a table to keep in agreement by hand.
fn refusal_class(status: u16) -> &'static str {
    match status {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        429 => "rate_limit_error",
        400 | 413 | 415 => "invalid_request_error",
        _ => "api_error",
    }
}

/// Which field of the client's own body a refusal is about, if it is about one.
///
/// **The only thing this dialect discloses that the native one does not, and it discloses nothing
/// new.** Every arm below names a key the client itself sent; none of them carries a limit, a
/// level, a tenant or a value from this deployment's configuration. A client that has just been
/// told `400` and knows *which of its fields* is wrong has what it needs to fix the request; a
/// client told only `400` has to bisect its body against a server it cannot see.
///
/// The wildcard is the safe direction: a refusal this function does not recognise names no
/// parameter, which is what `param: null` says.
fn refused_field(refusal: &ServingRefusal) -> Option<String> {
    match refusal {
        ServingRefusal::RequestFieldMissing { field }
        | ServingRefusal::RequestFieldWrongType { field, .. }
        | ServingRefusal::RequestFieldUnknownVariant { field, .. }
        | ServingRefusal::RequestFieldOutOfRange { field, .. }
        | ServingRefusal::EncoderInputPastWindow { field, .. }
        | ServingRefusal::RequestFieldSpelledTwice { field, .. }
        | ServingRefusal::RequestFieldNeedsAnother { field, .. } => Some((*field).to_owned()),
        ServingRefusal::ModelNotFound { .. } => Some("model".to_owned()),
        ServingRefusal::RequestFieldNotImplemented { field }
        | ServingRefusal::ChatTemplateLacks { field, .. } => Some(field.clone()),
        _ => None,
    }
}

/// The body of a refusal in the chat-completions shape.
///
/// The message is [`ServingRefusal::public_reason`] unchanged — the same class the native body
/// carries, with the same rule behind it: the refusal's own text names limits and levels, which is
/// what an operator needs and what a client must not be told, so it goes to the audit and the log
/// and the client gets the class. What is added is `param`, and only for a refusal about a field
/// the client sent. See [`refused_field`].
///
/// **One refusal says more: a context window exceeded** (TF-P02-079 review MEDIUM-1). Its message
/// is [`ServingRefusal::context_length_message`] — the input, its tokens and the model's window —
/// and its `code` is `context_length_exceeded`, the code OpenAI's clients already read for it.
#[must_use]
pub fn write_chat_refusal(refusal: &ServingRefusal) -> String {
    let status = refusal.http_status();
    let param = match refused_field(refusal) {
        Some(field) => format!("\"{}\"", escape(&field)),
        None => "null".to_owned(),
    };
    let (message, code) = match (
        refusal.context_length_message(),
        refusal.template_support_message(),
        refusal.pool_message(),
        refusal.plugin_reason_message(),
    ) {
        (Some(message), _, _, _) => (message, "\"context_length_exceeded\"".to_owned()),
        (None, Some(message), _, _) => (message, "null".to_owned()),
        (None, None, Some(message), _) => (message, "\"kv_pool_exhausted\"".to_owned()),
        (None, None, None, Some(message)) => (message, "null".to_owned()),
        (None, None, None, None) => (
            refusal.public_reason().to_owned(),
            refusal
                .machine_code()
                .map_or_else(|| "null".to_owned(), |code| format!("\"{code}\"")),
        ),
    };
    format!(
        "{{\"error\":{{\"message\":\"{}\",\"type\":\"{}\",\"param\":{param},\"code\":{code},\
         \"status\":{status}}}}}",
        escape(&message),
        refusal_class(status)
    )
}

#[cfg(test)]
pub(crate) mod tool_call_wire_tests {
    use super::*;
    use crate::tool_calls::ParsedToolCall;

    fn call() -> ParsedToolCall {
        ParsedToolCall {
            name: "get_weather".to_owned(),
            arguments: "{\"city\":\"Poznań\",\"days\":3}".to_owned(),
        }
    }

    /// An answer of 9 tokens to a prompt of 5, thinking `reasoning` and saying `text` beside its `calls`.
    pub(crate) fn completion<'a>(
        calls: &'a [ParsedToolCall],
        reasoning: &'a str,
        text: &'a str,
        reason: &'a StopReason,
    ) -> ChatCompletion<'a> {
        ChatCompletion {
            request: 7,
            model: "qwen",
            created: 100,
            text,
            reasoning,
            reasoning_tail: "",
            tool_calls: calls,
            calls_in_tail: 0,
            content_tail: "",
            prompt_tokens: 5,
            cached_tokens: 4,
            generated_tokens: 9,
            stop_reason: Some(reason),
            trace: "t",
            measurement_point: "m",
            speculation: None,
            capacity_stop: None,
        }
    }

    #[test]
    fn a_single_body_carries_tool_calls_with_null_content_and_finish_reason_tool_calls() {
        let calls = [call(), call()];
        let body = write_chat_completion(&completion(
            &calls,
            "need weather",
            "",
            &StopReason::EndOfSequence,
        ));
        let choice = &body[body.find("\"choices\"").unwrap()..body.find(",\"usage\"").unwrap()];
        assert_eq!(
            choice,
            "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"reasoning_content\":\"need weather\",\"content\":null,\"tool_calls\":[{\"id\":\"call_7_0\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Poznań\\\",\\\"days\\\":3}\"}},{\"id\":\"call_7_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Poznań\\\",\\\"days\\\":3}\"}}]},\"finish_reason\":\"tool_calls\"}]"
        );
        // Text before the call stays as content.
        let body = write_chat_completion(&completion(
            &calls[..1],
            "need weather",
            "Checking.",
            &StopReason::EndOfSequence,
        ));
        assert!(
            body.contains("\"content\":\"Checking.\",\"tool_calls\":["),
            "{body}"
        );
        // A run cut by its budget is `length` even if it holds a call.
        let body = write_chat_completion(&completion(
            &calls[..1],
            "need weather",
            "",
            &StopReason::TokenBudget,
        ));
        assert!(body.contains("\"finish_reason\":\"length\""), "{body}");
        // No calls: unchanged shape.
        let body = write_chat_completion(&completion(
            &[],
            "need weather",
            "hi",
            &StopReason::EndOfSequence,
        ));
        assert!(
            body.contains("\"content\":\"hi\"}") && body.contains("\"finish_reason\":\"stop\"")
        );
        assert!(!body.contains("tool_calls"));
    }

    #[test]
    fn a_stream_delivers_each_call_whole_in_a_delta_and_ends_with_tool_calls() {
        let frame = write_chat_tool_call_chunk(7, "qwen", 100, 0, &call(), false);
        assert_eq!(
            frame,
            "{\"id\":\"chatcmpl-7\",\"object\":\"chat.completion.chunk\",\"created\":100,\"model\":\"qwen\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_7_0\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Poznań\\\",\\\"days\\\":3}\"}}]},\"finish_reason\":null}]}"
        );
        let with_usage = write_chat_tool_call_chunk(7, "qwen", 100, 0, &call(), true);
        assert_eq!(
            with_usage,
            format!(
                "{},\"usage\":null}}",
                frame.strip_suffix('}').expect("an object")
            )
        );
        let calls = [call()];
        let last = write_chat_final_chunk(
            &completion(&calls, "need weather", "", &StopReason::EndOfSequence),
            false,
        );
        assert!(last.contains("\"finish_reason\":\"tool_calls\""), "{last}");
        // The id a stream gives a call is the id the single body gives it.
        assert!(frame.contains(&crate::tool_calls::call_identifier(7, 0)));
    }
}

#[cfg(test)]
mod temperature_wire_tests {
    use super::*;

    /// **A chat body's `temperature` is read by [`temperature_milli`]**, the definition `tenta run`'s
    /// `--temperature` is admitted by too (`the_command_line_and_http_read_a_temperature_alike` in the binary):
    /// zero arrives as zero thousandths, the greedy pick, and a value past the ceiling is refused on both.
    #[test]
    fn a_chat_temperature_is_read_by_the_one_definition() {
        let read = |number: &str| {
            let body = format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"temperature":{number}}}"#
            );
            read_chat_completions(
                body.as_bytes(),
                PresentedCredential::presented("secret"),
                &GrammarLimits::strict(),
            )
            .map(|intake| {
                intake
                    .request()
                    .overrides()
                    .iter()
                    .find(|(key, _)| *key == ConfigKey::TemperatureMilli)
                    .map(|(_, milli)| *milli)
            })
        };
        for (word, number) in [
            ("0", 0.0),
            ("0.0", 0.0),
            ("0.7", 0.7),
            ("1", 1.0),
            ("2.0", 2.0),
        ] {
            assert_eq!(
                read(word).expect("a temperature in range"),
                Some(temperature_milli(number).expect("in range")),
                "temperature {word}"
            );
        }
        assert_eq!(read("0").expect("zero"), Some(0));
        assert!(read("2.001").is_err() && temperature_milli(2.001).is_err());
        assert!(read("-0.5").is_err() && temperature_milli(-0.5).is_err());
        assert!(temperature_milli(f64::NAN).is_err() && temperature_milli(f64::INFINITY).is_err());
    }
}
