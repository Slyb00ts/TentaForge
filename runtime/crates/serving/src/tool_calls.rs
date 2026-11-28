// =============================================================================
// File: tool_calls.rs
// Description: Function calls in a model's answer: found, parsed into OpenAI `tool_calls`, and
//              split out of a stream as the text arrives.
// Example: let mut filter = ToolCallStream::new(ToolSchemas::of(request.tools()));
// =============================================================================

//! **What a model writes when it calls a function, and the two forms this build reads.**
//!
//! A chat template tells the model how to call a function; the model then writes that form into its
//! answer, and the server's job is to turn it back into structure. The forms differ per model
//! family, and this module reads exactly two, both wrapped in `<tool_call>…</tool_call>`:
//!
//! * **Qwen3.5/3.8 XML** (`qwen38-27b-Q4_K_M.gguf`'s own template teaches it):
//!   `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`.
//!   A value is text; the declared type of the parameter in the request's schema decides whether
//!   it stays a string or is read as JSON (an integer, a boolean, an array, an object).
//! * **Hermes/Qwen2.5 JSON**: `<tool_call>\n{"name":"NAME","arguments":{…}}\n</tool_call>`
//!   (`parameters` is accepted for `arguments`).
//!
//! **Not read:** Llama 3.x (`<|python_tag|>`), Mistral (`[TOOL_CALLS]`), Gemma, DeepSeek, GPT-OSS
//! and every other family's spelling. Their calls are left in `content` untouched, which is the
//! honest failure: nothing is invented and nothing is lost. A request declaring tools against such
//! a model is not refused for it — the chat template decides that, by whether it reads `tools`.
//!
//! A call is accepted only for a function the request declared. A `<tool_call>` block naming
//! anything else, or one that does not parse, stays in `content` as the text it was.

use tenta_core_types::held_suffix_offset;
use tenta_structured_output::json::{JsonValue, parse_json};
use tenta_structured_output::limits::GrammarLimits;
use tenta_templates::TemplateData;

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

/// One call found in an answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    /// The function called.
    pub name: String,
    /// The arguments as one compact JSON object, ready to be the `arguments` string of the wire.
    pub arguments: String,
}

/// The functions a request declared, with the declared type of each parameter.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolSchemas {
    functions: Vec<(String, Vec<(String, String)>)>,
}

impl ToolSchemas {
    /// Reads the declarations (`{"type":"function","function":{"name","parameters":{"properties"}}}`).
    #[must_use]
    pub fn of(tools: &[TemplateData]) -> Self {
        let functions = tools
            .iter()
            .filter_map(|tool| {
                let function = tool.get("function")?;
                let name = function.get("name")?.as_text()?.to_owned();
                let mut parameters = Vec::new();
                if let Some(TemplateData::Map(properties)) =
                    function.get("parameters").and_then(|p| p.get("properties"))
                {
                    for (key, schema) in properties {
                        if let Some(kind) = schema.get("type").and_then(TemplateData::as_text) {
                            parameters.push((key.clone(), kind.to_owned()));
                        }
                    }
                }
                Some((name, parameters))
            })
            .collect();
        Self { functions }
    }

    /// Whether any function was declared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.functions.is_empty()
    }

    fn declares(&self, name: &str) -> bool {
        self.functions.iter().any(|(declared, _)| declared == name)
    }

    fn type_of(&self, function: &str, parameter: &str) -> Option<&str> {
        self.functions
            .iter()
            .find(|(declared, _)| declared == function)?
            .1
            .iter()
            .find(|(key, _)| key == parameter)
            .map(|(_, kind)| kind.as_str())
    }
}

/// The identifier a call is given on the wire: the request's own number and the call's position,
/// so a stream and the single body of one run name a call the same.
#[must_use]
pub fn call_identifier(request: u64, index: usize) -> String {
    format!("call_{request}_{index}")
}

/// Parses the inside of one `<tool_call>` block.
fn parse_block(body: &str, schemas: &ToolSchemas) -> Option<ParsedToolCall> {
    let body = body.trim();
    let limits = GrammarLimits::strict();
    if body.starts_with('{') {
        let document = parse_json(body, &limits).ok()?;
        let name = document.get("name")?.as_str()?.to_owned();
        if !schemas.declares(&name) {
            return None;
        }
        let arguments = match document
            .get("arguments")
            .or_else(|| document.get("parameters"))
        {
            None | Some(JsonValue::Null) => JsonValue::Object(Vec::new()),
            // Some models write the arguments as a string holding JSON.
            Some(JsonValue::String(text)) => parse_json(text, &limits).ok()?,
            Some(other) => other.clone(),
        };
        if !matches!(arguments, JsonValue::Object(_)) {
            return None;
        }
        return Some(ParsedToolCall {
            name,
            arguments: arguments.to_compact_json(),
        });
    }
    let rest = body.strip_prefix("<function=")?;
    let (name, mut rest) = rest.split_once('>')?;
    let name = name.trim();
    if !schemas.declares(name) {
        return None;
    }
    let mut members = Vec::new();
    loop {
        rest = rest.trim_start();
        if let Some(after) = rest.strip_prefix("<parameter=") {
            let (key, after) = after.split_once('>')?;
            let (value, after) = after.split_once("</parameter>")?;
            // One newline after the opener and one before the closer are framing.
            let value = value.strip_prefix('\n').unwrap_or(value);
            let value = value.strip_suffix('\n').unwrap_or(value);
            members.push((
                key.trim().to_owned(),
                typed_value(value, schemas.type_of(name, key.trim())),
            ));
            rest = after;
        } else if rest.starts_with("</function>") {
            break;
        } else {
            return None;
        }
    }
    Some(ParsedToolCall {
        name: name.to_owned(),
        arguments: JsonValue::Object(members).to_compact_json(),
    })
}

/// A parameter's text as the value its declared type calls for. A `string` stays text; any other
/// declared type is read as JSON and falls back to text if it is not; an undeclared type is read
/// as JSON only when that yields something other than a string.
fn typed_value(text: &str, declared: Option<&str>) -> JsonValue {
    if declared == Some("string") {
        return JsonValue::String(text.to_owned());
    }
    match parse_json(text.trim(), &GrammarLimits::strict()) {
        Ok(JsonValue::String(_)) | Err(_) => JsonValue::String(text.to_owned()),
        Ok(value) => value,
    }
}

/// One thing a stream filter hands over.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamPiece {
    /// Reply text to deliver as it is.
    Content(String),
    /// A call that just completed.
    Call(ParsedToolCall),
}

/// Takes the reply text of a stream piece by piece and separates the calls from it.
///
/// Text that could still be the start of `<tool_call>` waits; text inside an open call waits for
/// its closing tag, because a call is only meaningful whole. What waits and never resolves (a run
/// cut off inside a call) comes back from [`Self::finish`] as reply text.
#[derive(Clone, Debug)]
pub struct ToolCallStream {
    schemas: ToolSchemas,
    buffer: String,
    inside: bool,
}

impl ToolCallStream {
    #[must_use]
    pub fn new(schemas: ToolSchemas) -> Self {
        Self {
            schemas,
            buffer: String::new(),
            inside: false,
        }
    }

    /// Adds reply text and returns what can be delivered now, in order.
    pub fn push(&mut self, text: &str) -> Vec<StreamPiece> {
        self.buffer.push_str(text);
        let mut out = Vec::new();
        loop {
            if self.inside {
                let Some(end) = self.buffer.find(CLOSE) else {
                    break;
                };
                let body = self.buffer[..end].to_owned();
                self.buffer.drain(..end + CLOSE.len());
                self.inside = false;
                match parse_block(&body, &self.schemas) {
                    Some(call) => out.push(StreamPiece::Call(call)),
                    None => out.push(StreamPiece::Content(format!("{OPEN}{body}{CLOSE}"))),
                }
            } else if let Some(start) = self.buffer.find(OPEN) {
                if start > 0 {
                    out.push(StreamPiece::Content(self.buffer[..start].to_owned()));
                }
                self.buffer.drain(..start + OPEN.len());
                self.inside = true;
            } else {
                let safe = held_suffix_offset(&self.buffer, &[OPEN]);
                if safe > 0 {
                    out.push(StreamPiece::Content(self.buffer[..safe].to_owned()));
                    self.buffer.drain(..safe);
                }
                break;
            }
        }
        out
    }

    /// Ends the stream: whatever was waiting is reply text.
    pub fn finish(&mut self) -> String {
        let tail = std::mem::take(&mut self.buffer);
        if self.inside {
            self.inside = false;
            format!("{OPEN}{tail}")
        } else {
            tail
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A whole answer through the filter, the way the entry runs it.
    fn parse_tool_calls(text: &str, schemas: &ToolSchemas) -> (String, Vec<ParsedToolCall>) {
        if schemas.is_empty() {
            return (text.to_owned(), Vec::new());
        }
        let mut stream = ToolCallStream::new(schemas.clone());
        let mut content = String::new();
        let mut calls = Vec::new();
        for piece in stream.push(text) {
            match piece {
                StreamPiece::Content(text) => content.push_str(&text),
                StreamPiece::Call(call) => calls.push(call),
            }
        }
        content.push_str(&stream.finish());
        if !calls.is_empty() {
            content = content.trim().to_owned();
        }
        (content, calls)
    }

    fn weather() -> ToolSchemas {
        let property = |kind: &str| {
            TemplateData::Map(vec![(
                "type".to_owned(),
                TemplateData::Text(kind.to_owned()),
            )])
        };
        let tool = TemplateData::Map(vec![
            ("type".to_owned(), TemplateData::Text("function".to_owned())),
            (
                "function".to_owned(),
                TemplateData::Map(vec![
                    (
                        "name".to_owned(),
                        TemplateData::Text("get_weather".to_owned()),
                    ),
                    (
                        "parameters".to_owned(),
                        TemplateData::Map(vec![(
                            "properties".to_owned(),
                            TemplateData::Map(vec![
                                ("city".to_owned(), property("string")),
                                ("days".to_owned(), property("integer")),
                                ("metric".to_owned(), property("boolean")),
                            ]),
                        )]),
                    ),
                ]),
            ),
        ]);
        ToolSchemas::of(&[tool])
    }

    const QWEN_CALL: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nPoznań\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n</tool_call>";

    #[test]
    fn a_qwen_xml_call_becomes_a_typed_json_object() {
        let text = format!("Let me check.\n\n{QWEN_CALL}");
        let (content, calls) = parse_tool_calls(&text, &weather());
        assert_eq!(content, "Let me check.");
        assert_eq!(
            calls,
            vec![ParsedToolCall {
                name: "get_weather".to_owned(),
                arguments: "{\"city\":\"Poznań\",\"days\":3,\"metric\":true}".to_owned(),
            }]
        );
    }

    #[test]
    fn a_hermes_json_call_is_read_and_arguments_may_be_a_string() {
        let text = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>\
                    <tool_call>{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Rome\\\"}\"}</tool_call>";
        let (content, calls) = parse_tool_calls(text, &weather());
        assert_eq!(content, "");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments, "{\"city\":\"Oslo\"}");
        assert_eq!(calls[1].arguments, "{\"city\":\"Rome\"}");
    }

    #[test]
    fn what_is_not_a_declared_call_stays_text() {
        let unknown = "<tool_call>\n<function=launch>\n</function>\n</tool_call>";
        let (content, calls) = parse_tool_calls(unknown, &weather());
        assert!(calls.is_empty());
        assert_eq!(content, unknown);
        let cut = "answer <tool_call>\n<function=get_weather>";
        assert_eq!(
            parse_tool_calls(cut, &weather()),
            (cut.to_owned(), Vec::new())
        );
        // No tools declared: nothing is searched.
        assert_eq!(
            parse_tool_calls(QWEN_CALL, &ToolSchemas::default()).1.len(),
            0
        );
    }

    #[test]
    fn a_stream_delivers_text_then_the_call_whole_whatever_the_piece_boundaries() {
        let text = format!("Checking.\n\n{QWEN_CALL}");
        for size in [1, 2, 3, 7, 50, 1000] {
            let mut stream = ToolCallStream::new(weather());
            let mut content = String::new();
            let mut calls = Vec::new();
            let characters: Vec<char> = text.chars().collect();
            for piece in characters.chunks(size) {
                let piece: String = piece.iter().collect();
                for event in stream.push(&piece) {
                    match event {
                        StreamPiece::Content(text) => content.push_str(&text),
                        StreamPiece::Call(call) => calls.push(call),
                    }
                }
            }
            content.push_str(&stream.finish());
            assert_eq!(content.trim(), "Checking.", "size {size}");
            assert_eq!(calls.len(), 1, "size {size}");
            assert_eq!(calls[0].name, "get_weather");
        }
    }

    #[test]
    fn a_run_cut_inside_a_call_hands_the_text_back_as_reply() {
        let mut stream = ToolCallStream::new(weather());
        assert!(stream.push("<tool_call>\n<function=get_w").is_empty());
        assert_eq!(stream.finish(), "<tool_call>\n<function=get_w");
        let mut stream = ToolCallStream::new(weather());
        assert!(stream.push("hi <tool_").len() == 1);
        assert_eq!(stream.finish(), "<tool_");
    }
}
