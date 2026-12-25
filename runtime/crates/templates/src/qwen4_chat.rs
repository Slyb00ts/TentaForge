// =============================================================================
// File: qwen4_chat.rs
// Description: Qwen4's chat format, a declared format: the release's own Python encoder (`encoding_qwen4.py`, `Qwen4ChatEncoder`) written in Rust, each of its segments a piece the tokenizer encodes on its own.
// Example: qwen4_chat::evaluate(&conversation, &permitted, &options, session)?
// =============================================================================

//! **Why a format and not a template.** Qwen4's release renders a conversation with a program, not with Jinja:
//! `Qwen4ChatEncoder.encode` builds a list of segments, scaffolding (control tokens recognised) and data (never), and
//! the tokenizer encodes each segment on its own. The Jinja template published beside it says itself that a flat
//! string "does not reproduce the encoder's token ids" (a tool result `}` followed by the turn's `\n` is two tokens to
//! the encoder and one to a flat string). So this format is that program, and it answers with the rendering, the
//! bytes a client wrote, and the **cuts**: the offset where each segment begins, at which the tokenizer starts a new
//! piece (`tenta_tokenizer::PromptText::push_cut`).
//!
//! **What is rendered**, as `encode(messages, tools, add_generation_prompt, enable_thinking, reasoning_effort,
//! preserve_thinking)` does (read 2026-12-10):
//!
//! - the thinking controls normalised by `THINKING_MAPPING` (none of either: `high`; a conflict is refused), and a
//!   system turn `Reasoning effort is set to <effort>.` put first;
//! - tools, where declared, appended to that first system turn: `\n\n` where its text is not empty, the `# Tools`
//!   prose, each tool's schema as `json.dumps(tool, ensure_ascii=False)` a line, the call format's example;
//! - a system or user turn: `<|im_start|><role>\n`, its text, `<|im_end|>\n`; a tool turn the same with `\n` before
//!   `<|im_end|>`;
//! - an assistant turn: `<|im_start|>assistant\n`, its think block `<think>…</think>`, the turn's reasoning with its outer
//!   whitespace stripped, or nothing (a turn that carries none; under `preserve_thinking=false` every turn before the last
//!   user turn), its text with the outer whitespace of its first and last text stripped as Python strips it, each
//!   call as `<tool_call>\n`, one data segment `<function=NAME>\n` and per argument `<parameter=KEY>\nVALUE\n</parameter>\n`
//!   then `</function>\n`, and `</tool_call>`; then `<|im_end|>` and `\n`;
//! - the generation prompt `<|im_start|>assistant\n` and `<think>`, and `</think>` too where the effort is `off`.
//!
//! **What the host cannot say, and so is not rendered:** a tool result's call id (the encoder keeps a run of tool turns
//! in order where it cannot match every one, as here), an image, video or audio part (refused by name: the model is
//! served as text).

use crate::chat::{ChatRole, Conversation, MessageSegment, RoleSet, TemplateData};
use crate::error::{TemplateRefusal, TemplateResult};
use crate::provenance::Provenance;
use crate::template::RenderOptions;
use std::ops::Range;
use tenta_processors::SandboxSession;

/// The template names this format reads: a request's tools and its thinking controls.
pub const READS: [&str; 4] = [
    "tools",
    "enable_thinking",
    "reasoning_effort",
    "preserve_thinking",
];

/// The efforts the encoder knows (`SUPPORTED_REASONING_EFFORTS`).
const EFFORTS: [&str; 4] = ["xhigh", "high", "low", "off"];

/// The effort a request that names neither control is rendered at.
pub const DEFAULT_EFFORT: &str = "high";

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// What a rendering answers beside the session's output: the client's byte ranges and the cuts.
pub(crate) struct Rendered {
    pub(crate) content: Vec<Range<usize>>,
    pub(crate) cuts: Vec<usize>,
}

/// The session's output under construction, a segment at a time.
struct Writer<'s> {
    session: &'s mut SandboxSession,
    content: Provenance,
    cuts: Vec<usize>,
}

impl Writer<'_> {
    /// One segment: its parts, each the template's (`false`) or a client's (`true`). An empty segment is skipped, as
    /// the encoder skips it.
    fn segment(&mut self, parts: &[(&str, bool)]) -> TemplateResult<()> {
        if parts.iter().all(|(text, _)| text.is_empty()) {
            return Ok(());
        }
        let at = self.session.output().len();
        if at > 0 && self.cuts.last() != Some(&at) {
            self.cuts.push(at);
        }
        for (text, client) in parts {
            let offset = self.session.output().len();
            self.session.emit(text)?;
            if *client && !text.is_empty() {
                self.content.append(&Provenance::whole(text.len()), offset);
            }
        }
        Ok(())
    }

    /// A scaffolding segment, the template's text.
    fn markup(&mut self, text: &str) -> TemplateResult<()> {
        self.segment(&[(text, false)])
    }
}

/// One turn as the encoder sees it.
struct Turn<'a> {
    role: ChatRole,
    /// Each text part: the text and whether a client wrote it.
    texts: Vec<(&'a str, bool)>,
    calls: &'a [crate::chat::ToolCall],
    /// What an assistant turn thought.
    reasoning: &'a str,
}

fn raised(message: impl Into<String>) -> TemplateRefusal {
    TemplateRefusal::TemplateRaised {
        message: message.into(),
    }
}

/// Renders the conversation into the session's output.
///
/// `pub(crate)`, reachable only from inside [`tenta_processors::Sandbox::run`], as the other formats.
pub(crate) fn evaluate(
    conversation: &Conversation,
    permitted: &RoleSet,
    options: &RenderOptions,
    session: &mut SandboxSession,
) -> TemplateResult<Rendered> {
    let effort = effort_of(&options.variables)?;
    let instruction = format!("Reasoning effort is set to {effort}.");
    let mut turns = vec![Turn {
        role: ChatRole::System,
        texts: vec![(instruction.as_str(), false)],
        calls: &[],
        reasoning: "",
    }];
    // with `preserve_thinking=false` a turn before the last user turn loses its reasoning, as `normalize_messages` drops it
    let drops = options
        .variables
        .iter()
        .any(|(name, value)| name == "preserve_thinking" && *value == TemplateData::Bool(false));
    let users = |message: &crate::chat::ChatMessage| message.role() == ChatRole::User;
    let kept_from = match conversation.messages().iter().rposition(users) {
        Some(last) if drops => last,
        _ => 0,
    };
    for (index, message) in conversation.messages().iter().enumerate() {
        session.step()?;
        permitted.require(message.role())?;
        let mut texts = Vec::with_capacity(message.content().len());
        for segment in message.content() {
            match segment {
                MessageSegment::Text(text) => texts.push((text.as_str(), true)),
                MessageSegment::Placeholder(placeholder) => {
                    return Err(raised(format!(
                        "Qwen4's chat format renders no {:?} part: the model is served as text",
                        placeholder.modality()
                    )));
                }
            }
        }
        turns.push(Turn {
            role: message.role(),
            texts,
            calls: message.tool_calls(),
            reasoning: message
                .reasoning()
                .filter(|_| index >= kept_from)
                .unwrap_or_default(),
        });
    }
    let tools = options
        .tools
        .iter()
        .map(normalized_tool)
        .collect::<TemplateResult<Vec<_>>>()?;
    let tools = tools
        .iter()
        .map(|tool| {
            let mut json = String::new();
            write_json(&mut json, tool);
            json
        })
        .collect::<Vec<_>>();
    let held: u64 = tools.iter().map(|json| json.len() as u64).sum();
    session.hold(held)?;

    let mut writer = Writer {
        session,
        content: Provenance::none(),
        cuts: Vec::new(),
    };
    for (index, turn) in turns.iter().enumerate() {
        writer.session.step()?;
        match turn.role {
            ChatRole::System => {
                writer.markup(&format!("{IM_START}system\n"))?;
                for text in &turn.texts {
                    writer.segment(&[*text])?;
                }
                if index == 0 && !tools.is_empty() {
                    if turn.texts.iter().any(|(text, _)| !text.is_empty()) {
                        writer.markup("\n\n")?;
                    }
                    tools_block(&mut writer, &tools)?;
                }
                writer.markup(&format!("{IM_END}\n"))?;
            }
            ChatRole::User => {
                writer.markup(&format!("{IM_START}user\n"))?;
                for text in &turn.texts {
                    writer.segment(&[*text])?;
                }
                writer.markup(&format!("{IM_END}\n"))?;
            }
            ChatRole::Tool => {
                writer.markup(&format!("{IM_START}tool\n"))?;
                for text in &turn.texts {
                    writer.segment(&[*text])?;
                }
                writer.markup(&format!("\n{IM_END}\n"))?;
            }
            ChatRole::Assistant => assistant(&mut writer, turn)?,
        }
    }
    if options.add_generation_prompt {
        writer.markup(&format!("{IM_START}assistant\n"))?;
        writer.markup(THINK_OPEN)?;
        if effort == "off" {
            writer.markup(THINK_CLOSE)?;
        }
    }
    let Writer { content, cuts, .. } = writer;
    session.release(held);
    Ok(Rendered {
        content: content.ranges().to_vec(),
        cuts,
    })
}

/// The effective effort of the request's thinking controls (`normalize_thinking_controls`).
fn effort_of(variables: &[(String, TemplateData)]) -> TemplateResult<&'static str> {
    let mut thinking: Option<bool> = None;
    let mut effort: Option<&'static str> = None;
    for (name, value) in variables {
        match (name.as_str(), value) {
            ("enable_thinking", TemplateData::Bool(flag)) => thinking = Some(*flag),
            ("reasoning_effort", TemplateData::Text(text)) => {
                effort = Some(
                    EFFORTS
                        .iter()
                        .copied()
                        .find(|known| *known == text)
                        .ok_or_else(|| {
                            raised(format!(
                                "unsupported reasoning_effort value: {text:?}, expected one of {EFFORTS:?}"
                            ))
                        })?,
                );
            }
            ("preserve_thinking", TemplateData::Bool(_))
            | ("enable_thinking" | "reasoning_effort" | "preserve_thinking", TemplateData::Null) => {
            }
            ("enable_thinking" | "reasoning_effort" | "preserve_thinking", _) => {
                return Err(raised(format!("unsupported {name} value: {value:?}")));
            }
            _ => {
                return Err(TemplateRefusal::UnknownVariable { path: name.clone() });
            }
        }
    }
    match (thinking, effort) {
        (None | Some(true), None) => Ok(DEFAULT_EFFORT),
        (Some(false), None | Some("off")) => Ok("off"),
        (None, Some(effort)) => Ok(effort),
        (Some(true), Some(effort)) if effort != "off" => Ok(effort),
        (thinking, effort) => Err(raised(format!(
            "conflict thinking settings: enable_thinking={thinking:?} reasoning_effort={effort:?}"
        ))),
    }
}

/// One tool as `_normalize_tools` writes it: `{"type": "function", "function": …}`.
fn normalized_tool(tool: &TemplateData) -> TemplateResult<TemplateData> {
    let TemplateData::Map(entries) = tool else {
        return Err(raised(format!("unsupported tool spec: {tool:?}")));
    };
    let function = tool.get("function");
    if tool.get("type").and_then(TemplateData::as_text) == Some("function") && function.is_some() {
        return Ok(tool.clone());
    }
    let function = function
        .cloned()
        .unwrap_or_else(|| TemplateData::Map(entries.clone()));
    Ok(TemplateData::Map(vec![
        ("type".to_owned(), TemplateData::Text("function".to_owned())),
        ("function".to_owned(), function),
    ]))
}

/// The tools block of the first system turn (`_render_tools_block`).
fn tools_block(writer: &mut Writer<'_>, tools: &[String]) -> TemplateResult<()> {
    writer.markup(concat!(
        "# Tools\n\n",
        "You may call one or more functions to assist with the user query.\n\n",
        "You are provided with function signatures within <tools></tools> XML tags:\n",
        "<tools>\n",
    ))?;
    for tool in tools {
        writer.segment(&[(tool, true)])?;
        writer.markup("\n")?;
    }
    writer.markup("</tools>\n\nIf you choose to call a function, use exactly this format:\n")?;
    writer.markup(&format!("{TOOL_CALL_OPEN}\n"))?;
    writer.segment(&[(
        concat!(
            "<function={function-name}>\n",
            "<parameter={parameter-name}>\n",
            "{parameter-value}\n",
            "</parameter>\n",
            "</function>\n",
        ),
        false,
    )])?;
    writer.markup(TOOL_CALL_CLOSE)
}

/// An assistant turn (`_render_assistant`).
fn assistant(writer: &mut Writer<'_>, turn: &Turn<'_>) -> TemplateResult<()> {
    writer.markup(&format!("{IM_START}assistant\n"))?;
    // the outer whitespace of the content's first and last text, as Python's `str.strip` reads whitespace
    let mut texts = turn.texts.clone();
    for (text, _) in &mut texts {
        if text.is_empty() {
            continue;
        }
        *text = text.trim_start_matches(is_python_space);
        if !text.is_empty() {
            break;
        }
    }
    for (text, _) in texts.iter_mut().rev() {
        if text.is_empty() {
            continue;
        }
        *text = text.trim_end_matches(is_python_space);
        if !text.is_empty() {
            break;
        }
    }
    writer.markup(THINK_OPEN)?;
    writer.segment(&[(turn.reasoning.trim_matches(is_python_space), true)])?;
    writer.markup(THINK_CLOSE)?;
    for text in &texts {
        writer.segment(&[*text])?;
    }
    for call in turn.calls {
        writer.markup(&format!("{TOOL_CALL_OPEN}\n"))?;
        let values = arguments_of(&call.arguments)?
            .into_iter()
            .map(|(key, value)| (key, text_of(value)))
            .collect::<Vec<_>>();
        let mut parts: Vec<(&str, bool)> =
            vec![("<function=", false), (&call.name, true), (">\n", false)];
        for (key, value) in &values {
            parts.extend([
                ("<parameter=", false),
                (key.as_str(), true),
                (">\n", false),
                (value.as_str(), true),
                ("\n</parameter>\n", false),
            ]);
        }
        parts.push(("</function>\n", false));
        writer.segment(&parts)?;
        writer.markup(TOOL_CALL_CLOSE)?;
    }
    writer.markup(IM_END)?;
    writer.markup("\n")
}

/// A call's arguments as ordered pairs (`_normalize_arguments`): a map's items, a list of maps' items in order, none.
fn arguments_of(arguments: &TemplateData) -> TemplateResult<Vec<(&String, &TemplateData)>> {
    match arguments {
        TemplateData::Null => Ok(Vec::new()),
        TemplateData::Map(entries) => Ok(entries.iter().map(|(key, value)| (key, value)).collect()),
        TemplateData::List(items) => {
            let mut pairs = Vec::new();
            for item in items {
                let TemplateData::Map(entries) = item else {
                    return Err(raised(format!(
                        "list argument element must be dict, got {item:?}"
                    )));
                };
                pairs.extend(entries.iter().map(|(key, value)| (key, value)));
            }
            Ok(pairs)
        }
        other => Err(raised(format!("unsupported arguments type: {other:?}"))),
    }
}

/// An argument's value as text (`_as_text`): text as it is, anything else as `json.dumps(v, ensure_ascii=False)`.
fn text_of(value: &TemplateData) -> String {
    match value {
        TemplateData::Text(text) => text.clone(),
        other => {
            let mut json = String::new();
            write_json(&mut json, other);
            json
        }
    }
}

/// Python's `str.isspace`: Unicode's white space and the separators `\x1c`..`\x1f`.
fn is_python_space(character: char) -> bool {
    character.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&character)
}

/// `json.dumps(value, ensure_ascii=False)`: `", "` between items, `": "` after a key, a map's keys in order.
fn write_json(out: &mut String, value: &TemplateData) {
    match value {
        TemplateData::Text(text) => write_json_string(out, text),
        TemplateData::Integer(number) => out.push_str(&number.to_string()),
        TemplateData::Decimal(number) => out.push_str(number),
        TemplateData::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        TemplateData::Null => out.push_str("null"),
        TemplateData::List(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_json(out, item);
            }
            out.push(']');
        }
        TemplateData::Map(entries) => {
            out.push('{');
            for (index, (key, item)) in entries.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_json_string(out, key);
                out.push_str(": ");
                write_json(out, item);
            }
            out.push('}');
        }
    }
}

/// One string as Python's `json` writes it without `ensure_ascii`: `"`, `\`, `\b`, `\f`, `\n`, `\r`, `\t` escaped by
/// name, every other control character as `\u00xx`, everything else itself.
fn write_json_string(out: &mut String, text: &str) {
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            control if (control as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", control as u32));
            }
            other => out.push(other),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::{effort_of, is_python_space, write_json};
    use crate::chat::TemplateData;

    /// **The thinking controls normalise as `THINKING_MAPPING`**: neither is `high`, `enable_thinking=false` is
    /// `off`, an effort alone is itself, and a contradiction is refused.
    #[test]
    fn the_thinking_controls_normalise_as_the_encoder() {
        let of = |variables: &[(&str, TemplateData)]| {
            effort_of(
                &variables
                    .iter()
                    .map(|(name, value)| ((*name).to_owned(), value.clone()))
                    .collect::<Vec<_>>(),
            )
        };
        let text = |value: &str| TemplateData::Text(value.to_owned());
        assert_eq!(of(&[]).ok(), Some("high"));
        assert_eq!(
            of(&[("enable_thinking", TemplateData::Bool(false))]).ok(),
            Some("off")
        );
        assert_eq!(
            of(&[("enable_thinking", TemplateData::Bool(true))]).ok(),
            Some("high")
        );
        assert_eq!(of(&[("reasoning_effort", text("low"))]).ok(), Some("low"));
        assert_eq!(
            of(&[
                ("enable_thinking", TemplateData::Bool(true)),
                ("reasoning_effort", text("xhigh"))
            ])
            .ok(),
            Some("xhigh")
        );
        assert!(
            of(&[
                ("enable_thinking", TemplateData::Bool(false)),
                ("reasoning_effort", text("low"))
            ])
            .is_err()
        );
        assert!(
            of(&[
                ("enable_thinking", TemplateData::Bool(true)),
                ("reasoning_effort", text("off"))
            ])
            .is_err()
        );
        assert!(of(&[("reasoning_effort", text("max"))]).is_err());
        assert!(of(&[("add_vision_id", TemplateData::Bool(true))]).is_err());
    }

    /// **JSON is written as Python's `json.dumps(…, ensure_ascii=False)`**, and whitespace is Python's.
    #[test]
    fn json_and_whitespace_are_pythons() {
        let mut json = String::new();
        write_json(
            &mut json,
            &TemplateData::Map(vec![
                (
                    "k".to_owned(),
                    TemplateData::List(vec![
                        TemplateData::Integer(1),
                        TemplateData::Bool(true),
                        TemplateData::Null,
                    ]),
                ),
                (
                    "s".to_owned(),
                    TemplateData::Text("ż\"\\\n\u{8}\u{1}".to_owned()),
                ),
            ]),
        );
        assert_eq!(
            json,
            "{\"k\": [1, true, null], \"s\": \"ż\\\"\\\\\\n\\b\\u0001\"}"
        );
        assert!(
            is_python_space('\u{1f}')
                && is_python_space('\u{3000}')
                && !is_python_space('\u{200b}')
        );
    }
}
