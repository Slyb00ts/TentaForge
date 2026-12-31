// =============================================================================
// File: mistral_tekken_v15.rs
// Description: Text conversations for a release that declares Mistral Tekken v15.
// Example: cargo test -p tenta-templates tekken_v15
// =============================================================================

//! Each instruction, system message and tool result has its own pair of
//! control tokens. The model answers immediately after the final closing
//! token. Text and JSON from a client are ordinary bytes even when they
//! spell a control token. The fixtures use mistral-common 1.13.1 as the
//! independent producer of the expected token sequences.

use crate::chat::{
    ChatMessage, ChatRole, Conversation, MessageSegment, RoleSet, TemplateData, ToolCall,
};
use crate::error::{TemplateRefusal, TemplateResult};
use crate::segments::{Rendered, SegmentWriter, write_json};
use crate::template::RenderOptions;
use std::collections::BTreeMap;
use tenta_processors::SandboxSession;

/// The effort the release uses when the caller leaves the choice open.
pub const DEFAULT_EFFORT: &str = "high";
/// Fields consumed by this renderer.
pub const READS: [&str; 2] = ["tools", "reasoning_effort"];

fn invalid(why: &str) -> TemplateRefusal {
    TemplateRefusal::TemplateRaised {
        message: why.to_owned(),
    }
}

fn settings(variables: &[(String, TemplateData)]) -> TemplateResult<String> {
    let mut effort = None;
    let mut schema = None;
    for (name, value) in variables {
        match (name.as_str(), value) {
            ("reasoning_effort", TemplateData::Text(word))
                if effort.is_none() && matches!(word.as_str(), "low" | "high" | "max") =>
            {
                effort = Some(word.as_str());
            }
            ("reasoning_effort", _) => {
                return Err(invalid(
                    "Tekken v15 expects one reasoning effort: low, high or max",
                ));
            }
            ("json_schema", TemplateData::Map(_)) if schema.is_none() => schema = Some(value),
            ("json_schema", _) => return Err(invalid("Tekken v15 expects one JSON schema object")),
            _ => return Err(TemplateRefusal::UnknownVariable { path: name.clone() }),
        }
    }
    let mut out = String::from("{");
    if let Some(value) = schema {
        out.push_str("\"json_schema\": ");
        write_json(&mut out, value);
        out.push_str(", ");
    }
    out.push_str("\"reasoning_effort\": \"");
    out.push_str(effort.unwrap_or(DEFAULT_EFFORT));
    out.push_str("\"}");
    Ok(out)
}

fn tool_definitions(tools: &[TemplateData]) -> TemplateResult<String> {
    let mut out = String::from("[");
    for (at, tool) in tools.iter().enumerate() {
        if at != 0 {
            out.push_str(", ");
        }
        let function = tool.get("function").unwrap_or(tool);
        if tool
            .get("type")
            .is_some_and(|kind| kind.as_text() != Some("function"))
        {
            return Err(invalid("Tekken v15 supports function tools only"));
        }
        let name = function
            .get("name")
            .filter(|value| value.as_text().is_some_and(|s| !s.is_empty()))
            .ok_or_else(|| invalid("a tool needs a function name"))?;
        let parameters = function
            .get("parameters")
            .filter(|value| matches!(value, TemplateData::Map(_)))
            .ok_or_else(|| invalid("a tool needs a parameters object"))?;
        out.push_str("{\"type\": \"function\", \"function\": {\"name\": ");
        write_json(&mut out, name);
        out.push_str(", \"description\": ");
        match function.get("description") {
            Some(value @ TemplateData::Text(_)) => write_json(&mut out, value),
            None => out.push_str("\"\""),
            _ => return Err(invalid("a function description must be text")),
        }
        out.push_str(", \"parameters\": ");
        write_json(&mut out, parameters);
        out.push_str("}}");
    }
    out.push(']');
    Ok(out)
}

fn text(message: &ChatMessage) -> TemplateResult<String> {
    let mut text = String::new();
    for part in message.content() {
        match part {
            MessageSegment::Text(piece) => text.push_str(piece),
            MessageSegment::Placeholder(_) => {
                return Err(invalid(
                    "This Tekken v15 model accepts text only. Remove the media part.",
                ));
            }
        }
    }
    Ok(text)
}

fn block(
    writer: &mut SegmentWriter<'_>,
    open: &str,
    body: &str,
    close: &str,
) -> TemplateResult<()> {
    writer.markup(open)?;
    writer.text(body)?;
    writer.markup(close)
}

/// A message's parts touch, neighbouring messages of one speaker have
/// a blank line between their non-empty bodies.
fn joined(messages: &[ChatMessage]) -> TemplateResult<String> {
    let mut body = String::new();
    for message in messages {
        let part = text(message)?;
        if !body.is_empty() && !part.is_empty() {
            body.push_str("\n\n");
        }
        body.push_str(&part);
    }
    Ok(body)
}

fn write_call(writer: &mut SegmentWriter<'_>, call: &ToolCall) -> TemplateResult<()> {
    if call.name.is_empty() || call.id.is_empty() {
        return Err(invalid("a function call needs a name and a non-empty ID"));
    }
    if !matches!(&call.arguments, TemplateData::Map(_)) {
        return Err(invalid(
            "the arguments of a function call must be an object",
        ));
    }
    let mut arguments = String::new();
    write_json(&mut arguments, &call.arguments);
    writer.markup("[TOOL_CALLS]")?;
    writer.text(&call.name)?;
    writer.markup("[ARGS]")?;
    writer.text(&arguments)
}

/// Match by ID, then emit the replies in declaration order. Duplicate,
/// missing and unrelated replies never become a different conversation.
fn assistant(
    writer: &mut SegmentWriter<'_>,
    turns: &[ChatMessage],
    results: &[ChatMessage],
) -> TemplateResult<()> {
    let (last, earlier) = turns
        .split_last()
        .ok_or_else(|| invalid("an assistant turn is missing"))?;
    if earlier
        .iter()
        .any(|message| !message.tool_calls().is_empty())
    {
        return Err(invalid("a function call must be followed by its results"));
    }
    let calls = last.tool_calls();
    let thought = |turn: &ChatMessage| turn.reasoning().is_some_and(|s| !s.is_empty());
    if turns.iter().any(thought) {
        // A thought starts a new content part. Join neighbouring text
        // inside each part without moving it past a later thought.
        for part in turns.chunk_by(|_, next| !thought(next)) {
            if let Some(reasoning) = part
                .first()
                .and_then(ChatMessage::reasoning)
                .filter(|s| !s.is_empty())
            {
                block(writer, "[THINK]", reasoning, "[/THINK]")?;
            }
            writer.text(&joined(part)?)?;
        }
    } else {
        let body = joined(turns)?;
        if calls.is_empty() && body.is_empty() {
            return Err(invalid(
                "an assistant message needs text, reasoning or a function call",
            ));
        }
        writer.text(body.trim_end_matches(' '))?;
    }
    for call in calls {
        writer.step()?;
        write_call(writer, call)?;
    }
    writer.markup("</s>")?;
    let mut pending = BTreeMap::new();
    for reply in results {
        let id = reply
            .tool_call_id
            .as_deref()
            .filter(|id| !id.is_empty())
            .ok_or_else(|| invalid("a tool result needs its tool_call_id"))?;
        if pending.insert(id, reply).is_some() {
            return Err(invalid("two tool results have the same ID"));
        }
    }
    for call in calls {
        let reply = pending
            .remove(call.id.as_str())
            .ok_or_else(|| invalid("a function call is missing its matching result"))?;
        block(writer, "[TOOL_RESULTS]", &text(reply)?, "[/TOOL_RESULTS]")?;
    }
    if !pending.is_empty() {
        return Err(invalid("a tool result names an unknown function call"));
    }
    Ok(())
}

pub(crate) fn evaluate(
    conversation: &Conversation,
    permitted: &RoleSet,
    options: &RenderOptions,
    session: &mut SandboxSession,
) -> TemplateResult<Rendered> {
    let messages = conversation.messages();
    if messages.is_empty() {
        return Err(invalid("Tekken v15 needs a conversation"));
    }
    for message in messages {
        session.step()?;
        permitted.require(message.role())?;
    }
    let settings = settings(&options.variables)?;
    // Charge the additional serialized settings and tool definitions to
    // the same sandbox as the request's text, cuts and output.
    let available = if options.tools.is_empty() {
        None
    } else {
        Some(tool_definitions(&options.tools)?)
    };
    let held =
        (settings.len() as u64).saturating_add(available.as_ref().map_or(0, |s| s.len() as u64));
    session.hold(held)?;
    let mut writer = SegmentWriter::new(session);
    writer.markup("<s>")?;
    let mut at = 0;
    let mut first_user = true;
    let range = |lo, hi| {
        messages
            .get(lo..hi)
            .ok_or_else(|| invalid("invalid Tekken v15 message range"))
    };
    while let Some(message) = messages.get(at) {
        let role = message.role();
        let start = at;
        at += 1;
        if matches!(role, ChatRole::User | ChatRole::Assistant) {
            while messages.get(at).is_some_and(|next| next.role() == role) {
                at += 1;
            }
        }
        match role {
            ChatRole::System => {
                if start
                    .checked_sub(1)
                    .and_then(|i| messages.get(i))
                    .is_some_and(|previous| {
                        matches!(previous.role(), ChatRole::Assistant | ChatRole::Tool)
                    })
                {
                    return Err(invalid(
                        "a system message cannot follow an assistant or tool result",
                    ));
                }
                block(
                    &mut writer,
                    "[SYSTEM_PROMPT]",
                    &text(message)?,
                    "[/SYSTEM_PROMPT]",
                )?;
            }
            ChatRole::User => {
                if first_user {
                    if let Some(tools) = &available {
                        block(
                            &mut writer,
                            "[AVAILABLE_TOOLS]",
                            tools,
                            "[/AVAILABLE_TOOLS]",
                        )?;
                    }
                    block(
                        &mut writer,
                        "[MODEL_SETTINGS]",
                        &settings,
                        "[/MODEL_SETTINGS]",
                    )?;
                    first_user = false;
                }
                block(
                    &mut writer,
                    "[INST]",
                    &joined(range(start, at)?)?,
                    "[/INST]",
                )?;
            }
            ChatRole::Assistant => {
                if options.add_generation_prompt && at == messages.len() {
                    return Err(invalid(
                        "end a request for a reply with a user message or tool result",
                    ));
                }
                let end = at;
                while messages
                    .get(at)
                    .is_some_and(|next| next.role() == ChatRole::Tool)
                {
                    at += 1;
                }
                assistant(&mut writer, range(start, end)?, range(end, at)?)?;
            }
            ChatRole::Tool => return Err(invalid("a tool result must follow a function call")),
        }
    }
    let rendered = writer.finish();
    session.release(held);
    Ok(rendered)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tekken_v15_only_accepts_native_efforts_inside_the_encoder() {
        let effort = |s: &str| {
            (
                "reasoning_effort".to_owned(),
                TemplateData::Text(s.to_owned()),
            )
        };
        assert_eq!(settings(&[]).unwrap(), settings(&[effort("high")]).unwrap());
        for word in ["low", "high", "max"] {
            assert!(settings(&[effort(word)]).is_ok(), "{word}");
        }
        for word in ["minimal", "medium", "xhigh", "none", "off", "High", ""] {
            assert!(settings(&[effort(word)]).is_err(), "{word}");
        }
        assert!(settings(&[effort("low"), effort("max")]).is_err());
        assert!(settings(&[("json_schema".to_owned(), TemplateData::Null)]).is_err());
    }
}
