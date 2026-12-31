// =============================================================================
// File: segments.rs
// Description: Output ranges, tokenizer boundaries and JSON for declared chat formats.
// Example: writer.segment(&[("question", true)])?;
// =============================================================================

use crate::chat::TemplateData;
use crate::error::TemplateResult;
use crate::provenance::Provenance;
use std::ops::Range;
use tenta_processors::SandboxSession;

/// What a rendering answers beside the session's output: the client's byte ranges and the cuts.
pub(crate) struct Rendered {
    pub(crate) content: Vec<Range<usize>>,
    pub(crate) cuts: Vec<usize>,
}

/// The session's output under construction, a segment at a time.
pub(crate) struct SegmentWriter<'s> {
    session: &'s mut SandboxSession,
    content: Provenance,
    cuts: Vec<usize>,
}

impl<'s> SegmentWriter<'s> {
    pub(crate) fn new(session: &'s mut SandboxSession) -> Self {
        Self {
            session,
            content: Provenance::none(),
            cuts: Vec::new(),
        }
    }

    pub(crate) fn finish(self) -> Rendered {
        Rendered {
            content: self.content.ranges().to_vec(),
            cuts: self.cuts,
        }
    }

    pub(crate) fn step(&mut self) -> TemplateResult<()> {
        self.session.step()?;
        Ok(())
    }

    pub(crate) fn text(&mut self, value: &str) -> TemplateResult<()> {
        self.segment(&[(value, true)])
    }

    /// One segment: its parts, each the template's (`false`) or a client's (`true`). An empty segment is skipped, as
    /// the encoder skips it.
    pub(crate) fn segment(&mut self, parts: &[(&str, bool)]) -> TemplateResult<()> {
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
    pub(crate) fn markup(&mut self, text: &str) -> TemplateResult<()> {
        self.segment(&[(text, false)])
    }
}

/// `json.dumps(value, ensure_ascii=False)`: `", "` between items, `": "` after a key, a map's keys in order.
pub(crate) fn write_json(out: &mut String, value: &TemplateData) {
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
