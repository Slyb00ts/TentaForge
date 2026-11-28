// =============================================================================
// File: json.rs
// Description: A bounded, hand-written JSON reader for the schema documents that arrive from
//              outside the process, and the compact spelling a literal constraint matches against.
// Example: let document = parse_json(text, &GrammarLimits::strict())?;
// =============================================================================

//! A JSON Schema is untrusted input: it arrives with the request, from whoever sent the request.
//! So the reader that takes it apart is written to the same rules as everything else in this crate
//! rather than handed to a parser this workspace does not have.
//!
//! **Every bound is checked before the allocation it describes.** The source length is admitted
//! against [`LimitKind::SourceBytes`] before a single byte is read, the nesting depth against
//! [`LimitKind::NestingDepth`] before a container is entered, and the member count of an object or
//! array against [`LimitKind::Symbols`] before it grows.
//!
//! **Every byte costs.** The reader spends one step of a [`LimitKind::RecognizerSteps`] budget per
//! byte consumed and per key compared, so a document that is legal but pathological — ten thousand
//! members whose duplicate check is quadratic — stops inside a number declared before the document
//! was seen.
//!
//! **No `unwrap`, no indexing.** Every read is `.get(..)`, every addition is checked, and every
//! failure carries the byte offset it stopped at.
//!
//! ## The compact spelling
//!
//! [`JsonValue::to_compact_json`] renders a value with no insignificant whitespace. It is what an
//! `enum` or `const` constraint matches the model's output against, and that makes the constraint
//! narrower than JSON Schema's: a model satisfying `enum: [1]` must emit `1`, not `1 `. Narrower is
//! the safe direction — every output the engine admits still satisfies the schema — and it is the
//! only direction available, because a literal has to be matched byte by byte as it is produced.

use crate::constraint::ConstraintKind;
use crate::error::{ConstraintRefusal, ConstraintResult};
use crate::limits::{Budget, GrammarLimits, LimitKind};
use std::fmt;

/// One JSON value.
///
/// Deliberately **not** `#[non_exhaustive]`: RFC 8259 fixes the set at six, and a seventh JSON type
/// is not a thing that arrives in a later version of this crate.
///
/// An object is an ordered `Vec` of pairs rather than a map. Key order is information — it is what
/// a canonical encoding of a schema hashes — and a map would throw it away.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// The member of an object under `key`, or nothing.
    ///
    /// Nothing for every non-object, because "the `type` of a string" is not a question with an
    /// answer and inventing one is how a schema keyword gets read off the wrong node.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(members) => members
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value),
            Self::Null | Self::Bool(_) | Self::Number(_) | Self::String(_) | Self::Array(_) => None,
        }
    }

    /// The name of this value's JSON type, as `type` spells it.
    ///
    /// `"integer"` is never the answer: it is a schema type, not a value type, and whether a number
    /// is integral is [`Self::is_integral`].
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Bool(_) => "boolean",
            Self::Number(_) => "number",
            Self::String(_) => "string",
            Self::Array(_) => "array",
            Self::Object(_) => "object",
        }
    }

    /// Whether this is a number with no fractional part.
    #[must_use]
    pub fn is_integral(&self) -> bool {
        match self {
            Self::Number(value) => value.is_finite() && value.fract() == 0.0,
            Self::Null | Self::Bool(_) | Self::String(_) | Self::Array(_) | Self::Object(_) => {
                false
            }
        }
    }

    /// The value as a string, or nothing.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(text) => Some(text),
            Self::Null | Self::Bool(_) | Self::Number(_) | Self::Array(_) | Self::Object(_) => None,
        }
    }

    /// The value as a number, or nothing.
    #[must_use]
    pub const fn as_number(&self) -> Option<f64> {
        match self {
            Self::Number(value) => Some(*value),
            Self::Null | Self::Bool(_) | Self::String(_) | Self::Array(_) | Self::Object(_) => None,
        }
    }

    /// The value as a boolean, or nothing.
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            Self::Null | Self::Number(_) | Self::String(_) | Self::Array(_) | Self::Object(_) => {
                None
            }
        }
    }

    /// The value as an array, or nothing.
    #[must_use]
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(items) => Some(items),
            Self::Null | Self::Bool(_) | Self::Number(_) | Self::String(_) | Self::Object(_) => {
                None
            }
        }
    }

    /// The members of an object, or nothing.
    #[must_use]
    pub fn as_object(&self) -> Option<&[(String, Self)]> {
        match self {
            Self::Object(members) => Some(members),
            Self::Null | Self::Bool(_) | Self::Number(_) | Self::String(_) | Self::Array(_) => None,
        }
    }

    /// The value with no insignificant whitespace, which is what a literal constraint matches.
    #[must_use]
    pub fn to_compact_json(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Number(value) => {
                // Rust's `Display` for `f64` is the shortest spelling that round-trips and never
                // uses exponent notation, so it is always a legal JSON number.
                out.push_str(&format!("{value}"));
            }
            Self::String(text) => write_json_string(text, out),
            Self::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            Self::Object(members) => {
                out.push('{');
                for (index, (name, value)) in members.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write_json_string(name, out);
                    out.push(':');
                    value.write_compact(out);
                }
                out.push('}');
            }
        }
    }
}

impl fmt::Display for JsonValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.to_compact_json())
    }
}

/// Writes a JSON string literal, escaping exactly what RFC 8259 requires.
fn write_json_string(text: &str, out: &mut String) {
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if (control as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", control as u32));
            }
            other => out.push(other),
        }
    }
    out.push('"');
}

/// Reads one JSON document, bounded by `limits`.
///
/// Trailing content after the value is a refusal: two documents concatenated is not one document,
/// and reading the first and ignoring the rest is how a schema gets applied that is not the schema
/// that was sent.
pub fn parse_json(text: &str, limits: &GrammarLimits) -> ConstraintResult<JsonValue> {
    limits.admit(LimitKind::SourceBytes, text.len() as u64)?;
    let mut reader = Reader {
        bytes: text.as_bytes(),
        at: 0,
        depth: 0,
        limits: *limits,
        budget: limits.budget(LimitKind::RecognizerSteps),
    };
    reader.skip_whitespace()?;
    let value = reader.value()?;
    reader.skip_whitespace()?;
    if reader.peek().is_some() {
        return Err(malformed(
            reader.at,
            "carries content after the end of the document",
        ));
    }
    Ok(value)
}

/// The refusal this module produces. One constructor, so the kind cannot differ between call sites.
fn malformed(at: usize, reason: &'static str) -> ConstraintRefusal {
    ConstraintRefusal::Malformed {
        kind: ConstraintKind::JsonSchema,
        at,
        reason,
    }
}

struct Reader<'text> {
    bytes: &'text [u8],
    at: usize,
    depth: u64,
    limits: GrammarLimits,
    budget: Budget,
}

impl Reader<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn advance(&mut self) -> ConstraintResult<()> {
        self.budget.spend(1)?;
        self.at = self
            .at
            .checked_add(1)
            .ok_or(ConstraintRefusal::ArithmeticOverflow {
                subject: "a JSON reader offset",
            })?;
        Ok(())
    }

    fn skip_whitespace(&mut self) -> ConstraintResult<()> {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.advance()?;
        }
        Ok(())
    }

    fn enter(&mut self) -> ConstraintResult<()> {
        self.depth = self
            .depth
            .checked_add(1)
            .ok_or(ConstraintRefusal::ArithmeticOverflow {
                subject: "a JSON nesting depth",
            })?;
        self.limits.admit(LimitKind::NestingDepth, self.depth)
    }

    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn value(&mut self) -> ConstraintResult<JsonValue> {
        match self.peek() {
            None => Err(malformed(self.at, "ends where a value was expected")),
            Some(b'n') => self.word(b"null", JsonValue::Null),
            Some(b't') => self.word(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.word(b"false", JsonValue::Bool(false)),
            Some(b'"') => self.string().map(JsonValue::String),
            Some(b'[') => self.array(),
            Some(b'{') => self.object(),
            Some(b'-') => self.number(),
            Some(byte) if byte.is_ascii_digit() => self.number(),
            Some(_) => Err(malformed(
                self.at,
                "begins a value with a byte no JSON value begins with",
            )),
        }
    }

    fn word(&mut self, word: &[u8], value: JsonValue) -> ConstraintResult<JsonValue> {
        let start = self.at;
        for expected in word {
            if self.peek() != Some(*expected) {
                return Err(malformed(
                    start,
                    "begins a literal that is not `null`, `true` or `false`",
                ));
            }
            self.advance()?;
        }
        Ok(value)
    }

    fn string(&mut self) -> ConstraintResult<String> {
        let start = self.at;
        if self.peek() != Some(b'"') {
            return Err(malformed(start, "begins a string without a quotation mark"));
        }
        self.advance()?;
        let mut out = String::new();
        loop {
            let byte = self
                .peek()
                .ok_or(malformed(self.at, "ends inside a string"))?;
            match byte {
                b'"' => {
                    self.advance()?;
                    return Ok(out);
                }
                b'\\' => {
                    self.advance()?;
                    self.escape(&mut out)?;
                }
                control if control < 0x20 => {
                    return Err(malformed(
                        self.at,
                        "carries an unescaped control character inside a string",
                    ));
                }
                other if other < 0x80 => {
                    out.push(char::from(other));
                    self.advance()?;
                }
                _ => {
                    // The input is a `&str` and `self.at` is only ever moved by whole characters,
                    // so what remains is still valid UTF-8 and the next code point is its first.
                    let rest = self
                        .bytes
                        .get(self.at..)
                        .ok_or(malformed(self.at, "reads past the end of the document"))?;
                    let text = std::str::from_utf8(rest).map_err(|_| {
                        malformed(self.at, "carries bytes that are not valid UTF-8")
                    })?;
                    let character = text
                        .chars()
                        .next()
                        .ok_or(malformed(self.at, "ends inside a string"))?;
                    out.push(character);
                    for _ in 0..character.len_utf8() {
                        self.advance()?;
                    }
                }
            }
        }
    }

    fn escape(&mut self, out: &mut String) -> ConstraintResult<()> {
        let byte = self
            .peek()
            .ok_or(malformed(self.at, "ends inside an escape"))?;
        let simple = match byte {
            b'"' => Some('"'),
            b'\\' => Some('\\'),
            b'/' => Some('/'),
            b'b' => Some('\u{8}'),
            b'f' => Some('\u{c}'),
            b'n' => Some('\n'),
            b'r' => Some('\r'),
            b't' => Some('\t'),
            b'u' => None,
            _ => {
                return Err(malformed(self.at, "spells an escape JSON does not have"));
            }
        };
        self.advance()?;
        if let Some(character) = simple {
            out.push(character);
            return Ok(());
        }
        let first = self.hex4()?;
        let code = if (0xD800..=0xDBFF).contains(&first) {
            // A high surrogate is half a code point. The low half has to follow, spelled the same
            // way; anything else is a lone surrogate and is refused rather than replaced.
            if self.peek() != Some(b'\\') {
                return Err(malformed(
                    self.at,
                    "leaves a high surrogate without the low surrogate that completes it",
                ));
            }
            self.advance()?;
            if self.peek() != Some(b'u') {
                return Err(malformed(
                    self.at,
                    "leaves a high surrogate without the low surrogate that completes it",
                ));
            }
            self.advance()?;
            let second = self.hex4()?;
            if !(0xDC00..=0xDFFF).contains(&second) {
                return Err(malformed(
                    self.at,
                    "follows a high surrogate with something that is not a low surrogate",
                ));
            }
            0x1_0000 + ((u32::from(first) - 0xD800) << 10) + (u32::from(second) - 0xDC00)
        } else if (0xDC00..=0xDFFF).contains(&first) {
            return Err(malformed(
                self.at,
                "spells a low surrogate with no high surrogate before it",
            ));
        } else {
            u32::from(first)
        };
        let character = char::from_u32(code).ok_or(malformed(
            self.at,
            "spells an escape that is not a code point",
        ))?;
        out.push(character);
        Ok(())
    }

    fn hex4(&mut self) -> ConstraintResult<u16> {
        let mut value: u16 = 0;
        for _ in 0..4 {
            let byte = self
                .peek()
                .ok_or(malformed(self.at, "ends inside a \\u escape"))?;
            let digit = match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10,
                b'A'..=b'F' => byte - b'A' + 10,
                _ => {
                    return Err(malformed(
                        self.at,
                        "spells a \\u escape with a byte that is not hexadecimal",
                    ));
                }
            };
            value = value
                .checked_mul(16)
                .and_then(|shifted| shifted.checked_add(u16::from(digit)))
                .ok_or(ConstraintRefusal::ArithmeticOverflow {
                    subject: "a \\u escape",
                })?;
            self.advance()?;
        }
        Ok(value)
    }

    fn number(&mut self) -> ConstraintResult<JsonValue> {
        let start = self.at;
        if self.peek() == Some(b'-') {
            self.advance()?;
        }
        match self.peek() {
            Some(b'0') => {
                self.advance()?;
                if self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                    return Err(malformed(start, "spells a number with a leading zero"));
                }
            }
            Some(byte) if byte.is_ascii_digit() => self.digits()?,
            Some(_) | None => {
                return Err(malformed(
                    self.at,
                    "spells a number with no digit where one is required",
                ));
            }
        }
        if self.peek() == Some(b'.') {
            self.advance()?;
            if !self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                return Err(malformed(
                    self.at,
                    "spells a number with no digit after the point",
                ));
            }
            self.digits()?;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.advance()?;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.advance()?;
            }
            if !self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                return Err(malformed(
                    self.at,
                    "spells a number with no digit in the exponent",
                ));
            }
            self.digits()?;
        }
        let slice = self
            .bytes
            .get(start..self.at)
            .ok_or(malformed(start, "reads past the end of the document"))?;
        let text = std::str::from_utf8(slice)
            .map_err(|_| malformed(start, "spells a number with bytes that are not text"))?;
        let value: f64 = text
            .parse()
            .map_err(|_| malformed(start, "spells a number this build cannot read"))?;
        if !value.is_finite() {
            return Err(malformed(
                start,
                "spells a number too large to be a finite value",
            ));
        }
        Ok(JsonValue::Number(value))
    }

    fn digits(&mut self) -> ConstraintResult<()> {
        while self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
            self.advance()?;
        }
        Ok(())
    }

    fn array(&mut self) -> ConstraintResult<JsonValue> {
        self.enter()?;
        self.advance()?;
        let mut items: Vec<JsonValue> = Vec::new();
        self.skip_whitespace()?;
        if self.peek() == Some(b']') {
            self.advance()?;
            self.leave();
            return Ok(JsonValue::Array(items));
        }
        loop {
            self.skip_whitespace()?;
            let next = (items.len() as u64).checked_add(1).ok_or(
                ConstraintRefusal::ArithmeticOverflow {
                    subject: "an array element count",
                },
            )?;
            self.limits.admit(LimitKind::Symbols, next)?;
            items.push(self.value()?);
            self.skip_whitespace()?;
            match self.peek() {
                Some(b',') => self.advance()?,
                Some(b']') => {
                    self.advance()?;
                    self.leave();
                    return Ok(JsonValue::Array(items));
                }
                Some(_) | None => {
                    return Err(malformed(
                        self.at,
                        "leaves an array without a comma or a closing bracket",
                    ));
                }
            }
        }
    }

    fn object(&mut self) -> ConstraintResult<JsonValue> {
        self.enter()?;
        self.advance()?;
        let mut members: Vec<(String, JsonValue)> = Vec::new();
        self.skip_whitespace()?;
        if self.peek() == Some(b'}') {
            self.advance()?;
            self.leave();
            return Ok(JsonValue::Object(members));
        }
        loop {
            self.skip_whitespace()?;
            let key_at = self.at;
            let key = self.string()?;
            // A duplicate key means two schemas for one thing, and picking either of them answers a
            // document nobody sent. The comparison spends budget, so the quadratic scan is bounded.
            for (existing, _) in &members {
                self.budget.spend(1)?;
                if *existing == key {
                    return Err(malformed(key_at, "names one member of an object twice"));
                }
            }
            self.skip_whitespace()?;
            if self.peek() != Some(b':') {
                return Err(malformed(self.at, "leaves an object key without a colon"));
            }
            self.advance()?;
            self.skip_whitespace()?;
            let next = (members.len() as u64).checked_add(1).ok_or(
                ConstraintRefusal::ArithmeticOverflow {
                    subject: "an object member count",
                },
            )?;
            self.limits.admit(LimitKind::Symbols, next)?;
            members.push((key, self.value()?));
            self.skip_whitespace()?;
            match self.peek() {
                Some(b',') => self.advance()?,
                Some(b'}') => {
                    self.advance()?;
                    self.leave();
                    return Ok(JsonValue::Object(members));
                }
                Some(_) | None => {
                    return Err(malformed(
                        self.at,
                        "leaves an object without a comma or a closing brace",
                    ));
                }
            }
        }
    }
}
