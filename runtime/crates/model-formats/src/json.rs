// =============================================================================
// File: json.rs
// Description: Strictly bounded JSON source reader for untrusted model-format headers.
// Example: json::read_json(header_bytes, limits, &mut budget)
// =============================================================================

//! Bounded JSON source values preserve raw numeric spelling. Typed consumers enforce their
//! own field grammar; source counters bound work rather than allocator ownership.

use std::collections::BTreeSet;
use std::fmt;

/// The bounds a header parse runs under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JsonLimits {
    /// The deepest nesting admitted. A safetensors header is object → object → array → number,
    /// which is depth three.
    pub depth: u32,
    /// The longest string admitted, in bytes, key or value alike.
    pub string_bytes: u64,
    /// The largest number of values admitted in the whole document, which is what bounds the work
    /// a hostile header can ask for.
    pub values: u64,
    pub number_bytes: u64,
}

/// Aggregate source-grammar usage shared by every document in one collection.
#[derive(Debug)]
pub(crate) struct JsonBudget {
    values: u64,
    string_bytes: u64,
    value_limit: u64,
    string_limit: u64,
    number_bytes: u64,
    number_limit: u64,
}

impl JsonBudget {
    pub(crate) const fn new(value_limit: u64, string_limit: u64, number_limit: u64) -> Self {
        Self {
            values: 0,
            string_bytes: 0,
            value_limit,
            string_limit,
            number_bytes: 0,
            number_limit,
        }
    }

    pub(crate) const fn usage(&self) -> (u64, u64, u64) {
        (self.values, self.string_bytes, self.number_bytes)
    }

    fn charge(
        counter: &mut u64,
        amount: u64,
        limit: u64,
        name: &'static str,
    ) -> Result<(), JsonError> {
        let next = counter
            .checked_add(amount)
            .ok_or(JsonError::AggregateOverflow)?;
        if next > limit {
            return Err(JsonError::AggregateLimitExceeded {
                name,
                value: next,
                limit,
            });
        }
        *counter = next;
        Ok(())
    }
}

/// Exact numeric source spelling and its original JSON-relative position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonNumber {
    lexeme: String,
    source_offset: usize,
}

impl JsonNumber {
    pub fn lexeme(&self) -> &str {
        &self.lexeme
    }
    pub const fn source_offset(&self) -> usize {
        self.source_offset
    }
}

/// One value of the admitted grammar.
///
/// Object members keep their file order and are a `Vec` rather than a map: the reader already
/// refuses a duplicate key, so ordering carries no ambiguity, and a caller that wants a specific
/// member asks for it by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JsonValue {
    Object(Vec<(String, JsonValue)>),
    Array(Vec<JsonValue>),
    Text(String),
    Number(JsonNumber),
    Bool(bool),
    Null,
}

impl JsonValue {
    pub fn as_object(&self) -> Option<&[(String, Self)]> {
        if let Self::Object(value) = self {
            Some(value)
        } else {
            None
        }
    }
    pub fn as_array(&self) -> Option<&[Self]> {
        if let Self::Array(value) = self {
            Some(value)
        } else {
            None
        }
    }
    pub fn as_text(&self) -> Option<&str> {
        if let Self::Text(value) = self {
            Some(value)
        } else {
            None
        }
    }
    pub fn as_unsigned(&self) -> Result<Option<u64>, JsonError> {
        let Self::Number(number) = self else {
            return Ok(None);
        };
        let raw = number.lexeme.as_bytes();
        if raw.is_empty()
            || !raw.iter().all(u8::is_ascii_digit)
            || (raw.len() > 1 && raw.first() == Some(&b'0'))
        {
            return Err(JsonError::NumberNotUnsignedInteger {
                offset: number.source_offset,
            });
        }
        let mut value = 0u64;
        for byte in raw {
            value = value
                .checked_mul(10)
                .and_then(|n| n.checked_add(u64::from(byte - b'0')))
                .ok_or(JsonError::NumberOverflow)?;
        }
        Ok(Some(value))
    }
}

/// Looks one member up by name, in an object the reader already proved has no duplicate keys.
pub(crate) fn member<'a>(members: &'a [(String, JsonValue)], key: &str) -> Option<&'a JsonValue> {
    members
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
}

/// Why a header was refused.
///
/// Public because a safetensors refusal can be a header-grammar refusal, and a caller that has to
/// tell a truncated file from an unsupported one needs to see which.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JsonError {
    AggregateOverflow,
    AggregateLimitExceeded {
        name: &'static str,
        value: u64,
        limit: u64,
    },
    /// The document ended in the middle of a value.
    UnexpectedEnd,
    /// A byte that cannot start or continue the value being read.
    UnexpectedByte {
        offset: usize,
        byte: u8,
    },
    /// Bytes after the top-level object that are not whitespace.
    TrailingBytes {
        offset: usize,
    },
    /// The top-level value is not an object.
    NotAnObject,
    /// Nesting deeper than the limit.
    DepthExceeded {
        limit: u32,
    },
    /// More values than the limit.
    ValueLimitExceeded {
        limit: u64,
    },
    /// A string longer than the limit.
    StringTooLong {
        limit: u64,
    },
    /// The same key twice in one object.
    DuplicateKey(String),
    /// An unescaped byte below 0x20 inside a string.
    ControlCharacterInString {
        offset: usize,
    },
    /// An escape this grammar does not admit.
    UnsupportedEscape {
        byte: u8,
    },
    /// A malformed JSON numeric spelling.
    InvalidNumber {
        offset: usize,
    },
    NumberTooLong {
        limit: u64,
    },
    /// A `\u` escape whose four digits are not hexadecimal.
    InvalidHexEscape,
    /// A surrogate half with no matching partner.
    LoneSurrogate,
    /// A number that is negative, fractional or exponential.
    NumberNotUnsignedInteger {
        offset: usize,
    },
    /// A number that does not fit `u64`.
    NumberOverflow,
    /// A string whose bytes are not UTF-8.
    InvalidUtf8,
}

impl fmt::Display for JsonError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for JsonError {}

/// Reads one JSON source value under the given bounds.
///
/// Whitespace after the object is skipped, because the safetensors writer pads the header region
/// with spaces so the data section starts on an eight-byte boundary. Anything else after it is a
/// refusal.
pub(crate) fn read_json(
    bytes: &[u8],
    limits: JsonLimits,
    budget: &mut JsonBudget,
) -> Result<JsonValue, JsonError> {
    let mut parser = Parser {
        bytes,
        position: 0,
        limits,
        values: 0,
        budget,
    };
    parser.skip_whitespace();
    let value = parser.parse_value(0)?;
    parser.skip_whitespace();
    if parser.position != parser.bytes.len() {
        return Err(JsonError::TrailingBytes {
            offset: parser.position,
        });
    }
    Ok(value)
}

struct Parser<'a, 'b> {
    bytes: &'a [u8],
    position: usize,
    limits: JsonLimits,
    values: u64,
    budget: &'b mut JsonBudget,
}

impl Parser<'_, '_> {
    fn peek(&self) -> Result<u8, JsonError> {
        self.bytes
            .get(self.position)
            .copied()
            .ok_or(JsonError::UnexpectedEnd)
    }

    fn next_byte(&mut self) -> Result<u8, JsonError> {
        let byte = self.peek()?;
        self.position += 1;
        Ok(byte)
    }

    fn expect_byte(&mut self, byte: u8) -> Result<(), JsonError> {
        let found = self.next_byte()?;
        if found == byte {
            Ok(())
        } else {
            Err(JsonError::UnexpectedByte {
                offset: self.position - 1,
                byte: found,
            })
        }
    }

    fn skip_whitespace(&mut self) {
        while let Some(byte) = self.bytes.get(self.position) {
            if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
                self.position += 1;
            } else {
                return;
            }
        }
    }

    fn count_value(&mut self) -> Result<(), JsonError> {
        self.values = self
            .values
            .checked_add(1)
            .ok_or(JsonError::ValueLimitExceeded {
                limit: self.limits.values,
            })?;
        if self.values > self.limits.values {
            return Err(JsonError::ValueLimitExceeded {
                limit: self.limits.values,
            });
        }
        JsonBudget::charge(
            &mut self.budget.values,
            1,
            self.budget.value_limit,
            "json_values",
        )?;
        Ok(())
    }

    fn parse_value(&mut self, depth: u32) -> Result<JsonValue, JsonError> {
        self.count_value()?;
        match self.peek()? {
            b'{' => Ok(JsonValue::Object(self.parse_object(depth)?)),
            b'[' => Ok(JsonValue::Array(self.parse_array(depth)?)),
            b'"' => Ok(JsonValue::Text(self.parse_string()?)),
            b'0'..=b'9' | b'-' => Ok(JsonValue::Number(self.parse_number()?)),
            b't' => {
                self.parse_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.parse_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'n' => {
                self.parse_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            byte => Err(JsonError::UnexpectedByte {
                offset: self.position,
                byte,
            }),
        }
    }

    fn parse_object(&mut self, depth: u32) -> Result<Vec<(String, JsonValue)>, JsonError> {
        if depth >= self.limits.depth {
            return Err(JsonError::DepthExceeded {
                limit: self.limits.depth,
            });
        }
        self.expect_byte(b'{')?;
        let mut members: Vec<(String, JsonValue)> = Vec::new();
        let mut seen: BTreeSet<String> = BTreeSet::new();
        self.skip_whitespace();
        if self.peek()? == b'}' {
            self.position += 1;
            return Ok(members);
        }
        loop {
            self.skip_whitespace();
            let key = self.parse_string()?;
            if !seen.insert(key.clone()) {
                return Err(JsonError::DuplicateKey(key));
            }
            self.skip_whitespace();
            self.expect_byte(b':')?;
            self.skip_whitespace();
            let value = self.parse_value(depth + 1)?;
            members.push((key, value));
            self.skip_whitespace();
            match self.next_byte()? {
                b',' => {}
                b'}' => return Ok(members),
                byte => {
                    return Err(JsonError::UnexpectedByte {
                        offset: self.position - 1,
                        byte,
                    });
                }
            }
        }
    }

    fn parse_array(&mut self, depth: u32) -> Result<Vec<JsonValue>, JsonError> {
        if depth >= self.limits.depth {
            return Err(JsonError::DepthExceeded {
                limit: self.limits.depth,
            });
        }
        self.expect_byte(b'[')?;
        let mut elements: Vec<JsonValue> = Vec::new();
        self.skip_whitespace();
        if self.peek()? == b']' {
            self.position += 1;
            return Ok(elements);
        }
        loop {
            self.skip_whitespace();
            elements.push(self.parse_value(depth + 1)?);
            self.skip_whitespace();
            match self.next_byte()? {
                b',' => {}
                b']' => return Ok(elements),
                byte => {
                    return Err(JsonError::UnexpectedByte {
                        offset: self.position - 1,
                        byte,
                    });
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.expect_byte(b'"')?;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let offset = self.position;
            let byte = self.next_byte()?;
            match byte {
                b'"' => {
                    return String::from_utf8(out).map_err(|_| JsonError::InvalidUtf8);
                }
                b'\\' => {
                    self.parse_escape(&mut out)?;
                }
                0x00..=0x1f => {
                    return Err(JsonError::ControlCharacterInString { offset });
                }
                other => self.append_string(&mut out, &[other])?,
            }
            if out.len() as u64 > self.limits.string_bytes {
                return Err(JsonError::StringTooLong {
                    limit: self.limits.string_bytes,
                });
            }
        }
    }

    fn append_string(&mut self, out: &mut Vec<u8>, bytes: &[u8]) -> Result<(), JsonError> {
        let length = out
            .len()
            .checked_add(bytes.len())
            .ok_or(JsonError::AggregateOverflow)?;
        if length as u64 > self.limits.string_bytes {
            return Err(JsonError::StringTooLong {
                limit: self.limits.string_bytes,
            });
        }
        JsonBudget::charge(
            &mut self.budget.string_bytes,
            bytes.len() as u64,
            self.budget.string_limit,
            "decoded_string_bytes",
        )?;
        out.extend_from_slice(bytes);
        Ok(())
    }

    fn parse_escape(&mut self, out: &mut Vec<u8>) -> Result<(), JsonError> {
        let byte = self.next_byte()?;
        let escaped = match byte {
            b'"' => b'"',
            b'\\' => b'\\',
            b'/' => b'/',
            b'b' => 0x08,
            b'f' => 0x0c,
            b'n' => b'\n',
            b'r' => b'\r',
            b't' => b'\t',
            b'u' => {
                let scalar = self.parse_unicode_escape()?;
                let mut buffer = [0u8; 4];
                return self.append_string(out, scalar.encode_utf8(&mut buffer).as_bytes());
            }
            _ => return Err(JsonError::UnsupportedEscape { byte }),
        };
        self.append_string(out, &[escaped])
    }

    /// Reads the four digits after `\u`, joining a surrogate pair and refusing a lone half.
    fn parse_unicode_escape(&mut self) -> Result<char, JsonError> {
        let first = self.parse_hex4()?;
        let scalar = match first {
            0xd800..=0xdbff => {
                // A high surrogate is only half a scalar. The low half has to follow immediately,
                // and its absence is a lone surrogate rather than a generic syntax complaint.
                let paired = self.bytes.get(self.position) == Some(&b'\\')
                    && self.bytes.get(self.position + 1) == Some(&b'u');
                if !paired {
                    return Err(JsonError::LoneSurrogate);
                }
                self.position += 2;
                let second = self.parse_hex4()?;
                if !(0xdc00..=0xdfff).contains(&second) {
                    return Err(JsonError::LoneSurrogate);
                }
                0x1_0000 + ((u32::from(first) - 0xd800) << 10) + (u32::from(second) - 0xdc00)
            }
            0xdc00..=0xdfff => return Err(JsonError::LoneSurrogate),
            other => u32::from(other),
        };
        // `char::from_u32` refuses surrogates and values above the Unicode range; both are already
        // excluded above, so this arm exists to keep the conversion total rather than to be taken.
        char::from_u32(scalar).ok_or(JsonError::LoneSurrogate)
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let mut value: u16 = 0;
        for _ in 0..4 {
            let digit = match self.next_byte()? {
                byte @ b'0'..=b'9' => u16::from(byte - b'0'),
                byte @ b'a'..=b'f' => u16::from(byte - b'a') + 10,
                byte @ b'A'..=b'F' => u16::from(byte - b'A') + 10,
                _ => return Err(JsonError::InvalidHexEscape),
            };
            value = value * 16 + digit;
        }
        Ok(value)
    }

    fn parse_literal(&mut self, literal: &[u8]) -> Result<(), JsonError> {
        for byte in literal {
            self.expect_byte(*byte)?;
        }
        Ok(())
    }

    fn parse_number(&mut self) -> Result<JsonNumber, JsonError> {
        let start = self.position;
        if self.bytes.get(self.position) == Some(&b'-') {
            self.position += 1;
        }
        match self.bytes.get(self.position).copied() {
            Some(b'0') => {
                self.position += 1;
                if self
                    .bytes
                    .get(self.position)
                    .is_some_and(u8::is_ascii_digit)
                {
                    return Err(JsonError::InvalidNumber { offset: start });
                }
            }
            Some(b'1'..=b'9') => {
                while self
                    .bytes
                    .get(self.position)
                    .is_some_and(u8::is_ascii_digit)
                {
                    self.position += 1;
                }
            }
            _ => return Err(JsonError::InvalidNumber { offset: start }),
        }
        if self.bytes.get(self.position) == Some(&b'.') {
            self.position += 1;
            self.number_digits(start)?;
        }
        if matches!(self.bytes.get(self.position), Some(b'e' | b'E')) {
            self.position += 1;
            if matches!(self.bytes.get(self.position), Some(b'+' | b'-')) {
                self.position += 1;
            }
            self.number_digits(start)?;
        }
        let raw = self
            .bytes
            .get(start..self.position)
            .ok_or(JsonError::UnexpectedEnd)?;
        let length = u64::try_from(raw.len()).map_err(|_| JsonError::AggregateOverflow)?;
        if length > self.limits.number_bytes {
            return Err(JsonError::NumberTooLong {
                limit: self.limits.number_bytes,
            });
        }
        JsonBudget::charge(
            &mut self.budget.number_bytes,
            length,
            self.budget.number_limit,
            "raw_number_bytes",
        )?;
        let lexeme = std::str::from_utf8(raw)
            .map_err(|_| JsonError::InvalidUtf8)?
            .to_owned();
        Ok(JsonNumber {
            lexeme,
            source_offset: start,
        })
    }

    fn number_digits(&mut self, start: usize) -> Result<(), JsonError> {
        let begin = self.position;
        while self
            .bytes
            .get(self.position)
            .is_some_and(u8::is_ascii_digit)
        {
            self.position += 1;
        }
        if begin == self.position {
            return Err(JsonError::InvalidNumber { offset: start });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: JsonLimits = JsonLimits {
        depth: 4,
        string_bytes: 64,
        values: 32,
        number_bytes: 64,
    };

    fn read(text: &str) -> Result<Vec<(String, JsonValue)>, JsonError> {
        read_json(
            text.as_bytes(),
            LIMITS,
            &mut JsonBudget::new(LIMITS.values, u64::MAX, u64::MAX),
        )
        .and_then(|value| match value {
            JsonValue::Object(members) => Ok(members),
            _ => Err(JsonError::NotAnObject),
        })
    }

    #[test]
    fn a_safetensors_shaped_header_parses_with_padding_after_it() {
        let members = read(r#"{"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}}   "#)
            .expect("header");
        assert_eq!(members.len(), 1);
        let entry = members[0].1.as_object().expect("entry object");
        assert_eq!(
            member(entry, "dtype").and_then(JsonValue::as_text),
            Some("BF16")
        );
        let shape = member(entry, "shape")
            .and_then(JsonValue::as_array)
            .expect("shape");
        assert_eq!(
            shape.iter().map(JsonValue::as_unsigned).collect::<Vec<_>>(),
            vec![Ok(Some(2)), Ok(Some(3))]
        );
    }

    #[test]
    fn literals_and_raw_numbers_preserve_source_without_geometry_coercion() {
        for (text, expected) in [
            (r#"{"a":true}"#, JsonValue::Bool(true)),
            (r#"{"a":null}"#, JsonValue::Null),
        ] {
            let members = read(text).expect("legal literal");
            assert_eq!(members.first().map(|(_, v)| v), Some(&expected));
        }
        for spelling in ["1.5", "1e3", "-1", "-0"] {
            let text = format!("{{\"a\":{spelling}}}");
            let members = read(&text).expect("raw source number");
            let value = member(&members, "a").expect("actual numeric member");
            let JsonValue::Number(number) = value else {
                panic!("expected source number");
            };
            assert_eq!(number.lexeme(), spelling);
            assert_eq!(
                value.as_unsigned(),
                Err(JsonError::NumberNotUnsignedInteger { offset: 5 })
            );
        }
        assert_eq!(
            read(r#"{"a":01}"#),
            Err(JsonError::InvalidNumber { offset: 5 })
        );
    }

    #[test]
    fn a_large_source_number_is_legal_but_strict_u64_projection_overflows() {
        let members = read(r#"{"a":18446744073709551616}"#).expect("exact raw number");
        assert_eq!(
            member(&members, "a").expect("number").as_unsigned(),
            Err(JsonError::NumberOverflow)
        );
    }

    #[test]
    fn duplicate_keys_depth_and_value_count_are_bounded() {
        assert_eq!(
            read(r#"{"a":1,"a":2}"#),
            Err(JsonError::DuplicateKey(String::from("a")))
        );
        assert_eq!(
            read(r#"{"a":{"b":{"c":{"d":{"e":1}}}}}"#),
            Err(JsonError::DepthExceeded { limit: 4 })
        );
        let wide = format!(
            "{{{}}}",
            (0..40)
                .map(|i| format!("\"k{i}\":1"))
                .collect::<Vec<_>>()
                .join(",")
        );
        assert_eq!(
            read_json(
                wide.as_bytes(),
                LIMITS,
                &mut JsonBudget::new(LIMITS.values, u64::MAX, u64::MAX)
            ),
            Err(JsonError::ValueLimitExceeded { limit: 32 })
        );
    }

    #[test]
    fn string_escapes_are_decoded_and_broken_ones_refused() {
        let members = read(r#"{"k":"a\"b\\c\/d\be\ff\ng\rh\tiA😀"}"#).expect("escapes");
        assert_eq!(
            members[0].1.as_text(),
            Some("a\"b\\c/d\u{8}e\u{c}f\ng\rh\tiA\u{1f600}")
        );
        assert_eq!(read(r#"{"k":"\uD83D"}"#), Err(JsonError::LoneSurrogate));
        assert_eq!(read(r#"{"k":"\uDE00"}"#), Err(JsonError::LoneSurrogate));
        assert_eq!(read(r#"{"k":"\uZZZZ"}"#), Err(JsonError::InvalidHexEscape));
        assert_eq!(
            read(r#"{"k":"\q"}"#),
            Err(JsonError::UnsupportedEscape { byte: b'q' })
        );
        assert!(matches!(
            read_json(
                b"{\"k\":\"a\nb\"}",
                LIMITS,
                &mut JsonBudget::new(LIMITS.values, u64::MAX, u64::MAX)
            ),
            Err(JsonError::ControlCharacterInString { .. })
        ));
    }

    #[test]
    fn truncation_trailing_bytes_and_a_non_object_top_level_are_refused() {
        assert_eq!(read(r#"{"a":1"#), Err(JsonError::UnexpectedEnd));
        assert!(matches!(
            read(r#"{"a":1} x"#),
            Err(JsonError::TrailingBytes { .. })
        ));
        assert_eq!(read(r#"[1,2]"#), Err(JsonError::NotAnObject));
        assert_eq!(read(r#""text""#), Err(JsonError::NotAnObject));
        assert_eq!(
            read_json(
                b"",
                LIMITS,
                &mut JsonBudget::new(LIMITS.values, u64::MAX, u64::MAX)
            ),
            Err(JsonError::UnexpectedEnd)
        );
    }

    #[test]
    fn a_string_longer_than_the_limit_is_refused() {
        let long = format!("{{\"k\":\"{}\"}}", "x".repeat(65));
        assert_eq!(
            read_json(
                long.as_bytes(),
                LIMITS,
                &mut JsonBudget::new(LIMITS.values, u64::MAX, u64::MAX)
            ),
            Err(JsonError::StringTooLong { limit: 64 })
        );
    }

    #[test]
    fn header_bytes_that_are_not_utf8_are_refused() {
        let bytes = [b'{', b'"', 0xff, b'"', b':', b'1', b'}'];
        assert_eq!(
            read_json(
                &bytes,
                LIMITS,
                &mut JsonBudget::new(LIMITS.values, u64::MAX, u64::MAX)
            ),
            Err(JsonError::InvalidUtf8)
        );
    }
    #[test]
    fn aggregate_counters_are_shared_and_overflow_without_wrapping() {
        let mut budget = JsonBudget::new(2, 64, 64);
        assert!(read_json(b"{\"a\":1}", LIMITS, &mut budget).is_ok());
        assert_eq!(
            read_json(b"{\"b\":2}", LIMITS, &mut budget),
            Err(JsonError::AggregateLimitExceeded {
                name: "json_values",
                value: 3,
                limit: 2
            })
        );
        let mut counter = u64::MAX;
        assert_eq!(
            JsonBudget::charge(&mut counter, 1, u64::MAX, "json_values"),
            Err(JsonError::AggregateOverflow)
        );
        assert_eq!(counter, u64::MAX);
    }
    #[test]
    fn independent_root_literals_and_number_spelling_have_exact_usage() {
        for (bytes, nodes, numeric_bytes) in [
            (
                include_bytes!("../tests/fixtures/json-source/object.json").as_slice(),
                1,
                0,
            ),
            (
                include_bytes!("../tests/fixtures/json-source/array.json").as_slice(),
                4,
                0,
            ),
            (
                include_bytes!("../tests/fixtures/json-source/string.json").as_slice(),
                1,
                0,
            ),
            (
                include_bytes!("../tests/fixtures/json-source/bool.json").as_slice(),
                1,
                0,
            ),
            (
                include_bytes!("../tests/fixtures/json-source/null.json").as_slice(),
                1,
                0,
            ),
            (
                include_bytes!("../tests/fixtures/json-source/numbers.json").as_slice(),
                8,
                40,
            ),
            (
                include_bytes!("../tests/fixtures/json-source/recursive.json").as_slice(),
                9,
                5,
            ),
        ] {
            let mut budget = JsonBudget::new(32, 256, 128);
            let value = read_json(bytes, LIMITS, &mut budget).expect("independent legal source");
            let (actual_nodes, _, actual_numeric) = budget.usage();
            assert_eq!(actual_nodes, nodes);
            assert_eq!(actual_numeric, numeric_bytes);
            if let JsonValue::Number(number) = value {
                assert!(!number.lexeme().is_empty());
            }
        }
        let mut budget = JsonBudget::new(8, 64, 64);
        let value = read_json(b"18446744073709551615", LIMITS, &mut budget).expect("maximum u64");
        assert_eq!(value.as_unsigned(), Ok(Some(u64::MAX)));
    }

    #[test]
    fn independent_source_forms_keep_their_actual_root_and_unicode() {
        let mut budget = JsonBudget::new(64, 256, 128);
        assert_eq!(
            read_json(
                include_bytes!("../tests/fixtures/json-source/bool.json"),
                LIMITS,
                &mut budget
            ),
            Ok(JsonValue::Bool(true))
        );
        assert_eq!(
            read_json(
                include_bytes!("../tests/fixtures/json-source/null.json"),
                LIMITS,
                &mut budget
            ),
            Ok(JsonValue::Null)
        );
        assert_eq!(
            read_json(
                include_bytes!("../tests/fixtures/json-source/string.json"),
                LIMITS,
                &mut budget
            ),
            Ok(JsonValue::Text("😀".into()))
        );
        let value = read_json(
            include_bytes!("../tests/fixtures/json-source/numbers.json"),
            LIMITS,
            &mut budget,
        )
        .expect("literal numbers");
        let forms: Vec<_> = value
            .as_array()
            .expect("actual array")
            .iter()
            .map(|value| match value {
                JsonValue::Number(number) => Some(number.lexeme()),
                _ => None,
            })
            .collect();
        assert_eq!(
            forms,
            vec![
                Some("-0"),
                Some("-12"),
                Some("1.0"),
                Some("1e0"),
                Some("1E+02"),
                Some("1e-2"),
                Some("18446744073709551616")
            ]
        );
    }

    #[test]
    fn exact_local_and_shared_number_limits_refuse_before_numeric_growth() {
        let limits = JsonLimits {
            number_bytes: 3,
            ..LIMITS
        };
        let mut exact = JsonBudget::new(8, 64, 3);
        let value = read_json(b"123", limits, &mut exact).expect("exact local numeric cap");
        assert_eq!(value.as_unsigned(), Ok(Some(123)));
        assert_eq!(exact.usage().2, 3);
        let mut budget = JsonBudget::new(8, 64, 4);
        assert!(read_json(b"12", limits, &mut budget).is_ok());
        assert!(read_json(b"34", limits, &mut budget).is_ok());
        assert_eq!(budget.usage().2, 4);
        let mut budget = JsonBudget::new(8, 64, 3);
        assert!(read_json(b"12", limits, &mut budget).is_ok());
        assert_eq!(
            read_json(b"34", limits, &mut budget),
            Err(JsonError::AggregateLimitExceeded {
                name: "raw_number_bytes",
                value: 4,
                limit: 3
            })
        );
        assert_eq!(budget.usage().2, 2);
        assert_eq!(
            read_json(b"1234", limits, &mut budget),
            Err(JsonError::NumberTooLong { limit: 3 })
        );
        assert_eq!(budget.usage().2, 2);
        let mut budget = JsonBudget::new(8, 64, u64::MAX);
        budget.number_bytes = u64::MAX - 1;
        assert_eq!(
            read_json(b"12", limits, &mut budget),
            Err(JsonError::AggregateOverflow)
        );
        assert_eq!(budget.usage().2, u64::MAX - 1);
    }

    #[test]
    fn independent_malformed_number_boundaries_refuse_exactly() {
        for bytes in [b"01".as_slice(), b"1.", b"1e", b"1e+", b"--1"] {
            assert_eq!(
                read_json(bytes, LIMITS, &mut JsonBudget::new(8, 64, 64)),
                Err(JsonError::InvalidNumber { offset: 0 })
            );
        }
        for bytes in [b"+1".as_slice(), b"NaN", b"Infinity"] {
            assert!(matches!(
                read_json(bytes, LIMITS, &mut JsonBudget::new(8, 64, 64)),
                Err(JsonError::UnexpectedByte { offset: 0, .. })
            ));
        }
        assert!(matches!(
            read_json(b"truefalse", LIMITS, &mut JsonBudget::new(8, 64, 64)),
            Err(JsonError::TrailingBytes { offset: 4 })
        ));
    }
}
