// =============================================================================
// File: protobuf.rs
// Description: Checked protobuf wire framing with borrowed length-delimited data and bounded groups.
// Example: read_message([message_bytes], &mut ProtoBudget::new(ProtoLimits::default())?, 0)?
// =============================================================================

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProtoLimits {
    pub source_bytes: u64,
    pub metadata_bytes: u64,
    pub payload_bytes: u64,
    pub fields: u64,
    pub spans: u64,
    pub values: u64,
    pub depth: u32,
}
impl Default for ProtoLimits {
    fn default() -> Self {
        Self {
            source_bytes: 1 << 40,
            metadata_bytes: 64 << 20,
            payload_bytes: 1 << 40,
            fields: 1_000_000,
            spans: 1_000_000,
            values: 1_000_000,
            depth: 32,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProtoUsage {
    pub metadata_bytes: u64,
    pub payload_bytes: u64,
    pub fields: u64,
    pub spans: u64,
    pub values: u64,
}
#[derive(Debug)]
pub struct ProtoBudget {
    pub limits: ProtoLimits,
    pub usage: ProtoUsage,
}
impl ProtoBudget {
    pub fn new(limits: ProtoLimits) -> Result<Self, ProtoError> {
        if limits.depth == 0 || limits.depth > 64 {
            return Err(ProtoError::InvalidLimits);
        }
        Ok(Self {
            limits,
            usage: ProtoUsage {
                metadata_bytes: 0,
                payload_bytes: 0,
                fields: 0,
                spans: 0,
                values: 0,
            },
        })
    }
    pub fn metadata(&mut self, count: u64) -> Result<(), ProtoError> {
        self.usage.metadata_bytes = self
            .usage
            .metadata_bytes
            .checked_add(count)
            .ok_or(ProtoError::Overflow)?;
        if self.usage.metadata_bytes > self.limits.metadata_bytes {
            return Err(ProtoError::Limit("metadata bytes"));
        }
        Ok(())
    }
    pub fn payload(&mut self, count: u64) -> Result<(), ProtoError> {
        self.usage.payload_bytes = self
            .usage
            .payload_bytes
            .checked_add(count)
            .ok_or(ProtoError::Overflow)?;
        if self.usage.payload_bytes > self.limits.payload_bytes {
            return Err(ProtoError::Limit("payload bytes"));
        }
        Ok(())
    }
    pub fn value(&mut self) -> Result<(), ProtoError> {
        self.usage.values = self
            .usage
            .values
            .checked_add(1)
            .ok_or(ProtoError::Overflow)?;
        if self.usage.values > self.limits.values {
            return Err(ProtoError::Limit("values"));
        }
        Ok(())
    }
    fn span(&mut self) -> Result<(), ProtoError> {
        let next = self
            .usage
            .spans
            .checked_add(1)
            .ok_or(ProtoError::Overflow)?;
        if next > self.limits.spans {
            return Err(ProtoError::Limit("message spans"));
        }
        self.usage.spans = next;
        Ok(())
    }
    fn field(&mut self) -> Result<(), ProtoError> {
        self.usage.fields = self
            .usage
            .fields
            .checked_add(1)
            .ok_or(ProtoError::Overflow)?;
        if self.usage.fields > self.limits.fields {
            return Err(ProtoError::Limit("fields"));
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ProtoError {
    Truncated,
    Overflow,
    InvalidTag,
    InvalidWireType,
    UnexpectedEndGroup,
    InvalidLimits,
    Depth,
    Allocation,
    Limit(&'static str),
}
impl fmt::Display for ProtoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for ProtoError {}

#[derive(Debug, PartialEq, Eq)]
pub enum WireValue<'a> {
    Varint(u64),
    Fixed64(&'a [u8]),
    Bytes(&'a [u8]),
    Group(Vec<Field<'a>>),
    Fixed32(&'a [u8]),
}
#[derive(Debug, PartialEq, Eq)]
pub struct Field<'a> {
    pub(crate) number: u32,
    pub(crate) value: WireValue<'a>,
    pub(crate) raw: &'a [u8],
    pub(crate) value_raw: &'a [u8],
    pub(crate) wire_type: u32,
    pub(crate) value_slots: Option<u64>,
}
impl<'a> Field<'a> {
    pub const fn number(&self) -> u32 {
        self.number
    }
    pub fn value(&self) -> &WireValue<'a> {
        &self.value
    }
    pub fn raw(&self) -> &'a [u8] {
        self.raw
    }
    pub fn value_raw(&self) -> &'a [u8] {
        self.value_raw
    }
    pub const fn wire_type(&self) -> u32 {
        self.wire_type
    }
    pub const fn value_slots(&self) -> Option<u64> {
        self.value_slots
    }
}

/// Reads one bounded unsigned wire varint, including legal noncanonical spellings.
pub fn read_varint(bytes: &[u8], position: &mut usize) -> Result<u64, ProtoError> {
    let mut value = 0u64;
    for lane in 0..10 {
        let byte = *bytes.get(*position).ok_or(ProtoError::Truncated)?;
        *position = position.checked_add(1).ok_or(ProtoError::Overflow)?;
        if lane == 9 && byte > 1 {
            return Err(ProtoError::Overflow);
        }
        value |= u64::from(byte & 127) << (7 * lane);
        if byte & 128 == 0 {
            return Ok(value);
        }
    }
    Err(ProtoError::Overflow)
}

pub fn read_message<'a>(
    messages: impl IntoIterator<Item = &'a [u8]>,
    budget: &mut ProtoBudget,
    depth: u32,
) -> Result<Vec<Field<'a>>, ProtoError> {
    if depth >= budget.limits.depth || depth >= 64 {
        return Err(ProtoError::Depth);
    }
    let mut fields = Vec::new();
    let mut source_bytes = 0u64;
    for bytes in messages {
        budget.span()?;
        source_bytes = source_bytes
            .checked_add(bytes.len() as u64)
            .ok_or(ProtoError::Overflow)?;
        if source_bytes > budget.limits.source_bytes {
            return Err(ProtoError::Limit("source bytes"));
        }
        let mut cursor = Cursor { bytes, position: 0 };
        cursor.fields(budget, depth, None, &mut fields)?;
        #[cfg(test)]
        MERGED_FIELDS.with(|value| value.set(fields.len()));
    }
    Ok(fields)
}

struct Cursor<'a> {
    bytes: &'a [u8],
    position: usize,
}
impl<'a> Cursor<'a> {
    fn slice(&mut self, length: usize) -> Result<&'a [u8], ProtoError> {
        let end = self
            .position
            .checked_add(length)
            .ok_or(ProtoError::Overflow)?;
        let value = self
            .bytes
            .get(self.position..end)
            .ok_or(ProtoError::Truncated)?;
        self.position = end;
        Ok(value)
    }
    fn fields(
        &mut self,
        budget: &mut ProtoBudget,
        depth: u32,
        expected_end: Option<u32>,
        fields: &mut Vec<Field<'a>>,
    ) -> Result<(), ProtoError> {
        if depth >= budget.limits.depth || depth >= 64 {
            return Err(ProtoError::Depth);
        }
        while self.position < self.bytes.len() {
            let start = self.position;
            let tag = read_varint(self.bytes, &mut self.position)?;
            let number = tag >> 3;
            if number == 0 || number > 536_870_911 {
                return Err(ProtoError::InvalidTag);
            }
            budget.metadata((self.position - start) as u64)?;
            budget.field()?;
            let number = number as u32;
            let wire = tag & 7;
            let data_start = self.position;
            let mut value_start = data_start;
            let value = match wire {
                0 => {
                    let value = read_varint(self.bytes, &mut self.position)?;
                    budget.metadata((self.position - data_start) as u64)?;
                    WireValue::Varint(value)
                }
                1 => {
                    let bytes = self.slice(8)?;
                    budget.metadata(8)?;
                    WireValue::Fixed64(bytes)
                }
                2 => {
                    let length = read_varint(self.bytes, &mut self.position)?;
                    budget.metadata((self.position - data_start) as u64)?;
                    value_start = self.position;
                    WireValue::Bytes(
                        self.slice(usize::try_from(length).map_err(|_| ProtoError::Overflow)?)?,
                    )
                }
                3 => {
                    let mut children = Vec::new();
                    self.fields(budget, depth + 1, Some(number), &mut children)?;
                    WireValue::Group(children)
                }
                4 => {
                    if expected_end != Some(number) {
                        return Err(ProtoError::UnexpectedEndGroup);
                    }
                    return Ok(());
                }
                5 => {
                    let bytes = self.slice(4)?;
                    budget.metadata(4)?;
                    WireValue::Fixed32(bytes)
                }
                _ => return Err(ProtoError::InvalidWireType),
            };
            fields.try_reserve(1).map_err(|_| ProtoError::Allocation)?;
            fields.push(Field {
                number,
                value,
                raw: &self.bytes[start..self.position],
                value_raw: &self.bytes[value_start..self.position],
                wire_type: wire as u32,
                value_slots: None,
            });
        }
        if expected_end.is_some() {
            return Err(ProtoError::Truncated);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests/protobuf.rs"]
mod wire_fixture_tests;

#[cfg(test)]
thread_local! {
    static MERGED_FIELDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod merge_budget_tests {
    use super::*;

    #[test]
    fn original_span_charge_stops_before_second_field_retention() {
        let first = [8, 1];
        let second = [8, 2];
        let mut budget = ProtoBudget::new(ProtoLimits {
            spans: 2,
            ..ProtoLimits::default()
        })
        .unwrap();
        let fields = read_message([first.as_slice(), second.as_slice()], &mut budget, 0).unwrap();
        assert_eq!(fields.len(), 2);
        assert_eq!(budget.usage.spans, 2);
        assert_eq!(budget.usage.fields, 2);
        MERGED_FIELDS.with(|value| value.set(0));
        let mut budget = ProtoBudget::new(ProtoLimits {
            spans: 1,
            ..ProtoLimits::default()
        })
        .unwrap();
        let result = read_message([first.as_slice(), second.as_slice()], &mut budget, 0);
        let retained = MERGED_FIELDS.with(std::cell::Cell::get);
        eprintln!(
            "merged_fields_retained={retained}; spans={}; span_limit=1",
            budget.usage.spans
        );
        assert_eq!(retained, 1);
        assert_eq!(budget.usage.spans, 1);
        assert_eq!(budget.usage.fields, 1);
        assert_eq!(result.unwrap_err(), ProtoError::Limit("message spans"));
    }
}
