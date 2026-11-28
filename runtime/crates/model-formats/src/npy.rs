// =============================================================================
// File: npy.rs
// Description: Bounded data-only NPY framing with preserved storage type, byte order and array order.
// Example: read_npy(bytes, NpyLimits::default(), Some(NpyEndian::Little))?
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NpyEndian {
    Little,
    Big,
}
use std::collections::BTreeSet;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NpyLimits {
    pub header_bytes: u64,
    pub depth: u32,
    pub values: u64,
    pub string_bytes: u64,
    pub token_bytes: u64,
    pub rank: u64,
    pub shape_elements: u64,
}
impl Default for NpyLimits {
    fn default() -> Self {
        Self {
            header_bytes: 64 << 20,
            depth: 16,
            values: 1_000_000,
            string_bytes: 16 << 20,
            token_bytes: 64 << 20,
            rank: 64,
            shape_elements: 1_000_000,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Truncated,
    Overflow,
    Magic,
    Version,
    InvalidLimits,
    Limit(&'static str),
    Literal,
    DuplicateKey,
    InvalidUtf8,
    Schema,
    ObjectPickle,
    UnsupportedStructured,
    UnknownDtype,
    MissingProducerEndian,
    PayloadLength,
    UnsupportedMlxDtype,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoredKind {
    Bool,
    Signed,
    Unsigned,
    Float,
    Complex,
    Void,
    ByteString,
    Unicode,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteOrder {
    Little,
    Big,
    Independent,
    Native(NpyEndian),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredDtype {
    pub spelling: String,
    pub kind: StoredKind,
    pub item_bytes: u64,
    pub order: ByteOrder,
}

/// An explicit release profile permits MLX's V2 convention without changing generic void storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlxSourceProfile {
    V0_31_0,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlxNumericDtype {
    Bool,
    Int8,
    Int16,
    Int32,
    Int64,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
    Float16,
    Float32,
    Float64,
    Bfloat16,
    Complex64,
}
impl StoredDtype {
    pub fn mlx_numeric_dtype(&self, _profile: MlxSourceProfile) -> Result<MlxNumericDtype, Error> {
        use MlxNumericDtype as M;
        use StoredKind as K;
        match (self.kind, self.item_bytes) {
            (K::Bool, 1) => Ok(M::Bool),
            (K::Signed, 1) => Ok(M::Int8),
            (K::Signed, 2) => Ok(M::Int16),
            (K::Signed, 4) => Ok(M::Int32),
            (K::Signed, 8) => Ok(M::Int64),
            (K::Unsigned, 1) => Ok(M::Uint8),
            (K::Unsigned, 2) => Ok(M::Uint16),
            (K::Unsigned, 4) => Ok(M::Uint32),
            (K::Unsigned, 8) => Ok(M::Uint64),
            (K::Float, 2) => Ok(M::Float16),
            (K::Float, 4) => Ok(M::Float32),
            (K::Float, 8) => Ok(M::Float64),
            (K::Void, 2) => Ok(M::Bfloat16),
            (K::Complex, 8) => Ok(M::Complex64),
            _ => Err(Error::UnsupportedMlxDtype),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NpyUsage {
    pub header_bytes: u64,
    pub values: u64,
    pub token_bytes: u64,
    pub shape_elements: u64,
}
#[derive(Debug, PartialEq, Eq)]
pub struct NpyDocument<'a> {
    original_bytes: &'a [u8],
    payload_offset: u64,
    version: (u8, u8),
    raw_header: &'a [u8],
    payload: &'a [u8],
    dtype: StoredDtype,
    shape: Vec<u64>,
    fortran_order: bool,
    byte_strides: Vec<u64>,
    usage: NpyUsage,
}

pub(crate) struct NpyArrayParts {
    pub(crate) version: (u8, u8),
    pub(crate) dtype: StoredDtype,
    pub(crate) shape: Vec<u64>,
    pub(crate) fortran_order: bool,
    pub(crate) byte_strides: Vec<u64>,
    pub(crate) usage: NpyUsage,
}

impl NpyDocument<'_> {
    pub(crate) fn into_array_parts(self) -> NpyArrayParts {
        NpyArrayParts {
            version: self.version,
            dtype: self.dtype,
            shape: self.shape,
            fortran_order: self.fortran_order,
            byte_strides: self.byte_strides,
            usage: self.usage,
        }
    }

    pub const fn version(&self) -> (u8, u8) {
        self.version
    }
    pub fn raw_header(&self) -> &[u8] {
        self.raw_header
    }
    pub fn payload(&self) -> &[u8] {
        self.payload
    }
    pub fn dtype(&self) -> &StoredDtype {
        &self.dtype
    }
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }
    pub const fn fortran_order(&self) -> bool {
        self.fortran_order
    }
    pub fn byte_strides(&self) -> &[u64] {
        &self.byte_strides
    }
    pub fn usage(&self) -> &NpyUsage {
        &self.usage
    }

    pub fn file_len(&self) -> u64 {
        self.original_bytes.len() as u64
    }

    pub fn payload_offset(&self) -> u64 {
        self.payload_offset
    }

    pub fn sha256(&self) -> [u8; 32] {
        use sha2::Digest;
        sha2::Sha256::digest(self.original_bytes).into()
    }
}

#[derive(Debug)]
enum Literal {
    Dict(Vec<(String, Literal)>),
    Tuple(Vec<Literal>),
    List(Vec<Literal>),
    Text(String),
    Integer,
    Extent(u64),
    Bool(bool),
}

pub fn read_npy(
    bytes: &[u8],
    limits: NpyLimits,
    producer_endian: Option<NpyEndian>,
) -> Result<NpyDocument<'_>, Error> {
    if limits.depth == 0
        || limits.depth > 64
        || limits.values == 0
        || limits.string_bytes > limits.token_bytes
    {
        return Err(Error::InvalidLimits);
    }
    if bytes.get(..6).ok_or(Error::Truncated)? != b"\x93NUMPY" {
        return Err(Error::Magic);
    }
    let version = (
        *bytes.get(6).ok_or(Error::Truncated)?,
        *bytes.get(7).ok_or(Error::Truncated)?,
    );
    let (width, latin1) = match version {
        (1, 0) => (2usize, true),
        (2, 0) => (4, true),
        (3, 0) => (4, false),
        _ => return Err(Error::Version),
    };
    let length_bytes = bytes.get(8..8 + width).ok_or(Error::Truncated)?;
    let mut length = 0u64;
    for (shift, &byte) in length_bytes.iter().enumerate() {
        length |= u64::from(byte) << (shift * 8);
    }
    if length > limits.header_bytes {
        return Err(Error::Limit("header bytes"));
    }
    let end = usize::try_from(
        length
            .checked_add((8 + width) as u64)
            .ok_or(Error::Overflow)?,
    )
    .map_err(|_| Error::Overflow)?;
    let raw_header = bytes.get(8 + width..end).ok_or(Error::Truncated)?;
    if !latin1 {
        std::str::from_utf8(raw_header).map_err(|_| Error::InvalidUtf8)?;
    }
    let mut parser = Parser {
        bytes: raw_header,
        position: 0,
        latin1,
        limits,
        values: 0,
        tokens: 0,
        shape_items: 0,
    };
    let Literal::Dict(fields) = parser.value(0, ValueContext::Generic)? else {
        return Err(Error::Schema);
    };
    parser.space();
    if parser.position != raw_header.len() {
        return Err(Error::Literal);
    }
    if fields.len() != 3
        || fields
            .iter()
            .any(|(key, _)| !matches!(key.as_str(), "descr" | "fortran_order" | "shape"))
    {
        return Err(Error::Schema);
    }
    let mut spelling = None;
    let mut fortran_order = None;
    let mut shape_values = None;
    for (name, value) in fields {
        match (name.as_str(), value) {
            ("descr", Literal::Text(text)) => spelling = Some(text),
            ("descr", Literal::List(values) | Literal::Tuple(values)) => {
                drop(values);
                return Err(Error::UnsupportedStructured);
            }
            ("fortran_order", Literal::Bool(order)) => fortran_order = Some(order),
            ("shape", Literal::Tuple(values)) => shape_values = Some(values),
            _ => return Err(Error::Schema),
        }
    }
    let dtype = stored_dtype(spelling.ok_or(Error::Schema)?, producer_endian)?;
    let values = shape_values.ok_or(Error::Schema)?;
    if values.len() as u64 > limits.rank {
        return Err(Error::Limit("rank"));
    }
    if values.len() as u64 > limits.shape_elements {
        return Err(Error::Limit("shape elements"));
    }
    let mut shape = Vec::with_capacity(values.len());
    let mut elements = 1u64;
    for value in values {
        let Literal::Extent(extent) = value else {
            return Err(Error::Schema);
        };
        usize::try_from(extent).map_err(|_| Error::Overflow)?;
        elements = elements.checked_mul(extent).ok_or(Error::Overflow)?;
        shape.push(extent);
    }
    let payload_bytes = elements
        .checked_mul(dtype.item_bytes)
        .ok_or(Error::Overflow)?;
    let payload = bytes.get(end..).ok_or(Error::Truncated)?;
    if payload.len() as u64 != payload_bytes {
        return Err(Error::PayloadLength);
    }
    let fortran_order = fortran_order.ok_or(Error::Schema)?;
    let mut byte_strides = vec![0; shape.len()];
    let mut stride = dtype.item_bytes;
    for lane in 0..shape.len() {
        let axis = if fortran_order {
            lane
        } else {
            shape.len() - 1 - lane
        };
        *byte_strides.get_mut(axis).ok_or(Error::Overflow)? = stride;
        let source_extent = *shape.get(axis).ok_or(Error::Overflow)?;
        let extent = if elements == 0 {
            source_extent.max(1)
        } else {
            source_extent
        };
        stride = stride.checked_mul(extent).ok_or(Error::Overflow)?;
    }
    let shape_elements = shape.len() as u64;
    Ok(NpyDocument {
        original_bytes: bytes,
        payload_offset: u64::try_from(end).map_err(|_| Error::Overflow)?,
        version,
        raw_header,
        payload,
        dtype,
        shape,
        fortran_order,
        byte_strides,
        usage: NpyUsage {
            header_bytes: length,
            values: parser.values,
            token_bytes: parser.tokens,
            shape_elements,
        },
    })
}

/// Parses original scalar storage spelling without admitting numerical execution.
pub fn stored_dtype(
    spelling: String,
    producer_endian: Option<NpyEndian>,
) -> Result<StoredDtype, Error> {
    let bytes = spelling.as_bytes();
    let (marker, at) = match bytes.first() {
        Some(byte @ (b'<' | b'>' | b'|' | b'=')) => (*byte, 1),
        Some(_) => (b'=', 0),
        None => return Err(Error::UnknownDtype),
    };
    let kind = match bytes.get(at) {
        Some(b'O') => return Err(Error::ObjectPickle),
        Some(b'b' | b'?') => StoredKind::Bool,
        Some(b'i') => StoredKind::Signed,
        Some(b'u') => StoredKind::Unsigned,
        Some(b'f') => StoredKind::Float,
        Some(b'c') => StoredKind::Complex,
        Some(b'V') => StoredKind::Void,
        Some(b'S' | b'a') => StoredKind::ByteString,
        Some(b'U') => StoredKind::Unicode,
        _ => return Err(Error::UnknownDtype),
    };
    let size_text = std::str::from_utf8(bytes.get(at + 1..).ok_or(Error::UnknownDtype)?)
        .map_err(|_| Error::UnknownDtype)?;
    if size_text.is_empty() || !size_text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(Error::UnknownDtype);
    }
    let size: u64 = size_text.parse().map_err(|_| Error::Overflow)?;
    let item_bytes = if kind == StoredKind::Unicode {
        size.checked_mul(4).ok_or(Error::Overflow)?
    } else {
        size
    };
    match kind {
        StoredKind::Bool if size != 1 => return Err(Error::UnknownDtype),
        StoredKind::Signed | StoredKind::Unsigned if !matches!(size, 1 | 2 | 4 | 8) => {
            return Err(Error::UnknownDtype);
        }
        StoredKind::Float if !matches!(size, 2 | 4 | 8 | 16) => return Err(Error::UnknownDtype),
        StoredKind::Complex if !matches!(size, 8 | 16 | 32) => return Err(Error::UnknownDtype),
        _ => {}
    }
    let independent = item_bytes <= 1 || matches!(kind, StoredKind::Void | StoredKind::ByteString);
    let order = match marker {
        b'<' => ByteOrder::Little,
        b'>' => ByteOrder::Big,
        b'|' if independent => ByteOrder::Independent,
        b'|' => return Err(Error::UnknownDtype),
        b'=' if independent => ByteOrder::Independent,
        b'=' => ByteOrder::Native(producer_endian.ok_or(Error::MissingProducerEndian)?),
        _ => return Err(Error::UnknownDtype),
    };
    Ok(StoredDtype {
        spelling,
        kind,
        item_bytes,
        order,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ValueContext {
    Generic,
    Shape,
    Extent,
}

#[cfg(test)]
std::thread_local! {
    pub(crate) static SHAPE_CAPACITY: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static SHAPE_ITEMS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct Parser<'a> {
    bytes: &'a [u8],
    position: usize,
    latin1: bool,
    limits: NpyLimits,
    values: u64,
    tokens: u64,
    shape_items: u64,
}
impl Parser<'_> {
    fn peek(&self) -> Result<u8, Error> {
        self.bytes
            .get(self.position)
            .copied()
            .ok_or(Error::Truncated)
    }
    fn take(&mut self) -> Result<u8, Error> {
        let byte = self.peek()?;
        self.position += 1;
        Ok(byte)
    }
    fn expect(&mut self, expected: u8) -> Result<(), Error> {
        if self.take()? != expected {
            return Err(Error::Literal);
        }
        Ok(())
    }
    fn space(&mut self) {
        while self
            .bytes
            .get(self.position)
            .is_some_and(u8::is_ascii_whitespace)
        {
            self.position += 1;
        }
    }
    fn charge(&mut self, count: usize) -> Result<(), Error> {
        self.tokens = self
            .tokens
            .checked_add(count as u64)
            .ok_or(Error::Overflow)?;
        if self.tokens > self.limits.token_bytes {
            return Err(Error::Limit("tokens"));
        }
        Ok(())
    }
    fn value(&mut self, depth: u32, context: ValueContext) -> Result<Literal, Error> {
        if depth >= self.limits.depth {
            return Err(Error::Limit("depth"));
        }
        self.values = self.values.checked_add(1).ok_or(Error::Overflow)?;
        if self.values > self.limits.values {
            return Err(Error::Limit("values"));
        }
        self.space();
        if context == ValueContext::Shape && self.peek()? != b'(' {
            return Err(Error::Schema);
        }
        match self.peek()? {
            b'{' => {
                self.position += 1;
                let mut values = Vec::new();
                let mut keys = BTreeSet::new();
                self.space();
                if self.peek()? == b'}' {
                    self.position += 1;
                    return Ok(Literal::Dict(values));
                }
                loop {
                    self.space();
                    let key = self.string()?;
                    if keys.contains(&key) {
                        return Err(Error::DuplicateKey);
                    }
                    self.charge(key.len())?;
                    keys.insert(key.clone());
                    self.space();
                    self.expect(b':')?;
                    let child_context = if depth == 0 && key == "shape" {
                        ValueContext::Shape
                    } else {
                        ValueContext::Generic
                    };
                    let value = self.value(depth + 1, child_context)?;
                    values.push((key, value));
                    self.space();
                    match self.take()? {
                        b'}' => break,
                        b',' => {
                            self.space();
                            if self.peek()? == b'}' {
                                self.position += 1;
                                break;
                            }
                        }
                        _ => return Err(Error::Literal),
                    }
                }
                Ok(Literal::Dict(values))
            }
            open @ (b'(' | b'[') => {
                self.position += 1;
                let close = if open == b'(' { b')' } else { b']' };
                let mut values = Vec::new();
                self.space();
                let mut trailing_comma = false;
                if self.peek()? != close {
                    loop {
                        if context == ValueContext::Shape {
                            if values.len() as u64 >= self.limits.rank {
                                return Err(Error::Limit("rank"));
                            }
                            if self.shape_items >= self.limits.shape_elements {
                                return Err(Error::Limit("shape elements"));
                            }
                            self.space();
                            if !matches!(self.peek()?, b'0'..=b'9' | b'-') {
                                return Err(Error::Schema);
                            }
                        }
                        let item = self.value(
                            depth + 1,
                            if context == ValueContext::Shape {
                                ValueContext::Extent
                            } else {
                                ValueContext::Generic
                            },
                        )?;
                        if context == ValueContext::Shape {
                            values
                                .try_reserve_exact(1)
                                .map_err(|_| Error::Limit("shape allocation"))?;
                            self.shape_items =
                                self.shape_items.checked_add(1).ok_or(Error::Overflow)?;
                        }
                        values.push(item);
                        #[cfg(test)]
                        if context == ValueContext::Shape {
                            SHAPE_CAPACITY
                                .with(|count| count.set(count.get().max(values.capacity())));
                            SHAPE_ITEMS.with(|count| count.set(count.get() + 1));
                        }
                        self.space();
                        match self.take()? {
                            byte if byte == close => break,
                            b',' => {
                                trailing_comma = true;
                                self.space();
                                if self.peek()? == close {
                                    self.position += 1;
                                    break;
                                }
                            }
                            _ => return Err(Error::Literal),
                        }
                    }
                } else {
                    self.position += 1;
                }
                if open == b'(' && values.len() == 1 && !trailing_comma {
                    return Err(Error::Literal);
                }
                if open == b'(' {
                    Ok(Literal::Tuple(values))
                } else {
                    Ok(Literal::List(values))
                }
            }
            b'\'' | b'"' => Ok(Literal::Text(self.string()?)),
            b'T' => {
                self.literal(b"True")?;
                Ok(Literal::Bool(true))
            }
            b'F' => {
                self.literal(b"False")?;
                Ok(Literal::Bool(false))
            }
            b'0'..=b'9' | b'-' => {
                let start = self.position;
                if self.peek()? == b'-' {
                    self.position += 1;
                }
                if !self.peek()?.is_ascii_digit() {
                    return Err(Error::Literal);
                }
                while self
                    .bytes
                    .get(self.position)
                    .is_some_and(u8::is_ascii_digit)
                {
                    self.position += 1;
                }
                let token = self
                    .bytes
                    .get(start..self.position)
                    .ok_or(Error::Truncated)?;
                let length = token.len();
                if length as u64 > self.limits.string_bytes {
                    return Err(Error::Limit("string"));
                }
                let token = std::str::from_utf8(token).map_err(|_| Error::Literal)?;
                let digits = token.strip_prefix('-').unwrap_or(token);
                if digits.len() > 1
                    && digits.starts_with('0')
                    && !digits.bytes().all(|byte| byte == b'0')
                {
                    return Err(Error::Literal);
                }
                let value = if context == ValueContext::Extent {
                    if !token.bytes().all(|byte| byte.is_ascii_digit()) {
                        return Err(Error::Schema);
                    }
                    Literal::Extent(token.parse().map_err(|_| Error::Overflow)?)
                } else {
                    Literal::Integer
                };
                self.charge(length)?;
                Ok(value)
            }
            _ => Err(Error::Literal),
        }
    }
    fn literal(&mut self, text: &[u8]) -> Result<(), Error> {
        for &byte in text {
            self.expect(byte)?;
        }
        Ok(())
    }
    fn append(&mut self, out: &mut Vec<u8>, bytes: &[u8]) -> Result<(), Error> {
        if out.len().checked_add(bytes.len()).ok_or(Error::Overflow)? as u64
            > self.limits.string_bytes
        {
            return Err(Error::Limit("string"));
        }
        self.charge(bytes.len())?;
        out.extend_from_slice(bytes);
        Ok(())
    }
    fn scalar(&mut self, out: &mut Vec<u8>, scalar: u32) -> Result<(), Error> {
        let scalar = char::from_u32(scalar).ok_or(Error::Literal)?;
        let mut bytes = [0u8; 4];
        self.append(out, scalar.encode_utf8(&mut bytes).as_bytes())
    }
    fn hex(&mut self, width: usize) -> Result<u32, Error> {
        let mut value = 0u32;
        for _ in 0..width {
            let digit = match self.take()? {
                b @ b'0'..=b'9' => u32::from(b - b'0'),
                b @ b'a'..=b'f' => u32::from(b - b'a') + 10,
                b @ b'A'..=b'F' => u32::from(b - b'A') + 10,
                _ => return Err(Error::Literal),
            };
            value = value
                .checked_mul(16)
                .and_then(|v| v.checked_add(digit))
                .ok_or(Error::Overflow)?;
        }
        Ok(value)
    }
    fn string(&mut self) -> Result<String, Error> {
        let quote = self.take()?;
        if !matches!(quote, b'\'' | b'"') {
            return Err(Error::Literal);
        }
        let mut out = Vec::new();
        loop {
            let byte = self.take()?;
            if byte == quote {
                return String::from_utf8(out).map_err(|_| Error::InvalidUtf8);
            }
            if byte == b'\\' {
                match self.take()? {
                    b'x' => {
                        let value = self.hex(2)?;
                        self.scalar(&mut out, value)?;
                    }
                    b'u' => {
                        let value = self.hex(4)?;
                        self.scalar(&mut out, value)?;
                    }
                    b'U' => {
                        let value = self.hex(8)?;
                        self.scalar(&mut out, value)?;
                    }
                    b'n' => self.append(&mut out, b"\n")?,
                    b'r' => self.append(&mut out, b"\r")?,
                    b't' => self.append(&mut out, b"\t")?,
                    b'b' => self.append(&mut out, &[8])?,
                    b'f' => self.append(&mut out, &[12])?,
                    b'a' => self.append(&mut out, &[7])?,
                    b'v' => self.append(&mut out, &[11])?,
                    b'\\' => self.append(&mut out, b"\\")?,
                    b'\'' => self.append(&mut out, b"'")?,
                    b'"' => self.append(&mut out, b"\"")?,
                    _ => return Err(Error::Literal),
                }
            } else if matches!(byte, b'\n' | b'\r' | 0) {
                return Err(Error::Literal);
            } else if self.latin1 {
                self.scalar(&mut out, u32::from(byte))?;
            } else {
                self.append(&mut out, &[byte])?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(rank: usize) -> Vec<u8> {
        let shape = std::iter::repeat_n("1", rank).collect::<Vec<_>>().join(",");
        let header = format!("{{'shape':({shape},),'descr':'|i1','fortran_order':False}}\n");
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.push(1);
        bytes
    }

    #[test]
    fn shape_limits_hold_before_next_original_literal_retention_and_reservation() {
        let limits = NpyLimits {
            rank: 3,
            shape_elements: 64,
            ..NpyLimits::default()
        };
        SHAPE_CAPACITY.with(|count| count.set(0));
        SHAPE_ITEMS.with(|count| count.set(0));
        assert_eq!(
            read_npy(&file(1000), limits, None),
            Err(Error::Limit("rank"))
        );
        assert_eq!(SHAPE_ITEMS.with(std::cell::Cell::get), 3);
        assert_eq!(SHAPE_CAPACITY.with(std::cell::Cell::get), 3);
        SHAPE_CAPACITY.with(|count| count.set(0));
        SHAPE_ITEMS.with(|count| count.set(0));
        let positive = file(3);
        let doc = read_npy(&positive, limits, None).expect("exact positive shape boundary");
        assert_eq!(doc.shape, vec![1, 1, 1]);
        assert_eq!(SHAPE_ITEMS.with(std::cell::Cell::get), 3);
        assert_eq!(SHAPE_CAPACITY.with(std::cell::Cell::get), 3);
        let shape_only = NpyLimits {
            rank: 64,
            shape_elements: 3,
            ..limits
        };
        SHAPE_CAPACITY.with(|count| count.set(0));
        SHAPE_ITEMS.with(|count| count.set(0));
        assert_eq!(
            read_npy(&file(1000), shape_only, None),
            Err(Error::Limit("shape elements"))
        );
        assert_eq!(SHAPE_ITEMS.with(std::cell::Cell::get), 3);
        assert_eq!(SHAPE_CAPACITY.with(std::cell::Cell::get), 3);
    }
}
