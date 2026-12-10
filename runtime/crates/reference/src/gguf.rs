// =============================================================================
// File: gguf.rs
// Description: A container reader for GGUF v3 written independently of the serving path's loader, so a whole-model reference reads the model file without borrowing the code it is the reference for.
// Example: let model = ReferenceGguf::open("<test models>/bench/bielik-7b-Q4_K_M.gguf")?;
// =============================================================================

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use tenta_quant::{K_QUANT_ELEMENTS, Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_ELEMENTS};

use crate::q8::f16_to_f32;

/// `GGUF` in file order. This is the external container's own magic, not a project value.
///
/// It is deliberately spelled the same as `tenta-model-formats`' constant of the same name rather
/// than under a private alias, so the duplicate gate can see it and a reviewer meets the argued
/// reason on the constant allowlist instead of a name that hid the copy.
const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// The only container version this reader accepts. A different version is refused rather than
/// guessed at, because the tensor-info record changed shape between versions.
const GGUF_VERSION: u32 = 3;
/// Alignment assumed when the file does not declare `general.alignment`. It is the container's
/// documented default, and a file that declares its own overrides it.
const DEFAULT_ALIGNMENT: u64 = 32;
/// Guards a corrupt length field from becoming a multi-gigabyte allocation.
const MAX_NAME_BYTES: u64 = 4_096;
/// Guards a corrupt string-value length the same way. Larger than a name, because a string value
/// can be a whole chat template — Qwen3's is 4 168 bytes — and the reader still has to step over it.
const MAX_TEXT_VALUE_BYTES: u64 = 1 << 20;
/// Guards a corrupt array-length field the same way. The largest legitimate array in the models
/// this reads is a vocabulary of a few hundred thousand entries.
const MAX_ARRAY_ELEMENTS: u64 = 4_000_000;
/// The longest numeric or boolean array kept as values. Per-layer metadata (a key-value head count
/// or a sliding-window flag per layer) has one entry a layer; a vocabulary's scores or token types
/// are far longer and stay a header, so the reader never holds them.
const MAX_KEPT_ARRAY_ELEMENTS: u64 = 4_096;

/// `Q5_K`'s block: 176 bytes a block of 256 (`tenta-quant`'s figure).
pub use tenta_quant::Q5_K_BLOCK_BYTES;

/// `Q8_0`'s block: 32 elements under one half-precision scale, 34 bytes (`tenta-quant`'s figures).
pub use tenta_quant::{Q8_0_BLOCK_BYTES, Q8_0_ELEMENTS as Q8_0_BLOCK_ELEMENTS};

/// The element formats this reader decodes. Anything else in the file is refused by name rather
/// than approximated: a reference that silently reinterpreted an unknown format would be measuring
/// its own guess.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceQuantization {
    F32,
    /// IEEE 754 binary16, widened exactly.
    F16,
    /// The high half of an `f32`, widened exactly.
    Bf16,
    /// ggml `block_q8_0`: one half-precision scale `d` and 32 signed bytes `q`; a value is `d·q`.
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    /// ggml `MXFP4` (type 39): one E8M0 scale and sixteen bytes of E2M1 codes per 32 elements,
    /// decoded exactly (`crate::mxfp4`).
    Mxfp4,
    /// ggml `block_q4_0` (type 2): one half-precision scale `d` and sixteen bytes of four-bit codes;
    /// element `j` the low nibble and `j + 16` the high nibble of byte `j`; a value is `d · (q − 8)`.
    Q4_0,
    /// ggml `block_iq4_nl` (type 20): one half-precision scale and sixteen bytes of four-bit codes into ggml's
    /// non-linear codebook, 18 bytes a block of 32; its values are the `tenta-quant` registry's to define
    /// (`gguf-iq4-nl`), so it is not decoded here.
    Iq4Nl,
    /// Raw signed bytes (type 24): a container for bytes another layout defines (Flash-Next's expert
    /// units); not decoded here.
    I8,
    /// Raw `i64` words (type 27); not decoded here.
    I64,
}

impl ReferenceQuantization {
    /// `ggml` type codes, as the container writes them.
    fn from_code(code: u32) -> Result<Self, ReferenceGgufError> {
        match code {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            20 => Ok(Self::Iq4Nl),
            24 => Ok(Self::I8),
            27 => Ok(Self::I64),
            30 => Ok(Self::Bf16),
            39 => Ok(Self::Mxfp4),
            other => Err(ReferenceGgufError::UnsupportedElementFormat(other)),
        }
    }

    /// Bytes one row of `columns` elements occupies.
    pub fn row_bytes(self, columns: usize) -> Result<usize, ReferenceGgufError> {
        let (elements, block_bytes) = match self {
            Self::F32 => {
                return columns
                    .checked_mul(4)
                    .ok_or(ReferenceGgufError::SizeOverflow);
            }
            Self::F16 | Self::Bf16 => {
                return columns
                    .checked_mul(2)
                    .ok_or(ReferenceGgufError::SizeOverflow);
            }
            Self::I8 => return Ok(columns),
            Self::I64 => {
                return columns
                    .checked_mul(8)
                    .ok_or(ReferenceGgufError::SizeOverflow);
            }
            Self::Q4_0 | Self::Iq4Nl => (Q8_0_ELEMENTS, 18),
            Self::Q8_0 => (Q8_0_ELEMENTS, Q8_0_BLOCK_BYTES),
            Self::Mxfp4 => (
                crate::mxfp4::MXFP4_BLOCK_ELEMENTS,
                crate::mxfp4::MXFP4_GGUF_BLOCK_BYTES,
            ),
            Self::Q4K => (K_QUANT_ELEMENTS, Q4_K_BLOCK_BYTES),
            Self::Q5K => (K_QUANT_ELEMENTS, Q5_K_BLOCK_BYTES),
            Self::Q6K => (K_QUANT_ELEMENTS, Q6_K_BLOCK_BYTES),
        };
        if !columns.is_multiple_of(elements) {
            return Err(ReferenceGgufError::RowNotBlockAligned(columns));
        }
        (columns / elements)
            .checked_mul(block_bytes)
            .ok_or(ReferenceGgufError::SizeOverflow)
    }

    /// **Decodes one row stored in a format whose layout alone defines its values**, exactly: F32 as
    /// stored, F16 and BF16 widened (every value of either is an `f32`), `Q8_0` as `d·q` — the
    /// half-precision scale times the signed code, a product of an 11-bit and an 8-bit significand,
    /// so exact in `f32`. The K-quants and `IQ4_NL` are refused here: their values are the `tenta-quant`
    /// registry's to define, and the references that read them decode through it.
    pub fn decode_row(self, source: &[u8], row: &mut [f32]) -> Result<(), ReferenceGgufError> {
        let expected = self.row_bytes(row.len())?;
        if source.len() != expected {
            return Err(ReferenceGgufError::RowBytes {
                expected,
                actual: source.len(),
            });
        }
        match self {
            Self::F32 => {
                for (slot, word) in row.iter_mut().zip(source.as_chunks::<4>().0.iter()) {
                    *slot = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                }
            }
            Self::F16 => {
                for (slot, half) in row.iter_mut().zip(source.as_chunks::<2>().0.iter()) {
                    *slot = f16_to_f32(u16::from_le_bytes([half[0], half[1]]));
                }
            }
            Self::Bf16 => {
                for (slot, half) in row.iter_mut().zip(source.as_chunks::<2>().0.iter()) {
                    *slot = f32::from_bits(u32::from(u16::from_le_bytes([half[0], half[1]])) << 16);
                }
            }
            Self::Q8_0 => {
                for (values, block) in row
                    .chunks_mut(Q8_0_ELEMENTS)
                    .zip(source.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter())
                {
                    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    for (slot, code) in values.iter_mut().zip(&block[2..]) {
                        *slot = scale * f32::from(i8::from_le_bytes([*code]));
                    }
                }
            }
            Self::Mxfp4 => {
                for (values, block) in row.chunks_mut(crate::mxfp4::MXFP4_BLOCK_ELEMENTS).zip(
                    source
                        .as_chunks::<{ crate::mxfp4::MXFP4_GGUF_BLOCK_BYTES }>()
                        .0,
                ) {
                    values.copy_from_slice(&crate::mxfp4::decode_gguf_mxfp4_block(block));
                }
            }
            Self::Q4_0 => {
                for (values, block) in row
                    .chunks_mut(Q8_0_ELEMENTS)
                    .zip(source.as_chunks::<18>().0)
                {
                    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    for j in 0..16 {
                        values[j] = scale * (f32::from(block[2 + j] & 15) - 8.0);
                        values[j + 16] = scale * (f32::from(block[2 + j] >> 4) - 8.0);
                    }
                }
            }
            Self::Q4K | Self::Q5K | Self::Q6K | Self::Iq4Nl | Self::I8 | Self::I64 => {
                return Err(ReferenceGgufError::NotDecodableByLayout(self));
            }
        }
        Ok(())
    }
}

/// One tensor's location and shape. Dimensions are kept in the container's own order, where the
/// first is the length of a row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceTensor {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub quantization: ReferenceQuantization,
    /// Offset from the start of the tensor-data region, as the container records it.
    pub relative_offset: u64,
    /// Absolute offset in the file, resolved once at open time.
    pub file_offset: u64,
    pub byte_len: u64,
}

impl ReferenceTensor {
    pub fn columns(&self) -> Result<usize, ReferenceGgufError> {
        let first = self
            .dimensions
            .first()
            .copied()
            .ok_or(ReferenceGgufError::TensorWithoutDimensions)?;
        usize::try_from(first).map_err(|_| ReferenceGgufError::SizeOverflow)
    }

    /// Rows of the tensor: the product of every dimension past the first. A one-dimensional tensor
    /// is one row, which is what the norm weights are.
    pub fn rows(&self) -> Result<usize, ReferenceGgufError> {
        let mut rows = 1usize;
        for dimension in self.dimensions.iter().skip(1) {
            let value =
                usize::try_from(*dimension).map_err(|_| ReferenceGgufError::SizeOverflow)?;
            rows = rows
                .checked_mul(value)
                .ok_or(ReferenceGgufError::SizeOverflow)?;
        }
        Ok(rows)
    }
}

/// A metadata value. A string array, or a numeric array longer than a per-layer table, is recorded
/// by element type and length only: this reader exists to find widths and tensors, and holding a
/// vocabulary of strings would cost hundreds of megabytes for something it never reads. The refusal
/// to store them is deliberate, not a fallback. A short numeric or boolean array — one entry a
/// layer — is kept as its values.
#[derive(Clone, Debug, PartialEq)]
pub enum ReferenceValue {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    ArrayHeader { element_type: u32, length: u64 },
    Array(Vec<ReferenceValue>),
}

impl ReferenceValue {
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Unsigned(value) => usize::try_from(*value).ok(),
            Self::Signed(value) => usize::try_from(*value).ok(),
            Self::Float(_)
            | Self::Bool(_)
            | Self::Text(_)
            | Self::ArrayHeader { .. }
            | Self::Array(_) => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float(value) => Some(*value as f32),
            Self::Unsigned(_)
            | Self::Signed(_)
            | Self::Bool(_)
            | Self::Text(_)
            | Self::ArrayHeader { .. }
            | Self::Array(_) => None,
        }
    }

    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(value) => Some(value.as_str()),
            Self::Unsigned(_)
            | Self::Signed(_)
            | Self::Float(_)
            | Self::Bool(_)
            | Self::ArrayHeader { .. }
            | Self::Array(_) => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            Self::Unsigned(_)
            | Self::Signed(_)
            | Self::Float(_)
            | Self::Text(_)
            | Self::ArrayHeader { .. }
            | Self::Array(_) => None,
        }
    }

    /// The values of a kept array: a short numeric or boolean one.
    pub fn as_array(&self) -> Option<&[ReferenceValue]> {
        match self {
            Self::Array(values) => Some(values),
            Self::Unsigned(_)
            | Self::Signed(_)
            | Self::Float(_)
            | Self::Bool(_)
            | Self::Text(_)
            | Self::ArrayHeader { .. } => None,
        }
    }
}

/// An opened GGUF file: its metadata, its tensor directory, and a handle positioned by every read.
pub struct ReferenceGguf {
    file: RefCell<File>,
    file_len: u64,
    metadata: BTreeMap<String, ReferenceValue>,
    tensors: BTreeMap<String, ReferenceTensor>,
    data_offset: u64,
}

impl ReferenceGguf {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ReferenceGgufError> {
        let mut file = File::open(path.as_ref())?;
        let file_len = file.metadata()?.len();

        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)?;
        if magic != GGUF_MAGIC {
            return Err(ReferenceGgufError::NotAContainer(magic));
        }
        let version = read_u32(&mut file)?;
        if version != GGUF_VERSION {
            return Err(ReferenceGgufError::UnsupportedVersion(version));
        }
        let tensor_count = read_u64(&mut file)?;
        let metadata_count = read_u64(&mut file)?;
        if tensor_count > MAX_ARRAY_ELEMENTS || metadata_count > MAX_ARRAY_ELEMENTS {
            return Err(ReferenceGgufError::DirectoryTooLarge);
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..metadata_count {
            let key = read_text(&mut file)?;
            let value_type = read_u32(&mut file)?;
            let value = read_value(&mut file, value_type)?;
            if metadata.insert(key.clone(), value).is_some() {
                return Err(ReferenceGgufError::DuplicateMetadataKey(key));
            }
        }

        let tensor_count =
            usize::try_from(tensor_count).map_err(|_| ReferenceGgufError::SizeOverflow)?;
        let mut records = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = read_text(&mut file)?;
            let dimension_count = read_u32(&mut file)?;
            if dimension_count == 0 || dimension_count > 4 {
                return Err(ReferenceGgufError::TensorRank(dimension_count));
            }
            let mut dimensions = Vec::with_capacity(dimension_count as usize);
            for _ in 0..dimension_count {
                dimensions.push(read_u64(&mut file)?);
            }
            let quantization = ReferenceQuantization::from_code(read_u32(&mut file)?)?;
            let relative_offset = read_u64(&mut file)?;
            records.push((name, dimensions, quantization, relative_offset));
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(ReferenceValue::as_usize)
            .map(|value| value as u64)
            .unwrap_or(DEFAULT_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(ReferenceGgufError::InvalidAlignment(alignment));
        }
        let directory_end = file.stream_position()?;
        let data_offset = directory_end.div_ceil(alignment) * alignment;

        let mut tensors = BTreeMap::new();
        for (name, dimensions, quantization, relative_offset) in records {
            let mut tensor = ReferenceTensor {
                name: name.clone(),
                dimensions,
                quantization,
                relative_offset,
                file_offset: 0,
                byte_len: 0,
            };
            let columns = tensor.columns()?;
            let rows = tensor.rows()?;
            let row_bytes = quantization.row_bytes(columns)?;
            let byte_len = u64::try_from(
                rows.checked_mul(row_bytes)
                    .ok_or(ReferenceGgufError::SizeOverflow)?,
            )
            .map_err(|_| ReferenceGgufError::SizeOverflow)?;
            let file_offset = data_offset
                .checked_add(relative_offset)
                .ok_or(ReferenceGgufError::SizeOverflow)?;
            if file_offset
                .checked_add(byte_len)
                .ok_or(ReferenceGgufError::SizeOverflow)?
                > file_len
            {
                return Err(ReferenceGgufError::TensorOutsideFile(name));
            }
            tensor.file_offset = file_offset;
            tensor.byte_len = byte_len;
            if tensors.insert(name.clone(), tensor).is_some() {
                return Err(ReferenceGgufError::DuplicateTensorName(name));
            }
        }

        Ok(Self {
            file: RefCell::new(file),
            file_len,
            metadata,
            tensors,
            data_offset,
        })
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    /// Every tensor's name, in byte order of the names.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn metadata(&self, key: &str) -> Option<&ReferenceValue> {
        self.metadata.get(key)
    }

    pub fn tensor(&self, name: &str) -> Result<&ReferenceTensor, ReferenceGgufError> {
        self.tensors
            .get(name)
            .ok_or_else(|| ReferenceGgufError::MissingTensor(name.to_owned()))
    }

    /// Reads `rows` rows of a tensor starting at `first_row`, as raw container bytes.
    pub fn read_rows(
        &self,
        tensor: &ReferenceTensor,
        first_row: usize,
        rows: usize,
    ) -> Result<Vec<u8>, ReferenceGgufError> {
        let total_rows = tensor.rows()?;
        let end = first_row
            .checked_add(rows)
            .ok_or(ReferenceGgufError::SizeOverflow)?;
        if end > total_rows {
            return Err(ReferenceGgufError::RowRangeOutsideTensor {
                tensor: tensor.name.clone(),
                first_row,
                rows,
                total_rows,
            });
        }
        let row_bytes = tensor.quantization.row_bytes(tensor.columns()?)?;
        let start = tensor.file_offset
            + u64::try_from(first_row * row_bytes).map_err(|_| ReferenceGgufError::SizeOverflow)?;
        let length = rows
            .checked_mul(row_bytes)
            .ok_or(ReferenceGgufError::SizeOverflow)?;
        let mut bytes = vec![0u8; length];
        let mut file = self.file.borrow_mut();
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}

fn read_u32(file: &mut File) -> Result<u32, ReferenceGgufError> {
    let mut word = [0u8; 4];
    file.read_exact(&mut word)?;
    Ok(u32::from_le_bytes(word))
}

fn read_u64(file: &mut File) -> Result<u64, ReferenceGgufError> {
    let mut word = [0u8; 8];
    file.read_exact(&mut word)?;
    Ok(u64::from_le_bytes(word))
}

fn read_text(file: &mut File) -> Result<String, ReferenceGgufError> {
    read_text_within(file, MAX_NAME_BYTES)
}

fn read_text_within(file: &mut File, limit: u64) -> Result<String, ReferenceGgufError> {
    let length = read_u64(file)?;
    if length > limit {
        return Err(ReferenceGgufError::TextTooLong(length));
    }
    let mut bytes = vec![0u8; length as usize];
    file.read_exact(&mut bytes)?;
    String::from_utf8(bytes).map_err(|_| ReferenceGgufError::TextNotUtf8)
}

/// Reads one metadata value of the given container type, or refuses the type.
fn read_value(file: &mut File, value_type: u32) -> Result<ReferenceValue, ReferenceGgufError> {
    match value_type {
        0 => Ok(ReferenceValue::Unsigned(u64::from(
            read_bytes::<1>(file)?[0],
        ))),
        1 => Ok(ReferenceValue::Signed(i64::from(i8::from_le_bytes(
            read_bytes::<1>(file)?,
        )))),
        2 => Ok(ReferenceValue::Unsigned(u64::from(u16::from_le_bytes(
            read_bytes::<2>(file)?,
        )))),
        3 => Ok(ReferenceValue::Signed(i64::from(i16::from_le_bytes(
            read_bytes::<2>(file)?,
        )))),
        4 => Ok(ReferenceValue::Unsigned(u64::from(read_u32(file)?))),
        5 => Ok(ReferenceValue::Signed(i64::from(i32::from_le_bytes(
            read_bytes::<4>(file)?,
        )))),
        6 => Ok(ReferenceValue::Float(f64::from(f32::from_le_bytes(
            read_bytes::<4>(file)?,
        )))),
        7 => Ok(ReferenceValue::Bool(read_bytes::<1>(file)?[0] != 0)),
        8 => Ok(ReferenceValue::Text(read_text_within(
            file,
            MAX_TEXT_VALUE_BYTES,
        )?)),
        9 => read_array_header(file),
        10 => Ok(ReferenceValue::Unsigned(read_u64(file)?)),
        11 => Ok(ReferenceValue::Signed(i64::from_le_bytes(read_bytes::<8>(
            file,
        )?))),
        12 => Ok(ReferenceValue::Float(f64::from_le_bytes(read_bytes::<8>(
            file,
        )?))),
        other => Err(ReferenceGgufError::UnsupportedValueType(other)),
    }
}

/// Consumes an array: a short numeric or boolean one is kept as its values; any other keeps only its
/// type and length. Every element is still walked, because the next key begins where this array
/// ends and a string array has no fixed stride.
fn read_array_header(file: &mut File) -> Result<ReferenceValue, ReferenceGgufError> {
    let element_type = read_u32(file)?;
    let length = read_u64(file)?;
    if length > MAX_ARRAY_ELEMENTS {
        return Err(ReferenceGgufError::ArrayTooLong(length));
    }
    if element_type == 9 {
        return Err(ReferenceGgufError::NestedArray);
    }
    if element_type != 8 && length <= MAX_KEPT_ARRAY_ELEMENTS {
        fixed_stride(element_type)?;
        let values = (0..length)
            .map(|_| read_value(file, element_type))
            .collect::<Result<_, _>>()?;
        return Ok(ReferenceValue::Array(values));
    }
    if element_type == 8 {
        for _ in 0..length {
            let text_length = read_u64(file)?;
            if text_length > MAX_NAME_BYTES {
                return Err(ReferenceGgufError::TextTooLong(text_length));
            }
            file.seek(SeekFrom::Current(text_length as i64))?;
        }
    } else {
        let stride = fixed_stride(element_type)?;
        let span = length
            .checked_mul(stride)
            .ok_or(ReferenceGgufError::SizeOverflow)?;
        let span = i64::try_from(span).map_err(|_| ReferenceGgufError::SizeOverflow)?;
        file.seek(SeekFrom::Current(span))?;
    }
    Ok(ReferenceValue::ArrayHeader {
        element_type,
        length,
    })
}

fn fixed_stride(element_type: u32) -> Result<u64, ReferenceGgufError> {
    match element_type {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        other => Err(ReferenceGgufError::UnsupportedValueType(other)),
    }
}

fn read_bytes<const N: usize>(file: &mut File) -> Result<[u8; N], ReferenceGgufError> {
    let mut bytes = [0u8; N];
    file.read_exact(&mut bytes)?;
    Ok(bytes)
}

#[derive(Debug)]
pub enum ReferenceGgufError {
    Io(io::Error),
    NotAContainer([u8; 4]),
    UnsupportedVersion(u32),
    UnsupportedValueType(u32),
    UnsupportedElementFormat(u32),
    NestedArray,
    DirectoryTooLarge,
    ArrayTooLong(u64),
    TextTooLong(u64),
    TextNotUtf8,
    DuplicateMetadataKey(String),
    DuplicateTensorName(String),
    MissingTensor(String),
    TensorRank(u32),
    TensorWithoutDimensions,
    TensorOutsideFile(String),
    RowNotBlockAligned(usize),
    /// A row handed to [`ReferenceQuantization::decode_row`] whose bytes do not fill its elements.
    RowBytes {
        expected: usize,
        actual: usize,
    },
    /// A format whose values the `tenta-quant` registry defines, handed to the layout decoder.
    NotDecodableByLayout(ReferenceQuantization),
    RowRangeOutsideTensor {
        tensor: String,
        first_row: usize,
        rows: usize,
        total_rows: usize,
    },
    InvalidAlignment(u64),
    SizeOverflow,
}

impl fmt::Display for ReferenceGgufError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "gguf read failed: {error}"),
            Self::MissingTensor(name) => write!(formatter, "the file has no tensor `{name}`"),
            Self::UnsupportedElementFormat(code) => {
                write!(formatter, "element format {code} is not decodable here")
            }
            Self::NotAContainer(_)
            | Self::UnsupportedVersion(_)
            | Self::UnsupportedValueType(_)
            | Self::NestedArray
            | Self::DirectoryTooLarge
            | Self::ArrayTooLong(_)
            | Self::TextTooLong(_)
            | Self::TextNotUtf8
            | Self::DuplicateMetadataKey(_)
            | Self::DuplicateTensorName(_)
            | Self::TensorRank(_)
            | Self::TensorWithoutDimensions
            | Self::TensorOutsideFile(_)
            | Self::RowNotBlockAligned(_)
            | Self::RowBytes { .. }
            | Self::NotDecodableByLayout(_)
            | Self::RowRangeOutsideTensor { .. }
            | Self::InvalidAlignment(_)
            | Self::SizeOverflow => write!(formatter, "{self:?}"),
        }
    }
}

impl std::error::Error for ReferenceGgufError {}

impl From<io::Error> for ReferenceGgufError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_bytes_follow_the_block_layout_the_quant_crate_owns() {
        assert_eq!(
            ReferenceQuantization::F32
                .row_bytes(4_096)
                .expect("f32 row"),
            16_384
        );
        assert_eq!(
            ReferenceQuantization::Q4K.row_bytes(4_096).expect("q4 row"),
            16 * Q4_K_BLOCK_BYTES
        );
        assert_eq!(
            ReferenceQuantization::Q6K.row_bytes(4_096).expect("q6 row"),
            16 * Q6_K_BLOCK_BYTES
        );
    }

    /// **F16, BF16 and `Q8_0` decode to their exact values.** BF16 `0x3f80` is 1, `0xc049` is
    /// −3.140625, `0x0001` the smallest subnormal 2⁻¹³³ and `0x7f7f` the largest finite
    /// 3.3895314e38; F16 `0x3c00` is 1, `0xc248` −3.140625, `0x0001` 2⁻²⁴, `0x7bff` 65,504 and
    /// `0x8400` −2⁻¹⁴. A `Q8_0` block with scale `0x3800` (0.5) and codes 1, −1, 127, −128, 0, 2
    /// gives 0.5, −0.5, 63.5, −64, 0, 1 and zeros; a second block with the subnormal scale `0x0001`
    /// and code 127 gives 127·2⁻²⁴. A `Q8_0` row is 34 bytes a 32-value block.
    ///
    /// Mutation caught: a BF16 shift of 8 bits, big-endian halves, an F16 bias of 16, a `Q8_0` code
    /// read unsigned (−128 becomes 128), the codes read from the block's first byte (the scale's),
    /// or the scale read as BF16.
    #[test]
    fn layout_formats_decode_to_their_exact_values() {
        let halves = |words: &[u16]| -> Vec<u8> {
            words.iter().flat_map(|word| word.to_le_bytes()).collect()
        };
        let mut row = [0.0_f32; 4];
        ReferenceQuantization::Bf16
            .decode_row(&halves(&[0x3f80, 0xc049, 0x0001, 0x7f7f]), &mut row)
            .expect("a BF16 row");
        assert_eq!(row, [1.0, -3.140_625, 2.0_f32.powi(-133), 3.389_531_4e38]);
        let mut row = [0.0_f32; 5];
        ReferenceQuantization::F16
            .decode_row(&halves(&[0x3c00, 0xc248, 0x0001, 0x7bff, 0x8400]), &mut row)
            .expect("an F16 row");
        assert_eq!(
            row,
            [
                1.0,
                -3.140_625,
                2.0_f32.powi(-24),
                65_504.0,
                -(2.0_f32.powi(-14))
            ]
        );

        let mut blocks = vec![0x00, 0x38, 1, 0xff, 127, 0x80, 0, 2];
        blocks.resize(34, 0);
        blocks.extend_from_slice(&[0x01, 0x00, 127]);
        blocks.resize(68, 0);
        assert_eq!(
            ReferenceQuantization::Q8_0.row_bytes(64).expect("q8 row"),
            68
        );
        let mut row = [7.0_f32; 64];
        ReferenceQuantization::Q8_0
            .decode_row(&blocks, &mut row)
            .expect("a Q8_0 row");
        assert_eq!(row[..6], [0.5, -0.5, 63.5, -64.0, 0.0, 1.0]);
        assert!(row[6..32].iter().all(|value| *value == 0.0));
        assert_eq!(row[32], 127.0 * 2.0_f32.powi(-24));
        assert!(row[33..].iter().all(|value| *value == 0.0));
    }

    /// **The layout decoder refuses what it cannot decode exactly**: a row whose bytes do not fill
    /// it, a `Q8_0` row that is not whole blocks, and a K-quant (the registry's to define).
    ///
    /// Mutation caught: dropping the byte-count check (a short row decodes partly) or decoding a
    /// K-quant here.
    #[test]
    fn the_layout_decoder_refuses_what_it_cannot_decode_exactly() {
        let mut row = [0.0_f32; 32];
        assert!(matches!(
            ReferenceQuantization::Q8_0.decode_row(&[0; 33], &mut row),
            Err(ReferenceGgufError::RowBytes {
                expected: 34,
                actual: 33
            })
        ));
        assert!(matches!(
            ReferenceQuantization::Q8_0.row_bytes(48),
            Err(ReferenceGgufError::RowNotBlockAligned(48))
        ));
        let mut row = [0.0_f32; 256];
        assert!(matches!(
            ReferenceQuantization::Q6K.decode_row(&[0; Q6_K_BLOCK_BYTES], &mut row),
            Err(ReferenceGgufError::NotDecodableByLayout(
                ReferenceQuantization::Q6K
            ))
        ));
        assert_eq!(
            ReferenceQuantization::from_code(30).expect("bf16"),
            ReferenceQuantization::Bf16
        );
        assert_eq!(
            ReferenceQuantization::from_code(8).expect("q8_0"),
            ReferenceQuantization::Q8_0
        );
    }

    #[test]
    fn a_row_that_is_not_a_whole_number_of_blocks_is_refused() {
        assert!(matches!(
            ReferenceQuantization::Q4K.row_bytes(100),
            Err(ReferenceGgufError::RowNotBlockAligned(100))
        ));
    }

    #[test]
    fn unknown_element_formats_are_refused_rather_than_reinterpreted() {
        assert!(matches!(
            ReferenceQuantization::from_code(3),
            Err(ReferenceGgufError::UnsupportedElementFormat(3))
        ));
        assert_eq!(
            ReferenceQuantization::from_code(12).expect("q4_k is decodable"),
            ReferenceQuantization::Q4K
        );
    }

    /// Builds a container in memory: a header, one string value, one array value, one integer
    /// value, and two tensors of different formats. Written by hand from the format's own layout so
    /// the test exercises the parser rather than agreeing with it.
    fn synthetic_container() -> Vec<u8> {
        fn text(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }

        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes()); // tensors
        bytes.extend_from_slice(&3u64.to_le_bytes()); // metadata entries

        text(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        text(&mut bytes, "llama");

        // An array of two strings of different lengths: a stride-free element the parser has to
        // walk rather than skip, or every offset after it is wrong.
        text(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        text(&mut bytes, "a");
        text(&mut bytes, "much longer piece");

        text(&mut bytes, "llama.block_count");
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&7u32.to_le_bytes());

        text(&mut bytes, "first.weight");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes()); // f32
        bytes.extend_from_slice(&0u64.to_le_bytes());

        text(&mut bytes, "second.weight");
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&K_QUANT_ELEMENTS.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&12u32.to_le_bytes()); // q4_k
        bytes.extend_from_slice(&32u64.to_le_bytes());

        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        let data_offset = bytes.len();
        bytes.extend_from_slice(&1.5f32.to_le_bytes());
        bytes.extend_from_slice(&(-2.25f32).to_le_bytes());
        bytes.extend_from_slice(&0.0f32.to_le_bytes());
        bytes.extend_from_slice(&8.0f32.to_le_bytes());
        while bytes.len() < data_offset + 32 {
            bytes.push(0);
        }
        // Two Q4_K blocks, distinguishable by their first byte, so a row read that lands on the
        // wrong one is visible rather than plausible.
        bytes.extend(std::iter::repeat_n(0xa1, Q4_K_BLOCK_BYTES));
        bytes.extend(std::iter::repeat_n(0xb2, Q4_K_BLOCK_BYTES));
        bytes
    }

    fn write_temporary(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, bytes).expect("the test can write its own fixture");
        path
    }

    #[test]
    fn the_container_reader_finds_every_value_tensor_and_offset() {
        let bytes = synthetic_container();
        let path = write_temporary("tenta-reference-container.gguf", &bytes);
        let model = ReferenceGguf::open(&path).expect("the fixture is a container");

        assert_eq!(model.tensor_count(), 2);
        assert_eq!(model.file_len(), bytes.len() as u64);
        assert_eq!(model.data_offset() % 32, 0);
        assert_eq!(
            model
                .metadata("general.architecture")
                .and_then(ReferenceValue::as_text),
            Some("llama")
        );
        assert_eq!(
            model
                .metadata("llama.block_count")
                .and_then(ReferenceValue::as_usize),
            Some(7)
        );
        // The array is walked, not stored: what survives is its shape, and the keys written after
        // it are readable, which is the proof the walk consumed exactly the right span.
        assert_eq!(
            model.metadata("tokenizer.ggml.tokens"),
            Some(&ReferenceValue::ArrayHeader {
                element_type: 8,
                length: 2
            })
        );

        let first = model
            .tensor("first.weight")
            .expect("the fixture declares it");
        assert_eq!(first.quantization, ReferenceQuantization::F32);
        assert_eq!(first.byte_len, 16);
        let words = model.read_rows(first, 0, 1).expect("a whole row");
        assert_eq!(
            words
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect::<Vec<_>>(),
            vec![1.5, -2.25, 0.0, 8.0]
        );

        let second = model
            .tensor("second.weight")
            .expect("the fixture declares it");
        assert_eq!(second.quantization, ReferenceQuantization::Q4K);
        assert_eq!(second.rows().expect("rows"), 2);
        assert_eq!(second.byte_len, 2 * Q4_K_BLOCK_BYTES as u64);
        assert_eq!(
            model.read_rows(second, 1, 1).expect("the second row")[0],
            0xb2,
            "a row read landed on the wrong row"
        );
        std::fs::remove_file(&path).expect("the fixture is removed");
    }

    /// **A short numeric or boolean array is kept as its values; a long one stays a header.** A
    /// per-layer `i32` array `[2, 2, 1]` and a `bool` array `[true, false]` are kept; an `f32`
    /// array of 5,000 elements (a vocabulary's scores, say) is not, and the key after it is still
    /// found, so the walk stepped over exactly its bytes.
    ///
    /// Mutation caught: dropping the length bound (the long array is kept), reading a boolean as
    /// an unsigned byte, or keeping the values without consuming them (the next key is lost).
    #[test]
    fn short_numeric_arrays_are_kept_and_long_ones_stay_headers() {
        fn text(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        text(&mut bytes, "kv");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&5u32.to_le_bytes());
        bytes.extend_from_slice(&3u64.to_le_bytes());
        for value in [2i32, 2, 1] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        text(&mut bytes, "pattern");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&7u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&[1, 0]);
        text(&mut bytes, "scores");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&6u32.to_le_bytes());
        bytes.extend_from_slice(&5_000u64.to_le_bytes());
        bytes.extend(std::iter::repeat_n(0u8, 5_000 * 4));
        text(&mut bytes, "after");
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&9u32.to_le_bytes());
        let path = write_temporary("tenta-reference-arrays.gguf", &bytes);
        let model = ReferenceGguf::open(&path).expect("the fixture is a container");
        let kept = |key: &str| {
            model
                .metadata(key)
                .and_then(ReferenceValue::as_array)
                .map(<[ReferenceValue]>::to_vec)
        };
        assert_eq!(
            kept("kv").map(|values| values.iter().map(ReferenceValue::as_usize).collect()),
            Some(vec![Some(2), Some(2), Some(1)])
        );
        assert_eq!(
            kept("pattern").map(|values| values.iter().map(ReferenceValue::as_bool).collect()),
            Some(vec![Some(true), Some(false)])
        );
        assert_eq!(
            model.metadata("scores"),
            Some(&ReferenceValue::ArrayHeader {
                element_type: 6,
                length: 5_000
            })
        );
        assert_eq!(
            model.metadata("after").and_then(ReferenceValue::as_usize),
            Some(9)
        );
        std::fs::remove_file(&path).expect("the fixture is removed");
    }

    #[test]
    fn a_row_range_past_the_end_of_a_tensor_is_refused() {
        let path = write_temporary(
            "tenta-reference-container-range.gguf",
            &synthetic_container(),
        );
        let model = ReferenceGguf::open(&path).expect("the fixture is a container");
        let second = model
            .tensor("second.weight")
            .expect("the fixture declares it");
        assert!(matches!(
            model.read_rows(second, 1, 2),
            Err(ReferenceGgufError::RowRangeOutsideTensor { rows: 2, .. })
        ));
        std::fs::remove_file(&path).expect("the fixture is removed");
    }

    #[test]
    fn a_file_that_is_not_a_container_is_refused_rather_than_read() {
        let path = write_temporary("tenta-reference-not-a-container.gguf", b"NOPE________");
        assert!(matches!(
            ReferenceGguf::open(&path),
            Err(ReferenceGgufError::NotAContainer(_))
        ));
        let mut wrong_version = synthetic_container();
        wrong_version[4..8].copy_from_slice(&2u32.to_le_bytes());
        let path_version = write_temporary("tenta-reference-old-version.gguf", &wrong_version);
        assert!(matches!(
            ReferenceGguf::open(&path_version),
            Err(ReferenceGgufError::UnsupportedVersion(2))
        ));
        std::fs::remove_file(&path).expect("the fixture is removed");
        std::fs::remove_file(&path_version).expect("the fixture is removed");
    }

    #[test]
    fn rows_are_the_product_of_every_dimension_past_the_first() {
        let tensor = ReferenceTensor {
            name: "probe".to_owned(),
            dimensions: vec![4_096, 32_128],
            quantization: ReferenceQuantization::Q6K,
            relative_offset: 0,
            file_offset: 0,
            byte_len: 0,
        };
        assert_eq!(tensor.columns().expect("columns"), 4_096);
        assert_eq!(tensor.rows().expect("rows"), 32_128);
        let vector = ReferenceTensor {
            dimensions: vec![4_096],
            ..tensor
        };
        assert_eq!(vector.rows().expect("rows"), 1);
    }
}
