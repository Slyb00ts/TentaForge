// =============================================================================
// File: gguf.rs
// Description: Streaming bounded GGUF v2/v3 metadata and tensor-directory reader.
// Example: GgufDocument::read(&mut original, None)
// =============================================================================

use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, mpsc};

/// How far an admission stream has read: the absolute file offset below which every byte has
/// been read, raised after each completed payload buffer.
pub type StreamWatermark = Arc<AtomicU64>;

pub(crate) mod frozen;
pub(crate) mod nano_pair;
pub(crate) mod owning;
pub(crate) mod writer;
pub use owning::{
    DirectoryInterrupted, DirectoryReceiverRefused, GgufDirectoryReceiver, GgufDirectoryView,
    GgufReadConstruction, GgufReadInput, GgufReadInterrupted, GgufReadOutcome, GgufReadReady,
    GgufRefusalView, OriginalDirectoryBody, OriginalDirectoryRefusalView, OriginalDirectoryTarget,
    RetainedPanicView,
};
pub use writer::{GgufWriteError, PlannedTensor, WrittenValue, write_gguf};

const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_ALIGNMENT: u64 = 4096;

/// The default bound on the running totals of one GGUF metadata walk: array elements across every
/// array, and metadata values (scalars, array roots and their elements). The reader's
/// `GgufLimits::default()` and model-runtime's source projection both use it, so a file the reader
/// admits under the defaults is not refused later by the projection. The Gemma 4 12B tokenizers
/// carry about 1.3 million array elements; 4,000,000 is accepted in
/// `decisions/ADR-0012-amendment-2026-10-03-gguf-aggregate-metadata-limit.md`.
pub const GGUF_AGGREGATE_METADATA_LIMIT: u64 = 4_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GgufLimits {
    pub metadata_entries: u64,
    pub tensors: u64,
    pub string_bytes: u64,
    /// Elements in one array.
    pub array_elements: u64,
    /// Elements across every array of one file.
    pub aggregate_array_elements: u64,
    pub metadata_bytes: u64,
    pub tensor_dimensions: u32,
    pub aggregate_string_bytes: u64,
    pub metadata_values: u64,
    pub metadata_depth: u32,
}

impl Default for GgufLimits {
    fn default() -> Self {
        Self {
            metadata_entries: 4_096,
            tensors: 4_096,
            string_bytes: 16 * 1024 * 1024,
            array_elements: 1_000_000,
            aggregate_array_elements: GGUF_AGGREGATE_METADATA_LIMIT,
            metadata_bytes: 64 * 1024 * 1024,
            tensor_dimensions: 4,
            aggregate_string_bytes: 64 * 1024 * 1024,
            metadata_values: GGUF_AGGREGATE_METADATA_LIMIT,
            metadata_depth: 32,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl ValueType {
    fn parse(raw: u32) -> Result<Self, GgufError> {
        match raw {
            0 => Ok(Self::Uint8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Uint16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::Uint32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::Uint64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            _ => Err(GgufError::UnsupportedValueType(raw)),
        }
    }

    const fn scalar_bytes(self) -> Option<u64> {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => Some(1),
            Self::Uint16 | Self::Int16 => Some(2),
            Self::Uint32 | Self::Int32 | Self::Float32 => Some(4),
            Self::Uint64 | Self::Int64 | Self::Float64 => Some(8),
            Self::String | Self::Array => None,
        }
    }
}

/// The active tensor storage codes in the authenticated GGML source catalog.
///
/// Geometry describes the stored bytes. It does not register numerical execution meaning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum QuantizationType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Iq1M = 29,
    Bf16 = 30,
    Tq1_0 = 34,
    Tq2_0 = 35,
    Mxfp4 = 39,
    Nvfp4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
}

impl QuantizationType {
    fn parse(raw: u32) -> Result<Self, GgufError> {
        match raw {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            16 => Ok(Self::Iq2Xxs),
            17 => Ok(Self::Iq2Xs),
            18 => Ok(Self::Iq3Xxs),
            19 => Ok(Self::Iq1S),
            20 => Ok(Self::Iq4Nl),
            21 => Ok(Self::Iq3S),
            22 => Ok(Self::Iq2S),
            23 => Ok(Self::Iq4Xs),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            29 => Ok(Self::Iq1M),
            30 => Ok(Self::Bf16),
            34 => Ok(Self::Tq1_0),
            35 => Ok(Self::Tq2_0),
            39 => Ok(Self::Mxfp4),
            40 => Ok(Self::Nvfp4),
            41 => Ok(Self::Q1_0),
            42 => Ok(Self::Q2_0),
            4 | 5 | 31..=33 | 36..=38 => Err(GgufError::RemovedTensorType(raw)),
            _ => Err(GgufError::UnsupportedTensorType(raw)),
        }
    }

    pub const fn ggml_type(self) -> u32 {
        self as u32
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q4_0 => "q4-0",
            Self::Q4_1 => "q4-1",
            Self::Q5_0 => "q5-0",
            Self::Q5_1 => "q5-1",
            Self::Q8_0 => "q8-0",
            Self::Q8_1 => "q8-1",
            Self::Q2K => "q2-k",
            Self::Q3K => "q3-k",
            Self::Q4K => "q4-k",
            Self::Q5K => "q5-k",
            Self::Q6K => "q6-k",
            Self::Q8K => "q8-k",
            Self::Iq2Xxs => "iq2-xxs",
            Self::Iq2Xs => "iq2-xs",
            Self::Iq3Xxs => "iq3-xxs",
            Self::Iq1S => "iq1-s",
            Self::Iq4Nl => "iq4-nl",
            Self::Iq3S => "iq3-s",
            Self::Iq2S => "iq2-s",
            Self::Iq4Xs => "iq4-xs",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F64 => "f64",
            Self::Iq1M => "iq1-m",
            Self::Bf16 => "bf16",
            Self::Tq1_0 => "tq1-0",
            Self::Tq2_0 => "tq2-0",
            Self::Mxfp4 => "mxfp4",
            Self::Nvfp4 => "nvfp4",
            Self::Q1_0 => "q1-0",
            Self::Q2_0 => "q2-0",
        }
    }

    pub const fn is_intermediate(self) -> bool {
        matches!(self, Self::Q8_1 | Self::Q8K)
    }

    pub const fn storage(self) -> (u64, u64) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq3Xxs => (256, 98),
            Self::Iq1S => (256, 50),
            Self::Iq4Nl => (32, 18),
            Self::Iq3S => (256, 110),
            Self::Iq2S => (256, 82),
            Self::Iq4Xs => (256, 136),
            Self::I8 => (1, 1),
            Self::I16 => (1, 2),
            Self::I32 => (1, 4),
            Self::I64 => (1, 8),
            Self::F64 => (1, 8),
            Self::Iq1M => (256, 56),
            Self::Bf16 => (1, 2),
            Self::Tq1_0 => (256, 54),
            Self::Tq2_0 => (256, 66),
            Self::Mxfp4 => (32, 17),
            Self::Nvfp4 => (64, 36),
            Self::Q1_0 => (128, 18),
            Self::Q2_0 => (64, 18),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufByteOrder {
    Little,
    Big,
}

#[derive(Clone, Debug, PartialEq)]
pub enum MetadataValue {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    Float32Bits(u32),
    Bool(bool),
    String(String),
    Bytes(Box<[u8]>),
    Array {
        element_type: ValueType,
        elements: u64,
    },
}

impl MetadataValue {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(value) => Some(*value),
            Self::Float32Bits(bits) => Some(f64::from(f32::from_bits(*bits))),
            _ => None,
        }
    }
}

/// The elements of one metadata array, one vector per element type.
///
/// Every array retains its declared element type, including empty and recursive arrays.
/// String elements retain bytes because tokenizer pieces need not be valid UTF-8.
#[derive(Clone, Debug, PartialEq)]
pub enum MetadataArray {
    Uint8(Vec<u8>),
    Int8(Vec<i8>),
    Uint16(Vec<u16>),
    Int16(Vec<i16>),
    Uint32(Vec<u32>),
    Int32(Vec<i32>),
    Float32(Vec<f32>),
    Bool(Vec<bool>),
    String(Vec<Box<[u8]>>),
    Uint64(Vec<u64>),
    Int64(Vec<i64>),
    Float64(Vec<f64>),
    Array(Vec<MetadataArray>),
}

impl MetadataArray {
    /// The element type this array holds, as the file declared it.
    #[must_use]
    pub const fn element_type(&self) -> ValueType {
        match self {
            Self::Uint8(_) => ValueType::Uint8,
            Self::Int8(_) => ValueType::Int8,
            Self::Uint16(_) => ValueType::Uint16,
            Self::Int16(_) => ValueType::Int16,
            Self::Uint32(_) => ValueType::Uint32,
            Self::Int32(_) => ValueType::Int32,
            Self::Float32(_) => ValueType::Float32,
            Self::Bool(_) => ValueType::Bool,
            Self::String(_) => ValueType::String,
            Self::Uint64(_) => ValueType::Uint64,
            Self::Int64(_) => ValueType::Int64,
            Self::Float64(_) => ValueType::Float64,
            Self::Array(_) => ValueType::Array,
        }
    }

    /// How many elements the array holds.
    ///
    /// This is the number [`MetadataValue::Array`] carries, because that number is computed from
    /// here rather than read a second time: the count and the contents are one fact.
    #[must_use]
    pub fn len(&self) -> u64 {
        let elements = match self {
            Self::Uint8(values) => values.len(),
            Self::Int8(values) => values.len(),
            Self::Uint16(values) => values.len(),
            Self::Int16(values) => values.len(),
            Self::Uint32(values) => values.len(),
            Self::Int32(values) => values.len(),
            Self::Float32(values) => values.len(),
            Self::Bool(values) => values.len(),
            Self::String(values) => values.len(),
            Self::Uint64(values) => values.len(),
            Self::Int64(values) => values.len(),
            Self::Float64(values) => values.len(),
            Self::Array(values) => values.len(),
        };
        elements as u64
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MetadataEntry {
    pub key: String,
    pub value_type: ValueType,
    pub value: MetadataValue,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDescriptor {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub quantization: QuantizationType,
    pub relative_offset: u64,
    pub byte_len: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GgufDocument {
    version: u32,
    byte_order: GgufByteOrder,
    file_len: u64,
    data_offset: u64,
    digest: [u8; 32],
    /// The digest of each tensor's exact source bytes, in [`Self::tensors`] order, over the leaves [`Self::digest`] is over
    /// too, so the two cannot describe different bytes.
    tensor_digests: Vec<[u8; 32]>,
    /// Those leaves, a list a tensor; none for a document that was put together of other ones.
    tensor_leaves: Vec<Vec<[u8; 32]>>,
    metadata: Vec<MetadataEntry>,
    /// The elements of every array in `metadata`, in the same order, keyed by the same key.
    ///
    /// They are not inside [`MetadataEntry`] because [`MetadataValue::Array`]'s shape is read by
    /// crates outside this one, and the count it carries is derived from the vector here rather
    /// than parsed twice — so the two cannot disagree about how long an array is.
    arrays: Vec<(String, MetadataArray)>,
    tensors: Vec<TensorDescriptor>,
}

impl GgufDocument {
    /// **A release directory's document** (`crate::release`): its metadata derived from the release's own
    /// configuration and tokenizer files, its tensors laid out over a virtual stream with no header (`data_offset`
    /// zero), the content digest and each tensor's digest the release reader took of the release's bytes.
    pub(crate) fn of_release(
        file_len: u64,
        digest: [u8; 32],
        (tensor_digests, tensor_leaves): (Vec<[u8; 32]>, Vec<Vec<[u8; 32]>>),
        metadata: Vec<MetadataEntry>,
        arrays: Vec<(String, MetadataArray)>,
        tensors: Vec<TensorDescriptor>,
    ) -> Self {
        Self {
            version: 3,
            byte_order: GgufByteOrder::Little,
            file_len,
            data_offset: 0,
            digest,
            tensor_digests,
            tensor_leaves,
            metadata,
            arrays,
            tensors,
        }
    }

    pub fn metadata(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata_entry(key).map(|entry| &entry.value)
    }

    pub fn metadata_entry(&self, key: &str) -> Option<&MetadataEntry> {
        self.metadata.iter().find(|entry| entry.key == key)
    }

    pub const fn version(&self) -> u32 {
        self.version
    }

    pub const fn byte_order(&self) -> GgufByteOrder {
        self.byte_order
    }

    pub fn validate_weight_use(&self) -> Result<(), GgufError> {
        for tensor in &self.tensors {
            if tensor.quantization.is_intermediate() {
                return Err(GgufError::IntermediateTensorType(
                    tensor.quantization.ggml_type(),
                ));
            }
        }
        Ok(())
    }

    pub const fn file_len(&self) -> u64 {
        self.file_len
    }

    pub const fn data_offset(&self) -> u64 {
        self.data_offset
    }

    /// **Whether this document is a release directory's** (`Self::of_release`: no header, `data_offset` zero) and not
    /// a GGUF file's, whose tensor data always lies past its header. The release door alone writes keys a GGUF may not
    /// declare (`tokenizer.chat_format`).
    pub const fn is_release(&self) -> bool {
        self.data_offset == 0
    }

    /// The file's content identity (`gguf-artifact`/2, [`tenta_execution_artifact::file_tree_digest`]), which is not the plain
    /// SHA-256 a catalogue pins.
    pub const fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// The digest of tensor `index`'s exact source bytes (`tentaforge-model-source`/2), taken in the admission stream.
    #[must_use]
    pub fn tensor_digest(&self, index: usize) -> Option<[u8; 32]> {
        self.tensor_digests.get(index).copied()
    }

    /// The leaves it is over, which a manifest carries for a tensor stored as the file has it.
    #[must_use]
    pub fn tensor_leaves(&self, index: usize) -> Option<&[[u8; 32]]> {
        self.tensor_leaves.get(index).map(Vec::as_slice)
    }

    pub fn metadata_entries(&self) -> &[MetadataEntry] {
        &self.metadata
    }

    /// The elements of the array a key holds, or nothing when the key is absent or is not an array.
    ///
    /// There is no third answer. Every array the reader admits keeps its elements, so `None` is a
    /// statement about the file and never about how this document was read — a caller cannot
    /// mistake "nothing was kept" for "the model declares none".
    #[must_use]
    pub fn array(&self, key: &str) -> Option<&MetadataArray> {
        self.arrays
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, array)| array)
    }

    /// Every array in the file, in the order the metadata declares them.
    pub fn arrays(&self) -> impl Iterator<Item = (&str, &MetadataArray)> {
        self.arrays.iter().map(|(key, array)| (key.as_str(), array))
    }

    pub fn tensors(&self) -> &[TensorDescriptor] {
        &self.tensors
    }
}

/// **A file's header and tensor directory, read without its payload** (ADR-0070, [`GgufHeader::read`]): what
/// recognition reads, with no digest, since no payload byte was read.
#[derive(Clone, Debug, PartialEq)]
pub struct GgufHeader {
    pub(crate) version: u32,
    pub(crate) file_len: u64,
    pub(crate) data_offset: u64,
    pub(crate) metadata: Vec<MetadataEntry>,
    pub(crate) arrays: Vec<(String, MetadataArray)>,
    pub(crate) tensors: Vec<TensorDescriptor>,
}

impl GgufHeader {
    pub const fn version(&self) -> u32 {
        self.version
    }

    pub const fn file_len(&self) -> u64 {
        self.file_len
    }

    pub const fn data_offset(&self) -> u64 {
        self.data_offset
    }
}

/// **What recognition reads of a file** (ADR-0070): its metadata and its tensor directory, from a whole read
/// ([`GgufDocument`]) or a header read ([`GgufHeader`]) alike.
pub trait GgufMetadata {
    /// Every metadata entry, in the file's order.
    fn metadata_entries(&self) -> &[MetadataEntry];
    /// The elements of the array a key holds.
    fn array(&self, key: &str) -> Option<&MetadataArray>;
    /// The tensor directory, in the file's order.
    fn tensors(&self) -> &[TensorDescriptor];
    /// **Whether the release door wrote this header** (a release directory's: no header, `data_offset` zero), not a GGUF
    /// file: a key only the door writes (`tentaforge.release.*`) is read from such a header alone.
    fn is_release(&self) -> bool;
    /// The value of a key.
    fn metadata(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata_entries()
            .iter()
            .find(|entry| entry.key == key)
            .map(|entry| &entry.value)
    }
}

impl GgufMetadata for GgufDocument {
    fn metadata_entries(&self) -> &[MetadataEntry] {
        GgufDocument::metadata_entries(self)
    }
    fn array(&self, key: &str) -> Option<&MetadataArray> {
        GgufDocument::array(self, key)
    }
    fn tensors(&self) -> &[TensorDescriptor] {
        GgufDocument::tensors(self)
    }
    fn is_release(&self) -> bool {
        GgufDocument::is_release(self)
    }
}

impl GgufMetadata for GgufHeader {
    fn metadata_entries(&self) -> &[MetadataEntry] {
        &self.metadata
    }
    fn array(&self, key: &str) -> Option<&MetadataArray> {
        self.arrays
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, array)| array)
    }
    fn tensors(&self) -> &[TensorDescriptor] {
        &self.tensors
    }
    fn is_release(&self) -> bool {
        self.data_offset == 0
    }
}

#[cfg(test)]
std::thread_local! {
    static ARRAY_CAPACITY: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ARRAY_ITEMS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn array_capacity<T>(capacity: usize) -> Vec<T> {
    let values = Vec::with_capacity(capacity);
    #[cfg(test)]
    ARRAY_CAPACITY.with(|total| total.set(total.get() + values.capacity()));
    values
}

fn record_array_item() {
    #[cfg(test)]
    ARRAY_ITEMS.with(|total| total.set(total.get() + 1));
}

fn metadata_alignment(metadata: &[MetadataEntry]) -> Result<u64, GgufError> {
    // One pattern, so the type and the value are matched together and no arm is left over that has
    // to be argued impossible.
    let alignment = match metadata
        .iter()
        .find(|entry| entry.key == "general.alignment")
    {
        None => DEFAULT_ALIGNMENT,
        Some(MetadataEntry {
            value_type: ValueType::Uint32,
            value: MetadataValue::Unsigned(value),
            ..
        }) => *value,
        Some(_) => return Err(GgufError::InvalidMetadata("invalid alignment type")),
    };
    if alignment == 0 || !alignment.is_power_of_two() || alignment > MAX_ALIGNMENT {
        return Err(GgufError::InvalidMetadata(
            "alignment must be a supported nonzero power of two",
        ));
    }
    Ok(alignment)
}

fn align_up(value: u64, alignment: u64) -> Result<u64, GgufError> {
    value
        .checked_add(alignment - 1)
        .map(|sum| sum & !(alignment - 1))
        .ok_or(GgufError::ArithmeticOverflow)
}

fn enforce_limit(name: &'static str, value: u64, limit: u64) -> Result<(), GgufError> {
    if value > limit {
        return Err(GgufError::LimitExceeded { name, value, limit });
    }
    Ok(())
}

fn to_usize(value: u64) -> Result<usize, GgufError> {
    usize::try_from(value).map_err(|_| GgufError::ArithmeticOverflow)
}

#[derive(Debug)]
pub enum GgufError {
    Io(io::Error),
    InvalidMagic,
    UnsupportedVersion(u32),
    UnsupportedVersionByteOrder(u32),
    NestedArraysVersionPending(u32),
    UnsupportedValueType(u32),
    UnsupportedTensorType(u32),
    RemovedTensorType(u32),
    IntermediateTensorType(u32),
    InvalidUtf8,
    Truncated,
    ArithmeticOverflow,
    LimitExceeded {
        name: &'static str,
        value: u64,
        limit: u64,
    },
    InvalidMetadata(&'static str),
    InvalidTensor(&'static str),
    DuplicateMetadataKey(String),
    DuplicateTensorName(String),
    TensorOutOfFile(String),
    OverlappingTensors {
        first: String,
        second: String,
    },
    LengthMismatch {
        declared: u64,
        observed: u64,
    },
}

impl fmt::Display for GgufError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for GgufError {}

/// Tests: the digests of the whole file `bytes` that `document` names the tensors of, taken in one piece: the file's, and each
/// tensor's with its leaves, in the directory's order.
#[cfg(test)]
type TensorDigests = Vec<([u8; 32], Vec<[u8; 32]>)>;

#[cfg(test)]
fn digests_of(document: &GgufDocument, bytes: &[u8]) -> ([u8; 32], TensorDigests) {
    use tenta_execution_artifact::{
        SourceExtent, chunk_leaves, file_tree_digest, source_tree_digest,
    };
    let own = document.tensors().iter().map(|own| {
        let offset = document.data_offset() + own.relative_offset;
        let leaves = chunk_leaves(&bytes[offset as usize..][..own.byte_len as usize]);
        let digest = source_tree_digest(own.byte_len, &leaves).expect("a tensor's digest");
        let extent = SourceExtent {
            offset,
            length: own.byte_len,
            digest,
        };
        (extent, leaves)
    });
    let own = own.collect::<Vec<_>>();
    let mut extents = own.iter().map(|own| own.0).collect::<Vec<_>>();
    extents.sort_by_key(|own| (own.offset, own.length));
    let (mut end, mut beside) = (0, Vec::new());
    for extent in &extents {
        let first = extent.offset as usize;
        beside.extend(chunk_leaves(&bytes[end.min(first)..first]));
        end = end.max(first + extent.length as usize);
    }
    beside.extend(chunk_leaves(&bytes[end..]));
    let file = file_tree_digest(bytes.len() as u64, &beside, &extents).expect("the file's digest");
    let tensors = own
        .into_iter()
        .map(|(extent, leaves)| (extent.digest, leaves));
    (file, tensors.collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    fn fixture() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&(ValueType::String as u32).to_le_bytes());
        string(&mut bytes, "llama");
        string(&mut bytes, "token_embd.weight");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&32u64.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        let aligned = align_up(bytes.len() as u64, 32).expect("fixture alignment") as usize;
        bytes.resize(aligned, 0);
        bytes.resize(aligned + 34, 0);
        bytes
    }

    fn read(bytes: Vec<u8>) -> GgufReadConstruction<Cursor<Vec<u8>>> {
        let len = bytes.len() as u64;
        read_reader(Cursor::new(bytes), len, GgufLimits::default())
    }

    fn read_reader<R: Read>(
        reader: R,
        file_len: u64,
        limits: GgufLimits,
    ) -> GgufReadConstruction<R> {
        let mut original =
            GgufReadConstruction::holding(GgufReadInput::Reader { reader, file_len }, limits);
        let _ = GgufDocument::read(&mut original, None);
        original
    }

    #[test]
    fn bounded_fixture_parses_without_materializing_tensor_data() {
        let original = read(fixture());
        let document = original.document().expect("valid fixture");
        assert_eq!(document.version, 3);
        assert_eq!(document.tensors.len(), 1);
        assert_eq!(document.tensors[0].byte_len, 34);
        assert_eq!(
            document.metadata("general.architecture"),
            Some(&MetadataValue::String("llama".to_owned()))
        );
    }

    /// A reader that answers at most 777 bytes a call, so buffers fill across many reads.
    struct Trickle(Cursor<Vec<u8>>);

    impl Read for Trickle {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            let limit = buffer.len().min(777);
            self.0.read(&mut buffer[..limit])
        }
    }

    /// **ADR-0035: every tensor's source digest comes out of the admission stream, and each is the
    /// plain SHA-256 of that tensor's bytes.** Three F32 tensors, two of them larger than the
    /// admission buffer and one straddling a buffer boundary, listed out of file order.
    ///
    /// **Mutation caught.** The tensor worker advancing past a tensor that continues into the next
    /// buffer (`stop <= end` flipped): the 5 MiB tensor's digest is then of its first piece only.
    #[test]
    fn admission_hashes_every_tensor_from_the_same_stream_as_the_file() {
        let (bytes, sizes, data) = three_tensor_file();
        let length = bytes.len() as u64;
        let original = read_reader(
            Trickle(Cursor::new(bytes.clone())),
            length,
            GgufLimits::default(),
        );
        let document = original.document().expect("the fixture is admitted");
        let (file, tensors) = digests_of(document, &bytes);
        assert_eq!(document.digest(), file);
        for (index, (name, offset, elements)) in sizes.iter().enumerate() {
            assert_eq!(document.tensors()[index].name, *name);
            let start = data + *offset as usize;
            let own = &bytes[start..start + *elements as usize * 4];
            let leaves = tenta_execution_artifact::chunk_leaves(own);
            assert_eq!(document.tensor_leaves(index), Some(&leaves[..]), "{name}");
            assert_eq!(
                document.tensor_digest(index),
                Some(tensors[index].0),
                "{name}"
            );
        }
        assert_eq!(document.tensor_digest(sizes.len()), None);
    }

    /// A reader that checks, at every call, that the watermark it was handed is not ahead of the
    /// bytes it has delivered.
    struct Watched {
        inner: Trickle,
        delivered: u64,
        watermark: std::sync::Arc<std::sync::Mutex<Option<Arc<AtomicU64>>>>,
        ahead: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl Read for Watched {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            if let Some(watermark) = self.watermark.lock().expect("the slot").as_ref()
                && watermark.load(AtomicOrdering::Acquire) > self.delivered
            {
                self.ahead.store(true, AtomicOrdering::Relaxed);
            }
            let read = self.inner.read(buffer)?;
            self.delivered += read as u64;
            Ok(read)
        }
    }

    /// **S2d: the stream's watermark never runs ahead of what admission has read, starts at the
    /// data offset and ends at the file's length.** A trailing reader waits on it, so a watermark
    /// that ran ahead would send it to the disk for bytes the stream has not brought in, and one
    /// that never reached the end would keep it waiting.
    ///
    /// **Mutation caught.** The watermark published before the buffer is read (then it is ahead of
    /// the reader at the next call); the store removed (it never reaches the end).
    #[test]
    fn the_stream_watermark_trails_the_read_and_reaches_the_end() {
        let (bytes, _, data) = three_tensor_file();
        let length = bytes.len() as u64;
        let slot = std::sync::Arc::new(std::sync::Mutex::new(None));
        let ahead = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reader = Watched {
            inner: Trickle(Cursor::new(bytes)),
            delivered: 0,
            watermark: std::sync::Arc::clone(&slot),
            ahead: std::sync::Arc::clone(&ahead),
        };
        let mut at_directory = None;
        struct Capture<'a> {
            at_directory: &'a mut Option<(u64, u64)>,
            slot: &'a std::sync::Arc<std::sync::Mutex<Option<Arc<AtomicU64>>>>,
        }
        impl GgufDirectoryReceiver for Capture<'_> {
            fn receive(
                &mut self,
                view: GgufDirectoryView<'_>,
            ) -> Result<(), DirectoryReceiverRefused> {
                *self.at_directory = Some((
                    view.data_offset,
                    view.watermark.load(AtomicOrdering::Acquire),
                ));
                *self.slot.lock().expect("the slot") = Some(Arc::clone(view.watermark));
                Ok(())
            }
            fn refusal(&self) -> Option<&(dyn std::error::Error + 'static)> {
                None
            }
        }
        let mut receiver = Capture {
            at_directory: &mut at_directory,
            slot: &slot,
        };
        let mut body = OriginalDirectoryBody::holding();
        let mut target = OriginalDirectoryTarget::holding(&mut receiver, &mut body);
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader,
                file_len: length,
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut original, Some(&mut target)).expect("the fixture is admitted");
        assert_eq!(at_directory, Some((data as u64, data as u64)));
        assert!(
            !ahead.load(AtomicOrdering::Relaxed),
            "the watermark ran ahead of the bytes admission had read"
        );
        let streamed = slot
            .lock()
            .expect("the slot")
            .clone()
            .expect("the watermark");
        assert_eq!(streamed.load(AtomicOrdering::Acquire), length);
    }

    /// A fixture tensor: its name, its offset in the data section and its F32 element count.
    type FixtureTensor = (&'static str, u64, u64);

    /// Three F32 tensors, two of them larger than the admission buffer and one straddling a buffer
    /// boundary, listed out of file order; answers the file, the tensors and the data offset.
    pub(super) fn three_tensor_file() -> (Vec<u8>, [FixtureTensor; 3], usize) {
        let sizes: [(&str, u64, u64); 3] = [
            ("c.weight", 8 * 1024 * 1024 + 256, 2 * 1024 * 1024),
            ("a.weight", 0, 768 * 1024),
            ("b.weight", 768 * 1024 * 4, 1280 * 1024),
        ];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(sizes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        for (name, offset, elements) in sizes {
            string(&mut bytes, name);
            bytes.extend_from_slice(&1u32.to_le_bytes());
            bytes.extend_from_slice(&elements.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        let data = align_up(bytes.len() as u64, 32).expect("alignment") as usize;
        bytes.resize(data, 0);
        let end = sizes
            .iter()
            .map(|(_, offset, elements)| offset + elements * 4)
            .max()
            .expect("tensors") as usize;
        bytes.extend((0..end).map(|index| (index * 31 % 253) as u8));
        bytes.extend_from_slice(&[9; 100]);
        (bytes, sizes, data)
    }

    #[test]
    fn truncation_and_unsupported_version_fail_closed() {
        let mut truncated = fixture();
        truncated.pop();
        let truncated_len = truncated.len() as u64;
        assert!(matches!(
            read_reader(Cursor::new(truncated), truncated_len, GgufLimits::default()).refusal(),
            Some(GgufRefusalView::Format(GgufError::TensorOutOfFile(_)))
        ));

        let mut wrong_version = fixture();
        wrong_version[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            read(wrong_version).refusal(),
            Some(GgufRefusalView::Format(GgufError::UnsupportedVersion(1)))
        ));
    }

    #[test]
    fn duplicate_metadata_and_excessive_counts_fail_closed() {
        let mut duplicate = fixture();
        duplicate[16..24].copy_from_slice(&2u64.to_le_bytes());
        let first_tensor = duplicate
            .windows("token_embd.weight".len())
            .position(|window| window == b"token_embd.weight")
            .expect("tensor marker")
            - 8;
        let entry = duplicate[24..first_tensor].to_vec();
        duplicate.splice(first_tensor..first_tensor, entry);
        assert!(matches!(
            read(duplicate).refusal(),
            Some(GgufRefusalView::Format(GgufError::DuplicateMetadataKey(_)))
        ));

        let mut excessive = fixture();
        excessive[8..16].copy_from_slice(&5_000u64.to_le_bytes());
        assert!(matches!(
            read(excessive).refusal(),
            Some(GgufRefusalView::Format(GgufError::LimitExceeded {
                name: "tensor count",
                ..
            }))
        ));
    }

    #[test]
    fn metadata_budget_is_enforced_before_entry_allocation() {
        let bytes = fixture();
        let len = bytes.len() as u64;
        let limits = GgufLimits {
            metadata_bytes: 24,
            ..GgufLimits::default()
        };
        assert!(matches!(
            read_reader(Cursor::new(bytes), len, limits).refusal(),
            Some(GgufRefusalView::Format(GgufError::LimitExceeded {
                name: "metadata bytes",
                ..
            }))
        ));
    }

    #[test]
    fn tensor_directory_and_alignment_are_bounded() {
        let bytes = fixture();
        let len = bytes.len() as u64;
        let tensor_name = bytes
            .windows("token_embd.weight".len())
            .position(|window| window == b"token_embd.weight")
            .expect("tensor name") as u64;
        let limits = GgufLimits {
            metadata_bytes: tensor_name + "token_embd.weight".len() as u64,
            ..GgufLimits::default()
        };
        assert!(matches!(
            read_reader(Cursor::new(bytes), len, limits).refusal(),
            Some(GgufRefusalView::Format(GgufError::LimitExceeded {
                name: "metadata bytes",
                ..
            }))
        ));

        let metadata = vec![MetadataEntry {
            key: "general.alignment".to_owned(),
            value_type: ValueType::Uint32,
            value: MetadataValue::Unsigned(MAX_ALIGNMENT * 2),
        }];
        assert!(matches!(
            metadata_alignment(&metadata),
            Err(GgufError::InvalidMetadata(_))
        ));
    }

    #[test]
    fn tensor_range_overflow_and_unknown_type_fail_closed() {
        let mut out_of_file = fixture();
        let name_start = out_of_file
            .windows("token_embd.weight".len())
            .position(|window| window == b"token_embd.weight")
            .expect("tensor name");
        let offset = name_start + "token_embd.weight".len() + 4 + 8 + 4;
        out_of_file[offset..offset + 8].copy_from_slice(&(u64::MAX - 31).to_le_bytes());
        assert!(matches!(
            read(out_of_file).refusal(),
            Some(GgufRefusalView::Format(GgufError::ArithmeticOverflow))
        ));

        let mut unknown = fixture();
        let type_offset = name_start + "token_embd.weight".len() + 4 + 8;
        unknown[type_offset..type_offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            read(unknown).refusal(),
            Some(GgufRefusalView::Format(GgufError::UnsupportedTensorType(
                u32::MAX
            )))
        ));
    }

    #[test]
    fn ggml_type_thirty_reads_as_bf16_and_a_neighbouring_type_still_refuses() {
        // The fixture's one tensor is 32 elements of `Q8_0`: one block of 34 bytes. Retyping it to
        // 30 makes it 32 elements of BF16, which is 64 bytes, so the payload has to grow to match
        // or the reader refuses it as out of file. Both halves are checked, because the storage
        // rule is what makes a new type number safe to admit.
        let name_start = fixture()
            .windows("token_embd.weight".len())
            .position(|window| window == b"token_embd.weight")
            .expect("tensor name");
        let type_offset = name_start + "token_embd.weight".len() + 4 + 8;

        let mut too_short = fixture();
        too_short[type_offset..type_offset + 4].copy_from_slice(&30u32.to_le_bytes());
        assert!(
            matches!(
                read(too_short).refusal(),
                Some(GgufRefusalView::Format(GgufError::TensorOutOfFile(_)))
            ),
            "34 bytes cannot hold 32 BF16 elements, and the storage rule has to say so"
        );

        let mut bf16 = fixture();
        bf16[type_offset..type_offset + 4].copy_from_slice(&30u32.to_le_bytes());
        bf16.resize(bf16.len() + 30, 0);
        let original = read(bf16);
        let document = original
            .document()
            .expect("a BF16 tensor with a payload that fits");
        assert_eq!(document.tensors[0].quantization, QuantizationType::Bf16);
        assert_eq!(document.tensors[0].byte_len, 64);

        // The neighbouring removed type remains an explicit refusal.
        let mut neighbour = fixture();
        neighbour[type_offset..type_offset + 4].copy_from_slice(&31u32.to_le_bytes());
        assert!(matches!(
            read(neighbour).refusal(),
            Some(GgufRefusalView::Format(GgufError::RemovedTensorType(31)))
        ));
    }

    /// A container with the metadata entries given verbatim and one 32-element `Q8_0` tensor.
    ///
    /// The entries are byte strings on purpose: a fail-closed test has to be able to write a length
    /// that lies, a type code nothing defines and a boolean that is neither 0 nor 1, none of which a
    /// typed builder would let it spell.
    fn container(entries: &[Vec<u8>]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for entry in entries {
            bytes.extend_from_slice(entry);
        }
        string(&mut bytes, "token_embd.weight");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&32u64.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        let aligned = align_up(bytes.len() as u64, 32).expect("fixture alignment") as usize;
        bytes.resize(aligned, 0);
        bytes.resize(aligned + 34, 0);
        bytes
    }

    /// One metadata entry whose value is an array of `element_type` with `declared` elements and
    /// `payload` as its raw contents.
    fn array_entry(key: &str, element_type: u32, declared: u64, payload: &[u8]) -> Vec<u8> {
        let mut entry = Vec::new();
        string(&mut entry, key);
        entry.extend_from_slice(&(ValueType::Array as u32).to_le_bytes());
        entry.extend_from_slice(&element_type.to_le_bytes());
        entry.extend_from_slice(&declared.to_le_bytes());
        entry.extend_from_slice(payload);
        entry
    }

    fn string_payload(values: &[&[u8]]) -> Vec<u8> {
        let mut payload = Vec::new();
        for value in values {
            payload.extend_from_slice(&(value.len() as u64).to_le_bytes());
            payload.extend_from_slice(value);
        }
        payload
    }

    #[test]
    fn array_elements_are_kept_and_the_count_comes_from_them() {
        let tokens: &[&[u8]] = &[b"<unk>", b"\xe2\x96\x81Ala", b"ma"];
        let mut types = Vec::new();
        for value in [2i32, 1, 1] {
            types.extend_from_slice(&value.to_le_bytes());
        }
        let bytes = container(&[
            array_entry(
                "tokenizer.ggml.tokens",
                ValueType::String as u32,
                3,
                &string_payload(tokens),
            ),
            array_entry(
                "tokenizer.ggml.token_type",
                ValueType::Int32 as u32,
                3,
                &types,
            ),
        ]);
        let original = read(bytes);
        let document = original.document().expect("valid fixture");

        let Some(MetadataArray::String(kept)) = document.array("tokenizer.ggml.tokens") else {
            panic!("the token array must come back as strings");
        };
        let kept: Vec<&[u8]> = kept.iter().map(|token| &**token).collect();
        assert_eq!(kept, tokens, "the elements are the file's bytes");
        assert_eq!(
            document.array("tokenizer.ggml.token_type"),
            Some(&MetadataArray::Int32(vec![2, 1, 1]))
        );
        assert_eq!(
            document.array("tokenizer.ggml.scores"),
            None,
            "an absent key"
        );

        // The count in the value and the elements beside it are one fact, not two that must agree,
        // and the two lists are the same list: one kept array per array entry, in the same order,
        // agreeing about the element type and the length.
        let entries: Vec<&MetadataEntry> = document
            .metadata_entries()
            .iter()
            .filter(|entry| matches!(entry.value, MetadataValue::Array { .. }))
            .collect();
        let kept: Vec<(&str, &MetadataArray)> = document.arrays().collect();
        assert_eq!(entries.len(), kept.len(), "one kept array per array entry");
        for (entry, (key, array)) in entries.iter().zip(kept) {
            assert_eq!(entry.key, key, "in the order the metadata declares them");
            let MetadataValue::Array {
                element_type,
                elements,
            } = entry.value
            else {
                panic!("filtered to arrays above");
            };
            assert_eq!(elements, array.len(), "{key} counts what it holds");
            assert_eq!(
                element_type,
                array.element_type(),
                "{key} holds what it declares"
            );
        }
    }

    #[test]
    fn a_string_array_element_that_is_not_utf8_is_kept_as_bytes() {
        // A vocabulary piece is a byte string: half of a two-byte character is an ordinary piece.
        // The reader has always walked past these bytes, so keeping them must not start refusing a
        // file it admits today.
        let pieces: &[&[u8]] = &[b"\xc4", b"\x85"];
        let bytes = container(&[array_entry(
            "tokenizer.ggml.tokens",
            ValueType::String as u32,
            2,
            &string_payload(pieces),
        )]);
        let original = read(bytes);
        let document = original.document().expect("a byte string is not a refusal");
        let Some(MetadataArray::String(kept)) = document.array("tokenizer.ggml.tokens") else {
            panic!("the token array must come back as strings");
        };
        let kept: Vec<&[u8]> = kept.iter().map(|token| &**token).collect();
        assert_eq!(kept, pieces);
    }

    #[test]
    fn a_truncated_array_and_a_lying_length_fail_closed() {
        // Three elements declared, two written, and the file stops there: the third read runs off
        // the end. Nothing may be padded out and no short array may be handed back.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&array_entry(
            "tokenizer.ggml.tokens",
            ValueType::String as u32,
            3,
            &string_payload(&[b"a", b"b"]),
        ));
        assert!(
            matches!(
                read(bytes).refusal(),
                Some(GgufRefusalView::Format(GgufError::Truncated))
            ),
            "an array that runs off the end of the file must be refused"
        );

        // Three declared and two written, but with a tensor directory behind them: the third length
        // is then read out of bytes that are not a length at all, and the number it spells is
        // refused against the string bound before anything is allocated for it.
        let bytes = container(&[array_entry(
            "tokenizer.ggml.tokens",
            ValueType::String as u32,
            3,
            &string_payload(&[b"a", b"b"]),
        )]);
        assert!(matches!(
            read(bytes).refusal(),
            Some(GgufRefusalView::Format(GgufError::LimitExceeded {
                name: "string bytes",
                ..
            }))
        ));

        // One element declared, and its length says the file is far longer than it is.
        let mut payload = Vec::new();
        payload.extend_from_slice(&(u64::MAX - 7).to_le_bytes());
        let bytes = container(&[array_entry(
            "tokenizer.ggml.tokens",
            ValueType::String as u32,
            1,
            &payload,
        )]);
        assert!(matches!(
            read(bytes).refusal(),
            Some(GgufRefusalView::Format(GgufError::LimitExceeded {
                name: "string bytes",
                ..
            }))
        ));

        // A scalar run whose byte length overflows.
        let bytes = container(&[array_entry(
            "overflowing",
            ValueType::Uint64 as u32,
            u64::MAX / 4,
            &[],
        )]);
        assert!(matches!(
            read(bytes).refusal(),
            Some(GgufRefusalView::Format(GgufError::LimitExceeded {
                name: "array element count",
                ..
            }))
        ));
    }

    #[test]
    fn an_invalid_boolean_and_an_unknown_element_type_are_refused() {
        let bytes = container(&[array_entry(
            "tokenizer.ggml.flags",
            ValueType::Bool as u32,
            2,
            &[1, 7],
        )]);
        assert!(
            matches!(
                read(bytes).refusal(),
                Some(GgufRefusalView::Format(GgufError::InvalidMetadata(
                    "invalid boolean"
                )))
            ),
            "a third byte value is not `true`"
        );

        let bytes = container(&[array_entry("unknown.elements", 13, 1, &[0; 8])]);
        assert!(matches!(
            read(bytes).refusal(),
            Some(GgufRefusalView::Format(GgufError::UnsupportedValueType(13)))
        ));

        let mut bytes = container(&[array_entry("nested", ValueType::Array as u32, 1, &[0; 12])]);
        bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            read(bytes).refusal(),
            Some(GgufRefusalView::Format(
                GgufError::NestedArraysVersionPending(2)
            ))
        ));
    }

    #[test]
    fn an_array_past_the_element_limit_is_refused_before_it_is_read() {
        let payload = string_payload(&[b"a", b"b", b"c"]);
        let bytes = container(&[array_entry(
            "tokenizer.ggml.tokens",
            ValueType::String as u32,
            3,
            &payload,
        )]);
        let len = bytes.len() as u64;
        let limits = GgufLimits {
            array_elements: 2,
            ..GgufLimits::default()
        };
        assert!(matches!(
            read_reader(Cursor::new(bytes), len, limits).refusal(),
            Some(GgufRefusalView::Format(GgufError::LimitExceeded {
                name: "array element count",
                value: 3,
                limit: 2,
            }))
        ));
    }

    #[test]
    fn admission_compares_no_length_or_digest_and_reaches_the_recognition() {
        let mut original = read(fixture());
        let document = original.fixture_document_mut().expect("fixture");
        // ADR-0070: any length and any digest reach the file's own recognition, which a fixture of no model refuses
        for (file_len, first_byte) in [(1, 0), (u64::MAX, 0xa5)] {
            document.file_len = file_len;
            document.digest[0] = first_byte;
            assert!(matches!(
                crate::validate_frozen(document),
                Err(crate::ProfileError::Recognition(_))
            ));
        }
        document.version = 2;
        assert_eq!(
            crate::validate_frozen(document),
            Err(crate::ProfileError::UnsupportedVersion { version: 2 })
        );
    }
}

#[cfg(test)]
mod universal_source_tests {
    use super::*;
    use std::io::Cursor;

    fn integer(bytes: &mut Vec<u8>, value: u64, width: usize, order: GgufByteOrder) {
        match order {
            GgufByteOrder::Little => bytes.extend_from_slice(&value.to_le_bytes()[..width]),
            GgufByteOrder::Big => bytes.extend_from_slice(&value.to_be_bytes()[8 - width..]),
        }
    }

    fn text(bytes: &mut Vec<u8>, value: &[u8], order: GgufByteOrder) {
        integer(bytes, value.len() as u64, 8, order);
        bytes.extend_from_slice(value);
    }

    fn array(kind: u32, count: u64, payload: &[u8], order: GgufByteOrder) -> Vec<u8> {
        let mut bytes = Vec::new();
        integer(&mut bytes, u64::from(kind), 4, order);
        integer(&mut bytes, count, 8, order);
        bytes.extend_from_slice(payload);
        bytes
    }

    type Metadata = (String, u32, Vec<u8>);
    type Tensor = (String, u32, Vec<u64>, u64);

    fn file(
        version: u32,
        order: GgufByteOrder,
        metadata: &[Metadata],
        tensors: &[Tensor],
        length: usize,
    ) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        integer(&mut bytes, u64::from(version), 4, order);
        integer(&mut bytes, tensors.len() as u64, 8, order);
        integer(&mut bytes, metadata.len() as u64, 8, order);
        for (key, kind, payload) in metadata {
            text(&mut bytes, key.as_bytes(), order);
            integer(&mut bytes, u64::from(*kind), 4, order);
            bytes.extend_from_slice(payload);
        }
        for (name, kind, dimensions, offset) in tensors {
            text(&mut bytes, name.as_bytes(), order);
            integer(&mut bytes, dimensions.len() as u64, 4, order);
            for dimension in dimensions {
                integer(&mut bytes, *dimension, 8, order);
            }
            integer(&mut bytes, u64::from(*kind), 4, order);
            integer(&mut bytes, *offset, 8, order);
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend((0..length).map(|index| (index * 37) as u8));
        bytes
    }

    fn read(bytes: &[u8], limits: GgufLimits) -> GgufReadConstruction<Cursor<&[u8]>> {
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: Cursor::new(bytes),
                file_len: bytes.len() as u64,
            },
            limits,
        );
        let _ = GgufDocument::read(&mut original, None);
        original
    }

    fn hex(text: &str) -> Vec<u8> {
        text.as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                let high = char::from(pair[0]).to_digit(16).expect("literal hex");
                let low = char::from(pair[1]).to_digit(16).expect("literal hex");
                (high * 16 + low) as u8
            })
            .collect()
    }

    fn nested(order: GgufByteOrder) -> Vec<u8> {
        let raw = match order {
            GgufByteOrder::Little => "0900000001000000000000000000000001000000000000007f",
            GgufByteOrder::Big => "0000000900000000000000010000000000000000000000017f",
        };
        file(3, order, &[("nested".to_owned(), 9, hex(raw))], &[], 0)
    }

    fn reset_array_usage() {
        ARRAY_CAPACITY.with(|total| total.set(0));
        ARRAY_ITEMS.with(|total| total.set(0));
    }

    #[test]
    fn independent_storage_geometry_covers_all_active_codes_and_source_hashes() {
        let expected = [
            (0_u32, 1_u64, 4_u64),
            (1_u32, 1_u64, 2_u64),
            (2_u32, 32_u64, 18_u64),
            (3_u32, 32_u64, 20_u64),
            (6_u32, 32_u64, 22_u64),
            (7_u32, 32_u64, 24_u64),
            (8_u32, 32_u64, 34_u64),
            (9_u32, 32_u64, 36_u64),
            (10_u32, 256_u64, 84_u64),
            (11_u32, 256_u64, 110_u64),
            (12_u32, 256_u64, 144_u64),
            (13_u32, 256_u64, 176_u64),
            (14_u32, 256_u64, 210_u64),
            (15_u32, 256_u64, 292_u64),
            (16_u32, 256_u64, 66_u64),
            (17_u32, 256_u64, 74_u64),
            (18_u32, 256_u64, 98_u64),
            (19_u32, 256_u64, 50_u64),
            (20_u32, 32_u64, 18_u64),
            (21_u32, 256_u64, 110_u64),
            (22_u32, 256_u64, 82_u64),
            (23_u32, 256_u64, 136_u64),
            (24_u32, 1_u64, 1_u64),
            (25_u32, 1_u64, 2_u64),
            (26_u32, 1_u64, 4_u64),
            (27_u32, 1_u64, 8_u64),
            (28_u32, 1_u64, 8_u64),
            (29_u32, 256_u64, 56_u64),
            (30_u32, 1_u64, 2_u64),
            (34_u32, 256_u64, 54_u64),
            (35_u32, 256_u64, 66_u64),
            (39_u32, 32_u64, 17_u64),
            (40_u32, 64_u64, 36_u64),
            (41_u32, 128_u64, 18_u64),
            (42_u32, 64_u64, 18_u64),
        ];
        for (version, order) in [
            (2, GgufByteOrder::Little),
            (3, GgufByteOrder::Little),
            (3, GgufByteOrder::Big),
        ] {
            for (code, elements, stored) in expected {
                let bytes = file(
                    version,
                    order,
                    &[],
                    &[("weight".to_owned(), code, vec![elements, 2], 0)],
                    (stored * 2) as usize,
                );
                let original = read(&bytes, GgufLimits::default());
                let document = original.document().expect("active source geometry");
                let tensor = &document.tensors()[0];
                assert_eq!(document.version(), version);
                assert_eq!(document.byte_order(), order);
                assert_eq!(tensor.quantization.ggml_type(), code);
                assert_eq!(tensor.quantization.storage(), (elements, stored));
                assert_eq!(tensor.byte_len, stored * 2);
                let (whole, payload) = digests_of(document, &bytes);
                assert_eq!(document.digest(), whole);
                assert_eq!(document.tensor_digest(0), Some(payload[0].0));
                if code == 9 || code == 15 {
                    assert!(
                        matches!(document.validate_weight_use(), Err(GgufError::IntermediateTensorType(value)) if value == code)
                    );
                } else {
                    assert!(document.validate_weight_use().is_ok());
                }
            }
        }
    }

    #[test]
    fn removed_unknown_and_legacy_versions_keep_distinct_refusals() {
        for code in [4, 5, 31, 32, 33, 36, 37, 38] {
            let bytes = file(
                3,
                GgufByteOrder::Little,
                &[],
                &[("weight".to_owned(), code, vec![256], 0)],
                1024,
            );
            assert!(
                matches!(read(&bytes, GgufLimits::default()).refusal(), Some(GgufRefusalView::Format(GgufError::RemovedTensorType(value))) if *value == code)
            );
        }
        for code in [43, 255, u32::MAX] {
            assert!(
                matches!(QuantizationType::parse(code), Err(GgufError::UnsupportedTensorType(value)) if value == code)
            );
        }
        for version in [0, 1, 4, u32::MAX] {
            let bytes = file(version, GgufByteOrder::Little, &[], &[], 0);
            assert!(
                matches!(read(&bytes, GgufLimits::default()).refusal(), Some(GgufRefusalView::Format(GgufError::UnsupportedVersion(value))) if *value == version)
            );
        }
        let bytes = file(2, GgufByteOrder::Big, &[], &[], 0);
        assert!(matches!(
            read(&bytes, GgufLimits::default()).refusal(),
            Some(GgufRefusalView::Format(
                GgufError::UnsupportedVersionByteOrder(2)
            ))
        ));
    }

    #[test]
    fn source_rows_refuse_total_divisibility_without_innermost_divisibility() {
        let bytes = file(
            3,
            GgufByteOrder::Little,
            &[],
            &[("weight".to_owned(), 12, vec![1, 256], 0)],
            144,
        );
        assert!(matches!(
            read(&bytes, GgufLimits::default()).refusal(),
            Some(GgufRefusalView::Format(GgufError::InvalidTensor(
                "innermost dimension is not divisible by the storage block"
            )))
        ));
    }

    #[test]
    fn scalar_and_array_leaf_widths_preserve_exact_raw_bits_in_both_byte_orders() {
        for order in [GgufByteOrder::Little, GgufByteOrder::Big] {
            let mut metadata = Vec::new();
            for (kind, width, bits) in [
                (0_u32, 1, 255_u64),
                (1, 1, 128),
                (2, 2, 65_535),
                (3, 2, 32_768),
                (4, 4, u64::from(u32::MAX)),
                (5, 4, 0x8000_0000),
                (6, 4, 0x7f80_0001),
                (7, 1, 1),
                (10, 8, u64::MAX),
                (11, 8, 0x8000_0000_0000_0000),
                (12, 8, 0x7ff0_0000_0000_0001),
            ] {
                let mut payload = Vec::new();
                integer(&mut payload, bits, width, order);
                metadata.push((format!("meta.k{kind}"), kind, payload.clone()));
                metadata.push((format!("meta.a{kind}"), 9, array(kind, 1, &payload, order)));
            }
            for (key, bits) in [
                ("meta.positive_zero", 0_u32),
                ("meta.negative_zero", 0x8000_0000),
            ] {
                let mut payload = Vec::new();
                integer(&mut payload, u64::from(bits), 4, order);
                metadata.push((key.to_owned(), 6, payload));
            }
            let mut raw = Vec::new();
            text(&mut raw, &[0xff, 0x80, 0], order);
            metadata.push(("meta.raw".to_owned(), 8, raw.clone()));
            metadata.push(("meta.strings".to_owned(), 9, array(8, 1, &raw, order)));
            let mut utf8 = Vec::new();
            text(&mut utf8, b"valid\0text", order);
            metadata.push(("meta.utf8".to_owned(), 8, utf8));
            let bytes = file(3, order, &metadata, &[], 0);
            let original = read(&bytes, GgufLimits::default());
            let document = original.document().expect("typed metadata");
            for (key, expected) in [
                ("meta.k0", MetadataValue::Unsigned(255)),
                ("meta.k1", MetadataValue::Signed(-128)),
                ("meta.k2", MetadataValue::Unsigned(65_535)),
                ("meta.k3", MetadataValue::Signed(-32_768)),
                ("meta.k4", MetadataValue::Unsigned(u64::from(u32::MAX))),
                ("meta.k5", MetadataValue::Signed(i64::from(i32::MIN))),
                ("meta.k6", MetadataValue::Float32Bits(0x7f80_0001)),
                ("meta.k7", MetadataValue::Bool(true)),
                ("meta.k10", MetadataValue::Unsigned(u64::MAX)),
                ("meta.k11", MetadataValue::Signed(i64::MIN)),
            ] {
                assert_eq!(document.metadata(key), Some(&expected), "{key}");
            }
            assert_eq!(
                document.metadata("meta.positive_zero"),
                Some(&MetadataValue::Float32Bits(0))
            );
            assert_eq!(
                document.metadata("meta.negative_zero"),
                Some(&MetadataValue::Float32Bits(0x8000_0000))
            );
            let Some(MetadataValue::Float(value)) = document.metadata("meta.k12") else {
                panic!("F64 metadata");
            };
            assert_eq!(value.to_bits(), 0x7ff0_0000_0000_0001);
            assert_eq!(
                document.metadata("meta.raw"),
                Some(&MetadataValue::Bytes(
                    vec![0xff, 0x80, 0].into_boxed_slice()
                ))
            );
            assert_eq!(
                document.metadata("meta.utf8"),
                Some(&MetadataValue::String("valid\0text".to_owned()))
            );
            assert_eq!(
                document.array("meta.a0"),
                Some(&MetadataArray::Uint8(vec![255]))
            );
            assert_eq!(
                document.array("meta.a1"),
                Some(&MetadataArray::Int8(vec![-128]))
            );
            assert_eq!(
                document.array("meta.a2"),
                Some(&MetadataArray::Uint16(vec![65_535]))
            );
            assert_eq!(
                document.array("meta.a3"),
                Some(&MetadataArray::Int16(vec![-32_768]))
            );
            assert_eq!(
                document.array("meta.a4"),
                Some(&MetadataArray::Uint32(vec![u32::MAX]))
            );
            assert_eq!(
                document.array("meta.a5"),
                Some(&MetadataArray::Int32(vec![i32::MIN]))
            );
            let Some(MetadataArray::Float32(values)) = document.array("meta.a6") else {
                panic!("F32 array");
            };
            assert_eq!(values[0].to_bits(), 0x7f80_0001);
            assert_eq!(
                document.array("meta.a7"),
                Some(&MetadataArray::Bool(vec![true]))
            );
            assert_eq!(
                document.array("meta.a10"),
                Some(&MetadataArray::Uint64(vec![u64::MAX]))
            );
            assert_eq!(
                document.array("meta.a11"),
                Some(&MetadataArray::Int64(vec![i64::MIN]))
            );
            let Some(MetadataArray::Float64(values)) = document.array("meta.a12") else {
                panic!("F64 array");
            };
            assert_eq!(values[0].to_bits(), 0x7ff0_0000_0000_0001);
            assert_eq!(
                document.array("meta.strings"),
                Some(&MetadataArray::String(vec![
                    vec![0xff, 0x80, 0].into_boxed_slice()
                ]))
            );
        }
    }

    #[test]
    fn original_nested_depth_refuses_before_child_capacity_or_push() {
        for order in [GgufByteOrder::Little, GgufByteOrder::Big] {
            let bytes = nested(order);
            reset_array_usage();
            let original = read(
                &bytes,
                GgufLimits {
                    metadata_depth: 2,
                    metadata_values: 3,
                    array_elements: 2,
                    aggregate_array_elements: 2,
                    ..GgufLimits::default()
                },
            );
            let document = original.document().expect("exact depth");
            assert_eq!(
                document.array("nested"),
                Some(&MetadataArray::Array(vec![MetadataArray::Uint8(vec![127])]))
            );
            assert_eq!(ARRAY_CAPACITY.with(std::cell::Cell::get), 2);
            assert_eq!(ARRAY_ITEMS.with(std::cell::Cell::get), 2);
            reset_array_usage();
            let result = read(
                &bytes,
                GgufLimits {
                    metadata_depth: 1,
                    ..GgufLimits::default()
                },
            );
            assert_eq!(ARRAY_CAPACITY.with(std::cell::Cell::get), 1);
            assert_eq!(ARRAY_ITEMS.with(std::cell::Cell::get), 0);
            assert!(matches!(
                result.refusal(),
                Some(GgufRefusalView::Format(GgufError::LimitExceeded {
                    name: "metadata depth",
                    value: 2,
                    limit: 1
                }))
            ));
        }
    }

    #[test]
    fn nested_literal_heterogeneous_empty_and_malformed_children_remain_typed() {
        let order = GgufByteOrder::Little;
        let payload = hex(
            "090000000200000000000000010000000100000000000000ff0800000001000000000000000200000000000000ff80",
        );
        let bytes = file(3, order, &[("nested".to_owned(), 9, payload)], &[], 0);
        let original = read(&bytes, GgufLimits::default());
        let document = original.document().expect("independent nested literal");
        assert_eq!(
            document.array("nested"),
            Some(&MetadataArray::Array(vec![
                MetadataArray::Int8(vec![-1]),
                MetadataArray::String(vec![vec![0xff, 0x80].into_boxed_slice()])
            ]))
        );
        let bytes = file(
            3,
            order,
            &[("nested".to_owned(), 9, hex("090000000000000000000000"))],
            &[],
            0,
        );
        let original = read(&bytes, GgufLimits::default());
        let document = original.document().expect("empty array of arrays");
        assert_eq!(
            document.array("nested"),
            Some(&MetadataArray::Array(vec![]))
        );
        for (payload, error) in [
            (
                "0900000001000000000000000d0000000000000000000000",
                "unknown",
            ),
            (
                "09000000010000000000000007000000010000000000000002",
                "boolean",
            ),
        ] {
            let bytes = file(3, order, &[("nested".to_owned(), 9, hex(payload))], &[], 0);
            let result = read(&bytes, GgufLimits::default());
            match error {
                "unknown" => assert!(matches!(
                    result.refusal(),
                    Some(GgufRefusalView::Format(GgufError::UnsupportedValueType(13)))
                )),
                _ => assert!(matches!(
                    result.refusal(),
                    Some(GgufRefusalView::Format(GgufError::InvalidMetadata(
                        "invalid boolean"
                    )))
                )),
            }
        }
    }

    /// ADR-0012 aggregate-limit amendment (2026-10-03): under the default limits the running
    /// totals stop at `GGUF_AGGREGATE_METADATA_LIMIT` (4,000,000), while one array stays bounded
    /// by `array_elements` (1,000,000), as in the reader before the universal source work.
    #[test]
    fn default_aggregate_limits_are_four_million() {
        assert_eq!(GGUF_AGGREGATE_METADATA_LIMIT, 4_000_000);
        let order = GgufByteOrder::Little;
        let arrays = |counts: &[u64]| -> Vec<u8> {
            let metadata: Vec<Metadata> = counts
                .iter()
                .enumerate()
                .map(|(index, &count)| {
                    let payload = vec![7_u8; usize::try_from(count).expect("count")];
                    (format!("a{index}"), 9, array(0, count, &payload, order))
                })
                .collect();
            file(3, order, &metadata, &[], 0)
        };
        let refusal = |counts: &[u64]| {
            let bytes = arrays(counts);
            let original = read(&bytes, GgufLimits::default());
            original.refusal().map(|refusal| format!("{refusal:?}"))
        };
        // Four array roots and 3,999,996 elements: exactly 4,000,000 metadata values.
        assert_eq!(refusal(&[1_000_000, 1_000_000, 1_000_000, 999_996]), None);
        assert_eq!(
            refusal(&[1_000_000, 1_000_000, 1_000_000, 999_997]).as_deref(),
            Some("LimitExceeded { name: \"metadata values\", value: 4000001, limit: 4000000 }")
        );
        // 4,000,001 elements across five arrays, refused before the value total is reached.
        assert_eq!(
            refusal(&[1_000_000, 1_000_000, 1_000_000, 999_990, 11]).as_deref(),
            Some(
                "LimitExceeded { name: \"aggregate array elements\", value: 4000001, limit: 4000000 }"
            )
        );
        assert_eq!(
            refusal(&[1_000_001]).as_deref(),
            Some("LimitExceeded { name: \"array element count\", value: 1000001, limit: 1000000 }")
        );
    }

    #[test]
    fn running_budgets_refuse_before_subsequent_array_growth() {
        let order = GgufByteOrder::Little;
        let metadata = [
            ("first".to_owned(), 9, array(0, 2, &[1, 2], order)),
            ("second".to_owned(), 9, array(0, 2, &[3, 4], order)),
        ];
        let bytes = file(3, order, &metadata, &[], 0);
        reset_array_usage();
        let result = read(
            &bytes,
            GgufLimits {
                aggregate_array_elements: 3,
                ..GgufLimits::default()
            },
        );
        assert!(matches!(
            result.refusal(),
            Some(GgufRefusalView::Format(GgufError::LimitExceeded {
                name: "aggregate array elements",
                value: 4,
                limit: 3
            }))
        ));
        assert_eq!(ARRAY_CAPACITY.with(std::cell::Cell::get), 2);
        assert_eq!(ARRAY_ITEMS.with(std::cell::Cell::get), 2);
        reset_array_usage();
        let result = read(
            &bytes,
            GgufLimits {
                metadata_values: 5,
                ..GgufLimits::default()
            },
        );
        assert!(matches!(
            result.refusal(),
            Some(GgufRefusalView::Format(GgufError::LimitExceeded {
                name: "metadata values",
                ..
            }))
        ));
        assert_eq!(ARRAY_CAPACITY.with(std::cell::Cell::get), 2);
        assert_eq!(ARRAY_ITEMS.with(std::cell::Cell::get), 2);
        let mut raw = Vec::new();
        text(&mut raw, b"1234", order);
        let bytes = file(
            3,
            order,
            &[("a".to_owned(), 8, raw.clone()), ("b".to_owned(), 8, raw)],
            &[],
            0,
        );
        assert!(matches!(
            read(
                &bytes,
                GgufLimits {
                    aggregate_string_bytes: 9,
                    ..GgufLimits::default()
                }
            )
            .refusal(),
            Some(GgufRefusalView::Format(GgufError::LimitExceeded {
                name: "aggregate string bytes",
                value: 10,
                limit: 9
            }))
        ));
        assert!(matches!(
            read(
                &bytes,
                GgufLimits {
                    metadata_depth: 65,
                    ..GgufLimits::default()
                }
            )
            .refusal(),
            Some(GgufRefusalView::Format(GgufError::LimitExceeded {
                name: "metadata depth configuration",
                ..
            }))
        ));
    }

    #[test]
    fn truncated_tensor_framing_never_returns_a_partial_document() {
        let bytes = file(
            3,
            GgufByteOrder::Little,
            &[],
            &[("weight".to_owned(), 0, vec![1], 0)],
            4,
        );
        for cut in 0..bytes.len() {
            assert!(
                !read(&bytes[..cut], GgufLimits::default()).is_complete(),
                "cut={cut}"
            );
        }
    }
}
