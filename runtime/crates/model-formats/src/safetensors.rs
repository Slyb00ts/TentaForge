// =============================================================================
// File: safetensors.rs
// Description: Streaming bounded safetensors header and tensor-directory reader.
// Example: SafetensorsDocument::read_file(path, SafetensorsLimits::default())
// =============================================================================

//! The second container this crate can read, and the first test of whether the format path
//! `TF-P02-023` drew can take one.
//!
//! ## The layout
//!
//! ```text
//! [0, 8)                        header length N, little-endian u64
//! [8, 8 + N)                    UTF-8 JSON object, space-padded by the writer
//! [8 + N, file_len)             the data section; every tensor's extent is relative to 8 + N
//! ```
//!
//! The header object maps a tensor name to `{"dtype": ..., "shape": [...], "data_offsets": [b, e]}`,
//! with the reserved key `__metadata__` carrying a string-to-string map.
//!
//! ## What is checked before a single byte of the data section is looked at
//!
//! The file is untrusted input, so the order matters: the header length is bounded and checked
//! against the file length, the header is parsed under [`crate::JsonError`]'s bounds, and only then
//! are extents computed — with checked arithmetic throughout, so no offset can wrap into range.
//! A tensor whose end passes the end of the file, two tensors whose extents overlap, a byte length
//! that disagrees with shape × dtype width, a dtype this crate does not know, a header longer than
//! the file, and a header length that overflows when the eight-byte prefix is added: each is a
//! refusal, and each has a test that feeds the bytes that produce it.
//!
//! ## What this reader deliberately does not do
//!
//! - It does not map the file into memory and it deserializes nothing executable. The data section
//!   is streamed through the hasher and never interpreted.
//! - A [`SafetensorsDocument`] does not follow a `model.safetensors.index.json`: each tensor's
//!   offset is its own file's. A shard index is read by [`read_indexed_set`] (members in memory)
//!   and [`read_indexed_files`] (members on disk), which hold every binding to the member that
//!   holds the tensor, both ways, and keep each member's own directory. Handing this reader an
//!   index file refuses in [`SafetensorsError::LimitExceeded`], because the first eight bytes of
//!   `{\n  "metadata"` read as an astronomically large header length.
//! - It does not map a safetensors dtype onto [`crate::QuantizationType`]. That enum spells the
//!   GGML block formats; `BF16` and `F8_E4M3` are not among them, and inventing an equivalence
//!   would be exactly the silent default this card forbids.

use crate::JsonError;
use crate::json::JsonBudget;
use crate::json::{self, JsonLimits, JsonValue};
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

/// The eight-byte little-endian header length that opens the file.
const HEADER_LENGTH_BYTES: u64 = 8;

/// The reserved header key that is a metadata map rather than a tensor.
const METADATA_KEY: &str = "__metadata__";

/// How deep the header's JSON may nest.
///
/// The grammar is object → tensor entry → array → integer, which is three levels of container.
/// Four is that with one level of slack, and anything deeper is a header this reader does not
/// understand.
const HEADER_JSON_DEPTH: u32 = 4;

/// The bounds a safetensors read runs under.
///
/// ## How these bounds relate to the JSON value budget
///
/// [`json_limits`] derives a total value budget from these numbers, and that budget is what caps
/// the *parse*. The two are not the same guard and neither is redundant, so the window in which
/// each one acts is written down here rather than left to be re-derived:
///
/// - `tensors` refuses on the declared entry count **after** a successful parse. Under the defaults
///   the budget is `16_384 * 16 + 1_024 * 2 + 8 = 264_200` values, and the cheapest tensor entry a
///   header can spell costs seven of them (the entry object, the dtype string, the shape array, one
///   extent, the `data_offsets` array, two offsets). So the budget alone would admit up to
///   `264_200 / 7 = 37_742` entries, and this bound is the only thing refusing anything in
///   `16_385 ..= 37_742`. Past that the budget refuses first, with
///   [`JsonError::ValueLimitExceeded`]. Both windows are load-bearing; this one is tested by
///   `the_tensor_count_bound_is_crossed_and_refuses_before_the_value_budget`.
/// - `metadata_entries` refuses on the entry count of `__metadata__`. A metadata entry costs one
///   value, so the budget would admit far more than 1 024 and this bound acts alone.
/// - `name_bytes` **is** the JSON string bound: it is handed straight to
///   [`JsonLimits::string_bytes`], so it refuses inside the parser as [`JsonError::StringTooLong`]
///   rather than through [`enforce_limit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SafetensorsLimits {
    /// The largest header this reader will allocate and parse.
    pub header_bytes: u64,
    /// The largest number of tensors a header may declare.
    pub tensors: u64,
    /// The most dimensions one tensor may have.
    pub tensor_dimensions: u32,
    /// The most entries `__metadata__` may carry.
    pub metadata_entries: u64,
    /// The longest tensor name or metadata string, in bytes.
    pub name_bytes: u64,
    pub number_bytes: u64,
}

impl Default for SafetensorsLimits {
    fn default() -> Self {
        Self {
            header_bytes: 64 * 1024 * 1024,
            // The largest single-file header in this tree's corpus declares 2672 tensors. This is a
            // refusal on untrusted input, not a capacity estimate.
            tensors: 16_384,
            // A vision patch embedding in that same corpus is rank five.
            tensor_dimensions: 8,
            metadata_entries: 1_024,
            name_bytes: 4_096,
            number_bytes: 65_536,
        }
    }
}

/// Shared bounds for one explicit index and all its actual member files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SafetensorsCollectionLimits {
    pub per_file: SafetensorsLimits,
    pub index_bytes: u64,
    pub member_files: u64,
    pub index_entries: u64,
    pub index_metadata_entries: u64,
    pub index_json_values: u64,
    pub index_json_depth: u32,
    pub raw_number_bytes: u64,
    pub artifact_bytes: u64,
    pub header_bytes: u64,
    pub json_values: u64,
    pub decoded_string_bytes: u64,
    pub locator_bytes: u64,
    pub tensors: u64,
    pub shape_axes: u64,
    pub metadata_entries: u64,
}

impl Default for SafetensorsCollectionLimits {
    fn default() -> Self {
        Self {
            per_file: SafetensorsLimits::default(),
            index_bytes: 16_777_216,
            member_files: 1_024,
            index_entries: 65_536,
            index_metadata_entries: 1_024,
            index_json_values: 4_194_304,
            index_json_depth: 32,
            raw_number_bytes: 268_435_456,
            artifact_bytes: 1_099_511_627_776,
            header_bytes: 268_435_456,
            json_values: 4_194_304,
            decoded_string_bytes: 268_435_456,
            locator_bytes: 4_194_304,
            tensors: 65_536,
            shape_axes: 524_288,
            metadata_entries: 65_536,
        }
    }
}

/// Admitted grammar usage; these counters do not measure allocator capacity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SafetensorsUsage {
    pub member_files: u64,
    pub artifact_bytes: u64,
    pub header_bytes: u64,
    pub locator_bytes: u64,
    pub tensors: u64,
    pub shape_axes: u64,
    pub metadata_entries: u64,
    pub json_values: u64,
    pub decoded_string_bytes: u64,
    pub raw_number_bytes: u64,
}

/// One mutable source-grammar budget shared by an index and every member.
#[derive(Debug)]
pub struct SafetensorsBudget {
    limits: SafetensorsCollectionLimits,
    usage: SafetensorsUsage,
    json: JsonBudget,
}

impl SafetensorsBudget {
    pub fn new(limits: SafetensorsCollectionLimits) -> Result<Self, SafetensorsError> {
        enforce_limit("member_files", limits.member_files, 65_535)?;
        json_limits(limits.per_file)?;
        enforce_limit("index_json_depth", u64::from(limits.index_json_depth), 64)?;
        Ok(Self {
            limits,
            usage: SafetensorsUsage::default(),
            json: JsonBudget::new(
                limits.json_values,
                limits.decoded_string_bytes,
                limits.raw_number_bytes,
            ),
        })
    }

    pub fn single_file(per_file: SafetensorsLimits) -> Result<Self, SafetensorsError> {
        let values = json_limits(per_file)?.values;
        let shape_axes = per_file
            .tensors
            .checked_mul(u64::from(per_file.tensor_dimensions))
            .ok_or(SafetensorsError::ArithmeticOverflow)?;
        Self::new(SafetensorsCollectionLimits {
            per_file,
            index_bytes: 0,
            member_files: 1,
            index_entries: 0,
            index_metadata_entries: 0,
            index_json_values: 0,
            index_json_depth: 0,
            raw_number_bytes: per_file.header_bytes,
            artifact_bytes: u64::MAX,
            header_bytes: per_file.header_bytes,
            json_values: values,
            decoded_string_bytes: per_file.header_bytes,
            locator_bytes: 0,
            tensors: per_file.tensors,
            shape_axes,
            metadata_entries: per_file.metadata_entries,
        })
    }

    #[must_use]
    pub const fn limits(&self) -> &SafetensorsCollectionLimits {
        &self.limits
    }

    #[must_use]
    pub fn usage(&self) -> SafetensorsUsage {
        let (json_values, decoded_string_bytes, raw_number_bytes) = self.json.usage();
        SafetensorsUsage {
            json_values,
            decoded_string_bytes,
            raw_number_bytes,
            ..self.usage
        }
    }

    fn charge(
        counter: &mut u64,
        amount: u64,
        limit: u64,
        name: &'static str,
    ) -> Result<(), SafetensorsError> {
        let next = counter
            .checked_add(amount)
            .ok_or(SafetensorsError::ArithmeticOverflow)?;
        enforce_limit(name, next, limit)?;
        *counter = next;
        Ok(())
    }
}

fn json_error(error: JsonError) -> SafetensorsError {
    match error {
        JsonError::AggregateOverflow => SafetensorsError::ArithmeticOverflow,
        JsonError::AggregateLimitExceeded { name, value, limit } => {
            SafetensorsError::LimitExceeded { name, value, limit }
        }
        other => SafetensorsError::Header(other),
    }
}

/// The element types the safetensors specification defines.
///
/// Closed on purpose. A dtype outside this set is [`SafetensorsError::UnsupportedDtype`], never a
/// default and never a tensor quietly left out of the directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SafetensorsDtype {
    Bool,
    U8,
    I8,
    F8E5M2,
    F8E4M3,
    U16,
    I16,
    F16,
    Bf16,
    U32,
    I32,
    F32,
    U64,
    I64,
    F64,
    F4,
    F6E2M3,
    F6E3M2,
    F8E8M0,
    F8E4M3Fnuz,
    F8E5M2Fnuz,
    C64,
}

impl SafetensorsDtype {
    fn parse(raw: &str) -> Result<Self, SafetensorsError> {
        match raw {
            "BOOL" => Ok(Self::Bool),
            "U8" => Ok(Self::U8),
            "I8" => Ok(Self::I8),
            "F8_E5M2" => Ok(Self::F8E5M2),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "U16" => Ok(Self::U16),
            "I16" => Ok(Self::I16),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::Bf16),
            "U32" => Ok(Self::U32),
            "I32" => Ok(Self::I32),
            "F32" => Ok(Self::F32),
            "U64" => Ok(Self::U64),
            "I64" => Ok(Self::I64),
            "F64" => Ok(Self::F64),
            "F4" => Ok(Self::F4),
            "F6_E2M3" => Ok(Self::F6E2M3),
            "F6_E3M2" => Ok(Self::F6E3M2),
            "F8_E8M0" => Ok(Self::F8E8M0),
            "F8_E4M3FNUZ" => Ok(Self::F8E4M3Fnuz),
            "F8_E5M2FNUZ" => Ok(Self::F8E5M2Fnuz),
            "C64" => Ok(Self::C64),
            other => Err(SafetensorsError::UnsupportedDtype(other.to_owned())),
        }
    }

    /// The spelling the header uses, so a report does not depend on a `Debug` format.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::F8E5M2 => "F8_E5M2",
            Self::F8E4M3 => "F8_E4M3",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::U32 => "U32",
            Self::I32 => "I32",
            Self::F32 => "F32",
            Self::U64 => "U64",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::F4 => "F4",
            Self::F6E2M3 => "F6_E2M3",
            Self::F6E3M2 => "F6_E3M2",
            Self::F8E8M0 => "F8_E8M0",
            Self::F8E4M3Fnuz => "F8_E4M3FNUZ",
            Self::F8E5M2Fnuz => "F8_E5M2FNUZ",
            Self::C64 => "C64",
        }
    }

    /// Storage bits per element, including subbyte source encodings.
    #[must_use]
    pub const fn bit_width(self) -> u32 {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E5M2 | Self::F8E4M3 => 8,
            Self::U16 | Self::I16 | Self::F16 | Self::Bf16 => 16,
            Self::U32 | Self::I32 | Self::F32 => 32,
            Self::U64 | Self::I64 | Self::F64 | Self::C64 => 64,
            Self::F4 => 4,
            Self::F6E2M3 | Self::F6E3M2 => 6,
            Self::F8E8M0 | Self::F8E4M3Fnuz | Self::F8E5M2Fnuz => 8,
        }
    }
}

/// One tensor as the header declares it.
///
/// `relative_offset` is relative to the start of the data section, which is what
/// [`SafetensorsDocument::data_offset`] reports — the same split [`crate::TensorDescriptor`] uses
/// for GGUF, so a consumer of both does not need two coordinate systems.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsTensor {
    pub name: String,
    pub dtype: SafetensorsDtype,
    pub shape: Vec<u64>,
    pub relative_offset: u64,
    pub byte_len: u64,
}

/// A validated safetensors container: its header, its tensor directory and the hash of its bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct SafetensorsDocument {
    file_len: u64,
    header_len: u64,
    data_offset: u64,
    sha256: [u8; 32],
    metadata: Vec<(String, String)>,
    tensors: Vec<SafetensorsTensor>,
}

impl SafetensorsDocument {
    pub fn read_file(
        path: impl AsRef<Path>,
        limits: SafetensorsLimits,
    ) -> Result<Self, SafetensorsError> {
        let file = File::open(path).map_err(SafetensorsError::Io)?;
        let file_len = file.metadata().map_err(SafetensorsError::Io)?.len();
        let mut budget = SafetensorsBudget::single_file(limits)?;
        Self::read(BufReader::new(file), file_len, &mut budget)
    }

    /// Reads and validates a container of `file_len` bytes.
    ///
    /// The whole stream is consumed so the artifact hash covers the file rather than its header,
    /// and so a stream that is shorter or longer than declared is refused instead of accepted.
    pub fn read(
        reader: impl Read,
        file_len: u64,
        budget: &mut SafetensorsBudget,
    ) -> Result<Self, SafetensorsError> {
        let limits = budget.limits.per_file;
        SafetensorsBudget::charge(
            &mut budget.usage.member_files,
            1,
            budget.limits.member_files,
            "member_files",
        )?;
        SafetensorsBudget::charge(
            &mut budget.usage.artifact_bytes,
            file_len,
            budget.limits.artifact_bytes,
            "artifact_bytes",
        )?;
        if file_len < HEADER_LENGTH_BYTES {
            return Err(SafetensorsError::Truncated);
        }
        let mut stream = HashingReader::new(reader);

        let mut prefix = [0u8; 8];
        stream.read_exact_hashed(&mut prefix)?;
        let header_len = u64::from_le_bytes(prefix);
        enforce_limit("header bytes", header_len, limits.header_bytes)?;
        let data_offset = HEADER_LENGTH_BYTES
            .checked_add(header_len)
            .ok_or(SafetensorsError::ArithmeticOverflow)?;
        if data_offset > file_len {
            return Err(SafetensorsError::HeaderOutOfFile {
                header_len,
                file_len,
            });
        }

        let header_bytes =
            usize::try_from(header_len).map_err(|_| SafetensorsError::ArithmeticOverflow)?;
        SafetensorsBudget::charge(
            &mut budget.usage.header_bytes,
            header_len,
            budget.limits.header_bytes,
            "header_bytes",
        )?;
        let mut header = vec![0u8; header_bytes];
        stream.read_exact_hashed(&mut header)?;

        let value =
            json::read_json(&header, json_limits(limits)?, &mut budget.json).map_err(json_error)?;
        let JsonValue::Object(members) = value else {
            return Err(json_error(json::JsonError::NotAnObject));
        };
        let metadata = read_metadata(&members, limits, budget)?;
        let tensors = read_tensors(&members, limits, budget)?;
        let complete_coverage = validate_extents(&tensors, data_offset, file_len)?;

        stream.consume_to_end()?;
        if stream.position != file_len {
            return Err(SafetensorsError::LengthMismatch {
                declared: file_len,
                observed: stream.position,
            });
        }
        if !complete_coverage {
            return Err(SafetensorsError::InvalidHeader(
                "tensor extents do not cover data",
            ));
        }
        Ok(Self {
            file_len,
            header_len,
            data_offset,
            sha256: stream.finalize(),
            metadata,
            tensors,
        })
    }

    #[must_use]
    pub const fn file_len(&self) -> u64 {
        self.file_len
    }

    #[must_use]
    pub const fn header_len(&self) -> u64 {
        self.header_len
    }

    /// The first byte of the data section: every `relative_offset` is measured from here.
    #[must_use]
    pub const fn data_offset(&self) -> u64 {
        self.data_offset
    }

    #[must_use]
    pub const fn sha256(&self) -> [u8; 32] {
        self.sha256
    }

    #[must_use]
    pub fn metadata_entries(&self) -> &[(String, String)] {
        &self.metadata
    }

    #[must_use]
    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.metadata
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
    }

    #[must_use]
    pub fn tensors(&self) -> &[SafetensorsTensor] {
        &self.tensors
    }

    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&SafetensorsTensor> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }
}

/// One actual named member and its immutable parsed tensor facts.
#[derive(Debug)]
pub struct SafetensorsMember<'a> {
    locator: &'a str,
    bytes: &'a [u8],
    document: SafetensorsDocument,
}

impl<'a> SafetensorsMember<'a> {
    #[must_use]
    pub const fn locator(&self) -> &'a str {
        self.locator
    }
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }
    #[must_use]
    pub const fn document(&self) -> &SafetensorsDocument {
        &self.document
    }
}

/// Original index bytes and complete actual member associations.
#[derive(Debug)]
pub struct SafetensorsSet<'a> {
    index_locator: &'a str,
    index_bytes: &'a [u8],
    index_sha256: [u8; 32],
    bindings: Vec<(String, String)>,
    metadata: Option<Vec<(String, JsonValue)>>,
    members: Vec<SafetensorsMember<'a>>,
    usage: SafetensorsUsage,
}

impl<'a> SafetensorsSet<'a> {
    #[must_use]
    pub const fn index_locator(&self) -> &'a str {
        self.index_locator
    }
    #[must_use]
    pub const fn index_bytes(&self) -> &'a [u8] {
        self.index_bytes
    }
    #[must_use]
    pub const fn index_sha256(&self) -> [u8; 32] {
        self.index_sha256
    }
    #[must_use]
    pub fn bindings(&self) -> &[(String, String)] {
        &self.bindings
    }
    #[must_use]
    pub fn metadata(&self) -> Option<&[(String, JsonValue)]> {
        self.metadata.as_deref()
    }
    #[must_use]
    pub fn members(&self) -> &[SafetensorsMember<'a>] {
        &self.members
    }
    #[must_use]
    pub const fn usage(&self) -> SafetensorsUsage {
        self.usage
    }
}

/// **An index and its members, associated both ways**: what the shared core answers before the
/// caller keeps its members in its own form (borrowed bytes or files).
struct IndexedCollection {
    index_sha256: [u8; 32],
    bindings: Vec<(String, String)>,
    metadata: Option<Vec<(String, JsonValue)>>,
    documents: Vec<SafetensorsDocument>,
    usage: SafetensorsUsage,
}

/// **The one association rule of an index and its members**, whatever holds the members' bytes:
/// `members` names each member and its length, and `read_member` reads member `at` under the shared
/// budget. Every index binding names a listed member, every listed member is referenced, every
/// member tensor is bound to exactly the member that holds it, and no tensor is stored twice.
fn read_collection(
    index_locator: &str,
    index_bytes: &[u8],
    members: &[(&str, u64)],
    limits: SafetensorsCollectionLimits,
    mut read_member: impl FnMut(
        usize,
        &mut SafetensorsBudget,
    ) -> Result<SafetensorsDocument, SafetensorsError>,
) -> Result<IndexedCollection, SafetensorsError> {
    let artifacts = members;
    let mut budget = SafetensorsBudget::new(limits)?;
    enforce_limit("index_bytes", index_bytes.len() as u64, limits.index_bytes)?;
    enforce_limit("member_files", artifacts.len() as u64, limits.member_files)?;
    let mut artifact_bytes = index_bytes.len() as u64;
    let mut locator_bytes = index_locator.len() as u64;
    for &(name, length) in artifacts {
        artifact_bytes = artifact_bytes
            .checked_add(length)
            .ok_or(SafetensorsError::ArithmeticOverflow)?;
        locator_bytes = locator_bytes
            .checked_add(name.len() as u64)
            .ok_or(SafetensorsError::ArithmeticOverflow)?;
    }
    enforce_limit("artifact_bytes", artifact_bytes, limits.artifact_bytes)?;
    enforce_limit("locator_bytes", locator_bytes, limits.locator_bytes)?;
    budget.usage.locator_bytes = locator_bytes;
    crate::artifact_name::validate_artifact_name(index_locator)
        .map_err(|()| SafetensorsError::InvalidAssociation("invalid index locator"))?;
    enforce_limit(
        "locator name bytes",
        index_locator.len() as u64,
        limits.per_file.name_bytes,
    )?;
    let mut names = std::collections::BTreeSet::new();
    for &(name, _) in artifacts {
        crate::artifact_name::validate_artifact_name(name)
            .map_err(|()| SafetensorsError::InvalidAssociation("invalid member locator"))?;
        enforce_limit(
            "locator name bytes",
            name.len() as u64,
            limits.per_file.name_bytes,
        )?;
        if name == index_locator {
            return Err(SafetensorsError::InvalidAssociation(
                "equal index/member locator",
            ));
        }
        if !names.insert(name) {
            return Err(SafetensorsError::InvalidAssociation("duplicate locator"));
        }
    }
    names.insert(index_locator);
    for &name in &names {
        for (offset, _) in name.match_indices('/') {
            let ancestor = name
                .get(..offset)
                .ok_or(SafetensorsError::ArithmeticOverflow)?;
            if names.contains(ancestor) {
                return Err(SafetensorsError::InvalidAssociation(
                    "file/ancestor collision",
                ));
            }
        }
    }
    names.remove(index_locator);
    SafetensorsBudget::charge(
        &mut budget.usage.artifact_bytes,
        index_bytes.len() as u64,
        limits.artifact_bytes,
        "artifact_bytes",
    )?;
    SafetensorsBudget::charge(
        &mut budget.usage.header_bytes,
        index_bytes.len() as u64,
        limits.header_bytes,
        "header_bytes",
    )?;
    let value = json::read_json(
        index_bytes,
        JsonLimits {
            depth: limits.index_json_depth,
            string_bytes: limits.per_file.name_bytes,
            values: limits.index_json_values,
            number_bytes: limits.per_file.number_bytes,
        },
        &mut budget.json,
    )
    .map_err(json_error)?;
    let JsonValue::Object(mut index) = value else {
        return Err(json_error(json::JsonError::NotAnObject));
    };
    if index
        .iter()
        .any(|(name, _)| !matches!(name.as_str(), "weight_map" | "metadata"))
    {
        return Err(SafetensorsError::InvalidHeader("unsupported index field"));
    }
    let weights = json::member(&index, "weight_map")
        .and_then(JsonValue::as_object)
        .ok_or(SafetensorsError::InvalidHeader(
            "weight_map is not an object",
        ))?;
    enforce_limit("index_entries", weights.len() as u64, limits.index_entries)?;
    let mut bindings = Vec::with_capacity(weights.len());
    let mut binding_names = std::collections::BTreeMap::new();
    let mut referenced_members = std::collections::BTreeSet::new();
    for (tensor, value) in weights {
        let member = value.as_text().ok_or(SafetensorsError::InvalidHeader(
            "weight_map value is not text",
        ))?;
        crate::artifact_name::validate_artifact_name(member)
            .map_err(|()| SafetensorsError::InvalidAssociation("invalid member locator"))?;
        if !names.contains(member) {
            return Err(SafetensorsError::InvalidAssociation("missing member"));
        }
        binding_names.insert(tensor.as_str(), member);
        referenced_members.insert(member);
        bindings.push((tensor.clone(), member.to_owned()));
    }
    if let Some(value) = json::member(&index, "metadata") {
        let fields = value.as_object().ok_or(SafetensorsError::InvalidHeader(
            "index metadata is not an object",
        ))?;
        enforce_limit(
            "index_metadata_entries",
            fields.len() as u64,
            limits.index_metadata_entries,
        )?;
        SafetensorsBudget::charge(
            &mut budget.usage.metadata_entries,
            fields.len() as u64,
            limits.metadata_entries,
            "metadata_entries",
        )?;
    }
    let mut documents = Vec::with_capacity(artifacts.len());
    let mut tensors = std::collections::BTreeSet::new();
    for (at, &(locator, _)) in artifacts.iter().enumerate() {
        if !referenced_members.contains(locator) {
            return Err(SafetensorsError::InvalidAssociation("unreferenced member"));
        }
        let document = read_member(at, &mut budget)?;
        for tensor in document.tensors() {
            if !tensors.insert(tensor.name.as_str().to_owned()) {
                return Err(SafetensorsError::InvalidAssociation("duplicate tensor"));
            }
            let expected = binding_names
                .get(tensor.name.as_str())
                .ok_or(SafetensorsError::InvalidAssociation("missing map entry"))?;
            if *expected != locator {
                return Err(SafetensorsError::InvalidAssociation("wrong member"));
            }
        }
        documents.push(document);
    }
    if tensors.len() != bindings.len() {
        return Err(SafetensorsError::InvalidAssociation("missing map entry"));
    }
    let metadata = if let Some(position) = index.iter().position(|(name, _)| name == "metadata") {
        let (_, value) = index.remove(position);
        let JsonValue::Object(fields) = value else {
            return Err(SafetensorsError::InvalidHeader(
                "index metadata is not an object",
            ));
        };
        Some(fields)
    } else {
        None
    };
    Ok(IndexedCollection {
        index_sha256: Sha256::digest(index_bytes).into(),
        bindings,
        metadata,
        documents,
        usage: budget.usage(),
    })
}

/// Parses an explicit collection without discovering or opening any other files.
pub fn read_indexed_set<'a>(
    index_locator: &'a str,
    index_bytes: &'a [u8],
    artifacts: &[(&'a str, &'a [u8])],
    limits: SafetensorsCollectionLimits,
) -> Result<SafetensorsSet<'a>, SafetensorsError> {
    let lengths: Vec<(&str, u64)> = artifacts
        .iter()
        .map(|&(name, bytes)| (name, bytes.len() as u64))
        .collect();
    let collection = read_collection(
        index_locator,
        index_bytes,
        &lengths,
        limits,
        |at, budget| {
            let bytes = artifacts
                .get(at)
                .map(|&(_, bytes)| bytes)
                .ok_or(SafetensorsError::ArithmeticOverflow)?;
            SafetensorsDocument::read(std::io::Cursor::new(bytes), bytes.len() as u64, budget)
        },
    )?;
    let members = artifacts
        .iter()
        .zip(collection.documents)
        .map(|(&(locator, bytes), document)| SafetensorsMember {
            locator,
            bytes,
            document,
        })
        .collect();
    Ok(SafetensorsSet {
        index_locator,
        index_bytes,
        index_sha256: collection.index_sha256,
        bindings: collection.bindings,
        metadata: collection.metadata,
        members,
        usage: collection.usage,
    })
}

/// **A container's directory, read without its data** (the header-only read recognition needs, as
/// [`crate::GgufHeader`] is GGUF's): its length, where its data begins and every tensor, each extent proven inside the
/// file. No byte past the header is read, so no digest is taken; an admission hashes the data itself.
pub fn read_safetensors_directory(
    path: &Path,
    limits: SafetensorsLimits,
) -> Result<(u64, u64, Vec<SafetensorsTensor>), SafetensorsError> {
    let file = File::open(path).map_err(SafetensorsError::Io)?;
    let (file_len, header, tensors) = read_retained_directory(&file, limits)?;
    Ok((file_len, header.len() as u64, tensors))
}

/// [`read_safetensors_directory`] of a file the caller keeps open, at its first byte: its length, every byte before its
/// data (the header with its length prefix) and its tensors.
pub(crate) fn read_retained_directory(
    mut file: &File,
    limits: SafetensorsLimits,
) -> Result<(u64, Vec<u8>, Vec<SafetensorsTensor>), SafetensorsError> {
    let file_len = file.metadata().map_err(SafetensorsError::Io)?.len();
    if file_len < HEADER_LENGTH_BYTES {
        return Err(SafetensorsError::Truncated);
    }
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix).map_err(SafetensorsError::Io)?;
    let header_len = u64::from_le_bytes(prefix);
    enforce_limit("header bytes", header_len, limits.header_bytes)?;
    let data_offset = HEADER_LENGTH_BYTES
        .checked_add(header_len)
        .ok_or(SafetensorsError::ArithmeticOverflow)?;
    if data_offset > file_len {
        return Err(SafetensorsError::HeaderOutOfFile {
            header_len,
            file_len,
        });
    }
    let mut header =
        vec![0u8; usize::try_from(data_offset).map_err(|_| SafetensorsError::ArithmeticOverflow)?];
    let (length, body) = header.split_at_mut(prefix.len());
    length.copy_from_slice(&prefix);
    file.read_exact(body).map_err(SafetensorsError::Io)?;
    let mut budget = SafetensorsBudget::single_file(limits)?;
    let value =
        json::read_json(body, json_limits(limits)?, &mut budget.json).map_err(json_error)?;
    let JsonValue::Object(members) = value else {
        return Err(json_error(json::JsonError::NotAnObject));
    };
    let tensors = read_tensors(&members, limits, &mut budget)?;
    if !validate_extents(&tensors, data_offset, file_len)? {
        return Err(SafetensorsError::InvalidHeader(
            "tensor extents do not cover data",
        ));
    }
    Ok((file_len, header, tensors))
}

/// **An index and its member files, read from disk**: the same association as
/// [`SafetensorsSet`], each member kept as its parsed directory (its data section was streamed
/// through the reader, not held).
#[derive(Debug)]
pub struct SafetensorsFileSet {
    index_sha256: [u8; 32],
    bindings: Vec<(String, String)>,
    metadata: Option<Vec<(String, JsonValue)>>,
    members: Vec<(String, SafetensorsDocument)>,
    usage: SafetensorsUsage,
}

impl SafetensorsFileSet {
    #[must_use]
    pub const fn index_sha256(&self) -> [u8; 32] {
        self.index_sha256
    }
    #[must_use]
    pub fn bindings(&self) -> &[(String, String)] {
        &self.bindings
    }
    #[must_use]
    pub fn metadata(&self) -> Option<&[(String, JsonValue)]> {
        self.metadata.as_deref()
    }
    /// Each member's locator and parsed directory, in the order the caller listed them.
    #[must_use]
    pub fn members(&self) -> &[(String, SafetensorsDocument)] {
        &self.members
    }
    #[must_use]
    pub const fn usage(&self) -> SafetensorsUsage {
        self.usage
    }
}

/// **Parses an index and its member files** under the one association rule of
/// [`read_indexed_set`]: `members` names each member's locator (as the index spells it) and the
/// file that holds it; no other file is discovered or opened. A sharded release of many gigabytes
/// is read this way, each member streamed once through its reader.
pub fn read_indexed_files(
    index_locator: &str,
    index_bytes: &[u8],
    members: &[(&str, &Path)],
    limits: SafetensorsCollectionLimits,
) -> Result<SafetensorsFileSet, SafetensorsError> {
    let mut lengths = Vec::with_capacity(members.len());
    for &(name, path) in members {
        let length = std::fs::metadata(path).map_err(SafetensorsError::Io)?.len();
        lengths.push((name, length));
    }
    let collection = read_collection(
        index_locator,
        index_bytes,
        &lengths,
        limits,
        |at, budget| {
            let (&(_, path), &(_, length)) = members
                .get(at)
                .zip(lengths.get(at))
                .ok_or(SafetensorsError::ArithmeticOverflow)?;
            let file = File::open(path).map_err(SafetensorsError::Io)?;
            SafetensorsDocument::read(BufReader::new(file), length, budget)
        },
    )?;
    let members = members
        .iter()
        .zip(collection.documents)
        .map(|(&(locator, _), document)| (locator.to_owned(), document))
        .collect();
    Ok(SafetensorsFileSet {
        index_sha256: collection.index_sha256,
        bindings: collection.bindings,
        metadata: collection.metadata,
        members,
        usage: collection.usage,
    })
}

/// The JSON bounds implied by the safetensors bounds.
///
/// Stated once, here, so the two sets of limits cannot drift: a header that is allowed
/// `limits.tensors` entries has to be allowed the values those entries are made of.
fn json_limits(limits: SafetensorsLimits) -> Result<JsonLimits, SafetensorsError> {
    // Per tensor entry: the entry object, its three members, the two arrays' elements. Eight plus
    // the dimension count is that with slack, and the whole sum is checked rather than assumed.
    let per_tensor = u64::from(limits.tensor_dimensions)
        .checked_add(8)
        .ok_or(SafetensorsError::ArithmeticOverflow)?;
    let values = limits
        .tensors
        .checked_mul(per_tensor)
        .and_then(|total| total.checked_add(limits.metadata_entries.checked_mul(2)?))
        .and_then(|total| total.checked_add(8))
        .ok_or(SafetensorsError::ArithmeticOverflow)?;
    Ok(JsonLimits {
        depth: HEADER_JSON_DEPTH,
        string_bytes: limits.name_bytes,
        values,
        number_bytes: limits.number_bytes,
    })
}

fn read_metadata(
    members: &[(String, JsonValue)],
    limits: SafetensorsLimits,
    budget: &mut SafetensorsBudget,
) -> Result<Vec<(String, String)>, SafetensorsError> {
    let Some(value) = json::member(members, METADATA_KEY) else {
        return Ok(Vec::new());
    };
    // **`null` is no metadata** (ADR-0012 amendment of 2026-10-06): MLX writes it for a file
    // saved without any, and both MLX's and Hugging Face's readers take it so. Only `null`: any
    // other value that is not an object is still refused below.
    if matches!(value, JsonValue::Null) {
        return Ok(Vec::new());
    }
    let entries = value.as_object().ok_or(SafetensorsError::InvalidHeader(
        "__metadata__ is not an object",
    ))?;
    enforce_limit(
        "metadata entries",
        entries.len() as u64,
        limits.metadata_entries,
    )?;
    SafetensorsBudget::charge(
        &mut budget.usage.metadata_entries,
        entries.len() as u64,
        budget.limits.metadata_entries,
        "metadata_entries",
    )?;
    let mut metadata = Vec::with_capacity(entries.len());
    for (key, entry) in entries {
        let text = entry.as_text().ok_or(SafetensorsError::InvalidHeader(
            "__metadata__ values must be strings",
        ))?;
        metadata.push((key.clone(), text.to_owned()));
    }
    Ok(metadata)
}

fn read_tensors(
    members: &[(String, JsonValue)],
    limits: SafetensorsLimits,
    budget: &mut SafetensorsBudget,
) -> Result<Vec<SafetensorsTensor>, SafetensorsError> {
    let declared = members
        .iter()
        .filter(|(name, _)| name != METADATA_KEY)
        .count() as u64;
    enforce_limit("tensors", declared, limits.tensors)?;
    SafetensorsBudget::charge(
        &mut budget.usage.tensors,
        declared,
        budget.limits.tensors,
        "tensors",
    )?;

    let mut tensors = Vec::new();
    for (name, value) in members {
        if name == METADATA_KEY {
            continue;
        }
        tensors.push(read_tensor(name, value, limits, budget)?);
    }
    Ok(tensors)
}

fn read_tensor(
    name: &str,
    value: &JsonValue,
    limits: SafetensorsLimits,
    budget: &mut SafetensorsBudget,
) -> Result<SafetensorsTensor, SafetensorsError> {
    let refuse = |reason: &'static str| SafetensorsError::InvalidTensor {
        name: name.to_owned(),
        reason,
    };
    let entry = value
        .as_object()
        .ok_or_else(|| refuse("tensor entry is not an object"))?;
    for (member_name, _) in entry {
        if !matches!(member_name.as_str(), "dtype" | "shape" | "data_offsets") {
            return Err(refuse("unknown member in tensor entry"));
        }
    }

    let dtype_text = json::member(entry, "dtype")
        .ok_or_else(|| refuse("tensor entry has no dtype"))?
        .as_text()
        .ok_or_else(|| refuse("dtype is not a string"))?;
    let dtype = SafetensorsDtype::parse(dtype_text)?;

    let shape_elements = json::member(entry, "shape")
        .ok_or_else(|| refuse("tensor entry has no shape"))?
        .as_array()
        .ok_or_else(|| refuse("shape is not an array"))?;
    if shape_elements.len() as u64 > u64::from(limits.tensor_dimensions) {
        return Err(refuse("more dimensions than the limit"));
    }
    SafetensorsBudget::charge(
        &mut budget.usage.shape_axes,
        shape_elements.len() as u64,
        budget.limits.shape_axes,
        "shape_axes",
    )?;
    let mut shape = Vec::with_capacity(shape_elements.len());
    let mut elements: u64 = 1;
    for extent_value in shape_elements {
        let extent = extent_value
            .as_unsigned()
            .map_err(json_error)?
            .ok_or_else(|| refuse("shape extent is not an unsigned integer"))?;
        elements = elements
            .checked_mul(extent)
            .ok_or(SafetensorsError::ArithmeticOverflow)?;
        shape.push(extent);
    }
    let storage_bits = elements
        .checked_mul(u64::from(dtype.bit_width()))
        .ok_or(SafetensorsError::ArithmeticOverflow)?;
    if storage_bits % 8 != 0 {
        return Err(refuse("element bits are not byte-aligned"));
    }
    let byte_len = storage_bits / 8;

    let offsets = json::member(entry, "data_offsets")
        .ok_or_else(|| refuse("tensor entry has no data_offsets"))?
        .as_array()
        .ok_or_else(|| refuse("data_offsets is not an array"))?;
    if offsets.len() != 2 {
        return Err(refuse("data_offsets is not a pair"));
    }
    let begin = offsets[0]
        .as_unsigned()
        .map_err(json_error)?
        .ok_or_else(|| refuse("data_offsets start is not an unsigned integer"))?;
    let end = offsets[1]
        .as_unsigned()
        .map_err(json_error)?
        .ok_or_else(|| refuse("data_offsets end is not an unsigned integer"))?;
    if end < begin {
        return Err(refuse("data_offsets end precedes its start"));
    }
    // Subtraction is safe because `end < begin` was just refused; the declared span is compared
    // against the span shape and dtype imply, and a disagreement is the file lying about itself.
    if end - begin != byte_len {
        return Err(refuse("declared byte span disagrees with shape and dtype"));
    }

    Ok(SafetensorsTensor {
        name: name.to_owned(),
        dtype,
        shape,
        relative_offset: begin,
        byte_len,
    })
}

/// Every declared extent lies inside the data section, and no two of them overlap.
fn validate_extents(
    tensors: &[SafetensorsTensor],
    data_offset: u64,
    file_len: u64,
) -> Result<bool, SafetensorsError> {
    let mut ranges = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        let start = data_offset
            .checked_add(tensor.relative_offset)
            .ok_or(SafetensorsError::ArithmeticOverflow)?;
        let end = start
            .checked_add(tensor.byte_len)
            .ok_or(SafetensorsError::ArithmeticOverflow)?;
        if end > file_len {
            return Err(SafetensorsError::TensorOutOfFile(tensor.name.clone()));
        }
        ranges.push((start, end, tensor.name.as_str()));
    }
    ranges.sort_unstable_by_key(|range| (range.0, range.1));
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(SafetensorsError::OverlappingTensors {
                first: pair[0].2.to_owned(),
                second: pair[1].2.to_owned(),
            });
        }
    }
    let mut covered = data_offset;
    let mut contiguous = true;
    for (start, end, _) in ranges {
        contiguous &= start == covered;
        covered = end;
    }
    Ok(contiguous && covered == file_len)
}

fn enforce_limit(name: &'static str, value: u64, limit: u64) -> Result<(), SafetensorsError> {
    if value > limit {
        return Err(SafetensorsError::LimitExceeded { name, value, limit });
    }
    Ok(())
}

/// Reads the stream once, hashing what it reads and counting how far it got.
///
/// Deliberately narrower than GGUF's reader in this crate: safetensors needs two sized reads and a
/// drain, not a little-endian scalar decoder, and a reader with methods nothing calls is a reader
/// whose refusals nothing tests.
struct HashingReader<R> {
    inner: R,
    hasher: Sha256,
    position: u64,
}

impl<R: Read> HashingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            position: 0,
        }
    }

    fn read_exact_hashed(&mut self, buffer: &mut [u8]) -> Result<(), SafetensorsError> {
        self.inner.read_exact(buffer).map_err(|error| {
            if error.kind() == io::ErrorKind::UnexpectedEof {
                SafetensorsError::Truncated
            } else {
                SafetensorsError::Io(error)
            }
        })?;
        self.hasher.update(&*buffer);
        self.position = self
            .position
            .checked_add(buffer.len() as u64)
            .ok_or(SafetensorsError::ArithmeticOverflow)?;
        Ok(())
    }

    fn consume_to_end(&mut self) -> Result<(), SafetensorsError> {
        let mut buffer = [0u8; 1024 * 1024];
        loop {
            let read = self.inner.read(&mut buffer).map_err(SafetensorsError::Io)?;
            if read == 0 {
                return Ok(());
            }
            self.hasher.update(&buffer[..read]);
            self.position = self
                .position
                .checked_add(read as u64)
                .ok_or(SafetensorsError::ArithmeticOverflow)?;
        }
    }

    fn finalize(self) -> [u8; 32] {
        self.hasher.finalize().into()
    }
}

/// Why a safetensors container was refused.
#[derive(Debug)]
pub enum SafetensorsError {
    Io(io::Error),
    /// The stream ended before a declared field did.
    Truncated,
    /// A length or offset sum that would wrap.
    ArithmeticOverflow,
    LimitExceeded {
        name: &'static str,
        value: u64,
        limit: u64,
    },
    /// The header is not a JSON object this reader's grammar admits.
    Header(JsonError),
    /// The declared header does not fit inside the file.
    HeaderOutOfFile {
        header_len: u64,
        file_len: u64,
    },
    /// The header parses but does not mean anything a safetensors header means.
    InvalidHeader(&'static str),
    /// Actual named file facts disagree with the explicit collection.
    InvalidAssociation(&'static str),
    /// A dtype outside the specification's set. Never defaulted, never skipped.
    UnsupportedDtype(String),
    InvalidTensor {
        name: String,
        reason: &'static str,
    },
    /// A tensor whose extent passes the end of the file.
    TensorOutOfFile(String),
    /// Two tensors claiming the same bytes.
    OverlappingTensors {
        first: String,
        second: String,
    },
    /// The stream is not as long as the caller said it was.
    LengthMismatch {
        declared: u64,
        observed: u64,
    },
}

impl fmt::Display for SafetensorsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for SafetensorsError {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Builds a container out of a literal header and a data section of `data_len` zero bytes.
    fn container(header: &str, data_len: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(8 + header.len() + data_len, 0);
        bytes
    }

    fn read(bytes: Vec<u8>) -> Result<SafetensorsDocument, SafetensorsError> {
        let len = bytes.len() as u64;
        crate::SafetensorsBudget::single_file(SafetensorsLimits::default())
            .and_then(|mut budget| SafetensorsDocument::read(Cursor::new(bytes), len, &mut budget))
    }

    const VALID_HEADER: &str = r#"{"__metadata__":{"format":"pt"},"a.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},"b.weight":{"dtype":"F32","shape":[4],"data_offsets":[12,28]}}"#;

    #[test]
    fn a_bounded_container_parses_without_materializing_tensor_data() {
        let bytes = container(VALID_HEADER, 28);
        let expected_digest: [u8; 32] = Sha256::digest(&bytes).into();
        let document = read(bytes).expect("valid container");

        assert_eq!(document.header_len(), VALID_HEADER.len() as u64);
        assert_eq!(document.data_offset(), 8 + VALID_HEADER.len() as u64);
        assert_eq!(document.metadata("format"), Some("pt"));
        assert_eq!(document.sha256(), expected_digest);
        assert_eq!(document.tensors().len(), 2);

        let first = document.tensor("a.weight").expect("a.weight");
        assert_eq!(first.dtype, SafetensorsDtype::Bf16);
        assert_eq!(first.shape, vec![2, 3]);
        assert_eq!(first.relative_offset, 0);
        assert_eq!(first.byte_len, 12);

        let second = document.tensor("b.weight").expect("b.weight");
        assert_eq!(second.dtype, SafetensorsDtype::F32);
        assert_eq!(second.byte_len, 16);
    }

    #[test]
    fn an_offset_past_the_end_of_the_file_is_refused() {
        // The declared span is consistent with shape and dtype; it simply is not in the file.
        let header = r#"{"a.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[64,76]}}"#;
        assert!(matches!(
            read(container(header, 12)),
            Err(SafetensorsError::TensorOutOfFile(name)) if name == "a.weight"
        ));
    }

    #[test]
    fn overlapping_extents_are_refused() {
        let header = r#"{"a.weight":{"dtype":"U8","shape":[16],"data_offsets":[0,16]},"b.weight":{"dtype":"U8","shape":[16],"data_offsets":[8,24]}}"#;
        assert!(matches!(
            read(container(header, 24)),
            Err(SafetensorsError::OverlappingTensors { first, second })
                if first == "a.weight" && second == "b.weight"
        ));
    }

    #[test]
    fn a_byte_span_that_disagrees_with_shape_and_dtype_is_refused() {
        // 2 x 3 BF16 is twelve bytes; the header claims sixteen.
        let header = r#"{"a.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,16]}}"#;
        assert!(matches!(
            read(container(header, 16)),
            Err(SafetensorsError::InvalidTensor { name, reason })
                if name == "a.weight" && reason == "declared byte span disagrees with shape and dtype"
        ));
        let backwards = r#"{"a.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[16,4]}}"#;
        assert!(matches!(
            read(container(backwards, 16)),
            Err(SafetensorsError::InvalidTensor { reason, .. })
                if reason == "data_offsets end precedes its start"
        ));
    }

    #[test]
    fn an_unknown_dtype_is_an_error_and_not_a_skipped_tensor() {
        let header = r#"{"a.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"b.weight":{"dtype":"Q4_K","shape":[256],"data_offsets":[4,148]}}"#;
        match read(container(header, 148)) {
            Err(SafetensorsError::UnsupportedDtype(name)) => assert_eq!(name, "Q4_K"),
            other => panic!("expected an unsupported dtype refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_header_longer_than_the_file_is_refused() {
        let mut bytes = container(VALID_HEADER, 28);
        // Claim a header two bytes longer than every byte the file has.
        let inflated = bytes.len() as u64 + 2;
        bytes[..8].copy_from_slice(&inflated.to_le_bytes());
        assert!(matches!(
            read(bytes),
            Err(SafetensorsError::HeaderOutOfFile { .. })
        ));
    }

    #[test]
    fn a_header_length_field_that_overflows_is_refused() {
        let mut bytes = container(VALID_HEADER, 28);
        bytes[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        // Under the default bound the astronomically large length is refused as a limit.
        assert!(matches!(
            read(bytes.clone()),
            Err(SafetensorsError::LimitExceeded {
                name: "header bytes",
                ..
            })
        ));
        // With the bound lifted, the eight-byte prefix plus the length is what wraps, and the
        // checked addition refuses instead of producing a data offset of seven.
        let len = bytes.len() as u64;
        let limits = SafetensorsLimits {
            header_bytes: u64::MAX,
            ..SafetensorsLimits::default()
        };
        assert!(matches!(
            crate::SafetensorsBudget::single_file(limits).and_then(|mut budget| {
                SafetensorsDocument::read(Cursor::new(bytes), len, &mut budget)
            }),
            Err(SafetensorsError::ArithmeticOverflow)
        ));
    }

    #[test]
    fn a_shape_product_that_overflows_is_refused() {
        let header = format!(
            r#"{{"a.weight":{{"dtype":"F64","shape":[{},4],"data_offsets":[0,8]}}}}"#,
            u64::MAX
        );
        assert!(matches!(
            read(container(&header, 8)),
            Err(SafetensorsError::ArithmeticOverflow)
        ));
    }

    #[test]
    fn scalar_and_empty_shapes_are_preserved_and_depth_is_bounded() {
        let zero = r#"{"a.weight":{"dtype":"U8","shape":[0],"data_offsets":[0,0]}}"#;
        let document = read(container(zero, 0)).expect("empty source tensor");
        let tensor = document.tensor("a.weight").expect("declared tensor");
        assert_eq!(tensor.shape, [0]);
        assert_eq!(tensor.byte_len, 0);
        let rank_zero = r#"{"a.weight":{"dtype":"U8","shape":[],"data_offsets":[0,1]}}"#;
        let document = read(container(rank_zero, 1)).expect("scalar source tensor");
        let tensor = document.tensor("a.weight").expect("declared tensor");
        assert!(tensor.shape.is_empty());
        assert_eq!(tensor.byte_len, 1);
        let too_deep =
            r#"{"a.weight":{"dtype":"U8","shape":[1,1,1,1,1,1,1,1,1],"data_offsets":[0,1]}}"#;
        assert!(matches!(
            read(container(too_deep, 1)),
            Err(SafetensorsError::InvalidTensor { reason, .. })
                if reason == "more dimensions than the limit"
        ));
    }

    #[test]
    fn a_malformed_tensor_entry_is_refused_rather_than_partially_read() {
        let unknown_member =
            r#"{"a.weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"extra":1}}"#;
        assert!(matches!(
            read(container(unknown_member, 1)),
            Err(SafetensorsError::InvalidTensor { reason, .. })
                if reason == "unknown member in tensor entry"
        ));
        let missing_shape = r#"{"a.weight":{"dtype":"U8","data_offsets":[0,1]}}"#;
        assert!(matches!(
            read(container(missing_shape, 1)),
            Err(SafetensorsError::InvalidTensor { reason, .. })
                if reason == "tensor entry has no shape"
        ));
        let not_an_object = r#"{"a.weight":[1,2]}"#;
        assert!(matches!(
            read(container(not_an_object, 1)),
            Err(SafetensorsError::InvalidTensor { reason, .. })
                if reason == "tensor entry is not an object"
        ));
        let triple = r#"{"a.weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1,2]}}"#;
        assert!(matches!(
            read(container(triple, 1)),
            Err(SafetensorsError::InvalidTensor { reason, .. })
                if reason == "data_offsets is not a pair"
        ));
    }

    #[test]
    fn a_duplicate_tensor_name_is_refused_by_the_header_grammar() {
        let header = r#"{"a.weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a.weight":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#;
        assert!(matches!(
            read(container(header, 2)),
            Err(SafetensorsError::Header(JsonError::DuplicateKey(name))) if name == "a.weight"
        ));
    }

    /// **`"__metadata__": null` is no metadata** (ADR-0012 amendment of 2026-10-06): the same
    /// document as a header without the key, and nothing but `null` is excused — `true`, a number
    /// and an array are still refused, and a real object is read as before.
    ///
    /// Mutation caught: accepting any non-object (the second half), or reading `null` as an empty
    /// object that then fails another rule.
    #[test]
    fn null_metadata_is_no_metadata_and_nothing_else_is_excused() {
        let tensor = r#""a.weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}"#;
        let null = read(container(
            &format!(r#"{{"__metadata__":null,{tensor}}}"#),
            1,
        ))
        .expect("null metadata is read");
        let absent = read(container(&format!("{{{tensor}}}"), 1)).expect("no metadata is read");
        assert_eq!(null.metadata_entries(), absent.metadata_entries());
        assert!(null.metadata_entries().is_empty());
        for value in ["true", "0", "[]"] {
            assert!(
                matches!(
                    read(container(
                        &format!(r#"{{"__metadata__":{value},{tensor}}}"#),
                        1
                    )),
                    Err(SafetensorsError::InvalidHeader(
                        "__metadata__ is not an object"
                    ))
                ),
                "{value} was accepted"
            );
        }
        let real = read(container(
            &format!(r#"{{"__metadata__":{{"format":"mlx"}},{tensor}}}"#),
            1,
        ))
        .expect("a real object is read");
        assert_eq!(
            real.metadata_entries(),
            &[("format".to_owned(), "mlx".to_owned())]
        );
    }

    #[test]
    fn a_metadata_section_that_is_not_a_string_map_is_refused() {
        let nested = r#"{"__metadata__":{"format":["pt"]},"a.weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        assert!(matches!(
            read(container(nested, 1)),
            Err(SafetensorsError::InvalidHeader(
                "__metadata__ values must be strings"
            ))
        ));
        let scalar =
            r#"{"__metadata__":"pt","a.weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        assert!(matches!(
            read(container(scalar, 1)),
            Err(SafetensorsError::InvalidHeader(
                "__metadata__ is not an object"
            ))
        ));
    }

    #[test]
    fn a_stream_shorter_than_the_declared_file_is_refused() {
        let bytes = container(VALID_HEADER, 28);
        let declared = bytes.len() as u64 + 10;
        match crate::SafetensorsBudget::single_file(SafetensorsLimits::default()).and_then(
            |mut budget| {
                SafetensorsDocument::read(Cursor::new(bytes.clone()), declared, &mut budget)
            },
        ) {
            Err(SafetensorsError::LengthMismatch {
                declared: d,
                observed,
            }) => {
                assert_eq!(d, declared);
                assert_eq!(observed, bytes.len() as u64);
            }
            other => panic!("expected a length mismatch, got {other:?}"),
        }
    }

    #[test]
    fn a_file_too_short_to_hold_the_length_prefix_is_refused() {
        let bytes = vec![0u8; 4];
        assert!(matches!(read(bytes), Err(SafetensorsError::Truncated)));
    }

    #[test]
    fn a_shard_index_is_not_a_container_and_stays_refused() {
        // The first eight bytes of a `model.safetensors.index.json` are `{\n  "met`, which read as
        // a little-endian header length of about 7.6e18. Sharded input keeps refusing; this card
        // did not teach the reader to follow an index.
        let index = b"{\n  \"metadata\": {\"total_size\": 20559282592},\n  \"weight_map\": {}\n}\n";
        let len = index.len() as u64;
        match crate::SafetensorsBudget::single_file(SafetensorsLimits::default()).and_then(
            |mut budget| SafetensorsDocument::read(Cursor::new(index.to_vec()), len, &mut budget),
        ) {
            Err(SafetensorsError::LimitExceeded { name, value, .. }) => {
                assert_eq!(name, "header bytes");
                assert_eq!(value, u64::from_le_bytes(*b"{\n  \"met"));
            }
            other => panic!("expected a header-bytes limit refusal, got {other:?}"),
        }
    }

    /// A header spelling `count` one-byte tensors, each with its own non-overlapping extent.
    ///
    /// Deliberately the cheapest entry the grammar admits — rank one, `U8`, a single byte — so the
    /// entry count is what the resulting container is testing and not the header size or the shape
    /// bound.
    fn minimal_tensor_header(count: u64) -> String {
        let mut header = String::from("{");
        for index in 0..count {
            if index != 0 {
                header.push(',');
            }
            header.push_str(&format!(
                r#""t{index}":{{"dtype":"U8","shape":[1],"data_offsets":[{index},{}]}}"#,
                index + 1
            ));
        }
        header.push('}');
        header
    }

    #[test]
    fn the_tensor_count_bound_is_crossed_and_refuses_before_the_value_budget() {
        let limits = SafetensorsLimits::default();
        assert_eq!(limits.tensors, 16_384);

        // One inside the bound reads, so the refusal below is the bound and not the header size,
        // the string bound or the shape bound.
        let inside = container(
            &minimal_tensor_header(limits.tensors),
            limits.tensors as usize,
        );
        let document = read(inside).expect("a header at the bound is a header this reader admits");
        assert_eq!(document.tensors().len(), limits.tensors as usize);

        // One past it is refused, and refused *by this bound*. That distinction is the finding:
        // 16 385 entries cost 16_385 * 7 = 114_695 values against a budget of 264_200, so the JSON
        // value budget does not fire here and cannot be what produces the refusal.
        let crossed = limits.tensors + 1;
        let bytes = container(&minimal_tensor_header(crossed), crossed as usize);
        match read(bytes.clone()) {
            Err(SafetensorsError::LimitExceeded { name, value, limit }) => {
                assert_eq!(name, "tensors");
                assert_eq!(value, crossed);
                assert_eq!(limit, limits.tensors);
            }
            other => panic!("expected a tensors limit refusal, got {other:?}"),
        }

        // The same bytes with the bound raised are accepted, which is what makes the line above a
        // measurement of the bound rather than of anything else in the header.
        let raised = SafetensorsLimits {
            tensors: 100_000,
            ..limits
        };
        let len = bytes.len() as u64;
        let document = crate::SafetensorsBudget::single_file(raised)
            .and_then(|mut budget| SafetensorsDocument::read(Cursor::new(bytes), len, &mut budget))
            .expect("the only thing refusing these bytes was the tensor count bound");
        assert_eq!(document.tensors().len(), crossed as usize);
    }

    #[test]
    fn the_metadata_entry_bound_is_crossed_and_refused() {
        let limits = SafetensorsLimits::default();
        assert_eq!(limits.metadata_entries, 1_024);

        let header = |count: u64| {
            let entries: Vec<String> = (0..count)
                .map(|index| format!(r#""m{index}":"v""#))
                .collect();
            format!(
                r#"{{"__metadata__":{{{}}},"a.weight":{{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}}}"#,
                entries.join(",")
            )
        };

        let inside = read(container(&header(limits.metadata_entries), 1))
            .expect("a metadata map at the bound is admitted");
        assert_eq!(
            inside.metadata_entries().len(),
            limits.metadata_entries as usize
        );

        let crossed = limits.metadata_entries + 1;
        match read(container(&header(crossed), 1)) {
            Err(SafetensorsError::LimitExceeded { name, value, limit }) => {
                assert_eq!(name, "metadata entries");
                assert_eq!(value, crossed);
                assert_eq!(limit, limits.metadata_entries);
            }
            other => panic!("expected a metadata entries limit refusal, got {other:?}"),
        }
    }

    #[test]
    fn the_name_bytes_bound_is_crossed_through_the_json_string_limit() {
        // `name_bytes` is not enforced by `enforce_limit`; `json_limits` hands it to the parser as
        // `JsonLimits::string_bytes`. This crosses it through a tensor name, which is the binding
        // the reader actually relies on.
        let limits = SafetensorsLimits::default();
        assert_eq!(limits.name_bytes, 4_096);

        let header = |name_len: usize| {
            let name = "a".repeat(name_len);
            format!(r#"{{"{name}":{{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}}}"#)
        };

        let inside = read(container(&header(limits.name_bytes as usize), 1))
            .expect("a name at the bound is admitted");
        assert_eq!(
            inside.tensors()[0].name.len(),
            limits.name_bytes as usize,
            "the bound is on bytes, and the name that fits is exactly that long"
        );

        assert!(matches!(
            read(container(&header(limits.name_bytes as usize + 1), 1)),
            Err(SafetensorsError::Header(JsonError::StringTooLong { limit })) if limit == limits.name_bytes
        ));
    }

    #[test]
    fn an_empty_tensor_name_is_preserved() {
        let header = r#"{"":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let document = read(container(header, 1)).expect("legal empty source name");
        let tensor = document.tensor("").expect("original source name");
        assert_eq!(tensor.name, "");
        assert_eq!(tensor.shape, [1]);
        assert_eq!(tensor.byte_len, 1);
    }

    #[test]
    fn tensorless_documents_require_empty_payload() {
        for header in ["{}", r#"{"__metadata__":{"format":"pt"}}"#] {
            let document = read(container(header, 0)).expect("legal tensorless source");
            assert!(document.tensors().is_empty());
            assert!(matches!(
                read(container(header, 4_096)),
                Err(SafetensorsError::InvalidHeader(
                    "tensor extents do not cover data"
                ))
            ));
        }
    }

    #[test]
    fn zero_dimensions_preserve_checked_product_order() {
        for shape in ["[0,18446744073709551615]", "[18446744073709551615,0,2]"] {
            let header =
                format!(r#"{{"x":{{"dtype":"U8","shape":{shape},"data_offsets":[0,0]}}}}"#);
            let document = read(container(&header, 0)).expect("zero encountered before overflow");
            assert_eq!(document.tensor("x").expect("source tensor").byte_len, 0);
        }
        let header =
            r#"{"x":{"dtype":"U8","shape":[18446744073709551615,2,0],"data_offsets":[0,0]}}"#;
        assert!(matches!(
            read(container(header, 0)),
            Err(SafetensorsError::ArithmeticOverflow)
        ));
    }

    #[test]
    fn every_dtype_width_matches_the_specification() {
        let widths = [
            (SafetensorsDtype::Bool, 1),
            (SafetensorsDtype::U8, 1),
            (SafetensorsDtype::I8, 1),
            (SafetensorsDtype::F8E5M2, 1),
            (SafetensorsDtype::F8E4M3, 1),
            (SafetensorsDtype::U16, 2),
            (SafetensorsDtype::I16, 2),
            (SafetensorsDtype::F16, 2),
            (SafetensorsDtype::Bf16, 2),
            (SafetensorsDtype::U32, 4),
            (SafetensorsDtype::I32, 4),
            (SafetensorsDtype::F32, 4),
            (SafetensorsDtype::U64, 8),
            (SafetensorsDtype::I64, 8),
            (SafetensorsDtype::F64, 8),
        ];
        for (dtype, width) in widths {
            assert_eq!(dtype.bit_width(), width * 8, "{}", dtype.name());
            assert_eq!(
                SafetensorsDtype::parse(dtype.name()).expect("round trip"),
                dtype
            );
        }
    }
    #[test]
    fn current_dtypes_preserve_independent_literal_geometry_and_artifact_bytes() {
        let cases = [
            (
                include_bytes!("../tests/fixtures/safetensors-source/f4.safetensors").as_slice(),
                SafetensorsDtype::F4,
                4,
                2u64,
                64u64,
                [
                    0xb0u8, 0x1e, 0x5e, 0xac, 0x05, 0x3f, 0xee, 0x72, 0x27, 0xbf, 0xc0, 0x3c, 0x79,
                    0xcd, 0xb6, 0xbc, 0x91, 0x61, 0x24, 0x6c, 0xae, 0x06, 0xb2, 0x0c, 0x64, 0x2a,
                    0x3e, 0xb8, 0x76, 0x3b, 0x54, 0xac,
                ],
            ),
            (
                include_bytes!("../tests/fixtures/safetensors-source/f6-e2m3.safetensors")
                    .as_slice(),
                SafetensorsDtype::F6E2M3,
                6,
                4u64,
                72u64,
                [
                    0x32u8, 0x97, 0xcf, 0x40, 0x79, 0x99, 0x32, 0x7c, 0x7f, 0xf0, 0x40, 0x5e, 0x1f,
                    0x11, 0x88, 0x71, 0x02, 0x0d, 0xcb, 0xd3, 0x3d, 0xa3, 0xbb, 0xeb, 0x62, 0x8c,
                    0x04, 0x7e, 0x9c, 0x92, 0x76, 0x08,
                ],
            ),
            (
                include_bytes!("../tests/fixtures/safetensors-source/f6-e3m2.safetensors")
                    .as_slice(),
                SafetensorsDtype::F6E3M2,
                6,
                4u64,
                72u64,
                [
                    0x19u8, 0x46, 0x5e, 0x7e, 0x2f, 0x5f, 0xae, 0x96, 0x98, 0x79, 0xa8, 0x13, 0x8f,
                    0xde, 0xdb, 0x1d, 0x42, 0xa3, 0xbc, 0xc6, 0x60, 0x7f, 0x8e, 0xb9, 0xd1, 0xee,
                    0xcb, 0xde, 0x5a, 0x79, 0xa0, 0x16,
                ],
            ),
            (
                include_bytes!("../tests/fixtures/safetensors-source/f8-e8m0.safetensors")
                    .as_slice(),
                SafetensorsDtype::F8E8M0,
                8,
                2u64,
                72u64,
                [
                    0x62u8, 0x7d, 0x5c, 0x23, 0x95, 0x75, 0x3b, 0x12, 0x21, 0x1d, 0x84, 0x8e, 0x5f,
                    0xa9, 0x16, 0xf3, 0x3f, 0xbe, 0xbb, 0x1e, 0x37, 0x7e, 0x1d, 0x37, 0xf2, 0x13,
                    0x0c, 0x8d, 0x75, 0x5e, 0x84, 0x52,
                ],
            ),
            (
                include_bytes!("../tests/fixtures/safetensors-source/f8-e4m3fnuz.safetensors")
                    .as_slice(),
                SafetensorsDtype::F8E4M3Fnuz,
                8,
                2u64,
                72u64,
                [
                    0xa0u8, 0xcc, 0x3f, 0x24, 0x3f, 0xf6, 0xf6, 0xcf, 0x0d, 0xa7, 0x6f, 0xe1, 0xcc,
                    0x70, 0x9a, 0x7c, 0x87, 0x16, 0x05, 0x0e, 0x5b, 0xa4, 0x4b, 0xf7, 0xe6, 0xdb,
                    0xca, 0xb1, 0xcd, 0x27, 0x02, 0x16,
                ],
            ),
            (
                include_bytes!("../tests/fixtures/safetensors-source/f8-e5m2fnuz.safetensors")
                    .as_slice(),
                SafetensorsDtype::F8E5M2Fnuz,
                8,
                2u64,
                72u64,
                [
                    0xf3u8, 0x76, 0x53, 0x62, 0xb8, 0xb3, 0xf5, 0x02, 0xb7, 0x3c, 0xa5, 0xe7, 0xfe,
                    0x80, 0x61, 0x24, 0x9b, 0x36, 0xd9, 0xdd, 0xc3, 0x86, 0xbb, 0x4a, 0xec, 0xb5,
                    0x89, 0xdf, 0xdd, 0x80, 0x04, 0x6f,
                ],
            ),
            (
                include_bytes!("../tests/fixtures/safetensors-source/c64.safetensors").as_slice(),
                SafetensorsDtype::C64,
                64,
                1u64,
                64u64,
                [
                    0x62u8, 0xcd, 0x08, 0x3e, 0xdd, 0xcc, 0x85, 0xc5, 0xb5, 0xe9, 0xec, 0x2b, 0x37,
                    0xea, 0x62, 0x3d, 0x4d, 0xa6, 0x7d, 0x97, 0xf3, 0xe8, 0x44, 0x04, 0x2b, 0xa4,
                    0xe2, 0x60, 0xb0, 0xb4, 0x3f, 0xb3,
                ],
            ),
        ];
        for (bytes, dtype, bits, count, offset, hash) in cases {
            let document = crate::SafetensorsBudget::single_file(SafetensorsLimits::default())
                .and_then(|mut budget| {
                    SafetensorsDocument::read(bytes, bytes.len() as u64, &mut budget)
                })
                .expect("literal source framing");
            let tensor = document.tensor("w").expect("actual declared tensor");
            assert_eq!(tensor.dtype, dtype);
            assert_eq!(dtype.bit_width(), bits);
            assert_eq!(tensor.shape, [count]);
            assert_eq!(tensor.relative_offset, 0);
            assert_eq!(tensor.byte_len, count * u64::from(bits) / 8);
            assert_eq!(document.data_offset(), offset);
            assert_eq!(document.sha256(), hash);
        }
    }

    #[test]
    fn subbyte_tensor_extents_require_whole_bytes() {
        for (dtype, shape) in [("F4", "[1]"), ("F6_E2M3", "[1]"), ("F6_E3M2", "[2]")] {
            let header = format!(
                "{{\"w\":{{\"dtype\":\"{dtype}\",\"shape\":{shape},\"data_offsets\":[0,0]}}}}"
            );
            assert!(matches!(
                read(container(&header, 0)),
                Err(SafetensorsError::InvalidTensor { reason, .. })
                    if reason == "element bits are not byte-aligned"
            ));
        }
    }
    #[test]
    fn empty_tensors_sharing_an_offset_do_not_claim_payload_bytes() {
        let header = r#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"z":{"dtype":"F4","shape":[0],"data_offsets":[0,0]}}"#;
        let document = read(container(header, 1)).expect("finite empty and nonempty extents");
        let empty = document.tensor("z").expect("actual empty declaration");
        assert_eq!(empty.byte_len, 0);
        assert_eq!(empty.shape, [0]);
        assert_eq!(document.tensor("x").expect("actual byte").byte_len, 1);
    }

    #[test]
    fn holes_and_unindexed_trailing_bytes_are_not_valid_source_coverage() {
        for (header, payload) in [
            (
                r#"{"w":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
                2,
            ),
            (
                r#"{"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
                2,
            ),
        ] {
            assert!(matches!(
                read(container(header, payload)),
                Err(SafetensorsError::InvalidHeader(
                    "tensor extents do not cover data"
                ))
            ));
        }
    }
    #[test]
    fn source_numbers_never_coerce_tensor_shape_or_offset_geometry() {
        for spelling in ["-0", "-1", "1.0", "1e0", "18446744073709551616"] {
            for field in ["shape", "begin", "end"] {
                let (shape, begin, end) = match field {
                    "shape" => (spelling, "0", "0"),
                    "begin" => ("0", spelling, "0"),
                    _ => ("0", "0", spelling),
                };
                let header = format!(
                    "{{\"x\":{{\"dtype\":\"U8\",\"shape\":[{shape}],\"data_offsets\":[{begin},{end}]}}}}"
                );
                let offset = header.find(spelling).expect("literal numeric location");
                let expected = if spelling == "18446744073709551616" {
                    JsonError::NumberOverflow
                } else {
                    JsonError::NumberNotUnsignedInteger { offset }
                };
                assert!(matches!(
                read(container(&header, 0)).err(),
                Some(SafetensorsError::Header(actual)) if actual == expected
                ));
            }
        }
    }
    #[test]
    fn member_roots_and_metadata_keep_the_original_tensor_field_contract() {
        for header in ["0", "true", "null"] {
            assert!(matches!(
                read(container(header, 0)).err(),
                Some(SafetensorsError::Header(JsonError::NotAnObject))
            ));
        }
        for value in ["0", "true", "null", "[]", "{}"] {
            let header = format!("{{\"__metadata__\":{{\"source\":{value}}}}}");
            assert!(matches!(
                read(container(&header, 0)).err(),
                Some(SafetensorsError::InvalidHeader(
                    "__metadata__ values must be strings"
                ))
            ));
        }
        let document = read(container(r#"{"__metadata__":{"source":"original"}}"#, 0))
            .expect("actual member metadata string");
        assert_eq!(document.metadata("source"), Some("original"));
    }
}
