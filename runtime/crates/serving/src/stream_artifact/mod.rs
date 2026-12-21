// =============================================================================
// File: stream_artifact.rs
// Description: The routed-stream resident metadata (`qwen4-exp`, ADR-0016 amendment of 2026-11-12, ADR-0068) of Qwen3.8-Flash-Next's converted file: the file's shape, stream block and n-gram shard records read from its header and held to the converter's manifest, every tensor as a source, the exact re-lay of the expert units and dense MXFP4 matrices from the file's row-major bytes into the `mxfp4-unit-r16` tile (verified unit by unit by its inverse), the resident leaves and each unit's tree, and the 64-bit keyed page checks of the n-gram table computed at load from its regions' leaf trees.
// Example: let produced = ManifestProducer::produce_stream(&artifact, StreamTableSource::Q4_0, &key, &schema, 16)?;
// =============================================================================

//! **What this is, and what it is not yet.** The load-time half of slice F2d of TF-P02-138: the
//! converter (F2b) wrote one frozen GGUF holding the export's bytes (`quark-unit/1` expert units,
//! ggml `MXFP4` dense matrices, BF16 as stored), a `Q4_0` table file and a JSON manifest. This module
//! reads the frozen file through the workspace's one GGUF reader (which hashes the whole file and
//! every tensor), holds it to the converter's manifest, names its tensors as `qwen4-exp` sources
//! and lets `tenta-execution-artifact` place and encode the metadata. The producer
//! (`ManifestProducer::produce_stream`) then reads every tensor once more, checks it against the
//! reader's digest, **re-lays** the units and dense matrices into the tile the W4A8 product reads
//! and hashes the resident bytes into the manifest's leaves. No backend computes the profile yet:
//! AMD and the CPU refuse it by name until their engines land.
//!
//! **The re-lay is exact and checked, unit by unit.** Each unit's planes (gate, up, down; each the
//! export's codes, element `2j` in the low nibble, then its E8M0 scales) are unpacked to one code
//! a byte and packed by `tenta_w4a8::pack_plane` (the gate rows first, then the up rows, one
//! `2I × H` plane; then the `H × I` down plane); the packed unit is then read back by the tile's own
//! positions into the export's form and compared with the bytes read, so a unit whose re-lay would
//! lose a code, a scale or a padding byte refuses the load. Each resident unit's
//! `tentaforge-model-tensor`/2 tree over its own 1 MiB leaves is kept, so a unit moved later between
//! homes is checked against it (ADR-0068 §12).
//!
//! **The n-gram table is read in place** (owner decision 4): nothing of it enters the arena. For
//! the variant the load serves, every shard's page-aligned region is read once, its 1 MiB leaves
//! hashed and its tree held to the record the converter wrote, and while it is read every 4 KiB page
//! gets its SipHash-2-4 word under a key the process draws ([`PageCheckKey`]): the check a later
//! page read is held to. The key never leaves the process, which is why the words are computed
//! here and not stored in any file.

use crate::osfs::FileExt;
use std::fs::File;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, ModelShape, MoeShape, RecurrenceShape, SchemaId};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ChunkDigest, ROUTED_STREAM_PROFILE_NAME,
    ResidentMetadata, ResidentMetadataContext, ResidentMetadataSource, ResidentProfile,
    STREAM_ARCHITECTURE, STREAM_BF16_ENCODING, STREAM_UNIT_SOURCE, StreamMetadata,
    StreamSourceSpan, StreamTable, StreamTableShard, TABLE_ROWS_BF16, TABLE_ROWS_Q4_0,
    TREE_CHUNK_BYTES, admit_stream_shape, chunk_leaves, resident_profiles,
    stream_resident_metadata, tensor_tree_hash,
};
use tenta_model_formats::{
    GgufByteOrder, GgufDocument, JsonValue, MetadataArray, MetadataValue, QuantizationType,
};
use tenta_w4a8::{ExpertShape, pack_plane, plane_bytes, unpack_plane};

use crate::convert_flash_next::table::{DIRECT_PAGE_BYTES, RowEncoding, ShardRecord, page_check};
use crate::convert_flash_next::{FROZEN_FILE, MANIFEST_FILE, TABLE_Q4_0_FILE};
use crate::error::{ServingRefusal, ServingResult};

/// The subject a routed-stream artifact's refusals name.
const SUBJECT: &str = "routed-stream artifact";
/// The converter's manifest schema this producer reads.
const CONVERTER_SCHEMA: &str = "tentaforge-flash-next-artifact/1";
/// Bytes a read moves at once from the file.
const READ_BYTES: usize = 16 * 1024 * 1024;
/// The 4 KiB page one check word covers (the converter's direct-read page).
const PAGE_BYTES: usize = DIRECT_PAGE_BYTES as usize;
/// Elements under one E8M0 scale.
const MX_BLOCK: usize = tenta_w4a8::BLOCK_LEN;
/// The PLE's three `I64` buffers under the table layer's `layers.L.ple.ple_embedding.`: the table's own constants,
/// held to the stream block here and not sources.
const NGRAM_BUFFERS: [&str; 3] = [
    "layer_multipliers",
    "ngram_heads_offsets",
    "ngram_heads_vocab_sizes",
];

/// Whether `name` is one of the table layer's three `I64` buffers.
fn is_ngram_buffer(name: &str) -> bool {
    name.strip_prefix("layers.")
        .and_then(|rest| rest.split_once(".ple.ple_embedding."))
        .is_some_and(|(layer, buffer)| {
            layer.bytes().all(|byte| byte.is_ascii_digit()) && NGRAM_BUFFERS.contains(&buffer)
        })
}

fn refusal(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject: SUBJECT,
        reason: reason.into(),
    }
}

fn content_hash(domain: &str, digest: [u8; 32]) -> ServingResult<ContentHash> {
    Ok(ContentHash::new(
        SchemaId::new(domain, 1).map_err(|error| refusal(error.to_string()))?,
        digest,
    ))
}

/// The registered `qwen4-exp` profile, version 1.
///
/// # Errors
///
/// When the registry does not hold it.
pub fn stream_profile() -> ServingResult<&'static ResidentProfile> {
    resident_profiles()
        .map_err(|error| refusal(error.to_string()))?
        .iter()
        .find(|profile| profile.name == ROUTED_STREAM_PROFILE_NAME && profile.version == 1)
        .ok_or_else(|| refusal("the qwen4-exp profile is not registered"))
}

// ---- the converter's manifest --------------------------------------------------------------------

/// One output file of the conversion: its name, length and SHA-256.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ArtifactFileEntry {
    pub file: String,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

/// One tensor of the frozen file as the converter's manifest lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FrozenTensorEntry {
    pub name: String,
    /// The storage the converter names (`bf16`, `mxfp4`, `i8`, `i64`).
    pub storage: String,
    pub dimensions: Vec<u64>,
    /// The tensor's first byte relative to the data section.
    pub offset: u64,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

/// **The converter's manifest** (`qwen38-flash-next.manifest.json`, schema
/// `tentaforge-flash-next-artifact/1`): the two files it wrote and every tensor of the frozen file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ConverterManifest {
    pub frozen: ArtifactFileEntry,
    pub table: ArtifactFileEntry,
    pub data_offset: u64,
    pub tensors: Vec<FrozenTensorEntry>,
}

fn member<'a>(object: &'a JsonValue, key: &str) -> ServingResult<&'a JsonValue> {
    object
        .as_object()
        .and_then(|members| members.iter().find(|(name, _)| name == key))
        .map(|(_, value)| value)
        .ok_or_else(|| refusal(format!("the converter's manifest has no `{key}`")))
}

fn text<'a>(object: &'a JsonValue, key: &str) -> ServingResult<&'a str> {
    member(object, key)?
        .as_text()
        .ok_or_else(|| refusal(format!("the converter's `{key}` is not text")))
}

fn number(value: &JsonValue, key: &str) -> ServingResult<u64> {
    value.as_unsigned().ok().flatten().ok_or_else(|| {
        refusal(format!(
            "the converter's `{key}` is not an unsigned integer"
        ))
    })
}

fn digest_of(text: &str) -> ServingResult<[u8; 32]> {
    let mut digest = [0_u8; 32];
    if text.len() != 64 || !text.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(refusal(format!("`{text}` is not a SHA-256")));
    }
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = text
            .get(2 * index..2 * index + 2)
            .and_then(|pair| u8::from_str_radix(pair, 16).ok())
            .ok_or_else(|| refusal(format!("`{text}` is not a SHA-256")))?;
    }
    Ok(digest)
}

impl ConverterManifest {
    /// **Reads the converter's manifest** and holds its header to `qwen4-exp`: the schema, the
    /// profile, kind 14 and schedule class 5, the two output files by name.
    ///
    /// # Errors
    ///
    /// A document that is not that manifest.
    pub(crate) fn read(bytes: &[u8]) -> ServingResult<Self> {
        let document = tenta_model_formats::read_hf_json(bytes)
            .map_err(|error| refusal(format!("the converter's manifest: {error}")))?;
        if text(&document, "schema")? != CONVERTER_SCHEMA
            || text(&document, "profile")? != ROUTED_STREAM_PROFILE_NAME
            || number(member(&document, "profile_kind")?, "profile_kind")? != 14
            || number(member(&document, "schedule_class")?, "schedule_class")? != 5
        {
            return Err(refusal(
                "the converter's manifest is not one of a qwen4-exp artifact",
            ));
        }
        let file = |name: &str| -> ServingResult<ArtifactFileEntry> {
            let entry = member(&document, "outputs")?
                .as_array()
                .unwrap_or_default()
                .iter()
                .find(|entry| text(entry, "file").is_ok_and(|file| file == name))
                .ok_or_else(|| refusal(format!("the converter's manifest names no {name}")))?;
            Ok(ArtifactFileEntry {
                file: name.to_owned(),
                bytes: number(member(entry, "bytes")?, "bytes")?,
                sha256: digest_of(text(entry, "sha256")?)?,
            })
        };
        let mut tensors = Vec::new();
        for entry in member(&document, "frozen_tensors")?
            .as_array()
            .ok_or_else(|| refusal("the converter's `frozen_tensors` is not a list"))?
        {
            let dimensions = member(entry, "dimensions")?
                .as_array()
                .ok_or_else(|| refusal("a converted tensor's dimensions are not a list"))?
                .iter()
                .map(|value| number(value, "dimensions"))
                .collect::<ServingResult<Vec<_>>>()?;
            tensors.push(FrozenTensorEntry {
                name: text(entry, "name")?.to_owned(),
                storage: text(entry, "type")?.to_owned(),
                dimensions,
                offset: number(member(entry, "offset")?, "offset")?,
                bytes: number(member(entry, "bytes")?, "bytes")?,
                sha256: digest_of(text(entry, "sha256")?)?,
            });
        }
        Ok(Self {
            frozen: file(FROZEN_FILE)?,
            table: file(TABLE_Q4_0_FILE)?,
            data_offset: number(
                member(&document, "frozen_data_offset")?,
                "frozen_data_offset",
            )?,
            tensors,
        })
    }

    /// **Holds the read frozen file to this manifest**: the file's length and SHA-256 (the reader
    /// hashed the whole file), its data section, and every tensor in order by name, storage,
    /// dimensions, place and SHA-256 (the reader hashed each from the same stream).
    ///
    /// # Errors
    ///
    /// The first disagreement, named.
    pub(crate) fn hold(&self, document: &GgufDocument) -> ServingResult<()> {
        if document.file_len() != self.frozen.bytes || document.sha256() != self.frozen.sha256 {
            return Err(refusal(
                "the frozen file is not the one the converter's manifest names",
            ));
        }
        if document.data_offset() != self.data_offset
            || document.tensors().len() != self.tensors.len()
        {
            return Err(refusal(
                "the frozen file's tensors are not the converter's manifest's",
            ));
        }
        for (index, (tensor, listed)) in document.tensors().iter().zip(&self.tensors).enumerate() {
            let storage = match tensor.quantization {
                QuantizationType::Bf16 => "bf16",
                QuantizationType::Mxfp4 => "mxfp4",
                QuantizationType::I8 => "i8",
                QuantizationType::I64 => "i64",
                _ => "",
            };
            if tensor.name != listed.name
                || storage != listed.storage
                || tensor.dimensions != listed.dimensions
                || tensor.relative_offset != listed.offset
                || tensor.byte_len != listed.bytes
                || document.tensor_sha256(index) != Some(listed.sha256)
            {
                return Err(refusal(format!(
                    "{} is not the tensor the converter's manifest lists",
                    tensor.name
                )));
            }
        }
        Ok(())
    }
}

// ---- the file's header ---------------------------------------------------------------------------

fn unsigned(document: &GgufDocument, suffix: &str) -> ServingResult<usize> {
    let key = format!("{STREAM_ARCHITECTURE}.{suffix}");
    match document.metadata(&key) {
        Some(MetadataValue::Unsigned(value)) => {
            usize::try_from(*value).map_err(|_| refusal(format!("{key} exceeds the target")))
        }
        _ => Err(refusal(format!(
            "{key} is missing or not an unsigned integer"
        ))),
    }
}

fn float_bits(document: &GgufDocument, suffix: &str) -> ServingResult<u32> {
    let key = format!("{STREAM_ARCHITECTURE}.{suffix}");
    document
        .metadata(&key)
        .and_then(MetadataValue::as_f64)
        .map(|value| (value as f32).to_bits())
        .ok_or_else(|| refusal(format!("{key} is missing or not a number")))
}

/// **The shape the converted file declares** under `qwen4exp.*`: its widths, heads, rotary, the
/// recurrence and its layer pattern (`layer_types`: one a sparse attention layer, every fourth),
/// the routed block (`moe.shared_gate` included), the vocabulary from the head's rows, and the
/// stream block read word for word by the format crate's one reader; held to the one shape the
/// profile admits.
///
/// # Errors
///
/// A missing or mistyped key, or a shape that is not Qwen3.8-Flash-Next's.
pub fn stream_shape(document: &GgufDocument) -> ServingResult<ModelShape> {
    match document.metadata("general.architecture") {
        Some(MetadataValue::String(value)) if value == STREAM_ARCHITECTURE => {}
        _ => return Err(refusal("general.architecture is not qwen4exp")),
    }
    let layers = unsigned(document, "block_count")?;
    let head_dim = unsigned(document, "attention.key_length")?;
    if unsigned(document, "attention.value_length")? != head_dim {
        return Err(refusal("the key and value widths differ"));
    }
    // the interval is the file's: one past the first sparse attention layer, and every layer of the pattern holds to it
    let (interval, pattern_matches) =
        match document.array(&format!("{STREAM_ARCHITECTURE}.layer_types")) {
            Some(MetadataArray::Int32(types)) => {
                let interval = types
                    .iter()
                    .position(|kind| *kind == 1)
                    .map_or(0, |at| at + 1);
                let matches = interval > 1
                    && types.len() == layers
                    && types
                        .iter()
                        .enumerate()
                        .all(|(layer, kind)| *kind == i32::from((layer + 1) % interval == 0));
                (interval, matches)
            }
            _ => (0, false),
        };
    if !pattern_matches {
        return Err(refusal(
            "qwen4exp.layer_types is not one sparse attention layer every interval",
        ));
    }
    let stream = tenta_model_formats::read_stream_shape(document, STREAM_ARCHITECTURE)
        .map_err(|error| refusal(format!("the stream block: {error}")))?
        .ok_or_else(|| refusal("the file declares no stream block"))?;
    let shared_gate = match unsigned(document, "moe.shared_gate")? {
        0 => false,
        1 => true,
        _ => return Err(refusal("qwen4exp.moe.shared_gate is past one")),
    };
    let kv_heads = unsigned(document, "attention.head_count_kv")?;
    let vocabulary = document
        .tensors()
        .iter()
        .find(|tensor| tensor.name == "lm_head.weight")
        .and_then(|tensor| tensor.dimensions.get(1).copied())
        .and_then(|rows| usize::try_from(rows).ok())
        .ok_or_else(|| refusal("the file has no head to read a vocabulary from"))?;
    let expert_width = unsigned(document, "expert_feed_forward_length")?;
    // The shared experts a layer holds: the units of its shared-expert tensor.
    let shared_experts = document
        .tensors()
        .iter()
        .find(|tensor| tensor.name == "layers.0.mlp.shared_expert_unit")
        .and_then(|tensor| tensor.dimensions.get(1).copied())
        .and_then(|units| usize::try_from(units).ok())
        .ok_or_else(|| refusal("the file has no shared expert unit"))?;
    let shape = ModelShape {
        kv_layout: None,
        layers,
        hidden: unsigned(document, "embedding_length")?,
        feed_forward: expert_width,
        query_heads: unsigned(document, "attention.head_count")?,
        kv_heads,
        head_dim,
        kv_elements: kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| refusal("a cache row wider than memory"))?,
        rotary_dim: unsigned(document, "rope.dimension_count")?,
        rope_base: f32::from_bits(float_bits(document, "rope.freq_base")?),
        epsilon: f32::from_bits(float_bits(document, "attention.layer_norm_rms_epsilon")?),
        context: unsigned(document, "context_length")?,
        vocabulary,
        recurrence: Some(RecurrenceShape {
            gdp: None,
            state: unsigned(document, "ssm.state_size")?,
            key_heads: unsigned(document, "ssm.group_count")?,
            value_heads: unsigned(document, "ssm.time_step_rank")?,
            conv_kernel: unsigned(document, "ssm.conv_kernel")?,
            full_attention_interval: interval,
        }),
        moe: Some(MoeShape {
            expert_count: unsigned(document, "expert_count")?,
            top_k: unsigned(document, "expert_used_count")?,
            expert_width,
            shared_experts,
            shared_width: unsigned(document, "expert_shared_feed_forward_length")?,
            moe_layers: layers,
            shared_gate,
        }),
        stream: Some(stream),
    };
    admit_stream_shape(&shape).map_err(|error| refusal(error.to_string()))?;
    Ok(shape)
}

/// **The n-gram table's records the file carries** (`qwen4exp.ngram.shards`, the converter's
/// [`ShardRecord`] lines): the 128 BF16 shards then the 128 `Q4_0` shards, as the stream block
/// holds them; the `Q4_0` shards name the table file the converter's manifest names.
///
/// # Errors
///
/// A missing key, a line that is not a record, or a `Q4_0` file that is not the manifest's.
pub(crate) fn stream_shards(
    document: &GgufDocument,
    converter: &ConverterManifest,
) -> ServingResult<Vec<StreamTableShard>> {
    let key = format!("{STREAM_ARCHITECTURE}.ngram.shards");
    let Some(MetadataArray::String(lines)) = document.array(&key) else {
        return Err(refusal(format!("{key} is missing or not a list of text")));
    };
    let mut shards = Vec::with_capacity(lines.len());
    for line in lines {
        let record = std::str::from_utf8(line)
            .ok()
            .and_then(ShardRecord::parse)
            .ok_or_else(|| refusal(format!("{key} holds a line that is not a shard record")))?;
        let encoding = match record.encoding {
            RowEncoding::Bf16 => TABLE_ROWS_BF16,
            RowEncoding::Q4_0 => {
                if record.file != converter.table.file
                    || record.file_sha256 != converter.table.sha256
                {
                    return Err(refusal(
                        "a Q4_0 shard names a table file the converter's manifest does not",
                    ));
                }
                TABLE_ROWS_Q4_0
            }
            other => {
                return Err(refusal(format!(
                    "the file records a {} table, which this version does not read",
                    other.name()
                )));
            }
        };
        shards.push(StreamTableShard {
            encoding,
            shard: record.shard,
            file: record.file,
            file_sha256: record.file_sha256,
            offset: record.offset,
            rows: record.rows,
            stride: record.stride,
            region_offset: record.region_offset,
            region_length: record.region_length,
            region_tree: record.region_tree,
        });
    }
    Ok(shards)
}

/// The source encoding of a tensor of the converted file: BF16 (1), ggml `MXFP4` (180), a unit
/// tensor in its `I8` container (94).
fn source_encoding(name: &str, quantization: QuantizationType) -> Option<u32> {
    match quantization {
        QuantizationType::Bf16 => Some(STREAM_BF16_ENCODING),
        QuantizationType::Mxfp4 => Some(tenta_core_types::encoding_code::MXFP4_SOURCE),
        QuantizationType::I8
            if name.ends_with(".mlp.expert_units") || name.ends_with(".mlp.shared_expert_unit") =>
        {
            Some(STREAM_UNIT_SOURCE)
        }
        _ => None,
    }
}

/// **Every tensor of the file but the table's derivation**, as the profile names them: its span,
/// dimensions (GGUF order), encoding and the reader's SHA-256. A tensor of any other storage is
/// refused by name.
///
/// # Errors
///
/// A tensor of another storage, or a span past the file.
pub fn stream_source_spans(document: &GgufDocument) -> ServingResult<Vec<StreamSourceSpan>> {
    let mut spans = Vec::with_capacity(document.tensors().len());
    for (index, tensor) in document.tensors().iter().enumerate() {
        if is_ngram_buffer(&tensor.name) {
            continue;
        }
        let encoding = source_encoding(&tensor.name, tensor.quantization).ok_or_else(|| {
            refusal(format!(
                "{} is stored as {:?}; qwen4-exp keeps BF16, ggml MXFP4 and expert units",
                tensor.name, tensor.quantization
            ))
        })?;
        let digest = document
            .tensor_sha256(index)
            .ok_or_else(|| refusal(format!("the reader has no digest of {}", tensor.name)))?;
        spans.push(StreamSourceSpan {
            name: tensor.name.clone(),
            offset: document
                .data_offset()
                .checked_add(tensor.relative_offset)
                .ok_or_else(|| refusal(format!("{} lies past the file", tensor.name)))?,
            length: tensor.byte_len,
            dimensions: tensor.dimensions.clone(),
            encoding,
            content_hash: content_hash("tentaforge-model-source", digest)?,
        });
    }
    Ok(spans)
}

/// **The table's buffers are the stream block's**: the file's three `I64` buffers at the table layer (its
/// multipliers, sub-table offsets and sizes) are the ones the stream block's table carries, or the file is refused, as
/// the oracle refuses its source.
///
/// # Errors
///
/// A buffer missing, of another length, or holding other values.
pub fn hold_ngram_buffers(
    document: &GgufDocument,
    file: &File,
    block: &StreamMetadata,
) -> ServingResult<()> {
    let table = &block.table;
    for (buffer, expected) in
        NGRAM_BUFFERS
            .iter()
            .zip([&table.multipliers, &table.offsets, &table.sizes])
    {
        let name = &format!(
            "layers.{}.ple.ple_embedding.{buffer}",
            block.stream.table_layer
        );
        let tensor = document
            .tensors()
            .iter()
            .find(|tensor| tensor.name == *name)
            .filter(|tensor| tensor.quantization == QuantizationType::I64)
            .ok_or_else(|| refusal(format!("the file has no I64 {name}")))?;
        if tensor.byte_len != (expected.len() * 8) as u64 {
            return Err(refusal(format!("{name} is not {} values", expected.len())));
        }
        let mut bytes = vec![0_u8; expected.len() * 8];
        file.read_exact_at(&mut bytes, document.data_offset() + tensor.relative_offset)
            .map_err(|error| refusal(format!("{name}: {error}")))?;
        let values: Vec<u64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| u64::from_le_bytes(*word))
            .collect();
        if values != **expected {
            return Err(refusal(format!("{name} is not the stream block's table")));
        }
    }
    Ok(())
}

/// The model snapshot of a routed-stream file: the file's identity and length, the profile and the
/// whole stream block (its shard records included), under `model-snapshot`/1.
fn snapshot_hash(
    admitted: &AdmittedSourceDescriptor,
    profile: &ResidentProfile,
    block: &StreamMetadata,
) -> ServingResult<ContentHash> {
    let mut hasher = Sha256::new();
    hasher.update(b"tentaforge/stream-model-snapshot/1\0");
    hasher.update(admitted.identity.digest());
    hasher.update(admitted.length.to_le_bytes());
    hasher.update(profile.name.as_bytes());
    hasher.update(profile.version.to_le_bytes());
    hasher.update(profile.body_hash.digest());
    hasher.update(
        block
            .to_bytes()
            .map_err(|error| refusal(error.to_string()))?,
    );
    content_hash("model-snapshot", hasher.finalize().into())
}

/// **A routed-stream file's resident metadata**: the admitted source, the metadata and its encoded
/// section, which has passed the codec's own checks under the `decode-routed-stream` binding.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StreamResident {
    pub admitted: AdmittedSourceDescriptor,
    pub metadata: ResidentMetadata,
    pub metadata_bytes: Vec<u8>,
}

/// **The resident metadata of the read frozen file** under `binding` (the `decode-routed-stream`
/// schema), held to the converter's manifest.
///
/// # Errors
///
/// A document that is not the converted file the manifest names, or not a model the profile admits.
pub(crate) fn stream_resident(
    document: &GgufDocument,
    converter: &ConverterManifest,
    binding: &BindingSchemaExpectation,
) -> ServingResult<StreamResident> {
    if document.byte_order() != GgufByteOrder::Little {
        return Err(refusal("the file is not little-endian"));
    }
    converter.hold(document)?;
    let profile = stream_profile()?;
    let shape = stream_shape(document)?;
    // the converted file is the Flash-Next converter's encoding of the family, whose table it derives from its
    // checkpoint's configuration; the shape is the file's own
    let block = StreamMetadata::of_shape(
        &shape,
        StreamTable::flash_next(),
        stream_shards(document, converter)?,
    )
    .map_err(|error| refusal(error.to_string()))?;
    block
        .admit(&shape)
        .map_err(|error| refusal(error.to_string()))?;
    let spans = stream_source_spans(document)?;
    let admitted = AdmittedSourceDescriptor {
        identity: content_hash("gguf-artifact", document.sha256())?,
        length: document.file_len(),
    };
    let snapshot = snapshot_hash(&admitted, profile, &block)?;
    let metadata =
        stream_resident_metadata(block, shape, snapshot.clone(), &admitted.identity, &spans)
            .map_err(|error| refusal(error.to_string()))?;
    let metadata_bytes = metadata
        .encode(&ResidentMetadataContext {
            profile,
            manifest: None,
            admitted_source: &admitted,
            expected_model_snapshot: &snapshot,
            expected_binding_schema: binding,
        })
        .map_err(|error| refusal(error.to_string()))?;
    Ok(StreamResident {
        admitted,
        metadata,
        metadata_bytes,
    })
}

// ---- the re-lay ----------------------------------------------------------------------------------

/// **One MXFP4 plane in canonical form**: `rows × columns` codes, one a byte (its low four bits),
/// and `rows × columns / 32` E8M0 bytes, both row-major. The form `tenta_w4a8::pack_plane` packs
/// and `tenta_w4a8::unpack_plane` answers.
#[derive(PartialEq, Eq)]
struct CanonicalPlane {
    rows: usize,
    columns: usize,
    codes: Vec<u8>,
    scales: Vec<u8>,
}

impl CanonicalPlane {
    fn new(rows: usize, columns: usize) -> Self {
        Self {
            rows,
            columns,
            codes: vec![0; rows * columns],
            scales: vec![0; rows * columns / MX_BLOCK],
        }
    }

    /// Packs the plane into the tile.
    fn pack(&self, out: &mut [u8]) -> ServingResult<()> {
        pack_plane(&self.codes, &self.scales, self.rows, self.columns, out).map_err(w4a8)
    }

    /// Reads the plane back out of the tile.
    fn unpack(&mut self, bytes: &[u8]) -> ServingResult<()> {
        unpack_plane(
            bytes,
            self.rows,
            self.columns,
            &mut self.codes,
            &mut self.scales,
        )
        .map_err(w4a8)
    }

    /// Unpacks rows stored the export's way (element `2j` the low nibble of byte `j`, then the
    /// E8M0 bytes of the rows) into the plane from row `first`.
    fn read_export(&mut self, codes: &[u8], scales: &[u8], first: usize) -> ServingResult<()> {
        let start = first * self.columns;
        let target = self
            .codes
            .get_mut(start..start + codes.len() * 2)
            .ok_or_else(|| refusal("an export plane past its canonical rows"))?;
        for (pair, byte) in target.as_chunks_mut::<2>().0.iter_mut().zip(codes) {
            *pair = [byte & 15, byte >> 4];
        }
        let scale_start = first * self.columns / MX_BLOCK;
        self.scales
            .get_mut(scale_start..scale_start + scales.len())
            .ok_or_else(|| refusal("an export plane's scales past its canonical rows"))?
            .copy_from_slice(scales);
        Ok(())
    }

    /// Packs rows `first..` of the plane back the export's way into `codes` and `scales`.
    #[cfg(test)]
    fn write_export(&self, first: usize, codes: &mut [u8], scales: &mut [u8]) -> ServingResult<()> {
        let start = first * self.columns;
        let source = self
            .codes
            .get(start..start + codes.len() * 2)
            .ok_or_else(|| refusal("an export plane past its canonical rows"))?;
        for (byte, [low, high]) in codes.iter_mut().zip(source.as_chunks::<2>().0) {
            *byte = low | (high << 4);
        }
        let scale_start = first * self.columns / MX_BLOCK;
        scales.copy_from_slice(
            self.scales
                .get(scale_start..scale_start + scales.len())
                .ok_or_else(|| refusal("an export plane's scales past its canonical rows"))?,
        );
        Ok(())
    }
}

fn w4a8(error: tenta_w4a8::W4a8Error) -> ServingRefusal {
    refusal(error.to_string())
}

/// The byte offsets of a `quark-unit/1` unit's six pieces: gate codes and scales, up codes and
/// scales, down codes and scales, each `(offset, length)`, back to back from byte 0.
fn export_pieces(shape: ExpertShape) -> [(usize, usize); 6] {
    let (hidden, width) = (shape.hidden, shape.intermediate);
    let gate_codes = width * hidden / 2;
    let gate_scales = width * hidden / MX_BLOCK;
    let down_codes = hidden * width / 2;
    let down_scales = hidden * width / MX_BLOCK;
    let mut offset = 0;
    let mut pieces = [(0, 0); 6];
    for (piece, length) in pieces.iter_mut().zip([
        gate_codes,
        gate_scales,
        gate_codes,
        gate_scales,
        down_codes,
        down_scales,
    ]) {
        *piece = (offset, length);
        offset += length;
    }
    pieces
}

fn piece(bytes: &[u8], (offset, length): (usize, usize)) -> ServingResult<&[u8]> {
    bytes
        .get(offset..offset + length)
        .ok_or_else(|| refusal("a unit piece past the unit"))
}

/// Two adjacent pieces of one buffer, the first ending where the second starts.
#[cfg(test)]
fn split_two(
    bytes: &mut [u8],
    first: (usize, usize),
    second: (usize, usize),
) -> ServingResult<(&mut [u8], &mut [u8])> {
    if first.0 + first.1 != second.0 {
        return Err(refusal("unit pieces that do not follow each other"));
    }
    let both = bytes
        .get_mut(first.0..second.0 + second.1)
        .ok_or_else(|| refusal("a unit piece past the unit"))?;
    Ok(both.split_at_mut(first.1))
}

/// **The scratch one re-lay of a unit uses**, allocated once a worker.
pub(crate) struct UnitRelay {
    shape: ExpertShape,
    unit_bytes: usize,
    /// The bytes of the two planes in the tile.
    gate_up_bytes: usize,
    down_bytes: usize,
    gate_up: CanonicalPlane,
    down: CanonicalPlane,
    /// The planes read back out of the tile, compared with the two above.
    gate_up_back: CanonicalPlane,
    down_back: CanonicalPlane,
}

impl UnitRelay {
    /// The scratch of a unit of `shape` whose page-padded size is `unit_bytes`.
    ///
    /// # Errors
    ///
    /// A shape the tile cannot hold, or a unit smaller than its two planes.
    pub(crate) fn new(shape: ExpertShape, unit_bytes: usize) -> ServingResult<Self> {
        let (hidden, width) = (shape.hidden, shape.intermediate);
        let gate_up_bytes = plane_bytes(2 * width, hidden).map_err(w4a8)?;
        let down_bytes = plane_bytes(hidden, width).map_err(w4a8)?;
        let export = export_pieces(shape)
            .last()
            .map_or(0, |(offset, length)| offset + length);
        if unit_bytes < gate_up_bytes + down_bytes || unit_bytes < export {
            return Err(refusal("a unit smaller than its two planes"));
        }
        Ok(Self {
            shape,
            unit_bytes,
            gate_up_bytes,
            down_bytes,
            gate_up: CanonicalPlane::new(2 * width, hidden),
            down: CanonicalPlane::new(hidden, width),
            gate_up_back: CanonicalPlane::new(2 * width, hidden),
            down_back: CanonicalPlane::new(hidden, width),
        })
    }

    /// **Re-lays one unit** from the export's form (`source`, `quark-unit/1`) into the tile
    /// (`resident`, both `unit_bytes` long): the gate and up rows into one `2I × H` plane (the gate
    /// rows first), the down rows into the `H × I` plane, the rest zero. The tile is then read back
    /// by `tenta_w4a8::unpack_plane` and compared with what was packed, and the export's padding
    /// must be zero: the unpacking of the export is a bijection, so the re-lay is answered only when
    /// the resident unit holds exactly the export's bytes.
    ///
    /// # Errors
    ///
    /// Buffers of the wrong length, an E8M0 byte 255 (named by row and block), a nonzero padding
    /// byte, or a unit that does not read back as itself.
    pub(crate) fn relay(&mut self, source: &[u8], resident: &mut [u8]) -> ServingResult<()> {
        if source.len() != self.unit_bytes || resident.len() != self.unit_bytes {
            return Err(refusal("a unit of the wrong length"));
        }
        let width = self.shape.intermediate;
        let [
            gate_codes,
            gate_scales,
            up_codes,
            up_scales,
            down_codes,
            down_scales,
        ] = export_pieces(self.shape);
        let export_end = down_scales.0 + down_scales.1;
        if source
            .get(export_end..)
            .is_some_and(|tail| tail.iter().any(|byte| *byte != 0))
        {
            return Err(refusal("a unit's padding is not zero"));
        }
        self.gate_up
            .read_export(piece(source, gate_codes)?, piece(source, gate_scales)?, 0)?;
        self.gate_up
            .read_export(piece(source, up_codes)?, piece(source, up_scales)?, width)?;
        self.down
            .read_export(piece(source, down_codes)?, piece(source, down_scales)?, 0)?;
        let (gate_up_out, rest) = resident.split_at_mut(self.gate_up_bytes);
        let (down_out, tail) = rest.split_at_mut(self.down_bytes);
        self.gate_up.pack(gate_up_out)?;
        self.down.pack(down_out)?;
        tail.fill(0);
        self.gate_up_back.unpack(gate_up_out)?;
        self.down_back.unpack(down_out)?;
        if self.gate_up_back != self.gate_up || self.down_back != self.down {
            return Err(refusal("a unit does not read back from the tile as itself"));
        }
        Ok(())
    }

    /// **The export's form of a unit in the tile**: the inverse of [`Self::relay`], for the round
    /// trip a test holds the layout to.
    ///
    /// # Errors
    ///
    /// Buffers of the wrong length or a tile `tenta_w4a8::unpack_plane` refuses.
    #[cfg(test)]
    pub(crate) fn restore(&mut self, resident: &[u8], source: &mut [u8]) -> ServingResult<()> {
        if source.len() != self.unit_bytes || resident.len() != self.unit_bytes {
            return Err(refusal("a unit of the wrong length"));
        }
        let width = self.shape.intermediate;
        let planes = self.gate_up_bytes + self.down_bytes;
        self.gate_up_back
            .unpack(resident.get(..self.gate_up_bytes).unwrap_or_default())?;
        self.down_back
            .unpack(resident.get(self.gate_up_bytes..planes).unwrap_or_default())?;
        if resident
            .get(planes..)
            .is_some_and(|tail| tail.iter().any(|byte| *byte != 0))
        {
            return Err(refusal("a resident unit's padding is not zero"));
        }
        source.fill(0);
        let [
            gate_codes,
            gate_scales,
            up_codes,
            up_scales,
            down_codes,
            down_scales,
        ] = export_pieces(self.shape);
        let (codes, scales) = split_two(source, gate_codes, gate_scales)?;
        self.gate_up_back.write_export(0, codes, scales)?;
        let (codes, scales) = split_two(source, up_codes, up_scales)?;
        self.gate_up_back.write_export(width, codes, scales)?;
        let (codes, scales) = split_two(source, down_codes, down_scales)?;
        self.down_back.write_export(0, codes, scales)
    }
}

/// **Re-lays a dense matrix** of `rows × columns` from ggml's `MXFP4` blocks (17 bytes: the E8M0
/// byte, then element `j` in the low nibble and `j + 16` in the high nibble of byte `j + 1`) into the
/// tile, then reads it back and compares.
///
/// # Errors
///
/// A refused shape, buffers of the wrong length, an E8M0 byte 255, or a plane that does not read
/// back as itself.
pub(crate) fn relay_ggml_plane(
    source: &[u8],
    rows: usize,
    columns: usize,
    resident: &mut [u8],
) -> ServingResult<()> {
    let blocks = columns / MX_BLOCK;
    if !columns.is_multiple_of(MX_BLOCK)
        || source.len() != rows * blocks * 17
        || resident.len() != plane_bytes(rows, columns).map_err(w4a8)?
    {
        return Err(refusal("a dense MXFP4 plane of the wrong length"));
    }
    let mut plane = CanonicalPlane::new(rows, columns);
    for ((block, scale), codes) in source
        .as_chunks::<17>()
        .0
        .iter()
        .zip(plane.scales.iter_mut())
        .zip(plane.codes.as_chunks_mut::<MX_BLOCK>().0)
    {
        let [byte, quants @ ..] = block;
        *scale = *byte;
        let (low, high) = codes.split_at_mut(16);
        for ((low, high), byte) in low.iter_mut().zip(high.iter_mut()).zip(quants) {
            *low = byte & 15;
            *high = byte >> 4;
        }
    }
    plane.pack(resident)?;
    let mut back = CanonicalPlane::new(rows, columns);
    back.unpack(resident)?;
    if back != plane {
        return Err(refusal(
            "a dense MXFP4 plane does not read back from the tile",
        ));
    }
    Ok(())
}

// ---- the pass over the tensors -------------------------------------------------------------------

/// **The resident trees of one unit tensor's units**, in unit order: each the
/// `tentaforge-model-tensor`/2 node over the unit's own 1 MiB leaves of its re-laid bytes, the check a
/// unit moved between homes is held to (ADR-0068 §12).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitTrees {
    /// The unit tensor's name (`layers.L.mlp.expert_units`, …).
    pub tensor: String,
    /// Bytes of one unit.
    pub unit_bytes: u64,
    pub trees: Vec<[u8; 32]>,
}

/// One source's pass: its resident leaves, and its units' trees where it holds units.
struct SourcePass {
    leaves: Vec<ChunkDigest>,
    units: Option<UnitTrees>,
}

/// Runs `work` over every index of `order` on `threads` scoped threads; the first refusal stops
/// the rest and is the answer. Answers in index order.
fn parallel<T: Send>(
    count: usize,
    order: &[usize],
    threads: usize,
    work: impl Fn(usize) -> ServingResult<T> + Sync,
) -> ServingResult<Vec<T>> {
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let results: Mutex<Vec<Option<ServingResult<T>>>> =
        Mutex::new((0..count).map(|_| None).collect());
    std::thread::scope(|scope| {
        for _ in 0..threads.clamp(1, order.len().max(1)) {
            scope.spawn(|| {
                loop {
                    if failed.load(Ordering::Relaxed) {
                        break;
                    }
                    let Some(&index) = order.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        break;
                    };
                    let answer = work(index);
                    if answer.is_err() {
                        failed.store(true, Ordering::Relaxed);
                    }
                    if let Ok(mut results) = results.lock()
                        && let Some(slot) = results.get_mut(index)
                    {
                        *slot = Some(answer);
                    }
                }
            });
        }
    });
    let results = results
        .into_inner()
        .map_err(|_| refusal("a producer worker panicked"))?;
    let mut answers = Vec::with_capacity(count);
    let mut first_error = None;
    for result in results {
        match result {
            Some(Ok(value)) => answers.push(value),
            Some(Err(error)) => {
                first_error.get_or_insert(error);
            }
            None => {}
        }
    }
    match first_error {
        Some(error) => Err(error),
        None if answers.len() == count => Ok(answers),
        None => Err(refusal("a source was not run")),
    }
}

fn read_at(file: &File, buffer: &mut [u8], offset: u64) -> ServingResult<()> {
    file.read_exact_at(buffer, offset)
        .map_err(|error| refusal(format!("reading the frozen file at {offset}: {error}")))
}

/// **The pass over one source**: read in bounded pieces, hashed against the reader's digest of its
/// bytes, re-laid where its family asks (unit by unit, each checked by its inverse; a dense matrix
/// whole) and its resident bytes cut into leaves.
fn source_pass(
    file: &File,
    source: &ResidentMetadataSource,
    expert: ExpertShape,
) -> ServingResult<SourcePass> {
    let mut hasher = Sha256::new();
    let mut sink = crate::producer::LeafSink::new(source.destination_length)?;
    let mut units = None;
    match source.source_encoding {
        STREAM_UNIT_SOURCE => {
            let unit_bytes = usize::try_from(source.destination_columns)
                .map_err(|_| refusal("a unit wider than the target"))?;
            let count = source.destination_rows as usize;
            let mut relay = UnitRelay::new(expert, unit_bytes)?;
            let (mut read, mut resident) = (vec![0_u8; unit_bytes], vec![0_u8; unit_bytes]);
            let mut trees = Vec::with_capacity(count);
            for unit in 0..count {
                read_at(
                    file,
                    &mut read,
                    source.source_byte_offset + (unit * unit_bytes) as u64,
                )?;
                hasher.update(&read);
                relay
                    .relay(&read, &mut resident)
                    .map_err(|error| refusal(format!("{} unit {unit}: {error}", source.name)))?;
                sink.push(&resident);
                let leaves = chunk_leaves(&resident);
                trees.push(
                    *tensor_tree_hash(unit_bytes as u64, &leaves)
                        .map_err(|error| refusal(error.to_string()))?
                        .digest(),
                );
            }
            units = Some(UnitTrees {
                tensor: source.name.clone(),
                unit_bytes: unit_bytes as u64,
                trees,
            });
        }
        tenta_core_types::encoding_code::MXFP4_SOURCE => {
            let length = usize::try_from(source.source_byte_length)
                .map_err(|_| refusal("a matrix larger than the target"))?;
            let mut read = vec![0_u8; length];
            read_at(file, &mut read, source.source_byte_offset)?;
            hasher.update(&read);
            let mut resident = vec![
                0_u8;
                usize::try_from(source.destination_length)
                    .map_err(|_| refusal("a plane larger than the target"))?
            ];
            relay_ggml_plane(
                &read,
                source.destination_rows as usize,
                source.destination_columns as usize,
                &mut resident,
            )
            .map_err(|error| refusal(format!("{}: {error}", source.name)))?;
            sink.push(&resident);
        }
        _ => {
            let mut read = vec![0_u8; READ_BYTES];
            let mut done = 0_u64;
            while done < source.source_byte_length {
                let take = (source.source_byte_length - done).min(READ_BYTES as u64) as usize;
                let piece = read.get_mut(..take).unwrap_or_default();
                read_at(file, piece, source.source_byte_offset + done)?;
                hasher.update(&*piece);
                sink.push(piece);
                done += take as u64;
            }
        }
    }
    let digest: [u8; 32] = hasher.finalize().into();
    if digest != *source.source_content_hash.digest() {
        return Err(refusal(format!(
            "{}'s bytes are not the ones the reader hashed",
            source.name
        )));
    }
    Ok(SourcePass {
        leaves: sink.finish(),
        units,
    })
}

/// **The resident leaves of every source** (in source order) and the trees of every unit tensor's
/// units, read from the frozen file at `path` on `threads` threads, the largest sources first.
///
/// # Errors
///
/// An unreadable file, a source whose bytes are not the reader's, or a re-lay that is not exact.
pub fn stream_leaves(
    path: &Path,
    metadata: &ResidentMetadata,
    threads: usize,
) -> ServingResult<(Vec<Vec<ChunkDigest>>, Vec<UnitTrees>)> {
    let file = File::open(path).map_err(|error| refusal(format!("{}: {error}", path.display())))?;
    let moe = metadata
        .shape
        .moe
        .as_ref()
        .ok_or_else(|| refusal("the metadata carries no routed block"))?;
    let expert = ExpertShape {
        hidden: metadata.shape.hidden,
        intermediate: moe.expert_width,
    };
    let mut order: Vec<usize> = (0..metadata.sources.len()).collect();
    order.sort_by_key(|index| {
        std::cmp::Reverse(
            metadata
                .sources
                .get(*index)
                .map_or(0, |source| source.source_byte_length),
        )
    });
    let passes = parallel(metadata.sources.len(), &order, threads, |index| {
        let source = metadata
            .sources
            .get(index)
            .ok_or_else(|| refusal("a source index past the sources"))?;
        source_pass(&file, source, expert)
    })?;
    let mut leaves = Vec::with_capacity(passes.len());
    let mut units = Vec::new();
    for pass in passes {
        leaves.push(pass.leaves);
        units.extend(pass.units);
    }
    Ok((leaves, units))
}

// ---- the n-gram table's page checks --------------------------------------------------------------

/// **The key the page checks of this process are drawn under** (ADR-0068 §12): 128 bits from the
/// operating system's random source, drawn once a load and never written anywhere, so a check word
/// cannot be forged from outside the process.
#[derive(Clone)]
pub struct PageCheckKey([u8; 16]);

impl std::fmt::Debug for PageCheckKey {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("PageCheckKey(..)")
    }
}

impl PageCheckKey {
    /// A key from the operating system's random source.
    ///
    /// # Errors
    ///
    /// When the source cannot be read.
    pub fn draw() -> ServingResult<Self> {
        let mut key = [0_u8; 16];
        tenta_device::plugin::exchange_link::fill_random(&mut key)
            .map_err(|error| refusal(format!("drawing the page-check key: {error}")))?;
        Ok(Self(key))
    }

    /// A fixed key, for a test that must reproduce its words.
    #[must_use]
    pub const fn fixed(key: [u8; 16]) -> Self {
        Self(key)
    }

    /// The check word of one page (SipHash-2-4 under the key).
    #[must_use]
    pub fn check(&self, page: &[u8]) -> u64 {
        page_check(&self.0, page)
    }
}

/// Which variant of the table a load serves, and where its files are.
#[derive(Clone, Copy, Debug)]
pub enum StreamTableSource<'a> {
    /// The converter's `Q4_0` rows, in the artifact's directory.
    Q4_0,
    /// The export's BF16 rows, read in place from its shards in `export`.
    Bf16 { export: &'a Path },
}

/// **The check words of one shard's region**: one a 4 KiB page from `region_offset`, the last page
/// short where the file ends.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardPageChecks {
    pub shard: u32,
    pub file: String,
    pub region_offset: u64,
    pub region_length: u64,
    pub words: Vec<u64>,
}

/// **The page checks of the served table variant**, under the process's key.
#[derive(Clone, Debug)]
pub struct TablePageChecks {
    /// `TABLE_ROWS_BF16` or `TABLE_ROWS_Q4_0`.
    pub encoding: u32,
    pub key: PageCheckKey,
    pub shards: Vec<ShardPageChecks>,
}

impl TablePageChecks {
    /// **Whether `page`, read at `offset` of shard `shard`'s file, is the verified page there**.
    #[must_use]
    pub fn holds(&self, shard: u32, offset: u64, page: &[u8]) -> bool {
        self.shards
            .iter()
            .find(|checks| checks.shard == shard)
            .and_then(|checks| {
                let relative = offset.checked_sub(checks.region_offset)?;
                if !relative.is_multiple_of(PAGE_BYTES as u64) {
                    return None;
                }
                checks
                    .words
                    .get(usize::try_from(relative / PAGE_BYTES as u64).ok()?)
            })
            .is_some_and(|word| *word == self.key.check(page))
    }

    /// The check words held: one a page of every region.
    #[must_use]
    pub fn words(&self) -> usize {
        self.shards.iter().map(|shard| shard.words.len()).sum()
    }
}

/// **Reads one shard's region**, holds its leaf tree to the record and answers its page words.
fn shard_checks(
    directory: &Path,
    record: &StreamTableShard,
    key: &PageCheckKey,
) -> ServingResult<ShardPageChecks> {
    let path = directory.join(&record.file);
    let file =
        File::open(&path).map_err(|error| refusal(format!("{}: {error}", path.display())))?;
    let length = usize::try_from(record.region_length)
        .map_err(|_| refusal("a region larger than the target"))?;
    let mut leaves = Vec::with_capacity(length.div_ceil(TREE_CHUNK_BYTES as usize));
    let mut words = Vec::with_capacity(length.div_ceil(PAGE_BYTES));
    let mut read = vec![0_u8; READ_BYTES];
    let mut done = 0_usize;
    while done < length {
        let take = (length - done).min(READ_BYTES);
        let piece = read.get_mut(..take).unwrap_or_default();
        file.read_exact_at(piece, record.region_offset + done as u64)
            .map_err(|error| refusal(format!("{}: {error}", path.display())))?;
        // A read is a whole number of leaves and pages, except the region's last.
        leaves.extend(chunk_leaves(piece));
        words.extend(piece.chunks(PAGE_BYTES).map(|page| key.check(page)));
        done += take;
    }
    let tree = tensor_tree_hash(record.region_length, &leaves)
        .map_err(|error| refusal(error.to_string()))?;
    if *tree.digest() != record.region_tree {
        return Err(refusal(format!(
            "shard {} of the table in {} is not the region the converter recorded",
            record.shard, record.file
        )));
    }
    Ok(ShardPageChecks {
        shard: record.shard,
        file: record.file.clone(),
        region_offset: record.region_offset,
        region_length: record.region_length,
        words,
    })
}

/// **The page checks of the served variant**: every shard of `source`'s variant read once, its
/// region's leaf tree held to the record, every page's word under `key`, on `threads` threads.
///
/// # Errors
///
/// A missing or unreadable file, or a region whose tree is not the recorded one.
pub fn table_page_checks(
    artifact: &Path,
    source: StreamTableSource<'_>,
    block: &StreamMetadata,
    key: &PageCheckKey,
    threads: usize,
) -> ServingResult<TablePageChecks> {
    let (encoding, directory) = match source {
        StreamTableSource::Q4_0 => (TABLE_ROWS_Q4_0, artifact),
        StreamTableSource::Bf16 { export } => (TABLE_ROWS_BF16, export),
    };
    let records: Vec<&StreamTableShard> = block
        .shards()
        .iter()
        .filter(|record| record.encoding == encoding)
        .collect();
    let order: Vec<usize> = (0..records.len()).collect();
    let shards = parallel(records.len(), &order, threads, |index| {
        let record = records
            .get(index)
            .ok_or_else(|| refusal("a shard index past the records"))?;
        shard_checks(directory, record, key)
    })?;
    Ok(TablePageChecks {
        encoding,
        key: key.clone(),
        shards,
    })
}

/// **What a routed-stream production answers**: the manifest and its metadata, the resident trees
/// of every unit, and the served table variant's page checks under the process's key.
#[derive(Clone, Debug)]
pub struct ProducedStream {
    pub produced: crate::producer::ProducedManifest,
    pub units: Vec<UnitTrees>,
    pub table: TablePageChecks,
}

impl ProducedStream {
    /// The expert units the manifest holds, across every unit tensor.
    #[must_use]
    pub fn unit_count(&self) -> usize {
        self.units.iter().map(|tensor| tensor.trees.len()).sum()
    }
}

/// The converter's manifest of the artifact in `artifact`, read and held to `qwen4-exp`.
///
/// # Errors
///
/// A missing or unreadable manifest, or one of another artifact.
pub(crate) fn read_converter_manifest(artifact: &Path) -> ServingResult<ConverterManifest> {
    let path = artifact.join(MANIFEST_FILE);
    let bytes =
        std::fs::read(&path).map_err(|error| refusal(format!("{}: {error}", path.display())))?;
    ConverterManifest::read(&bytes)
}

#[cfg(test)]
mod tests;
