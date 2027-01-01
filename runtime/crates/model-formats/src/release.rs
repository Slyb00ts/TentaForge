// =============================================================================
// File: release.rs
// Description: A Hugging Face or MLX safetensors release directory read as a model by its own metadata (ADR-0070, the owner's decision of 2026-12-07): the configuration, the tokenizer and the shards' tensor directories become one document, each tensor kept in its own encoding where it lies.
// Example: let (document, files) = read_release(Path::new("gemma-4-31b-it-4bit"))?;
// =============================================================================

//! **The door.** A release directory (`config.json`, `tokenizer.json`, `tokenizer_config.json`, an optional
//! `chat_template.jinja`, `model.safetensors.index.json` and its shards, or one `model.safetensors`) is read as a
//! [`GgufDocument`] that no file holds: the family's metadata under the GGUF keys recognition reads
//! ([`crate::recognise`]), derived from `config.json`'s own fields; the tokenizer under the keys `llama.cpp` writes for
//! the family, derived from `tokenizer.json`; and every tensor of the text model under its GGUF name, with the type
//! and dimensions its shard's header declares. An MLX affine matrix stays three tensors of MLX's own bytes (its `U32`
//! code words read as `I32`, its scales and biases in their own type), a norm stays `BF16`: nothing is decoded,
//! widened or re-quantized here, and nothing is written.
//!
//! **Where the bytes are.** The document's tensors lie in a virtual stream with no header: each tensor a segment of
//! its shard, each in the document's order at a 32-byte boundary, the gaps zero ([`ReleaseFiles`]). A tensor the
//! family's format derives from the configuration rather than storing (Gemma 4's `rope_freqs.weight`, as
//! `llama.cpp`'s converter computes it) is a segment of bytes held here.
//!
//! **The identity.** The release's content digest is SHA-256 over its source files' digests (configuration and
//! tokenizer files, by name and length) and every tensor's name, type, dimensions, length and SHA-256, in the
//! document's order; each tensor's own digest is taken over its bytes as they lie in its shard. It covers every byte
//! the model is served from and is compared with nothing: a release is recognised by its metadata, never by a pin.
//!
//! **AMD's Quark MXFP4 releases** (`quantization_config.quant_method` `quark`, the `mxfp4` scheme: FP4 weights and
//! dynamic FP4 activations a group of 32 under an E8M0 scale; ADR-0012 amendment of 2026-12-07). Each quantized matrix
//! is published as two tensors: `<module>.weight`, `U8 [rows, columns / 2]`, two E2M1 codes a byte (element `2j` in the
//! low nibble, `2j + 1` in the high one: `pack_method` `reorder`), and `<module>.weight_scale`, `U8 [rows, columns / 32]`,
//! one E8M0 exponent a block of 32. The door names the pair as the one matrix it is, ggml's `MXFP4` (type 39): a block
//! of 32 is its scale byte, then sixteen bytes holding element `j` in the low nibble and `j + 16` in the high one of
//! byte `j`. Block `b` of the matrix is scale byte `b` and code bytes `16b .. 16b + 16`, so a read of the virtual stream
//! moves nibbles and changes no code and no scale ([`Backing::Mxfp4`]); nothing is decoded or re-quantized. The
//! configuration's quantization is held to exactly that scheme (and its activations to the dynamic MX FP4 the engines
//! compute) or refused by name, as is a text matrix the export left out of it.
//!
//! **The lineage.** A release's model card (`README.md`) declares its base models in its front matter's `base_model`,
//! which the door writes as `general.base_model.N.repo_url`, the keys `llama.cpp`'s converter writes from the same card
//! ([`crate::Lineage`], descriptive: it only offers a catalogued drafter). A card with no front matter, or none at all,
//! names nothing; the card is no source of the content identity.
//!
//! **Towers.** A release of a model with towers (Gemma 4's vision and audio encoders) is served as its text model:
//! the towers' tensors are named and set aside, never read.
//!
//! **NemoChonk Nano's original release** has no `config.json`: `params.json`, `tekken.json` and
//! `consolidated.safetensors.index.json` make a directory a candidate, and it has an identity of its own
//! ([`nemochonk`]'s documentation).
//!
//! **Families.** Gemma 4 (`gemma4_text`), as released in 16 bits, by MLX or by Quark; Qwen4 MoE (`qwen4_moe_text`,
//! profile kind 14), as released in 16 bits or by MLX ([`qwen4`]'s documentation); VoxCPM2 (`"architecture":
//! "voxcpm2"`, ADR-0071), as released by MLX ([`voxcpm2`]'s documentation). Another family's configuration is refused by
//! name.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use sha2::{Digest, Sha256};
use tenta_execution_artifact::{
    ChunkDigest, NanoRelease, chunk_leaves, leaf_threads, source_tree_digest,
};

use crate::gguf::{
    GgufDocument, GgufHeader, MetadataArray, MetadataEntry, MetadataValue, QuantizationType,
    TensorDescriptor, ValueType,
};
use crate::hf::{HfDirectoryError, parse};
use crate::json::{JsonValue, member};
use crate::safetensors::{
    SafetensorsDtype, SafetensorsError, SafetensorsLimits, read_safetensors_directory,
};

#[cfg(windows)]
use crate::admitted::positional::AdmittedFileExt as FileExt;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

/// The text model's per-layer tensors of the Gemma releases under their published names (after the text model's
/// prefix and `layers.<n>.`) and under the GGUF names `convert_hf_to_gguf.py` writes. One table for the release door
/// and the EmbeddingGemma 2 conversion (`tenta_serving::convert`, which takes the first published name of a GGUF name:
/// the per-layer inputs' names of EmbeddingGemma 2's `ple_block` come before those of the E2B and E4B releases).
pub const GEMMA_LAYER_NAMES: [(&str, &str); 20] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    (
        "post_attention_layernorm.weight",
        "post_attention_norm.weight",
    ),
    ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
    ("post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
    ("ple_block.per_layer_input_gate.weight", "inp_gate.weight"),
    ("ple_block.per_layer_projection.weight", "proj.weight"),
    (
        "ple_block.post_per_layer_input_norm.weight",
        "post_norm.weight",
    ),
    ("layer_scalar", "layer_output_scale.weight"),
    // the E2B and E4B releases' per-layer inputs (MLX's and Hugging Face's)
    ("per_layer_input_gate.weight", "inp_gate.weight"),
    ("per_layer_projection.weight", "proj.weight"),
    ("post_per_layer_input_norm.weight", "post_norm.weight"),
];

/// The text model's global tensors of the Gemma releases, as [`GEMMA_LAYER_NAMES`].
pub const GEMMA_GLOBAL_NAMES: [(&str, &str); 8] = [
    ("embed_tokens.weight", "token_embd.weight"),
    (
        "ple.per_layer_model_projection.weight",
        "per_layer_model_proj.weight",
    ),
    (
        "ple.per_layer_projection_norm.weight",
        "per_layer_proj_norm.weight",
    ),
    ("norm.weight", "output_norm.weight"),
    ("embedding_projection.weight", "output.weight"),
    // the E2B and E4B releases' per-layer token table and projection (MLX's and Hugging Face's)
    (
        "embed_tokens_per_layer.weight",
        "per_layer_token_embd.weight",
    ),
    (
        "per_layer_model_projection.weight",
        "per_layer_model_proj.weight",
    ),
    (
        "per_layer_projection_norm.weight",
        "per_layer_proj_norm.weight",
    ),
];

/// The prefixes a Gemma 4 release names its text model's tensors under: MLX's and Hugging Face's.
const GEMMA4_TEXT_PREFIXES: [&str; 2] = ["language_model.model.", "model.language_model."];

/// The prefixes of the towers a Gemma 4 release carries beside its text model, set aside: the vision and audio towers,
/// and the unified release's patch embedder (`Gemma4UnifiedForConditionalGeneration`, Gemma 4 12B).
const GEMMA4_TOWER_PREFIXES: [&str; 10] = [
    "vision_tower.",
    "embed_vision.",
    "audio_tower.",
    "embed_audio.",
    "vision_embedder.",
    "model.vision_tower.",
    "model.embed_vision.",
    "model.audio_tower.",
    "model.embed_audio.",
    "model.vision_embedder.",
];

/// **The text models a Gemma 4 release declares** (`text_config.model_type`): `gemma4_text`, and the unified release's
/// `gemma4_unified_text` (Gemma 4 12B, `Gemma4UnifiedForConditionalGeneration`), whose text configuration holds the
/// same keys and whose text model the same tensor names; the wrapper differs only by its towers
/// ([`GEMMA4_TOWER_PREFIXES`]). The shape is read from the keys and every tensor name checked against it, as for any
/// release (ADR-0070).
const GEMMA4_TEXT_MODEL_TYPES: [&str; 2] = ["gemma4_text", "gemma4_unified_text"];

/// **Whether `model_type` (a release's `text_config.model_type`) is a Gemma 4 text model** ([`GEMMA4_TEXT_MODEL_TYPES`]).
fn gemma4_text_model(model_type: &str) -> bool {
    GEMMA4_TEXT_MODEL_TYPES.contains(&model_type)
}

/// **Whether a Gemma 4 release's tensor `name` is a tower's**, set aside beside the text model ([`GEMMA4_TOWER_PREFIXES`]).
fn gemma4_tower(name: &str) -> bool {
    GEMMA4_TOWER_PREFIXES
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

/// The tokens `llama.cpp`'s Gemma 4 vocabulary marks user-defined so a chat parser always sees them rendered.
const GEMMA4_VISIBLE_TOKENS: [&str; 7] = [
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    "<|\"|>",
];

/// GGUF token types, as `llama.cpp` numbers them.
const TOKEN_NORMAL: i32 = 1;
const TOKEN_CONTROL: i32 = 3;
const TOKEN_USER_DEFINED: i32 = 4;
const TOKEN_BYTE: i32 = 6;

/// The boundary each tensor of the virtual stream begins on (GGUF's default alignment).
const SEGMENT_ALIGNMENT: u64 = 32;

/// The bytes one hashing read takes.
const HASH_CHUNK: usize = 8 << 20;

/// **Why a release directory is not a model.**
#[derive(Debug)]
pub enum ReleaseError {
    /// A file of the directory could not be read.
    Io(PathBuf, io::Error),
    /// A JSON file of the directory is malformed or lacks a field.
    Json(&'static str, HfDirectoryError),
    /// A shard's header is malformed.
    Safetensors(String, SafetensorsError),
    /// The release is something this door does not read, said by name.
    Refused(String),
}

impl std::fmt::Display for ReleaseError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(path, error) => write!(formatter, "{}: {error}", path.display()),
            Self::Json(file, error) => write!(formatter, "{file}: {error}"),
            Self::Safetensors(file, error) => write!(formatter, "{file}: {error:?}"),
            Self::Refused(reason) => formatter.write_str(reason),
        }
    }
}

impl std::error::Error for ReleaseError {}

fn refused(reason: impl Into<String>) -> ReleaseError {
    ReleaseError::Refused(reason.into())
}

/// **Whether a path names a release directory**: a directory holding a `config.json`, or NemoChonk Nano's three files
/// beside its shards.
#[must_use]
pub fn is_release_directory(path: &Path) -> bool {
    path.is_dir() && holds_a_release(path).unwrap_or(false)
}

/// Whether a directory holds a release's configuration; only a file that is not there answers no.
pub(crate) fn holds_a_release(directory: &Path) -> io::Result<bool> {
    Ok(holds_file(directory, "config.json")? || nemochonk::is_candidate(directory)?)
}

fn holds_file(directory: &Path, name: &str) -> io::Result<bool> {
    match directory.join(name).metadata() {
        Ok(metadata) => Ok(metadata.is_file()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

/// Where one segment of the virtual stream reads from.
#[derive(Clone, Debug)]
enum Backing {
    /// A range of a shard: the shard's index and the range's first byte in the file.
    Shard { shard: usize, offset: u64 },
    /// Bytes the configuration derives.
    Bytes(Box<[u8]>),
    /// **A four-bit matrix read as ggml blocks of its kind** (see the module documentation): a Quark MXFP4 matrix as
    /// ggml `MXFP4`, a ModelOpt NVFP4 one as ggml `NVFP4`; the shard and first byte of its codes and of its scales.
    FourBit {
        kind: FourBit,
        codes: (usize, u64),
        scales: (usize, u64),
    },
    /// **Ranges of shards read back to back as one tensor**: each piece's shard, first byte and length (a release's
    /// n-gram table stored as row shards, read as the one table it is; no byte moved or changed).
    Joined(Vec<(usize, u64, u64)>),
    /// **F32 values computed from the BF16 numbers of these ranges**, read back to back (NemoChonk Nano's release).
    Values {
        rule: nemochonk_values::Rule,
        pieces: Vec<(usize, u64, u64)>,
    },
}

/// What a segment's shard ranges are read from: the files, or the source tensors an admission holds in memory.
trait ShardBytes {
    /// `destination.len()` bytes of shard `shard` from `offset`.
    fn shard_read(&self, shard: usize, destination: &mut [u8], offset: u64) -> io::Result<()>;
}

/// **A release's four-bit block kind**: Quark's MXFP4 (a block of 32 under one E8M0 scale) or ModelOpt's NVFP4 (a
/// block of 64 as ggml lays it, four groups of 16 under an E4M3 scale each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FourBit {
    Mxfp4,
    Nvfp4,
}

impl FourBit {
    /// Elements one ggml block covers.
    const fn block_elements(self) -> u64 {
        match self {
            Self::Mxfp4 => 32,
            Self::Nvfp4 => 64,
        }
    }

    /// Elements one scale covers.
    const fn group_elements(self) -> u64 {
        match self {
            Self::Mxfp4 => 32,
            Self::Nvfp4 => 16,
        }
    }

    /// Bytes of one ggml block: its scales, then its codes, two a byte.
    const fn block_bytes(self) -> u64 {
        self.block_elements() / self.group_elements() + self.block_elements() / 2
    }

    /// The ggml type of the matrix.
    const fn quantization(self) -> QuantizationType {
        match self {
            Self::Mxfp4 => QuantizationType::Mxfp4,
            Self::Nvfp4 => QuantizationType::Nvfp4,
        }
    }

    /// The release's scale type.
    const fn scale_dtype(self) -> SafetensorsDtype {
        match self {
            Self::Mxfp4 => SafetensorsDtype::U8,
            Self::Nvfp4 => SafetensorsDtype::F8E4M3,
        }
    }

    /// The scheme's name in a refusal.
    const fn name(self) -> &'static str {
        match self {
            Self::Mxfp4 => "Quark MXFP4",
            Self::Nvfp4 => "ModelOpt NVFP4",
        }
    }
}

/// Bytes of one ggml `MXFP4` block: an E8M0 scale and sixteen bytes of codes.
const MXFP4_BLOCK_BYTES: u64 = 17;
/// Elements one `MXFP4` block covers.
const MXFP4_BLOCK_ELEMENTS: u64 = 32;
/// The blocks a read of a four-bit segment re-lays at a time.
const FOUR_BIT_BLOCKS_A_READ: u64 = 1 << 16;

/// **Blocks of a Quark MXFP4 matrix re-laid as ggml `MXFP4` blocks**: `codes` sixteen bytes a block (element `2j` low,
/// `2j + 1` high), `scales` one a block, `out` seventeen bytes a block (the scale, then element `j` low and `j + 16`
/// high in byte `j`). Every code and scale is kept.
pub(crate) fn quark_mxfp4_blocks(codes: &[u8], scales: &[u8], out: &mut [u8]) {
    for ((block, scale), target) in codes.as_chunks::<16>().0.iter().zip(scales).zip(
        out.as_chunks_mut::<{ MXFP4_BLOCK_BYTES as usize }>()
            .0
            .iter_mut(),
    ) {
        let mut elements = [0_u8; 32];
        for (pair, byte) in elements.as_chunks_mut::<2>().0.iter_mut().zip(block) {
            pair[0] = byte & 15;
            pair[1] = byte >> 4;
        }
        let (head, rest) = target.split_at_mut(1);
        head[0] = *scale;
        for (j, slot) in rest.iter_mut().enumerate() {
            *slot = elements[j] | (elements[j + 16] << 4);
        }
    }
}

/// **Whole 64-element blocks of an NVFP4 matrix re-laid into ggml `NVFP4` blocks** (a compressed-tensors or a ModelOpt
/// release's, which pack alike): `codes` are the blocks' `elements / 2` bytes (element `2j` low, `2j + 1` high), `scales` their `elements / 16`
/// E4M3 bytes. A ggml block is the four scale bytes of its four groups of 16, then for each group
/// `s` eight bytes, byte `8s + j` holding element `j` low and element `j + 8` high. A scale byte
/// with its sign bit set or `0x7f` (a NaN) is refused: ggml's scale is unsigned.
pub fn ggml_nvfp4_blocks(codes: &[u8], scales: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
    let (groups, rest) = codes.as_chunks::<8>();
    if !rest.is_empty() || groups.len() != scales.len() || !scales.len().is_multiple_of(4) {
        return Err(format!(
            "{} code bytes and {} scales do not make whole 64-element blocks",
            codes.len(),
            scales.len()
        ));
    }
    if let Some(scale) = scales
        .iter()
        .find(|scale| **scale & 0x80 != 0 || **scale == 0x7f)
    {
        return Err(format!(
            "block scale byte {scale:#04x} is not an unsigned E4M3 number"
        ));
    }
    for (block, block_scales) in groups
        .as_chunks::<4>()
        .0
        .iter()
        .zip(scales.as_chunks::<4>().0)
    {
        out.extend_from_slice(block_scales);
        for group in block {
            let mut elements = [0_u8; 16];
            for (pair, byte) in elements.as_chunks_mut::<2>().0.iter_mut().zip(group) {
                *pair = [byte & 15, byte >> 4];
            }
            let (low, high) = elements.split_at(8);
            out.extend(low.iter().zip(high).map(|(low, high)| low | (high << 4)));
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct Segment {
    start: u64,
    length: u64,
    backing: Backing,
}

#[derive(Debug)]
struct Shard {
    path: PathBuf,
    file: File,
    /// The length the shard had when its header was read: a read finds it unchanged or refuses.
    length: u64,
}

/// **The bytes of a release's document**: its virtual stream over the shards it was read from.
#[derive(Debug)]
pub struct ReleaseFiles {
    shards: Vec<Shard>,
    segments: Vec<Segment>,
    total: u64,
    /// The files and the directory [`read_release`] admitted, of NemoChonk Nano's original release.
    nano: Option<nemochonk::AdmittedNano>,
}

/// **A stretch of a stream that lies in a file as it is**: the stream's bytes `start .. start + length` are the bytes of
/// file `file` (an index of [`ReleaseFiles::files`] or [`crate::AdmittedBytes::files`]) from `offset`, unchanged. A reader
/// that maps the files reads such a stretch by a copy; every other byte of the stream (derived, re-laid) is read by the
/// stream's own read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileStretch {
    pub start: u64,
    pub length: u64,
    pub file: usize,
    pub offset: u64,
}

impl ReleaseFiles {
    /// **The shards' files**, in the order [`FileStretch::file`] names them.
    pub fn files(&self) -> impl Iterator<Item = (&File, u64)> {
        self.shards.iter().map(|shard| (&shard.file, shard.length))
    }

    /// **Every stretch of the stream that lies in a shard as it is**, in stream order: a shard's range whole, a joined
    /// tensor's pieces each (a release's n-gram table).
    #[must_use]
    pub fn stretches(&self) -> Vec<FileStretch> {
        let mut stretches = Vec::new();
        for segment in &self.segments {
            match &segment.backing {
                Backing::Shard { shard, offset } => stretches.push(FileStretch {
                    start: segment.start,
                    length: segment.length,
                    file: *shard,
                    offset: *offset,
                }),
                Backing::Joined(pieces) => {
                    let mut start = segment.start;
                    for (shard, offset, length) in pieces {
                        stretches.push(FileStretch {
                            start,
                            length: *length,
                            file: *shard,
                            offset: *offset,
                        });
                        start += length;
                    }
                }
                Backing::Bytes(_) | Backing::FourBit { .. } | Backing::Values { .. } => {}
            }
        }
        stretches
    }

    /// **The admitted files of NemoChonk Nano's original release**; none for another release or one that was only opened.
    #[must_use]
    pub const fn nano(&self) -> Option<&NanoRelease> {
        match &self.nano {
            Some(admitted) => Some(&admitted.release),
            None => None,
        }
    }

    /// Holds every shard to the length it had when it was opened.
    pub(crate) fn check_lengths(&self) -> io::Result<()> {
        self.shards.iter().try_for_each(Shard::check_length)
    }

    /// The virtual stream's length.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.total
    }

    /// Whether the stream holds no byte.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.total == 0
    }

    /// Reads `destination.len()` bytes of the virtual stream from `offset`: each shard read where its segment lies,
    /// a derived segment from its bytes, a gap as zeros. A shard whose length changed since it was read refuses.
    ///
    /// # Errors
    ///
    /// The read past the stream, a shard's changed length or its I/O error.
    pub fn read_exact_at(&self, destination: &mut [u8], offset: u64) -> io::Result<()> {
        let mut at = offset;
        let mut written = 0_usize;
        while written < destination.len() {
            if at >= self.total {
                return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
            }
            let rest = destination
                .get_mut(written..)
                .ok_or_else(|| io::Error::other("a read past its buffer"))?;
            let index = self
                .segments
                .partition_point(|segment| segment.start + segment.length <= at);
            let count = match self.segments.get(index) {
                Some(segment) if segment.start <= at => {
                    let within = at - segment.start;
                    let count =
                        usize::try_from((segment.length - within).min(rest.len() as u64))
                            .map_err(|_| io::Error::other("a segment past the address space"))?;
                    let target = rest
                        .get_mut(..count)
                        .ok_or_else(|| io::Error::other("a read past its buffer"))?;
                    backing_read(self, &segment.backing, target, within)?;
                    count
                }
                next => {
                    let end = next.map_or(self.total, |segment| segment.start);
                    let count = usize::try_from((end - at).min(rest.len() as u64))
                        .map_err(|_| io::Error::other("a gap past the address space"))?;
                    rest.get_mut(..count)
                        .ok_or_else(|| io::Error::other("a read past its buffer"))?
                        .fill(0);
                    count
                }
            };
            at += count as u64;
            written += count;
        }
        Ok(())
    }
}

impl tenta_ngram::PositionalRead for ReleaseFiles {
    fn read_exact_at(&self, into: &mut [u8], at: u64) -> io::Result<()> {
        Self::read_exact_at(self, into, at)
    }
}

impl Shard {
    fn check_length(&self) -> io::Result<()> {
        let now = self.file.metadata()?.len();
        if now != self.length {
            return Err(io::Error::other(format!(
                "{} is {now} bytes, {} when the release was read",
                self.path.display(),
                self.length
            )));
        }
        Ok(())
    }
}

impl ShardBytes for ReleaseFiles {
    /// The shard's length held to the one it had when read.
    fn shard_read(&self, shard: usize, destination: &mut [u8], offset: u64) -> io::Result<()> {
        let shard = self
            .shards
            .get(shard)
            .ok_or_else(|| io::Error::other("a segment names no shard"))?;
        shard.check_length()?;
        shard.file.read_exact_at(destination, offset)
    }
}

impl ReleaseFiles {
    /// **An independent reader of the same stream**: each shard opened anew from its descriptor, its admitted length
    /// still held at every read (a reader on threads of its own: a routed-stream model's n-gram table, ABI 78).
    ///
    /// # Errors
    ///
    /// The system's refusal to duplicate a descriptor.
    pub fn try_clone(&self) -> io::Result<Self> {
        Ok(Self {
            shards: self
                .shards
                .iter()
                .map(|shard| {
                    Ok(Shard {
                        path: shard.path.clone(),
                        file: shard.file.try_clone()?,
                        length: shard.length,
                    })
                })
                .collect::<io::Result<_>>()?,
            segments: self.segments.clone(),
            total: self.total,
            nano: self.nano.clone(),
        })
    }
}

/// Bytes `within ..` of a segment, its shard ranges read from `source`.
fn backing_read(
    source: &impl ShardBytes,
    backing: &Backing,
    destination: &mut [u8],
    within: u64,
) -> io::Result<()> {
    match backing {
        Backing::Shard { shard, offset } => source.shard_read(*shard, destination, offset + within),
        Backing::FourBit {
            kind,
            codes,
            scales,
        } => four_bit_read(source, *kind, *codes, *scales, destination, within),
        Backing::Joined(pieces) => joined_read(source, pieces, destination, within),
        Backing::Values { rule, pieces } => values_read(source, *rule, pieces, destination, within),
        Backing::Bytes(bytes) => {
            let from = usize::try_from(within)
                .map_err(|_| io::Error::other("a derived segment too long"))?;
            let held = bytes
                .get(from..)
                .and_then(|rest| rest.get(..destination.len()))
                .ok_or_else(|| io::Error::other("a derived segment shorter than declared"))?;
            destination.copy_from_slice(held);
            Ok(())
        }
    }
}

/// **Bytes `within ..` of computed values** ([`Backing::Values`]): only the numbers they come from are read. The retention's
/// are the diagonal of a square matrix, zero elsewhere.
fn values_read(
    source: &impl ShardBytes,
    rule: nemochonk_values::Rule,
    pieces: &[(usize, u64, u64)],
    destination: &mut [u8],
    within: u64,
) -> io::Result<()> {
    let refused =
        || io::Error::other("a stored number, or the value derived from it, is not finite");
    let stored = pieces.iter().map(|piece| piece.2).sum::<u64>() / 2;
    let square = rule == nemochonk_values::Rule::Retention;
    let end = within + destination.len() as u64;
    let (first, last) = if square {
        (0, stored)
    } else {
        (within / 4, end.div_ceil(4))
    };
    let count = usize::try_from(last - first).map_err(io::Error::other)?;
    let mut numbers = vec![0_u8; count * 2];
    joined_read(source, pieces, &mut numbers, first * 2)?;
    let mut values = Vec::with_capacity(count * 4);
    for (at, number) in numbers.as_chunks::<2>().0.iter().enumerate() {
        let value = rule
            .value(u16::from_le_bytes(*number))
            .ok_or_else(refused)?;
        if square {
            values.resize(at * (count + 1) * 4, 0);
        }
        values.extend_from_slice(&value.to_le_bytes());
    }
    let from =
        usize::try_from(within - if square { 0 } else { first * 4 }).map_err(io::Error::other)?;
    let held = values
        .get(from..)
        .and_then(|rest| rest.get(..destination.len()));
    destination.copy_from_slice(held.ok_or_else(|| io::Error::other("a read past the values"))?);
    Ok(())
}

/// **Bytes `within ..` of a joined tensor** ([`Backing::Joined`]): each piece the read reaches, read where it lies.
fn joined_read(
    source: &impl ShardBytes,
    pieces: &[(usize, u64, u64)],
    destination: &mut [u8],
    within: u64,
) -> io::Result<()> {
    let (mut start, mut written) = (0_u64, 0_usize);
    for (shard, offset, length) in pieces {
        let at = within + written as u64;
        if written == destination.len() {
            break;
        }
        if at < start + length {
            let skip = at - start;
            let count = usize::try_from((length - skip).min((destination.len() - written) as u64))
                .map_err(|_| io::Error::other("a joined read past the address space"))?;
            source.shard_read(
                *shard,
                &mut destination[written..written + count],
                offset + skip,
            )?;
            written += count;
        }
        start += length;
    }
    if written == destination.len() {
        Ok(())
    } else {
        Err(io::Error::other("a joined read past its pieces"))
    }
}

/// **Bytes `within ..` of a four-bit matrix's ggml blocks** ([`Backing::FourBit`]): the blocks they fall in read
/// from the codes and the scales, [`FOUR_BIT_BLOCKS_A_READ`] at a time, re-laid, and the asked bytes copied out.
fn four_bit_read(
    source: &impl ShardBytes,
    kind: FourBit,
    (codes_shard, codes_at): (usize, u64),
    (scales_shard, scales_at): (usize, u64),
    destination: &mut [u8],
    within: u64,
) -> io::Result<()> {
    let block_bytes = kind.block_bytes();
    let code_bytes = kind.block_elements() / 2;
    let scale_bytes = kind.block_elements() / kind.group_elements();
    let end = within + destination.len() as u64;
    let mut block = within / block_bytes;
    let (mut codes, mut scales, mut blocks) = (Vec::new(), Vec::new(), Vec::new());
    while block * block_bytes < end {
        let count = (end.div_ceil(block_bytes) - block).min(FOUR_BIT_BLOCKS_A_READ);
        let count_usize = usize::try_from(count)
            .map_err(|_| io::Error::other("a four-bit read past the address space"))?;
        let at = |bytes: u64| usize::try_from(bytes).map_err(io::Error::other);
        codes.resize(at(count * code_bytes)?, 0);
        scales.resize(at(count * scale_bytes)?, 0);
        source.shard_read(codes_shard, &mut codes, codes_at + block * code_bytes)?;
        source.shard_read(scales_shard, &mut scales, scales_at + block * scale_bytes)?;
        match kind {
            FourBit::Mxfp4 => {
                blocks.resize(count_usize * MXFP4_BLOCK_BYTES as usize, 0);
                quark_mxfp4_blocks(&codes, &scales, &mut blocks);
            }
            FourBit::Nvfp4 => {
                blocks.clear();
                ggml_nvfp4_blocks(&codes, &scales, &mut blocks).map_err(io::Error::other)?;
            }
        }
        // the part of these blocks the read asks for, and where it lands
        let first = block * block_bytes;
        let from = within.max(first);
        let to = end.min(first + count * block_bytes);
        let relaid = blocks
            .get(at(from - first)?..)
            .and_then(|rest| rest.get(..usize::try_from(to - from).ok()?))
            .ok_or_else(|| io::Error::other("a four-bit read past its blocks"))?;
        destination
            .get_mut(at(from - within)?..)
            .and_then(|rest| rest.get_mut(..relaid.len()))
            .ok_or_else(|| io::Error::other("a four-bit read past its buffer"))?
            .copy_from_slice(relaid);
        block += count;
    }
    Ok(())
}

/// The most bytes of a model card the door reads for its front matter.
const CARD_FRONT_BYTES: u64 = 64 << 10;
/// The most base models a card's front matter is read for (as [`crate::Lineage`] reads them).
const CARD_BASE_MODELS: usize = 16;

/// **The base models a release's model card declares** (`README.md`'s front matter, `base_model:` as one id or a list of
/// ids): hub repository ids, `owner/name`, each of plain characters. A card that is not there, does not read, or holds no
/// such field names nothing.
fn card_base_models(directory: &Path) -> Vec<String> {
    use std::io::Read;
    let mut card = String::new();
    if File::open(directory.join("README.md"))
        .and_then(|file| file.take(CARD_FRONT_BYTES).read_to_string(&mut card))
        .is_err()
    {
        return Vec::new();
    }
    base_models_of_card(&card)
}

/// [`card_base_models`] over a card's text.
fn base_models_of_card(card: &str) -> Vec<String> {
    let mut lines = card.lines();
    if lines.next().map(str::trim_end) != Some("---") {
        return Vec::new();
    }
    let front: Vec<&str> = lines.take_while(|line| line.trim_end() != "---").collect();
    let plain = |id: &str| {
        let id = id.trim().trim_matches(|c| c == '"' || c == '\'');
        let mut parts = id.split('/');
        let well_formed = matches!((parts.next(), parts.next(), parts.next()), (Some(owner), Some(name), None)
            if [owner, name].iter().all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))));
        well_formed.then(|| id.to_owned())
    };
    let Some(at) = front
        .iter()
        .position(|line| line.starts_with("base_model:"))
    else {
        return Vec::new();
    };
    let inline = front[at]["base_model:".len()..].trim();
    if !inline.is_empty() {
        return plain(inline).into_iter().collect();
    }
    front[at + 1..]
        .iter()
        .map_while(|line| line.trim_start().strip_prefix("- "))
        .filter_map(plain)
        .take(CARD_BASE_MODELS)
        .collect()
}

fn read_file(directory: &Path, name: &str) -> Result<Vec<u8>, ReleaseError> {
    let path = directory.join(name);
    std::fs::read(&path).map_err(|error| ReleaseError::Io(path, error))
}

/// The release file whose `suppress_tokens` names the words its picks never answer.
const GENERATION_CONFIG: &str = "generation_config.json";

/// **The words a release's picks never answer** (ABI 85, ADR-0013 amendment of 2026-12-17): `generation_config.json`'s
/// `suppress_tokens`, written under [`crate::recognise::SUPPRESS_TOKENS_KEY`] as `llama.cpp`'s converter writes the
/// key, and the file answered as a source of the content identity where it names any. A release without the file, or
/// whose file names no such list, suppresses nothing and keeps its identity; a list that is not of integers is refused by
/// name, and an integer below zero or past 32 bits is dropped, as recognition drops it from a file's key.
fn release_suppressed_tokens(
    directory: &Path,
    metadata: &mut Metadata,
) -> Result<Option<(&'static str, Vec<u8>)>, ReleaseError> {
    if !directory.join(GENERATION_CONFIG).is_file() {
        return Ok(None);
    }
    let bytes = read_file(directory, GENERATION_CONFIG)?;
    let value = json_of(&bytes, GENERATION_CONFIG)?;
    let listed = match member(object(&value, GENERATION_CONFIG)?, "suppress_tokens") {
        None | Some(JsonValue::Null) => return Ok(None),
        Some(listed) => listed
            .as_array()
            .ok_or_else(|| refused("generation_config.json's `suppress_tokens` is not an array"))?,
    };
    // an id is any integer, signed as a release may write it (`[-1, 7]`); one below zero or past 32 bits is no token and
    // is dropped, and the rest ascend once, as recognition reads a file's key (`recognise::suppressed_tokens`)
    let mut ids = Vec::with_capacity(listed.len());
    for id in listed {
        let word = signed_integer(id).ok_or_else(|| {
            refused("generation_config.json's `suppress_tokens` holds a word that is no integer")
        })?;
        if let Ok(word) = i32::try_from(word)
            && word >= 0
        {
            ids.push(word);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    if ids.is_empty() {
        return Ok(None);
    }
    metadata.array(
        crate::recognise::SUPPRESS_TOKENS_KEY,
        ValueType::Int32,
        MetadataArray::Int32(ids),
    );
    Ok(Some((GENERATION_CONFIG, bytes)))
}

/// A JSON integer, signed or not (`-1`, `7`), its magnitude saturated past 64 bits (such a number is no token either);
/// `None` for anything else (a fraction, an exponent, text).
fn signed_integer(value: &JsonValue) -> Option<i128> {
    let JsonValue::Number(number) = value else {
        return None;
    };
    let lexeme = number.lexeme();
    let (negative, digits) = lexeme
        .strip_prefix('-')
        .map_or((false, lexeme), |digits| (true, digits));
    if digits.is_empty()
        || !digits.bytes().all(|byte| byte.is_ascii_digit())
        || (digits.len() > 1 && digits.starts_with('0'))
    {
        return None;
    }
    let magnitude = digits
        .parse::<u64>()
        .map_or(i128::from(u64::MAX) + 1, i128::from);
    Some(if negative { -magnitude } else { magnitude })
}

fn json_of(bytes: &[u8], file: &'static str) -> Result<JsonValue, ReleaseError> {
    parse(bytes).map_err(|error| ReleaseError::Json(file, error))
}

fn object<'a>(value: &'a JsonValue, what: &str) -> Result<&'a [(String, JsonValue)], ReleaseError> {
    value
        .as_object()
        .ok_or_else(|| refused(format!("{what} is not an object")))
}

fn unsigned_of(members: &[(String, JsonValue)], key: &str) -> Result<Option<u64>, ReleaseError> {
    match member(members, key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(value) => value
            .as_unsigned()
            .ok()
            .flatten()
            .map(Some)
            .ok_or_else(|| refused(format!("config.json's `{key}` is not an unsigned integer"))),
    }
}

fn required_unsigned(members: &[(String, JsonValue)], key: &str) -> Result<u64, ReleaseError> {
    unsigned_of(members, key)?.ok_or_else(|| refused(format!("config.json declares no `{key}`")))
}

fn float_of(members: &[(String, JsonValue)], key: &str) -> Result<Option<f64>, ReleaseError> {
    match member(members, key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(number)) => number
            .lexeme()
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())
            .map(Some)
            .ok_or_else(|| refused(format!("config.json's `{key}` is not a finite number"))),
        Some(_) => Err(refused(format!("config.json's `{key}` is not a number"))),
    }
}

fn required_float(members: &[(String, JsonValue)], key: &str) -> Result<f64, ReleaseError> {
    float_of(members, key)?.ok_or_else(|| refused(format!("config.json declares no `{key}`")))
}

fn text_of<'a>(members: &'a [(String, JsonValue)], key: &str) -> Option<&'a str> {
    member(members, key).and_then(JsonValue::as_text)
}

fn narrow(value: u64, key: &str) -> Result<u32, ReleaseError> {
    u32::try_from(value).map_err(|_| refused(format!("config.json's `{key}` is past 32 bits")))
}

/// The document's metadata under construction: its entries and the arrays they declare.
#[derive(Default)]
struct Metadata {
    entries: Vec<MetadataEntry>,
    arrays: Vec<(String, MetadataArray)>,
}

impl Metadata {
    fn scalar(&mut self, key: &str, value_type: ValueType, value: MetadataValue) {
        self.entries.push(MetadataEntry {
            key: key.to_owned(),
            value_type,
            value,
        });
    }
    fn unsigned(&mut self, key: &str, value: u32) {
        self.scalar(
            key,
            ValueType::Uint32,
            MetadataValue::Unsigned(u64::from(value)),
        );
    }
    fn float(&mut self, key: &str, value: f64) {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "GGUF stores these keys as f32, as llama.cpp's converter writes them"
        )]
        let value = value as f32;
        self.scalar(
            key,
            ValueType::Float32,
            MetadataValue::Float32Bits(value.to_bits()),
        );
    }
    fn text(&mut self, key: &str, value: &str) {
        self.scalar(
            key,
            ValueType::String,
            MetadataValue::String(value.to_owned()),
        );
    }
    fn flag(&mut self, key: &str, value: bool) {
        self.scalar(key, ValueType::Bool, MetadataValue::Bool(value));
    }
    fn array(&mut self, key: &str, element_type: ValueType, array: MetadataArray) {
        let elements = array_len(&array);
        self.scalar(
            key,
            ValueType::Array,
            MetadataValue::Array {
                element_type,
                elements,
            },
        );
        self.arrays.push((key.to_owned(), array));
    }
}

fn array_len(array: &MetadataArray) -> u64 {
    let length = match array {
        MetadataArray::Uint32(values) => values.len(),
        MetadataArray::Int32(values) => values.len(),
        MetadataArray::Float32(values) => values.len(),
        MetadataArray::Bool(values) => values.len(),
        MetadataArray::String(values) => values.len(),
        MetadataArray::Uint8(values) => values.len(),
        MetadataArray::Int8(values) => values.len(),
        MetadataArray::Uint16(values) => values.len(),
        MetadataArray::Int16(values) => values.len(),
        MetadataArray::Uint64(values) => values.len(),
        MetadataArray::Int64(values) => values.len(),
        MetadataArray::Float64(values) => values.len(),
        MetadataArray::Array(values) => values.len(),
    };
    length as u64
}

/// **Gemma 4's shape from its `config.json`**, under the keys `llama.cpp`'s converter writes (`Gemma4Model`), and the
/// rotary divisors of its full layers when they rotate a part of their head (`rope_type` `proportional`): one for each
/// rotated pair, 1e30 past them.
fn gemma4_metadata(
    text: &[(String, JsonValue)],
    metadata: &mut Metadata,
) -> Result<Option<Vec<u8>>, ReleaseError> {
    let blocks = required_unsigned(text, "num_hidden_layers")?;
    let blocks_usize =
        usize::try_from(blocks).map_err(|_| refused("config.json's layer count is too large"))?;
    let layer_types = member(text, "layer_types")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| refused("config.json declares no `layer_types`"))?;
    if layer_types.len() != blocks_usize {
        return Err(refused(format!(
            "config.json declares {} layer types for {blocks} layers",
            layer_types.len()
        )));
    }
    let sliding = layer_types
        .iter()
        .map(|kind| match kind.as_text() {
            Some("sliding_attention") => Ok(true),
            Some("full_attention") => Ok(false),
            _ => Err(refused(format!(
                "config.json's layer type {kind:?} is neither `sliding_attention` nor `full_attention`"
            ))),
        })
        .collect::<Result<Vec<bool>, ReleaseError>>()?;
    let shared = unsigned_of(text, "num_kv_shared_layers")?.unwrap_or(0);
    let head_swa = required_unsigned(text, "head_dim")?;
    let head_full = unsigned_of(text, "global_head_dim")?.unwrap_or(head_swa);
    let kv_swa = required_unsigned(text, "num_key_value_heads")?;
    let kv_full = unsigned_of(text, "num_global_key_value_heads")?.unwrap_or(kv_swa);
    let feed_forward = required_unsigned(text, "intermediate_size")?;
    let double_wide = matches!(
        member(text, "use_double_wide_mlp"),
        Some(JsonValue::Bool(true))
    );
    let parameters = member(text, "rope_parameters")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| refused("config.json declares no `rope_parameters`"))?;
    let full_rope = member(parameters, "full_attention")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| refused("config.json's `rope_parameters` has no `full_attention`"))?;
    let sliding_rope = member(parameters, "sliding_attention")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| refused("config.json's `rope_parameters` has no `sliding_attention`"))?;
    let partial_swa = float_of(sliding_rope, "partial_rotary_factor")?.unwrap_or(1.0);
    if text_of(sliding_rope, "rope_type").is_some_and(|kind| kind != "default") {
        return Err(refused(
            "config.json's sliding layers rotate by a rope type other than `default`",
        ));
    }

    let key = |suffix: &str| format!("gemma4.{suffix}");
    metadata.text("general.architecture", "gemma4");
    metadata.unsigned(&key("block_count"), narrow(blocks, "num_hidden_layers")?);
    metadata.unsigned(
        &key("context_length"),
        narrow(
            required_unsigned(text, "max_position_embeddings")?,
            "max_position_embeddings",
        )?,
    );
    metadata.unsigned(
        &key("embedding_length"),
        narrow(required_unsigned(text, "hidden_size")?, "hidden_size")?,
    );
    let feed_forward = narrow(feed_forward, "intermediate_size")?;
    if double_wide {
        let first_shared = blocks.saturating_sub(shared);
        let widths = (0..blocks)
            .map(|layer| {
                if layer < first_shared {
                    feed_forward
                } else {
                    feed_forward * 2
                }
            })
            .collect();
        metadata.array(
            &key("feed_forward_length"),
            ValueType::Uint32,
            MetadataArray::Uint32(widths),
        );
    } else {
        metadata.unsigned(&key("feed_forward_length"), feed_forward);
    }
    metadata.unsigned(
        &key("attention.head_count"),
        narrow(
            required_unsigned(text, "num_attention_heads")?,
            "num_attention_heads",
        )?,
    );
    let (kv_swa, kv_full) = (
        narrow(kv_swa, "num_key_value_heads")?,
        narrow(kv_full, "num_global_key_value_heads")?,
    );
    metadata.array(
        &key("attention.head_count_kv"),
        ValueType::Uint32,
        MetadataArray::Uint32(
            sliding
                .iter()
                .map(|swa| if *swa { kv_swa } else { kv_full })
                .collect(),
        ),
    );
    metadata.float(
        &key("rope.freq_base"),
        required_float(full_rope, "rope_theta")?,
    );
    metadata.float(
        &key("rope.freq_base_swa"),
        required_float(sliding_rope, "rope_theta")?,
    );
    metadata.float(
        &key("attention.layer_norm_rms_epsilon"),
        required_float(text, "rms_norm_eps")?,
    );
    let (head_full, head_swa) = (
        narrow(head_full, "global_head_dim")?,
        narrow(head_swa, "head_dim")?,
    );
    metadata.unsigned(&key("attention.key_length"), head_full);
    metadata.unsigned(&key("attention.value_length"), head_full);
    if let Some(cap) = float_of(text, "final_logit_softcapping")? {
        metadata.float(&key("final_logit_softcapping"), cap);
    }
    metadata.unsigned(
        &key("attention.sliding_window"),
        narrow(required_unsigned(text, "sliding_window")?, "sliding_window")?,
    );
    metadata.unsigned(
        &key("attention.shared_kv_layers"),
        narrow(shared, "num_kv_shared_layers")?,
    );
    metadata.unsigned(
        &key("embedding_length_per_layer_input"),
        narrow(
            unsigned_of(text, "hidden_size_per_layer_input")?.unwrap_or(0),
            "hidden_size_per_layer_input",
        )?,
    );
    metadata.array(
        &key("attention.sliding_window_pattern"),
        ValueType::Bool,
        MetadataArray::Bool(sliding),
    );
    metadata.unsigned(&key("attention.key_length_swa"), head_swa);
    metadata.unsigned(&key("attention.value_length_swa"), head_swa);
    metadata.unsigned(&key("rope.dimension_count"), head_full);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "llama.cpp's int(head_dim * partial_rotary_factor) of a factor in (0, 1]"
    )]
    let rotated_swa = (f64::from(head_swa) * partial_swa) as u32;
    metadata.unsigned(&key("rope.dimension_count_swa"), rotated_swa);

    match text_of(full_rope, "rope_type") {
        Some("proportional") => {
            let factor = required_float(full_rope, "partial_rotary_factor")?;
            if !(factor > 0.0 && factor <= 1.0) {
                return Err(refused(
                    "config.json's full layers rotate a part of their head outside (0, 1]",
                ));
            }
            let pairs = head_full / 2;
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "llama.cpp's int(head_dim * partial_rotary_factor / 2) of a factor in (0, 1]"
            )]
            let rotated = (f64::from(head_full) * factor / 2.0) as u32;
            let bytes = (0..pairs)
                .flat_map(|pair| {
                    let divisor: f32 = if pair < rotated { 1.0 } else { 1e30 };
                    divisor.to_le_bytes()
                })
                .collect();
            Ok(Some(bytes))
        }
        None | Some("default") => Ok(None),
        Some(other) => Err(refused(format!(
            "config.json's full layers rotate by the rope type `{other}`, which no engine computes"
        ))),
    }
}

/// **A rank-merged SentencePiece tokenizer from `tokenizer.json`** (Gemma 4's, VoxCPM2's), under the keys and by the
/// rule `llama.cpp`'s converter writes them (`Gemma4Model.set_vocab` over `LlamaHfVocab`): every token by id with the
/// score -1000; a `<0xNN>` token a byte, a special added token control, the `visible` tokens user-defined, every other
/// normal; the merges as `left right`; the special ids by `tokenizer_config.json`'s spellings; a space prefix where the
/// file's normalizer prepends U+2581 (VoxCPM2's `Prepend`, none in Gemma 4's); a beginning token added.
fn gemma4_tokenizer(
    tokenizer: &[u8],
    tokenizer_config: &[u8],
    chat_template: Option<String>,
    visible: &[&str],
    metadata: &mut Metadata,
) -> Result<(), ReleaseError> {
    let document = json_of(tokenizer, "tokenizer.json")?;
    let members = object(&document, "tokenizer.json")?;
    let space_prefix = member(members, "normalizer").is_some_and(prepends_a_metaspace);
    let model = member(members, "model")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| refused("tokenizer.json declares no `model`"))?;
    if text_of(model, "type") != Some("BPE") {
        return Err(refused("tokenizer.json's model is not BPE"));
    }
    let vocabulary = member(model, "vocab")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| refused("tokenizer.json declares no `model.vocab`"))?;
    let mut tokens: Vec<Option<&str>> = vec![None; vocabulary.len()];
    for (text, id) in vocabulary {
        let id = id
            .as_unsigned()
            .ok()
            .flatten()
            .and_then(|id| usize::try_from(id).ok())
            .ok_or_else(|| refused(format!("tokenizer.json's token {text:?} has no id")))?;
        let slot = tokens
            .get_mut(id)
            .ok_or_else(|| refused(format!("tokenizer.json's id {id} is past its vocabulary")))?;
        if slot.replace(text.as_str()).is_some() {
            return Err(refused(format!("tokenizer.json spells id {id} twice")));
        }
    }
    let mut tokens = tokens
        .into_iter()
        .enumerate()
        .map(|(id, token)| {
            token.ok_or_else(|| refused(format!("tokenizer.json spells no id {id}")))
        })
        .collect::<Result<Vec<&str>, ReleaseError>>()?;
    let added = member(members, "added_tokens")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| refused("tokenizer.json declares no `added_tokens`"))?;
    // an added token past the vocabulary (VoxCPM2's eight markers) takes the next id, in id order
    let mut past: Vec<(u64, &str)> = Vec::new();
    for token in added {
        let token = object(token, "an added token")?;
        let id = unsigned_of(token, "id")?.ok_or_else(|| refused("an added token has no id"))?;
        if id >= tokens.len() as u64 {
            past.push((id, text_of(token, "content").unwrap_or_default()));
        }
    }
    past.sort_unstable();
    for (id, content) in past {
        if id != tokens.len() as u64 {
            return Err(refused(format!(
                "tokenizer.json's added token {content:?} (id {id}) leaves a gap past its vocabulary"
            )));
        }
        tokens.push(content);
    }
    let mut special = std::collections::BTreeSet::new();
    for token in added {
        let token = object(token, "an added token")?;
        let id = unsigned_of(token, "id")?.ok_or_else(|| refused("an added token has no id"))?;
        let content = text_of(token, "content").unwrap_or_default();
        let at = usize::try_from(id).ok().and_then(|id| tokens.get(id));
        if at != Some(&content) {
            return Err(refused(format!(
                "tokenizer.json's added token {content:?} (id {id}) is not its vocabulary's spelling"
            )));
        }
        if matches!(member(token, "special"), Some(JsonValue::Bool(true))) {
            special.insert(id);
        }
    }
    let types = tokens
        .iter()
        .enumerate()
        .map(|(id, token)| {
            let bytes = token.as_bytes();
            if visible.contains(token) {
                TOKEN_USER_DEFINED
            } else if bytes.len() == 6
                && bytes.starts_with(b"<0x")
                && bytes.ends_with(b">")
                && bytes
                    .get(3..5)
                    .is_some_and(|hex| hex.iter().all(u8::is_ascii_hexdigit))
            {
                TOKEN_BYTE
            } else if special.contains(&(id as u64)) {
                TOKEN_CONTROL
            } else {
                TOKEN_NORMAL
            }
        })
        .collect::<Vec<i32>>();
    let merges = member(model, "merges")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| refused("tokenizer.json declares no `model.merges`"))?
        .iter()
        .map(|merge| match merge {
            JsonValue::Text(text) => Ok(text.clone().into_bytes().into_boxed_slice()),
            JsonValue::Array(pair) => match pair.as_slice() {
                [JsonValue::Text(left), JsonValue::Text(right)] => {
                    Ok(format!("{left} {right}").into_bytes().into_boxed_slice())
                }
                _ => Err(refused("tokenizer.json holds a merge that is not a pair")),
            },
            _ => Err(refused("tokenizer.json holds a merge that is not a pair")),
        })
        .collect::<Result<Vec<_>, ReleaseError>>()?;

    let configuration = json_of(tokenizer_config, "tokenizer_config.json")?;
    let configuration = object(&configuration, "tokenizer_config.json")?;
    let id_of = |key: &str| -> Result<Option<u32>, ReleaseError> {
        let Some(spelling) = text_of(configuration, key) else {
            return Ok(None);
        };
        let id = tokens
            .iter()
            .position(|token| *token == spelling)
            .ok_or_else(|| {
                refused(format!(
                    "tokenizer_config.json's `{key}` {spelling:?} is no token of tokenizer.json"
                ))
            })?;
        Ok(Some(
            u32::try_from(id).map_err(|_| refused("a token id past 32 bits"))?,
        ))
    };
    let chat_template = match chat_template {
        Some(template) => Some(template),
        None => text_of(configuration, "chat_template").map(str::to_owned),
    };

    metadata.text("tokenizer.ggml.model", "gemma4");
    metadata.array(
        "tokenizer.ggml.tokens",
        ValueType::String,
        MetadataArray::String(
            tokens
                .iter()
                .map(|token| token.as_bytes().to_vec().into_boxed_slice())
                .collect(),
        ),
    );
    metadata.array(
        "tokenizer.ggml.scores",
        ValueType::Float32,
        MetadataArray::Float32(vec![-1000.0; tokens.len()]),
    );
    metadata.array(
        "tokenizer.ggml.token_type",
        ValueType::Int32,
        MetadataArray::Int32(types),
    );
    metadata.array(
        "tokenizer.ggml.merges",
        ValueType::String,
        MetadataArray::String(merges),
    );
    for (key, field) in [
        ("tokenizer.ggml.bos_token_id", "bos_token"),
        ("tokenizer.ggml.eos_token_id", "eos_token"),
        ("tokenizer.ggml.unknown_token_id", "unk_token"),
        ("tokenizer.ggml.padding_token_id", "pad_token"),
        ("tokenizer.ggml.mask_token_id", "mask_token"),
    ] {
        if let Some(id) = id_of(field)? {
            metadata.unsigned(key, id);
        }
    }
    if let Some(template) = chat_template {
        metadata.text("tokenizer.chat_template", &template);
    }
    metadata.flag("tokenizer.ggml.add_space_prefix", space_prefix);
    metadata.flag("tokenizer.ggml.add_bos_token", true);
    Ok(())
}

/// Whether a `tokenizer.json` normalizer prepends U+2581: a `Prepend` step of it, alone or in its `Sequence`.
fn prepends_a_metaspace(normalizer: &JsonValue) -> bool {
    let Some(members) = normalizer.as_object() else {
        return false;
    };
    match text_of(members, "type") {
        Some("Prepend") => text_of(members, "prepend") == Some("\u{2581}"),
        Some("Sequence") => member(members, "normalizers")
            .and_then(JsonValue::as_array)
            .is_some_and(|steps| steps.iter().any(prepends_a_metaspace)),
        _ => false,
    }
}

/// **A rank-merged SentencePiece `tokenizer.json` alone** (VoxCPM2's, ADR-0071), as the document a model's tokenizer is
/// built from: the keys [`read_release`] writes for Gemma 4's, its space prefix the file's own normalizer's, no
/// user-defined tokens, no tensor; the digest is SHA-256 over the two files.
///
/// # Errors
///
/// A file that is not a BPE `tokenizer.json`, and a special spelling of `tokenizer_config.json` it does not hold.
pub fn read_rank_merged_tokenizer(
    tokenizer: &[u8],
    tokenizer_config: &[u8],
) -> Result<GgufDocument, ReleaseError> {
    let mut metadata = Metadata::default();
    gemma4_tokenizer(tokenizer, tokenizer_config, None, &[], &mut metadata)?;
    let mut content = Sha256::new();
    for (name, bytes) in [
        ("tokenizer.json", tokenizer),
        ("tokenizer_config.json", tokenizer_config),
    ] {
        content.update(name.as_bytes());
        content.update(Sha256::digest(bytes));
    }
    Ok(GgufDocument::of_release(
        0,
        content.finalize().into(),
        (Vec::new(), Vec::new()),
        metadata.entries,
        metadata.arrays,
        Vec::new(),
    ))
}

/// **A four-bit release's tensor (after its prefix) as a code or a scale tensor**: `(stem, true)` for a scale tensor
/// (`<stem>_scale` stored as the kind's scale type), `(name, false)` for a `U8` code tensor, `None` for any other. The
/// scale is asked first: Quark's MXFP4 stores its E8M0 scales as `U8` too, so a `U8` tensor is a code only where its
/// name is not a scale's.
fn four_bit_part_of(
    kind: FourBit,
    published: &str,
    dtype: SafetensorsDtype,
) -> Option<(&str, bool)> {
    if dtype == kind.scale_dtype()
        && let Some(stem) = published.strip_suffix("_scale")
    {
        return Some((stem, true));
    }
    (dtype == SafetensorsDtype::U8).then_some((published, false))
}

/// The GGUF name of a Gemma 4 text tensor (after its prefix), or `None` for a name the family does not hold.
fn gemma4_gguf_name(published: &str) -> Option<String> {
    let (stem, companion) = match published.rsplit_once('.') {
        Some((stem, "scales")) => (format!("{stem}.weight"), Some("scales")),
        Some((stem, "biases")) => (format!("{stem}.weight"), Some("biases")),
        _ => (published.to_owned(), None),
    };
    let named = if let Some(rest) = stem.strip_prefix("layers.") {
        let (layer, part) = rest.split_once('.')?;
        let layer = layer.parse::<usize>().ok()?;
        let (_, gguf) = GEMMA_LAYER_NAMES.iter().find(|(name, _)| *name == part)?;
        format!("blk.{layer}.{gguf}")
    } else {
        let (_, gguf) = GEMMA_GLOBAL_NAMES.iter().find(|(name, _)| *name == stem)?;
        (*gguf).to_owned()
    };
    match companion {
        None => Some(named),
        Some(part) => Some(format!("{}.{part}", named.strip_suffix(".weight")?)),
    }
}

/// **Whether `gguf` is a key or value projection or a key norm (or a plane of one) of a layer from `first_shared` on**,
/// which reads an earlier layer's keys and values and has none of its own to compute.
fn reads_shared_keys(gguf: &str, first_shared: u64) -> bool {
    let Some((layer, part)) = gguf
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
    else {
        return false;
    };
    layer
        .parse::<u64>()
        .is_ok_and(|layer| layer >= first_shared)
        && ["attn_k.", "attn_v.", "attn_k_norm."]
            .iter()
            .any(|kind| part.starts_with(kind))
}

/// A shard tensor's GGUF type: its safetensors type, an MLX code word read as the same 32 bits.
fn type_of(dtype: SafetensorsDtype) -> Option<QuantizationType> {
    match dtype {
        SafetensorsDtype::U32 | SafetensorsDtype::I32 => Some(QuantizationType::I32),
        SafetensorsDtype::Bf16 => Some(QuantizationType::Bf16),
        SafetensorsDtype::F16 => Some(QuantizationType::F16),
        SafetensorsDtype::F32 => Some(QuantizationType::F32),
        _ => None,
    }
}

/// One tensor of the document before its place in the stream.
struct Placed {
    name: String,
    dimensions: Vec<u64>,
    quantization: QuantizationType,
    length: u64,
    backing: Backing,
}

/// The shard files a release names: its index's members, or its one `model.safetensors`.
fn shard_names(directory: &Path) -> Result<Vec<(String, Vec<String>)>, ReleaseError> {
    let index_path = directory.join("model.safetensors.index.json");
    if !index_path.is_file() {
        return Ok(vec![("model.safetensors".to_owned(), Vec::new())]);
    }
    let index = json_of(
        &read_file(directory, "model.safetensors.index.json")?,
        "model.safetensors.index.json",
    )?;
    let map = member(
        object(&index, "model.safetensors.index.json")?,
        "weight_map",
    )
    .and_then(JsonValue::as_object)
    .ok_or_else(|| refused("model.safetensors.index.json declares no `weight_map`"))?;
    let mut shards: Vec<(String, Vec<String>)> = Vec::new();
    for (tensor, shard) in map {
        let shard = shard
            .as_text()
            .ok_or_else(|| refused(format!("the index places {tensor} in no file")))?;
        if shard.contains('/') || shard.contains('\\') || shard.starts_with('.') {
            return Err(refused(format!(
                "the index places {tensor} in {shard:?}, outside the release directory"
            )));
        }
        match shards.iter_mut().find(|(name, _)| name == shard) {
            Some((_, names)) => names.push(tensor.clone()),
            None => shards.push((shard.to_owned(), vec![tensor.clone()])),
        }
    }
    shards.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(shards)
}

/// **Reads a release directory as a model's document and the bytes it is served from.**
///
/// # Errors
///
/// The first file that cannot be read, or the first thing the door does not read, by name.
pub fn read_release(directory: &Path) -> Result<(GgufDocument, ReleaseFiles), ReleaseError> {
    if nemochonk::is_release(directory)? {
        return nemochonk::read(directory);
    }
    let parts = release_parts(directory)?;
    let ReleaseParts {
        sources,
        metadata,
        tensors,
        files,
    } = parts;
    let hashed = hash_tensors(&files, &tensors)?;
    let mut content = Sha256::new();
    content.update(b"tentaforge safetensors release\0");
    for (name, bytes) in &sources {
        content.update(name.as_bytes());
        content.update((bytes.len() as u64).to_le_bytes());
        content.update(Sha256::digest(bytes));
    }
    for (tensor, digest) in tensors.iter().zip(&hashed.0) {
        content.update(tensor.name.as_bytes());
        content.update((tensor.quantization as u32).to_le_bytes());
        for dimension in &tensor.dimensions {
            content.update(dimension.to_le_bytes());
        }
        content.update(tensor.byte_len.to_le_bytes());
        content.update(digest);
    }
    let document = GgufDocument::of_release(
        files.total,
        content.finalize().into(),
        hashed,
        metadata.entries,
        metadata.arrays,
        tensors,
    );
    Ok((document, files))
}

/// **A release directory's tokenizer alone**, as the document [`read_release`] gives it holds it: the keys the
/// tiktoken road reads from `tiktoken.model`, `tokenizer_config.json` and `config.json`'s `vocab_size`, or those of
/// NemoChonk Nano's `tekken.json`, no tensor and no shard read; the digest is SHA-256 over the files it read. For a check of the vocabulary that needs no weight
/// (the tokenizer's differential tests against the release's own encoder).
///
/// # Errors
///
/// A directory with no rank file, and every refusal of the tiktoken road.
pub fn read_release_tokenizer(directory: &Path) -> Result<GgufDocument, ReleaseError> {
    if nemochonk::is_release(directory)? {
        let (metadata, bytes) = nemochonk::tokenizer(directory)?;
        return Ok(GgufDocument::of_release(
            0,
            Sha256::digest(&bytes).into(),
            (Vec::new(), Vec::new()),
            metadata.entries,
            metadata.arrays,
            Vec::new(),
        ));
    }
    let config_bytes = read_file(directory, "config.json")?;
    let config = json_of(&config_bytes, "config.json")?;
    let config = object(&config, "config.json")?;
    let text = match member(config, "text_config") {
        Some(text) => object(text, "config.json's `text_config`")?,
        None => config,
    };
    if !directory.join(tiktoken::RANK_FILE).is_file() {
        return Err(refused(format!(
            "the release ships no {}; only the tiktoken road is read alone",
            tiktoken::RANK_FILE
        )));
    }
    let mut metadata = Metadata::default();
    let sources = tiktoken::tiktoken_tokenizer(
        directory,
        required_unsigned(text, "vocab_size")?,
        &mut metadata,
    )?;
    let mut content = Sha256::new();
    for (name, bytes) in &sources {
        content.update(name.as_bytes());
        content.update(Sha256::digest(bytes));
    }
    Ok(GgufDocument::of_release(
        0,
        content.finalize().into(),
        (Vec::new(), Vec::new()),
        metadata.entries,
        metadata.arrays,
        Vec::new(),
    ))
}

/// **A release directory's header**: its metadata and tensor directory as [`read_release`] gives them, no tensor's
/// bytes read, for the decisions taken before admission (a model's class, its drafter, its prompt pass).
///
/// # Errors
///
/// As [`read_release`], but for the bytes it does not read.
pub fn read_release_header(directory: &Path) -> Result<GgufHeader, ReleaseError> {
    open_release(directory).map(|(header, _)| header)
}

/// **A release directory's header and the bytes it is served from**, as [`read_release`] gives them but with no tensor
/// hashed: for a reader of tensors by name (a model's oracle, a test), never for an admission, which takes the release's
/// identity from [`read_release`].
///
/// # Errors
///
/// As [`read_release`], but for the hashing it does not do.
pub fn open_release(directory: &Path) -> Result<(GgufHeader, ReleaseFiles), ReleaseError> {
    if nemochonk::is_release(directory)? {
        return nemochonk::open(directory);
    }
    let parts = release_parts(directory)?;
    let header = header_of(parts.metadata, parts.tensors, &parts.files);
    Ok((header, parts.files))
}

fn header_of(
    metadata: Metadata,
    tensors: Vec<TensorDescriptor>,
    files: &ReleaseFiles,
) -> GgufHeader {
    GgufHeader {
        version: 3,
        file_len: files.total,
        data_offset: 0,
        metadata: metadata.entries,
        arrays: metadata.arrays,
        tensors,
    }
}

/// What a release directory holds before any tensor is hashed.
struct ReleaseParts {
    /// The non-tensor files the content identity covers, by name.
    sources: Vec<(&'static str, Vec<u8>)>,
    metadata: Metadata,
    tensors: Vec<TensorDescriptor>,
    files: ReleaseFiles,
}

fn release_parts(directory: &Path) -> Result<ReleaseParts, ReleaseError> {
    let config_bytes = read_file(directory, "config.json")?;
    let config = json_of(&config_bytes, "config.json")?;
    let config = object(&config, "config.json")?;
    // VoxCPM2 names its family by `architecture` and has no text model's `model_type`
    if text_of(config, "architecture") == Some(voxcpm2::ARCHITECTURE) {
        return voxcpm2::release_parts(directory, config_bytes, config);
    }
    let text = match member(config, "text_config") {
        Some(text) => object(text, "config.json's `text_config`")?,
        None => config,
    };
    let model_type = text_of(text, "model_type").unwrap_or_default();
    match model_type {
        gemma4 if gemma4_text_model(gemma4) => {}
        qwen4::TEXT_MODEL_TYPE => {
            return qwen4::release_parts(directory, config_bytes, config, text);
        }
        _ => {
            return Err(refused(format!(
                "config.json's text model is `{model_type}`; a release directory is read for Gemma 4 \
                 (`{}`), Qwen4 MoE (`{}`) and VoxCPM2",
                GEMMA4_TEXT_MODEL_TYPES.join("`, `"),
                qwen4::TEXT_MODEL_TYPE
            )));
        }
    }
    if let Some(quantization) = member(config, "quantization").and_then(JsonValue::as_object)
        && let Some(mode) = text_of(quantization, "mode")
        && mode != "affine"
    {
        return Err(refused(format!(
            "config.json quantizes in MLX's `{mode}` mode; only `affine` is read"
        )));
    }
    let four_bit = release_quantization(config)?;
    let mut metadata = Metadata::default();
    let rope_factors = gemma4_metadata(text, &mut metadata)?;
    if release_declares_fp8_cache(directory, config)? {
        metadata.text(RELEASE_KV_CACHE_KEY, RELEASE_KV_CACHE_FP8);
    }
    for (index, base) in card_base_models(directory).iter().enumerate() {
        metadata.text(
            &format!("general.base_model.{index}.repo_url"),
            &format!("https://huggingface.co/{base}"),
        );
    }
    let tokenizer_bytes = read_file(directory, "tokenizer.json")?;
    let tokenizer_config_bytes = read_file(directory, "tokenizer_config.json")?;
    let template_path = directory.join("chat_template.jinja");
    let template_bytes = if template_path.is_file() {
        Some(read_file(directory, "chat_template.jinja")?)
    } else {
        None
    };
    let chat_template = template_bytes
        .as_ref()
        .map(|bytes| {
            String::from_utf8(bytes.clone())
                .map_err(|_| refused("chat_template.jinja is not UTF-8"))
        })
        .transpose()?;
    gemma4_tokenizer(
        &tokenizer_bytes,
        &tokenizer_config_bytes,
        chat_template,
        &GEMMA4_VISIBLE_TOKENS,
        &mut metadata,
    )?;
    let generation = release_suppressed_tokens(directory, &mut metadata)?;

    // the layers that read an earlier layer's keys and values: a release may still carry their own key and value
    // projections and key norm, which nothing reads (`convert_hf_to_gguf.py` leaves them out); set aside as a tower's
    let first_shared = required_unsigned(text, "num_hidden_layers")?
        .saturating_sub(unsigned_of(text, "num_kv_shared_layers")?.unwrap_or(0));
    let mut shards = Vec::new();
    let mut placed = Vec::new();
    let mut towers = 0_usize;
    // a four-bit release's code and scale tensors, by the GGUF name of their matrix: shard, first byte, type, shape
    let mut four_bit_codes: Vec<(String, FourBitPart)> = Vec::new();
    let mut four_bit_scales: Vec<(String, FourBitPart)> = Vec::new();
    for (index, (name, listed)) in shard_names(directory)?.into_iter().enumerate() {
        let path = directory.join(&name);
        let (length, data_offset, tensors) =
            read_safetensors_directory(&path, SafetensorsLimits::default())
                .map_err(|error| ReleaseError::Safetensors(name.clone(), error))?;
        if !listed.is_empty() {
            let mut declared: Vec<&str> =
                tensors.iter().map(|tensor| tensor.name.as_str()).collect();
            let mut named: Vec<&str> = listed.iter().map(String::as_str).collect();
            declared.sort_unstable();
            named.sort_unstable();
            if declared != named {
                return Err(refused(format!(
                    "{name} does not hold exactly the tensors the index places in it"
                )));
            }
        }
        for tensor in &tensors {
            if gemma4_tower(&tensor.name) {
                towers += 1;
                continue;
            }
            let published = GEMMA4_TEXT_PREFIXES
                .iter()
                .find_map(|prefix| tensor.name.strip_prefix(prefix))
                .ok_or_else(|| {
                    refused(format!(
                        "{name} holds {}, neither a text tensor of Gemma 4 nor a tower's",
                        tensor.name
                    ))
                })?;
            if four_bit == Some(FourBit::Nvfp4)
                && let Some((stem, companion)) = [
                    (".weight_scale_2", "scale"),
                    (".input_scale", "input_scale"),
                ]
                .into_iter()
                .find_map(|(suffix, companion)| {
                    published.strip_suffix(suffix).map(|stem| (stem, companion))
                })
            {
                // a ModelOpt matrix's global scale and its activations' static one, each one `f32` multiplier, read
                // where it lies as its matrix's companion of shape `[1]`
                let matrix = gemma4_gguf_name(&format!("{stem}.weight"))
                    .and_then(|name| name.strip_suffix(".weight").map(str::to_owned))
                    .filter(|_| {
                        tensor.dtype == SafetensorsDtype::F32
                            && tensor.byte_len == 4
                            && tensor.shape.iter().product::<u64>() == 1
                    })
                    .ok_or_else(|| {
                        refused(format!(
                            "{} is no single f32 scale of a Gemma 4 text matrix",
                            tensor.name
                        ))
                    })?;
                placed.push(Placed {
                    name: format!("{matrix}.{companion}"),
                    dimensions: vec![1],
                    quantization: QuantizationType::F32,
                    length: 4,
                    backing: Backing::Shard {
                        shard: index,
                        offset: data_offset + tensor.relative_offset,
                    },
                });
                continue;
            }
            let four_bit_part = four_bit.and_then(|kind| {
                four_bit_part_of(kind, published, tensor.dtype).map(|(stem, scale)| {
                    let list = if scale {
                        &mut four_bit_scales
                    } else {
                        &mut four_bit_codes
                    };
                    (stem, list, kind)
                })
            });
            if let Some((stem, list, kind)) = four_bit_part {
                let gguf = gemma4_gguf_name(stem)
                    .filter(|_| stem.ends_with(".weight"))
                    .ok_or_else(|| {
                        refused(format!(
                            "{} is no {} code or scale tensor of Gemma 4's text model",
                            tensor.name,
                            kind.name()
                        ))
                    })?;
                list.push((
                    gguf,
                    FourBitPart {
                        at: (index, data_offset + tensor.relative_offset),
                        shape: tensor.shape.clone(),
                        dtype: tensor.dtype,
                        length: tensor.byte_len,
                        source: tensor.name.clone(),
                    },
                ));
                continue;
            }
            let gguf = gemma4_gguf_name(published).ok_or_else(|| {
                refused(format!(
                    "{} is no tensor of Gemma 4's text model",
                    tensor.name
                ))
            })?;
            if reads_shared_keys(&gguf, first_shared) {
                towers += 1;
                continue;
            }
            let quantization = type_of(tensor.dtype).ok_or_else(|| {
                refused(format!(
                    "{} is stored as {:?}, which no Gemma 4 tensor is",
                    tensor.name, tensor.dtype
                ))
            })?;
            placed.push(Placed {
                name: gguf,
                dimensions: tensor.shape.iter().rev().copied().collect(),
                quantization,
                length: tensor.byte_len,
                backing: Backing::Shard {
                    shard: index,
                    offset: data_offset + tensor.relative_offset,
                },
            });
        }
        let file = File::open(&path).map_err(|error| ReleaseError::Io(path.clone(), error))?;
        shards.push(Shard { path, file, length });
    }
    if let Some(kind) = four_bit {
        placed.extend(four_bit_matrices(kind, four_bit_codes, four_bit_scales)?);
    }
    if placed.is_empty() {
        return Err(refused(format!(
            "the release holds no text tensor ({towers} tower tensors)"
        )));
    }
    if let Some(bytes) = rope_factors {
        placed.push(Placed {
            name: "rope_freqs.weight".to_owned(),
            dimensions: vec![bytes.len() as u64 / 4],
            quantization: QuantizationType::F32,
            length: bytes.len() as u64,
            backing: Backing::Bytes(bytes.into_boxed_slice()),
        });
    }
    let (tensors, files) = lay_out(placed, shards);
    let mut sources = vec![
        ("config.json", config_bytes),
        ("tokenizer.json", tokenizer_bytes),
        ("tokenizer_config.json", tokenizer_config_bytes),
    ];
    if let Some(bytes) = template_bytes {
        sources.push(("chat_template.jinja", bytes));
    }
    sources.extend(generation);
    Ok(ReleaseParts {
        sources,
        metadata,
        tensors,
        files,
    })
}

/// **The document's tensors and the virtual stream they lie in**: globals first, then the blocks in order, each by name
/// (one order for every release of a layout), each at a 32-byte boundary.
fn lay_out(mut placed: Vec<Placed>, shards: Vec<Shard>) -> (Vec<TensorDescriptor>, ReleaseFiles) {
    placed.sort_by_key(|tensor| order_key(&tensor.name));
    let mut tensors = Vec::with_capacity(placed.len());
    let mut segments = Vec::with_capacity(placed.len());
    let mut at = 0_u64;
    for tensor in placed {
        at = at.next_multiple_of(SEGMENT_ALIGNMENT);
        tensors.push(TensorDescriptor {
            name: tensor.name,
            dimensions: tensor.dimensions,
            quantization: tensor.quantization,
            relative_offset: at,
            byte_len: tensor.length,
        });
        segments.push(Segment {
            start: at,
            length: tensor.length,
            backing: tensor.backing,
        });
        at += tensor.length;
    }
    (
        tensors,
        ReleaseFiles {
            shards,
            segments,
            total: at,
            nano: None,
        },
    )
}

/// One tensor of a four-bit matrix's pair: where it lies, its shape, type and length, and its published name.
struct FourBitPart {
    at: (usize, u64),
    shape: Vec<u64>,
    dtype: SafetensorsDtype,
    length: u64,
    source: String,
}

/// **The matrices of a four-bit release's code and scale pairs**, each one ggml tensor of `kind`
/// ([`Backing::FourBit`]): a code tensor `U8 [rows, columns / 2]` beside its scale tensor `[rows, columns / group]` of
/// the kind's scale type, `columns` whole ggml blocks. A tensor without its pair, or a pair of other shapes or types, is
/// refused by name.
fn four_bit_matrices(
    kind: FourBit,
    mut codes: Vec<(String, FourBitPart)>,
    mut scales: Vec<(String, FourBitPart)>,
) -> Result<Vec<Placed>, ReleaseError> {
    codes.sort_by(|left, right| left.0.cmp(&right.0));
    scales.sort_by(|left, right| left.0.cmp(&right.0));
    if codes.len() != scales.len()
        || codes
            .iter()
            .zip(&scales)
            .any(|(code, scale)| code.0 != scale.0)
    {
        let unpaired = codes
            .iter()
            .find(|code| !scales.iter().any(|scale| scale.0 == code.0))
            .or_else(|| {
                scales
                    .iter()
                    .find(|scale| !codes.iter().any(|code| code.0 == scale.0))
            })
            .map_or_else(String::new, |part| part.1.source.clone());
        return Err(refused(format!(
            "the {} tensor {unpaired} has no code or scale tensor beside it",
            kind.name()
        )));
    }
    let mut placed = Vec::with_capacity(codes.len());
    for ((name, code), (_, scale)) in codes.into_iter().zip(scales) {
        let [rows, half] = code.shape[..] else {
            return Err(refused(format!("{} is not a matrix", code.source)));
        };
        let columns = half * 2;
        let groups = columns / kind.group_elements();
        if columns == 0
            || !columns.is_multiple_of(kind.block_elements())
            || scale.shape != [rows, groups]
            || scale.dtype != kind.scale_dtype()
            || code.length != rows * half
            || scale.length != rows * groups
        {
            return Err(refused(format!(
                "{} ({:?}) and {} ({:?}, {:?}) are not the codes and scales of one {} matrix of whole blocks",
                code.source,
                code.shape,
                scale.source,
                scale.shape,
                scale.dtype,
                kind.name()
            )));
        }
        placed.push(Placed {
            name,
            dimensions: vec![columns, rows],
            quantization: kind.quantization(),
            length: rows * (columns / kind.block_elements()) * kind.block_bytes(),
            backing: Backing::FourBit {
                kind,
                codes: code.at,
                scales: scale.at,
            },
        });
    }
    Ok(placed)
}

/// A JSON member's text, or `None` where it is absent or not text.
fn text_at<'a>(object: &'a [(String, JsonValue)], key: &str) -> Option<&'a str> {
    member(object, key).and_then(JsonValue::as_text)
}

/// **The four-bit scheme `config.json` declares**: `None` where it declares no `quantization_config` or one that names
/// no method (MLX's); AMD's Quark MXFP4 ([`quark_mxfp4`]) or NVIDIA's ModelOpt NVFP4 ([`modelopt_nvfp4`]) where it
/// declares exactly the scheme the door reads; any other quantization refused by name.
fn release_quantization(config: &[(String, JsonValue)]) -> Result<Option<FourBit>, ReleaseError> {
    let Some(quantization) = member(config, "quantization_config") else {
        return Ok(None);
    };
    let quantization = object(quantization, "config.json's `quantization_config`")?;
    // MLX writes its own `quantization` beside a `quantization_config` that names no method (read above)
    match text_at(quantization, "quant_method") {
        None => Ok(None),
        Some("quark") => quark_mxfp4(quantization).map(|()| Some(FourBit::Mxfp4)),
        Some("modelopt") => modelopt_nvfp4(quantization).map(|()| Some(FourBit::Nvfp4)),
        Some(method) => Err(refused(format!(
            "config.json quantizes by `{method}`; a release directory is read as released, by MLX, by Quark's MXFP4 \
             or by ModelOpt's NVFP4"
        ))),
    }
}

/// **The header key a release's own cache declaration is written under** (ADR-0050 amendment of 2026-12-15): not an
/// architecture's key, so no layout digest reads it; [`RELEASE_KV_CACHE_FP8`] where the release declares an FP8 cache.
pub const RELEASE_KV_CACHE_KEY: &str = "tentaforge.release.kv_cache";

/// [`RELEASE_KV_CACHE_KEY`]'s value for a release calibrated for an E4M3 key/value cache.
pub const RELEASE_KV_CACHE_FP8: &str = "fp8_e4m3";

/// **Whether the release declares an FP8 key/value cache**: `config.json`'s `quantization_config.kv_cache_scheme` a static
/// 8-bit float (compressed-tensors' and ModelOpt's form), or `hf_quant_config.json`'s `quantization.kv_cache_quant_algo`
/// `FP8` (ModelOpt's). A release that names neither declares none; one that names another cache quantization is read as
/// declaring none (its served cache stays half precision).
fn release_declares_fp8_cache(
    directory: &Path,
    config: &[(String, JsonValue)],
) -> Result<bool, ReleaseError> {
    let scheme = member(config, "quantization_config")
        .and_then(JsonValue::as_object)
        .and_then(|quantization| member(quantization, "kv_cache_scheme"))
        .and_then(JsonValue::as_object);
    // a static scheme alone: `dynamic` absent or false (a dynamic one scales each step's cache, which the static cache
    // is not)
    if let Some(scheme) = scheme
        && member(scheme, "num_bits").and_then(|bits| bits.as_unsigned().ok().flatten()) == Some(8)
        && text_at(scheme, "type") == Some("float")
        && member(scheme, "dynamic").is_none_or(|dynamic| matches!(dynamic, JsonValue::Bool(false)))
    {
        return Ok(true);
    }
    if !directory.join("hf_quant_config.json").is_file() {
        return Ok(false);
    }
    let bytes = read_file(directory, "hf_quant_config.json")?;
    let quant = json_of(&bytes, "hf_quant_config.json")?;
    let quant = object(&quant, "hf_quant_config.json")?;
    Ok(member(quant, "quantization")
        .and_then(JsonValue::as_object)
        .and_then(|quantization| text_at(quantization, "kv_cache_quant_algo"))
        == Some("FP8"))
}

/// **NVIDIA's ModelOpt NVFP4 scheme, held** (see the module documentation): `quant_algo` `NVFP4`, one group of `Linear`
/// targets whose weights and activations are static four-bit floats a group of 16, and what it leaves out only the
/// head (tied to the word table), the towers and their projector, and whole attention blocks, which stay as released
/// (16 bits). The release's `kv_cache_scheme` names the cache it was calibrated for, read beside it into the header
/// ([`release_declares_fp8_cache`]): the served cache's default where the backend takes it, `--kv-cache` the operator's.
/// Anything else refused by name.
fn modelopt_nvfp4(quantization: &[(String, JsonValue)]) -> Result<(), ReleaseError> {
    let not_nvfp4 = |what: &str| {
        refused(format!(
            "config.json's ModelOpt quantization {what}; the door reads the `NVFP4` scheme (static FP4 weights and \
             activations a group of 16, E4M3 group scales, one global scale a matrix)"
        ))
    };
    if text_at(quantization, "quant_algo") != Some("NVFP4") {
        return Err(not_nvfp4("is not `NVFP4`"));
    }
    let groups = member(quantization, "config_groups")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| not_nvfp4("declares no `config_groups`"))?;
    let [(_, group)] = groups else {
        return Err(not_nvfp4("declares other than one group"));
    };
    let group = group
        .as_object()
        .ok_or_else(|| not_nvfp4("declares a group that is no object"))?;
    let spec = |key: &str| -> Result<(), ReleaseError> {
        let spec = member(group, key)
            .and_then(JsonValue::as_object)
            .ok_or_else(|| not_nvfp4(&format!("declares no `{key}`")))?;
        let unsigned = |name: &str| {
            member(spec, name)
                .map(|value| value.as_unsigned().ok().flatten())
                .unwrap_or_default()
        };
        if unsigned("num_bits") == Some(4)
            && text_at(spec, "type") == Some("float")
            && unsigned("group_size") == Some(16)
            && member(spec, "dynamic") == Some(&JsonValue::Bool(false))
        {
            Ok(())
        } else {
            Err(not_nvfp4(&format!("quantizes its {key} otherwise")))
        }
    };
    spec("weights")?;
    spec("input_activations")?;
    let targets = member(group, "targets")
        .and_then(JsonValue::as_array)
        .unwrap_or_default();
    if !matches!(targets, [target] if target.as_text() == Some("Linear")) {
        return Err(not_nvfp4("targets other than `Linear`"));
    }
    let ignored = member(quantization, "ignore")
        .and_then(JsonValue::as_array)
        .unwrap_or_default();
    for entry in ignored {
        let name = entry.as_text().unwrap_or_default();
        let attention = GEMMA4_TEXT_PREFIXES.iter().any(|prefix| {
            name.strip_prefix(prefix)
                .and_then(|rest| rest.strip_prefix("layers."))
                .and_then(|rest| rest.split_once('.'))
                .is_some_and(|(layer, rest)| layer.parse::<u32>().is_ok() && rest == "self_attn*")
        });
        let kept = attention
            || name == "lm_head"
            || GEMMA4_TOWER_PREFIXES
                .iter()
                .chain(&["model.multi_modal_projector.", "multi_modal_projector."])
                .any(|prefix| {
                    name.trim_end_matches('*')
                        .starts_with(prefix.trim_end_matches('.'))
                });
        if !kept {
            return Err(refused(format!(
                "config.json's ModelOpt quantization leaves `{name}` out; the door reads a text model whose feed-forward \
                 matrices are NVFP4 and whose attention blocks are whole as released"
            )));
        }
    }
    Ok(())
}

/// **AMD's Quark MXFP4 scheme, held** (see the module documentation): FP4 weights and dynamic FP4 activations a group
/// of 32 under an E8M0 scale, the even scale and ties to even, codes packed `reorder` as real quantized weights, no
/// per-layer exception, no quantized cache, and no text matrix left out; anything else refused by name.
fn quark_mxfp4(quantization: &[(String, JsonValue)]) -> Result<(), ReleaseError> {
    let not_mxfp4 = |what: &str| {
        refused(format!(
            "config.json's Quark quantization {what}; the door reads the `mxfp4` scheme (FP4 weights and dynamic FP4 \
             activations a group of 32, E8M0 scales)"
        ))
    };
    let global = member(quantization, "global_quant_config")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| not_mxfp4("declares no `global_quant_config`"))?;
    let spec = |key: &str, dynamic: bool| -> Result<(), ReleaseError> {
        let spec = member(global, key)
            .and_then(JsonValue::as_object)
            .ok_or_else(|| not_mxfp4(&format!("declares no `{key}`")))?;
        let group = member(spec, "group_size")
            .map(|value| value.as_unsigned().ok().flatten())
            .unwrap_or_default();
        let holds = text_at(spec, "dtype") == Some("fp4")
            && group == Some(MXFP4_BLOCK_ELEMENTS)
            && text_at(spec, "qscheme") == Some("per_group")
            && text_at(spec, "scale_format") == Some("e8m0")
            && text_at(spec, "scale_calculation_mode") == Some("even")
            && text_at(spec, "round_method") == Some("half_even")
            && member(spec, "is_dynamic") == Some(&JsonValue::Bool(dynamic));
        if holds {
            Ok(())
        } else {
            Err(not_mxfp4(&format!("quantizes its {key} otherwise")))
        }
    };
    spec("weight", false)?;
    spec("input_tensors", true)?;
    if !matches!(
        member(global, "output_tensors"),
        None | Some(JsonValue::Null)
    ) {
        return Err(not_mxfp4("quantizes its outputs"));
    }
    let export = member(quantization, "export")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| not_mxfp4("declares no `export`"))?;
    if text_at(export, "pack_method") != Some("reorder")
        || text_at(export, "weight_format") != Some("real_quantized")
    {
        return Err(not_mxfp4(
            "packs its codes otherwise than `reorder` real quantized",
        ));
    }
    let empty = |key: &str| {
        member(quantization, key).is_none_or(|value| {
            matches!(value, JsonValue::Null)
                || value.as_object().is_some_and(<[_]>::is_empty)
                || value.as_array().is_some_and(<[_]>::is_empty)
        })
    };
    if ![
        "layer_quant_config",
        "layer_type_quant_config",
        "kv_cache_quant_config",
    ]
    .into_iter()
    .all(empty)
        || !matches!(
            member(quantization, "softmax_quant_spec"),
            None | Some(JsonValue::Null)
        )
    {
        return Err(not_mxfp4(
            "names a layer, a layer type, the cache or the softmax of its own",
        ));
    }
    // what the export leaves unquantized: the towers, their projector and the head (tied to the word table)
    let excluded = member(quantization, "exclude")
        .and_then(JsonValue::as_array)
        .unwrap_or_default();
    for entry in excluded {
        let name = entry.as_text().unwrap_or_default();
        let kept = name == "lm_head"
            || GEMMA4_TOWER_PREFIXES
                .iter()
                .chain(&["model.multi_modal_projector.", "multi_modal_projector."])
                .any(|prefix| name.starts_with(prefix));
        if !kept {
            return Err(refused(format!(
                "config.json's Quark quantization leaves `{name}` out; the door reads a text model whose every \
                 matrix is MXFP4"
            )));
        }
    }
    Ok(())
}

/// The document's order: globals, then blocks by layer, each group by name.
fn order_key(name: &str) -> (usize, String) {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(layer, part)| Some((layer.parse::<usize>().ok()? + 1, part.to_owned())))
        .unwrap_or_else(|| (0, name.to_owned()))
}

/// A digest a tensor, and the leaves each is over.
type HashedTensors = (Vec<[u8; 32]>, Vec<Vec<ChunkDigest>>);

/// **Each tensor's leaves and its digest over them** (`tentaforge-model-source`/2), the leaves shared out over the host's cores.
fn hash_tensors(
    files: &ReleaseFiles,
    tensors: &[TensorDescriptor],
) -> Result<HashedTensors, ReleaseError> {
    type Piece = (usize, Vec<ChunkDigest>);
    // a tensor's bytes in pieces of whole leaves, so that a large one keeps every worker busy
    let pieces = tensors.iter().enumerate().flat_map(|(at, tensor)| {
        let starts = (0..tensor.byte_len).step_by(HASH_CHUNK);
        starts.map(move |from| (at, from))
    });
    let pieces = pieces.collect::<Vec<_>>();
    let next = AtomicUsize::new(0);
    let work = || {
        let mut buffer = vec![0_u8; HASH_CHUNK];
        let mut done: Vec<Piece> = Vec::new();
        loop {
            let own = next.fetch_add(1, Ordering::Relaxed);
            let Some(&(at, from)) = pieces.get(own) else {
                return Ok(done);
            };
            let tensor = &tensors[at];
            let count = (tensor.byte_len - from).min(HASH_CHUNK as u64) as usize;
            let bytes = &mut buffer[..count];
            if let Err(error) = files.read_exact_at(bytes, tensor.relative_offset + from) {
                // the other workers take no further piece
                next.store(pieces.len(), Ordering::Relaxed);
                return Err(ReleaseError::Io(PathBuf::from(&tensor.name), error));
            }
            done.push((own, chunk_leaves(bytes)));
        }
    };
    let workers = leaf_threads().min(pieces.len().max(1));
    let replies = std::thread::scope(|scope| {
        let workers = (0..workers).map(|_| scope.spawn(work)).collect::<Vec<_>>();
        let ended =
            |worker: std::thread::ScopedJoinHandle<'_, Result<Vec<Piece>, ReleaseError>>| {
                let lost = |_| Err(refused("a worker that hashes tensors panicked".to_owned()));
                worker.join().unwrap_or_else(lost)
            };
        workers
            .into_iter()
            .map(ended)
            .collect::<Result<Vec<_>, _>>()
    })?;
    let mut done = replies.into_iter().flatten().collect::<Vec<_>>();
    done.sort_unstable_by_key(|own| own.0);
    let mut leaves = vec![Vec::new(); tensors.len()];
    for (own, hashed) in done {
        leaves[pieces[own].0].extend(hashed);
    }
    let digest = |(tensor, leaves): (&TensorDescriptor, &Vec<ChunkDigest>)| {
        source_tree_digest(tensor.byte_len, leaves).map_err(|why| refused(why.to_string()))
    };
    let digests = tensors
        .iter()
        .zip(&leaves)
        .map(digest)
        .collect::<Result<_, _>>()?;
    Ok((digests, leaves))
}

#[path = "release_nemochonk.rs"]
mod nemochonk;
#[path = "release_nemochonk_values.rs"]
mod nemochonk_values;
#[path = "release_qwen4.rs"]
mod qwen4;
#[path = "release_tiktoken.rs"]
mod tiktoken;
#[path = "release_voxcpm2.rs"]
mod voxcpm2;

#[cfg(test)]
mod gemma4_door_tests {
    use super::*;

    /// **A release's suppressed words are its generation config's** (ABI 85, ADR-0013 amendment of 2026-12-17): no file
    /// or no member names none and leaves the identity's sources alone; a list is written under llama.cpp's key and the
    /// file joins the sources; a list of anything but token ids is refused by name.
    ///
    /// **Mutation.** Answer the file as a source where it names no list, or drop the key: this fails.
    #[test]
    fn a_releases_suppressed_words_are_its_generation_configs() {
        let directory =
            std::env::temp_dir().join(format!("tenta-release-suppressed-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("a directory");
        let read = |body: Option<&str>| {
            let path = directory.join(GENERATION_CONFIG);
            match body {
                Some(body) => std::fs::write(&path, body).expect("written"),
                None => {
                    let _ = std::fs::remove_file(&path);
                }
            }
            let mut metadata = Metadata::default();
            let source = release_suppressed_tokens(&directory, &mut metadata);
            (source, metadata.arrays)
        };
        let (source, arrays) = read(None);
        assert!(source.expect("no file").is_none() && arrays.is_empty());
        let (source, arrays) = read(Some(r#"{"eos_token_id": [1, 106]}"#));
        assert!(source.expect("no member").is_none() && arrays.is_empty());
        let (source, arrays) = read(Some(r#"{"suppress_tokens": [258883, 258882]}"#));
        assert_eq!(
            source.expect("a list").map(|(file, _)| file),
            Some(GENERATION_CONFIG)
        );
        assert_eq!(
            arrays,
            vec![(
                crate::recognise::SUPPRESS_TOKENS_KEY.to_owned(),
                MetadataArray::Int32(vec![258_882, 258_883])
            )]
        );
        // signed ids (the review of b2ccfeac1, its High 4): one below zero or past 32 bits dropped, the rest ascending once
        let (source, arrays) = read(Some(
            r#"{"suppress_tokens": [-1, 7, 3, 7, 4294967296, -9223372036854775808]}"#,
        ));
        assert!(source.expect("a list").is_some());
        assert_eq!(
            arrays,
            vec![(
                crate::recognise::SUPPRESS_TOKENS_KEY.to_owned(),
                MetadataArray::Int32(vec![3, 7])
            )]
        );
        let (source, arrays) = read(Some(r#"{"suppress_tokens": [-1]}"#));
        assert!(source.expect("nothing left").is_none() && arrays.is_empty());
        assert!(read(Some(r#"{"suppress_tokens": [1.5]}"#)).0.is_err());
        assert!(
            read(Some(r#"{"suppress_tokens": ["<image|>"]}"#))
                .0
                .is_err()
        );
        std::fs::remove_dir_all(&directory).expect("removed");
    }

    /// **A text tensor's GGUF name as the door reads it**: the prefix stripped, a four-bit release's code or scale
    /// tensor taken by [`four_bit_part_of`], and the name mapped by [`gemma4_gguf_name`] (a scale's stem a `.weight`).
    fn admitted(
        four_bit: Option<FourBit>,
        name: &str,
        dtype: SafetensorsDtype,
    ) -> Option<(String, bool)> {
        let published = GEMMA4_TEXT_PREFIXES
            .iter()
            .find_map(|prefix| name.strip_prefix(prefix))?;
        match four_bit.and_then(|kind| four_bit_part_of(kind, published, dtype)) {
            Some((stem, scale)) => gemma4_gguf_name(stem)
                .filter(|_| stem.ends_with(".weight"))
                .map(|gguf| (gguf, scale)),
            None => gemma4_gguf_name(published).map(|gguf| (gguf, false)),
        }
    }

    /// **The 31B's Quark MXFP4 release and the 12B's unified release admit their text tensors**, under both text-model
    /// prefixes: MXFP4's `U8` codes and `U8` E8M0 `weight_scale` tensors (`amd/gemma-4-31B-it-MXFP4`), NVFP4's `U8`
    /// codes beside its E4M3 scales, and the unified release's `BF16` matrices and norms (`google/gemma-4-12b-it`).
    ///
    /// **Mutation caught.** The code arm asked before the scale arm (the NVFP4 door's order, which read every MXFP4
    /// `weight_scale` as a code tensor and refused it).
    #[test]
    fn the_mxfp4_and_unified_releases_admit_their_text_tensors() {
        use SafetensorsDtype::{Bf16, F8E4M3, U8};
        for prefix in GEMMA4_TEXT_PREFIXES {
            for (four_bit, name, dtype, gguf, scale) in [
                (
                    Some(FourBit::Mxfp4),
                    "layers.0.mlp.down_proj.weight",
                    U8,
                    "blk.0.ffn_down.weight",
                    false,
                ),
                (
                    Some(FourBit::Mxfp4),
                    "layers.0.mlp.down_proj.weight_scale",
                    U8,
                    "blk.0.ffn_down.weight",
                    true,
                ),
                (
                    Some(FourBit::Mxfp4),
                    "layers.59.self_attn.q_proj.weight_scale",
                    U8,
                    "blk.59.attn_q.weight",
                    true,
                ),
                (
                    Some(FourBit::Mxfp4),
                    "layers.59.self_attn.q_proj.weight",
                    U8,
                    "blk.59.attn_q.weight",
                    false,
                ),
                (
                    Some(FourBit::Mxfp4),
                    "layers.3.input_layernorm.weight",
                    Bf16,
                    "blk.3.attn_norm.weight",
                    false,
                ),
                (
                    Some(FourBit::Mxfp4),
                    "embed_tokens.weight",
                    Bf16,
                    "token_embd.weight",
                    false,
                ),
                (
                    Some(FourBit::Nvfp4),
                    "layers.0.mlp.up_proj.weight",
                    U8,
                    "blk.0.ffn_up.weight",
                    false,
                ),
                (
                    Some(FourBit::Nvfp4),
                    "layers.0.mlp.up_proj.weight_scale",
                    F8E4M3,
                    "blk.0.ffn_up.weight",
                    true,
                ),
                (
                    None,
                    "layers.0.self_attn.k_proj.weight",
                    Bf16,
                    "blk.0.attn_k.weight",
                    false,
                ),
                (
                    None,
                    "layers.47.mlp.gate_proj.weight",
                    Bf16,
                    "blk.47.ffn_gate.weight",
                    false,
                ),
                (
                    None,
                    "layers.5.self_attn.q_norm.weight",
                    Bf16,
                    "blk.5.attn_q_norm.weight",
                    false,
                ),
                (
                    None,
                    "embed_tokens.weight",
                    Bf16,
                    "token_embd.weight",
                    false,
                ),
            ] {
                let full = format!("{prefix}{name}");
                assert_eq!(
                    admitted(four_bit, &full, dtype),
                    Some((gguf.to_owned(), scale)),
                    "{full}"
                );
            }
        }
        // NVFP4's codes stay codes, and a `U8` scale is no NVFP4 scale.
        assert_eq!(
            four_bit_part_of(
                FourBit::Nvfp4,
                "layers.0.mlp.up_proj.weight_scale",
                SafetensorsDtype::U8
            ),
            Some(("layers.0.mlp.up_proj.weight_scale", false))
        );
    }

    /// **The unified Gemma 4 release is read as Gemma 4** (`Gemma4UnifiedForConditionalGeneration`, Gemma 4 12B at
    /// `google/gemma-4-12b-it` 43c9d014): its text model `gemma4_unified_text` is admitted beside `gemma4_text`, and its
    /// patch embedder and audio and vision projections (the release's own names) are towers set aside, while its text
    /// tensors are not; any other text model is not Gemma 4.
    ///
    /// **Mutation caught.** `gemma4_unified_text` left out of the types; the `model.vision_embedder.` prefix left out.
    #[test]
    fn the_unified_release_is_read_as_gemma4() {
        assert!(gemma4_text_model("gemma4_text"));
        assert!(gemma4_text_model("gemma4_unified_text"));
        for other in ["gemma4", "gemma4_unified", "qwen3_5_text", ""] {
            assert!(!gemma4_text_model(other), "{other}");
        }
        for tower in [
            "model.vision_embedder.patch_dense.weight",
            "model.vision_embedder.patch_ln1.bias",
            "model.embed_audio.embedding_projection.weight",
            "model.embed_vision.embedding_projection.weight",
            "model.vision_tower.encoder.layers.0.mlp.up_proj.linear.weight",
        ] {
            assert!(gemma4_tower(tower), "{tower}");
        }
        for text in [
            "model.language_model.layers.0.self_attn.k_proj.weight",
            "model.language_model.embed_tokens.weight",
        ] {
            assert!(!gemma4_tower(text), "{text}");
        }
    }
}

#[cfg(test)]
mod quark_tests {
    use super::*;

    /// The value of E2M1 code `code`.
    fn e2m1(code: u8) -> f32 {
        let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
        if code & 8 == 0 { magnitude } else { -magnitude }
    }

    /// **A Quark block re-laid is ggml's block of the same values**: element `e` of block `b` is
    /// `e2m1(code) · 2^(scale − 127)` read from Quark's pair layout and from ggml's split layout alike, every code
    /// and scale moved and none changed.
    ///
    /// **Mutation caught.** The high nibble taken for element `j` instead of `j + 16`; the scale dropped.
    #[test]
    fn a_quark_block_is_ggml_block_of_the_same_codes() {
        let blocks = 3;
        let codes: Vec<u8> = (0..16 * blocks).map(|at| (at * 37 + 11) as u8).collect();
        let scales: Vec<u8> = vec![120, 127, 131];
        let mut out = vec![0_u8; 17 * blocks];
        quark_mxfp4_blocks(&codes, &scales, &mut out);
        for block in 0..blocks {
            let ggml = &out[17 * block..17 * (block + 1)];
            assert_eq!(ggml[0], scales[block]);
            for element in 0..32 {
                let quark = codes[16 * block + element / 2] >> (4 * (element % 2)) & 15;
                let laid = ggml[1 + element % 16] >> (4 * (element / 16)) & 15;
                assert_eq!(e2m1(quark), e2m1(laid), "block {block} element {element}");
                assert_eq!(quark, laid);
            }
        }
    }

    fn config(text: &str) -> Vec<(String, JsonValue)> {
        let value = json_of(text.as_bytes(), "config.json").expect("json");
        object(&value, "config.json").expect("object").to_vec()
    }

    const SPEC: &str = r#""dtype": "fp4", "group_size": 32, "qscheme": "per_group", "scale_format": "e8m0",
        "scale_calculation_mode": "even", "round_method": "half_even""#;

    fn quark(weight: &str, input: &str, exclude: &str) -> String {
        format!(
            r#"{{"quantization_config": {{"quant_method": "quark", "exclude": [{exclude}],
            "export": {{"pack_method": "reorder", "weight_format": "real_quantized"}},
            "global_quant_config": {{"weight": {{{weight}}}, "input_tensors": {{{input}}}, "output_tensors": null}},
            "layer_quant_config": {{}}, "layer_type_quant_config": {{}}, "kv_cache_quant_config": {{}},
            "softmax_quant_spec": null}}}}"#
        )
    }

    /// **The door reads exactly AMD's MXFP4 scheme**: FP4 weights, dynamic FP4 activations, E8M0 scales a group of
    /// 32, the towers and the head left out; MLX's method-less `quantization_config` and a release with none are not
    /// Quark; a static activation, a group of 16, another method or a text matrix left out are refused by name.
    ///
    /// **Mutation caught.** The activation's `is_dynamic` not read; the exclude list not read; MLX refused.
    #[test]
    fn the_door_reads_exactly_the_mxfp4_scheme() {
        let weight = format!(r#"{SPEC}, "is_dynamic": false"#);
        let input = format!(r#"{SPEC}, "is_dynamic": true"#);
        let towers = r#""model.vision_tower.encoder.layers.0.mlp.up_proj.linear", "lm_head""#;
        assert_eq!(
            release_quantization(&config(&quark(&weight, &input, towers))).expect("mxfp4"),
            Some(FourBit::Mxfp4)
        );
        assert_eq!(
            release_quantization(&config("{}")).expect("no quantization"),
            None
        );
        assert_eq!(
            release_quantization(&config(
                r#"{"quantization_config": {"group_size": 64, "bits": 4}}"#
            ))
            .expect("MLX"),
            None
        );
        let refused = |text: String| {
            release_quantization(&config(&text))
                .expect_err("refused")
                .to_string()
        };
        assert!(refused(quark(&weight, &weight, towers)).contains("input_tensors"));
        assert!(refused(quark(&weight.replace("32", "16"), &input, towers)).contains("weight"));
        assert!(
            refused(quark(
                &weight,
                &input,
                r#""model.language_model.layers.0.mlp.up_proj""#
            ))
            .contains("leaves `model.language_model.layers.0.mlp.up_proj` out")
        );
        assert!(
            refused(r#"{"quantization_config": {"quant_method": "gptq"}}"#.to_owned())
                .contains("`gptq`")
        );
    }

    /// A ModelOpt `quantization_config` of NVIDIA's Gemma 4 NVFP4 releases, its group's two specs and its ignore list
    /// given.
    fn modelopt(weights: &str, inputs: &str, ignored: &str) -> String {
        format!(
            r#"{{"quantization_config": {{"quant_method": "modelopt", "quant_algo": "NVFP4",
            "kv_cache_scheme": {{"dynamic": false, "num_bits": 8, "type": "float"}},
            "config_groups": {{"group_0": {{"weights": {{{weights}}}, "input_activations": {{{inputs}}},
            "targets": ["Linear"]}}}}, "ignore": [{ignored}]}}}}"#
        )
    }

    /// **A release's FP8 cache is read from its own declaration** (ADR-0050 amendment of 2026-12-15): `config.json`'s
    /// `kv_cache_scheme` a static 8-bit float, or `hf_quant_config.json`'s `kv_cache_quant_algo` `FP8`; a release that
    /// names neither, or another cache, declares none.
    ///
    /// **Mutation caught.** The scheme's bits or type not read; the second file not read, or read as declaring
    /// whatever it names.
    #[test]
    fn a_releases_fp8_cache_is_read_from_its_own_declaration() {
        let spec = r#""dynamic": false, "num_bits": 4, "type": "float", "group_size": 16"#;
        let directory =
            std::env::temp_dir().join(format!("tenta-release-cache-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("a directory");
        let declares =
            |text: &str| release_declares_fp8_cache(&directory, &config(text)).expect("read");
        assert!(declares(&modelopt(spec, spec, "")));
        assert!(!declares(
            &modelopt(spec, spec, "").replace(r#""num_bits": 8"#, r#""num_bits": 4"#)
        ));
        assert!(!declares(
            &modelopt(spec, spec, "").replace(r#""type": "float"}"#, r#""type": "int"}"#)
        ));
        // a dynamic scheme is not the static cache; a scheme that names no `dynamic` is static
        let cache_scheme = r#""kv_cache_scheme": {"dynamic": false, "num_bits": 8"#;
        assert!(!declares(&modelopt(spec, spec, "").replace(
            cache_scheme,
            r#""kv_cache_scheme": {"dynamic": true, "num_bits": 8"#
        )));
        assert!(declares(
            &modelopt(spec, spec, "").replace(cache_scheme, r#""kv_cache_scheme": {"num_bits": 8"#)
        ));
        assert!(!declares("{}"));
        let quant = directory.join("hf_quant_config.json");
        std::fs::write(
            &quant,
            r#"{"quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8"}}"#,
        )
        .expect("the file");
        assert!(declares("{}"));
        std::fs::write(
            &quant,
            r#"{"quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": "INT8"}}"#,
        )
        .expect("the file");
        assert!(!declares("{}"));
        std::fs::remove_dir_all(&directory).expect("removed");
    }

    /// **The door reads exactly NVIDIA's ModelOpt NVFP4 scheme**: static FP4 weights and activations a group of 16, one
    /// `Linear` group, and left out only the head, the towers and whole attention blocks; a dynamic activation, a group
    /// of 32, another algorithm or a feed-forward matrix left out are refused by name.
    ///
    /// **Mutation caught.** The activations' `dynamic` not read; the group size not read; the ignore list not read, or a
    /// layer's attention block not let through.
    #[test]
    fn the_door_reads_exactly_the_modelopt_nvfp4_scheme() {
        let spec = r#""dynamic": false, "num_bits": 4, "type": "float", "group_size": 16"#;
        let kept = r#""lm_head", "model.embed_vision*", "model.vision_tower*",
            "model.language_model.layers.0.self_attn*", "model.language_model.layers.59.self_attn*""#;
        assert_eq!(
            release_quantization(&config(&modelopt(spec, spec, kept))).expect("nvfp4"),
            Some(FourBit::Nvfp4)
        );
        let refused = |text: String| {
            release_quantization(&config(&text))
                .expect_err("refused")
                .to_string()
        };
        assert!(
            refused(modelopt(spec, &spec.replace("false", "true"), kept))
                .contains("input_activations")
        );
        assert!(refused(modelopt(&spec.replace("16", "32"), spec, kept)).contains("weights"));
        assert!(
            refused(modelopt(spec, spec, kept).replace("\"NVFP4\"", "\"FP8\""))
                .contains("is not `NVFP4`")
        );
        assert!(
            refused(modelopt(
                spec,
                spec,
                r#""model.language_model.layers.3.mlp.up_proj""#
            ))
            .contains("leaves `model.language_model.layers.3.mlp.up_proj` out")
        );
    }

    /// **A ModelOpt NVFP4 matrix read through the door is its pair re-laid as ggml `NVFP4` blocks**: the virtual
    /// stream's blocks of two synthetic rows equal [`ggml_nvfp4_blocks`] over the codes and scales, at every split of
    /// the read.
    ///
    /// **Mutation caught.** A block's scales read from another block; a read that starts inside a block re-laying from
    /// its start.
    #[test]
    fn a_modelopt_nvfp4_matrix_reads_as_its_ggml_blocks() {
        let (rows, columns) = (2_usize, 128_usize);
        let codes: Vec<u8> = (0..rows * columns / 2)
            .map(|i| (i * 37 % 251) as u8)
            .collect();
        let scales: Vec<u8> = (0..rows * columns / 16)
            .map(|i| (i * 13 % 0x7e) as u8)
            .collect();
        let mut want = Vec::new();
        ggml_nvfp4_blocks(&codes, &scales, &mut want).expect("whole blocks");
        let directory =
            std::env::temp_dir().join(format!("tenta-door-nvfp4-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("a directory");
        let path = directory.join("pair.bin");
        std::fs::write(&path, [codes.as_slice(), scales.as_slice()].concat()).expect("written");
        let file = File::open(&path).expect("opened");
        let length = file.metadata().expect("metadata").len();
        let files = ReleaseFiles {
            shards: vec![Shard {
                path: path.clone(),
                file,
                length,
            }],
            segments: vec![Segment {
                start: 0,
                length: want.len() as u64,
                backing: Backing::FourBit {
                    kind: FourBit::Nvfp4,
                    codes: (0, 0),
                    scales: (0, codes.len() as u64),
                },
            }],
            total: want.len() as u64,
            nano: None,
        };
        for split in [0, 1, 35, 36, 37, 71, want.len() - 1] {
            let mut got = vec![0_u8; want.len() - split];
            files.read_exact_at(&mut got, split as u64).expect("read");
            assert_eq!(got, want[split..], "a read from byte {split}");
        }
        std::fs::remove_dir_all(&directory).expect("removed");
    }

    /// **AMD's Gemma 4 31B MXFP4 release through the door** (a model file, not run by the gate): every text matrix one
    /// `MXFP4` tensor of its GGUF name and dimensions, the word table `BF16`, and a matrix's ggml blocks read from the
    /// virtual stream equal to the pair's bytes re-laid.
    #[test]
    #[ignore = "reads the 19 GB release"]
    fn the_gemma4_31b_quark_release_is_read_as_mxfp4_matrices() {
        let directory = PathBuf::from(tenta_test_models::path("hf/gemma-4-31B-it-MXFP4"));
        let header = read_release_header(&directory).expect("header");
        let matrices = header
            .tensors
            .iter()
            .filter(|tensor| tensor.quantization == QuantizationType::Mxfp4)
            .count();
        // 60 layers: q, k, o, gate, up, down, and v on the 50 sliding layers
        assert_eq!(matrices, 60 * 6 + 50);
        let embedding = header
            .tensors
            .iter()
            .find(|tensor| tensor.name == "token_embd.weight")
            .expect("embedding");
        assert_eq!(embedding.quantization, QuantizationType::Bf16);
        assert_eq!(embedding.dimensions, [5376, 262_144]);
        let query = header
            .tensors
            .iter()
            .find(|tensor| tensor.name == "blk.0.attn_q.weight")
            .expect("query");
        assert_eq!(query.dimensions, [5376, 8192]);
        assert_eq!(query.byte_len, 8192 * 5376 / 32 * 17);
        let parts = release_parts(&directory).expect("parts");
        // a read that starts and ends inside blocks, across many blocks
        let (offset, length) = (query.relative_offset + 1_000_003, 300_001_usize);
        let mut read = vec![0_u8; length];
        parts.files.read_exact_at(&mut read, offset).expect("read");
        let first_block = (offset - query.relative_offset) / 17;
        let blocks = (length as u64).div_ceil(17) as usize + 2;
        let (shard, codes_at, scales_at) = {
            let path = directory.join("model.safetensors");
            let (_, data, tensors) =
                read_safetensors_directory(&path, SafetensorsLimits::default()).expect("shard");
            let at = |name: &str| {
                tensors
                    .iter()
                    .find(|tensor| tensor.name == name)
                    .map(|tensor| data + tensor.relative_offset)
                    .expect("tensor")
            };
            (
                File::open(&path).expect("open"),
                at("model.language_model.layers.0.self_attn.q_proj.weight"),
                at("model.language_model.layers.0.self_attn.q_proj.weight_scale"),
            )
        };
        let mut codes = vec![0_u8; blocks * 16];
        let mut scales = vec![0_u8; blocks];
        shard
            .read_exact_at(&mut codes, codes_at + first_block * 16)
            .expect("codes");
        shard
            .read_exact_at(&mut scales, scales_at + first_block)
            .expect("scales");
        let mut laid = vec![0_u8; blocks * 17];
        quark_mxfp4_blocks(&codes, &scales, &mut laid);
        let skip = (offset - query.relative_offset - first_block * 17) as usize;
        assert_eq!(read, laid[skip..skip + length]);
    }

    /// **NVIDIA's Gemma 4 31B NVFP4 release through the door** (a model file, not run by the gate): the feed-forward
    /// matrices one `NVFP4` tensor each with its `.scale` and `.input_scale` companions, every attention matrix `BF16`
    /// as released, the word table `BF16`; and the release's own scalar global and activation scales read as the
    /// companions' bytes.
    #[test]
    #[ignore = "reads the 31 GB release"]
    fn the_gemma4_31b_modelopt_release_is_read_as_nvfp4_matrices() {
        let directory = PathBuf::from(tenta_test_models::path("hf/gemma-4-31B-it-NVFP4"));
        let header = read_release_header(&directory).expect("header");
        // the door's header, and the release's own FP8 cache declaration in it
        assert!(crate::GgufMetadata::is_release(&header));
        assert!(matches!(
            crate::GgufMetadata::metadata(&header, RELEASE_KV_CACHE_KEY),
            Some(crate::MetadataValue::String(value)) if value == RELEASE_KV_CACHE_FP8
        ));
        let of = |kind: QuantizationType| {
            header
                .tensors
                .iter()
                .filter(|tensor| tensor.quantization == kind && tensor.dimensions.len() == 2)
                .count()
        };
        assert_eq!(of(QuantizationType::Nvfp4), 60 * 3);
        // q, k, o on every layer, v on the 50 sliding layers, and the word table
        assert_eq!(of(QuantizationType::Bf16), 60 * 3 + 50 + 1);
        let tensor = |name: &str| {
            header
                .tensors
                .iter()
                .find(|tensor| tensor.name == name)
                .unwrap_or_else(|| panic!("{name}"))
        };
        let down = tensor("blk.0.ffn_down.weight");
        assert_eq!(down.dimensions, [21_504, 5376]);
        assert_eq!(down.byte_len, 5376 * 21_504 / 64 * 36);
        let parts = release_parts(&directory).expect("parts");
        for (companion, published) in [
            (
                "blk.0.ffn_down.scale",
                "model.language_model.layers.0.mlp.down_proj.weight_scale_2",
            ),
            (
                "blk.0.ffn_down.input_scale",
                "model.language_model.layers.0.mlp.down_proj.input_scale",
            ),
        ] {
            let placed = tensor(companion);
            assert_eq!(
                (placed.quantization, placed.dimensions.as_slice()),
                (QuantizationType::F32, &[1_u64][..])
            );
            let mut read = [0_u8; 4];
            parts
                .files
                .read_exact_at(&mut read, placed.relative_offset)
                .expect("companion");
            let mut want = [0_u8; 4];
            for (name, _) in shard_names(&directory).expect("shards") {
                let path = directory.join(&name);
                let (_, data, tensors) =
                    read_safetensors_directory(&path, SafetensorsLimits::default()).expect("shard");
                if let Some(found) = tensors.iter().find(|tensor| tensor.name == published) {
                    File::open(&path)
                        .expect("open")
                        .read_exact_at(&mut want, data + found.relative_offset)
                        .expect("scalar");
                }
            }
            assert_eq!(read, want, "{companion}");
            assert!(f32::from_le_bytes(read) > 0.0, "{companion}");
        }
    }
}

#[cfg(test)]
mod card_tests {
    use super::base_models_of_card;

    /// **A card's front matter names the release's base models, a list or one id**, as AMD's Quark card and MLX's cards
    /// write them; a card without front matter, a field past it or an id that is no `owner/name` names nothing.
    #[test]
    fn a_cards_front_matter_names_its_base_models() {
        let quark = "---\nlicense: apache-2.0\nbase_model:\n- google/gemma-4-31B-it\npipeline_tag: image-text-to-text\n---\n## Model Overview\n";
        assert_eq!(base_models_of_card(quark), ["google/gemma-4-31B-it"]);
        assert_eq!(
            base_models_of_card("---\nbase_model: \"google/gemma-4-31B-it\"\ntags:\n- mlx\n---\n"),
            ["google/gemma-4-31B-it"]
        );
        assert_eq!(
            base_models_of_card("---\nbase_model:\n  - a/b\n  - c/d\nlicense: x\n---\n"),
            ["a/b", "c/d"]
        );
        assert!(base_models_of_card("# A card\nbase_model: a/b\n").is_empty());
        assert!(base_models_of_card("---\nlicense: x\n---\nbase_model: a/b\n").is_empty());
        assert!(base_models_of_card("---\nbase_model: not an id\n---\n").is_empty());
        assert!(base_models_of_card("---\nbase_model: a/b/c\n---\n").is_empty());
    }
}
