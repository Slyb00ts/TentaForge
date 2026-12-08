// =============================================================================
// File: mod.rs
// Description: Converts AMD's Quark MXFP4 export of Qwen3.8-Flash-Next into TentaForge's artifact for profile `qwen4-exp` (ADR-0068 §1, TF-P02-138 F2b): one frozen GGUF with the experts as page-padded units carrying the export's codes and scales byte for byte, the dense projections quantized MXFP4 by Quark's own rule, every other tensor BF16 as stored; the n-gram table recorded in place in the export and written a second time as Q4_0 rows; and a manifest with the lineage.
// Example: let report = convert_quark_flash_next(source_dir, output_dir, 16)?;
// =============================================================================

//! **What the artifact is** (ADR-0068 §1, the owner decisions of 2026-11-12). An output directory
//! holding three files:
//!
//! - [`FROZEN_FILE`], a GGUF v3 at 4 KiB alignment (`general.alignment = 4096`):
//!   - every **routed and shared expert of the 48 main layers** as one *unit* ([`UnitLayout`]): the
//!     export's gate, up and down code tensors, each followed by its scale tensor, byte for byte,
//!     padded to whole pages (2,613,248 bytes), so one copy moves one unit and every unit starts
//!     on a page of the file. A layer's 512 units are the tensor `layers.L.mlp.expert_units`
//!     (`I8`, `[unit bytes, 512]`), its shared expert `layers.L.mlp.shared_expert_unit`. E8M0 `255`
//!     is refused by name;
//!   - the **MTP module's 512 experts and its shared expert**, BF16 in the export, quantized by the
//!     same rule as item 3 (ADR-0068 §1.2) into units of the same layout;
//!   - the **dense projections** — GDN `in_proj_qkv`, `in_proj_z`, `out_proj` and QSA `q_proj`,
//!     `k_proj`, `v_proj`, `o_proj` of every main layer and of the MTP layer — quantized MXFP4 by
//!     Quark's static weight rule ([`mxfp4`]), stored as ggml `MXFP4` blocks. The rule is the one
//!     the export's own experts were made by: applied to the BF16 original it reproduces the
//!     export's codes and scales byte for byte;
//!   - **everything else BF16 as stored**: the gated residual (hyper-connection) maps by the owner
//!     decision of 2026-11-12, the router, the shared gate, `block_inject_weight`, the indexer,
//!     `in_proj_a`/`in_proj_b`, the convolutions, `A_log`, `dt_bias`, every norm (the stored `w` of
//!     a zero-centred norm, its `1 +` the engine's), the PLE projections, the MTP `fc_*` maps, the
//!     embedding and the head; and the PLE's three `I64` buffers, checked against their
//!     derivation. Tensor names are the export's without `model.language_model.`; the GDN value
//!     heads stay in the Hugging Face order (head `j` reads key head `j / 3`);
//!   - the shape, the n-gram constants and every table record as metadata (`qwen4exp.*`), the
//!     tokenizer and chat template of the export, and the lineage (`tentaforge.lineage.*`).
//! - [`TABLE_Q4_0_FILE`], a GGUF of the n-gram table's 4-bit rows: 128 tensors `ngram.shard_K`
//!   (`Q4_0`, `[160, 2500012]`), one per source shard, by [`q4_0`]'s exact search;
//! - [`MANIFEST_FILE`], a JSON record of the lineage (every source file's length and SHA-256), the
//!   transformations, the outputs and every tensor of the frozen file with its SHA-256.
//!
//! **The BF16 n-gram table is not copied** (owner decision 4): `qwen4exp.ngram.shards` records,
//! for each of the 128 source shards and for each converted one, where it lies ([`ShardRecord`]),
//! so the planner reads either variant in place. The vision tower is out of scope and omitted.

pub mod mxfp4;
pub mod pins;
pub mod q4_0;
pub mod table;

use crate::osfs::FileExt;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use sha2::{Digest, Sha256};
use tenta_model_formats::{
    GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome, JsonValue,
    PlannedTensor, QuantizationType, SafetensorsDocument, SafetensorsDtype, SafetensorsLimits,
    WrittenValue, read_hf_json, read_hf_tokenizer, write_gguf,
};

use crate::convert::{Hashing, hex, refused};
use crate::error::ServingResult;
pub use mxfp4::UnitLayout;
use q4_0::Q4_0Census;
pub use table::{NgramDerivation, RowEncoding, ShardRecord};

// The profile the artifact is for, its resident profile kind and its schedule class (ADR-0068
// §13.4): the device crate's one definition (ABI 47).
use tenta_device::plugin::repr::stream_profile::{
    KIND as PROFILE_KIND, NAME as PROFILE_NAME, SCHEDULE_CLASS,
};
/// The converter's version, named in the lineage.
pub const CONVERTER_VERSION: u32 = 1;
/// The frozen file's name in the output directory.
pub const FROZEN_FILE: &str = "qwen38-flash-next-quark-mxfp4.gguf";
/// The `Q4_0` n-gram rows' file.
pub const TABLE_Q4_0_FILE: &str = "qwen38-flash-next-ngram-q4_0.gguf";
/// The manifest.
pub const MANIFEST_FILE: &str = "qwen38-flash-next.manifest.json";
/// The frozen file's alignment: every tensor, and so every expert unit, on a page.
pub const ALIGNMENT: u32 = 4096;

/// The text model's fixed shape, which `config.json` must declare exactly.
pub const HIDDEN: usize = 2560;
pub const LAYERS: usize = 48;
pub const EXPERTS: usize = 512;
pub const TOP_K: usize = 10;
pub const EXPERT_WIDTH: usize = 640;
pub const VOCABULARY: usize = 248_320;
pub const TABLE_WIDTH: usize = 160;
pub const TABLE_PARTS: usize = 128;
pub const EOS: u64 = 248_044;

const TEXT_PREFIX: &str = "model.language_model.";
const NGRAM_PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding.";
/// The Qwen 3.5 split pattern (`tokenizer.ggml.pre = qwen35`): Qwen2's with marks kept in a word.
const QWEN35_SPLIT: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// One file the conversion wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrittenFile {
    pub path: PathBuf,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

/// What one conversion wrote and counted.
#[derive(Clone, Debug)]
pub struct FlashNextReport {
    pub frozen: WrittenFile,
    pub table: WrittenFile,
    pub manifest: WrittenFile,
    /// Tensors in the frozen file.
    pub tensors: usize,
    /// Expert units in the frozen file (main and MTP, shared included).
    pub units: usize,
    /// What the `Q4_0` search chose.
    pub census: Q4_0Census,
    /// Seconds each stage took.
    pub timings: Vec<(&'static str, f64)>,
}

/// One source tensor: where its bytes are and how they are stored.
#[derive(Clone, Debug)]
pub(crate) struct SourceTensor {
    /// The pinned file's name.
    pub file: String,
    /// The tensor's first byte in the file.
    pub offset: u64,
    pub length: u64,
    pub dtype: SafetensorsDtype,
    pub shape: Vec<u64>,
}

/// **The verified export**: every pinned file checked by length and SHA-256, every tensor by name.
pub(crate) struct Export {
    directory: PathBuf,
    files: HashMap<String, (File, u64, [u8; 32])>,
    tensors: HashMap<String, SourceTensor>,
}

fn unhex(text: &str) -> ServingResult<[u8; 32]> {
    let mut digest = [0_u8; 32];
    if text.len() != 64 {
        return Err(refused(format!("`{text}` is not a SHA-256")));
    }
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[2 * index..2 * index + 2], 16)
            .map_err(|_| refused(format!("`{text}` is not a SHA-256")))?;
    }
    Ok(digest)
}

fn digest_whole(path: &Path) -> std::io::Result<(u64, [u8; 32])> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut chunk = vec![0_u8; 1 << 20];
    let mut length = 0_u64;
    loop {
        let read = file.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        length += read as u64;
        hasher.update(chunk.get(..read).unwrap_or_default());
    }
    Ok((length, hasher.finalize().into()))
}

/// Runs `work(index)` for `0..count` on `threads` scoped threads, answers in index order.
fn parallel<T: Send>(
    count: usize,
    threads: usize,
    work: impl Fn(usize) -> Result<T, String> + Sync,
) -> Result<Vec<T>, String> {
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Result<T, String>>>> =
        Mutex::new((0..count).map(|_| None).collect());
    std::thread::scope(|scope| {
        for _ in 0..threads.clamp(1, count.max(1)) {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= count {
                        break;
                    }
                    let answer = work(index);
                    let failed = answer.is_err();
                    if let Ok(mut results) = results.lock()
                        && let Some(slot) = results.get_mut(index)
                    {
                        *slot = Some(answer);
                    }
                    if failed {
                        next.store(count, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    let results = results
        .into_inner()
        .map_err(|_| "a worker panicked".to_owned())?;
    let mut answers = Vec::with_capacity(count);
    for (index, result) in results.into_iter().enumerate() {
        match result {
            Some(Ok(value)) => answers.push(value),
            Some(Err(error)) => return Err(error),
            None => return Err(format!("item {index} was not run")),
        }
    }
    Ok(answers)
}

impl Export {
    /// **Verifies `directory` holds the pinned export** ([`pins::SOURCE_FILES`]): every file by
    /// length and SHA-256 (a weight shard through the safetensors reader, which hashes the whole
    /// stream it validates), on `threads` threads, and indexes every tensor. A tensor stored twice
    /// is refused.
    ///
    /// # Errors
    ///
    /// A missing, different or unreadable file, named.
    pub fn verify(directory: &Path, threads: usize) -> ServingResult<Self> {
        let pinned: Vec<(&str, u64, [u8; 32])> = pins::SOURCE_FILES
            .iter()
            .map(|(path, bytes, sha)| Ok((*path, *bytes, unhex(sha)?)))
            .collect::<ServingResult<_>>()?;
        type Verified = (Option<Vec<(String, SourceTensor)>>, u64, [u8; 32]);
        let verified: Vec<Verified> = parallel(pinned.len(), threads, |index| {
            let (name, _, _) = *pinned.get(index).ok_or("a pin past the list")?;
            let path = directory.join(name);
            if name.ends_with(".safetensors") {
                let document = SafetensorsDocument::read_file(&path, SafetensorsLimits::default())
                    .map_err(|error| format!("{}: {error:?}", path.display()))?;
                let tensors = document
                    .tensors()
                    .iter()
                    .map(|tensor| {
                        (
                            tensor.name.clone(),
                            SourceTensor {
                                file: name.to_owned(),
                                offset: document.data_offset() + tensor.relative_offset,
                                length: tensor.byte_len,
                                dtype: tensor.dtype,
                                shape: tensor.shape.clone(),
                            },
                        )
                    })
                    .collect();
                Ok((Some(tensors), document.file_len(), document.sha256()))
            } else {
                let (length, sha) =
                    digest_whole(&path).map_err(|error| format!("{}: {error}", path.display()))?;
                Ok((None, length, sha))
            }
        })
        .map_err(refused)?;
        let mut files = HashMap::new();
        let mut tensors = HashMap::new();
        for ((name, bytes, sha), (listed, length, digest)) in pinned.iter().zip(verified) {
            if length != *bytes || digest != *sha {
                return Err(refused(format!(
                    "{name} is {length} bytes with SHA-256 {}; {} at {} pins {bytes} bytes with \
                     SHA-256 {}",
                    hex(&digest),
                    pins::SOURCE_REPOSITORY,
                    pins::SOURCE_REVISION,
                    hex(sha)
                )));
            }
            let path = directory.join(name);
            let file = File::open(&path)
                .map_err(|error| refused(format!("{}: {error}", path.display())))?;
            files.insert((*name).to_owned(), (file, length, digest));
            for (tensor, source) in listed.into_iter().flatten() {
                if tensors.insert(tensor.clone(), source).is_some() {
                    return Err(refused(format!(
                        "tensor `{tensor}` is stored in two files of the export"
                    )));
                }
            }
        }
        Ok(Self {
            directory: directory.to_path_buf(),
            files,
            tensors,
        })
    }

    /// The tensor named `name`.
    ///
    /// # Errors
    ///
    /// A name the export does not hold.
    pub fn tensor(&self, name: &str) -> Result<&SourceTensor, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("the export has no `{name}`"))
    }

    /// Every tensor name, sorted.
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.tensors.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    /// The pinned file's length and SHA-256.
    #[must_use]
    pub fn file(&self, name: &str) -> Option<(u64, [u8; 32])> {
        self.files.get(name).map(|(_, length, sha)| (*length, *sha))
    }

    /// `length` bytes of the pinned file `name` from `offset`.
    ///
    /// # Errors
    ///
    /// A read that fails or runs past the file.
    pub fn read_at(&self, name: &str, offset: u64, length: u64) -> Result<Vec<u8>, String> {
        let (file, _, _) = self
            .files
            .get(name)
            .ok_or_else(|| format!("no pinned file `{name}`"))?;
        let mut bytes = vec![0_u8; usize::try_from(length).map_err(|_| "a read too large")?];
        file.read_exact_at(&mut bytes, offset)
            .map_err(|error| format!("{name} at {offset}: {error}"))?;
        Ok(bytes)
    }

    /// A tensor's stored bytes, exactly, after its dtype and shape are checked.
    ///
    /// # Errors
    ///
    /// Another dtype or shape, or a failed read.
    pub fn bytes(
        &self,
        name: &str,
        dtype: SafetensorsDtype,
        shape: &[u64],
    ) -> Result<Vec<u8>, String> {
        let tensor = self.tensor(name)?;
        if tensor.dtype != dtype || tensor.shape != shape {
            return Err(format!(
                "`{name}` is {:?} {:?}, the conversion reads {dtype:?} {shape:?}",
                tensor.dtype, tensor.shape
            ));
        }
        self.read_at(&tensor.file, tensor.offset, tensor.length)
    }

    /// A BF16 tensor of `shape` widened to `f32`, exactly.
    ///
    /// # Errors
    ///
    /// As [`Self::bytes`].
    pub fn bf16(&self, name: &str, shape: &[u64]) -> Result<Vec<f32>, String> {
        Ok(self
            .bytes(name, SafetensorsDtype::Bf16, shape)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
            .collect())
    }

    /// A small file of the export, whole.
    ///
    /// # Errors
    ///
    /// A failed read.
    pub fn whole(&self, name: &str) -> ServingResult<Vec<u8>> {
        let path = self.directory.join(name);
        std::fs::read(&path).map_err(|error| refused(format!("{}: {error}", path.display())))
    }
}

fn member<'a>(object: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    object
        .as_object()?
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
}

/// **`config.json` declares exactly the model this converter writes**: the text model's widths,
/// layer pattern, expert geometry, n-gram constants and MTP depth, each compared by name.
fn check_config(document: &JsonValue) -> ServingResult<()> {
    let text = member(document, "text_config").ok_or_else(|| refused("no text_config"))?;
    let unsigned = |key: &str| -> ServingResult<u64> {
        member(text, key)
            .and_then(|value| value.as_unsigned().ok().flatten())
            .ok_or_else(|| refused(format!("text_config declares no unsigned {key}")))
    };
    let expected: [(&str, u64); 30] = [
        ("hidden_size", HIDDEN as u64),
        ("num_hidden_layers", LAYERS as u64),
        ("vocab_size", VOCABULARY as u64),
        ("num_attention_heads", 24),
        ("num_key_value_heads", 2),
        ("head_dim", 256),
        ("hc_count", 4),
        ("hc_lowrank", 320),
        ("indexer_n_heads", 4),
        ("indexer_kv_heads", 1),
        ("indexer_head_dim", 128),
        ("indexer_budget", 2048),
        ("indexer_compress_ratio", 4),
        ("linear_num_key_heads", 16),
        ("linear_num_value_heads", 48),
        ("linear_key_head_dim", 128),
        ("linear_value_head_dim", 128),
        ("linear_conv_kernel_dim", 4),
        ("num_experts", EXPERTS as u64),
        ("num_experts_per_tok", TOP_K as u64),
        ("moe_intermediate_size", EXPERT_WIDTH as u64),
        ("shared_expert_intermediate_size", EXPERT_WIDTH as u64),
        ("ple_embed_dim", HIDDEN as u64),
        ("ple_conv_kernel_size", 4),
        ("ngram_size", 3),
        ("heads_per_ngram", 8),
        ("ngram_vocab_size_base", 20_000_000),
        ("make_ngram_vocab_size_divisible_by", 128),
        ("split_ngram_parts", TABLE_PARTS as u64),
        ("mtp_num_hidden_layers", 1),
    ];
    for (key, value) in expected {
        let declared = unsigned(key)?;
        if declared != value {
            return Err(refused(format!(
                "text_config declares {key} = {declared}; this converter writes {value}"
            )));
        }
    }
    if unsigned("eos_token_id")? != EOS {
        return Err(refused("text_config's eos_token_id is not 248044"));
    }
    let ple: Vec<u64> = member(text, "ple_layer_ids")
        .and_then(JsonValue::as_array)
        .map(|ids| {
            ids.iter()
                .filter_map(|id| id.as_unsigned().ok().flatten())
                .collect()
        })
        .unwrap_or_default();
    if ple != [2] {
        return Err(refused("ple_layer_ids is not [2] (layer index 1)"));
    }
    let kinds: Vec<&str> = member(text, "layer_types")
        .and_then(JsonValue::as_array)
        .map(|kinds| kinds.iter().filter_map(JsonValue::as_text).collect())
        .unwrap_or_default();
    let pattern = (0..LAYERS).all(|layer| {
        kinds.get(layer).copied()
            == Some(if layer % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            })
    });
    if kinds.len() != LAYERS || !pattern {
        return Err(refused(
            "layer_types is not three linear_attention then one full_attention, twelve times",
        ));
    }
    if member(text, "seed").is_some() || member(text, "norm_topk_prob").is_some() {
        return Err(refused(
            "text_config declares seed or norm_topk_prob, which the derivation takes as defaults",
        ));
    }
    Ok(())
}

/// How one tensor of the frozen file is produced.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Produce {
    /// The source's bytes as stored (BF16, or a checked `I64` buffer).
    Copy {
        source: String,
        dtype: SafetensorsDtype,
        shape: Vec<u64>,
    },
    /// A BF16 matrix quantized to ggml `MXFP4` blocks.
    Dense {
        source: String,
        rows: u64,
        columns: u64,
    },
    /// The units of `experts` experts under `prefix` (`{prefix}.experts.E.*` or, for one shared
    /// expert, `{prefix}.shared_expert.*`): copied from the export's codes and scales, or
    /// quantized from BF16.
    Units {
        prefix: String,
        shared: bool,
        experts: usize,
        quantize: bool,
    },
}

/// One tensor of the frozen file.
#[derive(Clone, Debug)]
struct Planned {
    tensor: PlannedTensor,
    produce: Produce,
}

/// The GGUF name of a source tensor.
fn gguf_name(source: &str) -> String {
    source
        .strip_prefix(TEXT_PREFIX)
        .unwrap_or(source)
        .to_owned()
}

fn dimensions(shape: &[u64]) -> Vec<u64> {
    shape.iter().rev().copied().collect()
}

const DENSE_SUFFIXES: [&str; 7] = [
    "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight",
    "linear_attn.out_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
];

/// The prefix (`...mlp`) of a routed or shared expert's tensor name.
fn expert_prefix(name: &str) -> Option<&str> {
    name.find(".mlp.experts.")
        .or_else(|| name.find(".mlp.shared_expert."))
        .map(|at| &name[..at + 4])
}

/// **The frozen file's tensors**, in order: the embedding, each main layer's tensors by name, the
/// final mixer, the MTP module's, the head. Every source tensor but the vision tower's and the
/// n-gram table's shards is consumed exactly once, or the plan is refused naming the first left.
fn plan(export: &Export, derivation: &NgramDerivation) -> ServingResult<Vec<Planned>> {
    let unit = UnitLayout::of(HIDDEN, EXPERT_WIDTH);
    let mut planned: BTreeMap<(u32, String), Planned> = BTreeMap::new();
    let mut expert_tensors = 0_usize;
    let mut unit_prefixes: BTreeSet<String> = BTreeSet::new();
    for name in export.names() {
        if name.starts_with("model.visual.") {
            continue;
        }
        if name.starts_with(&format!("{NGRAM_PREFIX}ngram_embedding.shard_")) {
            continue;
        }
        let tensor = export.tensor(name).map_err(refused)?;
        // the tensor's place: 0 the embedding, 1 the main layers, 2 the final mixer, 3 the MTP
        // module, 4 the head
        let group = if name == "model.language_model.embed_tokens.weight" {
            0
        } else if name.starts_with("model.language_model.layers.") {
            1
        } else if name.starts_with("model.language_model.hyper_connection_mixer.") {
            2
        } else if name.starts_with("mtp.") {
            3
        } else if name == "lm_head.weight" {
            4
        } else {
            return Err(refused(format!("`{name}` has no rule in this converter")));
        };
        // sort the main layers by layer number, not by text
        let key = |gguf: &str| -> ServingResult<(u32, String)> {
            if group == 1 {
                let rest = gguf.strip_prefix("layers.").unwrap_or(gguf);
                let (layer, part) = rest.split_once('.').unwrap_or((rest, ""));
                let layer: u32 = layer
                    .parse()
                    .map_err(|_| refused(format!("`{gguf}` names no layer")))?;
                if layer as usize >= LAYERS {
                    return Err(refused(format!("`{gguf}` is past the last layer")));
                }
                Ok((100 + layer, part.to_owned()))
            } else {
                Ok((group * 1000, gguf.to_owned()))
            }
        };
        if let Some(prefix) = expert_prefix(name) {
            unit_prefixes.insert(prefix.to_owned());
            expert_tensors += 1;
            continue;
        }
        let gguf = gguf_name(name);
        let produce = if DENSE_SUFFIXES.iter().any(|suffix| name.ends_with(suffix)) {
            let [rows, columns] = tensor.shape.as_slice() else {
                return Err(refused(format!("`{name}` is not a matrix")));
            };
            if tensor.dtype != SafetensorsDtype::Bf16 || !columns.is_multiple_of(32) {
                return Err(refused(format!(
                    "`{name}` is {:?} {:?}; the dense rule quantizes BF16 rows of whole blocks",
                    tensor.dtype, tensor.shape
                )));
            }
            Produce::Dense {
                source: name.to_owned(),
                rows: *rows,
                columns: *columns,
            }
        } else if name.starts_with(NGRAM_PREFIX) {
            let derived: Vec<u64> = match name.strip_prefix(NGRAM_PREFIX).unwrap_or(name) {
                "layer_multipliers" => derivation.multipliers.clone(),
                "ngram_heads_vocab_sizes" => derivation.sizes.clone(),
                "ngram_heads_offsets" => derivation.offsets.clone(),
                _ => return Err(refused(format!("`{name}` has no rule in this converter"))),
            };
            let stored = export
                .bytes(name, SafetensorsDtype::I64, &[derived.len() as u64])
                .map_err(refused)?;
            let values: Vec<u64> = stored
                .as_chunks::<8>()
                .0
                .iter()
                .map(|word| u64::from_le_bytes(*word))
                .collect();
            if values != derived {
                return Err(refused(format!(
                    "`{name}` holds {values:?}; the derivation (note §5.2) gives {derived:?}"
                )));
            }
            Produce::Copy {
                source: name.to_owned(),
                dtype: SafetensorsDtype::I64,
                shape: tensor.shape.clone(),
            }
        } else {
            if tensor.dtype != SafetensorsDtype::Bf16 {
                return Err(refused(format!(
                    "`{name}` is {:?}; every tensor without a rule of its own is BF16",
                    tensor.dtype
                )));
            }
            Produce::Copy {
                source: name.to_owned(),
                dtype: SafetensorsDtype::Bf16,
                shape: tensor.shape.clone(),
            }
        };
        let quantization = match &produce {
            Produce::Dense { .. } => QuantizationType::Mxfp4,
            Produce::Copy { dtype, .. } if *dtype == SafetensorsDtype::I64 => QuantizationType::I64,
            _ => QuantizationType::Bf16,
        };
        planned.insert(
            key(&gguf)?,
            Planned {
                tensor: PlannedTensor {
                    name: gguf,
                    dimensions: dimensions(&tensor.shape),
                    quantization,
                },
                produce,
            },
        );
    }
    // the units: every expert of a routed block, and its shared expert
    let mut unit_tensors = 0_usize;
    for prefix in unit_prefixes {
        let mtp = prefix.starts_with("mtp.");
        for shared in [false, true] {
            let experts = if shared { 1 } else { EXPERTS };
            let names = |expert: usize| -> Vec<String> {
                ["gate_proj", "up_proj", "down_proj"]
                    .iter()
                    .flat_map(|projection| {
                        let base = if shared {
                            format!("{prefix}.shared_expert.{projection}")
                        } else {
                            format!("{prefix}.experts.{expert}.{projection}")
                        };
                        if mtp {
                            vec![format!("{base}.weight")]
                        } else {
                            vec![format!("{base}.weight"), format!("{base}.weight_scale")]
                        }
                    })
                    .collect()
            };
            for expert in 0..experts {
                for name in names(expert) {
                    export.tensor(&name).map_err(refused)?;
                    unit_tensors += 1;
                }
            }
            let gguf = gguf_name(&format!(
                "{prefix}.{}",
                if shared {
                    "shared_expert_unit"
                } else {
                    "expert_units"
                }
            ));
            let group_key = if mtp {
                (3000, gguf.clone())
            } else {
                let rest = gguf.strip_prefix("layers.").unwrap_or(&gguf);
                let (layer, part) = rest.split_once('.').unwrap_or((rest, ""));
                let layer: u32 = layer
                    .parse()
                    .map_err(|_| refused(format!("`{gguf}` names no layer")))?;
                (100 + layer, part.to_owned())
            };
            planned.insert(
                group_key,
                Planned {
                    tensor: PlannedTensor {
                        name: gguf,
                        dimensions: vec![unit.bytes as u64, experts as u64],
                        quantization: QuantizationType::I8,
                    },
                    produce: Produce::Units {
                        prefix: prefix.clone(),
                        shared,
                        experts,
                        quantize: mtp,
                    },
                },
            );
        }
    }
    if unit_tensors != expert_tensors {
        return Err(refused(format!(
            "the units read {unit_tensors} expert tensors; the export holds {expert_tensors}"
        )));
    }
    let main_units = planned
        .values()
        .filter(|item| {
            matches!(
                item.produce,
                Produce::Units {
                    quantize: false,
                    ..
                }
            )
        })
        .count();
    if main_units != 2 * LAYERS {
        return Err(refused(format!(
            "{main_units} unit tensors for the main layers, not {}",
            2 * LAYERS
        )));
    }
    Ok(planned.into_values().collect())
}

/// Rows `rows` of a BF16 matrix quantized to ggml `MXFP4`, on `threads` threads.
fn dense_blocks(values: &[f32], columns: usize, threads: usize) -> Result<Vec<u8>, String> {
    let rows = values.len() / columns;
    let chunk = rows.div_ceil(threads.max(1)).max(1);
    let pieces = parallel(rows.div_ceil(chunk), threads, |piece| {
        let mut out = Vec::with_capacity(chunk * columns / 32 * 17);
        for row in piece * chunk..((piece + 1) * chunk).min(rows) {
            mxfp4::quantize_row_ggml(window(values, row * columns, columns)?, &mut out)
                .map_err(|error| format!("row {row}: {error}"))?;
        }
        Ok(out)
    })?;
    Ok(pieces.concat())
}

/// **One expert's unit**, written into `unit` (its layout's bytes, zero-filled beforehand).
fn fill_unit(
    export: &Export,
    base: &str,
    quantize: bool,
    layout: &UnitLayout,
    unit: &mut [u8],
) -> Result<(), String> {
    for (projection, plane) in ["gate_proj", "up_proj", "down_proj"]
        .iter()
        .zip(layout.planes())
    {
        let name = format!("{base}.{projection}.weight");
        let (rows, columns) = (plane.rows as u64, plane.columns as u64);
        if quantize {
            let values = export.bf16(&name, &[rows, columns])?;
            let (mut codes, mut scales) = (
                Vec::with_capacity(plane.code_bytes()),
                Vec::with_capacity(plane.scale_bytes()),
            );
            for (row, values) in values.chunks_exact(plane.columns).enumerate() {
                mxfp4::quantize_row_quark(values, &mut codes, &mut scales)
                    .map_err(|error| format!("`{name}` row {row}: {error}"))?;
            }
            window_mut(unit, plane.codes_offset, codes.len())?.copy_from_slice(&codes);
            window_mut(unit, plane.scales_offset, scales.len())?.copy_from_slice(&scales);
        } else {
            let codes = export.bytes(&name, SafetensorsDtype::U8, &[rows, columns / 2])?;
            let scale_name = format!("{name}_scale");
            let scales = export.bytes(&scale_name, SafetensorsDtype::U8, &[rows, columns / 32])?;
            if let Some(at) = scales.iter().position(|byte| *byte == mxfp4::E8M0_NAN) {
                return Err(format!(
                    "`{scale_name}` holds the E8M0 NaN byte 255 at row {}, block {}",
                    at / (plane.columns / 32),
                    at % (plane.columns / 32)
                ));
            }
            window_mut(unit, plane.codes_offset, codes.len())?.copy_from_slice(&codes);
            window_mut(unit, plane.scales_offset, scales.len())?.copy_from_slice(&scales);
        }
    }
    Ok(())
}

/// `length` elements of `items` from `start`, or an error naming the range.
fn window<T>(items: &[T], start: usize, length: usize) -> Result<&[T], String> {
    items
        .get(start..start + length)
        .ok_or_else(|| format!("{start}..{} past {} elements", start + length, items.len()))
}

/// As [`window`], mutably.
fn window_mut<T>(items: &mut [T], start: usize, length: usize) -> Result<&mut [T], String> {
    let total = items.len();
    items
        .get_mut(start..start + length)
        .ok_or_else(|| format!("{start}..{} past {total} elements", start + length))
}

/// The bytes of one planned tensor.
fn produce(
    export: &Export,
    item: &Planned,
    threads: usize,
    buffer: &mut Vec<u8>,
) -> Result<(), String> {
    match &item.produce {
        Produce::Copy {
            source,
            dtype,
            shape,
        } => buffer.extend_from_slice(&export.bytes(source, *dtype, shape)?),
        Produce::Dense {
            source,
            rows,
            columns,
        } => {
            let values = export.bf16(source, &[*rows, *columns])?;
            buffer.extend_from_slice(
                &dense_blocks(&values, *columns as usize, threads)
                    .map_err(|error| format!("`{source}` {error}"))?,
            );
        }
        Produce::Units {
            prefix,
            shared,
            experts,
            quantize,
        } => {
            let layout = UnitLayout::of(HIDDEN, EXPERT_WIDTH);
            buffer.resize(experts * layout.bytes, 0);
            let next = AtomicUsize::new(0);
            let failure: Mutex<Option<String>> = Mutex::new(None);
            let units: Vec<Mutex<&mut [u8]>> =
                buffer.chunks_mut(layout.bytes).map(Mutex::new).collect();
            std::thread::scope(|scope| {
                for _ in 0..threads.clamp(1, *experts) {
                    scope.spawn(|| {
                        loop {
                            let expert = next.fetch_add(1, Ordering::Relaxed);
                            if expert >= *experts {
                                break;
                            }
                            let base = if *shared {
                                format!("{prefix}.shared_expert")
                            } else {
                                format!("{prefix}.experts.{expert}")
                            };
                            let Some(Ok(mut unit)) = units.get(expert).map(Mutex::lock) else {
                                break;
                            };
                            if let Err(error) =
                                fill_unit(export, &base, *quantize, &layout, &mut unit)
                            {
                                if let Ok(mut failure) = failure.lock() {
                                    failure.get_or_insert(error);
                                }
                                next.store(*experts, Ordering::Relaxed);
                            }
                        }
                    });
                }
            });
            if let Some(error) = failure.into_inner().map_err(|_| "a unit worker panicked")? {
                return Err(error);
            }
        }
    }
    Ok(())
}

/// What one pass over the table wrote: the BF16 shards' records, the converted shards' bytes
/// already written, and the census.
struct TablePass {
    bf16: Vec<ShardRecord>,
    census: Q4_0Census,
}

fn ngram_shard_name(shard: usize) -> String {
    format!("{NGRAM_PREFIX}ngram_embedding.shard_{shard}.weight")
}

/// **Writes the `Q4_0` rows' GGUF** and records the BF16 shards in place: each source shard's
/// page-aligned region is read once, its leaf tree taken, its rows quantized on `threads` threads.
fn write_table(
    export: &Export,
    output: &Path,
    threads: usize,
    derivation: &NgramDerivation,
) -> ServingResult<(WrittenFile, TablePass)> {
    let rows = derivation.rows / TABLE_PARTS as u64;
    let stride = (TABLE_WIDTH * 2) as u64;
    let planned: Vec<PlannedTensor> = (0..TABLE_PARTS)
        .map(|shard| PlannedTensor {
            name: format!("ngram.shard_{shard}"),
            dimensions: vec![TABLE_WIDTH as u64, rows],
            quantization: QuantizationType::Q4_0,
        })
        .collect();
    let metadata = vec![
        (
            "general.architecture".to_owned(),
            WrittenValue::String("qwen4exp-ngram".to_owned()),
        ),
        (
            "general.alignment".to_owned(),
            WrittenValue::Uint32(ALIGNMENT),
        ),
        (
            "tentaforge.lineage.transformation".to_owned(),
            WrittenValue::String(format!(
                "ngram-q4_0/{CONVERTER_VERSION}: the n-gram table of {} at {} (BF16, 128 shards \
                 of [2500012, 160]) as Q4_0 rows by ADR-0068 §1.4's exact search (lossy)",
                pins::SOURCE_REPOSITORY,
                pins::SOURCE_REVISION
            )),
        ),
    ];
    let mut pass = TablePass {
        bf16: Vec::with_capacity(TABLE_PARTS),
        census: Q4_0Census::default(),
    };
    let path = output.join(TABLE_Q4_0_FILE);
    let partial = path.with_extension("gguf.partial");
    let file = File::create(&partial)
        .map_err(|error| refused(format!("{}: {error}", partial.display())))?;
    let mut hashing = Hashing {
        inner: BufWriter::with_capacity(16 << 20, file),
        hasher: Sha256::new(),
    };
    let written = write_gguf(&mut hashing, &metadata, &planned, |shard, buffer| {
        let name = ngram_shard_name(shard);
        let tensor = export.tensor(&name)?;
        if tensor.dtype != SafetensorsDtype::Bf16
            || tensor.shape != [rows, TABLE_WIDTH as u64]
            || tensor.length != rows * stride
        {
            return Err(format!(
                "`{name}` is {:?} {:?}; the table shard is BF16 [{rows}, {TABLE_WIDTH}]",
                tensor.dtype, tensor.shape
            ));
        }
        let (file_len, file_sha256) = export
            .file(&tensor.file)
            .ok_or_else(|| format!("no pinned file `{}`", tensor.file))?;
        let (region_offset, region_length) =
            ShardRecord::region(tensor.offset, tensor.length, file_len);
        let region = export.read_at(&tensor.file, region_offset, region_length)?;
        let region_tree = table::region_tree(&region, threads)?;
        let start = (tensor.offset - region_offset) as usize;
        let rows_bytes = window(&region, start, tensor.length as usize)?;
        let per_piece = (rows as usize).div_ceil(threads.max(1));
        let pieces = parallel((rows as usize).div_ceil(per_piece), threads, |piece| {
            let first = piece * per_piece;
            let last = ((piece + 1) * per_piece).min(rows as usize);
            let mut out = Vec::with_capacity((last - first) * 90);
            let mut census = Q4_0Census::default();
            q4_0::quantize_bf16_rows(
                window(
                    rows_bytes,
                    first * stride as usize,
                    (last - first) * stride as usize,
                )?,
                TABLE_WIDTH,
                shard as u64 * rows + first as u64,
                &mut out,
                &mut census,
            )
            .map_err(|error| format!("`{name}`: {error}"))?;
            Ok((out, census))
        })?;
        for (bytes, census) in pieces {
            buffer.extend_from_slice(&bytes);
            pass.census.absorb(&census);
        }
        pass.bf16.push(ShardRecord {
            encoding: RowEncoding::Bf16,
            shard: shard as u32,
            file: tensor.file.clone(),
            file_sha256,
            offset: tensor.offset,
            rows,
            stride,
            region_offset,
            region_length,
            region_tree,
        });
        Ok(())
    })
    .map_err(|error| refused(format!("{}: {error}", path.display())))?;
    hashing
        .flush()
        .map_err(|error| refused(format!("{}: {error}", partial.display())))?;
    let sha256: [u8; 32] = hashing.hasher.finalize().into();
    std::fs::rename(&partial, &path)
        .map_err(|error| refused(format!("{}: {error}", path.display())))?;
    Ok((
        WrittenFile {
            path,
            bytes: written,
            sha256,
        },
        pass,
    ))
}

/// **A written GGUF read back** through the format crate's reader (which validates it and hashes
/// every tensor): the document, held to the SHA-256 the writer took.
///
/// # Errors
///
/// A file the reader refuses or whose hash is not the writer's.
pub fn read_back(path: &Path) -> ServingResult<GgufDocument> {
    let mut original = GgufReadConstruction::<std::io::Empty>::holding(
        GgufReadInput::Path {
            path: path.to_path_buf(),
        },
        GgufLimits {
            array_elements: 2_000_000,
            ..GgufLimits::default()
        },
    );
    GgufDocument::read(&mut original, None)
        .map_err(|_| refused(format!("{}: the reader refuses it", path.display())))?;
    let GgufReadOutcome::Ready(ready) = original.into_ready() else {
        return Err(refused(format!("{}: no completed read", path.display())));
    };
    Ok(ready.document().clone())
}

/// The converted shards' records, from the written table file's directory and bytes.
fn converted_records(
    written: &WrittenFile,
    document: &GgufDocument,
    rows: u64,
    threads: usize,
) -> ServingResult<Vec<ShardRecord>> {
    let file = File::open(&written.path)
        .map_err(|error| refused(format!("{}: {error}", written.path.display())))?;
    let stride = RowEncoding::Q4_0
        .row_bytes(TABLE_WIDTH)
        .map(|bytes| bytes as u64)
        .map_err(|_| refused("a 160-wide row is whole Q4_0 blocks"))?;
    let mut records = Vec::with_capacity(TABLE_PARTS);
    for (shard, tensor) in document.tensors().iter().enumerate() {
        if tensor.name != format!("ngram.shard_{shard}") || tensor.byte_len != rows * stride {
            return Err(refused(format!(
                "the table file's tensor {shard} is `{}` of {} bytes",
                tensor.name, tensor.byte_len
            )));
        }
        let offset = document.data_offset() + tensor.relative_offset;
        let (region_offset, region_length) =
            ShardRecord::region(offset, tensor.byte_len, written.bytes);
        let mut region = vec![0_u8; region_length as usize];
        file.read_exact_at(&mut region, region_offset)
            .map_err(|error| refused(format!("{}: {error}", written.path.display())))?;
        records.push(ShardRecord {
            encoding: RowEncoding::Q4_0,
            shard: shard as u32,
            file: TABLE_Q4_0_FILE.to_owned(),
            file_sha256: written.sha256,
            offset,
            rows,
            stride,
            region_offset,
            region_length,
            region_tree: table::region_tree(&region, threads).map_err(refused)?,
        });
    }
    Ok(records)
}

fn u32_value(value: u64) -> WrittenValue {
    WrittenValue::Uint32(u32::try_from(value).unwrap_or(u32::MAX))
}

/// The transformations the lineage names, one line each.
fn transformations() -> Vec<String> {
    vec![
        format!(
            "expert-units/{CONVERTER_VERSION}: every routed and shared expert of the 48 main \
             layers, the export's gate, up and down codes (U8, element 2j in the low nibble) and \
             E8M0 scales byte for byte, each plane's codes then its scales, padded to 4 KiB pages \
             (quark-unit/1, exact)"
        ),
        format!(
            "mtp-experts-mxfp4/{CONVERTER_VERSION}: the MTP layer's 512 experts and its shared \
             expert, BF16 in the export, quantized MXFP4 by Quark 0.14's static weight rule (even \
             E8M0 scale, half-even E2M1, saturating at 6) into units of the same layout (lossy)"
        ),
        format!(
            "dense-mxfp4/{CONVERTER_VERSION}: GDN in_proj_qkv, in_proj_z, out_proj and QSA q_proj, \
             k_proj, v_proj, o_proj of the main layers and the MTP layer, BF16 in the export, \
             quantized MXFP4 by the same rule into ggml MXFP4 blocks (lossy; activations W4A8 \
             int8 at run time, ADR-0050 amendment of 2026-11-12)"
        ),
        "bf16-as-stored: every other text tensor (the gated residual maps, the router, the shared \
         gate, the indexer, in_proj_a/b, convolutions, A_log, dt_bias, norms, the PLE \
         projections, the MTP fc maps, the embedding, the head) BF16 bit for bit; the PLE's three \
         I64 buffers checked against their derivation and copied"
            .to_owned(),
        format!(
            "ngram-in-place/{CONVERTER_VERSION}: the BF16 n-gram table not copied; each of its 128 \
             shards recorded in place in its pinned export file with the leaf tree of its \
             page-aligned region (exact)"
        ),
        format!(
            "ngram-q4_0/{CONVERTER_VERSION}: the n-gram table written a second time as Q4_0 rows \
             (90 bytes a row) by ADR-0068 §1.4's exact search over nine candidate scales in f64 \
             (lossy), in {TABLE_Q4_0_FILE}"
        ),
        "omitted: the vision tower (out of scope of TF-P02-138) and the export's quantization \
         config (the file records what it holds)"
            .to_owned(),
    ]
}

/// **ADR-0068 §13.1's stream block, word for word**, as the frozen file writes it under
/// `qwen4exp.stream.`: the presence flag, then the block's fourteen words, `table_rows` the
/// derivation's padded rows.
pub(crate) fn stream_keys(table_rows: u64) -> [(&'static str, u64); 15] {
    [
        ("present", 1),
        ("branches", 4),
        ("branch_rank", 320),
        ("index_heads", 4),
        ("index_kv_heads", 1),
        ("index_head_dim", 128),
        ("index_budget", 2048),
        ("index_block", 4),
        ("table_layer", 1),
        ("table_rows", table_rows),
        ("table_width", TABLE_WIDTH as u64),
        ("table_heads", 16),
        ("table_conv_kernel", 4),
        ("table_conv_dilation", 3),
        ("draft_layers", 1),
    ]
}

/// The frozen file's metadata: shape, n-gram, unit layout, tokenizer, lineage.
fn frozen_metadata(
    export: &Export,
    derivation: &NgramDerivation,
    records: &[ShardRecord],
    table: &WrittenFile,
) -> ServingResult<Vec<(String, WrittenValue)>> {
    let unit = UnitLayout::of(HIDDEN, EXPERT_WIDTH);
    let tokenizer = read_hf_tokenizer(&export.whole("tokenizer.json")?, VOCABULARY as u64)
        .map_err(|error| refused(format!("tokenizer.json: {error}")))?;
    if tokenizer.split_pattern != QWEN35_SPLIT {
        return Err(refused(
            "tokenizer.json splits with a pattern other than Qwen 3.5's",
        ));
    }
    let id = |text: &str| {
        tokenizer
            .id_of(text)
            .ok_or_else(|| refused(format!("the vocabulary has no `{text}`")))
    };
    let end_of_text = id("<|endoftext|>")?;
    let end_of_turn = id("<|im_end|>")?;
    if u64::from(end_of_text) != EOS {
        return Err(refused(
            "<|endoftext|> is not the configuration's eos 248044",
        ));
    }
    let template = String::from_utf8(export.whole("chat_template.jinja")?)
        .map_err(|_| refused("chat_template.jinja is not UTF-8"))?;
    let key = |suffix: &str| format!("qwen4exp.{suffix}");
    let mut metadata =
        vec![
        (
            "general.architecture".to_owned(),
            WrittenValue::String("qwen4exp".to_owned()),
        ),
        (
            "general.name".to_owned(),
            WrittenValue::String(format!("Qwen3.8-Flash-Next ({})", pins::SOURCE_REPOSITORY)),
        ),
        ("general.alignment".to_owned(), WrittenValue::Uint32(ALIGNMENT)),
        (
            "tentaforge.profile".to_owned(),
            WrittenValue::String(PROFILE_NAME.to_owned()),
        ),
        (
            "tentaforge.profile_kind".to_owned(),
            WrittenValue::Uint32(PROFILE_KIND),
        ),
        (
            "tentaforge.schedule_class".to_owned(),
            WrittenValue::Uint32(SCHEDULE_CLASS),
        ),
        (
            "tentaforge.converter".to_owned(),
            WrittenValue::String(format!("convert_quark_flash_next/{CONVERTER_VERSION}")),
        ),
        (key("block_count"), u32_value(LAYERS as u64)),
        (key("context_length"), u32_value(262_144)),
        (key("embedding_length"), u32_value(HIDDEN as u64)),
        (key("vocab_size"), u32_value(VOCABULARY as u64)),
        (key("attention.head_count"), u32_value(24)),
        (key("attention.head_count_kv"), u32_value(2)),
        (key("attention.key_length"), u32_value(256)),
        (key("attention.value_length"), u32_value(256)),
        (key("attention.layer_norm_rms_epsilon"), WrittenValue::Float32(1e-6)),
        (key("rope.dimension_count"), u32_value(64)),
        (key("rope.freq_base"), WrittenValue::Float32(1e7)),
        (
            key("layer_types"),
            WrittenValue::Int32Array(
                (0..LAYERS)
                    .map(|layer| i32::from(layer % 4 == 3))
                    .collect(),
            ),
        ),
        (key("ssm.group_count"), u32_value(16)),
        (key("ssm.time_step_rank"), u32_value(48)),
        (key("ssm.state_size"), u32_value(128)),
        (key("ssm.conv_kernel"), u32_value(4)),
        (
            key("ssm.value_head_order"),
            WrittenValue::String("huggingface: value head j reads key head j / 3".to_owned()),
        ),
        (key("expert_count"), u32_value(EXPERTS as u64)),
        (key("expert_used_count"), u32_value(TOP_K as u64)),
        (key("expert_feed_forward_length"), u32_value(EXPERT_WIDTH as u64)),
        (
            key("expert_shared_feed_forward_length"),
            u32_value(EXPERT_WIDTH as u64),
        ),
        // the MoE block's word that ADR-0068 §13.1 names `shared_gate`: a sigmoid scalar a row
        (key("moe.shared_gate"), u32_value(1)),
        (
            key("moe.router"),
            WrittenValue::String(
                "softmax over all experts, top 10 renormalised, ties to the lower index, scale 1"
                    .to_owned(),
            ),
        ),
        (
            key("expert_unit.layout"),
            WrittenValue::String(
                "quark-unit/1: gate, up, down; each the export's codes [rows, columns/2] (element \
                 2j low nibble, OCP E2M1) then its E8M0 scales [rows, columns/32]; zero-padded to \
                 4 KiB pages"
                    .to_owned(),
            ),
        ),
        (key("expert_unit.bytes"), u32_value(unit.bytes as u64)),
        (key("expert_unit.payload"), u32_value(unit.payload as u64)),
        (
            key("expert_unit.plane_offsets"),
            WrittenValue::Int32Array(
                unit.planes()
                    .iter()
                    .flat_map(|plane| [plane.codes_offset as i32, plane.scales_offset as i32])
                    .collect(),
            ),
        ),
    ];
    metadata.extend(
        stream_keys(derivation.rows)
            .iter()
            .map(|(name, value)| (key(&format!("stream.{name}")), u32_value(*value))),
    );
    metadata.extend([
        (key("ngram.order"), u32_value(3)),
        (key("ngram.heads_per_order"), u32_value(8)),
        (key("ngram.vocab_size_base"), u32_value(20_000_000)),
        (key("ngram.divisor"), u32_value(128)),
        (key("ngram.seed"), u32_value(1234)),
        (key("ngram.parts"), u32_value(TABLE_PARTS as u64)),
        (key("ngram.eos"), u32_value(EOS)),
        (
            key("ngram.encodings"),
            WrittenValue::StringArray(vec!["bf16".to_owned(), "q4_0".to_owned()]),
        ),
        (
            key("ngram.shards"),
            WrittenValue::StringArray(records.iter().map(ShardRecord::line).collect()),
        ),
        (
            key("ngram.q4_0_file"),
            WrittenValue::String(format!(
                "{TABLE_Q4_0_FILE} {} {}",
                table.bytes,
                hex(&table.sha256)
            )),
        ),
        (
            "tokenizer.ggml.model".to_owned(),
            WrittenValue::String("gpt2".to_owned()),
        ),
        (
            "tokenizer.ggml.pre".to_owned(),
            WrittenValue::String("qwen35".to_owned()),
        ),
        (
            "tokenizer.ggml.tokens".to_owned(),
            WrittenValue::StringArray(tokenizer.tokens.clone()),
        ),
        (
            "tokenizer.ggml.token_type".to_owned(),
            WrittenValue::Int32Array(tokenizer.token_types.clone()),
        ),
        (
            "tokenizer.ggml.merges".to_owned(),
            WrittenValue::StringArray(tokenizer.merges.clone()),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_owned(),
            WrittenValue::Uint32(end_of_turn),
        ),
        (
            "tokenizer.ggml.padding_token_id".to_owned(),
            WrittenValue::Uint32(end_of_text),
        ),
        (
            "tokenizer.ggml.bos_token_id".to_owned(),
            WrittenValue::Uint32(end_of_text),
        ),
        (
            "tokenizer.ggml.add_bos_token".to_owned(),
            WrittenValue::Bool(false),
        ),
        (
            "tokenizer.chat_template".to_owned(),
            WrittenValue::String(template),
        ),
        (
            "tentaforge.lineage.repository".to_owned(),
            WrittenValue::String(pins::SOURCE_REPOSITORY.to_owned()),
        ),
        (
            "tentaforge.lineage.revision".to_owned(),
            WrittenValue::String(pins::SOURCE_REVISION.to_owned()),
        ),
        (
            "tentaforge.lineage.files".to_owned(),
            WrittenValue::StringArray(
                pins::SOURCE_FILES
                    .iter()
                    .map(|(path, bytes, sha)| format!("{path} {bytes} {sha}"))
                    .collect(),
            ),
        ),
        (
            "tentaforge.lineage.transformation".to_owned(),
            WrittenValue::String(
                "QuarkFlashNextExact: see tentaforge.lineage.transformations".to_owned(),
            ),
        ),
        (
            "tentaforge.lineage.transformations".to_owned(),
            WrittenValue::StringArray(transformations()),
        ),
        (
            "tentaforge.lineage.quality".to_owned(),
            WrittenValue::String(
                "W4A8 amendment §11 comparisons A and B (owner gates: A mean KL <= 0.005, top-1 \
                 >= 98.5 %; B mean KL <= 0.03, top-1 >= 95 %), measured in F3; the conversion's \
                 own validation: evidence/TF-P02-138/converter-20261112.md"
                    .to_owned(),
            ),
        ),
    ]);
    Ok(metadata)
}

fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            character if (character as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", character as u32));
            }
            character => out.push(character),
        }
    }
    out.push('"');
    out
}

fn file_json(file: &WrittenFile) -> String {
    format!(
        "{{\"file\": {}, \"bytes\": {}, \"sha256\": \"{}\"}}",
        json_string(
            &file
                .path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default()
        ),
        file.bytes,
        hex(&file.sha256)
    )
}

/// **The manifest**: the lineage, the transformations, the outputs and every tensor of the frozen
/// file with its SHA-256, as JSON.
fn manifest_json(
    frozen: &WrittenFile,
    document: &GgufDocument,
    table: &WrittenFile,
    records: &[ShardRecord],
    census: &Q4_0Census,
) -> String {
    let mut out = String::new();
    out.push_str("{\n  \"schema\": \"tentaforge-flash-next-artifact/1\",\n");
    out.push_str(&format!(
        "  \"profile\": {}, \"profile_kind\": {PROFILE_KIND}, \"schedule_class\": \
         {SCHEDULE_CLASS},\n  \"converter\": \"convert_quark_flash_next/{CONVERTER_VERSION}\",\n",
        json_string(PROFILE_NAME)
    ));
    out.push_str(&format!(
        "  \"source\": {{\"repository\": {}, \"revision\": {}, \"files\": [\n",
        json_string(pins::SOURCE_REPOSITORY),
        json_string(pins::SOURCE_REVISION)
    ));
    let files: Vec<String> = pins::SOURCE_FILES
        .iter()
        .map(|(path, bytes, sha)| {
            format!(
                "    {{\"path\": {}, \"bytes\": {bytes}, \"sha256\": \"{sha}\"}}",
                json_string(path)
            )
        })
        .collect();
    out.push_str(&files.join(",\n"));
    out.push_str("\n  ]},\n  \"transformations\": [\n");
    let lines: Vec<String> = transformations()
        .iter()
        .map(|line| format!("    {}", json_string(line)))
        .collect();
    out.push_str(&lines.join(",\n"));
    out.push_str(&format!(
        "\n  ],\n  \"outputs\": [\n    {},\n    {}\n  ],\n",
        file_json(frozen),
        file_json(table)
    ));
    out.push_str(&format!(
        "  \"q4_0_census\": {{\"zero_blocks\": {}, \"underflowing_blocks\": {}, \"chosen\": {:?}}},\n",
        census.zero_blocks, census.underflowing_blocks, census.chosen
    ));
    out.push_str("  \"ngram_shards\": [\n");
    let lines: Vec<String> = records
        .iter()
        .map(|record| format!("    {}", json_string(&record.line())))
        .collect();
    out.push_str(&lines.join(",\n"));
    out.push_str(&format!(
        "\n  ],\n  \"frozen_data_offset\": {},\n  \"frozen_tensors\": [\n",
        document.data_offset()
    ));
    let tensors: Vec<String> = document
        .tensors()
        .iter()
        .enumerate()
        .map(|(index, tensor)| {
            format!(
                "    {{\"name\": {}, \"type\": {}, \"dimensions\": {:?}, \"offset\": {}, \"bytes\": \
                 {}, \"sha256\": \"{}\"}}",
                json_string(&tensor.name),
                json_string(tensor.quantization.name()),
                tensor.dimensions,
                tensor.relative_offset,
                tensor.byte_len,
                document.tensor_sha256(index).map(|sha| hex(&sha)).unwrap_or_default()
            )
        })
        .collect();
    out.push_str(&tensors.join(",\n"));
    out.push_str("\n  ]\n}\n");
    out
}

/// **Converts the pinned export in `source` into the artifact in `output`** (created if absent),
/// on `threads` threads; see the module documentation. Every file is written beside its name and
/// renamed into place when complete.
///
/// # Errors
///
/// A source that is not the pinned export or not the model this converter writes, a tensor
/// without a rule, an E8M0 NaN, a value the quantizers refuse, or a failed write — each named.
pub fn convert_quark_flash_next(
    source: &Path,
    output: &Path,
    threads: usize,
) -> ServingResult<FlashNextReport> {
    let mut timings = Vec::new();
    let mut started = Instant::now();
    let mut stage = |name: &'static str, timings: &mut Vec<(&'static str, f64)>| {
        timings.push((name, started.elapsed().as_secs_f64()));
        eprintln!(
            "convert_quark_flash_next: {name} {:.1} s",
            started.elapsed().as_secs_f64()
        );
        started = Instant::now();
    };
    std::fs::create_dir_all(output)
        .map_err(|error| refused(format!("{}: {error}", output.display())))?;
    let export = Export::verify(source, threads)?;
    check_config(
        &read_hf_json(&export.whole("config.json")?)
            .map_err(|error| refused(format!("config.json: {error}")))?,
    )?;
    stage("verify", &mut timings);
    let derivation = NgramDerivation::of_flash_next();
    let planned = plan(&export, &derivation)?;
    let (table, pass) = write_table(&export, output, threads, &derivation)?;
    stage("table", &mut timings);
    let table_document = read_back(&table.path)?;
    if table_document.sha256() != table.sha256 {
        return Err(refused("the table file read back is not the bytes written"));
    }
    let mut records = pass.bf16;
    records.extend(converted_records(
        &table,
        &table_document,
        derivation.rows / TABLE_PARTS as u64,
        threads,
    )?);
    stage("table read back", &mut timings);
    let metadata = frozen_metadata(&export, &derivation, &records, &table)?;
    let tensors: Vec<PlannedTensor> = planned.iter().map(|item| item.tensor.clone()).collect();
    let path = output.join(FROZEN_FILE);
    let partial = path.with_extension("gguf.partial");
    let file = File::create(&partial)
        .map_err(|error| refused(format!("{}: {error}", partial.display())))?;
    let mut hashing = Hashing {
        inner: BufWriter::with_capacity(16 << 20, file),
        hasher: Sha256::new(),
    };
    let bytes = write_gguf(&mut hashing, &metadata, &tensors, |index, buffer| {
        let item = planned
            .get(index)
            .ok_or_else(|| "a tensor index past the plan".to_owned())?;
        produce(&export, item, threads, buffer)
            .map_err(|error| format!("{}: {error}", item.tensor.name))
    })
    .map_err(|error| refused(format!("{}: {error}", path.display())))?;
    hashing
        .flush()
        .map_err(|error| refused(format!("{}: {error}", partial.display())))?;
    let sha256: [u8; 32] = hashing.hasher.finalize().into();
    std::fs::rename(&partial, &path)
        .map_err(|error| refused(format!("{}: {error}", path.display())))?;
    let frozen = WrittenFile {
        path,
        bytes,
        sha256,
    };
    stage("frozen file", &mut timings);
    let document = read_back(&frozen.path)?;
    if document.sha256() != frozen.sha256 {
        return Err(refused(
            "the frozen file read back is not the bytes written",
        ));
    }
    stage("frozen read back", &mut timings);
    let manifest_text = manifest_json(&frozen, &document, &table, &records, &pass.census);
    let manifest_path = output.join(MANIFEST_FILE);
    std::fs::write(&manifest_path, &manifest_text)
        .map_err(|error| refused(format!("{}: {error}", manifest_path.display())))?;
    let manifest = WrittenFile {
        path: manifest_path,
        bytes: manifest_text.len() as u64,
        sha256: Sha256::digest(manifest_text.as_bytes()).into(),
    };
    let units = planned
        .iter()
        .map(|item| match item.produce {
            Produce::Units { experts, .. } => experts,
            _ => 0,
        })
        .sum();
    Ok(FlashNextReport {
        frozen,
        table,
        manifest,
        tensors: planned.len(),
        units,
        census: pass.census,
        timings,
    })
}

#[cfg(test)]
mod tests;
