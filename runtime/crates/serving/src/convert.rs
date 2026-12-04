// =============================================================================
// File: convert.rs
// Description: Converts a pinned Hugging Face safetensors release into the exact GGUF file its frozen profile names — through Q8_0 from 16 bits, or byte for byte from MLX affine — recording the transformation as the file's lineage (TF-P02-079 slice 4, PM decisions 1 and 2 of 2026-10-06; ADR-0016 amendment of 2026-10-07, MLX serving).
// Example: let report = convert_pinned_release(FrozenModelProfile::Qwen3Reranker06BQ8, source_dir, &out)?;
// =============================================================================

//! **Why a converted file, and not a second admission path.** A 16-bit model is served as `Q8_0`
//! (PM decision 1), and every safetensors release is admitted as a pinned per-model file set
//! (decision 2). The conversion is the one lossy step, so it happens once, here, from source files
//! proven byte for byte against [`tenta_core_types::WeightLineage`], into a file whose bytes are a
//! pure function of those sources. That file is then an exact frozen identity — length and SHA-256
//! in [`FrozenModelProfile`] — admitted, tokenized, produced and served on the same path as every
//! other model. There is no road from an unpinned directory to a served model.
//!
//! **What the converted file holds.**
//!
//! - every weight matrix as `Q8_0` (`tenta_quant::encode_q8_0_block`), every norm as `F32` widened
//!   exactly — the transformation [`WeightTransformation::Q8_0FromSixteenBit`];
//! - the shape from `config.json`, under the GGUF keys of the model's architecture;
//! - the vocabulary from `tokenizer.json`, laid out as `llama.cpp` lays it out, the special tokens
//!   from `tokenizer_config.json` (falling back to `config.json`'s ids) and the chat template;
//! - the lineage under `tentaforge.lineage.*`: repository, revision, every source file with its
//!   length and SHA-256, the transformation and the quality profile.
//!
//! **An MLX release is converted exactly** ([`WeightTransformation::MlxAffineExact`], ADR-0016
//! amendment of 2026-10-07): each affine weight becomes three tensors holding MLX's own bytes — its
//! `u32` code words as `I32` (`<name>.weight`, the same 32 bits), its scales and biases in their
//! own dtype (`<name>.scales`, `<name>.biases`) — and each norm is widened exactly. Nothing is
//! decoded or re-quantized; the setting (bits, group, scale dtype) is what the three tensors' shapes
//! and dtype say, which the resident codec holds to a row of its profile. The file is this
//! runtime's admission container, not a llama.cpp model: no other GGUF reader computes MLX affine.
//!
//! **A 16-bit release kept as released** ([`WeightTransformation::Bf16AsReleased`], owner decision of
//! 2026-12-02: performance is compared on identical weights only): the [`qwen3_plan`] map with every
//! matrix and the tied embedding written as the release's own `BF16` bytes, copied unchanged, and every
//! norm widened to `F32` exactly. A matrix the release stores in any other dtype is refused; nothing
//! is ever re-quantized on this road.

use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use tenta_core_types::{WeightLineage, WeightTransformation};
use tenta_model_formats::{
    HfConfig, PlannedTensor, QuantizationType, SafetensorsDocument, SafetensorsDtype,
    SafetensorsLimits, WrittenValue, read_hf_config, read_hf_tokenizer, read_hf_tokenizer_config,
    write_gguf,
};

use crate::FrozenModelProfile;
use crate::error::{ServingRefusal, ServingResult};

/// What one conversion wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConversionReport {
    pub output: PathBuf,
    pub bytes: u64,
    pub sha256: [u8; 32],
    pub tensors: usize,
    /// Whether the written file is exactly the profile's pinned identity.
    pub matches_profile: bool,
}

pub(crate) fn refused(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject: "safetensors conversion",
        reason: reason.into(),
    }
}

pub(crate) fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The SHA-256 and length of a whole file, read in bounded chunks.
fn digest_file(path: &Path) -> io::Result<(u64, [u8; 32])> {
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

/// **Proves the source directory holds exactly the pinned release**: every file by length and
/// SHA-256. A missing, longer, shorter or different file is a refusal naming it.
pub fn verify_pinned_release(lineage: &WeightLineage, source: &Path) -> ServingResult<()> {
    for file in lineage.files {
        let path = source.join(file.path);
        let (bytes, sha256) =
            digest_file(&path).map_err(|error| refused(format!("{}: {error}", path.display())))?;
        if bytes != file.bytes || sha256 != file.sha256 {
            return Err(refused(format!(
                "{} is {bytes} bytes with SHA-256 {}; {} at {} pins {} bytes with SHA-256 {}",
                path.display(),
                hex(&sha256),
                lineage.repository,
                lineage.revision,
                file.bytes,
                hex(&file.sha256)
            )));
        }
    }
    Ok(())
}

/// One source tensor: where its bytes are and how they are stored.
pub(crate) struct SourceTensor {
    file: PathBuf,
    offset: u64,
    length: u64,
    pub(crate) dtype: SafetensorsDtype,
    pub(crate) shape: Vec<u64>,
}

/// **Every tensor of the release's safetensors files, by name.** A release that pins a shard
/// index (`*.safetensors.index.json`) is read through it: every tensor the index names must be in
/// the member it names and every member tensor named, both ways
/// (`tenta_model_formats::read_indexed_files`), so a shard set is either the published set or
/// refused. A release without an index pins its files one by one, and a tensor in two of them is
/// refused.
pub(crate) fn source_tensors(
    lineage: &WeightLineage,
    source: &Path,
) -> ServingResult<Vec<(String, SourceTensor)>> {
    let members: Vec<(&str, PathBuf)> = lineage
        .files
        .iter()
        .filter(|file| file.path.ends_with(".safetensors"))
        .map(|file| (file.path, source.join(file.path)))
        .collect();
    let index = lineage
        .files
        .iter()
        .find(|file| file.path.ends_with(".safetensors.index.json"));
    let documents: Vec<(PathBuf, SafetensorsDocument)> = match index {
        Some(index) => {
            let index_bytes = read_source(source, index.path)?;
            let listed: Vec<(&str, &Path)> = members
                .iter()
                .map(|(name, path)| (*name, path.as_path()))
                .collect();
            let set: tenta_model_formats::SafetensorsFileSet =
                tenta_model_formats::read_indexed_files(
                    index.path,
                    &index_bytes,
                    &listed,
                    tenta_model_formats::SafetensorsCollectionLimits::default(),
                )
                .map_err(|error| refused(format!("{}: {error:?}", index.path)))?;
            set.members()
                .iter()
                .zip(&members)
                .map(|((_, document), (_, path))| (path.clone(), document.clone()))
                .collect()
        }
        None => members
            .iter()
            .map(|(_, path)| {
                SafetensorsDocument::read_file(path, SafetensorsLimits::default())
                    .map(|document| (path.clone(), document))
                    .map_err(|error| refused(format!("{}: {error:?}", path.display())))
            })
            .collect::<ServingResult<_>>()?,
    };
    let mut tensors = Vec::new();
    for (path, document) in documents {
        for tensor in document.tensors() {
            if tensors
                .iter()
                .any(|(name, _): &(String, SourceTensor)| name == &tensor.name)
            {
                return Err(refused(format!(
                    "tensor `{}` is stored in two files of the release",
                    tensor.name
                )));
            }
            tensors.push((
                tensor.name.clone(),
                SourceTensor {
                    file: path.clone(),
                    offset: document.data_offset() + tensor.relative_offset,
                    length: tensor.byte_len,
                    dtype: tensor.dtype,
                    shape: tensor.shape.clone(),
                },
            ));
        }
    }
    Ok(tensors)
}

/// A source tensor's stored bytes, exactly.
pub(crate) fn stored_bytes(tensor: &SourceTensor) -> ServingResult<Vec<u8>> {
    let length = usize::try_from(tensor.length).map_err(|_| refused("a tensor too large"))?;
    let mut bytes = vec![0_u8; length];
    let mut file = File::open(&tensor.file)
        .map_err(|error| refused(format!("{}: {error}", tensor.file.display())))?;
    file.seek(SeekFrom::Start(tensor.offset))
        .and_then(|_| file.read_exact(&mut bytes))
        .map_err(|error| refused(format!("{}: {error}", tensor.file.display())))?;
    Ok(bytes)
}

/// Reads a source tensor widened to `f32`; 16-bit values widen exactly.
pub(crate) fn widened(tensor: &SourceTensor) -> ServingResult<Vec<f32>> {
    let bytes = stored_bytes(tensor)?;
    let pair = |chunk: &[u8]| u16::from_le_bytes(<[u8; 2]>::try_from(chunk).unwrap_or_default());
    Ok(match tensor.dtype {
        SafetensorsDtype::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| f32::from_bits(u32::from(pair(chunk)) << 16))
            .collect(),
        SafetensorsDtype::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| tenta_quant::fp16_to_f32(pair(chunk)))
            .collect(),
        SafetensorsDtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect(),
        other => return Err(refused(format!("a weight stored as {other:?}"))),
    })
}

/// How one converted tensor is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Encoding {
    /// The source bytes, unchanged, under the GGUF storage type that spells the same bytes: an MLX
    /// affine weight's code words, scales and biases.
    Raw(QuantizationType),
    Q8_0,
    /// `Q8_0`, each head's rows permuted as llama.cpp's converter permutes a Llama query or key
    /// projection (`permute`): row `2j + k` of a head is source row `k * half + j`, so the
    /// adjacent-pair rotary llama.cpp runs on a Llama file turns what Hugging Face's rotate-half
    /// turns. The field is the head count.
    Q8_0Rope(u64),
    F32,
}

/// One row of a tensor map: the GGUF name, the published name, the encoding and the expected
/// source shape.
pub(crate) type MapRow = (String, String, Encoding, Vec<u64>);

/// **The `qwen3` tensor map**: the published name (without the `model.` prefix) of each GGUF
/// tensor, its encoding and its expected source shape (`[rows, columns]` or `[width]`).
pub(crate) fn qwen3_plan(config: &HfConfig) -> ServingResult<Vec<MapRow>> {
    let hidden = config.hidden_size;
    let head_dim = config
        .head_dim
        .ok_or_else(|| refused("a qwen3 configuration with no head_dim"))?;
    let query = config.num_attention_heads * head_dim;
    let kv = config.num_key_value_heads * head_dim;
    let feed_forward = config.intermediate_size;
    let mut plan = vec![
        (
            "token_embd.weight".to_owned(),
            "embed_tokens.weight".to_owned(),
            Encoding::Q8_0,
            vec![config.vocab_size, hidden],
        ),
        (
            "output_norm.weight".to_owned(),
            "norm.weight".to_owned(),
            Encoding::F32,
            vec![hidden],
        ),
    ];
    for layer in 0..config.num_hidden_layers {
        let rows: [(&str, &str, Encoding, Vec<u64>); 11] = [
            (
                "attn_k.weight",
                "self_attn.k_proj.weight",
                Encoding::Q8_0,
                vec![kv, hidden],
            ),
            (
                "attn_k_norm.weight",
                "self_attn.k_norm.weight",
                Encoding::F32,
                vec![head_dim],
            ),
            (
                "attn_norm.weight",
                "input_layernorm.weight",
                Encoding::F32,
                vec![hidden],
            ),
            (
                "attn_output.weight",
                "self_attn.o_proj.weight",
                Encoding::Q8_0,
                vec![hidden, query],
            ),
            (
                "attn_q.weight",
                "self_attn.q_proj.weight",
                Encoding::Q8_0,
                vec![query, hidden],
            ),
            (
                "attn_q_norm.weight",
                "self_attn.q_norm.weight",
                Encoding::F32,
                vec![head_dim],
            ),
            (
                "attn_v.weight",
                "self_attn.v_proj.weight",
                Encoding::Q8_0,
                vec![kv, hidden],
            ),
            (
                "ffn_down.weight",
                "mlp.down_proj.weight",
                Encoding::Q8_0,
                vec![hidden, feed_forward],
            ),
            (
                "ffn_gate.weight",
                "mlp.gate_proj.weight",
                Encoding::Q8_0,
                vec![feed_forward, hidden],
            ),
            (
                "ffn_norm.weight",
                "post_attention_layernorm.weight",
                Encoding::F32,
                vec![hidden],
            ),
            (
                "ffn_up.weight",
                "mlp.up_proj.weight",
                Encoding::Q8_0,
                vec![feed_forward, hidden],
            ),
        ];
        for (gguf, published, encoding, shape) in rows {
            plan.push((
                format!("blk.{layer}.{gguf}"),
                format!("layers.{layer}.{published}"),
                encoding,
                shape,
            ));
        }
    }
    Ok(plan)
}

/// **A Llama 3 release declares that it adds no end token**: its template appends nothing after
/// the text. Written as `false` rather than left out, directly after the begin-token key, so a
/// framing that adds what the model declares finds the end token declared (the qwen3 conversions
/// keep their bytes as pinned). An end token appended to every input moves Nemotron's embeddings
/// to cosine 0.71–0.9999 and its logits by up to 0.97 nat (Nemotron review, section 5).
fn declare_no_end_token(metadata: &mut Vec<(String, WrittenValue)>) {
    let at = metadata
        .iter()
        .position(|(key, _)| key == "tokenizer.ggml.add_bos_token")
        .map_or(metadata.len(), |index| index + 1);
    metadata.insert(
        at,
        (
            "tokenizer.ggml.add_eos_token".to_owned(),
            WrittenValue::Bool(false),
        ),
    );
}

/// **A head's width, one rule for every use**: the configuration's own `head_dim` when it declares
/// one, otherwise the hidden width over the heads, as transformers' Llama derives it (Nemotron
/// review L-5: the divisors and the metadata once fell back to zero where the tensor map fell back
/// to `hidden / heads`).
pub(crate) fn head_width(config: &HfConfig) -> u64 {
    config
        .head_dim
        .unwrap_or(config.hidden_size / config.num_attention_heads.max(1))
}

/// **The GGUF storage type that spells a source dtype's bytes unchanged**: `U32` code words as
/// `I32` (the same 32 bits; GGUF has no unsigned 32-bit tensor), and the three float dtypes MLX
/// stores scales and biases in as themselves.
pub(crate) fn raw_type(dtype: SafetensorsDtype) -> Option<QuantizationType> {
    match dtype {
        SafetensorsDtype::U32 => Some(QuantizationType::I32),
        SafetensorsDtype::F32 => Some(QuantizationType::F32),
        SafetensorsDtype::F16 => Some(QuantizationType::F16),
        SafetensorsDtype::Bf16 => Some(QuantizationType::Bf16),
        _ => None,
    }
}

/// **The `qwen3` map of a 16-bit release kept as released**: every matrix row of [`qwen3_plan`] (the
/// tied embedding included) becomes the release's own `BF16` bytes, copied unchanged; every norm stays
/// widened to `F32`. A matrix stored in any other dtype is refused where the plan is checked against
/// the release (`raw_type`), so nothing is re-quantized on this road.
fn bf16_as_released_plan(plan: Vec<MapRow>) -> Vec<MapRow> {
    plan.into_iter()
        .map(|(gguf, published, encoding, shape)| {
            let encoding = match encoding {
                Encoding::Q8_0 => Encoding::Raw(QuantizationType::Bf16),
                other => other,
            };
            (gguf, published, encoding, shape)
        })
        .collect()
}

/// **The `qwen3` map of an MLX release**: every matrix row of [`qwen3_plan`] becomes its three
/// stored tensors — the code words `[rows, words]` and the scales and biases `[rows, groups]`,
/// all raw — and every norm stays as it is. A matrix is refused unless its words make whole codes
/// of one of MLX's widths over the configuration's width, its scales whole groups of one of MLX's
/// group sizes, and its biases the scales' shape and dtype.
/// What a release answers for a published name: the stored dtype and shape.
type StoredLookup<'a> = &'a dyn Fn(&str) -> Option<(SafetensorsDtype, Vec<u64>)>;

fn mlx_affine_plan(plan: Vec<MapRow>, find: StoredLookup<'_>) -> ServingResult<Vec<MapRow>> {
    let mut affine = Vec::with_capacity(plan.len() * 3);
    for (gguf, published, encoding, shape) in plan {
        if encoding != Encoding::Q8_0 {
            affine.push((gguf, published, encoding, shape));
            continue;
        }
        let ([rows, columns], Some(gguf_base), Some(published_base)) = (
            shape.as_slice(),
            gguf.strip_suffix(".weight"),
            published.strip_suffix(".weight"),
        ) else {
            return Err(refused(format!("`{published}` is not a matrix")));
        };
        let (dtype, stored) =
            find(&published).ok_or_else(|| refused(format!("no tensor `{published}`")))?;
        let words = match (dtype, stored.as_slice()) {
            (SafetensorsDtype::U32, [stored_rows, words]) if stored_rows == rows => *words,
            _ => {
                return Err(refused(format!(
                    "`{published}` is {dtype:?} {stored:?}, not the u32 codes of {rows} rows"
                )));
            }
        };
        let bits = (words * 32).checked_div(*columns).unwrap_or(0);
        if bits * columns != words * 32 || !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
            return Err(refused(format!(
                "`{published}` holds {words} words a row of {columns} columns: no MLX width"
            )));
        }
        let mut pair = None;
        for part in ["scales", "biases"] {
            let name = format!("{published_base}.{part}");
            let (dtype, stored) =
                find(&name).ok_or_else(|| refused(format!("no tensor `{name}`")))?;
            let groups = match stored.as_slice() {
                [stored_rows, groups] if stored_rows == rows && *groups > 0 => *groups,
                _ => return Err(refused(format!("`{name}` is {stored:?}, not {rows} rows"))),
            };
            let group = columns.checked_div(groups).unwrap_or(0);
            let raw = raw_type(dtype)
                .filter(|raw| *raw != QuantizationType::I32)
                .ok_or_else(|| refused(format!("`{name}` is stored as {dtype:?}")))?;
            if group * groups != *columns || !matches!(group, 32 | 64 | 128) {
                return Err(refused(format!(
                    "`{name}` holds {groups} groups a row of {columns} columns: no MLX group"
                )));
            }
            if pair.is_some_and(|first| first != (raw, groups)) {
                return Err(refused(format!(
                    "`{published_base}`'s scales and biases differ in dtype or shape"
                )));
            }
            pair = Some((raw, groups));
            affine.push((
                format!("{gguf_base}.{part}"),
                name,
                Encoding::Raw(raw),
                vec![*rows, groups],
            ));
        }
        affine.push((
            gguf,
            published,
            Encoding::Raw(QuantizationType::I32),
            vec![*rows, words],
        ));
    }
    Ok(affine)
}

/// **The Llama tensor map** (Nemotron, TF-P02-079): Qwen3's without the per-head norms, under
/// llama.cpp's names. The head width is the configuration's own when it declares one.
fn llama_plan(config: &HfConfig) -> ServingResult<Vec<MapRow>> {
    let hidden = config.hidden_size;
    let head_dim = head_width(config);
    let query = config.num_attention_heads * head_dim;
    let kv = config.num_key_value_heads * head_dim;
    let feed_forward = config.intermediate_size;
    let mut plan = vec![
        (
            "token_embd.weight".to_owned(),
            "embed_tokens.weight".to_owned(),
            Encoding::Q8_0,
            vec![config.vocab_size, hidden],
        ),
        (
            "output_norm.weight".to_owned(),
            "norm.weight".to_owned(),
            Encoding::F32,
            vec![hidden],
        ),
    ];
    for layer in 0..config.num_hidden_layers {
        let rows: [(&str, &str, Encoding, Vec<u64>); 9] = [
            (
                "attn_k.weight",
                "self_attn.k_proj.weight",
                Encoding::Q8_0Rope(config.num_key_value_heads),
                vec![kv, hidden],
            ),
            (
                "attn_norm.weight",
                "input_layernorm.weight",
                Encoding::F32,
                vec![hidden],
            ),
            (
                "attn_output.weight",
                "self_attn.o_proj.weight",
                Encoding::Q8_0,
                vec![hidden, query],
            ),
            (
                "attn_q.weight",
                "self_attn.q_proj.weight",
                Encoding::Q8_0Rope(config.num_attention_heads),
                vec![query, hidden],
            ),
            (
                "attn_v.weight",
                "self_attn.v_proj.weight",
                Encoding::Q8_0,
                vec![kv, hidden],
            ),
            (
                "ffn_down.weight",
                "mlp.down_proj.weight",
                Encoding::Q8_0,
                vec![hidden, feed_forward],
            ),
            (
                "ffn_gate.weight",
                "mlp.gate_proj.weight",
                Encoding::Q8_0,
                vec![feed_forward, hidden],
            ),
            (
                "ffn_norm.weight",
                "post_attention_layernorm.weight",
                Encoding::F32,
                vec![hidden],
            ),
            (
                "ffn_up.weight",
                "mlp.up_proj.weight",
                Encoding::Q8_0,
                vec![feed_forward, hidden],
            ),
        ];
        for (gguf, published, encoding, shape) in rows {
            plan.push((
                format!("blk.{layer}.{gguf}"),
                format!("layers.{layer}.{published}"),
                encoding,
                shape,
            ));
        }
    }
    Ok(plan)
}

/// The Llama 3 split pattern a Llama 3 `tokenizer.json` declares (digits three at a time);
/// `tokenizer.ggml.pre` is `llama-bpe`.
const LLAMA3_SPLIT: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// The `qwen2` split pattern a Qwen3 `tokenizer.json` declares; `tokenizer.ggml.pre` is `qwen2`.
pub(crate) const QWEN2_SPLIT: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// **llama.cpp's `permute` of a Llama query or key projection**: row-major `values` of `columns`
/// a row, `heads` heads of whole rows; within each head, row `2j + k` is source row
/// `k * half + j` for `k` in 0 and 1.
fn rope_permuted(values: &[f32], heads: u64, columns: u64) -> Result<Vec<f32>, String> {
    let (heads, columns) = (
        usize::try_from(heads).map_err(|_| "a head count past usize".to_owned())?,
        usize::try_from(columns).map_err(|_| "a width past usize".to_owned())?,
    );
    let rows = values.len().checked_div(columns).unwrap_or(0);
    if heads == 0 || columns == 0 || rows % heads != 0 || (rows / heads) % 2 != 0 {
        return Err("a projection that is not whole heads of pairs".to_owned());
    }
    let (per_head, half) = (rows / heads, rows / heads / 2);
    let mut out = Vec::with_capacity(values.len());
    for head in 0..heads {
        for pair in 0..half {
            for side in 0..2 {
                let source = head * per_head + side * half + pair;
                let row = values
                    .get(source * columns..(source + 1) * columns)
                    .ok_or_else(|| "a head row past the projection".to_owned())?;
                out.extend_from_slice(row);
            }
        }
    }
    Ok(out)
}

/// A writer that hashes what passes through it.
pub(crate) struct Hashing<W> {
    pub(crate) inner: W,
    pub(crate) hasher: Sha256,
}

impl<W: Write> Write for Hashing<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(bytes)?;
        self.hasher.update(bytes.get(..written).unwrap_or_default());
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// The release's `tokenizer.json`, read as llama.cpp lays a vocabulary of `vocab_size` out.
pub(crate) fn read_hf_tokenizer_bytes(
    source: &Path,
    vocab_size: u64,
) -> ServingResult<tenta_model_formats::HfTokenizer> {
    read_hf_tokenizer(&read_source(source, "tokenizer.json")?, vocab_size)
        .map_err(|error| refused(format!("tokenizer.json: {error}")))
}

pub(crate) fn read_source(source: &Path, name: &str) -> ServingResult<Vec<u8>> {
    let path = source.join(name);
    std::fs::read(&path).map_err(|error| refused(format!("{}: {error}", path.display())))
}

/// Retains the supported source metadata types and their values in directory order.
pub(crate) fn retained_gguf_metadata(
    document: &tenta_model_formats::GgufDocument,
) -> ServingResult<Vec<(String, WrittenValue)>> {
    use tenta_model_formats::{MetadataArray, MetadataValue};
    document
        .metadata_entries()
        .iter()
        .map(|entry| {
            let written = match &entry.value {
                MetadataValue::Unsigned(value) => WrittenValue::Uint32(
                    u32::try_from(*value)
                        .map_err(|_| refused(format!("{} does not fit u32", entry.key)))?,
                ),
                MetadataValue::Signed(value)
                    if entry.value_type == tenta_model_formats::ValueType::Int32 =>
                {
                    WrittenValue::Int32(
                        i32::try_from(*value)
                            .map_err(|_| refused(format!("{} does not fit i32", entry.key)))?,
                    )
                }
                MetadataValue::Float32Bits(bits) => WrittenValue::Float32(f32::from_bits(*bits)),
                MetadataValue::Float(value)
                    if entry.value_type == tenta_model_formats::ValueType::Float32 =>
                {
                    WrittenValue::Float32(*value as f32)
                }
                MetadataValue::Bool(value) => WrittenValue::Bool(*value),
                MetadataValue::String(value) => WrittenValue::String(value.clone()),
                MetadataValue::Array { .. } => match document.array(&entry.key) {
                    Some(MetadataArray::Int32(values)) => WrittenValue::Int32Array(values.clone()),
                    Some(MetadataArray::Float32(values)) => {
                        WrittenValue::Float32Array(values.clone())
                    }
                    Some(MetadataArray::Bool(values)) => WrittenValue::BoolArray(values.clone()),
                    Some(MetadataArray::String(values)) => WrittenValue::StringArray(
                        values
                            .iter()
                            .map(|value| {
                                String::from_utf8(value.to_vec()).map_err(|_| {
                                    refused(format!("{} contains a non-UTF8 string", entry.key))
                                })
                            })
                            .collect::<ServingResult<_>>()?,
                    ),
                    _ => {
                        return Err(refused(format!(
                            "{} has an unsupported retained array type",
                            entry.key
                        )));
                    }
                },
                _ => {
                    return Err(refused(format!(
                        "{} has an unsupported retained scalar type",
                        entry.key
                    )));
                }
            };
            Ok((entry.key.clone(), written))
        })
        .collect()
}

/// The text model's per-layer tensors of the composite `google/embeddinggemma-2` release, under
/// their published names (after `language_model.`) and under the GGUF names `convert_hf_to_gguf.py`
/// writes. The same table the CPU reference reads (`tenta_reference::embeddinggemma2`), written
/// again here because the reference is independent of the engine and the converter.
const GEMMA_LAYER_NAMES: [(&str, &str); 17] = [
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
];

const GEMMA_GLOBAL_NAMES: [(&str, &str); 5] = [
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
];

/// The published name (with `language_model.`) of a GGUF tensor of the text model.
fn gemma_published_name(gguf: &str) -> Option<String> {
    if let Some(rest) = gguf.strip_prefix("blk.") {
        let (layer, part) = rest.split_once('.')?;
        layer.parse::<usize>().ok()?;
        let (published, _) = GEMMA_LAYER_NAMES.iter().find(|(_, name)| *name == part)?;
        return Some(format!("language_model.layers.{layer}.{published}"));
    }
    GEMMA_GLOBAL_NAMES
        .iter()
        .find(|(_, name)| *name == gguf)
        .map(|(published, _)| format!("language_model.{published}"))
}

/// **The official safetensors release of EmbeddingGemma 2, converted** (TF-P02-089, option A): the
/// 413 text tensors of the composite file in the order and under the names of the pinned BF16 GGUF
/// (whose metadata and tokenizer are retained), the matrices, the embedding and the per-layer
/// projection as `Q8_0`, `output.weight` widened to `F32`, the norms and layer scalars widened to
/// `F32`. The vision and audio towers are not read.
fn convert_gemma_safetensors(
    profile: FrozenModelProfile,
    lineage: &WeightLineage,
    source: &Path,
    output: &Path,
) -> ServingResult<ConversionReport> {
    verify_pinned_release(lineage, source)?;
    let donor = lineage
        .files
        .iter()
        .find(|file| file.path.ends_with(".gguf"))
        .ok_or_else(|| refused("the Gemma safetensors lineage names no metadata GGUF"))?;
    let mut original = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
        tenta_model_formats::GgufReadInput::Path {
            path: source.join(donor.path),
        },
        tenta_model_formats::GgufLimits::default(),
    );
    tenta_model_formats::GgufDocument::read(&mut original, None)
        .map_err(|_| refused("the pinned metadata GGUF could not be read"))?;
    let tenta_model_formats::GgufReadOutcome::Ready(ready) = original.into_ready() else {
        return Err(refused("the pinned metadata GGUF has no completed read"));
    };
    let document = ready.document();
    if document.file_len() != donor.bytes
        || document.sha256() != donor.sha256
        || document.tensors().len() != 413
    {
        return Err(refused(
            "the pinned metadata GGUF is not the complete Gemma text GGUF",
        ));
    }
    let sources = source_tensors(lineage, source)?;
    let find = |published: &str| {
        sources
            .iter()
            .find(|(name, _)| name == published)
            .map(|(_, tensor)| tensor)
    };
    let mut planned = Vec::with_capacity(413);
    let mut used: Vec<(&SourceTensor, Encoding)> = Vec::with_capacity(413);
    for tensor in document.tensors() {
        let published = gemma_published_name(&tensor.name)
            .ok_or_else(|| refused(format!("`{}` is not a Gemma text tensor", tensor.name)))?;
        let stored = find(&published).ok_or_else(|| refused(format!("no tensor `{published}`")))?;
        let shape: Vec<u64> = tensor.dimensions.iter().rev().copied().collect();
        if stored.shape != shape {
            return Err(refused(format!(
                "`{published}` is {:?}, the GGUF directory makes it {shape:?}",
                stored.shape
            )));
        }
        let (encoding, quantization) = match tensor.quantization {
            QuantizationType::F32 => (Encoding::F32, QuantizationType::F32),
            QuantizationType::Bf16 if tensor.name == "output.weight" => {
                (Encoding::F32, QuantizationType::F32)
            }
            QuantizationType::Bf16 => (Encoding::Q8_0, QuantizationType::Q8_0),
            other => {
                return Err(refused(format!(
                    "the metadata GGUF stores `{}` as {other:?}",
                    tensor.name
                )));
            }
        };
        planned.push(PlannedTensor {
            name: tensor.name.clone(),
            dimensions: tensor.dimensions.clone(),
            quantization,
        });
        used.push((stored, encoding));
    }
    let mut metadata = retained_gguf_metadata(document)?;
    metadata.extend([
        ("tentaforge.lineage.repository".to_owned(), WrittenValue::String(lineage.repository.to_owned())),
        ("tentaforge.lineage.revision".to_owned(), WrittenValue::String(lineage.revision.to_owned())),
        ("tentaforge.lineage.files".to_owned(), WrittenValue::StringArray(lineage.files.iter().map(|file| format!("{} {} {}", file.path, file.bytes, hex(&file.sha256))).collect())),
        ("tentaforge.lineage.transformation".to_owned(), WrittenValue::String("q8_0-from-16-bit/1: every matrix, the embedding and per_layer_model_proj.weight from the official safetensors to Q8_0 (lossy); output.weight, the norms and the layer scalars widened to F32 (exact); metadata and tokenizer retained from the pinned BF16 GGUF".to_owned())),
        ("tentaforge.lineage.quality".to_owned(), WrittenValue::String(format!("{}; {}; worst measured {} on the CPU reference; {}", lineage.quality.evaluation, lineage.quality.rule, lineage.quality.measured_worst, lineage.quality.evidence))),
    ]);
    let partial = output.with_extension("gguf.partial");
    let file = File::create(&partial)
        .map_err(|error| refused(format!("{}: {error}", partial.display())))?;
    let mut hashing = Hashing {
        inner: BufWriter::new(file),
        hasher: Sha256::new(),
    };
    let written = write_gguf(&mut hashing, &metadata, &planned, |index, buffer| {
        let (tensor, encoding) = used
            .get(index)
            .ok_or_else(|| "a tensor index past the plan".to_owned())?;
        let values = widened(tensor).map_err(|refusal| refusal.to_string())?;
        match encoding {
            Encoding::F32 => {
                for value in values {
                    buffer.extend_from_slice(&value.to_le_bytes());
                }
            }
            _ => {
                for block in values.as_chunks::<{ tenta_quant::Q8_0_ELEMENTS }>().0 {
                    let coded = tenta_quant::encode_q8_0_block(block)
                        .ok_or_else(|| "a weight that is not a finite number".to_owned())?;
                    buffer.extend_from_slice(&coded);
                }
            }
        }
        Ok(())
    })
    .map_err(|error| refused(error.to_string()))?;
    hashing
        .flush()
        .map_err(|error| refused(format!("{}: {error}", partial.display())))?;
    let sha256: [u8; 32] = hashing.hasher.finalize().into();
    std::fs::rename(&partial, output)
        .map_err(|error| refused(format!("{}: {error}", output.display())))?;
    Ok(ConversionReport {
        output: output.to_path_buf(),
        bytes: written,
        sha256,
        tensors: planned.len(),
        matches_profile: written == profile.file_len() && sha256 == profile.sha256(),
    })
}

/// **An `mlx-community` EmbeddingGemma 2 release, converted exactly** (TF-P02-089, ADR-0016
/// amendment of 2026-10-07, MLX serving): every matrix of the text model — the embedding, the
/// per-layer projection and the host's `output.weight` included — keeps MLX's own affine codes, its
/// scales and its biases byte for byte (the codes as `I32`), in the order and under the names of the
/// pinned BF16 GGUF's directory; the norms and layer scalars are widened to `F32`. The metadata and
/// the tokenizer are that GGUF's. The vision and audio towers are not read.
fn convert_gemma_mlx(
    profile: FrozenModelProfile,
    lineage: &WeightLineage,
    source: &Path,
    output: &Path,
) -> ServingResult<ConversionReport> {
    verify_pinned_release(lineage, source)?;
    let donor = lineage
        .files
        .iter()
        .find(|file| file.path.ends_with(".gguf"))
        .ok_or_else(|| refused("the Gemma MLX lineage names no metadata GGUF"))?;
    let mut original = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
        tenta_model_formats::GgufReadInput::Path {
            path: source.join(donor.path),
        },
        tenta_model_formats::GgufLimits::default(),
    );
    tenta_model_formats::GgufDocument::read(&mut original, None)
        .map_err(|_| refused("the pinned metadata GGUF could not be read"))?;
    let tenta_model_formats::GgufReadOutcome::Ready(ready) = original.into_ready() else {
        return Err(refused("the pinned metadata GGUF has no completed read"));
    };
    let document = ready.document();
    if document.file_len() != donor.bytes
        || document.sha256() != donor.sha256
        || document.tensors().len() != 413
    {
        return Err(refused(
            "the pinned metadata GGUF is not the complete Gemma text GGUF",
        ));
    }
    let sources = source_tensors(lineage, source)?;
    let find = |published: &str| {
        sources
            .iter()
            .find(|(name, _)| name == published)
            .map(|(_, tensor)| tensor)
    };
    let mut plan: Vec<MapRow> = Vec::with_capacity(413);
    for tensor in document.tensors() {
        let published = gemma_published_name(&tensor.name)
            .ok_or_else(|| refused(format!("`{}` is not a Gemma text tensor", tensor.name)))?;
        let shape: Vec<u64> = tensor.dimensions.iter().rev().copied().collect();
        let encoding = match tensor.quantization {
            QuantizationType::F32 => Encoding::F32,
            QuantizationType::Bf16 => Encoding::Q8_0,
            other => {
                return Err(refused(format!(
                    "the metadata GGUF stores `{}` as {other:?}",
                    tensor.name
                )));
            }
        };
        plan.push((tensor.name.clone(), published, encoding, shape));
    }
    let plan = mlx_affine_plan(plan, &|published| {
        find(published).map(|tensor| (tensor.dtype, tensor.shape.clone()))
    })?;
    let mut planned = Vec::with_capacity(plan.len());
    let mut used: Vec<(&SourceTensor, Encoding)> = Vec::with_capacity(plan.len());
    for (gguf, published, encoding, shape) in &plan {
        let stored = find(published).ok_or_else(|| refused(format!("no tensor `{published}`")))?;
        if &stored.shape != shape {
            return Err(refused(format!(
                "`{published}` is {:?}, the plan makes it {shape:?}",
                stored.shape
            )));
        }
        if let Encoding::Raw(raw) = encoding
            && raw_type(stored.dtype) != Some(*raw)
        {
            return Err(refused(format!(
                "`{published}` is stored as {:?}, which {raw:?} does not spell",
                stored.dtype
            )));
        }
        planned.push(PlannedTensor {
            name: gguf.clone(),
            dimensions: shape.iter().rev().copied().collect(),
            quantization: match encoding {
                Encoding::F32 => QuantizationType::F32,
                Encoding::Raw(raw) => *raw,
                _ => return Err(refused("a Gemma MLX tensor planned as Q8_0")),
            },
        });
        used.push((stored, *encoding));
    }
    let mut metadata = retained_gguf_metadata(document)?;
    metadata.extend([
        ("tentaforge.lineage.repository".to_owned(), WrittenValue::String(lineage.repository.to_owned())),
        ("tentaforge.lineage.revision".to_owned(), WrittenValue::String(lineage.revision.to_owned())),
        ("tentaforge.lineage.files".to_owned(), WrittenValue::StringArray(lineage.files.iter().map(|file| format!("{} {} {}", file.path, file.bytes, hex(&file.sha256))).collect())),
        ("tentaforge.lineage.transformation".to_owned(), WrittenValue::String("mlx-affine-exact/1: every matrix's codes (u32 words as I32), scales and biases copied byte for byte, every norm and layer scalar widened to f32 (exact); metadata and tokenizer retained from the pinned BF16 GGUF".to_owned())),
        ("tentaforge.lineage.quality".to_owned(), WrittenValue::String(format!("{}; {}; worst measured {} on the CPU reference; {}", lineage.quality.evaluation, lineage.quality.rule, lineage.quality.measured_worst, lineage.quality.evidence))),
    ]);
    // An exact MLX file names no ggml quantization: it holds none.
    metadata.retain(|(key, _)| key != "general.file_type" && key != "general.quantization_version");
    let partial = output.with_extension("gguf.partial");
    let file = File::create(&partial)
        .map_err(|error| refused(format!("{}: {error}", partial.display())))?;
    let mut hashing = Hashing {
        inner: BufWriter::new(file),
        hasher: Sha256::new(),
    };
    let written = write_gguf(&mut hashing, &metadata, &planned, |index, buffer| {
        let (tensor, encoding) = used
            .get(index)
            .ok_or_else(|| "a tensor index past the plan".to_owned())?;
        match encoding {
            Encoding::Raw(_) => {
                buffer.extend_from_slice(
                    &stored_bytes(tensor).map_err(|refusal| refusal.to_string())?,
                );
            }
            Encoding::F32 => {
                for value in widened(tensor).map_err(|refusal| refusal.to_string())? {
                    buffer.extend_from_slice(&value.to_le_bytes());
                }
            }
            _ => return Err("a Gemma MLX tensor took the Q8_0 path".to_owned()),
        }
        Ok(())
    })
    .map_err(|error| refused(error.to_string()))?;
    hashing
        .flush()
        .map_err(|error| refused(format!("{}: {error}", partial.display())))?;
    let sha256: [u8; 32] = hashing.hasher.finalize().into();
    std::fs::rename(&partial, output)
        .map_err(|error| refused(format!("{}: {error}", output.display())))?;
    Ok(ConversionReport {
        output: output.to_path_buf(),
        bytes: written,
        sha256,
        tensors: planned.len(),
        matches_profile: written == profile.file_len() && sha256 == profile.sha256(),
    })
}

fn canonicalize_gemma_gguf(
    profile: FrozenModelProfile,
    lineage: &WeightLineage,
    source: &Path,
    output: &Path,
) -> ServingResult<ConversionReport> {
    // What a published file may keep as it is: the `ggml-org` `Q8_0` file stores `Q8_0` and `F32`;
    // the `UD-Q6_K_XL` file adds its `Q6_K` matrices (TF-P02-089).
    let kept: &[QuantizationType] = if profile == FrozenModelProfile::EmbeddingGemma2UdQ6KXlQ8Ple {
        &[
            QuantizationType::F32,
            QuantizationType::Q8_0,
            QuantizationType::Q6K,
        ]
    } else if profile == FrozenModelProfile::EmbeddingGemma2Bf16Q8 {
        &[QuantizationType::F32]
    } else {
        &[QuantizationType::F32, QuantizationType::Q8_0]
    };
    verify_pinned_release(lineage, source)?;
    let pinned = match lineage.files {
        [file] if file.path.ends_with(".gguf") => file,
        _ => {
            return Err(refused(
                "the Gemma GGUF transformation names one pinned file",
            ));
        }
    };
    let path = source.join(pinned.path);
    let mut original = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
        tenta_model_formats::GgufReadInput::Path { path: path.clone() },
        tenta_model_formats::GgufLimits::default(),
    );
    tenta_model_formats::GgufDocument::read(&mut original, None)
        .map_err(|_| refused("the pinned GGUF source could not be read"))?;
    let tenta_model_formats::GgufReadOutcome::Ready(ready) = original.into_ready() else {
        return Err(refused("the pinned GGUF source has no completed read"));
    };
    let document = ready.document();
    if document.file_len() != pinned.bytes
        || document.sha256() != pinned.sha256
        || document.tensors().len() != 413
        || !matches!(document.metadata("general.architecture"), Some(tenta_model_formats::MetadataValue::String(name)) if name == "gemma-embedding2")
    {
        return Err(refused(
            "the pinned source is not the complete Gemma text GGUF",
        ));
    }
    let from_bf16 = profile == FrozenModelProfile::EmbeddingGemma2Bf16Q8;
    let mut changed = 0;
    let planned = document
        .tensors()
        .iter()
        .map(|tensor| {
            let quantization = if from_bf16 && tensor.quantization == QuantizationType::Bf16 {
                // The `ggml-org` BF16 file: every weight is BF16. The matrices, the embedding and
                // the per-layer projection become `Q8_0`; the host's 768 projection is widened to
                // `F32`, exactly (ADR-0016 amendment of 2026-10-07, section 7, option A).
                changed += 1;
                if tensor.name == "output.weight" {
                    QuantizationType::F32
                } else {
                    QuantizationType::Q8_0
                }
            } else if !from_bf16 && tensor.name == "per_layer_model_proj.weight" {
                if tensor.quantization != QuantizationType::Bf16
                    || tensor.dimensions != [512, 12_288]
                {
                    return Err(refused(
                        "the Gemma per-layer projection is not its declared BF16 matrix",
                    ));
                }
                changed += 1;
                QuantizationType::Q8_0
            } else if kept.contains(&tensor.quantization) {
                tensor.quantization
            } else {
                return Err(refused(format!(
                    "the Gemma source stores {} in an unapproved encoding",
                    tensor.name
                )));
            };
            Ok(PlannedTensor {
                name: tensor.name.clone(),
                dimensions: tensor.dimensions.clone(),
                quantization,
            })
        })
        .collect::<ServingResult<Vec<_>>>()?;
    if changed != if from_bf16 { 219 } else { 1 } {
        return Err(refused(if from_bf16 {
            "the Gemma BF16 source must contain exactly 219 BF16 tensors"
        } else {
            "the Gemma source must contain exactly one BF16 per-layer projection"
        }));
    }
    let mut metadata = retained_gguf_metadata(document)?;
    metadata.extend([
        ("tentaforge.lineage.repository".to_owned(), WrittenValue::String(lineage.repository.to_owned())),
        ("tentaforge.lineage.revision".to_owned(), WrittenValue::String(lineage.revision.to_owned())),
        ("tentaforge.lineage.files".to_owned(), WrittenValue::StringArray(vec![format!("{} {} {}", pinned.path, pinned.bytes, hex(&pinned.sha256))])),
        ("tentaforge.lineage.transformation".to_owned(), WrittenValue::String(if profile == FrozenModelProfile::EmbeddingGemma2Bf16Q8 {
            "q8_0-from-16-bit/1: every BF16 matrix, the embedding and per_layer_model_proj.weight to Q8_0 (lossy); output.weight BF16 widened to F32 (exact); every F32 tensor copied byte for byte; original metadata retained"
        } else if profile == FrozenModelProfile::EmbeddingGemma2UdQ6KXlQ8Ple {
            "q8_0-from-16-bit/1: per_layer_model_proj.weight BF16 to Q8_0 (lossy); every other tensor copied byte for byte; original metadata retained"
        } else {
            "q8_0-from-16-bit/1: per_layer_model_proj.weight BF16 to Q8_0 (lossy); every existing Q8_0 and F32 tensor copied byte for byte; original metadata retained"
        }.to_owned())),
        ("tentaforge.lineage.quality".to_owned(), WrittenValue::String(format!("{}; {}; worst measured {} on the CPU reference; {}", lineage.quality.evaluation, lineage.quality.rule, lineage.quality.measured_worst, lineage.quality.evidence))),
    ]);
    let partial = output.with_extension("gguf.partial");
    let file = File::create(&partial)
        .map_err(|error| refused(format!("{}: {error}", partial.display())))?;
    let mut hashing = Hashing {
        inner: BufWriter::new(file),
        hasher: Sha256::new(),
    };
    let mut input =
        File::open(&path).map_err(|error| refused(format!("{}: {error}", path.display())))?;
    let written = write_gguf(&mut hashing, &metadata, &planned, |index, buffer| {
        let tensor = document
            .tensors()
            .get(index)
            .ok_or_else(|| "a Gemma source index past its directory".to_owned())?;
        let length = usize::try_from(tensor.byte_len)
            .map_err(|_| "a Gemma source tensor wider than memory".to_owned())?;
        buffer
            .try_reserve_exact(length)
            .map_err(|_| "a Gemma source tensor allocation refused".to_owned())?;
        buffer.resize(length, 0);
        let offset = document
            .data_offset()
            .checked_add(tensor.relative_offset)
            .ok_or_else(|| "a Gemma source tensor offset overflow".to_owned())?;
        input
            .seek(SeekFrom::Start(offset))
            .and_then(|_| input.read_exact(buffer))
            .map_err(|error| error.to_string())?;
        let digest: [u8; 32] = Sha256::digest(&*buffer).into();
        if document.tensor_sha256(index) != Some(digest) {
            return Err(format!(
                "Gemma source tensor {} changed after its original read",
                tensor.name
            ));
        }
        let target = planned.get(index).map(|plan| plan.quantization);
        if tensor.quantization == QuantizationType::Bf16 && target == Some(QuantizationType::F32) {
            // a BF16 value widened to `f32` is its bits in the high half
            let mut widened = Vec::new();
            widened
                .try_reserve_exact(buffer.len() * 2)
                .map_err(|_| "a Gemma widened projection allocation refused".to_owned())?;
            for bytes in buffer.as_chunks::<2>().0 {
                widened.extend_from_slice(
                    &(u32::from(u16::from_le_bytes(*bytes)) << 16).to_le_bytes(),
                );
            }
            *buffer = widened;
        } else if tensor.quantization == QuantizationType::Bf16
            && target == Some(QuantizationType::Q8_0)
        {
            let mut encoded = Vec::new();
            let encoded_length = planned
                .get(index)
                .and_then(PlannedTensor::byte_len)
                .and_then(|length| usize::try_from(length).ok())
                .ok_or_else(|| "a Gemma BF16 matrix with an invalid planned size".to_owned())?;
            encoded
                .try_reserve_exact(encoded_length)
                .map_err(|_| "a Gemma Q8 matrix allocation refused".to_owned())?;
            for block in buffer.as_chunks::<64>().0 {
                let mut values = [0_f32; 32];
                for (value, bytes) in values.iter_mut().zip(block.as_chunks::<2>().0.iter()) {
                    *value = f32::from_bits(u32::from(u16::from_le_bytes(*bytes)) << 16);
                }
                encoded.extend_from_slice(
                    &tenta_quant::encode_q8_0_block(&values)
                        .ok_or_else(|| "a nonfinite Gemma BF16 matrix value".to_owned())?,
                );
            }
            *buffer = encoded;
        }
        Ok(())
    })
    .map_err(|error| refused(error.to_string()))?;
    hashing
        .flush()
        .map_err(|error| refused(error.to_string()))?;
    let sha256 = hashing.hasher.finalize().into();
    std::fs::rename(&partial, output)
        .map_err(|error| refused(format!("{}: {error}", output.display())))?;
    Ok(ConversionReport {
        output: output.to_path_buf(),
        bytes: written,
        sha256,
        tensors: planned.len(),
        matches_profile: false,
    })
}

/// **Writes the profile's served file at `output` from what a download fetched into `source`**:
/// the published file the profile is rebuilt from where it names one
/// ([`FrozenModelProfile::rebuilt_from`]), else the pinned release of its lineage
/// ([`convert_pinned_release`]). Either way the report says whether the written bytes are the
/// profile's pinned identity. A rebuild is written for one conversion: a profile that names a
/// published file and has no rebuild of its own is refused by name before anything is read.
pub fn convert_fetched(
    profile: FrozenModelProfile,
    source: &Path,
    output: &Path,
) -> ServingResult<ConversionReport> {
    let Some(published) = profile.rebuilt_from() else {
        return convert_pinned_release(profile, source, output);
    };
    match profile.lineage() {
        Some(lineage) if lineage.transformation == WeightTransformation::QuarkMxfp4Exact => {
            crate::convert_hybrid::rebuild_quark_mxfp4(profile, lineage, published, source, output)
        }
        _ => Err(refused(format!(
            "{profile:?} names a published file to be rebuilt from and no rebuild is written for it"
        ))),
    }
}

/// Converts the pinned release in `source` into the profile's canonical GGUF at `output`.
///
/// Every source file is proven against the profile's lineage before anything is read for meaning.
/// The file is written beside `output` and renamed into place only when complete. The report says
/// whether the written bytes are the profile's pinned identity, which the downloader and the
/// converters check (ADR-0070: admission compares no pin).
pub fn convert_pinned_release(
    profile: FrozenModelProfile,
    source: &Path,
    output: &Path,
) -> ServingResult<ConversionReport> {
    let lineage = profile.lineage().ok_or_else(|| {
        refused(format!(
            "{profile:?} is admitted as published, not converted"
        ))
    })?;
    if lineage.transformation == WeightTransformation::F32AsReleased {
        return crate::convert_post_norm::convert_post_norm_encoder(
            profile, lineage, source, output,
        );
    }
    if profile == FrozenModelProfile::EmbeddingGemma2SafetensorsQ8 {
        return convert_gemma_safetensors(profile, lineage, source, output);
    }
    if lineage.transformation == WeightTransformation::QuarkMxfp4Exact {
        return crate::convert_hybrid::convert_quark_mxfp4(profile, lineage, source, output);
    }
    if lineage.transformation == WeightTransformation::CompressedNvfp4 {
        return crate::convert_hybrid::convert_compressed_nvfp4(profile, lineage, source, output);
    }
    if matches!(
        profile,
        FrozenModelProfile::EmbeddingGemma2Mlx4Bit
            | FrozenModelProfile::EmbeddingGemma2Mlx5Bit
            | FrozenModelProfile::EmbeddingGemma2Mlx6Bit
            | FrozenModelProfile::EmbeddingGemma2Mlx8Bit
    ) {
        return convert_gemma_mlx(profile, lineage, source, output);
    }
    if profile.family() == tenta_core_types::ModelFamily::GemmaEmbedding2 {
        let mut report = canonicalize_gemma_gguf(profile, lineage, source, output)?;
        report.matches_profile =
            report.bytes == profile.file_len() && report.sha256 == profile.sha256();
        return Ok(report);
    }
    let (exact, as_released) = match lineage.transformation {
        WeightTransformation::Q8_0FromSixteenBit => (false, false),
        WeightTransformation::MlxAffineExact => (true, false),
        WeightTransformation::Bf16AsReleased => (false, true),
        WeightTransformation::QuarkMxfp4Exact | WeightTransformation::CompressedNvfp4 => {
            return Err(refused("the 27B hybrid took its own conversion above"));
        }
        WeightTransformation::F32AsReleased => {
            return Err(refused(
                "the post-norm encoder took its own conversion above",
            ));
        }
        WeightTransformation::QuarkFlashNextExact => {
            return Err(refused(
                "Qwen3.8-Flash-Next converts through convert_quark_flash_next, into an artifact                  directory",
            ));
        }
    };
    verify_pinned_release(lineage, source)?;

    let config = read_hf_config(&read_source(source, "config.json")?)
        .map_err(|error| refused(format!("config.json: {error}")))?;
    if config.model_type != profile.family().source_model_type() {
        return Err(refused(format!(
            "config.json declares `{}`, the profile is `{}`",
            config.model_type,
            profile.family().source_model_type()
        )));
    }
    let llama = profile.family() == tenta_core_types::ModelFamily::LlamaBidirectional;
    let tokenizer = read_hf_tokenizer(&read_source(source, "tokenizer.json")?, config.vocab_size)
        .map_err(|error| refused(format!("tokenizer.json: {error}")))?;
    let (split, pre) = if llama {
        (LLAMA3_SPLIT, "llama-bpe")
    } else {
        (QWEN2_SPLIT, "qwen2")
    };
    if tokenizer.split_pattern != split {
        return Err(refused(format!(
            "tokenizer.json splits with a pattern other than {pre}'s"
        )));
    }
    let tokenizer_config = read_hf_tokenizer_config(&read_source(source, "tokenizer_config.json")?)
        .map_err(|error| refused(format!("tokenizer_config.json: {error}")))?;
    // The template as the release declares it: in `tokenizer_config.json`, else the pinned
    // `chat_template.jinja`, else none (jina's MLX embedding repository declares none; an encoder
    // never frames a conversation).
    let chat_template = match tokenizer_config.chat_template.clone() {
        Some(template) => Some(template),
        None if lineage
            .files
            .iter()
            .any(|file| file.path == "chat_template.jinja") =>
        {
            Some(
                String::from_utf8(read_source(source, "chat_template.jinja")?)
                    .map_err(|_| refused("chat_template.jinja is not UTF-8"))?,
            )
        }
        None => None,
    };
    let special = |spelling: &Option<String>, fallback: Option<u64>, name: &str| {
        spelling
            .as_deref()
            .and_then(|text| tokenizer.id_of(text))
            .or_else(|| fallback.and_then(|id| u32::try_from(id).ok()))
            .ok_or_else(|| refused(format!("no {name} token")))
    };
    let eos = special(&tokenizer_config.eos_token, config.eos_token_id, "end")?;
    let padding = special(&tokenizer_config.pad_token, None, "padding")?;
    // A Qwen release that declares no beginning token anywhere takes its padding token
    // (`<|endoftext|>`), as `llama.cpp` writes every Qwen GGUF; an encoder never adds it.
    let bos = if tokenizer_config.bos_token.is_none() && config.bos_token_id.is_none() {
        padding
    } else {
        special(
            &tokenizer_config.bos_token,
            config.bos_token_id,
            "beginning",
        )?
    };

    let sources = source_tensors(lineage, source)?;
    let find = |published: &str| {
        sources
            .iter()
            .find(|(name, _)| name == published || name.strip_prefix("model.") == Some(published))
            .map(|(_, tensor)| tensor)
    };
    // the release's heads for the host, read from its own tensors: a reranker's one-row score head, a listwise
    // reranker's projector (jina's MLX repository stores it as `linear1`/`linear2`)
    let score_head = find("score.weight").is_some();
    let listwise = find("projector.0.weight").is_some() || find("linear1.weight").is_some();
    let mut plan = if llama {
        llama_plan(&config)?
    } else {
        qwen3_plan(&config)?
    };
    if exact {
        if llama || score_head || listwise {
            return Err(refused(format!(
                "{profile:?}: an exact MLX conversion is defined for the qwen3 encoder block only"
            )));
        }
        plan = mlx_affine_plan(plan, &|published| {
            find(published).map(|tensor| (tensor.dtype, tensor.shape.clone()))
        })?;
    }
    if as_released {
        if llama || score_head || listwise {
            return Err(refused(format!(
                "{profile:?}: a BF16 release kept as released is defined for the qwen3 encoder block only"
            )));
        }
        plan = bf16_as_released_plan(plan);
    }
    // A reranker's one-row score head travels as `F32` for the host, under llama.cpp's
    // classification-output name.
    if score_head {
        plan.push((
            "cls.output.weight".to_owned(),
            "score.weight".to_owned(),
            Encoding::F32,
            vec![1, config.hidden_size],
        ));
    }
    // A listwise reranker's projector travels in the file as two `F32` matrices for the host,
    // under the names the model's own export uses; jina's MLX repository stores it separately as
    // `linear1`/`linear2`.
    if listwise {
        let (first, second) = if find("projector.0.weight").is_some() {
            ("projector.0.weight", "projector.2.weight")
        } else {
            ("linear1.weight", "linear2.weight")
        };
        for (gguf, published) in [
            ("projector.0.weight", first),
            ("projector.2.weight", second),
        ] {
            let shape = find(published)
                .ok_or_else(|| refused(format!("no projector tensor `{published}`")))?
                .shape
                .clone();
            plan.push((gguf.to_owned(), published.to_owned(), Encoding::F32, shape));
        }
    }
    let mut planned = Vec::with_capacity(plan.len());
    let mut used: Vec<Option<(&SourceTensor, Encoding)>> = Vec::with_capacity(plan.len() + 1);
    for (gguf, published, encoding, shape) in &plan {
        let tensor = find(published).ok_or_else(|| refused(format!("no tensor `{published}`")))?;
        if &tensor.shape != shape {
            return Err(refused(format!(
                "`{published}` is {:?}, the configuration makes it {shape:?}",
                tensor.shape
            )));
        }
        if let Encoding::Raw(raw) = encoding
            && raw_type(tensor.dtype) != Some(*raw)
        {
            return Err(refused(format!(
                "`{published}` is stored as {:?}, which {raw:?} does not spell",
                tensor.dtype
            )));
        }
        planned.push(PlannedTensor {
            name: gguf.clone(),
            dimensions: shape.iter().rev().copied().collect(),
            quantization: match encoding {
                Encoding::Q8_0 | Encoding::Q8_0Rope(_) => QuantizationType::Q8_0,
                Encoding::F32 => QuantizationType::F32,
                Encoding::Raw(raw) => *raw,
            },
        });
        used.push(Some((tensor, *encoding)));
    }
    // **The Llama-3 rotary divisors**, computed from the configuration as llama.cpp's converter
    // computes them, and carried as `rope_freqs.weight` beside the weights.
    let mut computed: Vec<Vec<f32>> = Vec::new();
    if llama {
        let scaling = config
            .rope_scaling
            .ok_or_else(|| refused("a Llama bidirectional release without Llama-3 rope scaling"))?;
        let divisors = scaling.divisors(config.rope_theta, head_width(&config));
        planned.push(PlannedTensor {
            name: "rope_freqs.weight".to_owned(),
            dimensions: vec![divisors.len() as u64],
            quantization: QuantizationType::F32,
        });
        used.push(None);
        computed.push(divisors);
    }
    // A tensor the map does not name is refused, except a separate head that is tied to the
    // embedding (the file then carries none, and the embedding answers as the head).
    for (name, _) in &sources {
        let published = name.strip_prefix("model.").unwrap_or(name);
        let mapped = plan.iter().any(|(_, known, _, _)| known == published);
        if !mapped && !(published == "lm_head.weight" && config.tie_word_embeddings) {
            return Err(refused(format!(
                "a tensor the {} map does not name: `{name}`",
                if llama { "llama" } else { "qwen3" }
            )));
        }
    }

    let architecture = profile.architecture();
    let key = |suffix: &str| format!("{architecture}.{suffix}");
    let u32_of = |value: u64, name: &str| {
        u32::try_from(value).map_err(|_| refused(format!("{name} does not fit 32 bits")))
    };
    let head_dim = head_width(&config);
    let metadata = family_metadata(&FamilyMetadata {
        architecture,
        config: &config,
        tokenizer: &tokenizer,
        pre,
        eos,
        padding,
        bos,
        add_bos_token: tokenizer_config.add_bos_token == Some(true) || llama,
        lineage,
        transformation: if exact {
            "mlx-affine-exact/1: every MLX affine weight's codes (u32 words as I32), scales \
             and biases copied byte for byte, every norm widened to f32 (exact)"
        } else if as_released {
            "bf16-as-released/1: every matrix and the embedding BF16 copied byte for byte as \
             released, every norm widened to f32 (exact)"
        } else {
            "q8_0-from-16-bit/1: every weight matrix to Q8_0 (lossy), every norm widened to \
             f32 (exact)"
        },
    })?;

    let mut metadata = metadata;
    // **An exact MLX file names no ggml quantization**: it holds none, so it does not claim
    // `MOSTLY_Q8_0` or a ggml quantization version.
    if exact {
        metadata
            .retain(|(key, _)| key != "general.file_type" && key != "general.quantization_version");
    }
    // **A file kept as released names ggml's `MOSTLY_BF16`** (32), as llama.cpp's converter writes a BF16 file.
    if as_released {
        for (key, value) in &mut metadata {
            if key == "general.file_type" {
                *value = WrittenValue::Uint32(32);
            }
        }
    }
    if llama {
        // **What the block is, in llama.cpp's own keys**, so llama.cpp runs the same file the same
        // way: no causal mask, the mean over every position, the rotary over the whole head, and
        // the vocabulary.
        let at = metadata
            .iter()
            .position(|(key, _)| key == "tokenizer.ggml.model")
            .unwrap_or(metadata.len());
        let mut keys = vec![
            (key("attention.causal"), WrittenValue::Bool(false)),
            // 1 is llama.cpp's `LLAMA_POOLING_TYPE_MEAN`.
            (key("pooling_type"), WrittenValue::Uint32(1)),
            (
                key("rope.dimension_count"),
                WrittenValue::Uint32(u32_of(head_dim, "head width")?),
            ),
            (
                key("vocab_size"),
                WrittenValue::Uint32(u32_of(config.vocab_size, "vocabulary")?),
            ),
        ];
        for (offset, entry) in keys.drain(..).enumerate() {
            metadata.insert(at + offset, entry);
        }
    }
    // **An embedding release says what it pools, in llama.cpp's own key** (ADR-0070: the serving host reads the
    // encoder's task from the file, never from its release): 3 is llama.cpp's `LLAMA_POOLING_TYPE_LAST`, the last
    // position's state Jina v5's own GGUF names too. A reranker's file declares none, which llama.cpp reads as a causal
    // model's logits (the yes/no cross-encoder).
    if matches!(
        profile,
        FrozenModelProfile::JinaV5SmallRetrievalQ8
            | FrozenModelProfile::JinaV5SmallTextMatchingQ8
            | FrozenModelProfile::JinaV5SmallRetrievalMlx4Bit
            | FrozenModelProfile::JinaV5SmallRetrievalMlx8Bit
    ) {
        let at = metadata
            .iter()
            .position(|(key, _)| key == "tokenizer.ggml.model")
            .unwrap_or(metadata.len());
        metadata.insert(at, (key("pooling_type"), WrittenValue::Uint32(3)));
    }
    if llama {
        declare_no_end_token(&mut metadata);
    }
    if let Some(template) = chat_template {
        let at = metadata
            .iter()
            .position(|(key, _)| key == "tokenizer.ggml.add_bos_token")
            .map_or(metadata.len(), |index| index + 1);
        metadata.insert(
            at,
            (
                "tokenizer.chat_template".to_owned(),
                WrittenValue::String(template),
            ),
        );
    }
    let mut report = write_converted(output, &metadata, &planned, &used, &computed)?;
    report.matches_profile =
        report.bytes == profile.file_len() && report.sha256 == profile.sha256();
    Ok(report)
}

/// What the metadata of a converted `qwen3`-family file is made of.
pub(crate) struct FamilyMetadata<'a> {
    pub(crate) architecture: &'a str,
    pub(crate) config: &'a HfConfig,
    pub(crate) tokenizer: &'a tenta_model_formats::HfTokenizer,
    pub(crate) pre: &'a str,
    pub(crate) eos: u32,
    pub(crate) padding: u32,
    pub(crate) bos: u32,
    /// Whether the tokenizer adds a beginning token itself (a Llama 3 release adds it through
    /// `tokenizer.json`'s template).
    pub(crate) add_bos_token: bool,
    pub(crate) lineage: &'a WeightLineage,
    /// The text of `tentaforge.lineage.transformation`.
    pub(crate) transformation: &'a str,
}

/// **The metadata every converted `qwen3`-family file begins with**: the architecture's shape
/// keys, the tokenizer and the lineage, in the order the pinned identities were written.
pub(crate) fn family_metadata(
    input: &FamilyMetadata<'_>,
) -> ServingResult<Vec<(String, WrittenValue)>> {
    let FamilyMetadata {
        architecture,
        config,
        tokenizer,
        pre,
        eos,
        padding,
        bos,
        lineage,
        ..
    } = *input;
    let key = |suffix: &str| format!("{architecture}.{suffix}");
    let u32_of = |value: u64, name: &str| {
        u32::try_from(value).map_err(|_| refused(format!("{name} does not fit 32 bits")))
    };
    let head_dim = head_width(config);
    let metadata: Vec<(String, WrittenValue)> = vec![
        (
            "general.architecture".to_owned(),
            WrittenValue::String(architecture.to_owned()),
        ),
        (
            "general.name".to_owned(),
            WrittenValue::String(lineage.repository.to_owned()),
        ),
        // 7 is ggml's `MOSTLY_Q8_0`.
        ("general.file_type".to_owned(), WrittenValue::Uint32(7)),
        (
            "general.quantization_version".to_owned(),
            WrittenValue::Uint32(2),
        ),
        (
            key("block_count"),
            WrittenValue::Uint32(u32_of(config.num_hidden_layers, "layers")?),
        ),
        (
            key("context_length"),
            WrittenValue::Uint32(u32_of(config.max_position_embeddings, "context")?),
        ),
        (
            key("embedding_length"),
            WrittenValue::Uint32(u32_of(config.hidden_size, "width")?),
        ),
        (
            key("feed_forward_length"),
            WrittenValue::Uint32(u32_of(config.intermediate_size, "feed-forward width")?),
        ),
        (
            key("attention.head_count"),
            WrittenValue::Uint32(u32_of(config.num_attention_heads, "heads")?),
        ),
        (
            key("attention.head_count_kv"),
            WrittenValue::Uint32(u32_of(config.num_key_value_heads, "key-value heads")?),
        ),
        (
            key("rope.freq_base"),
            WrittenValue::Float32(config.rope_theta as f32),
        ),
        (
            key("attention.layer_norm_rms_epsilon"),
            WrittenValue::Float32(config.rms_norm_eps as f32),
        ),
        (
            key("attention.key_length"),
            WrittenValue::Uint32(u32_of(head_dim, "head width")?),
        ),
        (
            key("attention.value_length"),
            WrittenValue::Uint32(u32_of(head_dim, "head width")?),
        ),
        (
            "tokenizer.ggml.model".to_owned(),
            WrittenValue::String("gpt2".to_owned()),
        ),
        (
            "tokenizer.ggml.pre".to_owned(),
            WrittenValue::String(pre.to_owned()),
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
            WrittenValue::Uint32(eos),
        ),
        (
            "tokenizer.ggml.padding_token_id".to_owned(),
            WrittenValue::Uint32(padding),
        ),
        (
            "tokenizer.ggml.bos_token_id".to_owned(),
            WrittenValue::Uint32(bos),
        ),
        (
            "tokenizer.ggml.add_bos_token".to_owned(),
            WrittenValue::Bool(input.add_bos_token),
        ),
        (
            "tentaforge.lineage.repository".to_owned(),
            WrittenValue::String(lineage.repository.to_owned()),
        ),
        (
            "tentaforge.lineage.revision".to_owned(),
            WrittenValue::String(lineage.revision.to_owned()),
        ),
        (
            "tentaforge.lineage.files".to_owned(),
            WrittenValue::StringArray(
                lineage
                    .files
                    .iter()
                    .map(|file| format!("{} {} {}", file.path, file.bytes, hex(&file.sha256)))
                    .collect(),
            ),
        ),
        (
            "tentaforge.lineage.transformation".to_owned(),
            WrittenValue::String(input.transformation.to_owned()),
        ),
        (
            "tentaforge.lineage.quality".to_owned(),
            WrittenValue::String(format!(
                "{}; {}; worst measured {} on the CPU reference; {}",
                lineage.quality.evaluation,
                lineage.quality.rule,
                lineage.quality.measured_worst,
                lineage.quality.evidence
            )),
        ),
    ];
    Ok(metadata)
}

/// **Writes a converted GGUF** beside `output` and renames it into place when complete: the
/// metadata, then each planned tensor in order, from `used` (a source tensor and how it is
/// written) or, for a `None` entry, from the next of `computed` (an `f32` tensor the conversion
/// derived). The report's `matches_profile` is the caller's to set.
pub(crate) fn write_converted(
    output: &Path,
    metadata: &[(String, WrittenValue)],
    planned: &[PlannedTensor],
    used: &[Option<(&SourceTensor, Encoding)>],
    computed: &[Vec<f32>],
) -> ServingResult<ConversionReport> {
    let partial = output.with_extension("gguf.partial");
    let file = File::create(&partial)
        .map_err(|error| refused(format!("{}: {error}", partial.display())))?;
    let mut hashing = Hashing {
        inner: BufWriter::new(file),
        hasher: Sha256::new(),
    };
    let written = write_gguf(&mut hashing, metadata, planned, |index, buffer| {
        if let Some(Some((tensor, Encoding::Raw(_)))) = used.get(index) {
            buffer.extend_from_slice(&stored_bytes(tensor).map_err(|refusal| refusal.to_string())?);
            return Ok(());
        }
        let (values, encoding) = match used.get(index) {
            Some(Some((tensor, encoding))) => (
                widened(tensor).map_err(|refusal| refusal.to_string())?,
                encoding,
            ),
            Some(None) => (
                computed
                    .get(index - (used.len() - computed.len()))
                    .cloned()
                    .ok_or_else(|| "a computed tensor past the plan".to_owned())?,
                &Encoding::F32,
            ),
            None => return Err("a tensor index past the plan".to_owned()),
        };
        match encoding {
            Encoding::Raw(_) => return Err("a raw tensor took the widening path".to_owned()),
            Encoding::F32 => {
                for value in values {
                    buffer.extend_from_slice(&value.to_le_bytes());
                }
            }
            Encoding::Q8_0 | Encoding::Q8_0Rope(_) => {
                let values = match encoding {
                    Encoding::Q8_0Rope(heads) => {
                        let columns = planned
                            .get(index)
                            .and_then(|tensor| tensor.dimensions.first().copied())
                            .ok_or_else(|| "a permuted tensor with no width".to_owned())?;
                        rope_permuted(&values, *heads, columns)?
                    }
                    _ => values,
                };
                for block in values.as_chunks::<{ tenta_quant::Q8_0_ELEMENTS }>().0 {
                    let coded = tenta_quant::encode_q8_0_block(block)
                        .ok_or_else(|| "a weight that is not a finite number".to_owned())?;
                    buffer.extend_from_slice(&coded);
                }
            }
        }
        Ok(())
    })
    .map_err(|error| refused(error.to_string()))?;
    hashing
        .flush()
        .map_err(|error| refused(format!("{}: {error}", partial.display())))?;
    let sha256: [u8; 32] = hashing.hasher.finalize().into();
    std::fs::rename(&partial, output)
        .map_err(|error| refused(format!("{}: {error}", output.display())))?;
    Ok(ConversionReport {
        output: output.to_path_buf(),
        bytes: written,
        sha256,
        tensors: planned.len(),
        matches_profile: false,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        Encoding, MapRow, mlx_affine_plan, qwen3_plan, rope_permuted, verify_pinned_release,
    };
    use tenta_model_formats::{QuantizationType, SafetensorsDtype};

    #[test]
    #[ignore = "reads the pinned Gemma Q8 GGUF and writes its canonical first-cell identity"]
    fn canonicalize_real_gemma_q8_gguf() {
        let lineage = tenta_core_types::FrozenModelProfile::EmbeddingGemma2Q8
            .lineage()
            .expect("the original GGUF lineage");
        let report = super::canonicalize_gemma_gguf(
            tenta_core_types::FrozenModelProfile::EmbeddingGemma2Q8,
            lineage,
            std::path::Path::new(tenta_test_models::path(
                "bench/ggml-org__embeddinggemma-2-GGUF",
            )),
            std::path::Path::new(tenta_test_models::path(
                "bench/embeddinggemma-2-Q8_0-canonical.gguf",
            )),
        )
        .expect("the pinned Q8 source canonicalizes");
        println!(
            "canonical bytes={} sha256={} tensors={}",
            report.bytes,
            super::hex(&report.sha256),
            report.tensors
        );
    }

    /// A one-layer `qwen3` configuration of jina's widths.
    fn one_layer_plan() -> Vec<MapRow> {
        let config = tenta_model_formats::read_hf_config(
            br#"{"model_type":"qwen3","hidden_size":1024,"intermediate_size":3072,
                "num_hidden_layers":1,"num_attention_heads":16,"num_key_value_heads":8,
                "head_dim":128,"max_position_embeddings":32768,"vocab_size":151936,
                "rms_norm_eps":1e-06,"rope_theta":3500000,"tie_word_embeddings":true}"#,
        )
        .expect("a config");
        qwen3_plan(&config).expect("a plan")
    }

    /// The stored dtype and shape an MLX release at `bits` and `group` would answer for a
    /// published name, with the scales of `blk_scales` in `scale_dtype`.
    fn mlx_release(
        plan: &[MapRow],
        bits: u64,
        group: u64,
        scale_dtype: SafetensorsDtype,
        bias_dtype: SafetensorsDtype,
    ) -> impl Fn(&str) -> Option<(SafetensorsDtype, Vec<u64>)> + '_ {
        move |published: &str| {
            let (base, part) = published.rsplit_once('.')?;
            let (_, _, encoding, shape) = plan
                .iter()
                .find(|(_, known, ..)| known.strip_suffix(".weight") == Some(base))?;
            match (encoding, part, shape.as_slice()) {
                (Encoding::F32, "weight", _) => Some((SafetensorsDtype::F32, shape.clone())),
                (Encoding::Q8_0, "weight", [rows, columns]) => {
                    Some((SafetensorsDtype::U32, vec![*rows, columns * bits / 32]))
                }
                (Encoding::Q8_0, "scales", [rows, columns]) => {
                    Some((scale_dtype, vec![*rows, columns / group]))
                }
                (Encoding::Q8_0, "biases", [rows, columns]) => {
                    Some((bias_dtype, vec![*rows, columns / group]))
                }
                _ => None,
            }
        }
    }

    /// **An MLX release's map is three raw tensors a matrix and its norms as they are**: the code
    /// words `I32 [rows, words]` and the scales and biases in their own dtype `[rows, groups]` under
    /// llama.cpp's names, 29 tensors for one layer. Seven bits, group 16, biases of another dtype
    /// and codes that are not `u32` words are refused.
    ///
    /// Mutation caught: a width or group outside MLX's, a sidecar dtype not compared with its
    /// sibling, or a raw tensor given a converted type.
    #[test]
    fn an_mlx_release_maps_to_three_raw_tensors_a_matrix() {
        let plan = one_layer_plan();
        let find = mlx_release(&plan, 4, 64, SafetensorsDtype::F32, SafetensorsDtype::F32);
        let affine = mlx_affine_plan(plan.clone(), &find).expect("an MLX release");
        assert_eq!(affine.len(), 4 + 7 * 3 + 3 + 1);
        let row = |name: &str| {
            affine
                .iter()
                .find(|(gguf, ..)| gguf == name)
                .map(|(_, published, encoding, shape)| {
                    (published.clone(), *encoding, shape.clone())
                })
                .expect(name)
        };
        assert_eq!(
            row("blk.0.ffn_down.weight"),
            (
                "layers.0.mlp.down_proj.weight".to_owned(),
                Encoding::Raw(QuantizationType::I32),
                vec![1024, 384]
            )
        );
        assert_eq!(
            row("token_embd.scales"),
            (
                "embed_tokens.scales".to_owned(),
                Encoding::Raw(QuantizationType::F32),
                vec![151_936, 16]
            )
        );
        assert_eq!(row("blk.0.attn_norm.weight").1, Encoding::F32);
        let bf16 = mlx_release(&plan, 8, 32, SafetensorsDtype::Bf16, SafetensorsDtype::Bf16);
        let wide = mlx_affine_plan(plan.clone(), &bf16).expect("8 bits at group 32");
        assert!(
            wide.iter()
                .any(|(gguf, _, encoding, _)| gguf == "blk.0.attn_q.biases"
                    && *encoding == Encoding::Raw(QuantizationType::Bf16))
        );
        for (bits, group, scales, biases) in [
            (7, 64, SafetensorsDtype::F32, SafetensorsDtype::F32),
            (4, 16, SafetensorsDtype::F32, SafetensorsDtype::F32),
            (4, 64, SafetensorsDtype::F32, SafetensorsDtype::F16),
            (4, 64, SafetensorsDtype::I32, SafetensorsDtype::I32),
        ] {
            let find = mlx_release(&plan, bits, group, scales, biases);
            assert!(
                mlx_affine_plan(plan.clone(), &find).is_err(),
                "{bits} bits, group {group}, {scales:?}/{biases:?}"
            );
        }
        let codes_as_floats = |published: &str| {
            find(published).map(|(dtype, shape)| {
                (
                    if dtype == SafetensorsDtype::U32 {
                        SafetensorsDtype::F32
                    } else {
                        dtype
                    },
                    shape,
                )
            })
        };
        assert!(mlx_affine_plan(plan.clone(), &codes_as_floats).is_err());
    }

    /// **A Llama conversion declares `add_eos_token = false` right after the begin-token key**
    /// (Nemotron review L-7): the release's template appends nothing, and an end token would move
    /// every answer.
    ///
    /// Mutation caught: the value written `true`, the key left out, or placed elsewhere.
    #[test]
    fn a_llama_conversion_declares_that_it_adds_no_end_token() {
        use super::{WrittenValue, declare_no_end_token};
        let mut metadata = vec![
            (
                "tokenizer.ggml.bos_token_id".to_owned(),
                WrittenValue::Uint32(1),
            ),
            (
                "tokenizer.ggml.add_bos_token".to_owned(),
                WrittenValue::Bool(true),
            ),
            (
                "tentaforge.lineage.repository".to_owned(),
                WrittenValue::Bool(false),
            ),
        ];
        declare_no_end_token(&mut metadata);
        let keys: Vec<&str> = metadata.iter().map(|(key, _)| key.as_str()).collect();
        assert_eq!(
            keys,
            [
                "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.add_bos_token",
                "tokenizer.ggml.add_eos_token",
                "tentaforge.lineage.repository",
            ]
        );
        assert!(matches!(metadata[2].1, WrittenValue::Bool(false)));
    }

    /// **llama.cpp's permutation of a Llama head**, on a head of four rows: rows `[a, b, c, d]`
    /// (the two halves `[a, b]` and `[c, d]`) become `[a, c, b, d]`, the pairs adjacent; two heads
    /// are permuted each on its own. A head of odd rows is refused.
    ///
    /// Mutation caught: pairing across heads, or the halves swapped.
    #[test]
    fn a_llama_head_is_permuted_as_llama_cpp_permutes_it() {
        let values: Vec<f32> = (0..16).map(|value| value as f32).collect();
        // two heads of four rows of two columns
        assert_eq!(
            rope_permuted(&values, 2, 2).expect("whole heads"),
            vec![
                0., 1., 4., 5., 2., 3., 6., 7., 8., 9., 12., 13., 10., 11., 14., 15.
            ]
        );
        assert!(rope_permuted(&values, 3, 2).is_err());
    }
    use tenta_core_types::{
        PinnedSourceFile, WeightLineage, WeightQualityProfile, WeightTransformation,
    };

    /// SHA-256 of the three bytes `abc` (FIPS 180-2, appendix B.1).
    const ABC: [u8; 32] = [
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22,
        0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00,
        0x15, 0xad,
    ];

    const LINEAGE: WeightLineage = WeightLineage {
        repository: "test/abc",
        revision: "0000000000000000000000000000000000000000",
        files: &[PinnedSourceFile {
            path: "config.json",
            bytes: 3,
            sha256: ABC,
        }],
        transformation: WeightTransformation::Q8_0FromSixteenBit,
        quality: WeightQualityProfile {
            evaluation: "none",
            rule: "none",
            measured_worst: 0.0,
            evidence: "none",
        },
    };

    /// **A source directory is the pinned release only byte for byte**: the exact file is
    /// accepted; one changed byte, one extra byte or a missing file is refused, naming the file.
    #[test]
    fn only_the_exact_pinned_files_are_accepted() {
        let directory =
            std::env::temp_dir().join(format!("tenta-convert-pin-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("a directory");
        let file = directory.join("config.json");
        std::fs::write(&file, b"abc").expect("written");
        verify_pinned_release(&LINEAGE, &directory).expect("the exact file");
        for wrong in [&b"abd"[..], b"abcd"] {
            std::fs::write(&file, wrong).expect("written");
            let refused = verify_pinned_release(&LINEAGE, &directory).expect_err("refused");
            assert!(refused.to_string().contains("config.json"), "{refused}");
        }
        std::fs::remove_file(&file).expect("removed");
        assert!(verify_pinned_release(&LINEAGE, &directory).is_err());
        std::fs::remove_dir(&directory).expect("removed");
    }

    /// **The qwen3 map names 11 tensors a layer plus the embedding and the output norm**, with
    /// the shapes the configuration implies — 310 for the 28-layer models — and every published
    /// name once.
    #[test]
    fn the_qwen3_map_covers_every_tensor_once() {
        let config = tenta_model_formats::read_hf_config(
            br#"{"model_type":"qwen3","hidden_size":1024,"intermediate_size":3072,
                "num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,
                "head_dim":128,"max_position_embeddings":40960,"vocab_size":151669,
                "rms_norm_eps":1e-06,"rope_theta":1000000,"tie_word_embeddings":true}"#,
        )
        .expect("a config");
        let plan = qwen3_plan(&config).expect("a plan");
        assert_eq!(plan.len(), 310);
        let query = plan
            .iter()
            .find(|(gguf, ..)| gguf == "blk.27.attn_q.weight")
            .expect("the last query");
        assert_eq!(query.1, "layers.27.self_attn.q_proj.weight");
        assert_eq!(query.3, [2048, 1024]);
        for (index, row) in plan.iter().enumerate() {
            assert!(
                plan[index + 1..]
                    .iter()
                    .all(|other| other.1 != row.1 && other.0 != row.0)
            );
        }
    }

    /// **A 16-bit release kept as released writes every matrix as its own `BF16` bytes**: every row the `Q8_0` road
    /// encodes (the seven matrices of a layer and the tied embedding) becomes `Raw(BF16)`, and every norm stays the
    /// exact `F32` widening, under the same names and shapes as the `Q8_0` map.
    ///
    /// Mutation caught: a matrix row left `Q8_0` (the release re-quantized) or a norm copied raw.
    #[test]
    fn a_bf16_release_maps_every_matrix_to_its_own_bytes() {
        let plan = one_layer_plan();
        let kept = super::bf16_as_released_plan(plan.clone());
        assert_eq!(kept.len(), plan.len());
        let mut matrices = 0;
        for ((gguf, published, encoding, shape), (q8_gguf, q8_published, q8_encoding, q8_shape)) in
            kept.iter().zip(&plan)
        {
            assert_eq!((gguf, published, shape), (q8_gguf, q8_published, q8_shape));
            match q8_encoding {
                Encoding::Q8_0 => {
                    assert_eq!(*encoding, Encoding::Raw(QuantizationType::Bf16), "{gguf}");
                    matrices += 1;
                }
                Encoding::F32 => assert_eq!(*encoding, Encoding::F32, "{gguf}"),
                other => panic!("{gguf}: the qwen3 map holds no {other:?}"),
            }
        }
        assert_eq!(matrices, 7 + 1, "seven matrices a layer and the embedding");
    }

    /// **The converted `BF16` reranker holds the release's own bytes** (ignored: it reads the 8 GB converted file
    /// whole, and the matrices it compares from the release in the Hugging Face hub cache). Each compared matrix is
    /// `BF16` in the file with the SHA-256 of the safetensors tensor's stored bytes; each compared norm is `F32`
    /// with the SHA-256 of its exact widening. Skipped, with a note, where either file is absent.
    #[test]
    #[ignore = "reads the converted 8 GB Qwen3-Reranker 4B BF16 file and its release"]
    fn a_bf16_release_keeps_every_matrix_byte_for_byte() {
        use sha2::{Digest, Sha256};
        let profile = tenta_core_types::FrozenModelProfile::Qwen3Reranker4BBf16;
        let lineage = profile.lineage().expect("a converted profile");
        let converted = std::path::Path::new(tenta_test_models::path(
            "hf-embed/converted/Qwen3-Reranker-4B-BF16.gguf",
        ));
        let snapshot = tenta_fetch::HubCaches::from_environment()
            .read
            .iter()
            .map(|cache| {
                cache
                    .join(format!("models--{}", lineage.repository.replace('/', "--")))
                    .join("snapshots")
                    .join(lineage.revision)
            })
            .find(|directory| directory.is_dir());
        let (true, Some(source)) = (converted.is_file(), snapshot) else {
            eprintln!(
                "skipped: the converted file ({}) or {} at {} in a hub cache is absent",
                converted.display(),
                lineage.repository,
                lineage.revision
            );
            return;
        };
        let tenta_model_formats::GgufReadOutcome::Ready(ready) =
            crate::convert_hybrid::read_gguf(converted)
                .expect("a GGUF")
                .into_ready()
        else {
            panic!("no completed read");
        };
        let document = ready.document();
        assert_eq!(document.file_len(), profile.file_len());
        assert_eq!(document.sha256(), profile.sha256());
        let sources = super::source_tensors(lineage, &source).expect("the pinned release");
        let digest_of = |gguf: &str| {
            let index = document
                .tensors()
                .iter()
                .position(|tensor| tensor.name == gguf)
                .expect(gguf);
            (
                document.tensors()[index].quantization,
                document.tensor_sha256(index).expect("a tensor digest"),
            )
        };
        let source_of = |published: &str| {
            &sources
                .iter()
                .find(|(name, _)| name == published)
                .expect(published)
                .1
        };
        for (gguf, published) in [
            ("token_embd.weight", "model.embed_tokens.weight"),
            (
                "blk.0.attn_q.weight",
                "model.layers.0.self_attn.q_proj.weight",
            ),
            (
                "blk.17.attn_v.weight",
                "model.layers.17.self_attn.v_proj.weight",
            ),
            (
                "blk.35.ffn_down.weight",
                "model.layers.35.mlp.down_proj.weight",
            ),
        ] {
            let tensor = source_of(published);
            assert_eq!(tensor.dtype, SafetensorsDtype::Bf16, "{published}");
            let expected: [u8; 32] =
                Sha256::digest(super::stored_bytes(tensor).expect("stored")).into();
            assert_eq!(
                digest_of(gguf),
                (QuantizationType::Bf16, expected),
                "{gguf}"
            );
        }
        for (gguf, published) in [
            ("output_norm.weight", "model.norm.weight"),
            (
                "blk.35.attn_k_norm.weight",
                "model.layers.35.self_attn.k_norm.weight",
            ),
        ] {
            let widened: Vec<u8> = super::widened(source_of(published))
                .expect("widened")
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            let expected: [u8; 32] = Sha256::digest(widened).into();
            assert_eq!(digest_of(gguf), (QuantizationType::F32, expected), "{gguf}");
        }
    }
}
