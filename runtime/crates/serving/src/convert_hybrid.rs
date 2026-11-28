// =============================================================================
// File: convert_hybrid.rs
// Description: Converts a published safetensors release of the Qwen 3.8 27B hybrid into the exact GGUF its frozen profile names: AMD's Quark W4A4 MXFP4 export (every code and E8M0 scale carried unchanged, TF-P02-095, ADR-0016 amendment of 2026-10-16) and the compressed-tensors NVFP4 export (every NVFP4 code and E4M3 block scale, every FP8 E4M3 code and BF16 channel scale and every BF16 matrix carried unchanged, TF-P02-139); the value heads put in the tiled order the hybrid engines read.
// Example: let report = convert_quark_mxfp4(profile, lineage, source_dir, &out)?;
// =============================================================================

//! **One name map, two releases.** Both releases publish the Hugging Face `Qwen3_5` names of the
//! same 64-layer hybrid; what differs is how each matrix is stored. The donor `Q4_K_M` GGUF's
//! tensor directory decides which GGUF tensors exist (851: the text model, no vision tower, no
//! multi-token prediction head) and its metadata and tokenizer are kept; each GGUF tensor is read
//! from the published name [`plan_rows`] gives it, in the form the release stores it in.
//!
//! **Quark MXFP4 ([`convert_quark_mxfp4`]), exact.** Every decoder matrix is the export's own E2M1
//! codes and E8M0 scales. The export packs two codes a byte, element `2j` in the low nibble and
//! `2j + 1` in the high one, one scale byte per 32 elements of a row (`pack_method: reorder`;
//! proven on the real file against the independent `Q8_0` file of the same model,
//! `evidence/TF-P02-095/mxfp4/README.md`). ggml's `MXFP4` block (type 39) holds the same 32 codes
//! as element `j` low and `j + 16` high under the same scale byte, so the conversion moves nibbles
//! and changes no value. The embedding and the head stay BF16, bit for bit. AWQ is folded into the
//! export's weights (the post-attention norm scales the gate and up inputs, the up rows the down
//! input), so there is no pre-scale to carry.
//!
//! **Compressed-tensors NVFP4 ([`convert_compressed_nvfp4`]), the 4-bit part exact.** The
//! `nvfp4-pack-quantized` matrices store `weight_packed` (`U8 [rows, columns / 2]`, element `2j` in
//! the low nibble, OCP E2M1 codes), `weight_scale` (`F8_E4M3 [rows, columns / 16]`, one block scale
//! per 16 elements) and `weight_global_scale` (`F32 [1]`); an element is
//! `e2m1 · e4m3(scale) / global` (proven on the real file against the BF16 base model,
//! `evidence/TF-P02-139/`). ggml's `NVFP4` block (type 40) is four such groups of 16 under their
//! four scale bytes, element `j` of group `s` in the low nibble of byte `8s + j` and element `j + 8`
//! in its high nibble, and the tensor scale beside it (`<name>.scale`, `F32 [1]`) multiplies: the
//! codes and block scales move unchanged and the tensor scale is `1 / global` rounded once to
//! `f32`; its static activation scale is written beside it as llama.cpp writes it,
//! `<name>.input_scale` (`F32 [1]`) `= 1 / input_global_scale` rounded once.
//!
//! **The `float-quantized` matrices are carried as released** (owner decision of 2026-11-13): their
//! `F8_E4M3 [rows, columns]` codes and their `BF16 [rows, 1]` channel scale move byte for byte.
//! ggml has no FP8 type, so the codes are carried as GGUF `I8` (one byte an element, as the MLX
//! files carry their code words as `I32`) and the scale beside them as `<name>.weight_scale`
//! (`BF16 [rows]`, row `r` the scale of code row `r`); the frozen profile gives the pair its one
//! meaning, registry identity `fp8-e4m3-channel`: weight `[r, c]` is `e4m3(code[r, c]) · scale[r]`.
//! Their activations are dynamic (`input_activations: dynamic, strategy token`, FP8 E4M3 a token),
//! so the release holds no activation scale for them. The 16-bit matrices (`in_proj_a`,
//! `in_proj_b`, the embedding) stay BF16, bit for bit (owner rule of 2026-11-13: every release
//! keeps its own quantization; a backend without the product converts at load). The release's key and value
//! cache scales (`k_scale`, `v_scale`, a static FP8 cache per tensor) are not read: every engine
//! keeps a scale a position and key head, computed as it writes the cache.
//!
//! **Both.** The norms are widened to `f32` and, where llama.cpp's `qwen35` converter adds one to a
//! Qwen3.5 zero-centred norm, one is added in `f32` — exact for every value these files hold.
//! `ssm_a` is `−exp(A_log)` computed in `f64` and rounded once to `f32`.
//!
//! **The value heads.** Hugging Face stores the 48 recurrent value heads grouped by the 16 key
//! heads they share (head `h` reads key head `h / 3`); llama.cpp's file and every engine here read
//! them tiled (head `j` reads key head `j % 16`). So value head `j` of the converted file is source
//! head `(j % 16) · 3 + j / 16`, in `in_proj_qkv`'s value rows, `in_proj_z`, `in_proj_a`,
//! `in_proj_b`, `A_log`, `dt_bias`, the convolution's value channels and `out_proj`'s columns. A
//! head is 128 elements: four whole MXFP4 blocks or eight whole NVFP4 groups of a column range, so
//! moving `out_proj`'s columns moves whole blocks with their scales; an FP8 matrix moves its codes
//! (its channel scale is a row's, and a column move leaves it in place). Rows are independent, so
//! moving rows is exact, an FP8 row's scale moving with it.
//!
//! **What is not read.** The vision tower and the MTP head (`mtp.*`) are not text decoding and stay
//! out of the file. The metadata and the tokenizer are the pinned `Q4_K_M` GGUF's — the same
//! vocabulary and merges as the release's own `tokenizer.json`, which the conversion checks —
//! with its quantization keys removed; the chat template is the release's own
//! `chat_template.jinja` (the Quark export's equals the donor's, which the conversion checks).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use sha2::{Digest, Sha256};
use tenta_core_types::WeightLineage;
use tenta_model_formats::{
    PlannedTensor, QuantizationType, SafetensorsDtype, WrittenValue, write_gguf,
};

use crate::FrozenModelProfile;
use crate::convert::{
    ConversionReport, Hashing, SourceTensor, hex, read_hf_tokenizer_bytes, refused,
    retained_gguf_metadata, source_tensors, stored_bytes, verify_pinned_release,
};
use crate::error::ServingResult;

/// Elements one MXFP4 block covers.
pub const MXFP4_BLOCK: usize = 32;
/// Elements one NVFP4 block scale covers.
pub const NVFP4_GROUP: usize = 16;
use tenta_execution_artifact::{
    GGML_MXFP4_BLOCK_BYTES, GGML_NVFP4_BLOCK_BYTES, GGML_NVFP4_BLOCK_ELEMENTS,
};

/// **One row of the export re-laid into ggml `MXFP4` blocks**: `codes` is the row's `columns / 2`
/// bytes (element `2j` low, `2j + 1` high), `scales` its `columns / 32` E8M0 bytes.
pub fn ggml_mxfp4_row(codes: &[u8], scales: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
    let (blocks, rest) = codes.as_chunks::<16>();
    if !rest.is_empty() || blocks.len() != scales.len() {
        return Err(format!(
            "{} code bytes do not make {} blocks",
            codes.len(),
            scales.len()
        ));
    }
    for (block, scale) in blocks.iter().zip(scales) {
        out.push(*scale);
        // element 2k is the low nibble of byte k and 2k + 1 the high one; the ggml block holds
        // element j low and j + 16 high in byte j
        let mut elements = [0_u8; 32];
        for (pair, byte) in elements.as_chunks_mut::<2>().0.iter_mut().zip(block) {
            *pair = [byte & 15, byte >> 4];
        }
        let (low, high) = elements.split_at(16);
        out.extend(low.iter().zip(high).map(|(low, high)| low | (high << 4)));
    }
    Ok(())
}

/// **One row of a compressed-tensors NVFP4 matrix re-laid into ggml `NVFP4` blocks**: `codes` is
/// the row's `columns / 2` bytes (element `2j` low, `2j + 1` high), `scales` its `columns / 16`
/// E4M3 bytes. A ggml block is the four scale bytes of its four groups of 16, then for each group
/// `s` eight bytes, byte `8s + j` holding element `j` low and element `j + 8` high. A scale byte
/// with its sign bit set or `0x7f` (a NaN) is refused: ggml's scale is unsigned.
pub fn ggml_nvfp4_row(codes: &[u8], scales: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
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

/// An OCP E4M3 ("fn": bias 7, no infinity) byte's value, exactly; `None` for the two NaN bytes.
fn e4m3(byte: u8) -> Option<f32> {
    let exponent = i32::from((byte >> 3) & 0x0f);
    let mantissa = f32::from(byte & 0x07);
    if exponent == 15 && byte & 0x07 == 7 {
        return None;
    }
    let magnitude = if exponent == 0 {
        mantissa * 2_f32.powi(-9)
    } else {
        (8.0 + mantissa) * 2_f32.powi(exponent - 10)
    };
    Some(if byte & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    })
}

/// **The source value head behind converted head `j`**: tiled order from grouped order.
#[must_use]
pub const fn grouped_head(j: usize, key_heads: usize, value_heads: usize) -> usize {
    (j % key_heads) * (value_heads / key_heads) + j / key_heads
}

/// The value-head permutation of a recurrence of `key_heads` over `value_heads`.
#[must_use]
pub fn value_head_order(key_heads: usize, value_heads: usize) -> Vec<usize> {
    (0..value_heads)
        .map(|j| grouped_head(j, key_heads, value_heads))
        .collect()
}

/// Which published release the weights are read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Release {
    /// AMD's Quark W4A4 export: every decoder matrix MXFP4, the embedding and head BF16.
    QuarkMxfp4,
    /// A compressed-tensors export: `nvfp4-pack-quantized`, `float-quantized` (E4M3 under a channel
    /// scale) and 16-bit matrices, per tensor.
    CompressedNvfp4,
}

/// How a matrix is stored in the release, and so how it is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stored {
    /// Quark's E2M1 codes and E8M0 scales, carried into ggml `MXFP4`.
    QuarkMxfp4,
    /// Compressed-tensors NVFP4 codes and E4M3 block scales, carried into ggml `NVFP4`, its tensor
    /// scale written beside it.
    Nvfp4,
    /// E4M3 codes under a BF16 channel scale, carried code for code (`I8`) with the scale beside.
    Fp8Channel,
    /// BF16 values, carried as stored.
    Bf16,
}

impl Stored {
    const fn written(self) -> QuantizationType {
        match self {
            Self::QuarkMxfp4 => QuantizationType::Mxfp4,
            Self::Nvfp4 => QuantizationType::Nvfp4,
            Self::Fp8Channel => QuantizationType::I8,
            Self::Bf16 => QuantizationType::Bf16,
        }
    }
}

/// How one converted tensor is produced from its source.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Plan {
    /// A matrix: `rows` of `columns`, rows taken in `row_order` (identity when `None`), and within
    /// each row the column heads of `head_width` elements taken in `head_order` (identity when
    /// `None`), read as the release stores it.
    Matrix {
        rows: usize,
        columns: usize,
        row_order: Option<Vec<usize>>,
        head_order: Option<(Vec<usize>, usize)>,
        stored: Stored,
    },
    /// The tensor scale of an NVFP4 matrix: `1 / weight_global_scale`, one `f32`.
    TensorScale,
    /// The static activation scale of an NVFP4 matrix: `1 / input_global_scale`, one `f32`.
    InputScale,
    /// The BF16 channel scale of an FP8 matrix, bit for bit, its rows in `row_order`.
    ChannelScale {
        rows: usize,
        row_order: Option<Vec<usize>>,
    },
    /// BF16 bits as stored.
    Bf16,
    /// A norm widened to `f32`, plus one when `offset`.
    Norm { offset: bool },
    /// `-exp(A_log)` per value head, in converted head order.
    NegExp { order: Vec<usize> },
    /// A vector widened to `f32`, in converted head order.
    Ordered { order: Vec<usize> },
    /// The depthwise convolution `[channels, 1, kernel]` as `[channels, kernel]`, value channels
    /// in converted head order.
    Conv {
        kernel: usize,
        channel_order: Vec<usize>,
    },
}

struct Row {
    gguf: String,
    /// The published tensor (a norm, a vector), or for a matrix the published module whose
    /// `.weight`, `.weight_packed`, `.weight_scale` and `.weight_global_scale` hold it.
    source: String,
    plan: Plan,
}

/// Rows `0..fixed` in place, then `heads` blocks of `width` rows in `order`.
fn heads_after(fixed: usize, order: &[usize], width: usize) -> Vec<usize> {
    let mut rows: Vec<usize> = (0..fixed).collect();
    for head in order {
        rows.extend(fixed + head * width..fixed + (head + 1) * width);
    }
    rows
}

/// What a release answers for a published name: the stored dtype and shape.
type StoredLookup<'a> = &'a dyn Fn(&str) -> Option<(SafetensorsDtype, Vec<u64>)>;

/// The donor's geometry this conversion needs.
struct Geometry {
    layers: usize,
    interval: usize,
    key_heads: usize,
    value_heads: usize,
    state: usize,
}

fn unsigned(document: &tenta_model_formats::GgufDocument, key: &str) -> ServingResult<usize> {
    match document.metadata(key) {
        Some(tenta_model_formats::MetadataValue::Unsigned(value)) => {
            usize::try_from(*value).map_err(|_| refused(format!("{key} does not fit usize")))
        }
        _ => Err(refused(format!("the metadata GGUF declares no {key}"))),
    }
}

/// **How `module` is stored in the release**, held to the `[rows, columns]` the GGUF tensor needs.
fn stored_form(
    release: Release,
    module: &str,
    rows: usize,
    columns: usize,
    find: StoredLookup<'_>,
) -> ServingResult<Stored> {
    let (rows, columns) = (rows as u64, columns as u64);
    let refuse = |what: &str| {
        refused(format!(
            "`{module}` is not stored as {what} of [{rows}, {columns}]"
        ))
    };
    let weight = find(&format!("{module}.weight"));
    let scale = find(&format!("{module}.weight_scale"));
    match release {
        Release::QuarkMxfp4 => {
            let whole = weight == Some((SafetensorsDtype::U8, vec![rows, columns / 2]))
                && scale
                    == Some((
                        SafetensorsDtype::U8,
                        vec![rows, columns / MXFP4_BLOCK as u64],
                    ))
                && columns.is_multiple_of(MXFP4_BLOCK as u64);
            whole
                .then_some(Stored::QuarkMxfp4)
                .ok_or_else(|| refuse("Quark MXFP4 codes and scales"))
        }
        Release::CompressedNvfp4 => {
            if let Some(packed) = find(&format!("{module}.weight_packed")) {
                let whole = packed == (SafetensorsDtype::U8, vec![rows, columns / 2])
                    && scale
                        == Some((
                            SafetensorsDtype::F8E4M3,
                            vec![rows, columns / NVFP4_GROUP as u64],
                        ))
                    && find(&format!("{module}.weight_global_scale"))
                        == Some((SafetensorsDtype::F32, vec![1]))
                    && find(&format!("{module}.input_global_scale"))
                        == Some((SafetensorsDtype::F32, vec![1]))
                    && columns.is_multiple_of(GGML_NVFP4_BLOCK_ELEMENTS as u64);
                return whole.then_some(Stored::Nvfp4).ok_or_else(|| {
                    refuse("NVFP4 codes, block scales, a global scale and an input scale")
                });
            }
            match weight {
                Some((SafetensorsDtype::F8E4M3, shape))
                    if shape == [rows, columns]
                        && scale == Some((SafetensorsDtype::Bf16, vec![rows, 1])) =>
                {
                    Ok(Stored::Fp8Channel)
                }
                Some((SafetensorsDtype::Bf16, shape))
                    if shape == [rows, columns] && scale.is_none() =>
                {
                    Ok(Stored::Bf16)
                }
                _ => Err(refuse("NVFP4, E4M3 under a channel scale or BF16 values")),
            }
        }
    }
}

/// **The conversion plan**: one row per donor tensor, in the donor's order, each NVFP4 matrix
/// followed by its tensor scale; every source checked against what the plan reads.
fn plan_rows(
    document: &tenta_model_formats::GgufDocument,
    geometry: &Geometry,
    release: Release,
    find: StoredLookup<'_>,
) -> ServingResult<Vec<(Row, PlannedTensor)>> {
    let order = value_head_order(geometry.key_heads, geometry.value_heads);
    let key_span = geometry.key_heads * geometry.state;
    let mut rows = Vec::with_capacity(document.tensors().len());
    for tensor in document.tensors() {
        let name = tensor.name.as_str();
        let shape: Vec<usize> = tensor
            .dimensions
            .iter()
            .rev()
            .map(|dimension| *dimension as usize)
            .collect();
        let matrix = |module: String,
                      row_order: Option<Vec<usize>>,
                      head_order: Option<(Vec<usize>, usize)>|
         -> ServingResult<(String, Plan)> {
            let [rows, columns] = shape.as_slice() else {
                return Err(refused(format!("`{name}` is not a matrix")));
            };
            let stored = stored_form(release, &module, *rows, *columns, find)?;
            Ok((
                module,
                Plan::Matrix {
                    rows: *rows,
                    columns: *columns,
                    row_order,
                    head_order,
                    stored,
                },
            ))
        };
        let (source, plan) = if name == "token_embd.weight" || name == "output.weight" {
            let module = if name == "output.weight" {
                "lm_head"
            } else {
                "model.language_model.embed_tokens"
            };
            match release {
                Release::QuarkMxfp4 => (format!("{module}.weight"), Plan::Bf16),
                Release::CompressedNvfp4 => matrix(module.to_owned(), None, None)?,
            }
        } else if name == "output_norm.weight" {
            (
                "model.language_model.norm.weight".to_owned(),
                Plan::Norm { offset: true },
            )
        } else {
            let rest = name
                .strip_prefix("blk.")
                .ok_or_else(|| refused(format!("`{name}` is not a Qwen3.5 text tensor")))?;
            let (layer, part) = rest
                .split_once('.')
                .ok_or_else(|| refused(format!("`{name}` names no layer")))?;
            let layer: usize = layer
                .parse()
                .map_err(|_| refused(format!("`{name}` names no layer")))?;
            if layer >= geometry.layers {
                return Err(refused(format!("`{name}` is past the last layer")));
            }
            let full = (layer + 1).is_multiple_of(geometry.interval);
            let base = format!("model.language_model.layers.{layer}");
            let module = |published: &str| format!("{base}.{published}");
            let norm = |published: &str, offset: bool| {
                (format!("{base}.{published}"), Plan::Norm { offset })
            };
            let value_rows = || heads_after(2 * key_span, &order, geometry.state);
            let head_rows = || heads_after(0, &order, geometry.state);
            match (full, part) {
                (_, "attn_norm.weight") => norm("input_layernorm.weight", true),
                (_, "post_attention_norm.weight") => norm("post_attention_layernorm.weight", true),
                (_, "ffn_gate.weight") => matrix(module("mlp.gate_proj"), None, None)?,
                (_, "ffn_up.weight") => matrix(module("mlp.up_proj"), None, None)?,
                (_, "ffn_down.weight") => matrix(module("mlp.down_proj"), None, None)?,
                (true, "attn_q.weight") => matrix(module("self_attn.q_proj"), None, None)?,
                (true, "attn_k.weight") => matrix(module("self_attn.k_proj"), None, None)?,
                (true, "attn_v.weight") => matrix(module("self_attn.v_proj"), None, None)?,
                (true, "attn_output.weight") => matrix(module("self_attn.o_proj"), None, None)?,
                (true, "attn_q_norm.weight") => norm("self_attn.q_norm.weight", true),
                (true, "attn_k_norm.weight") => norm("self_attn.k_norm.weight", true),
                (false, "attn_qkv.weight") => {
                    matrix(module("linear_attn.in_proj_qkv"), Some(value_rows()), None)?
                }
                (false, "attn_gate.weight") => {
                    matrix(module("linear_attn.in_proj_z"), Some(head_rows()), None)?
                }
                (false, "ssm_alpha.weight") => {
                    matrix(module("linear_attn.in_proj_a"), Some(order.clone()), None)?
                }
                (false, "ssm_beta.weight") => {
                    matrix(module("linear_attn.in_proj_b"), Some(order.clone()), None)?
                }
                (false, "ssm_out.weight") => matrix(
                    module("linear_attn.out_proj"),
                    None,
                    Some((order.clone(), geometry.state)),
                )?,
                (false, "ssm_norm.weight") => norm("linear_attn.norm.weight", false),
                (false, "ssm_a") => (
                    format!("{base}.linear_attn.A_log"),
                    Plan::NegExp {
                        order: order.clone(),
                    },
                ),
                (false, "ssm_dt.bias") => (
                    format!("{base}.linear_attn.dt_bias"),
                    Plan::Ordered {
                        order: order.clone(),
                    },
                ),
                (false, "ssm_conv1d.weight") => {
                    let [_, kernel] = shape.as_slice() else {
                        return Err(refused(format!("`{name}` is not [channels, kernel]")));
                    };
                    (
                        format!("{base}.linear_attn.conv1d.weight"),
                        Plan::Conv {
                            kernel: *kernel,
                            channel_order: value_rows(),
                        },
                    )
                }
                _ => return Err(refused(format!("`{name}` has no source in the release"))),
            }
        };
        let quantization = match &plan {
            Plan::Matrix { stored, .. } => stored.written(),
            Plan::Bf16 => QuantizationType::Bf16,
            _ => QuantizationType::F32,
        };
        check_vector(name, &source, &plan, &shape, find)?;
        // The tensors written beside a matrix: an NVFP4 matrix's tensor and activation scales, an
        // FP8 matrix's channel scale, each named after the matrix's stem.
        let beside: Vec<(&str, Plan, Vec<u64>, QuantizationType)> = match &plan {
            Plan::Matrix {
                stored: Stored::Nvfp4,
                ..
            } => vec![
                ("scale", Plan::TensorScale, vec![1], QuantizationType::F32),
                (
                    "input_scale",
                    Plan::InputScale,
                    vec![1],
                    QuantizationType::F32,
                ),
            ],
            Plan::Matrix {
                stored: Stored::Fp8Channel,
                rows,
                row_order,
                ..
            } => vec![(
                "weight_scale",
                Plan::ChannelScale {
                    rows: *rows,
                    row_order: row_order.clone(),
                },
                vec![*rows as u64],
                QuantizationType::Bf16,
            )],
            _ => Vec::new(),
        };
        let stem = (!beside.is_empty())
            .then(|| name.strip_suffix(".weight"))
            .map(|stem| stem.ok_or_else(|| refused(format!("`{name}` is not a .weight"))))
            .transpose()?;
        rows.push((
            Row {
                gguf: name.to_owned(),
                source: source.clone(),
                plan,
            },
            PlannedTensor {
                name: name.to_owned(),
                dimensions: tensor.dimensions.clone(),
                quantization,
            },
        ));
        for (suffix, plan, dimensions, quantization) in beside {
            let written = format!("{}.{suffix}", stem.unwrap_or(name));
            rows.push((
                Row {
                    gguf: written.clone(),
                    source: source.clone(),
                    plan,
                },
                PlannedTensor {
                    name: written,
                    dimensions,
                    quantization,
                },
            ));
        }
    }
    Ok(rows)
}

/// A vector, a norm or a 16-bit tensor stored as stored: BF16 with the elements the plan writes.
fn check_vector(
    name: &str,
    source: &str,
    plan: &Plan,
    shape: &[usize],
    find: StoredLookup<'_>,
) -> ServingResult<()> {
    if matches!(
        plan,
        Plan::Matrix { .. } | Plan::TensorScale | Plan::InputScale | Plan::ChannelScale { .. }
    ) {
        return Ok(());
    }
    let (dtype, stored) =
        find(source).ok_or_else(|| refused(format!("the release has no `{source}`")))?;
    let elements: usize = shape.iter().product();
    let count: u64 = stored.iter().product();
    if dtype != SafetensorsDtype::Bf16 || count != elements as u64 {
        return Err(refused(format!(
            "`{source}` is {dtype:?} {stored:?}; `{name}` needs {elements} BF16 values"
        )));
    }
    Ok(())
}

fn bf16_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
        .collect()
}

fn find_in<'a>(sources: &'a [(String, SourceTensor)], published: &str) -> Option<&'a SourceTensor> {
    sources
        .iter()
        .find(|(name, _)| name == published)
        .map(|(_, tensor)| tensor)
}

/// The global scale of an NVFP4 matrix, a positive finite number.
fn global_scale(bytes: &[u8]) -> Result<f32, String> {
    let [a, b, c, d] = bytes else {
        return Err(format!("a global scale of {} bytes", bytes.len()));
    };
    let value = f32::from_le_bytes([*a, *b, *c, *d]);
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(format!("a global scale of {value}"))
    }
}

/// The source row behind converted row `target`.
fn source_row(row_order: Option<&Vec<usize>>, target: usize) -> Result<usize, String> {
    match row_order {
        Some(order) => order
            .get(target)
            .copied()
            .ok_or_else(|| "a row past the row order".to_owned()),
        None => Ok(target),
    }
}

/// Column `unit`s of `row` (each `unit` bytes) taken whole in the head order, `per_head` units a
/// head; the identity when there is none.
fn heads_of(
    row: &[u8],
    unit: usize,
    per_head: usize,
    head_order: Option<&[usize]>,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    out.clear();
    let Some(order) = head_order else {
        out.extend_from_slice(row);
        return Ok(());
    };
    let span = unit * per_head;
    for head in order {
        out.extend_from_slice(
            row.get(head * span..(head + 1) * span)
                .ok_or("a head past the row")?,
        );
    }
    if out.len() != row.len() {
        return Err("the head order does not cover the row".to_owned());
    }
    Ok(())
}

fn produce(
    row: &Row,
    sources: &[(String, SourceTensor)],
    buffer: &mut Vec<u8>,
) -> Result<(), String> {
    let read = |name: &str| -> Result<Vec<u8>, String> {
        let tensor = find_in(sources, name).ok_or_else(|| format!("no `{name}`"))?;
        stored_bytes(tensor).map_err(|refusal| refusal.to_string())
    };
    let pick = |values: &[f32], index: usize| -> Result<f32, String> {
        values
            .get(index)
            .copied()
            .ok_or_else(|| format!("index {index} past {} values", values.len()))
    };
    match &row.plan {
        Plan::Matrix {
            rows,
            columns,
            row_order,
            head_order,
            stored,
        } => {
            let module = &row.source;
            let heads = head_order.as_ref().map(|(order, _)| order.as_slice());
            let width = head_order.as_ref().map_or(1, |(_, width)| *width);
            match stored {
                Stored::QuarkMxfp4 | Stored::Nvfp4 => {
                    let (codes_name, group) = if *stored == Stored::QuarkMxfp4 {
                        (format!("{module}.weight"), MXFP4_BLOCK)
                    } else {
                        (format!("{module}.weight_packed"), NVFP4_GROUP)
                    };
                    let width = if heads.is_some() { width } else { group };
                    if !width.is_multiple_of(group) {
                        return Err(format!("a head of {width} is not whole {group}-blocks"));
                    }
                    let codes = read(&codes_name)?;
                    let scales = read(&format!("{module}.weight_scale"))?;
                    let (code_row, scale_row) = (columns / 2, columns / group);
                    let block_bytes = if *stored == Stored::QuarkMxfp4 {
                        GGML_MXFP4_BLOCK_BYTES * columns / MXFP4_BLOCK
                    } else {
                        GGML_NVFP4_BLOCK_BYTES * columns / GGML_NVFP4_BLOCK_ELEMENTS
                    };
                    buffer.reserve(rows * block_bytes);
                    let (mut ordered_codes, mut ordered_scales) = (Vec::new(), Vec::new());
                    for target in 0..*rows {
                        let source = source_row(row_order.as_ref(), target)?;
                        let codes = codes
                            .get(source * code_row..(source + 1) * code_row)
                            .ok_or("a code row past the tensor")?;
                        let scales = scales
                            .get(source * scale_row..(source + 1) * scale_row)
                            .ok_or("a scale row past the tensor")?;
                        heads_of(codes, group / 2, width / group, heads, &mut ordered_codes)?;
                        heads_of(scales, 1, width / group, heads, &mut ordered_scales)?;
                        if *stored == Stored::QuarkMxfp4 {
                            ggml_mxfp4_row(&ordered_codes, &ordered_scales, buffer)?;
                        } else {
                            ggml_nvfp4_row(&ordered_codes, &ordered_scales, buffer)?;
                        }
                    }
                }
                Stored::Fp8Channel => {
                    // the codes as released, rows and column heads in the converted order
                    let weights = read(&format!("{module}.weight"))?;
                    buffer.reserve(rows * columns);
                    let mut ordered = Vec::new();
                    for target in 0..*rows {
                        let source = source_row(row_order.as_ref(), target)?;
                        let row = weights
                            .get(source * columns..(source + 1) * columns)
                            .ok_or("a row past the tensor")?;
                        heads_of(row, 1, width, heads, &mut ordered)?;
                        if ordered.iter().any(|byte| e4m3(*byte).is_none()) {
                            return Err("an E4M3 weight that is NaN".to_owned());
                        }
                        buffer.extend_from_slice(&ordered);
                    }
                }
                Stored::Bf16 => {
                    // the values as released, rows and column heads in the converted order
                    let weights = read(&format!("{module}.weight"))?;
                    let stride = columns * 2;
                    buffer.reserve(rows * stride);
                    let mut ordered = Vec::new();
                    for target in 0..*rows {
                        let source = source_row(row_order.as_ref(), target)?;
                        let row = weights
                            .get(source * stride..(source + 1) * stride)
                            .ok_or("a row past the tensor")?;
                        heads_of(row, 2, width, heads, &mut ordered)?;
                        buffer.extend_from_slice(&ordered);
                    }
                }
            }
        }
        Plan::TensorScale => {
            let global = global_scale(&read(&format!("{}.weight_global_scale", row.source))?)?;
            buffer.extend_from_slice(&(1.0 / global).to_le_bytes());
        }
        Plan::InputScale => {
            let global = global_scale(&read(&format!("{}.input_global_scale", row.source))?)?;
            buffer.extend_from_slice(&(1.0 / global).to_le_bytes());
        }
        Plan::ChannelScale { rows, row_order } => {
            // a `[rows, 1]` BF16 tensor, each row's two bytes moved with its row
            let scales = read(&format!("{}.weight_scale", row.source))?;
            if scales.len() != rows * 2 {
                return Err(format!(
                    "{} channel scale bytes for {rows} rows",
                    scales.len()
                ));
            }
            for target in 0..*rows {
                let source = source_row(row_order.as_ref(), target)?;
                let scale: [u8; 2] = scales
                    .get(source * 2..source * 2 + 2)
                    .and_then(|pair| pair.try_into().ok())
                    .ok_or("a scale row past the tensor")?;
                if !f32::from_bits(u32::from(u16::from_le_bytes(scale)) << 16).is_finite() {
                    return Err(format!("the channel scale of row {source} is not a number"));
                }
                buffer.extend_from_slice(&scale);
            }
        }
        Plan::Bf16 => buffer.extend_from_slice(&read(&row.source)?),
        Plan::Norm { offset } => {
            for value in bf16_values(&read(&row.source)?) {
                let value = if *offset { value + 1.0 } else { value };
                buffer.extend_from_slice(&value.to_le_bytes());
            }
        }
        Plan::NegExp { order } => {
            let values = bf16_values(&read(&row.source)?);
            for head in order {
                let value = (-f64::from(pick(&values, *head)?).exp()) as f32;
                buffer.extend_from_slice(&value.to_le_bytes());
            }
        }
        Plan::Ordered { order } => {
            let values = bf16_values(&read(&row.source)?);
            for head in order {
                buffer.extend_from_slice(&pick(&values, *head)?.to_le_bytes());
            }
        }
        Plan::Conv {
            kernel,
            channel_order,
        } => {
            let values = bf16_values(&read(&row.source)?);
            for channel in channel_order {
                for tap in 0..*kernel {
                    buffer.extend_from_slice(&pick(&values, channel * kernel + tap)?.to_le_bytes());
                }
            }
        }
    }
    Ok(())
}

/// The lineage keys every converted file carries.
fn lineage_metadata(lineage: &WeightLineage, transformation: &str) -> Vec<(String, WrittenValue)> {
    vec![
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
            WrittenValue::String(transformation.to_owned()),
        ),
        (
            "tentaforge.lineage.quality".to_owned(),
            WrittenValue::String(format!(
                "{}; {}; {}",
                lineage.quality.evaluation, lineage.quality.rule, lineage.quality.evidence
            )),
        ),
    ]
}

const QUARK_TRANSFORMATION: &str = "quark-mxfp4-exact/1: every decoder matrix's E2M1 codes and \
     E8M0 scales carried unchanged into ggml MXFP4 blocks, value heads in tiled order (exact); \
     embedding and head BF16 as stored; norms widened to f32, plus one where llama.cpp's qwen35 \
     converter adds it; ssm_a = -exp(A_log) in f64 rounded to f32; activations are quantized \
     MXFP4 at run time (W4A4, scale_calculation_mode even, round half to even); metadata and \
     tokenizer retained from the pinned Q4_K_M GGUF";

const NVFP4_TRANSFORMATION: &str = "compressed-nvfp4/2: every nvfp4-pack-quantized matrix's E2M1 \
     codes and E4M3 block scales carried unchanged into ggml NVFP4 blocks, its tensor scale \
     1/weight_global_scale and its activation scale 1/input_global_scale each rounded once to f32 \
     (exact codes and block scales); every float-quantized matrix's E4M3 codes carried unchanged \
     as I8 [rows, columns] and its BF16 channel scale unchanged as <name>.weight_scale BF16 [rows] \
     (fp8-e4m3-channel: weight = e4m3(code) * scale[row]; activations dynamic FP8 E4M3 a token, \
     no static activation scale); every BF16 matrix (the embedding, in_proj_a, in_proj_b) carried \
     unchanged as BF16; value heads in tiled order; norms widened to f32, plus one where \
     llama.cpp's qwen35 converter adds it; ssm_a = -exp(A_log) in f64 rounded to f32; the \
     release's key and value cache scales not read; metadata and tokenizer retained from the pinned \
     Q4_K_M GGUF, the chat template the release's own";

/// **The Quark MXFP4 export converted** into the profile's GGUF; see the module documentation.
pub fn convert_quark_mxfp4(
    profile: FrozenModelProfile,
    lineage: &WeightLineage,
    source: &Path,
    output: &Path,
) -> ServingResult<ConversionReport> {
    convert(profile, lineage, source, output, Release::QuarkMxfp4)
}

/// **A compressed-tensors NVFP4 export converted** into the profile's GGUF; see the module
/// documentation.
pub fn convert_compressed_nvfp4(
    profile: FrozenModelProfile,
    lineage: &WeightLineage,
    source: &Path,
    output: &Path,
) -> ServingResult<ConversionReport> {
    convert(profile, lineage, source, output, Release::CompressedNvfp4)
}

fn convert(
    profile: FrozenModelProfile,
    lineage: &WeightLineage,
    source: &Path,
    output: &Path,
    release: Release,
) -> ServingResult<ConversionReport> {
    verify_pinned_release(lineage, source)?;
    let donor = lineage
        .files
        .iter()
        .find(|file| file.path.ends_with(".gguf"))
        .ok_or_else(|| refused("the lineage names no metadata GGUF"))?;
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
    if document.file_len() != donor.bytes || document.sha256() != donor.sha256 {
        return Err(refused("the metadata GGUF is not the pinned file"));
    }
    let template = std::fs::read(source.join("chat_template.jinja"))
        .map_err(|error| refused(format!("chat_template.jinja: {error}")))?;
    let template =
        String::from_utf8(template).map_err(|_| refused("chat_template.jinja is not UTF-8"))?;
    // The Quark export's template is the donor's own; another release keeps its own.
    if release == Release::QuarkMxfp4 {
        match document.metadata("tokenizer.chat_template") {
            Some(tenta_model_formats::MetadataValue::String(text)) if *text == template => {}
            _ => {
                return Err(refused(
                    "the donor's chat template is not chat_template.jinja",
                ));
            }
        }
    }
    let vocabulary = document
        .tensors()
        .iter()
        .find(|tensor| tensor.name == "token_embd.weight")
        .and_then(|tensor| tensor.dimensions.get(1).copied())
        .ok_or_else(|| refused("the donor has no embedding"))?;
    let tokenizer = read_hf_tokenizer_bytes(source, vocabulary)?;
    let strings = |key: &str| match document.array(key) {
        Some(tenta_model_formats::MetadataArray::String(values)) => Some(
            values
                .iter()
                .map(|value| String::from_utf8_lossy(value).into_owned())
                .collect::<Vec<_>>(),
        ),
        _ => None,
    };
    if strings("tokenizer.ggml.tokens").as_deref() != Some(tokenizer.tokens.as_slice())
        || strings("tokenizer.ggml.merges").as_deref() != Some(tokenizer.merges.as_slice())
    {
        return Err(refused(
            "the donor's vocabulary or merges are not the release's tokenizer.json",
        ));
    }
    let geometry = Geometry {
        layers: unsigned(document, "qwen35.block_count")?,
        interval: unsigned(document, "qwen35.full_attention_interval")?,
        key_heads: unsigned(document, "qwen35.ssm.group_count")?,
        value_heads: unsigned(document, "qwen35.ssm.time_step_rank")?,
        state: unsigned(document, "qwen35.ssm.state_size")?,
    };
    if geometry.key_heads == 0
        || geometry.interval == 0
        || !geometry.value_heads.is_multiple_of(geometry.key_heads)
        || !geometry.state.is_multiple_of(MXFP4_BLOCK)
    {
        return Err(refused(
            "the donor's recurrence geometry is not whole heads",
        ));
    }
    let sources = source_tensors(lineage, source)?;
    let shapes = |published: &str| {
        find_in(&sources, published).map(|tensor| (tensor.dtype, tensor.shape.clone()))
    };
    let planned_rows = plan_rows(document, &geometry, release, &shapes)?;
    let (rows, planned): (Vec<Row>, Vec<PlannedTensor>) = planned_rows.into_iter().unzip();
    let mut metadata = retained_gguf_metadata(document)?;
    metadata.retain(|(key, _)| key != "general.file_type" && key != "general.quantization_version");
    if release == Release::CompressedNvfp4 {
        let kept = metadata
            .iter_mut()
            .find(|(key, _)| key == "tokenizer.chat_template")
            .ok_or_else(|| refused("the donor declares no chat template"))?;
        kept.1 = WrittenValue::String(template);
    }
    metadata.extend(lineage_metadata(
        lineage,
        match release {
            Release::QuarkMxfp4 => QUARK_TRANSFORMATION,
            Release::CompressedNvfp4 => NVFP4_TRANSFORMATION,
        },
    ));
    let partial = output.with_extension("gguf.partial");
    let file = File::create(&partial)
        .map_err(|error| refused(format!("{}: {error}", partial.display())))?;
    let mut hashing = Hashing {
        inner: BufWriter::with_capacity(8 << 20, file),
        hasher: Sha256::new(),
    };
    let written = write_gguf(&mut hashing, &metadata, &planned, |index, buffer| {
        let row = rows
            .get(index)
            .ok_or_else(|| "a tensor index past the plan".to_owned())?;
        produce(row, &sources, buffer).map_err(|error| format!("{}: {error}", row.gguf))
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

#[cfg(test)]
mod tests {
    use super::*;

    /// **A ggml block holds element `j` low and `j + 16` high, the export element `2j` low and
    /// `2j + 1` high**, and the scale byte moves with its block. Every element of a row carries its
    /// own index as its code, so a misplaced nibble shows as the wrong index.
    #[test]
    fn a_row_is_relaid_nibble_for_nibble() {
        let columns = 64;
        let elements: Vec<u8> = (0..columns).map(|index| (index % 16) as u8).collect();
        let codes: Vec<u8> = elements
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[low, high]| low | (high << 4))
            .collect();
        let scales = [120_u8, 125];
        let mut out = Vec::new();
        ggml_mxfp4_row(&codes, &scales, &mut out).expect("a whole row");
        assert_eq!(out.len(), 2 * GGML_MXFP4_BLOCK_BYTES);
        for (block, scale) in scales.iter().enumerate() {
            let stored = &out[block * 17..(block + 1) * 17];
            assert_eq!(stored[0], *scale);
            for j in 0..16 {
                assert_eq!(stored[1 + j] & 15, elements[block * 32 + j]);
                assert_eq!(stored[1 + j] >> 4, elements[block * 32 + j + 16]);
            }
        }
        assert!(ggml_mxfp4_row(&codes[1..], &scales, &mut out).is_err());
    }

    /// **An NVFP4 row lands where ggml reads it**: element `i` of a row is, in ggml's block
    /// `i / 64`, the code of group `s = (i % 64) / 16` at `j = i % 16` — the low nibble of byte
    /// `8s + j` below eight, the high nibble of byte `8s + j - 8` above — under scale byte `s`.
    /// Every element carries a code from its own index, so a misplaced nibble shows.
    #[test]
    fn an_nvfp4_row_is_relaid_nibble_for_nibble() {
        let columns = 128;
        let elements: Vec<u8> = (0..columns).map(|index| ((index * 7) % 16) as u8).collect();
        let codes: Vec<u8> = elements
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[low, high]| low | (high << 4))
            .collect();
        let scales: Vec<u8> = (0..8).map(|group| 0x30 + group).collect();
        let mut out = Vec::new();
        ggml_nvfp4_row(&codes, &scales, &mut out).expect("a whole row");
        assert_eq!(out.len(), 2 * GGML_NVFP4_BLOCK_BYTES);
        for (index, expected) in elements.iter().enumerate() {
            let block = &out[index / 64 * 36..index / 64 * 36 + 36];
            let (group, j) = ((index % 64) / 16, index % 16);
            let code = if j < 8 {
                block[4 + 8 * group + j] & 15
            } else {
                block[4 + 8 * group + j - 8] >> 4
            };
            assert_eq!(code, *expected, "element {index}");
            assert_eq!(block[group], scales[index / 16], "scale of element {index}");
        }
        // a row that is not whole 64-element blocks, and the scale bytes ggml would read otherwise
        assert!(ggml_nvfp4_row(&codes[..24], &scales[..3], &mut out).is_err());
        for bad in [0x80_u8, 0x7f, 0xff] {
            let mut scales = scales.clone();
            scales[5] = bad;
            assert!(
                ggml_nvfp4_row(&codes, &scales, &mut out).is_err(),
                "{bad:#04x}"
            );
        }
    }

    /// **E4M3 decodes as the OCP "fn" encoding**: bias 7, subnormals at `2^-9`, 448 the largest,
    /// the two NaN bytes refused, the sign bit mirrored.
    #[test]
    fn e4m3_bytes_decode_exactly() {
        assert_eq!(e4m3(0x00), Some(0.0));
        assert_eq!(e4m3(0x01), Some(2_f32.powi(-9)));
        assert_eq!(e4m3(0x07), Some(7.0 * 2_f32.powi(-9)));
        assert_eq!(e4m3(0x08), Some(2_f32.powi(-6)));
        assert_eq!(e4m3(0x38), Some(1.0));
        assert_eq!(e4m3(0x3c), Some(1.5));
        assert_eq!(e4m3(0x7e), Some(448.0));
        assert_eq!(e4m3(0xbc), Some(-1.5));
        assert_eq!(e4m3(0x7f), None);
        assert_eq!(e4m3(0xff), None);
        // every finite byte is the product of its fields, and the value set is symmetric
        for byte in 0..=0x7e_u8 {
            assert_eq!(
                e4m3(byte | 0x80),
                e4m3(byte).map(|value| -value),
                "{byte:#04x}"
            );
        }
    }

    /// **A compressed-tensors matrix is read in the form its tensors say**: `weight_packed` with
    /// E4M3 block scales and a global scale is NVFP4, an E4M3 `weight` under a BF16 channel scale is
    /// the 8-bit form, a BF16 `weight` alone is 16-bit; a shape that is not the GGUF tensor's, or
    /// any other mix, is refused by name. The Quark release reads only its own form.
    #[test]
    fn the_release_form_of_each_matrix_is_read_from_its_tensors() {
        use SafetensorsDtype::{Bf16, F8E4M3, F32, U8};
        let tensors: Vec<(&str, SafetensorsDtype, Vec<u64>)> = vec![
            ("a.weight_packed", U8, vec![8, 32]),
            ("a.weight_scale", F8E4M3, vec![8, 4]),
            ("a.weight_global_scale", F32, vec![1]),
            ("a.input_global_scale", F32, vec![1]),
            ("b.weight", F8E4M3, vec![8, 64]),
            ("b.weight_scale", Bf16, vec![8, 1]),
            ("c.weight", Bf16, vec![8, 64]),
            ("d.weight", F8E4M3, vec![8, 64]),
            ("q.weight", U8, vec![8, 32]),
            ("q.weight_scale", U8, vec![8, 2]),
        ];
        let find = |name: &str| {
            tensors
                .iter()
                .find(|(published, _, _)| *published == name)
                .map(|(_, dtype, shape)| (*dtype, shape.clone()))
        };
        let form = |release, module| stored_form(release, module, 8, 64, &find);
        assert_eq!(
            form(Release::CompressedNvfp4, "a").ok(),
            Some(Stored::Nvfp4)
        );
        assert_eq!(
            form(Release::CompressedNvfp4, "b").ok(),
            Some(Stored::Fp8Channel)
        );
        assert_eq!(form(Release::CompressedNvfp4, "c").ok(), Some(Stored::Bf16));
        // E4M3 codes with no channel scale, a missing module, the other release's form
        for module in ["d", "e", "q"] {
            assert!(form(Release::CompressedNvfp4, module).is_err(), "{module}");
        }
        assert_eq!(
            form(Release::QuarkMxfp4, "q").ok(),
            Some(Stored::QuarkMxfp4)
        );
        for module in ["a", "b", "c"] {
            assert!(form(Release::QuarkMxfp4, module).is_err(), "{module}");
        }
        // the right tensors at the wrong width
        assert!(stored_form(Release::CompressedNvfp4, "a", 8, 128, &find).is_err());
        assert!(stored_form(Release::CompressedNvfp4, "b", 4, 64, &find).is_err());
        assert_eq!(Stored::Nvfp4.written(), QuantizationType::Nvfp4);
        assert_eq!(Stored::Fp8Channel.written(), QuantizationType::I8);
        assert_eq!(Stored::Bf16.written(), QuantizationType::Bf16);
    }

    /// **Column heads move whole**: units of a head keep their order inside it.
    #[test]
    fn column_heads_move_whole_units() {
        let row: Vec<u8> = (0..12).collect();
        let mut out = Vec::new();
        heads_of(&row, 2, 2, Some(&[2, 0, 1]), &mut out).expect("three heads of four bytes");
        assert_eq!(out, [8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7]);
        heads_of(&row, 2, 2, None, &mut out).expect("identity");
        assert_eq!(out, row);
        assert!(heads_of(&row, 2, 2, Some(&[0, 1]), &mut out).is_err());
        assert!(heads_of(&row, 2, 2, Some(&[0, 1, 3]), &mut out).is_err());
    }

    /// **The tiled order reads key head `j % 16` for value head `j`**, and the grouped source head
    /// it takes reads `h / 3`: the two name the same key head, and every source head is used once.
    #[test]
    fn the_value_heads_are_tiled_over_the_key_heads() {
        let order = value_head_order(16, 48);
        let mut seen = order.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..48).collect::<Vec<_>>());
        for (j, h) in order.iter().enumerate() {
            assert_eq!(j % 16, h / 3, "converted head {j} from source head {h}");
        }
        assert_eq!(&order[..4], &[0, 3, 6, 9]);
        assert_eq!(order[16], 1);
        // rows: the query and key rows stay, each value head moves whole
        let rows = heads_after(4, &[1, 0], 2);
        assert_eq!(rows, vec![0, 1, 2, 3, 6, 7, 4, 5]);
    }
}
