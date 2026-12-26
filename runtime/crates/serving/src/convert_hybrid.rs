// =============================================================================
// File: convert_hybrid.rs
// Description: Converts a published safetensors release of the Qwen 3.8 27B hybrid into the exact GGUF its frozen release names: AMD's Quark W4A4 MXFP4 export (every code and E8M0 scale carried unchanged, TF-P02-095, ADR-0016 amendment of 2026-10-16) and the compressed-tensors NVFP4 export (every NVFP4 code and E4M3 block scale, every FP8 E4M3 code and BF16 channel scale and every BF16 matrix carried unchanged, TF-P02-139); the value heads put in the tiled order the hybrid engines read.
// Example: let report = convert_quark_mxfp4(release, lineage, source_dir, &out)?;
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
//! (`BF16 [rows]`, row `r` the scale of code row `r`); the frozen release gives the pair its one
//! meaning, registry identity `fp8-e4m3-channel`: weight `[r, c]` is `e4m3(code[r, c]) · scale[r]`.
//! Their activations are dynamic (`input_activations: dynamic, strategy token`, FP8 E4M3 a token),
//! so the release holds no activation scale for them. The 16-bit matrices (`in_proj_a`,
//! `in_proj_b`, the embedding) stay BF16, bit for bit (owner rule of 2026-11-13: every release
//! keeps its own quantization; a backend without the product converts at load). The release's key and value
//! cache scales (`self_attn.k_scale`, `self_attn.v_scale`, one BF16 a full-attention layer, the static
//! FP8 cache it was calibrated for) are carried widened to `f32` as `blk.<layer>.attn_k.cache_scale`
//! and `attn_v.cache_scale` (`F32 [1]`, after the donor's tensors): an E4M3 cache stores a key as
//! `e4m3(k / k_scale)` and reads it back times the scale, as vLLM does (ADR-0050 amendment of
//! 2026-12-16). A release with neither carries none (every engine reads 1.0); one alone is refused.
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
//! **The same file from a published GGUF ([`rebuild_quark_mxfp4`]).** The conversion's donor is a
//! file the project holds, so a download cannot repeat it. A published GGUF of the same export
//! (llama.cpp's own conversion, pinned by `ReleasePin::rebuilt_from`) holds every text
//! tensor in the bytes above, but for `ssm_a`, which llama.cpp computes in single precision: the
//! rebuild takes each element back to the release's 16-bit `A_log` and computes it as above. It
//! drops the multi-token-prediction block, lays the directory out in the donor's order, keeps the
//! donor's wording of the three metadata entries the published file words differently, and writes
//! the same lineage keys, so the result is the conversion's own file, which its digest proves.
//!
//! **What is not read.** The vision tower and the MTP head (`mtp.*`) are not text decoding and stay
//! out of the file. The metadata and the tokenizer are the pinned `Q4_K_M` GGUF's — the same
//! vocabulary and merges as the release's own `tokenizer.json`, which the conversion checks —
//! with its quantization keys removed; the chat template is the release's own
//! `chat_template.jinja` (the Quark export's equals the donor's, which the conversion checks).

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use sha2::{Digest, Sha256};
use tenta_core_types::{PublishedRebuild, WeightLineage};
use tenta_model_formats::{
    PlannedTensor, QuantizationType, SafetensorsDtype, WrittenValue, ggml_nvfp4_blocks, write_gguf,
};

use crate::ReleasePin;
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
    /// A static cache scale: one BF16 widened to `f32`, a positive normal number.
    CacheScale,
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
    // the release's static cache scales, a pair a full-attention layer or none
    for layer in (0..geometry.layers).filter(|layer| (layer + 1).is_multiple_of(geometry.interval))
    {
        let base = format!("model.language_model.layers.{layer}.self_attn");
        let pair = ["k", "v"].map(|side| {
            let source = format!("{base}.{side}_scale");
            find(&source).map(|stored| (side, source, stored))
        });
        match pair {
            [None, None] => {}
            [Some(_), None] | [None, Some(_)] => {
                return Err(refused(format!(
                    "`{base}` carries one of its key and value cache scales"
                )));
            }
            [Some(k), Some(v)] => {
                for (side, source, (dtype, stored)) in [k, v] {
                    if dtype != SafetensorsDtype::Bf16 || stored.iter().product::<u64>() != 1 {
                        return Err(refused(format!(
                            "`{source}` is {dtype:?} {stored:?}; a cache scale is one BF16"
                        )));
                    }
                    let written = format!("blk.{layer}.attn_{side}.cache_scale");
                    rows.push((
                        Row {
                            gguf: written.clone(),
                            source,
                            plan: Plan::CacheScale,
                        },
                        PlannedTensor {
                            name: written,
                            dimensions: vec![1],
                            quantization: QuantizationType::F32,
                        },
                    ));
                }
            }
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
                            ggml_nvfp4_blocks(&ordered_codes, &ordered_scales, buffer)?;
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
        Plan::CacheScale => {
            let values = bf16_values(&read(&row.source)?);
            match values.as_slice() {
                [scale] if scale.is_normal() && *scale > 0.0 => {
                    buffer.extend_from_slice(&scale.to_le_bytes());
                }
                _ => return Err(format!("{values:?} is not a positive normal cache scale")),
            }
        }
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
     release's key and value cache scales (one BF16 each a full-attention layer) widened to F32 [1] \
     as blk.<layer>.attn_k.cache_scale and attn_v.cache_scale; metadata and tokenizer retained from the pinned \
     Q4_K_M GGUF, the chat template the release's own";

/// **The Quark MXFP4 export converted** into the release's GGUF; see the module documentation.
pub fn convert_quark_mxfp4(
    release: &ReleasePin,
    lineage: &WeightLineage,
    source: &Path,
    output: &Path,
) -> ServingResult<ConversionReport> {
    convert(release, lineage, source, output, Release::QuarkMxfp4)
}

/// **A compressed-tensors NVFP4 export converted** into the release's GGUF; see the module
/// documentation.
pub fn convert_compressed_nvfp4(
    release: &ReleasePin,
    lineage: &WeightLineage,
    source: &Path,
    output: &Path,
) -> ServingResult<ConversionReport> {
    convert(release, lineage, source, output, Release::CompressedNvfp4)
}

fn convert(
    pin: &ReleasePin,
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
    if document.file_len() != donor.bytes
        || crate::convert::pinned_digest(&source.join(donor.path))? != donor.sha256
    {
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
        matches_profile: written == pin.file_len() && sha256 == pin.sha256(),
    })
}

/// The metadata entries the published GGUF carries and the pinned `Q4_K_M` GGUF, whose metadata the
/// served file keeps, does not (beside every `general.base_model.` entry).
const PUBLISHED_ONLY: [&str; 4] = [
    "general.file_type",
    "general.quantization_version",
    "general.finetune",
    "qwen35.nextn_predict_layers",
];
/// `general.name` and the one entry of `general.tags` as the pinned `Q4_K_M` GGUF words them.
const DONOR_NAME: &str = "Qwen3.8-27B";
const DONOR_TAG: &str = "image-text-to-text";

/// **The served file's metadata, from the published file's**: its entries in their order without
/// the ones only it carries, the donor's wording of the name and the tags, the block count without
/// the multi-token-prediction blocks, then the lineage keys.
fn rebuilt_metadata(
    mut metadata: Vec<(String, WrittenValue)>,
    layers: usize,
    lineage: &WeightLineage,
) -> ServingResult<Vec<(String, WrittenValue)>> {
    metadata.retain(|(key, _)| {
        !PUBLISHED_ONLY.contains(&key.as_str()) && !key.starts_with("general.base_model.")
    });
    let layers = u32::try_from(layers).map_err(|_| refused("a block count past u32"))?;
    for (key, value) in [
        ("general.name", WrittenValue::String(DONOR_NAME.to_owned())),
        (
            "general.tags",
            WrittenValue::StringArray(vec![DONOR_TAG.to_owned()]),
        ),
        ("qwen35.block_count", WrittenValue::Uint32(layers)),
    ] {
        let kept = metadata
            .iter_mut()
            .find(|(name, _)| name == key)
            .ok_or_else(|| refused(format!("the published file declares no {key}")))?;
        kept.1 = value;
    }
    metadata.extend(lineage_metadata(lineage, QUARK_TRANSFORMATION));
    Ok(metadata)
}

/// The block a tensor belongs to and its name inside it, or `None` for a tensor of no block.
fn block_of(name: &str) -> Option<(usize, &str)> {
    let (block, inside) = name.strip_prefix("blk.")?.split_once('.')?;
    Some((block.parse().ok()?, inside))
}

/// **The served file's directory, as indexes into the published one**: the tensors of no block by
/// name, then every block below `layers` in order, its tensors by name (the donor's order); the
/// multi-token-prediction blocks at and past `layers` are left out.
fn text_tensor_order(names: &[&str], layers: usize) -> Vec<usize> {
    let mut order: Vec<(usize, &str)> = names
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, name)| block_of(name).is_none_or(|(block, _)| block < layers))
        .collect();
    order.sort_by_key(|(_, name)| match block_of(name) {
        None => (0, 0, *name),
        Some((block, inside)) => (1, block, inside),
    });
    order.into_iter().map(|(index, _)| index).collect()
}

/// The 16-bit value nearest to `value` (ties to even), widened; `None` past the largest.
fn nearest_bf16(value: f32) -> Option<f32> {
    let bits = value.to_bits();
    let rounded = bits.checked_add(0x7fff + ((bits >> 16) & 1))? >> 16;
    Some(f32::from_bits(rounded << 16)).filter(|rounded| rounded.is_finite())
}

/// **One `ssm_a` element as the conversion computes it, from the one llama.cpp stored.** The
/// release holds `A_log` in 16 bits, far coarser than either rounding, so the 16-bit value nearest
/// to `ln(-ssm_a)` is the release's own; `-exp` of it in `f64`, rounded once, is the conversion's
/// element. The two computations of one `A_log` differ by a rounding alone: an element further
/// than one unit in the last place from the published one is refused.
fn ssm_a_from_published(published: f32) -> Result<f32, String> {
    if !published.is_finite() || published >= 0.0 {
        return Err(format!(
            "an ssm_a element of {published} is not -exp of a number"
        ));
    }
    let a_log = nearest_bf16((-f64::from(published)).ln() as f32)
        .ok_or_else(|| format!("the A_log of an ssm_a element of {published} has no 16 bits"))?;
    let value = (-f64::from(a_log).exp()) as f32;
    if value.to_bits().abs_diff(published.to_bits()) > 1 {
        return Err(format!(
            "an ssm_a element of {published} is not -exp of a 16-bit A_log (nearest gives {value})"
        ));
    }
    Ok(value)
}

/// What a rebuild wrote: its length, its SHA-256 and its tensor count.
type Rebuilt = (u64, [u8; 32], usize);

/// Rebuilds the served file at `output` from the published GGUF `document` read from `path`.
fn rebuild_from_document(
    document: &tenta_model_formats::GgufDocument,
    path: &Path,
    lineage: &WeightLineage,
    output: &Path,
) -> ServingResult<Rebuilt> {
    let layers = unsigned(document, "qwen35.block_count")?
        .checked_sub(unsigned(document, "qwen35.nextn_predict_layers")?)
        .filter(|layers| *layers > 0)
        .ok_or_else(|| refused("the published file has no block beside its prediction blocks"))?;
    let metadata = rebuilt_metadata(retained_gguf_metadata(document)?, layers, lineage)?;
    let names: Vec<&str> = document
        .tensors()
        .iter()
        .map(|tensor| tensor.name.as_str())
        .collect();
    let order = text_tensor_order(&names, layers);
    let planned: Vec<PlannedTensor> = order
        .iter()
        .filter_map(|index| document.tensors().get(*index))
        .map(|tensor| PlannedTensor {
            name: tensor.name.clone(),
            dimensions: tensor.dimensions.clone(),
            quantization: tensor.quantization,
        })
        .collect();
    let partial = output.with_extension("gguf.partial");
    let file = File::create(&partial)
        .map_err(|error| refused(format!("{}: {error}", partial.display())))?;
    let mut hashing = Hashing {
        inner: BufWriter::with_capacity(8 << 20, file),
        hasher: Sha256::new(),
    };
    let mut input =
        File::open(path).map_err(|error| refused(format!("{}: {error}", path.display())))?;
    // a rebuild that stops leaves nothing behind: the unfinished file is as large as the model
    let unfinished = |error: String| {
        drop(std::fs::remove_file(&partial));
        refused(error)
    };
    let written = write_gguf(&mut hashing, &metadata, &planned, |index, buffer| {
        let source = *order
            .get(index)
            .ok_or_else(|| "a tensor index past the plan".to_owned())?;
        let tensor = document
            .tensors()
            .get(source)
            .ok_or_else(|| "a tensor index past the published directory".to_owned())?;
        let length = usize::try_from(tensor.byte_len)
            .map_err(|_| format!("{} is wider than memory", tensor.name))?;
        buffer
            .try_reserve_exact(length)
            .map_err(|_| format!("{}: the allocation was refused", tensor.name))?;
        buffer.resize(length, 0);
        let offset = document
            .data_offset()
            .checked_add(tensor.relative_offset)
            .ok_or_else(|| format!("{}: its offset overflows", tensor.name))?;
        input
            .seek(SeekFrom::Start(offset))
            .and_then(|_| input.read_exact(buffer))
            .map_err(|error| format!("{}: {error}", tensor.name))?;
        let digest = crate::producer::source_digest(buffer).map_err(|error| error.to_string())?;
        if document.tensor_digest(source) != Some(digest) {
            return Err(format!("{} changed after it was first read", tensor.name));
        }
        if tensor.name.ends_with(".ssm_a") {
            if tensor.quantization != QuantizationType::F32 {
                return Err(format!("{} is not stored as f32", tensor.name));
            }
            for element in buffer.as_chunks_mut::<4>().0 {
                let value = ssm_a_from_published(f32::from_le_bytes(*element))
                    .map_err(|error| format!("{}: {error}", tensor.name))?;
                *element = value.to_le_bytes();
            }
        }
        Ok(())
    })
    .map_err(|error| unfinished(error.to_string()))?;
    hashing
        .flush()
        .map_err(|error| unfinished(format!("{}: {error}", partial.display())))?;
    let sha256: [u8; 32] = hashing.hasher.finalize().into();
    std::fs::rename(&partial, output)
        .map_err(|error| unfinished(format!("{}: {error}", output.display())))?;
    Ok((written, sha256, planned.len()))
}

/// Reads the GGUF at `path` whole (its digest and each tensor's are taken as it is read).
pub(crate) fn read_gguf(
    path: &Path,
) -> ServingResult<tenta_model_formats::GgufReadConstruction<std::io::Empty>> {
    let mut original = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
        tenta_model_formats::GgufReadInput::Path {
            path: path.to_path_buf(),
        },
        tenta_model_formats::GgufLimits::default(),
    );
    tenta_model_formats::GgufDocument::read(&mut original, None)
        .map_err(|_| refused(format!("{} could not be read as GGUF", path.display())))?;
    Ok(original)
}

/// **The published GGUF of the Quark export rebuilt into the release's file**; see the module
/// documentation. `source` holds the one file `published` pins; the report says whether the
/// written bytes are the release's identity, and admission accepts nothing else.
pub fn rebuild_quark_mxfp4(
    release: &ReleasePin,
    lineage: &WeightLineage,
    published: &PublishedRebuild,
    source: &Path,
    output: &Path,
) -> ServingResult<ConversionReport> {
    let [pinned] = published.files else {
        return Err(refused("the rebuild reads one published file"));
    };
    let path = source.join(pinned.path);
    let tenta_model_formats::GgufReadOutcome::Ready(ready) = read_gguf(&path)?.into_ready() else {
        return Err(refused(format!("{} has no completed read", path.display())));
    };
    let document = ready.document();
    let held = crate::convert::pinned_digest(&path)?;
    if document.file_len() != pinned.bytes || held != pinned.sha256 {
        return Err(refused(format!(
            "{} is {} bytes with SHA-256 {}; {} at {} pins {} bytes with SHA-256 {}",
            path.display(),
            document.file_len(),
            hex(&held),
            published.repository,
            published.revision,
            pinned.bytes,
            hex(&pinned.sha256)
        )));
    }
    let (bytes, sha256, tensors) = rebuild_from_document(document, &path, lineage, output)?;
    Ok(ConversionReport {
        output: output.to_path_buf(),
        bytes,
        sha256,
        tensors,
        matches_profile: bytes == release.file_len() && sha256 == release.sha256(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **`ssm_a` goes back through the release's 16-bit `A_log`.** The six elements of the real
    /// published file that differ from the converted one (their bits, read from both files) come
    /// out as the converted file's, an element the two computations agree on stays, and a value
    /// that is `-exp` of no 16-bit number is refused.
    #[test]
    fn a_published_ssm_a_element_is_recomputed_as_the_conversion_computes_it() {
        for (published, converted) in [
            (0xc1c1_d280_u32, 0xc1c1_d27f_u32), // blk.1.ssm_a[33]
            (0xbee1_6e39, 0xbee1_6e38),         // blk.12.ssm_a[6]
            (0xbf77_1895, 0xbf77_1896),         // blk.18.ssm_a[22]
            (0xc084_a2e6, 0xc084_a2e5),         // blk.30.ssm_a[20] and blk.48.ssm_a[26]
            (0xbf68_dcf7, 0xbf68_dcf6),         // blk.52.ssm_a[23]
            (0xbd26_70e8, 0xbd26_70e8),         // blk.0.ssm_a[0]
            (0xbdca_c78b, 0xbdca_c78b),         // blk.0.ssm_a[47]
        ] {
            assert_eq!(
                ssm_a_from_published(f32::from_bits(published)).map(f32::to_bits),
                Ok(converted),
                "{published:#010x}"
            );
        }
        // ties go to even, and a value between two 16-bit numbers is one of them
        assert_eq!(nearest_bf16(f32::from_bits(0x3f80_8000)), Some(1.0));
        assert_eq!(
            nearest_bf16(f32::from_bits(0x3f81_8000)).map(f32::to_bits),
            Some(0x3f82_0000)
        );
        assert_eq!(nearest_bf16(f32::MAX), None);
        // -exp of a 16-bit number is never further than a rounding from what llama.cpp stored
        let between = -f64::from(f32::from_bits(0x3f80_8000)).exp() as f32;
        assert!(ssm_a_from_published(between).is_err(), "{between}");
        for not_negative in [0.0, 1.0, f32::NAN, f32::NEG_INFINITY] {
            assert!(
                ssm_a_from_published(not_negative).is_err(),
                "{not_negative}"
            );
        }
    }

    /// **The directory is the donor's order without the prediction block**: the tensors of no
    /// block by name, then the blocks by number (block 10 after block 2), each block's tensors by
    /// name, and nothing of a block at or past the main block count.
    #[test]
    fn the_rebuilt_directory_is_the_donors_order_without_the_prediction_block() {
        let published = [
            "blk.10.ssm_a",
            "blk.2.ffn_up.weight",
            "token_embd.weight",
            "blk.11.nextn.enorm.weight",
            "blk.2.attn_norm.weight",
            "output_norm.weight",
            "blk.0.ssm_out.weight",
            "output.weight",
            "blk.11.attn_q.weight",
        ];
        let order: Vec<&str> = text_tensor_order(&published, 11)
            .into_iter()
            .map(|index| published[index])
            .collect();
        assert_eq!(
            order,
            [
                "output.weight",
                "output_norm.weight",
                "token_embd.weight",
                "blk.0.ssm_out.weight",
                "blk.2.attn_norm.weight",
                "blk.2.ffn_up.weight",
                "blk.10.ssm_a",
            ]
        );
    }

    fn written_test_file(path: &Path, blocks: u32, prediction: Option<u32>) -> Vec<u8> {
        let mut metadata = vec![
            (
                "general.architecture".to_owned(),
                WrittenValue::String("qwen35".to_owned()),
            ),
            (
                "general.name".to_owned(),
                WrittenValue::String("..".to_owned()),
            ),
            (
                "general.finetune".to_owned(),
                WrittenValue::String("..".to_owned()),
            ),
            (
                "general.base_model.count".to_owned(),
                WrittenValue::Uint32(1),
            ),
            (
                "general.tags".to_owned(),
                WrittenValue::StringArray(vec!["quark".to_owned(), DONOR_TAG.to_owned()]),
            ),
            ("general.file_type".to_owned(), WrittenValue::Uint32(38)),
            (
                "qwen35.block_count".to_owned(),
                WrittenValue::Uint32(blocks),
            ),
            (
                "tokenizer.ggml.tokens".to_owned(),
                WrittenValue::StringArray(vec!["a".to_owned(), "b".to_owned()]),
            ),
        ];
        if let Some(prediction) = prediction {
            metadata.insert(
                7,
                (
                    "qwen35.nextn_predict_layers".to_owned(),
                    WrittenValue::Uint32(prediction),
                ),
            );
        }
        let tensor = |name: &str, dimensions: &[u64], quantization| PlannedTensor {
            name: name.to_owned(),
            dimensions: dimensions.to_vec(),
            quantization,
        };
        // llama.cpp's directory order: a block's matrices before its vectors, the head last
        let planned = vec![
            tensor("token_embd.weight", &[4, 2], QuantizationType::Bf16),
            tensor("blk.0.ssm_out.weight", &[32, 2], QuantizationType::Mxfp4),
            tensor("blk.0.ssm_a", &[2], QuantizationType::F32),
            tensor("blk.1.ffn_up.weight", &[32, 1], QuantizationType::Mxfp4),
            tensor("blk.1.attn_norm.weight", &[4], QuantizationType::F32),
            tensor("blk.2.attn_q.weight", &[4, 2], QuantizationType::Bf16),
            tensor("output_norm.weight", &[4], QuantizationType::F32),
        ];
        let mut stored = Vec::new();
        let file = File::create(path).expect("the test file");
        write_gguf(
            BufWriter::new(file),
            &metadata,
            &planned,
            |index, buffer| {
                let length = planned[index].byte_len().expect("sized") as usize;
                if planned[index].name == "blk.0.ssm_a" {
                    // one element llama.cpp rounds the other way, one both computations agree on
                    buffer.extend_from_slice(&0xc1c1_d280_u32.to_le_bytes());
                    buffer.extend_from_slice(&0xbd26_70e8_u32.to_le_bytes());
                } else {
                    buffer.extend((0..length).map(|byte| (index * 31 + byte) as u8));
                }
                if planned[index].name == "blk.1.ffn_up.weight" {
                    stored.clone_from(buffer);
                }
                Ok(())
            },
        )
        .expect("written");
        stored
    }

    /// **A published file is rebuilt tensor for tensor**, on a small file written here in
    /// llama.cpp's shape (three blocks of which one is the prediction block): the result reads back
    /// with the donor's metadata wording and the lineage keys, the main blocks' tensors in the
    /// donor's order with their bytes, `ssm_a` recomputed, and no tensor of the prediction block.
    #[test]
    fn a_published_file_is_rebuilt_tensor_for_tensor() {
        use tenta_model_formats::{GgufReadOutcome, MetadataArray, MetadataValue};
        let directory =
            std::env::temp_dir().join(format!("tenta-rebuild-published-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("a scratch directory");
        let published = directory.join("published.gguf");
        let up = written_test_file(&published, 3, Some(1));
        let GgufReadOutcome::Ready(source) = read_gguf(&published).expect("read").into_ready()
        else {
            panic!("the test file was not read");
        };
        let lineage = tenta_core_types::releases::QWEN38_27B_MXFP4
            .lineage()
            .expect("the converted release");
        let output = directory.join("served.gguf");
        let (bytes, sha256, tensors) =
            rebuild_from_document(source.document(), &published, lineage, &output)
                .expect("rebuilt");
        let GgufReadOutcome::Ready(served) = read_gguf(&output).expect("read").into_ready() else {
            panic!("the rebuilt file was not read");
        };
        let served = served.document();
        assert_eq!(
            (
                served.file_len(),
                crate::convert::pinned_digest(&output).expect("the file")
            ),
            (bytes, sha256)
        );
        assert_eq!(tensors, 6);
        let names: Vec<&str> = served
            .tensors()
            .iter()
            .map(|tensor| tensor.name.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "output_norm.weight",
                "token_embd.weight",
                "blk.0.ssm_a",
                "blk.0.ssm_out.weight",
                "blk.1.attn_norm.weight",
                "blk.1.ffn_up.weight",
            ]
        );
        let bytes_of = |name: &str| {
            let tensor = served
                .tensors()
                .iter()
                .find(|tensor| tensor.name == name)
                .expect("in the directory");
            let all = std::fs::read(&output).expect("the rebuilt file");
            let start = (served.data_offset() + tensor.relative_offset) as usize;
            all[start..start + tensor.byte_len as usize].to_vec()
        };
        assert_eq!(bytes_of("blk.1.ffn_up.weight"), up);
        assert_eq!(
            bytes_of("blk.0.ssm_a"),
            [0xc1c1_d27f_u32.to_le_bytes(), 0xbd26_70e8_u32.to_le_bytes()].concat()
        );
        let keys: Vec<&str> = served
            .metadata_entries()
            .iter()
            .map(|entry| entry.key.as_str())
            .collect();
        assert_eq!(
            keys,
            [
                "general.architecture",
                "general.name",
                "general.tags",
                "qwen35.block_count",
                "tokenizer.ggml.tokens",
                "tentaforge.lineage.repository",
                "tentaforge.lineage.revision",
                "tentaforge.lineage.files",
                "tentaforge.lineage.transformation",
                "tentaforge.lineage.quality",
            ]
        );
        assert_eq!(
            served.metadata("general.name"),
            Some(&MetadataValue::String(DONOR_NAME.to_owned()))
        );
        assert_eq!(
            served.metadata("qwen35.block_count"),
            Some(&MetadataValue::Unsigned(2))
        );
        match served.array("general.tags") {
            Some(MetadataArray::String(tags)) => {
                assert_eq!(tags.len(), 1);
                assert_eq!(&*tags[0], DONOR_TAG.as_bytes());
            }
            other => panic!("general.tags is {other:?}"),
        }
        // a file that is only prediction blocks, and one that does not say how many it has: refused,
        // and the unfinished file of a rebuild that stopped is not left behind
        for (blocks, prediction) in [(1, Some(1)), (3, None)] {
            written_test_file(&published, blocks, prediction);
            let GgufReadOutcome::Ready(source) = read_gguf(&published).expect("read").into_ready()
            else {
                panic!("the test file was not read");
            };
            let refused = rebuild_from_document(source.document(), &published, lineage, &output);
            assert!(
                refused.is_err(),
                "{blocks} blocks, prediction {prediction:?}"
            );
        }
        std::fs::write(&published, {
            let mut cut = std::fs::read(&published).expect("the test file");
            cut.truncate(cut.len() - 8);
            cut
        })
        .expect("cut");
        written_test_file(&directory.join("whole.gguf"), 3, Some(1));
        let GgufReadOutcome::Ready(whole) = read_gguf(&directory.join("whole.gguf"))
            .expect("read")
            .into_ready()
        else {
            panic!("the test file was not read");
        };
        // the directory of a whole file over the bytes of a cut one: the last tensor cannot be read
        let stopped = directory.join("stopped.gguf");
        assert!(rebuild_from_document(whole.document(), &published, lineage, &stopped).is_err());
        assert!(!stopped.exists() && !stopped.with_extension("gguf.partial").exists());
        drop(std::fs::remove_dir_all(&directory));
    }

    /// **The published file rebuilds the frozen file**: the pinned GGUF under the test-models
    /// directory comes out as the release's exact length and SHA-256 (37 GB read and written, so it
    /// runs when asked).
    #[test]
    #[ignore = "reads the 19 GB published file and writes the 18 GB served file"]
    fn the_published_quark_file_rebuilds_the_frozen_file() {
        let release = &tenta_core_types::releases::QWEN38_27B_MXFP4;
        let published = release.rebuilt_from().expect("a published file");
        let source = Path::new(tenta_test_models::path("bench"));
        let output = source.join("qwen38-27b-mxfp4-rebuilt.gguf");
        let report = rebuild_quark_mxfp4(
            release,
            release.lineage().expect("a lineage"),
            published,
            source,
            &output,
        )
        .expect("rebuilt");
        drop(std::fs::remove_file(&output));
        assert_eq!(report.tensors, release.tensor_count());
        assert_eq!(
            (report.bytes, hex(&report.sha256)),
            (release.file_len(), hex(&release.sha256()))
        );
        assert!(report.matches_profile);
    }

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
        ggml_nvfp4_blocks(&codes, &scales, &mut out).expect("a whole row");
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
        assert!(ggml_nvfp4_blocks(&codes[..24], &scales[..3], &mut out).is_err());
        for bad in [0x80_u8, 0x7f, 0xff] {
            let mut scales = scales.clone();
            scales[5] = bad;
            assert!(
                ggml_nvfp4_blocks(&codes, &scales, &mut out).is_err(),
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
