// =============================================================================
// File: gguf.rs
// Description: Converts a GGUF DFlash 2 drafter (llama.cpp's `dflash` architecture, Meta's INT4 drafter of Muse Glimmer
//              1.5 30B) into the drafter image with its projections' `Q4_K` blocks kept byte for byte (ADR-0012
//              amendment of 2026-12-19, TF-P02-141).
// Example: let image = DFlashImage::convert_gguf(&file_bytes, 52, 8)?;
// =============================================================================

//! **What the file holds and where it lands.** The export llama.cpp reads as `dflash` names the drafter's shape under
//! `dflash.*` and the tokenizer's mask word, stores every projection as ggml's `block_q4_K`, the convolutions' and the
//! selector's projections and its two codebooks as BF16, and the norms and the convolutions' base kernels as `f32`:
//!
//! | GGUF tensor | image |
//! |---|---|
//! | `fc.weight` `Q4_K [targets·d, d]` | the context projection's parts, `d` columns a target layer |
//! | `blk.L.attn_q`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down` `Q4_K` | the layer's own planes |
//! | `blk.L.attn_k`, `attn_v` `Q4_K` | the layer's key and value, and its context key and value (the same projection) |
//! | `blk.L.attn_conv_proj`, `ffn_conv_proj`, `selector_hidden` BF16 | re-encoded `Q8_0`, as the safetensors export's |
//! | `enc.output_norm`, `output_norm`, `blk.L.attn_norm`, `ffn_norm`, `attn_q_norm`, `attn_k_norm` `f32` | the context, output, pre-mixer, pre-MLP, query and key norms |
//! | `blk.L.attn_conv_base`, `ffn_conv_base` `f32 [side, tap, channel]` | laid out per channel as `[previous, current]` |
//! | `selector_predecessor`, `selector_successor` BF16 `[vocabulary, rank]` | the host tables, as stored |
//!
//! The file was checked against Meta's BF16 assistant on 2026-12-19: every tensor of the one has its counterpart in the
//! other at the same layout (the two checkpoints are trained apart, so their values correlate at 0.95 to 0.997 and are
//! not equal), and the query and key rows stand in the same half-split order. A tensor the table does not name is
//! refused by name, so nothing in the file goes unread.
//!
//! **The target layers.** `dflash.target_layers` counts a target layer from one, as llama.cpp's hidden-state index does
//! (index zero the embedding): Muse's `[2, 14, 26, 38, 50]` are the safetensors export's layers `[1, 13, 25, 37, 49]`.
//! The producer takes one off each and refuses a file that names the embedding, a layer twice or out of order, or a
//! layer past the target's own count.

use std::io::Cursor;

use tenta_execution_artifact::{
    DFLASH_Q8_STEP_COLUMNS, DFlashEncoding, DFlashLayout, DFlashMatrix, DFlashSelector,
    DFlashShape, DFlashTable, DFlashVector,
};
use tenta_model_formats::{
    Bf16Matrix, GgufDocument, GgufHeader, GgufLimits, GgufMetadata, GgufReadConstruction,
    GgufReadInput, MetadataArray, MetadataValue, QuantizationType, TensorDescriptor,
};

use super::{
    DFLASH2_GGUF_Q4K_TRANSFORMATION, DFlashImage, Destination, Dflash2Vector, SourceMatrix,
    SourcePlan, encode_matrices, refused, write_dflash2_vectors,
};
use crate::error::ServingResult;

/// The architecture llama.cpp's DFlash 2 drafter export names.
const ARCHITECTURE: &str = "dflash";

/// **The decoder layers of the target an entry drafts for**: the one count every class it names agrees on.
pub(super) fn target_layers_of(
    entry: &tenta_speculative::drafter::DrafterEntry,
) -> ServingResult<usize> {
    let mut counts = entry
        .target
        .classes
        .iter()
        .map(|class| class.decoder_layers);
    let first = counts
        .next()
        .ok_or_else(|| refused(format!("the entry {} names no target class", entry.id)))?;
    if counts.any(|count| count != first) {
        return Err(refused(format!(
            "the entry {} names target classes of different depths, so its taps have no one target",
            entry.id
        )));
    }
    Ok(first)
}

/// **A pinned GGUF drafter's shape from its header and tensor directory alone**, what placement needs before anything is
/// loaded; the conversion verifies the file whole in the read it converts.
pub(super) fn header_shape(
    path: &std::path::Path,
    target_layers: usize,
) -> ServingResult<DFlashShape> {
    let mut read = GgufReadConstruction::<std::io::Empty>::holding(
        GgufReadInput::Path {
            path: path.to_path_buf(),
        },
        GgufLimits::default(),
    );
    let header = GgufHeader::read(&mut read).map_err(|_| {
        refused(format!(
            "{}: the drafter GGUF's header is unreadable: {:?}",
            path.display(),
            read.refusal()
        ))
    })?;
    shape_of(&header, target_layers)
}

fn text<'a>(metadata: &'a impl GgufMetadata, key: &str) -> ServingResult<&'a str> {
    match metadata.metadata(key) {
        Some(MetadataValue::String(value)) => Ok(value),
        _ => Err(refused(format!("the drafter GGUF's {key} is not a string"))),
    }
}

fn count(metadata: &impl GgufMetadata, key: &str) -> ServingResult<usize> {
    let value = match metadata.metadata(key) {
        Some(MetadataValue::Unsigned(value)) => Some(*value),
        Some(MetadataValue::Signed(value)) => u64::try_from(*value).ok(),
        _ => None,
    };
    value
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| refused(format!("the drafter GGUF's {key} is not a count")))
}

fn real(metadata: &impl GgufMetadata, key: &str) -> ServingResult<f32> {
    metadata
        .metadata(key)
        .and_then(MetadataValue::as_f64)
        .map(|value| value as f32)
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or_else(|| refused(format!("the drafter GGUF's {key} is not a positive number")))
}

fn counts(metadata: &impl GgufMetadata, key: &str) -> ServingResult<Vec<u64>> {
    let wrong = || {
        refused(format!(
            "the drafter GGUF's {key} is not an array of counts"
        ))
    };
    Ok(match metadata.array(key).ok_or_else(wrong)? {
        MetadataArray::Uint8(values) => values.iter().map(|&value| u64::from(value)).collect(),
        MetadataArray::Uint16(values) => values.iter().map(|&value| u64::from(value)).collect(),
        MetadataArray::Uint32(values) => values.iter().map(|&value| u64::from(value)).collect(),
        MetadataArray::Uint64(values) => values.clone(),
        MetadataArray::Int32(values) => values
            .iter()
            .map(|&value| u64::try_from(value).map_err(|_| wrong()))
            .collect::<ServingResult<_>>()?,
        MetadataArray::Int64(values) => values
            .iter()
            .map(|&value| u64::try_from(value).map_err(|_| wrong()))
            .collect::<ServingResult<_>>()?,
        _ => return Err(wrong()),
    })
}

/// **The drafter's shape from the file's own keys**, refused key by key where the runtime does not compute it: a causal
/// export, a convolution of another width than two taps, a layer that does not slide, a drafter without a selector, or
/// taps that are not the target's layers.
fn shape_of(metadata: &impl GgufMetadata, target_layers: usize) -> ServingResult<DFlashShape> {
    let architecture = text(metadata, "general.architecture")?;
    if architecture != ARCHITECTURE {
        return Err(refused(format!(
            "the drafter GGUF's architecture is {architecture}, not {ARCHITECTURE}"
        )));
    }
    let key = |name: &str| format!("{ARCHITECTURE}.{name}");
    match metadata.metadata(&key("attention.causal")) {
        Some(MetadataValue::Bool(false)) => {}
        _ => {
            return Err(refused(
                "the drafter GGUF is not a non-causal export (dflash.attention.causal false): only Meta's \
                 non-causal DFlash 2 layers are read from a GGUF",
            ));
        }
    }
    if count(metadata, &key("conv_kernel_size"))? != 2 {
        return Err(refused(
            "the drafter GGUF's convolution is not of two taps (dflash.conv_kernel_size)",
        ));
    }
    let layers = count(metadata, &key("block_count"))?;
    let head_dim = count(metadata, &key("attention.key_length"))?;
    if count(metadata, &key("attention.value_length"))? != head_dim {
        return Err(refused(
            "the drafter GGUF's value heads are not its key heads' width",
        ));
    }
    let window = count(metadata, &key("attention.sliding_window"))?;
    let pattern = match metadata.array(&key("attention.sliding_window_pattern")) {
        Some(MetadataArray::Bool(pattern)) => pattern.clone(),
        _ => {
            return Err(refused(
                "the drafter GGUF's dflash.attention.sliding_window_pattern is not one flag a layer",
            ));
        }
    };
    if window < 2 || pattern.len() != layers || !pattern.iter().all(|slides| *slides) {
        return Err(refused(
            "the drafter GGUF's layers do not all slide under one window of at least two positions",
        ));
    }
    let named = counts(metadata, &key("target_layers"))?;
    let mut taps = Vec::with_capacity(named.len());
    for &layer in &named {
        // llama.cpp's hidden-state index: zero the embedding, `n` the residual after target layer `n - 1`
        let tap = layer
            .checked_sub(1)
            .and_then(|tap| u32::try_from(tap).ok())
            .filter(|tap| (*tap as usize) < target_layers)
            .ok_or_else(|| {
                refused(format!(
                    "the drafter GGUF's dflash.target_layers {named:?} do not name the target's layers: each less \
                     one must be a layer of the target's {target_layers}"
                ))
            })?;
        if taps.last().is_some_and(|last| *last >= tap) {
            return Err(refused(format!(
                "the drafter GGUF's dflash.target_layers {named:?} are not ascending"
            )));
        }
        taps.push(tap);
    }
    if taps.is_empty() {
        return Err(refused("the drafter GGUF names no target layer"));
    }
    let mask_token = count(metadata, "tokenizer.ggml.mask_token_id")?;
    let vocabulary = metadata
        .array("tokenizer.ggml.tokens")
        .map(MetadataArray::len)
        .ok_or_else(|| refused("the drafter GGUF holds no tokenizer.ggml.tokens"))?;
    let shape = DFlashShape {
        model_dim: count(metadata, &key("embedding_length"))?,
        hidden_dim: count(metadata, &key("feed_forward_length"))?,
        block_size: count(metadata, &key("block_size"))?,
        mask_token: u32::try_from(mask_token)
            .map_err(|_| refused("the drafter GGUF's mask word is past the vocabulary"))?,
        target_layers: taps,
        layers,
        heads: count(metadata, &key("attention.head_count"))?,
        kv_heads: count(metadata, &key("attention.head_count_kv"))?,
        head_dim,
        rope_base: real(metadata, &key("rope.freq_base"))?,
        epsilon: real(metadata, &key("attention.layer_norm_rms_epsilon"))?,
        conv_group: count(metadata, &key("conv_group_size"))?,
        // a non-causal layer sees a key below the window from its query on either side
        radius: window - 1,
        vocabulary: u32::try_from(vocabulary)
            .map_err(|_| refused("the drafter GGUF's vocabulary is past a word"))?,
        selector: Some(DFlashSelector {
            rank: count(metadata, &key("selector_rank"))?,
            top_k: count(metadata, &key("selector_top_k"))?,
        }),
        windows: Vec::new(),
        never_proposed: Vec::new(),
    };
    if shape.mask_token >= shape.vocabulary || shape.conv_group == 0 {
        return Err(refused(
            "the drafter GGUF's mask word or convolution group is not one the drafter computes",
        ));
    }
    DFlashLayout::with_projections(&shape, DFlashEncoding::Q4K)
        .map_err(|error| refused(error.to_string()))?;
    Ok(shape)
}

/// **The file's tensors, each read at most once**: a tensor is found by name and held to its type and dimensions, and
/// [`Self::unread`] names any the conversion did not read.
struct Tensors<'a> {
    document: &'a GgufDocument,
    payload: &'a [u8],
    read: Vec<bool>,
}

impl<'a> Tensors<'a> {
    fn get(
        &mut self,
        name: &str,
        quantization: QuantizationType,
        dimensions: &[usize],
    ) -> ServingResult<&'a [u8]> {
        let document = self.document;
        let (index, tensor): (usize, &TensorDescriptor) = document
            .tensors()
            .iter()
            .enumerate()
            .find(|(_, tensor)| tensor.name == name)
            .ok_or_else(|| refused(format!("the drafter GGUF holds no {name}")))?;
        if tensor.quantization != quantization {
            return Err(refused(format!(
                "the drafter GGUF's {name} is {}, where the drafter reads {}",
                tensor.quantization.name(),
                quantization.name()
            )));
        }
        let wanted: Vec<u64> = dimensions.iter().map(|&value| value as u64).collect();
        if tensor.dimensions != wanted {
            return Err(refused(format!(
                "the drafter GGUF's {name} is {:?}, where the shape names {wanted:?}",
                tensor.dimensions
            )));
        }
        let start = document
            .data_offset()
            .checked_add(tensor.relative_offset)
            .and_then(|start| usize::try_from(start).ok());
        let bytes = start
            .and_then(|start| {
                self.payload
                    .get(start..start.checked_add(usize::try_from(tensor.byte_len).ok()?)?)
            })
            .ok_or_else(|| refused(format!("the drafter GGUF's {name} lies past the file")))?;
        if let Some(seen) = self.read.get_mut(index) {
            *seen = true;
        }
        Ok(bytes)
    }

    fn f32s(&mut self, name: &str, dimensions: &[usize]) -> ServingResult<Vec<f32>> {
        Ok(self
            .get(name, QuantizationType::F32, dimensions)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect())
    }

    fn bf16(&mut self, name: &str, rows: usize, columns: usize) -> ServingResult<Bf16Matrix<'a>> {
        let bytes = self.get(name, QuantizationType::Bf16, &[columns, rows])?;
        Bf16Matrix::over(rows, columns, bytes)
            .ok_or_else(|| refused(format!("the drafter GGUF's {name} is not its dimensions")))
    }

    fn unread(&self) -> Option<&str> {
        self.document
            .tensors()
            .iter()
            .zip(&self.read)
            .find(|(_, seen)| !**seen)
            .map(|(tensor, _)| tensor.name.as_str())
    }
}

/// Copies a `Q4_K` plane's columns `first_column ..` (whole blocks) into matrix `kind` of layer (or target layer)
/// `index`, a `Q4_K` matrix of `layout`, row by row.
fn put_q4k(
    bytes: &mut [u8],
    layout: &DFlashLayout,
    (kind, index): (DFlashMatrix, usize),
    plane: &[u8],
    (plane_columns, first_column): (usize, usize),
) -> ServingResult<()> {
    let placed = layout
        .placed_matrix(kind, index)
        .map_err(|error| refused(error.to_string()))?;
    let block = DFlashEncoding::Q4K.step_bytes();
    let plane_row = plane_columns / DFLASH_Q8_STEP_COLUMNS * block;
    let row = placed.columns / DFLASH_Q8_STEP_COLUMNS * block;
    let skip = first_column / DFLASH_Q8_STEP_COLUMNS * block;
    if placed.encoding != DFlashEncoding::Q4K || plane.len() != placed.rows * plane_row {
        return Err(refused("a Q4_K plane is not its destination's"));
    }
    for at in 0..placed.rows {
        let source = plane
            .get(at * plane_row + skip..at * plane_row + skip + row)
            .ok_or_else(|| refused("a Q4_K part lies past its plane"))?;
        bytes
            .get_mut(placed.offset + at * row..placed.offset + (at + 1) * row)
            .ok_or_else(|| refused("a Q4_K matrix lies past the image"))?
            .copy_from_slice(source);
    }
    Ok(())
}

impl DFlashImage {
    /// **Converts a GGUF DFlash 2 drafter** (the module note) for a target of `target_layers` decoder layers: its shape
    /// from its own keys, every projection's `Q4_K` blocks kept byte for byte, its BF16 projections re-encoded as
    /// `Q8_0` over `threads` workers, its vectors and codebooks as stored ([`DFLASH2_GGUF_Q4K_TRANSFORMATION`]).
    pub fn convert_gguf(bytes: &[u8], target_layers: usize, threads: usize) -> ServingResult<Self> {
        let mut read = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: Cursor::new(bytes),
                file_len: bytes.len() as u64,
            },
            GgufLimits::default(),
        );
        if GgufDocument::read(&mut read, None).is_err() {
            return Err(refused(format!(
                "the drafter GGUF is unreadable: {:?}",
                read.refusal()
            )));
        }
        let document = read
            .document()
            .ok_or_else(|| refused("the drafter GGUF read no document"))?;
        let shape = shape_of(document, target_layers)?;
        let layout = DFlashLayout::with_projections(&shape, DFlashEncoding::Q4K)
            .map_err(|error| refused(error.to_string()))?;
        let mut tensors = Tensors {
            document,
            payload: bytes,
            read: vec![false; document.tensors().len()],
        };
        let d = shape.model_dim;
        let (q, kv, hidden) = (shape.query_width(), shape.kv_width(), shape.hidden_dim);
        let mut image = vec![0_u8; layout.total_bytes()];
        let q4k = QuantizationType::Q4K;
        let targets = shape.target_layers.len();
        let fc = tensors.get("fc.weight", q4k, &[targets * d, d])?;
        for part in 0..targets {
            put_q4k(
                &mut image,
                &layout,
                (DFlashMatrix::Context, part),
                fc,
                (targets * d, part * d),
            )?;
        }
        for layer in 0..shape.layers {
            let name = |part: &str| format!("blk.{layer}.{part}.weight");
            for (part, rows, columns, kinds) in [
                ("attn_q", q, d, &[DFlashMatrix::Query][..]),
                (
                    "attn_k",
                    kv,
                    d,
                    &[DFlashMatrix::Key, DFlashMatrix::ContextKey][..],
                ),
                (
                    "attn_v",
                    kv,
                    d,
                    &[DFlashMatrix::Value, DFlashMatrix::ContextValue][..],
                ),
                ("attn_output", d, q, &[DFlashMatrix::Output][..]),
                ("ffn_gate", hidden, d, &[DFlashMatrix::Gate][..]),
                ("ffn_up", hidden, d, &[DFlashMatrix::Up][..]),
                ("ffn_down", d, hidden, &[DFlashMatrix::Down][..]),
            ] {
                let plane = tensors.get(&name(part), q4k, &[columns, rows])?;
                for &kind in kinds {
                    put_q4k(&mut image, &layout, (kind, layer), plane, (columns, 0))?;
                }
            }
        }
        let selector = shape
            .selector
            .ok_or_else(|| refused("the drafter GGUF names no selector"))?;
        let at = |kind, index| Destination {
            kind,
            index,
            first_row: 0,
            first_column: 0,
        };
        let mut plans = Vec::new();
        for layer in 0..shape.layers {
            for (part, kind) in [
                ("attn_conv_proj", DFlashMatrix::MixerConv),
                ("ffn_conv_proj", DFlashMatrix::MlpConv),
            ] {
                plans.push(SourcePlan {
                    matrix: SourceMatrix::Bf16(tensors.bf16(
                        &format!("blk.{layer}.{part}.weight"),
                        shape.conv_rows(),
                        d,
                    )?),
                    destinations: vec![at(kind, layer)],
                });
            }
        }
        plans.push(SourcePlan {
            matrix: SourceMatrix::Bf16(tensors.bf16("selector_hidden.weight", selector.rank, d)?),
            destinations: vec![at(DFlashMatrix::SelectorProjection, 0)],
        });
        for (table, name) in [
            (
                DFlashTable::PredecessorCodebook,
                "selector_predecessor.weight",
            ),
            (DFlashTable::SuccessorCodebook, "selector_successor.weight"),
        ] {
            let placed = layout
                .placed_table(table)
                .map_err(|error| refused(error.to_string()))?;
            let published = tensors.bf16(name, placed.rows, placed.columns)?;
            image
                .get_mut(placed.offset..placed.offset + placed.bytes())
                .ok_or_else(|| refused("a table lies past the image"))?
                .copy_from_slice(published.bytes());
        }
        let vectors = std::cell::RefCell::new(&mut tensors);
        write_dflash2_vectors(&shape, &layout, &mut image, |vector, dimensions| {
            let name = match vector {
                Dflash2Vector::Norm(DFlashVector::ContextNorm, _) => {
                    "enc.output_norm.weight".to_owned()
                }
                Dflash2Vector::Norm(DFlashVector::OutputNorm, _) => "output_norm.weight".to_owned(),
                Dflash2Vector::Norm(DFlashVector::PreMixerNorm, layer) => {
                    format!("blk.{layer}.attn_norm.weight")
                }
                Dflash2Vector::Norm(DFlashVector::PreMlpNorm, layer) => {
                    format!("blk.{layer}.ffn_norm.weight")
                }
                Dflash2Vector::Norm(DFlashVector::QueryNorm, layer) => {
                    format!("blk.{layer}.attn_q_norm.weight")
                }
                Dflash2Vector::Norm(DFlashVector::KeyNorm, layer) => {
                    format!("blk.{layer}.attn_k_norm.weight")
                }
                Dflash2Vector::ConvBase { layer, mlp } => {
                    format!("blk.{layer}.{}_conv_base", if mlp { "ffn" } else { "attn" })
                }
                Dflash2Vector::Norm(kind, _) => {
                    return Err(refused(format!(
                        "a GGUF DFlash 2 drafter holds no {kind:?}"
                    )));
                }
            };
            // the file's dimensions are ggml's, innermost first
            let innermost_first: Vec<usize> = dimensions
                .iter()
                .rev()
                .map(|&value| value as usize)
                .collect();
            vectors.borrow_mut().f32s(&name, &innermost_first)
        })?;
        if let Some(name) = tensors.unread() {
            return Err(refused(format!(
                "the drafter GGUF holds {name}, which no part of the drafter reads"
            )));
        }
        let largest_reencode_error = encode_matrices(&plans, &layout, &mut image, threads.max(1))?;
        Ok(Self {
            shape,
            layout,
            bytes: image,
            source_digest: document.digest(),
            transformation: DFLASH2_GGUF_Q4K_TRANSFORMATION,
            largest_reencode_error,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_model_formats::{PlannedTensor, WrittenValue, write_gguf};

    const D: usize = 256;
    const HIDDEN: usize = 512;
    const Q: usize = 256;
    const KV: usize = 128;
    const LAYERS: usize = 2;
    const RANK: usize = 32;
    const VOCABULARY: usize = 64;
    /// The decoder layers of the made-up target the drafter taps.
    const TARGET_LAYERS: usize = 6;

    fn metadata(taps: &[i32]) -> Vec<(String, WrittenValue)> {
        let key = |name: &str| format!("{ARCHITECTURE}.{name}");
        let count = |value: usize| WrittenValue::Uint32(value as u32);
        vec![
            (
                "general.architecture".to_owned(),
                WrittenValue::String(ARCHITECTURE.to_owned()),
            ),
            (key("block_count"), count(LAYERS)),
            (key("embedding_length"), count(D)),
            (key("feed_forward_length"), count(HIDDEN)),
            (key("attention.head_count"), count(Q / 128)),
            (key("attention.head_count_kv"), count(KV / 128)),
            (key("attention.causal"), WrittenValue::Bool(false)),
            (key("rope.freq_base"), WrittenValue::Float32(500_000.0)),
            (
                key("attention.layer_norm_rms_epsilon"),
                WrittenValue::Float32(1e-5),
            ),
            (key("attention.key_length"), count(128)),
            (key("attention.value_length"), count(128)),
            (key("block_size"), count(16)),
            (key("conv_kernel_size"), count(2)),
            (key("conv_group_size"), count(16)),
            (key("selector_rank"), count(RANK)),
            (key("selector_top_k"), count(4)),
            (
                key("target_layers"),
                WrittenValue::Int32Array(taps.to_vec()),
            ),
            (key("attention.sliding_window"), count(2048)),
            (
                key("attention.sliding_window_pattern"),
                WrittenValue::BoolArray(vec![true; LAYERS]),
            ),
            (
                "tokenizer.ggml.tokens".to_owned(),
                WrittenValue::StringArray((0..VOCABULARY).map(|word| format!("w{word}")).collect()),
            ),
            ("tokenizer.ggml.mask_token_id".to_owned(), count(3)),
        ]
    }

    /// Every tensor of a made-up drafter, ggml's dimensions (innermost first).
    fn tensors(extra: bool) -> Vec<PlannedTensor> {
        let tensor = |name: String, dimensions: &[usize], quantization| PlannedTensor {
            name,
            dimensions: dimensions.iter().map(|&value| value as u64).collect(),
            quantization,
        };
        let (q4k, bf16, f32) = (
            QuantizationType::Q4K,
            QuantizationType::Bf16,
            QuantizationType::F32,
        );
        let conv_rows = 4 * (D / 16);
        let mut all = vec![
            tensor("fc.weight".to_owned(), &[2 * D, D], q4k),
            tensor("enc.output_norm.weight".to_owned(), &[D], f32),
            tensor("output_norm.weight".to_owned(), &[D], f32),
            tensor("selector_hidden.weight".to_owned(), &[D, RANK], bf16),
            tensor(
                "selector_predecessor.weight".to_owned(),
                &[RANK, VOCABULARY],
                bf16,
            ),
            tensor(
                "selector_successor.weight".to_owned(),
                &[RANK, VOCABULARY],
                bf16,
            ),
        ];
        for layer in 0..LAYERS {
            let name = |part: &str| format!("blk.{layer}.{part}");
            all.extend([
                tensor(name("attn_q.weight"), &[D, Q], q4k),
                tensor(name("attn_k.weight"), &[D, KV], q4k),
                tensor(name("attn_v.weight"), &[D, KV], q4k),
                tensor(name("attn_output.weight"), &[Q, D], q4k),
                tensor(name("ffn_gate.weight"), &[D, HIDDEN], q4k),
                tensor(name("ffn_up.weight"), &[D, HIDDEN], q4k),
                tensor(name("ffn_down.weight"), &[HIDDEN, D], q4k),
                tensor(name("attn_conv_proj.weight"), &[D, conv_rows], bf16),
                tensor(name("ffn_conv_proj.weight"), &[D, conv_rows], bf16),
                tensor(name("attn_conv_base"), &[D, 2, 2], f32),
                tensor(name("ffn_conv_base"), &[D, 2, 2], f32),
                tensor(name("attn_norm.weight"), &[D], f32),
                tensor(name("ffn_norm.weight"), &[D], f32),
                tensor(name("attn_q_norm.weight"), &[128], f32),
                tensor(name("attn_k_norm.weight"), &[128], f32),
            ]);
        }
        if extra {
            all.push(tensor("blk.0.attn_q.bias".to_owned(), &[Q], f32));
        }
        all
    }

    /// A made-up file: every tensor's bytes a function of its index and place, BF16 and `f32` values finite and small.
    fn file(taps: &[i32], extra: bool) -> Vec<u8> {
        let planned = tensors(extra);
        let mut out = Vec::new();
        write_gguf(&mut out, &metadata(taps), &planned, |index, buffer| {
            let tensor = &planned[index];
            let length = tensor.byte_len().ok_or("unsized")? as usize;
            let byte = |at: usize| ((index * 131 + at * 7) % 251) as u8;
            buffer.clear();
            match tensor.quantization {
                QuantizationType::Q4K => buffer.extend((0..length).map(byte)),
                QuantizationType::Bf16 => {
                    for at in 0..length / 2 {
                        let value = (byte(at) as f32 - 125.0) / 256.0;
                        buffer.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
                    }
                }
                _ => {
                    for at in 0..length / 4 {
                        buffer.extend_from_slice(&(byte(at) as f32 / 64.0).to_le_bytes());
                    }
                }
            }
            Ok(())
        })
        .expect("written");
        out
    }

    /// **A GGUF drafter converts with its projections' blocks kept** (ADR-0012 amendment of 2026-12-19): its taps are the
    /// file's less one; every row of every `Q4_K` plane is the file's row (the context projection's parts its columns of
    /// each target layer, the key and value twice, as the layer's and the context's); the norms, the convolutions' base
    /// kernels per channel `[previous, current]` and the codebooks are the file's values; the load names profile
    /// version 5 and destination code 3 and passes the host's admission.
    ///
    /// **Mutation caught:** the taps read as stored, a part cut at the wrong columns, a context key not the layer's
    /// key, a projection re-encoded, the norms swapped, a convolution's taps in the other order, or the load naming
    /// `Q8_0`.
    #[test]
    fn a_gguf_drafter_converts_with_its_q4k_blocks_kept() {
        let bytes = file(&[2, 4], false);
        let image = DFlashImage::convert_gguf(&bytes, TARGET_LAYERS, 2).expect("converted");
        let shape = &image.shape;
        assert_eq!(shape.target_layers, [1, 3]);
        assert_eq!(
            (shape.model_dim, shape.hidden_dim, shape.layers),
            (D, HIDDEN, LAYERS)
        );
        assert_eq!(
            (shape.radius, shape.mask_token, shape.vocabulary),
            (2047, 3, 64)
        );
        assert_eq!(image.layout.projections(), DFlashEncoding::Q4K);
        assert_eq!(image.transformation, DFLASH2_GGUF_Q4K_TRANSFORMATION);
        assert_eq!(image.bytes.len(), image.layout.total_bytes());
        let mut read = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: Cursor::new(bytes.as_slice()),
                file_len: bytes.len() as u64,
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).expect("read");
        let document = read.document().expect("a document");
        assert_eq!(image.source_digest, document.digest());
        let of = |name: &str| {
            let tensor = document
                .tensors()
                .iter()
                .find(|tensor| tensor.name == name)
                .expect(name);
            let start = (document.data_offset() + tensor.relative_offset) as usize;
            &bytes[start..start + tensor.byte_len as usize]
        };
        let row_bytes = |columns: usize| columns / 256 * 144;
        let matrix = |kind, index| {
            let placed = image.layout.placed_matrix(kind, index).expect("placed");
            &image.bytes[placed.offset..placed.offset + placed.bytes()]
        };
        let fc = of("fc.weight");
        for part in 0..2 {
            let kept = matrix(DFlashMatrix::Context, part);
            for row in 0..D {
                assert_eq!(
                    &kept[row * row_bytes(D)..][..row_bytes(D)],
                    &fc[row * row_bytes(2 * D) + part * row_bytes(D)..][..row_bytes(D)],
                    "context part {part} row {row}"
                );
            }
        }
        for layer in 0..LAYERS {
            let name = |part: &str| format!("blk.{layer}.{part}.weight");
            for (part, kind) in [
                ("attn_q", DFlashMatrix::Query),
                ("attn_k", DFlashMatrix::Key),
                ("attn_k", DFlashMatrix::ContextKey),
                ("attn_v", DFlashMatrix::Value),
                ("attn_v", DFlashMatrix::ContextValue),
                ("attn_output", DFlashMatrix::Output),
                ("ffn_gate", DFlashMatrix::Gate),
                ("ffn_up", DFlashMatrix::Up),
                ("ffn_down", DFlashMatrix::Down),
            ] {
                assert_eq!(matrix(kind, layer), of(&name(part)), "{kind:?} {layer}");
            }
        }
        let vector = |kind, index| {
            let placed = image.layout.placed_vector(kind, index).expect("placed");
            image.bytes[placed.offset..placed.offset + placed.elements * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect::<Vec<_>>()
        };
        let stored = |name: &str| {
            of(name)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            vector(DFlashVector::ContextNorm, 0),
            stored("enc.output_norm.weight")
        );
        assert_eq!(
            vector(DFlashVector::OutputNorm, 0),
            stored("output_norm.weight")
        );
        assert_eq!(
            vector(DFlashVector::PreMlpNorm, 1),
            stored("blk.1.ffn_norm.weight")
        );
        assert_eq!(
            vector(DFlashVector::KeyNorm, 1),
            stored("blk.1.attn_k_norm.weight")
        );
        let base = stored("blk.1.ffn_conv_base");
        let post = vector(DFlashVector::MlpPostConv, 1);
        for channel in [0, 17, D - 1] {
            // side 1 (post), tap 1 the previous row, tap 0 the current one
            assert_eq!(post[2 * channel], base[(2 + 1) * D + channel]);
            assert_eq!(post[2 * channel + 1], base[2 * D + channel]);
        }
        let successor = image
            .layout
            .placed_table(DFlashTable::SuccessorCodebook)
            .expect("placed");
        assert_eq!(
            &image.bytes[successor.offset..successor.offset + successor.bytes()],
            of("selector_successor.weight")
        );
        assert!(image.largest_reencode_error > 0.0 && image.largest_reencode_error < 1.0);
        assert_eq!(image.destination_encoding(), 3);
        let load = image.load(4096).expect("a load");
        load.snapshot.admit().expect("the snapshot is admitted");
        let manifest = tenta_execution_artifact::ExecutionManifest::decode(&load.manifest)
            .expect("the manifest decodes");
        assert_eq!(
            manifest.profile.version,
            tenta_execution_artifact::DFLASH_Q4K_PROFILE_VERSION
        );
        assert_eq!(manifest.tensors[0].encoding, 3);
        assert_eq!(
            tenta_execution_artifact::decode_dflash_image_shape(&load.metadata).expect("decoded"),
            (shape.clone(), DFlashEncoding::Q4K)
        );
        assert!(tenta_execution_artifact::decode_dflash_shape(&load.metadata).is_err());
    }

    /// **A file whose taps are not the target's layers, or that holds a tensor no part reads, is refused by name**:
    /// a tap of zero (the embedding), a tap past the target's layers, taps out of order, and a bias the drafter has no
    /// place for.
    #[test]
    fn a_gguf_drafter_off_its_targets_taps_or_with_an_unread_tensor_is_refused() {
        for taps in [&[0, 4][..], &[2, 7][..], &[4, 2][..]] {
            let refusal = DFlashImage::convert_gguf(&file(taps, false), TARGET_LAYERS, 1)
                .expect_err("refused");
            assert!(
                refusal.to_string().contains("dflash.target_layers"),
                "{refusal}"
            );
        }
        let refusal =
            DFlashImage::convert_gguf(&file(&[2, 4], true), TARGET_LAYERS, 1).expect_err("refused");
        assert!(
            refusal.to_string().contains("blk.0.attn_q.bias"),
            "{refusal}"
        );
    }
}

#[cfg(test)]
mod file_tests {
    use super::*;
    use crate::dflash::{CATALOGUE, drafter_by_id, load_pinned};

    /// **Meta's INT4 drafter GGUF converts from its pinned file with every projection's blocks kept** (TF-P02-141,
    /// ADR-0012 amendment of 2026-12-19): read and verified through the catalogue's pin, its shape is the BF16
    /// assistant's (five non-causal layers of 6,656, 32 query and 8 key heads of 128, feed-forward 19,968, block 16,
    /// mask 201,818, radius 2,047, selector 256 and 16) with its taps 1, 13, 25, 37 and 49 (the file's less one); every
    /// `Q4_K` plane of the image is one run a block (`tenta_quant::q4_k_plane_runs`, the repack each backend reads them
    /// through); and the image is its layout's length under profile version 5.
    #[test]
    #[ignore = "reads Meta's drafter GGUF under the test models' muse-glimmer/meta-gguf/ (1.9 GB)"]
    fn metas_drafter_gguf_converts_with_its_blocks_kept() {
        let entry = drafter_by_id(
            CATALOGUE,
            tenta_speculative::drafter::SERVING_MUSE_GLIMMER_DFLASH,
        )
        .expect("the entry");
        let directory = std::path::Path::new(tenta_test_models::path("muse-glimmer/meta-gguf"));
        let header = super::super::pinned_shape(entry, directory).expect("the header's shape");
        let started = std::time::Instant::now();
        let image = load_pinned(entry, directory, 8).expect("converted");
        let elapsed = started.elapsed().as_secs_f64();
        let shape = &image.shape;
        assert_eq!(&header, shape);
        assert_eq!(
            (shape.model_dim, shape.hidden_dim, shape.layers),
            (6656, 19_968, 5)
        );
        assert_eq!((shape.heads, shape.kv_heads, shape.head_dim), (32, 8, 128));
        assert_eq!(
            (shape.block_size, shape.mask_token, shape.vocabulary),
            (16, 201_818, 202_048)
        );
        assert_eq!(shape.target_layers, [1, 13, 25, 37, 49]);
        assert_eq!((shape.radius, shape.conv_group), (2047, 16));
        assert!(shape.windows.is_empty());
        assert_eq!(shape.selector.map(|s| (s.rank, s.top_k)), Some((256, 16)));
        assert_eq!(image.transformation, DFLASH2_GGUF_Q4K_TRANSFORMATION);
        assert_eq!(image.bytes.len(), image.layout.total_bytes());
        let mut planes = 0;
        for (kind, index, placed) in image.layout.matrices() {
            if placed.encoding != DFlashEncoding::Q4K {
                continue;
            }
            let plane = &image.bytes[placed.offset..placed.offset + placed.bytes()];
            let runs = tenta_quant::q4_k_plane_runs(plane, placed.rows, placed.columns)
                .unwrap_or_else(|refusal| panic!("{kind:?} {index}: {refusal:?}"));
            assert_eq!(runs.len(), placed.rows * placed.columns / 256);
            planes += 1;
        }
        assert_eq!(planes, 5 + 5 * 9);
        let load = image.load(4096).expect("a load");
        load.snapshot.admit().expect("the snapshot is admitted");
        eprintln!(
            "converted in {elapsed:.1} s: image {} bytes, {} on the card, {planes} Q4_K planes one run a block, largest \
             re-encode error {:e}",
            image.bytes.len(),
            image.layout.device_bytes(),
            image.largest_reencode_error
        );
    }
}
