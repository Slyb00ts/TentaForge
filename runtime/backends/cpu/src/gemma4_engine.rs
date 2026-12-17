// =============================================================================
// File: gemma4_engine.rs
// Description: The CPU oracle of Gemma 4's text decoder (profile kind 16, ADR-0016 amendment of 2026-12-02, slice 3): the dense decoder's seats, pool and words over a Gemma 4 program read from its resident image (Q4_0, Q6_K, F16 and F32 as the file stores them), its shared layers reading their producer's keys and values, the sliding window, and the prefill skip of decision 7.
// Example: let program = DenseProgram::new(&metadata, &constants)?; // metadata carrying the Gemma 4 text block
// =============================================================================

//! **What this is.** The definition every GPU backend's Gemma 4 is held to (decision 9 of the amendment). It is a child
//! of [`crate::dense_engine`]: a Gemma 4 load is a dense decoder's load (its seats, its key/value pool, its words and
//! their claims are the dense decoder's), and only the program and its wave differ. The CPU does not serve Gemma 4 to
//! users (the stage is GPU only); this engine is the oracle.
//!
//! **The model**, one token row at a time (every operation is the row's own; the products are the only operations that
//! see several rows, and their reduction order does not depend on how many):
//! - `h = E[tok] · s` with `E` the `Q6_K` word table and `s` the block's embedding scale (`√hidden` rounded to
//!   `bfloat16`, 39.25 on E2B, as `transformers` computes it).
//! - The per-layer inputs: `P[l] = (rms(W_ple·h · hidden^−½) · w_n + T[tok][l] · √per_layer) · 2^−½`, `W_ple` the `F16`
//!   projection (its own exact product), `T` the `Q6_K` per-layer token table, `w_n` its norm.
//! - Each layer: `x = rms(h)·w_attn`; `q = Q·x`, each head `rms(q)·w_q` then rotated; on a layer that owns keys and values
//!   `k = K·x` (each head `rms(k)·w_k`, rotated) and `v = V·x` (each head `rms(v)`, no weight), written to the seat's
//!   half-precision cache; attention over the producer layer's cache (a sliding layer sees its last `window`
//!   positions, its own included), scale 1; `h += rms(O·a)·w_post_attn`; `h += rms(D·(gelu(G·x') ⊙ U·x'))·w_post_ffn`
//!   with `x' = rms(h)·w_ffn`; `h += rms(Pr·(gelu(Gi·h) ⊙ P[l]))·w_post`; `h *= layer_output_scale`.
//! - The logits of a row whose output is read: `E · rms(h)·w_out`, the tied head. The soft-cap `30·tanh(z/30)` is the
//!   pick definition's (decision 8), not the engine's: the engine answers the raw head, and the greedy pick is the same.
//!
//! **The rotary** turns pairs `(i, i + half)` of each head (`rotate_half`). A sliding head turns every pair at
//! `θ_s^(−2i/width)`; a full head at `θ_f^(−2i/width) / rope_freqs[i]`, whose factors leave 64 of E2B's 256 pairs turning
//! and the rest at an angle of about `10^−30` (llama.cpp's reading of the same file). An angle is the position times the
//! frequency in `f64`, its cosine and sine `tenta-cos` and `tenta-sin` v1, each rounded once
//! ([`tenta_schedule::rotary`], the angles every engine reads).
//!
//! **Products.** Every matrix is read in its file encoding: `Q4_0` and `Q6_K` by the integer product (each row's
//! activations quantised to `Q8` blocks, 32 values for `Q4_0`, 256 for `Q6_K`; [`crate::encoder_int`]), the `F16`
//! projection by the exact `f32` product. The dense decoder's rule is one product for a whole program: the integer one
//! by default, the exact `f32` one for every plane under `--prompt-precision exact` (`Compute::Exact`, `Quant::Q40` for
//! the `Q4_0` planes); the oracle a GPU is held to steps the exact one (the coordinator's ruling of 2026-12-05: a
//! reference no noisier than the device under test).
//!
//! **The prefill skip (decision 7).** The layers past the last owning one write no state, so a wave carries through them
//! only the rows whose output is read: the last row of a run that asks for its logits. A wave that reads none stops at
//! the first shared layer. Every row's operations are its own, so the rows read answer the same bits with and without
//! the skip (`gemma4_engine_tests::the_prefill_skip_keeps_the_last_rows_bits`).

use super::{DenseProgram, DenseRun, PlaneRef, Segment, over_rows};
use crate::dense_kernels::{Quant, dequantize_row, f16_bits, product, read_out, rms_norm, shared};
use crate::encoder_int::{Activations, Compute, IntFormat, Job, PlaneGeometry, product_group};
use crate::encoder_kernels::LeaseCapped as _;
use crate::hybrid_step::Attend;
use crate::kv_arena::{KvRecord, KvRun, KvView, Reading, Side, Writing};
use std::io;
use std::ops::Range;
use std::sync::atomic::Ordering;
use tenta_core_types::encoding_code::Q4_0_SOURCE;
use tenta_core_types::encoding_code::{BF16_RESIDENT, MLX_AFFINE_RESIDENT};
use tenta_cpu_simd::{Isa, WorkerPool};
use tenta_execution_artifact::{
    AffineResident, GEMMA4_BF16, GEMMA4_F16, GEMMA4_F32, GEMMA4_FULL_ATTENTION, GEMMA4_Q6_K,
    GEMMA4_VALUES_FROM_KEYS, Gemma4Metadata, ResidentMetadata,
};
use tenta_pool_runtime::{KvRows, RowPlace};
use tenta_schedule::rotary::{
    PerLayerScales, divided_frequencies, half_frequencies, rotary_angles,
};
use tenta_schedule::shared_kv::{RowsRead, first_visible, rows_read, skip_from, visible_positions};

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.into())
}

/// Bytes of one 256-column step of a `Q6_K` row.
const Q6_K_STEP_BYTES: usize = 210;

/// **A matrix of the weights arena**, as the integer product (or the `F16` product) reads it: row-major, its rows whole
/// 256-column steps of its encoding; or a matrix a release stores in a resident layout (`resident`), which only the
/// exact product reads (the oracle's, [`affine_product`] and [`bf16_product`]).
#[derive(Clone, Copy, Debug)]
struct Plane {
    geometry: PlaneGeometry,
    resident: Option<Resident>,
}

/// **The resident layout a release's matrix is stored in**: an MLX release's affine steps, or a `BF16` release's
/// interleaved steps (code 71, `tenta_execution_artifact::relay_bf16_step`'s order, rows in groups of 32).
#[derive(Clone, Copy, Debug)]
enum Resident {
    Affine(AffineResident),
    Bf16,
}

impl Plane {
    const fn rows(&self) -> usize {
        self.geometry.rows
    }

    const fn columns(&self) -> usize {
        self.geometry.columns
    }

    fn range(&self) -> io::Result<Range<usize>> {
        let start = usize::try_from(self.geometry.offset)
            .map_err(|_| invalid("a Gemma 4 plane lies past this host's addresses"))?;
        let length = usize::try_from(self.geometry.length)
            .map_err(|_| invalid("a Gemma 4 plane lies past this host's addresses"))?;
        Ok(start..start + length)
    }

    fn bytes<'a>(&self, weights: &'a [u8]) -> io::Result<&'a [u8]> {
        weights
            .get(self.range()?)
            .ok_or_else(|| invalid("a Gemma 4 plane lies outside the weights arena"))
    }

    /// **Row `row` of a table as `f32`, each value times `scale`** (the word table's gather): a `Q6_K` row by
    /// [`gathered_row`], an affine row as the resident layout reads it (`fma(s, q, b)`), a `BF16` row widened exactly,
    /// then scaled.
    fn gathered(&self, weights: &[u8], row: usize, scale: f32, out: &mut [f32]) -> io::Result<()> {
        match self.resident {
            None => {
                gathered_row(self.row(weights, row)?, scale, out);
                return Ok(());
            }
            Some(Resident::Affine(layout)) => {
                decode_affine_row(layout, self.bytes(weights)?, row, self.columns(), out)?;
            }
            Some(Resident::Bf16) => {
                decode_bf16_row(self.bytes(weights)?, row, self.columns(), out)?;
            }
        }
        for value in out.iter_mut() {
            *value *= scale;
        }
        Ok(())
    }

    /// The bytes of one row (a table row read by gather).
    fn row<'a>(&self, weights: &'a [u8], row: usize) -> io::Result<&'a [u8]> {
        let row_bytes = self.geometry.length as usize / self.rows().max(1);
        let start = self.range()?.start + row * row_bytes;
        weights
            .get(start..start + row_bytes)
            .ok_or_else(|| invalid("a Gemma 4 table row lies outside the weights arena"))
    }

    /// The activation blocks the integer product pairs with this plane.
    fn format(&self) -> IntFormat {
        if self.geometry.encoding == Q4_0_SOURCE {
            IntFormat::Q8
        } else {
            IntFormat::Q6
        }
    }
}

/// One layer of the program.
#[derive(Debug)]
struct Layer {
    sliding: bool,
    /// The key/value layer it reads: itself where it owns them.
    producer: usize,
    /// Where its producer's keys and values lie in the pool's rows (`tenta_pool_runtime::KvRows`): a shared layer reads
    /// its producer's place and owns none.
    place: RowPlace,
    /// The head width of its attention.
    head: usize,
    /// Its key/value heads.
    kv_heads: usize,
    query: Plane,
    /// An owning layer's key plane, its value plane (none where its values are read from its keys: the key projection
    /// before the key's norm and rotary) and its key norm.
    key_value: Option<(Plane, Option<Plane>, Vec<f32>)>,
    output: Plane,
    gate: Plane,
    up: Plane,
    down: Plane,
    /// The per-layer input's gate, projection and norm, where the model has a per-layer input.
    per_layer_input: Option<(Plane, Plane, Vec<f32>)>,
    attention_norm: Vec<f32>,
    query_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    feed_forward_norm: Vec<f32>,
    post_feed_forward_norm: Vec<f32>,
    output_scale: f32,
}

/// **What a Gemma 4 program holds beyond the dense decoder's figures.**
#[derive(Debug)]
pub(crate) struct Gemma4Body {
    layers: Vec<Layer>,
    /// The layers that own keys and values: the first ones, packed into the key/value pool's rows.
    owning: usize,
    query_heads: usize,
    window: usize,
    per_layer: usize,
    /// The `Q6_K` word table, also the tied head.
    embedding: Plane,
    /// The `Q6_K` per-layer token table (one row a token of every layer's per-layer input), the `F16` per-layer input
    /// projection and its norm, where the model has a per-layer input (E2B and E4B; the 12B and 31B have none).
    per_layer_tables: Option<(Plane, Plane, Vec<f32>)>,
    output_norm: Vec<f32>,
    embedding_scale: f32,
    epsilon: f32,
    sliding_frequencies: Vec<f64>,
    full_frequencies: Vec<f64>,
    /// A head's worth of ones: the value norm, which has no weight.
    ones: Vec<f32>,
    copied: u64,
    /// The layer the prefill skip starts at (`tenta_schedule::shared_kv::skip_from`): the first past the last owning one.
    skip_from: Option<usize>,
    /// **Whether a wave carries only the rows read through the shared layers** (decision 7). Always on; a test turns it
    /// off to hold the rows read to the bits of a wave that carries every row.
    pub(crate) skip: bool,
}

/// Reads an image's sources by name, each held to its span, encoding and dimensions.
struct Sources<'a> {
    metadata: &'a ResidentMetadata,
    constants: &'a [u8],
    copied: u64,
}

impl Sources<'_> {
    fn source(&self, name: &str) -> io::Result<&tenta_execution_artifact::ResidentMetadataSource> {
        self.metadata
            .sources
            .iter()
            .find(|source| source.name == name)
            .ok_or_else(|| invalid(format!("the Gemma 4 image has no `{name}`")))
    }

    /// The matrix `name`: `rows` outputs of `columns` inputs in `encoding`, row-major in the weights span.
    fn matrix(&self, name: &str, encoding: u32, rows: usize, columns: usize) -> io::Result<Plane> {
        let source = self.source(name)?;
        // an MLX release's matrix, in the encoding the file stores it (ADR-0070): the affine resident layout
        if source.destination_encoding == MLX_AFFINE_RESIDENT {
            let layout = tenta_schedule::dense::affine_of(
                source,
                tenta_execution_artifact::AffineScaleEncoding::F32,
            )?;
            let length = layout
                .tensor_bytes(rows, columns)
                .map_err(|error| invalid(format!("`{name}`: {error}")))?;
            if source.destination_span != 0
                || source.destination_rows as usize != rows
                || source.destination_columns as usize != columns
                || source.destination_length != length as u64
            {
                return Err(invalid(format!(
                    "`{name}` is not {rows} rows of {columns} columns in the affine resident layout"
                )));
            }
            return Ok(Plane {
                geometry: PlaneGeometry {
                    encoding: MLX_AFFINE_RESIDENT,
                    rows,
                    padding: 0,
                    columns,
                    block_bytes: layout.step_bytes(),
                    length: source.destination_length,
                    offset: source.destination_offset,
                },
                resident: Some(Resident::Affine(layout)),
            });
        }
        // a `BF16` release's matrix as released (Google's Gemma 4 12B): the interleaved `BF16` steps the producer wrote
        if source.destination_encoding == BF16_RESIDENT {
            let step = tenta_execution_artifact::BF16_STEP_BYTES;
            let length = rows * (columns / 256) * step;
            if source.destination_span != 0
                || source.destination_rows as usize != rows
                || source.destination_columns as usize != columns
                || source.destination_row_padding != 0
                || !rows.is_multiple_of(tenta_execution_artifact::INTERLEAVE_ROWS)
                || !columns.is_multiple_of(256)
                || source.destination_length != length as u64
            {
                return Err(invalid(format!(
                    "`{name}` is not {rows} rows of {columns} columns in the BF16 resident layout"
                )));
            }
            return Ok(Plane {
                geometry: PlaneGeometry {
                    encoding: BF16_RESIDENT,
                    rows,
                    padding: 0,
                    columns,
                    block_bytes: step,
                    length: source.destination_length,
                    offset: source.destination_offset,
                },
                resident: Some(Resident::Bf16),
            });
        }
        let step_bytes = match encoding {
            Q4_0_SOURCE => crate::encoder_int::Q4_0_STEP_BYTES,
            GEMMA4_Q6_K => Q6_K_STEP_BYTES,
            GEMMA4_F16 => 2,
            _ => {
                return Err(invalid(
                    "a Gemma 4 matrix encoding this engine does not read",
                ));
            }
        };
        let length = if encoding == GEMMA4_F16 {
            rows * columns * 2
        } else {
            rows * (columns / 256) * step_bytes
        };
        // span 0: the image's weights
        if source.destination_span != 0
            || source.destination_encoding != encoding
            || source.destination_rows as usize != rows
            || source.destination_columns as usize != columns
            || source.destination_row_padding != 0
            || (encoding != GEMMA4_F16 && !columns.is_multiple_of(256))
            || source.destination_length != length as u64
        {
            return Err(invalid(format!(
                "`{name}` is not {rows} rows of {columns} columns in encoding {encoding}, row-major in whole steps"
            )));
        }
        Ok(Plane {
            geometry: PlaneGeometry {
                encoding,
                rows,
                padding: 0,
                columns,
                block_bytes: step_bytes,
                length: source.destination_length,
                offset: source.destination_offset,
            },
            resident: None,
        })
    }

    /// The `F32` vector `name` of `count` values, copied out of the constants span; a release's `BF16` vector widened
    /// exactly.
    fn vector(&mut self, name: &str, count: usize) -> io::Result<Vec<f32>> {
        let source = self.source(name)?;
        let start = usize::try_from(source.destination_offset)
            .map_err(|_| invalid(format!("`{name}` lies past this host's addresses")))?;
        let width = match source.destination_encoding {
            GEMMA4_F32 => 4,
            GEMMA4_BF16 => 2,
            _ => 0,
        };
        // span 1: the image's constants
        if source.destination_span != 1
            || width == 0
            || source.destination_length != (count * width) as u64
        {
            return Err(invalid(format!(
                "`{name}` is not {count} F32 or BF16 values in the constants span"
            )));
        }
        let bytes = self
            .constants
            .get(start..start + count * width)
            .ok_or_else(|| invalid(format!("`{name}` lies past the constants span")))?;
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error.to_string()))?;
        if width == 4 {
            out.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word)),
            );
        } else {
            out.extend(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|half| f32::from_bits(u32::from(u16::from_le_bytes(*half)) << 16)),
            );
        }
        self.copied += (count * width) as u64;
        Ok(out)
    }
}

/// **`value` rounded once to half, as `f32`**: `fp16_to_f32(f32_to_fp16(value))` (`tenta_quant`'s, the definition) bit
/// for bit. Where the half is normal and below its largest binade the ten kept bits are rounded to nearest even by one
/// integer add, whose carry moves the exponent by itself; elsewhere (zero, a subnormal, the top binade, an infinity or a
/// NaN) the definition answers (`gemma4_engine_tests::rounding_to_half_is_the_definitions`).
#[inline]
pub(crate) fn rounded_to_half(value: f32) -> f32 {
    let bits = value.to_bits();
    let exponent = (bits >> 23) & 0xff;
    // half exponents -14 ..= 14: a normal half whose rounding cannot pass 65504
    if (113..=141).contains(&exponent) {
        let rounded = bits.wrapping_add(0x0fff + ((bits >> 13) & 1)) & !0x1fff;
        return f32::from_bits(rounded);
    }
    tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(value))
}

/// **Row `row` of an affine resident plane as `f32`**, `fma(s, q, b)` a value: the values of
/// `tenta_execution_artifact::read_affine_resident_row` (the definition), read a step at a time with the step's header
/// loaded once and each code read from its two bytes, so the oracle's walk of a 31B release takes hours less
/// (`gemma4_engine_tests::the_affine_row_decoder_answers_the_definitions_values`).
pub(crate) fn decode_affine_row(
    layout: AffineResident,
    plane: &[u8],
    row: usize,
    columns: usize,
    out: &mut [f32],
) -> io::Result<()> {
    use tenta_execution_artifact::{AFFINE_CHUNK_COLUMNS, AFFINE_STEP_COLUMNS};
    let steps = layout
        .steps(columns)
        .map_err(|error| invalid(format!("an affine row: {error}")))?;
    if out.len() != columns {
        return Err(invalid("an affine row's values are not its columns"));
    }
    let bits = layout.bits() as usize;
    let mask = (1_u32 << bits) - 1;
    let group = layout.group();
    let (header, step_bytes) = (layout.header_bytes(), layout.step_bytes());
    let mut scales = [0.0_f32; AFFINE_STEP_COLUMNS];
    let mut biases = [0.0_f32; AFFINE_STEP_COLUMNS];
    for (step, values) in out
        .as_chunks_mut::<AFFINE_STEP_COLUMNS>()
        .0
        .iter_mut()
        .enumerate()
    {
        let start = layout
            .step_offset(row, step, steps)
            .map_err(|error| invalid(format!("an affine row: {error}")))?;
        let source = plane
            .get(start..start + step_bytes)
            .ok_or_else(|| invalid("an affine row lies outside its plane"))?;
        let groups = AFFINE_STEP_COLUMNS / group;
        for index in 0..groups {
            let at = 8 * index;
            scales[index] =
                f32::from_le_bytes([source[at], source[at + 1], source[at + 2], source[at + 3]]);
            biases[index] = f32::from_le_bytes([
                source[at + 4],
                source[at + 5],
                source[at + 6],
                source[at + 7],
            ]);
        }
        let codes = &source[header..];
        // 4 and 8 bits, the releases' widths: a chunk's eight codes are one word (two for 8 bits), read whole
        if bits == 4 || bits == 8 {
            for (chunk, out) in values
                .as_chunks_mut::<AFFINE_CHUNK_COLUMNS>()
                .0
                .iter_mut()
                .enumerate()
            {
                let at = layout.chunk_offset(chunk);
                let index = chunk * AFFINE_CHUNK_COLUMNS / group;
                let (scale, bias) = (scales[index], biases[index]);
                if bits == 4 {
                    let word = u32::from_le_bytes([
                        codes[at],
                        codes[at + 1],
                        codes[at + 2],
                        codes[at + 3],
                    ]);
                    for (lane, value) in out.iter_mut().enumerate() {
                        *value = scale.mul_add(((word >> (4 * lane)) & 15) as f32, bias);
                    }
                } else {
                    for (lane, value) in out.iter_mut().enumerate() {
                        *value = scale.mul_add(f32::from(codes[at + lane]), bias);
                    }
                }
            }
            continue;
        }
        for (column, value) in values.iter_mut().enumerate() {
            let bit = (column % AFFINE_CHUNK_COLUMNS) * bits;
            let at = layout.chunk_offset(column / AFFINE_CHUNK_COLUMNS) + bit / 8;
            let window =
                u32::from(codes[at]) | u32::from(codes.get(at + 1).copied().unwrap_or(0)) << 8;
            let code = (window >> (bit % 8)) & mask;
            let index = column / group;
            *value = scales[index].mul_add(code as f32, biases[index]);
        }
    }
    Ok(())
}

/// **Row `row` of a `BF16` resident plane as `f32`**, every value widened exactly: the steps of
/// `tenta_execution_artifact::relay_bf16_step` (rows in groups of 32, a group's steps together, a step's 256 values at
/// `bf16_resident_offset`).
pub(crate) fn decode_bf16_row(
    plane: &[u8],
    row: usize,
    columns: usize,
    out: &mut [f32],
) -> io::Result<()> {
    use tenta_execution_artifact::{BF16_STEP_BYTES, INTERLEAVE_ROWS, bf16_resident_offset};
    if out.len() != columns || !columns.is_multiple_of(256) {
        return Err(invalid("a BF16 row's values are not its columns"));
    }
    let steps = columns / 256;
    let (group, within) = (row / INTERLEAVE_ROWS, row % INTERLEAVE_ROWS);
    for (step, values) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        let base =
            (group * steps * INTERLEAVE_ROWS + step * INTERLEAVE_ROWS + within) * BF16_STEP_BYTES;
        let source = plane
            .get(base..base + BF16_STEP_BYTES)
            .ok_or_else(|| invalid("a BF16 row lies outside its plane"))?;
        for (element, value) in values.iter_mut().enumerate() {
            let at = bf16_resident_offset(element);
            *value =
                f32::from_bits(u32::from(u16::from_le_bytes([source[at], source[at + 1]])) << 16);
        }
    }
    Ok(())
}

/// **The exact product of a `BF16` resident plane** (the oracle's, a `BF16` release's): [`affine_product`]'s definition
/// over each row widened exactly ([`decode_bf16_row`]). The declared half operands change no weight here: the device
/// narrows a weight times `2^8` to half, exact for every value of the release (`GEMMA4_BF16_WIDEN`).
pub(crate) fn bf16_product(
    plane: &[u8],
    rows: usize,
    columns: usize,
    input: &[f32],
    tokens: usize,
) -> io::Result<Vec<f32>> {
    exact_rows_product(
        |row, out| decode_bf16_row(plane, row, columns, out),
        rows,
        columns,
        input,
        tokens,
    )
}

/// **The exact product of an MLX affine plane** (the oracle's, S5 of the release door): each row read as the resident
/// layout reads it (`fma(s, q, b)` a value, `read_affine_resident_row`), multiplied against each token's activations in
/// the definition of `dense_kernels`' exact product ([`exact_rows_product`]). `half_weights` rounds each weight once to
/// half first (the declared half operands).
pub(crate) fn affine_product(
    half_weights: bool,
    layout: AffineResident,
    plane: &[u8],
    rows: usize,
    columns: usize,
    input: &[f32],
    tokens: usize,
) -> io::Result<Vec<f32>> {
    exact_rows_product(
        |row, out| {
            decode_affine_row(layout, plane, row, columns, out)?;
            if half_weights {
                for weight in out.iter_mut() {
                    *weight = rounded_to_half(*weight);
                }
            }
            Ok(())
        },
        rows,
        columns,
        input,
        tokens,
    )
}

/// **The exact product of a plane whose rows `decode` writes as `f32`**: each row against each token's activations in
/// the definition of `dense_kernels`' exact product: sixteen lanes, column `k` into lane `k mod 16` in increasing order,
/// `acc + w · x` a separate multiply and add each rounded once, the lanes summed in the fixed tree
/// (`dense_kernels::reduce`). Rows are shared out over the host's threads; a row's bits are its own. Token-major,
/// `out[t · rows + o]`.
fn exact_rows_product(
    decode: impl Fn(usize, &mut [f32]) -> io::Result<()> + Sync,
    rows: usize,
    columns: usize,
    input: &[f32],
    tokens: usize,
) -> io::Result<Vec<f32>> {
    use crate::dense_kernels::{LANES, reduce};
    let decode = &decode;
    if input.len() != tokens * columns || !columns.is_multiple_of(LANES) {
        return Err(invalid(
            "an affine product's activations are not its tokens' rows",
        ));
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(rows.max(1));
    let band = rows.div_ceil(threads);
    let mut bands: Vec<io::Result<Vec<f32>>> = Vec::new();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|index| {
                scope.spawn(move || -> io::Result<Vec<f32>> {
                    let first = index * band;
                    let last = (first + band).min(rows);
                    let mut out = vec![0.0_f32; (last.saturating_sub(first)) * tokens];
                    // a tile of `ROWS` decoded rows against `TOKENS` tokens: each (row, token) keeps its own sixteen
                    // lanes, fed column by column in increasing order, so the tile changes no bit; it reads each
                    // token's activations once a tile of rows instead of once a row
                    const ROWS: usize = 4;
                    const TOKENS: usize = 8;
                    let mut weights = vec![0.0_f32; ROWS * columns];
                    let mut row = first;
                    while row < last {
                        let held = ROWS.min(last - row);
                        for (offset, decoded) in
                            weights.chunks_exact_mut(columns).take(held).enumerate()
                        {
                            decode(row + offset, decoded)?;
                        }
                        let mut token = 0;
                        while token < tokens {
                            let taken = TOKENS.min(tokens - token);
                            let mut acc = [[[0.0_f32; LANES]; TOKENS]; ROWS];
                            for chunk in 0..columns / LANES {
                                let at = chunk * LANES;
                                for (r, sums) in acc.iter_mut().enumerate().take(held) {
                                    let w = &weights[r * columns + at..r * columns + at + LANES];
                                    for (t, lanes) in sums.iter_mut().enumerate().take(taken) {
                                        let x = &input[(token + t) * columns + at
                                            ..(token + t) * columns + at + LANES];
                                        for lane in 0..LANES {
                                            let product = w[lane] * x[lane];
                                            lanes[lane] += product;
                                        }
                                    }
                                }
                            }
                            for (r, sums) in acc.iter().enumerate().take(held) {
                                for (t, lanes) in sums.iter().enumerate().take(taken) {
                                    out[(row + r - first) * tokens + token + t] = reduce(lanes);
                                }
                            }
                            token += taken;
                        }
                        row += held;
                    }
                    Ok(out)
                })
            })
            .collect();
        bands = handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(invalid("an affine product's thread panicked")))
            })
            .collect();
    });
    let mut out = vec![0.0_f32; tokens * rows];
    for (index, band_rows) in bands.into_iter().enumerate() {
        let band_rows = band_rows?;
        let first = index * band;
        let count = band_rows.len() / tokens.max(1);
        for local in 0..count {
            for token in 0..tokens {
                out[token * rows + first + local] = band_rows[local * tokens + token];
            }
        }
    }
    Ok(out)
}

/// `0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))`, the tanh GELU of the release (`gelu_pytorch_tanh`), in `f64` with
/// `tenta-tanh` v1 and rounded once.
pub(crate) fn gelu_tanh(value: f32) -> f32 {
    const ROOT_TWO_OVER_PI: f64 = 0.797_884_560_802_865_4;
    let x = f64::from(value);
    (0.5 * x * (1.0 + tenta_numerics::tenta_tanh(ROOT_TWO_OVER_PI * (x + 0.044_715 * x * x * x))))
        as f32
}

/// **What the per-layer input reads**: the `F16` projection (`layers · per_layer` rows of `hidden`), the `Q6_K` token
/// table's row of a token, the projection's norm and the model's figures.
pub(crate) struct PerLayerInput<'a> {
    pub(crate) projection: &'a [u8],
    pub(crate) table: &'a dyn Fn(u32) -> io::Result<&'a [u8]>,
    pub(crate) norm: &'a [f32],
    pub(crate) epsilon: f32,
    pub(crate) hidden: usize,
    pub(crate) per_layer: usize,
    pub(crate) layers: usize,
}

/// **The per-layer inputs of `tokens`' rows** of `state` (rows of `hidden`): every layer's `per_layer` values a row,
/// `P = (rms(W·h·hidden^−½)·w + T[tok]·√per_layer)·2^−½` (the amendment's context; the constants
/// [`PerLayerScales`]), the table's rows dequantised and scaled as [`gathered_row`] does.
pub(crate) fn per_layer_inputs(
    isa: Isa,
    input: PerLayerInput<'_>,
    state: &[f32],
    tokens: &[u32],
) -> io::Result<Vec<f32>> {
    let count = tokens.len();
    let per_layer = input.per_layer;
    let width = input.layers * per_layer;
    let cells = shared(count * width);
    product(
        isa,
        Quant::F16,
        input.projection,
        width,
        input.hidden,
        state,
        count,
        &cells,
    );
    let mut projected = vec![0.0_f32; count * width];
    read_out(&cells, &mut projected);
    let PerLayerScales {
        projection: scale,
        table: token_scale,
        sum: half,
    } = PerLayerScales::of(input.hidden, per_layer);
    let mut tables = vec![0.0_f32; count * width];
    for (row, token) in tokens.iter().enumerate() {
        gathered_row(
            (input.table)(*token)?,
            token_scale,
            &mut tables[row * width..(row + 1) * width],
        );
    }
    let mut out = vec![0.0_f32; count * width];
    each_row(&mut out, width, &|row, to| {
        let mut scaled = vec![0.0_f32; per_layer];
        let mut normed = vec![0.0_f32; per_layer];
        for layer in 0..input.layers {
            let at = row * width + layer * per_layer;
            for (to, from) in scaled.iter_mut().zip(&projected[at..at + per_layer]) {
                *to = scaled_sum(*from, None, scale);
            }
            rms_norm(&scaled, input.norm, input.epsilon, &mut normed);
            for ((to, normed), table) in to[layer * per_layer..(layer + 1) * per_layer]
                .iter_mut()
                .zip(&normed)
                .zip(&tables[at..at + per_layer])
            {
                *to = scaled_sum(*normed, Some(*table), half);
            }
        }
    });
    Ok(out)
}

/// **The per-layer input's scaled sum**: `(x + y) · s`, or `x · s` with no `y`, each operation rounded once.
pub(crate) fn scaled_sum(x: f32, y: Option<f32>, scale: f32) -> f32 {
    match y {
        Some(y) => (x + y) * scale,
        None => x * scale,
    }
}

/// **A `Q6_K` table's row as `f32`, each value times `scale`**: the word table's row times the embedding scale, the
/// per-layer table's times `√per_layer`.
pub(crate) fn gathered_row(row: &[u8], scale: f32, out: &mut [f32]) {
    dequantize_row(Quant::Q6K, row, out);
    for value in out.iter_mut() {
        *value *= scale;
    }
}

/// The rotary of every head of `row` (heads of `angles.len()` elements: the cosines then the sines of its pairs), pair
/// `i` the elements `i` and `i + half`.
pub(crate) fn rotate_halves(row: &mut [f32], angles: &[f32]) {
    let half = angles.len() / 2;
    let (cosines, sines) = angles.split_at(half);
    for head in row.chunks_exact_mut(2 * half) {
        let (low, high) = head.split_at_mut(half);
        for (((a, b), cosine), sine) in low.iter_mut().zip(high.iter_mut()).zip(cosines).zip(sines)
        {
            let (x, y) = (*a, *b);
            *a = x * cosine - y * sine;
            *b = y * cosine + x * sine;
        }
    }
}

/// `body(row, values)` on every row of `out` (rows of `width`), cut over the pool for a wave of many rows.
fn each_row(out: &mut [f32], width: usize, body: &(dyn Fn(usize, &mut [f32]) + Sync)) {
    over_rows(out, width, &|first, piece| {
        for (index, row) in piece.chunks_exact_mut(width).enumerate() {
            body(first + index, row);
        }
    });
}

/// **The runs of a seat's layer seen from position `low` on**, renumbered from zero (a sliding row's window): a run
/// that ends before `low` is left out, one that starts before it is cut at it (`row` elements a position).
fn visible<'a>(runs: &[KvRun<'a>], low: usize, row: usize) -> Vec<KvRun<'a>> {
    runs.iter()
        .filter_map(|run| {
            let end = run.first + run.cells.len() / row.max(1);
            (end > low).then(|| {
                let from = run.first.max(low);
                KvRun {
                    first: from - low,
                    cells: &run.cells[(from - run.first) * row..],
                }
            })
        })
        .collect()
}

/// The rows of `from` (rows of `width`) at `keep`, in that order.
fn gather(from: &[f32], width: usize, keep: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(keep.len() * width);
    for &row in keep {
        out.extend_from_slice(&from[row * width..(row + 1) * width]);
    }
    out
}

impl DenseProgram {
    /// **The program of a Gemma 4 text image**: every source the engine reads found by name and held to the block's
    /// dimensions and the file's encodings; the matrices read in place from the weights arena, the vectors copied out of
    /// the constants. The dense figures the seat words and the pricing read are the pool's: its rows
    /// (`tenta_pool_runtime::KvRows`, the owning layers packed at their widths), each of the widest owning layer's
    /// width.
    pub(crate) fn gemma4(metadata: &ResidentMetadata, constants: &[u8]) -> io::Result<Self> {
        let block: &Gemma4Metadata = metadata
            .gemma4
            .as_ref()
            .ok_or_else(|| invalid("a Gemma 4 image carries the Gemma 4 text block"))?;
        block
            .admit()
            .map_err(|error| invalid(format!("the Gemma 4 block: {error}")))?;
        let size = |value: u32| value as usize;
        let (hidden, query_heads) = (size(block.hidden), size(block.query_heads));
        let (vocabulary, per_layer) = (size(block.vocabulary), size(block.per_layer_input));
        let all = block.layers.len();
        let owning = block.owning_layers() as usize;
        let widest = block
            .layers
            .iter()
            .map(|layer| size(layer.head_width))
            .max()
            .unwrap_or(0);
        if !hidden.is_multiple_of(256) || !per_layer.is_multiple_of(256) || widest == 0 {
            return Err(invalid(
                "the CPU Gemma 4 engine runs widths of whole 256-column steps",
            ));
        }
        // the pool's rows: the owning layers packed at their widths, the shared ones at their producers' places
        let rows = KvRows::of(&metadata.shape)
            .ok_or_else(|| invalid("the Gemma 4 shape states no key/value rows"))?;
        let mut sources = Sources {
            metadata,
            constants,
            copied: 0,
        };
        let mut layers = Vec::with_capacity(all);
        let mut full_head = None;
        let mut sliding_head = None;
        for (index, row) in block.layers.iter().enumerate() {
            let name = |suffix: &str| format!("blk.{index}.{suffix}");
            let head = size(row.head_width);
            let feed_forward = size(row.feed_forward);
            let sliding = row.attention != GEMMA4_FULL_ATTENTION;
            if sliding {
                sliding_head = Some(head);
            } else {
                full_head = Some(head);
            }
            let producer = size(row.producer);
            let owns = producer == index;
            let queries = query_heads * head;
            let kv_heads = size(row.kv_heads);
            let keys = kv_heads * head;
            let key_value = if owns {
                let value = if row.values == GEMMA4_VALUES_FROM_KEYS {
                    None
                } else {
                    Some(sources.matrix(&name("attn_v.weight"), Q4_0_SOURCE, keys, hidden)?)
                };
                Some((
                    sources.matrix(&name("attn_k.weight"), Q4_0_SOURCE, keys, hidden)?,
                    value,
                    sources.vector(&name("attn_k_norm.weight"), head)?,
                ))
            } else {
                None
            };
            let per_layer_input = if per_layer > 0 {
                Some((
                    sources.matrix(&name("inp_gate.weight"), Q4_0_SOURCE, per_layer, hidden)?,
                    sources.matrix(&name("proj.weight"), Q4_0_SOURCE, hidden, per_layer)?,
                    sources.vector(&name("post_norm.weight"), hidden)?,
                ))
            } else {
                None
            };
            let output_scale = sources.vector(&name("layer_output_scale.weight"), 1)?;
            let place = rows
                .place(index)
                .filter(|place| place.width == keys)
                .ok_or_else(|| {
                    invalid("a Gemma 4 layer has no place of its width in the pool's rows")
                })?;
            layers.push(Layer {
                sliding,
                producer,
                place,
                head,
                kv_heads,
                query: sources.matrix(&name("attn_q.weight"), Q4_0_SOURCE, queries, hidden)?,
                key_value,
                output: sources.matrix(
                    &name("attn_output.weight"),
                    Q4_0_SOURCE,
                    hidden,
                    queries,
                )?,
                gate: sources.matrix(
                    &name("ffn_gate.weight"),
                    Q4_0_SOURCE,
                    feed_forward,
                    hidden,
                )?,
                up: sources.matrix(&name("ffn_up.weight"), Q4_0_SOURCE, feed_forward, hidden)?,
                down: sources.matrix(
                    &name("ffn_down.weight"),
                    Q4_0_SOURCE,
                    hidden,
                    feed_forward,
                )?,
                per_layer_input,
                attention_norm: sources.vector(&name("attn_norm.weight"), hidden)?,
                query_norm: sources.vector(&name("attn_q_norm.weight"), head)?,
                post_attention_norm: sources.vector(&name("post_attention_norm.weight"), hidden)?,
                feed_forward_norm: sources.vector(&name("ffn_norm.weight"), hidden)?,
                post_feed_forward_norm: sources.vector(&name("post_ffw_norm.weight"), hidden)?,
                output_scale: output_scale[0],
            });
        }
        if layers.iter().enumerate().any(|(index, layer)| {
            if index < owning {
                layer.producer != index
            } else {
                layer.producer >= owning
            }
        }) || layers
            .iter()
            .any(|layer| !(query_heads * layer.head).is_multiple_of(256))
        {
            return Err(invalid(
                "a Gemma 4 layer's producer or head width is not one this engine reads",
            ));
        }
        let embedding = sources.matrix("token_embd.weight", GEMMA4_Q6_K, vocabulary, hidden)?;
        let per_layer_tables = if per_layer > 0 {
            Some((
                sources.matrix(
                    tenta_execution_artifact::GEMMA4_TABLE_SOURCE,
                    GEMMA4_Q6_K,
                    vocabulary,
                    all * per_layer,
                )?,
                sources.matrix(
                    "per_layer_model_proj.weight",
                    GEMMA4_F16,
                    all * per_layer,
                    hidden,
                )?,
                sources.vector("per_layer_proj_norm.weight", per_layer)?,
            ))
        } else {
            None
        };
        // the per-layer table is gathered as `Q6_K` rows and its projection is an `F16` product: an MLX release that
        // stores either as affine codes is refused by name, never read in another encoding
        if let Some((table, projection, _)) = &per_layer_tables {
            for (plane, name) in [
                (table, tenta_execution_artifact::GEMMA4_TABLE_SOURCE),
                (projection, "per_layer_model_proj.weight"),
            ] {
                if plane.resident.is_some() {
                    return Err(invalid(format!(
                        "`{name}` is stored in a resident layout (MLX affine or BF16), which the CPU's Gemma 4 program does not read there"
                    )));
                }
            }
        }
        let output_norm = sources.vector("output_norm.weight", hidden)?;
        let sliding_frequencies = sliding_head.map_or_else(Vec::new, |head| {
            half_frequencies(head, f32::from_bits(block.sliding_rope_base_bits))
        });
        let full_frequencies = match full_head {
            Some(head) => {
                let factors = sources.vector("rope_freqs.weight", head / 2)?;
                divided_frequencies(head, f32::from_bits(block.full_rope_base_bits), &factors)
            }
            None => Vec::new(),
        };
        let epsilon = f32::from_bits(block.epsilon_bits);
        let body = Gemma4Body {
            layers,
            owning,
            query_heads,
            window: size(block.sliding_window),
            per_layer,
            embedding,
            per_layer_tables,
            output_norm: output_norm.clone(),
            embedding_scale: f32::from_bits(block.embedding_scale_bits),
            epsilon,
            sliding_frequencies,
            full_frequencies,
            ones: vec![1.0; widest],
            copied: sources.copied,
            skip_from: skip_from(&metadata.shape),
            skip: true,
        };
        let embedding_offset = usize::try_from(embedding.geometry.offset)
            .map_err(|_| invalid("the word table lies past this host's addresses"))?;
        Ok(Self {
            layers: Vec::new(),
            kv_layers: rows.rows(),
            head: PlaneRef {
                quant: Quant::Q6K,
                offset: embedding_offset,
                rows: vocabulary,
                columns: hidden,
                geometry: embedding.geometry,
            },
            output_norm,
            embedding_offset,
            embedding_row_bytes: (hidden / 256) * Q6_K_STEP_BYTES,
            vocabulary,
            hidden,
            feed_forward: block
                .layers
                .iter()
                .map(|layer| size(layer.feed_forward))
                .max()
                .unwrap_or(0),
            query_heads,
            kv_heads: size(block.widest_kv_heads()),
            head_dim: widest,
            kv_elements: rows.row_elements(),
            epsilon,
            frequencies: Vec::new(),
            isa: Isa::detect(),
            // the dense decoder's one product: the integer one unless the seal's plan asks the exact one
            compute: Compute::Int,
            parts: std::sync::Mutex::new(Vec::new()),
            suppressed: Vec::new(),
            parts_from: crate::hybrid_engine::IN_PLACE_PARTS_KEY_BYTES,
            gemma4: Some(Box::new(body)),
            #[cfg(feature = "drift-control")]
            halved: None,
        })
    }
}

impl Gemma4Body {
    /// Every matrix lies inside a weights arena of `weights_len` bytes.
    pub(crate) fn admit_arena(&self, weights_len: usize) -> io::Result<()> {
        let mut planes = vec![self.embedding];
        if let Some((table, projection, _)) = &self.per_layer_tables {
            planes.extend([*table, *projection]);
        }
        for layer in &self.layers {
            planes.extend([layer.query, layer.output, layer.gate, layer.up, layer.down]);
            if let Some((gate, projection, _)) = &layer.per_layer_input {
                planes.extend([*gate, *projection]);
            }
            if let Some((key, value, _)) = &layer.key_value {
                planes.push(*key);
                planes.extend(value.iter().copied());
            }
        }
        for plane in planes {
            if plane.range()?.end > weights_len {
                return Err(invalid("a Gemma 4 plane lies outside the weights arena"));
            }
        }
        Ok(())
    }

    /// The bytes the program copied out of the constants span.
    pub(crate) const fn copied_bytes(&self) -> u64 {
        self.copied
    }

    /// **Several products of one input**, the answers token-major into `outs`, by the program's one product: the
    /// integer one as one pool step, the input quantised once for each activation class the planes read (`Q8` blocks of
    /// 32 for `Q4_0`, of 256 for `Q6_K`); or, under `Compute::Exact` (`--prompt-precision exact`, the oracle's), the
    /// exact `f32` product of `dense_kernels` over each plane's dequantised rows, its sixteen lanes and fixed tree.
    fn products(
        program: &DenseProgram,
        weights: &[u8],
        planes: &[&Plane],
        input: &[f32],
        count: usize,
        outs: &mut [&mut Vec<f32>],
    ) -> io::Result<()> {
        if program.compute == Compute::Exact {
            #[cfg(feature = "drift-control")]
            let halved: Vec<f32>;
            #[cfg(feature = "drift-control")]
            let input = if crate::gemma4_oracle::declared_half_operands() {
                halved = input
                    .iter()
                    .map(|value| tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(*value)))
                    .collect();
                halved.as_slice()
            } else {
                input
            };
            for (plane, out) in planes.iter().zip(outs.iter_mut()) {
                if let Some(Resident::Bf16) = plane.resident {
                    **out = bf16_product(
                        plane.bytes(weights)?,
                        plane.rows(),
                        plane.columns(),
                        input,
                        count,
                    )?;
                    continue;
                }
                if let Some(Resident::Affine(layout)) = plane.resident {
                    // the declared half operands (the oracle's drift draws): the weight read as the device stages it,
                    // `half(fma(s, q, b))`, as the activations are once in half
                    #[cfg(feature = "drift-control")]
                    let half_weights = crate::gemma4_oracle::declared_half_operands();
                    #[cfg(not(feature = "drift-control"))]
                    let half_weights = false;
                    **out = affine_product(
                        half_weights,
                        layout,
                        plane.bytes(weights)?,
                        plane.rows(),
                        plane.columns(),
                        input,
                        count,
                    )?;
                    continue;
                }
                let quant = match plane.geometry.encoding {
                    Q4_0_SOURCE => Quant::Q40,
                    GEMMA4_Q6_K => Quant::Q6K,
                    GEMMA4_F16 => Quant::F16,
                    _ => {
                        return Err(invalid(
                            "a Gemma 4 plane in an encoding the exact product does not read",
                        ));
                    }
                };
                let cells = count * plane.rows();
                let scratch: Vec<std::sync::atomic::AtomicU32> = (0..cells)
                    .map(|_| std::sync::atomic::AtomicU32::new(0))
                    .collect();
                product(
                    program.isa,
                    quant,
                    plane.bytes(weights)?,
                    plane.rows(),
                    plane.columns(),
                    input,
                    count,
                    &scratch,
                );
                out.clear();
                out.resize(cells, 0.0);
                read_out(&scratch, out);
            }
            return Ok(());
        }
        if planes.iter().any(|plane| plane.resident.is_some()) {
            return Err(invalid(
                "the CPU's integer Gemma 4 product reads no MLX affine or BF16 plane (the exact product, the oracle's, does)",
            ));
        }
        let columns = planes.first().map_or(0, |plane| plane.columns());
        let mut quantised: Vec<(IntFormat, Activations)> = Vec::with_capacity(2);
        for plane in planes {
            let format = plane.format();
            if !quantised.iter().any(|(held, _)| *held == format) {
                quantised.push((
                    format,
                    Activations::quantise(input, count, columns, format)?,
                ));
            }
        }
        for (plane, out) in planes.iter().zip(outs.iter_mut()) {
            out.clear();
            out.resize(count * plane.rows(), 0.0);
        }
        let mut jobs = Vec::with_capacity(planes.len());
        for (plane, out) in planes.iter().zip(outs.iter_mut()) {
            let activations = quantised
                .iter()
                .find(|(held, _)| *held == plane.format())
                .map(|(_, activations)| activations)
                .ok_or_else(|| invalid("a plane's activations were not quantised"))?;
            jobs.push(Job::over(
                &plane.geometry,
                weights,
                0,
                plane.rows(),
                activations,
                out.as_mut_slice(),
                None,
            )?);
        }
        product_group(&jobs)
    }

    /// `rms(row) · weight` of every row of `state` (rows of `weight.len()`) into a new buffer.
    fn normed(&self, state: &[f32], weight: &[f32]) -> Vec<f32> {
        let width = weight.len();
        let mut out = vec![0.0_f32; state.len()];
        each_row(&mut out, width, &|row, to| {
            rms_norm(
                &state[row * width..(row + 1) * width],
                weight,
                self.epsilon,
                to,
            );
        });
        #[cfg(feature = "drift-control")]
        if let Some(pattern) = crate::gemma4_oracle::NORM_LAST_BIT_FLIPPED.get() {
            crate::gemma4_oracle::flip_last_bits(&mut out, pattern);
        }
        out
    }

    /// `state += rms(update) · weight`, row by row.
    fn add_normed(&self, state: &mut [f32], update: &[f32], weight: &[f32]) {
        let width = weight.len();
        each_row(state, width, &|row, to| {
            let mut normed = vec![0.0_f32; width];
            rms_norm(
                &update[row * width..(row + 1) * width],
                weight,
                self.epsilon,
                &mut normed,
            );
            for (value, add) in to.iter_mut().zip(&normed) {
                *value += *add;
            }
        });
    }

    /// The per-layer inputs of the wave's rows ([`per_layer_inputs`]); none where the model has no per-layer input.
    fn per_layer_inputs(
        &self,
        program: &DenseProgram,
        weights: &[u8],
        state: &[f32],
        tokens: &[u32],
    ) -> io::Result<Vec<f32>> {
        let Some((table, projection, norm)) = &self.per_layer_tables else {
            return Ok(Vec::new());
        };
        per_layer_inputs(
            program.isa,
            PerLayerInput {
                projection: projection.bytes(weights)?,
                table: &|token| table.row(weights, token as usize),
                norm,
                epsilon: self.epsilon,
                hidden: program.hidden,
                per_layer: self.per_layer,
                layers: self.layers.len(),
            },
            state,
            tokens,
        )
    }

    /// **The attention of `rows`** (each its run's seat and its position) over the keys and values at `place` of the
    /// pool's rows: every head of
    /// `head` elements reads its key/value head, a sliding layer the last `window` positions of the row (its own
    /// included), every other the whole context; the scores through the sixteen lanes and the fixed tree, scale 1, the
    /// values summed in ascending position ([`Attend`], the dense decoder's). A sliding row's view starts at its first
    /// visible position, so its scores and sums are the kernel's over exactly those positions.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        program: &DenseProgram,
        query: &[f32],
        records: &[&KvRecord],
        rows: &[(usize, usize)],
        place: RowPlace,
        (head, kv_heads): (usize, usize),
        window: Option<usize>,
    ) -> io::Result<Vec<f32>> {
        let layer = place.row;
        let heads = self.query_heads;
        let width = heads * head;
        let row_elements = program.kv_elements;
        let reading = Reading::of(records.iter().copied())?;
        let blocks = records
            .iter()
            .map(|record| {
                Ok((
                    reading.runs(record, layer, Side::Keys)?,
                    reading.runs(record, layer, Side::Values)?,
                ))
            })
            .collect::<io::Result<Vec<_>>>()?;
        let out = shared(rows.len() * width);
        let group = heads / kv_heads;
        let longest = rows
            .iter()
            .map(|row| visible_positions(row.1, window))
            .max()
            .unwrap_or(1);
        // the declared precision (the oracle's drift draws, `gemma4_oracle::model_logits_drawn`): the query once in half before its scores,
        // the weights once in half before they weigh the values
        #[cfg(feature = "drift-control")]
        let declared = crate::gemma4_oracle::declared_attention_in_half();
        #[cfg(not(feature = "drift-control"))]
        let declared = false;
        let halved_query: Vec<f32>;
        let query = if declared {
            halved_query = query
                .iter()
                .map(|value| tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(*value)))
                .collect();
            halved_query.as_slice()
        } else {
            query
        };
        let mut lease = WorkerPool::global().lease_for_rows(
            rows.len()
                .saturating_mul(heads)
                .saturating_mul(longest)
                .saturating_mul(head)
                .saturating_mul(2),
            rows.len(),
        );
        lease.run(rows.len() * heads, &|task| {
            let (row, index) = (task / heads, task % heads);
            let (run, position) = rows[row];
            // decision 6, the sliding mask: the shared rule's first visible position
            let low = first_visible(position, window);
            let context = visible_positions(position, window);
            let (keys, values) = (
                visible(&blocks[run].0, low, row_elements),
                visible(&blocks[run].1, low, row_elements),
            );
            let mut scores = vec![0.0_f32; context];
            let mut result = vec![0.0_f32; head];
            let at = row * width + index * head;
            program.isa.dispatch(Attend {
                query: &query[at..at + head],
                gate: None,
                keys: KvView {
                    runs: &keys,
                    row: row_elements,
                },
                values: KvView {
                    runs: &values,
                    row: row_elements,
                },
                offset: place.offset + (index / group) * head,
                context,
                scale: 1.0,
                infinite_score_is_nan: true,
                weights_in_half: declared,
                scores: &mut scores,
                accumulator: &mut result,
            });
            for (element, value) in result.iter().enumerate() {
                out[at + element].store(value.to_bits(), Ordering::Relaxed);
            }
        });
        let mut plain = vec![0.0_f32; rows.len() * width];
        read_out(&out, &mut plain);
        Ok(plain)
    }

    /// **One wave of a Gemma 4 program**: the segments' rows (at most [`super::MAX_STEP_TOKENS`]) through every layer,
    /// the rows read through the shared layers alone (decision 7), and the logits of every run whose last token is in
    /// this wave and which asks for them.
    #[allow(clippy::too_many_lines)]
    pub(super) fn wave(
        &self,
        program: &DenseProgram,
        weights: &[u8],
        runs: &mut [DenseRun<'_>],
        wave: &[Segment],
    ) -> io::Result<()> {
        if runs.iter().any(|run| run.seat.kv.on_tier()) {
            return Err(invalid(
                "the CPU Gemma 4 oracle reads no key/value tier: a seat with blocks on the disk tier steps once they are filled back",
            ));
        }
        let hidden = program.hidden;
        let count: usize = wave.iter().map(|segment| segment.len).sum();
        // each row: its run, its absolute position, its token
        let mut rows = Vec::with_capacity(count);
        let mut tokens = Vec::with_capacity(count);
        for segment in wave {
            let run = &runs[segment.run];
            let first = run.first + segment.start;
            for offset in 0..segment.len {
                rows.push((segment.run, first + offset));
            }
            tokens.extend_from_slice(&run.tokens[segment.start..segment.start + segment.len]);
        }
        // the rows whose output is read (decision 7's shared rule): a segment's last row where it ends its run and the
        // run asks for its logits
        let read: Vec<(usize, RowsRead)> = wave
            .iter()
            .map(|segment| {
                let run = &runs[segment.run];
                let ends = segment.start + segment.len == run.tokens.len();
                let read = if ends && run.logits.is_some() {
                    RowsRead::Last
                } else {
                    RowsRead::None
                };
                (segment.len, read)
            })
            .collect();
        let deciding: Vec<(usize, usize)> = rows_read(&read)
            .into_iter()
            .map(|(segment, row)| (wave[segment].run, row))
            .collect();
        let mut state = vec![0.0_f32; count * hidden];
        for (row, token) in tokens.iter().enumerate() {
            self.embedding.gathered(
                weights,
                *token as usize,
                self.embedding_scale,
                &mut state[row * hidden..(row + 1) * hidden],
            )?;
        }
        let width = self.layers.len() * self.per_layer;
        let mut inputs = self.per_layer_inputs(program, weights, &state, &tokens)?;
        let angles_of = |frequencies: &[f64], rows: &[(usize, usize)]| {
            let pairs = frequencies.len();
            let mut angles = vec![0.0_f32; rows.len() * 2 * pairs];
            for (row, (_, position)) in rows.iter().enumerate() {
                rotary_angles(
                    frequencies,
                    *position,
                    &mut angles[row * 2 * pairs..(row + 1) * 2 * pairs],
                );
            }
            angles
        };
        // the global rows the state holds now (every row, until the skip keeps the rows read)
        let mut current: Vec<usize> = (0..count).collect();
        let mut held_rows = rows.clone();
        let mut sliding_angles = angles_of(&self.sliding_frequencies, &held_rows);
        let mut full_angles = angles_of(&self.full_frequencies, &held_rows);
        let (mut query, mut key, mut value) = (Vec::new(), Vec::new(), Vec::new());
        let (mut projected, mut gate, mut up) = (Vec::new(), Vec::new(), Vec::new());
        let mut stopped = false;
        // `--diagnostics gemma4-layers`: the rows read after each layer's two stages (`gemma4_layers::record`)
        let mut layer_rows = (tenta_execution_artifact::gemma4_layers::on()
            && !deciding.is_empty())
        .then(|| Vec::with_capacity(self.layers.len() * 3 * deciding.len() * hidden));
        let capture = |state: &[f32], current: &[usize], into: &mut Option<Vec<f32>>| {
            if let Some(into) = into {
                for (_, row) in &deciding {
                    match current.iter().position(|held| held == row) {
                        Some(place) => into.extend_from_slice(&state[place * hidden..][..hidden]),
                        None => into.extend(std::iter::repeat_n(f32::NAN, hidden)),
                    }
                }
            }
        };
        for (ordinal, layer) in self.layers.iter().enumerate() {
            if Some(ordinal) == self.skip_from && self.skip {
                // decision 7: past the last owning layer only the rows read go on
                let keep: Vec<usize> = deciding.iter().map(|(_, row)| *row).collect();
                if keep.is_empty() {
                    stopped = true;
                    break;
                }
                let places: Vec<usize> = keep
                    .iter()
                    .map(|row| current.iter().position(|held| held == row))
                    .collect::<Option<_>>()
                    .ok_or_else(|| invalid("a row read is not one the wave holds"))?;
                state = gather(&state, hidden, &places);
                inputs = gather(&inputs, width, &places);
                sliding_angles =
                    gather(&sliding_angles, self.sliding_frequencies.len() * 2, &places);
                full_angles = gather(&full_angles, self.full_frequencies.len() * 2, &places);
                held_rows = keep.iter().map(|row| rows[*row]).collect();
                current = keep;
            }
            let n = current.len();
            let head = layer.head;
            let queries = self.query_heads * head;
            let kv_width = layer.kv_heads * head;
            let angles = if layer.sliding {
                &sliding_angles
            } else {
                &full_angles
            };
            let pairs2 = angles.len() / n.max(1);
            let normed = self.normed(&state, &layer.attention_norm);
            match &layer.key_value {
                Some((key_plane, Some(value_plane), _)) => Self::products(
                    program,
                    weights,
                    &[&layer.query, key_plane, value_plane],
                    &normed,
                    n,
                    &mut [&mut query, &mut key, &mut value],
                )?,
                Some((key_plane, None, _)) => {
                    Self::products(
                        program,
                        weights,
                        &[&layer.query, key_plane],
                        &normed,
                        n,
                        &mut [&mut query, &mut key],
                    )?;
                    // values read from the keys: the key projection before its norm and rotary
                    value.clone_from(&key);
                }
                None => Self::products(
                    program,
                    weights,
                    &[&layer.query],
                    &normed,
                    n,
                    &mut [&mut query],
                )?,
            }
            each_row(&mut query, queries, &|row, to| {
                let mut normed = vec![0.0_f32; head];
                for one in to.chunks_exact_mut(head) {
                    rms_norm(one, &layer.query_norm, self.epsilon, &mut normed);
                    one.copy_from_slice(&normed);
                }
                rotate_halves(to, &angles[row * pairs2..(row + 1) * pairs2]);
            });
            if let Some((_, _, key_norm)) = &layer.key_value {
                each_row(&mut key, kv_width, &|row, to| {
                    let mut normed = vec![0.0_f32; head];
                    for one in to.chunks_exact_mut(head) {
                        rms_norm(one, key_norm, self.epsilon, &mut normed);
                        one.copy_from_slice(&normed);
                    }
                    rotate_halves(to, &angles[row * pairs2..(row + 1) * pairs2]);
                });
                let ones = &self.ones[..head];
                each_row(&mut value, kv_width, &|_, to| {
                    let mut normed = vec![0.0_f32; head];
                    for one in to.chunks_exact_mut(head) {
                        rms_norm(one, ones, self.epsilon, &mut normed);
                        one.copy_from_slice(&normed);
                    }
                });
                // the keys and values of every row of the wave (an owning layer runs before any skip), rounded to half
                // precision, at their positions of the producer's layer
                let mut written: Vec<Range<usize>> = vec![0..0; runs.len()];
                for segment in wave {
                    let first = runs[segment.run].first + segment.start;
                    written[segment.run] = first..first + segment.len;
                }
                let writes: Vec<(&KvRecord, Range<usize>)> = runs
                    .iter()
                    .zip(written)
                    .map(|(run, positions)| (&run.seat.kv, positions))
                    .collect();
                let mut writing = Writing::of(&writes)?;
                let mut blocks = writing.blocks_mut(&writes, layer.place.row)?;
                for (row, (run, position)) in held_rows.iter().enumerate() {
                    let blocks = &mut blocks[*run];
                    for (side, from) in [(Side::Keys, &key), (Side::Values, &value)] {
                        let target = blocks
                            .position(side, *position, program.kv_elements)
                            .ok_or_else(|| invalid("a row past the blocks its wave writes"))?;
                        for (target, from) in target[layer.place.offset..][..kv_width]
                            .iter_mut()
                            .zip(&from[row * kv_width..(row + 1) * kv_width])
                        {
                            *target = f16_bits(*from);
                        }
                    }
                }
            }
            let records: Vec<&KvRecord> = runs.iter().map(|run| &run.seat.kv).collect();
            let attended = self.attend(
                program,
                &query,
                &records,
                &held_rows,
                layer.place,
                (head, layer.kv_heads),
                layer.sliding.then_some(self.window),
            )?;
            Self::products(
                program,
                weights,
                &[&layer.output],
                &attended,
                n,
                &mut [&mut projected],
            )?;
            self.add_normed(&mut state, &projected, &layer.post_attention_norm);
            capture(&state, &current, &mut layer_rows);
            let normed = self.normed(&state, &layer.feed_forward_norm);
            Self::products(
                program,
                weights,
                &[&layer.gate, &layer.up],
                &normed,
                n,
                &mut [&mut gate, &mut up],
            )?;
            let feed_forward = layer.gate.rows();
            each_row(&mut gate, feed_forward, &|row, to| {
                let up = &up[row * feed_forward..(row + 1) * feed_forward];
                for (value, up) in to.iter_mut().zip(up) {
                    *value = gelu_tanh(*value) * *up;
                }
            });
            Self::products(
                program,
                weights,
                &[&layer.down],
                &gate,
                n,
                &mut [&mut projected],
            )?;
            capture(&projected, &current, &mut layer_rows);
            self.add_normed(&mut state, &projected, &layer.post_feed_forward_norm);
            // the per-layer input: gelu(Gi·h) ⊙ P[l], projected, normed and added
            if let Some((input_gate, projection, post_norm)) = &layer.per_layer_input {
                let mut gated = Vec::new();
                Self::products(
                    program,
                    weights,
                    &[input_gate],
                    &state,
                    n,
                    &mut [&mut gated],
                )?;
                let per_layer = self.per_layer;
                each_row(&mut gated, per_layer, &|row, to| {
                    let input = &inputs[row * width + ordinal * per_layer..][..per_layer];
                    for (value, input) in to.iter_mut().zip(input) {
                        *value = gelu_tanh(*value) * *input;
                    }
                });
                Self::products(
                    program,
                    weights,
                    &[projection],
                    &gated,
                    n,
                    &mut [&mut projected],
                )?;
                self.add_normed(&mut state, &projected, post_norm);
            }
            for value in &mut state {
                *value *= layer.output_scale;
            }
            capture(&state, &current, &mut layer_rows);
        }
        if let Some(rows) = layer_rows.filter(|_| !stopped) {
            tenta_execution_artifact::gemma4_layers::record(
                "cpu",
                (self.layers.len(), deciding.len(), hidden),
                &rows,
            );
        }
        if !stopped && !deciding.is_empty() {
            let places: Vec<usize> = deciding
                .iter()
                .map(|(_, row)| current.iter().position(|held| held == row))
                .collect::<Option<_>>()
                .ok_or_else(|| invalid("a row read is not one the wave holds"))?;
            let finals = self.normed(&gather(&state, hidden, &places), &self.output_norm);
            let mut all = Vec::new();
            Self::products(
                program,
                weights,
                &[&self.embedding],
                &finals,
                deciding.len(),
                &mut [&mut all],
            )?;
            for ((run, _), row) in deciding.iter().zip(all.chunks_exact(self.embedding.rows())) {
                if let Some(target) = runs[*run].logits.as_deref_mut() {
                    target.copy_from_slice(row);
                }
            }
        }
        for segment in wave {
            let run = &mut runs[segment.run];
            run.seat.held = run.first + segment.start + segment.len;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "gemma4_engine_tests.rs"]
mod tests;
