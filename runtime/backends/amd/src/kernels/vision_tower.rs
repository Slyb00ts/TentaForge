// =============================================================================
// File: vision_tower.rs
// Description: The Qwen3-VL vision tower (`qwen3vl_merger`, Qwen 3.8's mmproj) on one AMD card (ADR-0065 S2): the host weights converted to half precision and padded to heads of 80, the per-call host tables (the learned position table interpolated to the grid, the rotary cosines and sines in merge-group order), and the chain of Whisper-runner dispatches that turns one window of patch vectors into its merged 5120-wide rows.
// Example: let mut engine = AmdVisionTowerEngine::new(&context, &source, 16_384)?; let rows = engine.encode_image(8, 6, &patches)?;
// =============================================================================

//! **What runs where.** The engine is built from a [`VisionTowerSource`]: the tower's matrices already
//! in half precision (the BF16 file's values are exact in half inside its normal range, and
//! [`HalfMatrix::convert`] refuses any value that is not, by tensor name), its biases, norms, the two
//! patch-convolution taps and the learned position table in `f32`. The constructor pads every
//! 72-wide head to 80 (zero rows in the query, key and value weights and biases, zero input columns
//! in the output projection), sums the two convolution taps into one `[hidden][768]` product, and
//! puts every plane in one weights arena on the card.
//!
//! **One window, one chain.** [`AmdVisionTowerEngine::encode_image`] writes the patches (half, in host
//! memory the card reads once), and — only when the grid differs from the last call's — the position
//! rows and the rotary table, then flushes one chain: the patch product (bias, position rows as its
//! residual); 27 blocks of LayerNorm, the query, key and value products (the values stored
//! transposed), the rotary by table on the queries and keys, the flash attention over heads of 80
//! (scale `1/√72`), the output product (bias, residual), LayerNorm, the up product (bias, tanh GELU)
//! and the down product (bias, residual); `v.post_ln`; and the merger: four consecutive tokens read as
//! one `4 · hidden` row (the activation stride `4 · hidden`), `mm.0` (bias, tanh GELU) and `mm.2`
//! (bias) into **half-precision** rows in host memory (ADR-0065 Amendment A: the rows are stored in
//! the text model's activation type, so the substitution in the text model's embedding step is a
//! copy with no rounding of its own; the product accumulates in `f32` and rounds once, at the
//! store).
//!
//! **Numerics.** Activations entering a product are half; every product accumulates in `f32`
//! (`kernel-forge`'s `kernels::whisper` documents the order); the residual stream is `f32`;
//! LayerNorm, softmax and the epilogues are `f32`. The position rows are the oracle's `f64` blend
//! rounded to `f32` once; the rotary table is the oracle's `f64` angle, its cosine and sine rounded to
//! `f32` once. No bit identity with the oracle is claimed: the oracle (`tenta-vision-tower`) is a
//! tolerance.

// The plugin's load road reaches the engine through `vision_model` (slice S3); its geometry and
// conversion accessors are read by the on-card checks alone.
#![cfg_attr(not(test), allow(dead_code))]

use std::io;
use std::ops::Range;

use super::fences::{Extents, Reach};
use super::whisper_runner::{
    GeluForm, GemmArgs, GemmStore, WhisperRunner, flash_d80_args, half_bits, half_value,
    layer_norm_args, rotary_table_args,
};
use crate::emitter::whisper_program::{
    WHISPER_FLASH_D80_HEAD_WIDTH, WHISPER_ROTARY_PAIRS, WHISPER_ROW_CHUNKS, WhisperKernel,
};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;

/// A head as the programs hold it: 72 channels and the loader's zeros to 80.
const VISION_PADDED_HEAD: usize = WHISPER_FLASH_D80_HEAD_WIDTH as usize;
/// The rotated pairs of a head (`head_dim / 2`), the rotary program's table row being twice this.
const VISION_ROTARY_PAIRS: usize = WHISPER_ROTARY_PAIRS as usize;
/// Patches a merged row is made of: one 2 x 2 merge group.
const VISION_GROUP: usize = 4;
/// The most patches one window holds (ADR-0065 §2).
pub(crate) const VISION_MAX_PATCHES: usize = 16_384;
/// Every plane and vector in the arenas starts on this boundary.
const VISION_ALIGN: usize = 256;
/// The largest finite half value.
const HALF_LARGEST: f32 = 65_504.0;
/// The smallest normal half value, `2⁻¹⁴`.
const HALF_SMALLEST_NORMAL: f32 = 6.103_515_6e-5;

/// **Why the tower was not built or a window not encoded.** Every rule is checked before any work.
#[derive(Debug)]
pub(crate) enum VisionTowerRefusal {
    /// A weight value lies outside half precision's finite range (or is not finite).
    OutOfHalfRange { tensor: String, value: f32 },
    /// A weight value inside half's normal range that half does not hold exactly (a Q8_0 value, an
    /// `f32` value with more than eleven significant bits).
    InexactInHalf { tensor: String, value: f32 },
    /// The source's geometry is not one these programs compute, or a part does not fit it.
    Shape(String),
    /// The window does not fit the engine: an odd or empty grid, more patches than the engine was
    /// built for, a buffer of another length, a value that is not finite or past half's range.
    Window(&'static str),
    /// **The pass stopped at a block's end within its budget** (ABI 91): nothing was answered, and the same window goes on.
    Stopped,
    /// The card refused or faulted.
    Device(io::Error),
}

impl std::fmt::Display for VisionTowerRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfHalfRange { tensor, value } => {
                write!(
                    formatter,
                    "tensor `{tensor}` holds {value}, outside half precision"
                )
            }
            Self::InexactInHalf { tensor, value } => write!(
                formatter,
                "tensor `{tensor}` holds {value}, which half precision does not hold exactly"
            ),
            Self::Shape(why) => write!(formatter, "vision tower shape: {why}"),
            Self::Window(why) => write!(formatter, "vision window: {why}"),
            Self::Stopped => formatter.write_str("the pass stopped at a block's end"),
            Self::Device(error) => write!(formatter, "device: {error}"),
        }
    }
}

impl std::error::Error for VisionTowerRefusal {}

impl From<io::Error> for VisionTowerRefusal {
    fn from(error: io::Error) -> Self {
        Self::Device(error)
    }
}

fn shape_refusal(why: impl Into<String>) -> VisionTowerRefusal {
    VisionTowerRefusal::Shape(why.into())
}

fn invalid(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what.to_owned())
}

fn u32_of(value: usize) -> io::Result<u32> {
    u32::try_from(value).map_err(|_| invalid("a vision tower extent past 32 bits"))
}

/// **What converting the weights to half precision did**, counted over every matrix value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HalfConversion {
    /// Matrix values converted.
    pub values: u64,
    /// Values below half's normal range, rounded to a subnormal half (zero included).
    pub subnormal_rounded: u64,
    /// Of those, the values that became zero.
    pub flushed_to_zero: u64,
    /// Values of the summed patch taps whose half is not their `f32` sum (a sum is rounded once).
    pub summed_rounded: u64,
}

/// `value` as half bits: exact, or rounded below half's normal range (counted), or refused.
fn to_half(
    tensor: &str,
    value: f32,
    conversion: &mut HalfConversion,
) -> Result<u16, VisionTowerRefusal> {
    if !value.is_finite() || value.abs() > HALF_LARGEST {
        return Err(VisionTowerRefusal::OutOfHalfRange {
            tensor: tensor.to_owned(),
            value,
        });
    }
    let bits = half_bits(value);
    conversion.values += 1;
    if half_value(bits) == value {
        return Ok(bits);
    }
    if value.abs() < HALF_SMALLEST_NORMAL {
        conversion.subnormal_rounded += 1;
        if bits & 0x7fff == 0 {
            conversion.flushed_to_zero += 1;
        }
        return Ok(bits);
    }
    Err(VisionTowerRefusal::InexactInHalf {
        tensor: tensor.to_owned(),
        value,
    })
}

/// **A weight in half precision**, `rows` output rows of `columns` inputs (`W[n][k]`, row-major: the
/// product's left operand as the file stores it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HalfMatrix {
    rows: usize,
    columns: usize,
    bits: Vec<u16>,
}

impl HalfMatrix {
    /// Converts a matrix whose row `r` `fill(r, row)` writes in `f32` (`false` refuses the row),
    /// every value through the half rule: exact, or a subnormal rounding counted in `conversion`.
    ///
    /// # Errors
    /// [`VisionTowerRefusal`] naming `tensor`: a value half does not hold, or a row `fill` refused.
    pub(crate) fn convert(
        tensor: &str,
        rows: usize,
        columns: usize,
        conversion: &mut HalfConversion,
        mut fill: impl FnMut(usize, &mut [f32]) -> bool,
    ) -> Result<Self, VisionTowerRefusal> {
        let mut bits = Vec::new();
        bits.try_reserve_exact(rows * columns)
            .map_err(|_| shape_refusal(format!("`{tensor}` cannot be allocated")))?;
        let mut row = vec![0.0_f32; columns];
        for r in 0..rows {
            if !fill(r, &mut row) {
                return Err(shape_refusal(format!("`{tensor}` refused its row {r}")));
            }
            for value in &row {
                bits.push(to_half(tensor, *value, conversion)?);
            }
        }
        Ok(Self {
            rows,
            columns,
            bits,
        })
    }

    /// A matrix of half bits as they are.
    ///
    /// # Errors
    /// [`VisionTowerRefusal::Shape`] when `bits` is not `rows · columns` long.
    pub(crate) fn from_bits(
        rows: usize,
        columns: usize,
        bits: Vec<u16>,
    ) -> Result<Self, VisionTowerRefusal> {
        if bits.len() != rows * columns {
            return Err(shape_refusal("a half matrix is not rows · columns"));
        }
        Ok(Self {
            rows,
            columns,
            bits,
        })
    }

    fn row(&self, r: usize) -> &[u16] {
        &self.bits[r * self.columns..(r + 1) * self.columns]
    }

    fn check(&self, rows: usize, columns: usize, what: &str) -> Result<(), VisionTowerRefusal> {
        if self.rows == rows && self.columns == columns {
            Ok(())
        } else {
            Err(shape_refusal(format!(
                "`{what}` is {} by {}, expected {rows} by {columns}",
                self.rows, self.columns
            )))
        }
    }
}

/// **The tower's geometry** as the programs take it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AmdVisionShape {
    /// `clip.vision.embedding_length` (1152).
    pub hidden: usize,
    /// `clip.vision.attention.head_count` (16).
    pub heads: usize,
    /// `clip.vision.feed_forward_length` (4304).
    pub ffn: usize,
    /// `clip.vision.block_count` (27).
    pub blocks: usize,
    /// Values in one patch vector, `3 · patch · patch` (768).
    pub patch_values: usize,
    /// The side of the learned position table (48).
    pub position_side: usize,
    /// `clip.vision.projection_dim` (5120).
    pub output_width: usize,
    /// `clip.vision.attention.layer_norm_epsilon`.
    pub layer_norm_eps: f32,
    /// The vision rotary's frequency base (10,000).
    pub rope_theta: f64,
}

impl AmdVisionShape {
    /// Channels of one head (72).
    #[must_use]
    pub(crate) const fn head_dim(&self) -> usize {
        match self.hidden.checked_div(self.heads) {
            Some(width) => width,
            None => 0,
        }
    }

    /// The padded heads' row (1280).
    #[must_use]
    pub(crate) const fn padded(&self) -> usize {
        self.heads * VISION_PADDED_HEAD
    }

    /// A merged row before `mm.0` (4608).
    #[must_use]
    pub(crate) const fn merged(&self) -> usize {
        VISION_GROUP * self.hidden
    }

    /// The shape, admitted: heads of 72 (the rotary's 36 pairs, padded to 80), a hidden row the
    /// LayerNorm holds, and every product's `k` a multiple of 16 and `n` of 8.
    ///
    /// # Errors
    /// [`VisionTowerRefusal::Shape`] naming the first rule broken.
    pub(crate) fn admit(&self) -> Result<(), VisionTowerRefusal> {
        if self.heads == 0 || self.blocks == 0 || self.hidden != self.heads * self.head_dim() {
            return Err(shape_refusal(
                "no heads, no block, or hidden not whole heads",
            ));
        }
        if self.head_dim() != 2 * VISION_ROTARY_PAIRS {
            return Err(shape_refusal(format!(
                "heads of {} channels; the programs rotate heads of {}",
                self.head_dim(),
                2 * VISION_ROTARY_PAIRS
            )));
        }
        if !self.hidden.is_multiple_of(128) || self.hidden > 128 * WHISPER_ROW_CHUNKS as usize {
            return Err(shape_refusal("a hidden row the LayerNorm does not hold"));
        }
        if self.ffn == 0 || !self.ffn.is_multiple_of(16) {
            return Err(shape_refusal("a feed-forward width not a multiple of 16"));
        }
        if self.patch_values == 0 || !self.patch_values.is_multiple_of(16) {
            return Err(shape_refusal("a patch vector not a multiple of 16"));
        }
        if self.output_width == 0 || !self.output_width.is_multiple_of(8) {
            return Err(shape_refusal("an output row not a multiple of 8"));
        }
        if self.position_side < 2 {
            return Err(shape_refusal("a position table side below two"));
        }
        if !(self.layer_norm_eps.is_finite() && self.layer_norm_eps > 0.0) {
            return Err(shape_refusal("a LayerNorm epsilon that is not positive"));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return Err(shape_refusal("a rotary base that is not positive"));
        }
        Ok(())
    }
}

/// One block's weights as the file holds them, the matrices in half precision.
#[derive(Clone, Debug)]
pub(crate) struct VisionBlockSource {
    pub ln1_weight: Vec<f32>,
    pub ln1_bias: Vec<f32>,
    /// `attn_qkv`: `3 · hidden` rows (queries, keys, values; head `h` at `h · 72`) of `hidden`.
    pub qkv: HalfMatrix,
    pub qkv_bias: Vec<f32>,
    /// `attn_out`: `hidden` rows of `hidden`.
    pub out: HalfMatrix,
    pub out_bias: Vec<f32>,
    pub ln2_weight: Vec<f32>,
    pub ln2_bias: Vec<f32>,
    /// `ffn_up`: `ffn` rows of `hidden`.
    pub up: HalfMatrix,
    pub up_bias: Vec<f32>,
    /// `ffn_down`: `hidden` rows of `ffn`.
    pub down: HalfMatrix,
    pub down_bias: Vec<f32>,
}

/// **Everything the engine is built from**, on the host.
#[derive(Clone, Debug)]
pub(crate) struct VisionTowerSource {
    pub shape: AmdVisionShape,
    /// `v.patch_embd.weight` and `.weight.1`: `hidden` rows of `patch_values` each.
    pub patch_taps: [Vec<f32>; 2],
    pub patch_bias: Vec<f32>,
    /// `v.position_embd.weight`: `side · side` rows of `hidden`, row `y · side + x`.
    pub position_table: Vec<f32>,
    pub blocks: Vec<VisionBlockSource>,
    pub post_ln_weight: Vec<f32>,
    pub post_ln_bias: Vec<f32>,
    /// `mm.0`: `merged` rows of `merged`.
    pub merger_up: HalfMatrix,
    pub merger_up_bias: Vec<f32>,
    /// `mm.2`: `output_width` rows of `merged`.
    pub merger_down: HalfMatrix,
    pub merger_down_bias: Vec<f32>,
    /// What the matrices' conversion to half did.
    pub conversion: HalfConversion,
}

fn check_len(values: &[f32], len: usize, what: &str) -> Result<(), VisionTowerRefusal> {
    if values.len() == len {
        Ok(())
    } else {
        Err(shape_refusal(format!(
            "`{what}` holds {} values, expected {len}",
            values.len()
        )))
    }
}

impl VisionTowerSource {
    /// Every part against the shape.
    ///
    /// # Errors
    /// [`VisionTowerRefusal::Shape`] naming the first part that does not fit.
    pub(crate) fn check(&self) -> Result<(), VisionTowerRefusal> {
        let s = &self.shape;
        s.admit()?;
        let (h, f, m) = (s.hidden, s.ffn, s.merged());
        check_len(
            &self.patch_taps[0],
            h * s.patch_values,
            "v.patch_embd.weight",
        )?;
        check_len(
            &self.patch_taps[1],
            h * s.patch_values,
            "v.patch_embd.weight.1",
        )?;
        check_len(&self.patch_bias, h, "v.patch_embd.bias")?;
        check_len(
            &self.position_table,
            s.position_side * s.position_side * h,
            "v.position_embd.weight",
        )?;
        if self.blocks.len() != s.blocks {
            return Err(shape_refusal("the block count"));
        }
        for block in &self.blocks {
            check_len(&block.ln1_weight, h, "ln1.weight")?;
            check_len(&block.ln1_bias, h, "ln1.bias")?;
            block.qkv.check(3 * h, h, "attn_qkv.weight")?;
            check_len(&block.qkv_bias, 3 * h, "attn_qkv.bias")?;
            block.out.check(h, h, "attn_out.weight")?;
            check_len(&block.out_bias, h, "attn_out.bias")?;
            check_len(&block.ln2_weight, h, "ln2.weight")?;
            check_len(&block.ln2_bias, h, "ln2.bias")?;
            block.up.check(f, h, "ffn_up.weight")?;
            check_len(&block.up_bias, f, "ffn_up.bias")?;
            block.down.check(h, f, "ffn_down.weight")?;
            check_len(&block.down_bias, h, "ffn_down.bias")?;
        }
        check_len(&self.post_ln_weight, h, "v.post_ln.weight")?;
        check_len(&self.post_ln_bias, h, "v.post_ln.bias")?;
        self.merger_up.check(m, m, "mm.0.weight")?;
        check_len(&self.merger_up_bias, m, "mm.0.bias")?;
        self.merger_down.check(s.output_width, m, "mm.2.weight")?;
        check_len(&self.merger_down_bias, s.output_width, "mm.2.bias")?;
        Ok(())
    }
}

/// Part `part` (0 queries, 1 keys, 2 values) of the fused `attn_qkv` weight, each head's
/// `head_dim` rows followed by zero rows to `padded_head`: `heads · padded_head` rows of `hidden`.
fn padded_heads(
    fused: &HalfMatrix,
    part: usize,
    heads: usize,
    head_dim: usize,
    padded_head: usize,
) -> HalfMatrix {
    let hidden = fused.columns;
    let mut bits = vec![0_u16; heads * padded_head * hidden];
    for h in 0..heads {
        for i in 0..head_dim {
            let from = fused.row(part * heads * head_dim + h * head_dim + i);
            let to = (h * padded_head + i) * hidden;
            bits[to..to + hidden].copy_from_slice(from);
        }
    }
    HalfMatrix {
        rows: heads * padded_head,
        columns: hidden,
        bits,
    }
}

/// Part `part` of the fused bias, padded the same way with zeros.
fn padded_head_bias(
    bias: &[f32],
    part: usize,
    heads: usize,
    head_dim: usize,
    padded_head: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; heads * padded_head];
    for h in 0..heads {
        let from = part * heads * head_dim + h * head_dim;
        out[h * padded_head..h * padded_head + head_dim]
            .copy_from_slice(&bias[from..from + head_dim]);
    }
    out
}

/// The output projection over padded heads: each head's `head_dim` input columns followed by zero
/// columns to `padded_head`.
fn padded_inputs(
    out: &HalfMatrix,
    heads: usize,
    head_dim: usize,
    padded_head: usize,
) -> HalfMatrix {
    let columns = heads * padded_head;
    let mut bits = vec![0_u16; out.rows * columns];
    for r in 0..out.rows {
        let from = out.row(r);
        for h in 0..heads {
            let to = r * columns + h * padded_head;
            bits[to..to + head_dim].copy_from_slice(&from[h * head_dim..(h + 1) * head_dim]);
        }
    }
    HalfMatrix {
        rows: out.rows,
        columns,
        bits,
    }
}

/// The two patch-convolution taps summed into one weight (`f32` sum of two `f32`, rounded to
/// half once; a sum whose half is not exact is counted, a sum outside half's range refused).
fn summed_taps(
    taps: &[Vec<f32>; 2],
    rows: usize,
    columns: usize,
    conversion: &mut HalfConversion,
) -> Result<HalfMatrix, VisionTowerRefusal> {
    let mut bits = Vec::with_capacity(rows * columns);
    for (a, b) in taps[0].iter().zip(&taps[1]) {
        let sum = a + b;
        if !sum.is_finite() || sum.abs() > HALF_LARGEST {
            return Err(VisionTowerRefusal::OutOfHalfRange {
                tensor: "v.patch_embd.weight + v.patch_embd.weight.1".to_owned(),
                value: sum,
            });
        }
        let half = half_bits(sum);
        if half_value(half) != sum {
            conversion.summed_rounded += 1;
        }
        bits.push(half);
    }
    HalfMatrix::from_bits(rows, columns, bits)
}

/// The grid `(row, col)` of the patch at `index` in merge-group order (`grid_w` even): merged cell
/// `index / 4` in row-major order, and within it patch `index % 4` row-major.
#[must_use]
pub(crate) const fn merge_position(index: usize, grid_w: usize) -> (usize, usize) {
    let cells_per_row = if grid_w / 2 == 0 { 1 } else { grid_w / 2 };
    let (cell, within) = (index / VISION_GROUP, index % VISION_GROUP);
    (
        (cell / cells_per_row) * 2 + within / 2,
        (cell % cells_per_row) * 2 + within % 2,
    )
}

/// ggml's aligned-corners source coordinate of destination index `i` (binary32, as the oracle
/// reads `ggml_compute_forward_upscale_f32`): lower index, upper index, fraction.
fn source_coordinate(i: usize, destination: usize, source: usize) -> (usize, usize, f32) {
    let sf = if destination > 1 && source > 1 {
        (destination - 1) as f32 / (source - 1) as f32
    } else {
        destination as f32 / source as f32
    };
    let x = i as f32 / sf;
    let floor = x.floor();
    let last = source.saturating_sub(1);
    let x0 = if floor <= 0.0 {
        0
    } else {
        (floor as usize).min(last)
    };
    let x1 = (x0 + 1).min(last);
    let dx = (x - x0 as f32).clamp(0.0, 1.0);
    (x0, x1, dx)
}

/// **The position rows of a window**: the learned `side × side` table bilinearly interpolated
/// (aligned corners) to `grid_w × grid_h`, the blend in `f64` rounded to `f32` once, one row of
/// `hidden` per patch **in merge-group order** — the patch product's residual.
pub(crate) fn position_rows(
    table: &[f32],
    side: usize,
    hidden: usize,
    grid_w: usize,
    grid_h: usize,
) -> Vec<f32> {
    let tokens = grid_w * grid_h;
    let mut out = vec![0.0_f32; tokens * hidden];
    let row = |index: usize| &table[index * hidden..(index + 1) * hidden];
    for (t, destination) in out.chunks_exact_mut(hidden).enumerate() {
        let (gy, gx) = merge_position(t, grid_w);
        let (y0, y1, dy) = source_coordinate(gy, grid_h, side);
        let (x0, x1, dx) = source_coordinate(gx, grid_w, side);
        let (dx, dy) = (f64::from(dx), f64::from(dy));
        let (a, b, c, d) = (
            row(y0 * side + x0),
            row(y0 * side + x1),
            row(y1 * side + x0),
            row(y1 * side + x1),
        );
        for (i, value) in destination.iter_mut().enumerate() {
            *value = (f64::from(a[i]) * (1.0 - dx) * (1.0 - dy)
                + f64::from(b[i]) * dx * (1.0 - dy)
                + f64::from(c[i]) * (1.0 - dx) * dy
                + f64::from(d[i]) * dx * dy) as f32;
        }
    }
    out
}

/// **The rotary table of a window**: one row per patch in merge-group order, `pairs` cosines then
/// `pairs` sines. Pair `j < pairs / 2` turns by `row · θ^(−2j/pairs)`, pair `j ≥ pairs / 2` by
/// `col · θ^(−2(j − pairs/2)/pairs)` (each section restarts its frequencies: ggml's vision rope,
/// positions `(y, x, y, x)`); the angle, cosine and sine are `f64`, each rounded to `f32` once.
pub(crate) fn rotary_rows(grid_w: usize, grid_h: usize, pairs: usize, theta: f64) -> Vec<f32> {
    let tokens = grid_w * grid_h;
    let section = pairs / 2;
    let mut out = vec![0.0_f32; tokens * 2 * pairs];
    for (t, destination) in out.chunks_exact_mut(2 * pairs).enumerate() {
        let (row, col) = merge_position(t, grid_w);
        let (cosines, sines) = destination.split_at_mut(pairs);
        for j in 0..pairs {
            let (position, k) = if j < section {
                (row, j)
            } else {
                (col, j - section)
            };
            let angle = position as f64 * theta.powf(-2.0 * k as f64 / pairs as f64);
            let (sin, cos) = angle.sin_cos();
            cosines[j] = cos as f32;
            sines[j] = sin as f32;
        }
    }
    out
}

/// One product's weight on the card, its bias, and its extents.
#[derive(Clone, Copy, Debug)]
struct Product {
    w: u64,
    bias: u64,
    n: u32,
    k: u32,
}

/// One LayerNorm's gain and bias on the card.
#[derive(Clone, Copy, Debug)]
struct Gain {
    gain: u64,
    bias: u64,
}

#[derive(Clone, Copy, Debug)]
struct BlockPlanes {
    ln1: Gain,
    query: Product,
    key: Product,
    value: Product,
    out: Product,
    ln2: Gain,
    up: Product,
    down: Product,
}

/// Where every weight of the tower lies on the card.
#[derive(Clone, Debug)]
struct TowerPlanes {
    patch: Product,
    blocks: Vec<BlockPlanes>,
    post_ln: Gain,
    merger_up: Product,
    merger_down: Product,
}

/// Where every working buffer of a window lies.
#[derive(Clone, Copy, Debug)]
struct ScratchAddresses {
    /// Host memory: the patches, half, `tokens` rows of `patch_values`.
    patches: u64,
    /// The position rows, `f32`, `tokens` rows of `hidden`, merge-group order.
    positions: u64,
    /// The rotary table, `f32`, `tokens` rows of `2 · pairs`.
    table: u64,
    /// The residual stream, `f32`, `tokens` rows of `hidden`.
    x: u64,
    /// LayerNorm's output, half, `tokens` rows of `hidden`.
    h: u64,
    /// Queries and keys, half, `tokens` rounded up to 32 rows of `padded`.
    q: u64,
    k: u64,
    /// Values transposed, half, `padded` rows of `tokens` rounded up to 16.
    vt: u64,
    /// The attention's output, half, `tokens` rounded up to 32 rows of `padded`.
    attended: u64,
    /// The MLP's hidden rows, half, `tokens` rows of `ffn`; after the blocks the merger's `mm.0`
    /// output, `tokens / 4` rows of `merged`.
    ff: u64,
    /// Host memory: the answer, half, `tokens / 4` rows of `output_width`.
    out: u64,
}

/// One queued dispatch of a window's chain.
#[derive(Clone, Debug)]
struct Dispatch {
    kernel: WhisperKernel,
    groups: u32,
    args: Vec<u8>,
    /// Queued without the barrier bit: it reads nothing the dispatch before it writes.
    beside: bool,
    /// What it reads and writes ([`WhisperRunner::state_next`]).
    reads: Vec<Reach>,
    writes: Vec<Reach>,
}

/// The product program a product of `m` rows over `k` runs on (the Whisper engine's choice).
fn product_kernel(m: u32, k: u32) -> WhisperKernel {
    if m > 16 {
        WhisperKernel::Gemm4x4
    } else if k.is_multiple_of(128) {
        WhisperKernel::Gemm1x1s8
    } else {
        WhisperKernel::Gemm4x1
    }
}

fn product(args: &GemmArgs, beside: bool) -> io::Result<Dispatch> {
    let kernel = product_kernel(args.m, args.k);
    let (bytes, groups) = args.encode(kernel)?;
    let (reads, writes) = args.reaches();
    Ok(Dispatch {
        kernel,
        groups,
        args: bytes,
        beside,
        reads: reads.to_vec(),
        writes: writes.to_vec(),
    })
}

#[allow(clippy::too_many_arguments)]
fn linear(
    w: Product,
    x: u64,
    c: u64,
    rows: u32,
    store: GemmStore,
    ldc: u32,
    gelu: bool,
    residual: u64,
) -> GemmArgs {
    let mut args = GemmArgs::plain(w.w, x, c, w.n, rows, w.k);
    args.bias = w.bias;
    args.store = store;
    args.ldc = ldc;
    args.gelu = gelu;
    args.gelu_form = GeluForm::Tanh;
    args.residual = residual;
    args
}

fn layer_norm(x: u64, gain: Gain, y: u64, rows: u32, width: u32, eps: f32) -> io::Result<Dispatch> {
    Ok(Dispatch {
        kernel: WhisperKernel::LayerNorm,
        groups: rows,
        args: layer_norm_args(x, gain.gain, gain.bias, y, width, eps)?,
        beside: false,
        reads: vec![
            Reach::Buffer(x),
            Reach::Buffer(gain.gain),
            Reach::Buffer(gain.bias),
        ],
        writes: vec![Reach::Buffer(y)],
    })
}

/// **The chain of `parts` of one window** of `tokens` patches: every dispatch with its arguments, in order. The parts are
/// the patches' way in, the blocks, and the rows' way out; what one reads of those before it is `x` (and the rotary table),
/// which nothing between two segments writes.
///
/// # Errors
/// A shape a program refuses (an extent past its 32-bit offsets, a stride below its row).
#[allow(clippy::too_many_lines)]
fn chain(
    shape: &AmdVisionShape,
    planes: &TowerPlanes,
    s: &ScratchAddresses,
    tokens: usize,
    parts: &Range<usize>,
) -> io::Result<Vec<Dispatch>> {
    if tokens == 0 || !tokens.is_multiple_of(VISION_GROUP) {
        return Err(invalid("a window that is not whole merge groups"));
    }
    let (hidden, padded, ffn) = (
        u32_of(shape.hidden)?,
        u32_of(shape.padded())?,
        u32_of(shape.ffn)?,
    );
    let (merged, output) = (u32_of(shape.merged())?, u32_of(shape.output_width)?);
    let (t, heads) = (u32_of(tokens)?, u32_of(shape.heads)?);
    let keys = u32_of(tokens.next_multiple_of(16))?;
    let groups = u32_of(tokens / VISION_GROUP)?;
    let eps = shape.layer_norm_eps;
    let scale = 1.0 / (shape.head_dim() as f32).sqrt();
    let mut out = Vec::with_capacity(4 + 11 * planes.blocks.len());
    if parts.start == 0 {
        // the patch product, the position rows its residual
        let mut patch = linear(
            planes.patch,
            s.patches,
            s.x,
            t,
            GemmStore::Single,
            hidden,
            false,
            s.positions,
        );
        patch.ldx = u32_of(shape.patch_values)?;
        out.push(product(&patch, false)?);
    }
    let last = planes.blocks.len() + 1;
    let blocks = parts.start.max(1) - 1..parts.end.min(last) - 1;
    for block in planes.blocks.get(blocks).unwrap_or_default() {
        out.push(layer_norm(s.x, block.ln1, s.h, t, hidden, eps)?);
        // the three projections read `h` alone and write three buffers
        out.push(product(
            &linear(block.query, s.h, s.q, t, GemmStore::Half, padded, false, 0),
            false,
        )?);
        out.push(product(
            &linear(block.key, s.h, s.k, t, GemmStore::Half, padded, false, 0),
            true,
        )?);
        out.push(product(
            &linear(
                block.value,
                s.h,
                s.vt,
                t,
                GemmStore::HalfTransposed,
                keys,
                false,
                0,
            ),
            true,
        )?);
        // the rotary on the queries, then beside it on the keys (both behind the products)
        let (args, groups_q) = rotary_table_args(s.q, s.table, t, heads, padded)?;
        out.push(Dispatch {
            kernel: WhisperKernel::RotaryTable,
            groups: groups_q,
            args,
            beside: false,
            reads: vec![Reach::Buffer(s.q), Reach::Buffer(s.table)],
            writes: vec![Reach::Buffer(s.q)],
        });
        let (args, groups_k) = rotary_table_args(s.k, s.table, t, heads, padded)?;
        out.push(Dispatch {
            kernel: WhisperKernel::RotaryTable,
            groups: groups_k,
            args,
            beside: true,
            reads: vec![Reach::Buffer(s.k), Reach::Buffer(s.table)],
            writes: vec![Reach::Buffer(s.k)],
        });
        let (args, flash_groups) =
            flash_d80_args(s.q, s.k, s.vt, s.attended, t, padded, keys, heads, scale)?;
        out.push(Dispatch {
            kernel: WhisperKernel::FlashD80,
            groups: flash_groups,
            args,
            beside: false,
            reads: vec![Reach::Buffer(s.q), Reach::Buffer(s.k), Reach::Buffer(s.vt)],
            writes: vec![Reach::Buffer(s.attended)],
        });
        out.push(product(
            &linear(
                block.out,
                s.attended,
                s.x,
                t,
                GemmStore::Single,
                hidden,
                false,
                s.x,
            ),
            false,
        )?);
        out.push(layer_norm(s.x, block.ln2, s.h, t, hidden, eps)?);
        out.push(product(
            &linear(block.up, s.h, s.ff, t, GemmStore::Half, ffn, true, 0),
            false,
        )?);
        out.push(product(
            &linear(
                block.down,
                s.ff,
                s.x,
                t,
                GemmStore::Single,
                hidden,
                false,
                s.x,
            ),
            false,
        )?);
    }
    if parts.end <= last {
        return Ok(out);
    }
    out.push(layer_norm(s.x, planes.post_ln, s.h, t, hidden, eps)?);
    // a merge group's four tokens are consecutive rows of `h`: one `merged`-wide row at stride
    // `merged`, so `h` read with that stride is the merged rows
    let mut up = linear(
        planes.merger_up,
        s.h,
        s.ff,
        groups,
        GemmStore::Half,
        merged,
        true,
        0,
    );
    up.ldx = merged;
    out.push(product(&up, false)?);
    // `mm.2` stores half (ADR-0065 Amendment A): the rows' storage type is the text model's
    // activation type; the product accumulates in `f32` and rounds once, here
    out.push(product(
        &linear(
            planes.merger_down,
            s.ff,
            s.out,
            groups,
            GemmStore::Half,
            output,
            false,
            0,
        ),
        false,
    )?);
    Ok(out)
}

/// **The bytes this engine holds.**
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct VisionTowerBytes {
    /// The half planes and the `f32` vectors, on the card.
    pub weights: u64,
    /// The window's working buffers and the code, on the card.
    pub working: u64,
    /// The patches, the answer (half rows) and the argument arena, in host memory.
    pub host: u64,
}

/// The working buffers of the largest window.
struct Scratch {
    patches: MemoryBuffer,
    positions: MemoryBuffer,
    table: MemoryBuffer,
    x: MemoryBuffer,
    h: MemoryBuffer,
    q: MemoryBuffer,
    k: MemoryBuffer,
    vt: MemoryBuffer,
    attended: MemoryBuffer,
    ff: MemoryBuffer,
    out: MemoryBuffer,
}

impl Scratch {
    fn addresses(&self) -> ScratchAddresses {
        ScratchAddresses {
            patches: self.patches.va(),
            positions: self.positions.va(),
            table: self.table.va(),
            x: self.x.va(),
            h: self.h.va(),
            q: self.q.va(),
            k: self.k.va(),
            vt: self.vt.va(),
            attended: self.attended.va(),
            ff: self.ff.va(),
            out: self.out.va(),
        }
    }
}

fn buffer(context: &NativeContext, bytes: usize, kind: MemoryKind) -> io::Result<MemoryBuffer> {
    let mut buffer =
        MemoryBuffer::allocate(context, (bytes.max(4) as u64).next_multiple_of(4096), kind)?;
    buffer.zero()?;
    Ok(buffer)
}

/// Writes planes one after another into one buffer, each on [`VISION_ALIGN`].
struct Placer {
    buffer: MemoryBuffer,
    at: usize,
}

impl Placer {
    fn halves(&mut self, matrix: &HalfMatrix) -> io::Result<u64> {
        let bytes: Vec<u8> = matrix.bits.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.bytes(&bytes)
    }

    fn floats(&mut self, values: &[f32]) -> io::Result<u64> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.bytes(&bytes)
    }

    fn bytes(&mut self, bytes: &[u8]) -> io::Result<u64> {
        let at = self.at;
        self.buffer.write(at, bytes)?;
        self.at = (at + bytes.len()).next_multiple_of(VISION_ALIGN);
        Ok(self.buffer.va() + at as u64)
    }
}

/// The weights arena's bytes, each plane rounded up to [`VISION_ALIGN`].
fn weights_bytes(shape: &AmdVisionShape) -> usize {
    let plane = |rows: usize, columns: usize| (rows * columns * 2).next_multiple_of(VISION_ALIGN);
    let (h, d, f, m) = (shape.hidden, shape.padded(), shape.ffn, shape.merged());
    plane(h, shape.patch_values)
        + shape.blocks * (3 * plane(d, h) + plane(h, d) + plane(f, h) + plane(h, f))
        + plane(m, m)
        + plane(shape.output_width, m)
}

/// The constants arena's bytes, each vector rounded up to [`VISION_ALIGN`].
fn constants_bytes(shape: &AmdVisionShape) -> usize {
    let vector = |count: usize| (count * 4).next_multiple_of(VISION_ALIGN);
    let (h, d, f, m) = (shape.hidden, shape.padded(), shape.ffn, shape.merged());
    vector(h)
        + shape.blocks * (4 * vector(h) + 3 * vector(d) + 2 * vector(h) + vector(f))
        + 2 * vector(h)
        + vector(m)
        + vector(shape.output_width)
}

/// **Whether a window of `max_patches` patches is one the engine cuts**: at least one merge group
/// and at most [`VISION_MAX_PATCHES`], refused by [`AmdVisionTowerEngine::new`] and by the pricing
/// word (`vision_model::tower_pricing`) alike.
///
/// # Errors
/// [`VisionTowerRefusal::Shape`] for a bound outside that range.
pub(crate) fn admit_window_bound(max_patches: usize) -> Result<(), VisionTowerRefusal> {
    if !(VISION_GROUP..=VISION_MAX_PATCHES).contains(&max_patches) {
        return Err(shape_refusal(format!(
            "a window bound of {max_patches} patches; 4 to {VISION_MAX_PATCHES} are taken"
        )));
    }
    Ok(())
}

/// **The bytes a [`buffer`] of `bytes` takes once allocated**: its page rounding.
const fn allocated(bytes: usize) -> u64 {
    let bytes = if bytes < 4 { 4 } else { bytes };
    (bytes as u64).next_multiple_of(4096)
}

/// The weights arena's allocation: [`weights_bytes`] rounded to the page.
fn weights_allocation(shape: &AmdVisionShape) -> u64 {
    (weights_bytes(shape) as u64).next_multiple_of(4096)
}

/// **The window buffers a tower engine asks for**, in bytes before the page rounding, for a window
/// of `max_patches` patches: `positions, table, x, h, q, k, vt, attended, ff` on the card and
/// `patches, out` in host memory. The one list [`AmdVisionTowerEngine::new`] allocates and the
/// pricing word sums (ABI 58, [`tower_working_set`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VisionScratchBytes {
    pub device: [usize; 9],
    pub host: [usize; 2],
}

impl VisionScratchBytes {
    pub(crate) fn of(shape: &AmdVisionShape, max_patches: usize) -> Self {
        let tokens = max_patches.next_multiple_of(VISION_GROUP);
        let (h, d, f, m) = (shape.hidden, shape.padded(), shape.ffn, shape.merged());
        let (rows32, keys16) = (tokens.next_multiple_of(32), tokens.next_multiple_of(16));
        let widest = f.max(m / VISION_GROUP);
        Self {
            device: [
                tokens * h * 4,
                tokens * 2 * VISION_ROTARY_PAIRS * 4,
                tokens * h * 4,
                tokens * h * 2,
                rows32 * d * 2,
                rows32 * d * 2,
                d * keys16 * 2,
                rows32 * d * 2,
                // the MLP rows, and after the blocks the merger's rows (`tokens / 4` of `merged`)
                tokens * widest * 2,
            ],
            host: [
                tokens * shape.patch_values * 2,
                tokens / VISION_GROUP * shape.output_width * 2,
            ],
        }
    }
}

/// **The weights a tower puts on the card** (ABI 57 `device_weight_bytes`): its half planes'
/// arena and its constants, each a buffer rounded to the page, as [`VisionTowerBytes::weights`]
/// counts them once loaded.
pub(crate) fn tower_weight_bytes(shape: &AmdVisionShape) -> u64 {
    weights_allocation(shape) + allocated(constants_bytes(shape))
}

/// **What a tower engine holds beside its weights** (ABI 51's parts, priced from the resident
/// metadata, ABI 58): the runner's code and queue on the card (`code`), a window of `max_patches`
/// patches' buffers on the card (`pass_scratch`), and its patches, its output rows and the runner's
/// arguments in host memory (`host_held_bytes`). The row pool every seat's region is cut from is
/// the ledger's cache, not here.
pub(crate) fn tower_working_set(
    shape: &AmdVisionShape,
    max_patches: usize,
    cwsr_size: u32,
) -> Result<tenta_device::plugin::repr::WorkingSetRepr, tenta_pool_runtime::PricedPastSixtyFourBits>
{
    let sizes = VisionScratchBytes::of(shape, max_patches);
    let mut runner = WhisperRunner::<WhisperKernel>::card_bytes().to_vec();
    runner.extend(crate::queue::device_buffer_bytes(cwsr_size));
    let scratch: Vec<u64> = sizes.device.iter().map(|bytes| allocated(*bytes)).collect();
    let host = sizes
        .host
        .iter()
        .map(|bytes| allocated(*bytes))
        .sum::<u64>();
    super::whisper::runner_working_set(&runner, &scratch, host)
}

/// **The vision tower of one mmproj on one card.**
pub(crate) struct AmdVisionTowerEngine {
    runner: WhisperRunner,
    shape: AmdVisionShape,
    max_patches: usize,
    _weights: MemoryBuffer,
    _constants: MemoryBuffer,
    planes: TowerPlanes,
    /// The learned table on the host, which each new grid is interpolated from.
    position_table: Vec<f32>,
    scratch: Scratch,
    /// The grid whose position rows and rotary table the card holds.
    grid: Option<(usize, usize)>,
    conversion: HalfConversion,
    bytes: VisionTowerBytes,
    /// **Every buffer of the engine's**, which its dispatches' stated ranges are cut by ([`super::fences`]).
    extents: Extents,
}

// SAFETY: as for `AmdWhisperEngine`: the buffers are mapped KFD allocations owned by the process,
// and an engine is reached by one thread at a time.
unsafe impl Send for AmdVisionTowerEngine {}

impl AmdVisionTowerEngine {
    /// **The engine**: every plane padded and placed on `context`'s card, the working buffers of a
    /// window of `max_patches` patches allocated (zeroed), the programs emitted.
    ///
    /// # Errors
    /// [`VisionTowerRefusal::Shape`] for a source that does not fit its shape or programs, a
    /// `max_patches` of no merge group or past [`VISION_MAX_PATCHES`], a value the patch taps' sum
    /// takes outside half, or the card's refusal.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn new(
        context: &NativeContext,
        source: &VisionTowerSource,
        max_patches: usize,
    ) -> Result<Self, VisionTowerRefusal> {
        source.check()?;
        admit_window_bound(max_patches)?;
        let shape = source.shape;
        let mut conversion = source.conversion;
        let (heads, head_dim) = (shape.heads, shape.head_dim());
        let (h, d, f, m) = (shape.hidden, shape.padded(), shape.ffn, shape.merged());
        let patch_weight = summed_taps(&source.patch_taps, h, shape.patch_values, &mut conversion)?;
        let mut weights = Placer {
            buffer: MemoryBuffer::allocate(
                context,
                weights_allocation(&shape),
                MemoryKind::DeviceData,
            )?
            // the tower's weights on the card's ledger (ADR-0069 step 2a)
            .held_as(crate::memory::ChargedAs::Weights),
            at: 0,
        };
        let mut constants = Placer {
            buffer: buffer(context, constants_bytes(&shape), MemoryKind::DeviceData)?,
            at: 0,
        };
        let product_of = |w: u64, bias: u64, n: usize, k: usize| -> io::Result<Product> {
            Ok(Product {
                w,
                bias,
                n: u32_of(n)?,
                k: u32_of(k)?,
            })
        };
        let patch = product_of(
            weights.halves(&patch_weight)?,
            constants.floats(&source.patch_bias)?,
            h,
            shape.patch_values,
        )?;
        drop(patch_weight);
        let mut blocks = Vec::with_capacity(shape.blocks);
        for block in &source.blocks {
            let ln1 = Gain {
                gain: constants.floats(&block.ln1_weight)?,
                bias: constants.floats(&block.ln1_bias)?,
            };
            let mut part = |index: usize| -> io::Result<Product> {
                let w = padded_heads(&block.qkv, index, heads, head_dim, VISION_PADDED_HEAD);
                let bias =
                    padded_head_bias(&block.qkv_bias, index, heads, head_dim, VISION_PADDED_HEAD);
                product_of(weights.halves(&w)?, constants.floats(&bias)?, d, h)
            };
            let (query, key, value) = (part(0)?, part(1)?, part(2)?);
            let out_weight = padded_inputs(&block.out, heads, head_dim, VISION_PADDED_HEAD);
            let out = product_of(
                weights.halves(&out_weight)?,
                constants.floats(&block.out_bias)?,
                h,
                d,
            )?;
            let ln2 = Gain {
                gain: constants.floats(&block.ln2_weight)?,
                bias: constants.floats(&block.ln2_bias)?,
            };
            let up = product_of(
                weights.halves(&block.up)?,
                constants.floats(&block.up_bias)?,
                f,
                h,
            )?;
            let down = product_of(
                weights.halves(&block.down)?,
                constants.floats(&block.down_bias)?,
                h,
                f,
            )?;
            blocks.push(BlockPlanes {
                ln1,
                query,
                key,
                value,
                out,
                ln2,
                up,
                down,
            });
        }
        let post_ln = Gain {
            gain: constants.floats(&source.post_ln_weight)?,
            bias: constants.floats(&source.post_ln_bias)?,
        };
        let merger_up = product_of(
            weights.halves(&source.merger_up)?,
            constants.floats(&source.merger_up_bias)?,
            m,
            m,
        )?;
        let merger_down = product_of(
            weights.halves(&source.merger_down)?,
            constants.floats(&source.merger_down_bias)?,
            shape.output_width,
            m,
        )?;
        let planes = TowerPlanes {
            patch,
            blocks,
            post_ln,
            merger_up,
            merger_down,
        };
        let tokens = max_patches.next_multiple_of(VISION_GROUP);
        let sizes = VisionScratchBytes::of(&shape, max_patches);
        let [positions, table, x, h_rows, q, k, vt, attended, ff] = sizes.device;
        let [patches, out] = sizes.host;
        let device = |bytes: usize| buffer(context, bytes, MemoryKind::DeviceData);
        let host = |bytes: usize| buffer(context, bytes, MemoryKind::HostData);
        let scratch = Scratch {
            patches: host(patches)?,
            positions: device(positions)?,
            table: device(table)?,
            x: device(x)?,
            h: device(h_rows)?,
            q: device(q)?,
            k: device(k)?,
            vt: device(vt)?,
            attended: device(attended)?,
            ff: device(ff)?,
            out: host(out)?,
        };
        // every window the engine takes must form its chain: refused here, not at the first call
        chain(
            &shape,
            &planes,
            &scratch.addresses(),
            tokens,
            &(0..shape.blocks + 2),
        )?;
        let runner = WhisperRunner::open(context)?;
        let [code, arguments] = WhisperRunner::<WhisperKernel>::card_bytes();
        let size = |buffer: &MemoryBuffer| buffer.size() as u64;
        let sc = &scratch;
        let bytes = VisionTowerBytes {
            weights: size(&weights.buffer) + size(&constants.buffer),
            working: [
                &sc.positions,
                &sc.table,
                &sc.x,
                &sc.h,
                &sc.q,
                &sc.k,
                &sc.vt,
                &sc.attended,
                &sc.ff,
            ]
            .iter()
            .map(|buffer| size(buffer))
            .sum::<u64>()
                + code
                + arguments,
            host: size(&sc.patches) + size(&sc.out),
        };
        let extents = Extents::new(
            [
                &weights.buffer,
                &constants.buffer,
                &sc.patches,
                &sc.positions,
                &sc.table,
                &sc.x,
                &sc.h,
                &sc.q,
                &sc.k,
                &sc.vt,
                &sc.attended,
                &sc.ff,
                &sc.out,
            ]
            .map(|buffer| buffer.va()..buffer.va() + buffer.size() as u64),
        );
        Ok(Self {
            runner,
            shape,
            max_patches: tokens,
            _weights: weights.buffer,
            _constants: constants.buffer,
            planes,
            position_table: source.position_table.clone(),
            scratch,
            grid: None,
            conversion,
            bytes,
            extents,
        })
    }

    /// The tower's geometry.
    #[must_use]
    pub(crate) const fn shape(&self) -> &AmdVisionShape {
        &self.shape
    }

    /// The most patches a window may hold.
    #[must_use]
    pub(crate) const fn max_patches(&self) -> usize {
        self.max_patches
    }

    /// The bytes the engine holds.
    #[must_use]
    pub(crate) const fn bytes(&self) -> VisionTowerBytes {
        self.bytes
    }

    /// What the weights' conversion to half did.
    #[must_use]
    pub(crate) const fn conversion(&self) -> HalfConversion {
        self.conversion
    }

    /// The dispatch road, for the checks' profile.
    #[cfg(test)]
    pub(crate) fn runner_mut(&mut self) -> &mut WhisperRunner {
        &mut self.runner
    }

    /// **Runs the tower on one window**: `grid_w × grid_h` patches (both even) of the shape's patch
    /// vector each, in merge-group order (as `qwen-vl-patches` writes them). Answers
    /// `(grid_w / 2) · (grid_h / 2)` rows of `output_width`, merged cells in row-major order, each
    /// half value widened to `f32` exactly (the checks compare these with the oracle's `f32` rows).
    ///
    /// # Errors
    /// [`VisionTowerRefusal::Window`] for a window the engine does not take (before any work), or
    /// the card's failure.
    pub(crate) fn encode_image(
        &mut self,
        grid_w: usize,
        grid_h: usize,
        patches: &[f32],
    ) -> Result<Vec<f32>, VisionTowerRefusal> {
        let rows = (grid_w / 2) * (grid_h / 2);
        let mut out = vec![0_u8; rows * self.shape.output_width * 2];
        self.encode_image_into((grid_w, grid_h), patches, 0..self.parts(), &mut out)?;
        Ok(out
            .as_chunks::<2>()
            .0
            .iter()
            .map(|bits| half_value(u16::from_le_bytes(*bits)))
            .collect())
    }

    /// The parts of a window's pass: the patches' way in, the blocks, and the rows' way out.
    #[must_use]
    pub(crate) const fn parts(&self) -> usize {
        self.shape.blocks + 2
    }

    /// `parts` of [`Self::encode_image`]; behind the last ([`Self::parts`]) `out` holds the half rows themselves,
    /// little-endian bits, `(grid_w / 2) · (grid_h / 2) · output_width · 2` bytes. Parts that begin past the first go on
    /// with the window whose parts before them ran last: the caller holds that it is the same one.
    ///
    /// # Errors
    /// As [`Self::encode_image`], and an `out` of another length.
    pub(crate) fn encode_image_into(
        &mut self,
        (grid_w, grid_h): (usize, usize),
        patches: &[f32],
        parts: Range<usize>,
        out: &mut [u8],
    ) -> Result<(), VisionTowerRefusal> {
        if grid_w == 0 || grid_h == 0 || !grid_w.is_multiple_of(2) || !grid_h.is_multiple_of(2) {
            return Err(VisionTowerRefusal::Window(
                "a grid side that is zero or odd",
            ));
        }
        let tokens = grid_w
            .checked_mul(grid_h)
            .filter(|t| *t <= self.max_patches)
            .ok_or(VisionTowerRefusal::Window(
                "more patches than the engine was built for",
            ))?;
        if patches.len() != tokens * self.shape.patch_values {
            return Err(VisionTowerRefusal::Window(
                "a patch buffer of another length than the grid's",
            ));
        }
        if out.len() != tokens / VISION_GROUP * self.shape.output_width * 2 {
            return Err(VisionTowerRefusal::Window(
                "an answer buffer of another length than the grid's rows",
            ));
        }
        if parts.start == 0
            && patches
                .iter()
                .any(|v| !v.is_finite() || v.abs() > HALF_LARGEST)
        {
            return Err(VisionTowerRefusal::Window(
                "a patch value that is not finite or past half precision",
            ));
        }
        if let Err(error) = self.run((grid_w, grid_h), patches, &parts, out) {
            self.runner.discard();
            return Err(VisionTowerRefusal::Device(error));
        }
        Ok(())
    }

    fn run(
        &mut self,
        (grid_w, grid_h): (usize, usize),
        patches: &[f32],
        parts: &Range<usize>,
        out: &mut [u8],
    ) -> io::Result<()> {
        if parts.start == 0 {
            self.lay_inputs((grid_w, grid_h), patches)?;
        }
        let tokens = grid_w * grid_h;
        let addresses = self.scratch.addresses();
        for dispatch in chain(&self.shape, &self.planes, &addresses, tokens, parts)? {
            self.runner
                .state_next(&self.extents, &dispatch.reads, &dispatch.writes);
            if dispatch.beside {
                self.runner
                    .push_beside(dispatch.kernel, dispatch.groups, &dispatch.args)?;
            } else {
                self.runner
                    .push(dispatch.kernel, dispatch.groups, &dispatch.args)?;
            }
        }
        self.runner.flush()?;
        if parts.end < self.parts() {
            return Ok(());
        }
        self.scratch.out.read(0, out)
    }

    /// A window's patches in half, and its grid's position rows and rotary table, where the card reads them.
    fn lay_inputs(&mut self, (grid_w, grid_h): (usize, usize), patches: &[f32]) -> io::Result<()> {
        let tokens = grid_w * grid_h;
        let shape = self.shape;
        if self.grid != Some((grid_w, grid_h)) {
            self.grid = None;
            let positions = position_rows(
                &self.position_table,
                shape.position_side,
                shape.hidden,
                grid_w,
                grid_h,
            );
            self.scratch.positions.write_f32(0, &positions)?;
            let table = rotary_rows(grid_w, grid_h, VISION_ROTARY_PAIRS, shape.rope_theta);
            self.scratch.table.write_f32(0, &table)?;
            self.grid = Some((grid_w, grid_h));
        }
        let halves: Vec<u8> = patches
            .iter()
            .flat_map(|v| half_bits(*v).to_le_bytes())
            .collect();
        self.scratch.patches.write(0, &halves)?;
        // the transposed values' columns past the tokens are read as keys of weight zero: they
        // must be zeros, and a wider window before this one may have left values there
        let keys = tokens.next_multiple_of(16);
        if keys > tokens {
            for row in 0..shape.padded() {
                self.scratch
                    .vt
                    .zero_range((row * keys + tokens) * 2, (keys - tokens) * 2)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_shape() -> AmdVisionShape {
        AmdVisionShape {
            hidden: 1152,
            heads: 16,
            ffn: 4304,
            blocks: 27,
            patch_values: 768,
            position_side: 48,
            output_width: 5120,
            layer_norm_eps: 1e-6,
            rope_theta: 10_000.0,
        }
    }

    #[test]
    fn the_half_rule_keeps_exact_values_counts_subnormals_and_refuses_the_rest() {
        let mut conversion = HalfConversion::default();
        // a BF16 value in half's normal range is exact
        let bf16 = f32::from_bits(0x3f9a_0000);
        assert_eq!(
            half_value(to_half("w", bf16, &mut conversion).expect("exact")),
            bf16
        );
        assert_eq!(to_half("w", -2.5, &mut conversion).expect("exact"), 0xc100);
        assert_eq!(
            to_half("w", HALF_LARGEST, &mut conversion).expect("exact"),
            0x7bff
        );
        assert_eq!(conversion.subnormal_rounded, 0);
        // below the normal range: rounded to a subnormal, or to zero, and counted
        let tiny = f32::from_bits(0x3800_0001); // 2^-15 and one f32 unit: rounds to a subnormal
        assert!(to_half("w", tiny, &mut conversion).is_ok());
        assert!(to_half("w", 1e-9, &mut conversion).is_ok());
        assert_eq!(conversion.subnormal_rounded, 2);
        assert_eq!(conversion.flushed_to_zero, 1);
        assert_eq!(conversion.values, 5);
        // past the range, not finite, or inexact in the normal range: refused by name
        match to_half("v.blk.3.ffn_up.weight", 70_000.0, &mut conversion) {
            Err(VisionTowerRefusal::OutOfHalfRange { tensor, .. }) => {
                assert_eq!(tensor, "v.blk.3.ffn_up.weight");
            }
            other => panic!("expected a range refusal, got {other:?}"),
        }
        assert!(matches!(
            to_half("w", f32::NAN, &mut conversion),
            Err(VisionTowerRefusal::OutOfHalfRange { .. })
        ));
        // 1 + 2^-12 needs thirteen significant bits: a Q8_0 product's kind of value
        assert!(matches!(
            to_half("mm.0.weight", 1.0 + 1.0 / 4096.0, &mut conversion),
            Err(VisionTowerRefusal::InexactInHalf { .. })
        ));
    }

    #[test]
    fn a_matrix_converts_row_by_row_and_names_a_refused_row() {
        let mut conversion = HalfConversion::default();
        let matrix = HalfMatrix::convert("m", 2, 3, &mut conversion, |r, row| {
            for (c, value) in row.iter_mut().enumerate() {
                *value = (r * 3 + c) as f32;
            }
            true
        })
        .expect("converts");
        assert_eq!(
            matrix.row(1),
            &[half_bits(3.0), half_bits(4.0), half_bits(5.0)]
        );
        assert!(HalfMatrix::convert("m", 2, 3, &mut conversion, |r, _| r == 0).is_err());
    }

    /// Two heads of three channels padded to five: the query, key and value parts of a fused
    /// weight and bias, and the output projection's input columns.
    #[test]
    fn heads_are_split_from_the_fused_weight_and_padded_with_zeros() {
        let (heads, head_dim, padded, hidden) = (2_usize, 3_usize, 5_usize, 4_usize);
        let rows = 3 * heads * head_dim;
        let fused = HalfMatrix::from_bits(rows, hidden, (0..(rows * hidden) as u16).collect())
            .expect("fused");
        for part in 0..3 {
            let w = padded_heads(&fused, part, heads, head_dim, padded);
            assert_eq!((w.rows, w.columns), (heads * padded, hidden));
            for h in 0..heads {
                for i in 0..padded {
                    let got = w.row(h * padded + i);
                    if i < head_dim {
                        assert_eq!(got, fused.row(part * heads * head_dim + h * head_dim + i));
                    } else {
                        assert!(got.iter().all(|v| *v == 0), "part {part} head {h} row {i}");
                    }
                }
            }
        }
        let bias: Vec<f32> = (0..rows).map(|i| i as f32 + 0.5).collect();
        assert_eq!(
            padded_head_bias(&bias, 2, heads, head_dim, padded),
            vec![12.5, 13.5, 14.5, 0.0, 0.0, 15.5, 16.5, 17.5, 0.0, 0.0]
        );
        let out = HalfMatrix::from_bits(2, heads * head_dim, (1..=12).collect()).expect("out");
        let wide = padded_inputs(&out, heads, head_dim, padded);
        assert_eq!(wide.columns, heads * padded);
        assert_eq!(wide.row(0), &[1, 2, 3, 0, 0, 4, 5, 6, 0, 0]);
        assert_eq!(wide.row(1), &[7, 8, 9, 0, 0, 10, 11, 12, 0, 0]);
    }

    #[test]
    fn the_patch_taps_are_summed_once_and_the_roundings_counted() {
        let mut conversion = HalfConversion::default();
        let taps = [vec![1.0_f32, 0.5, 1.0], vec![2.0_f32, 0.25, 1.0 / 4096.0]];
        let summed = summed_taps(&taps, 1, 3, &mut conversion).expect("sums");
        assert_eq!(
            summed.row(0),
            &[half_bits(3.0), half_bits(0.75), half_bits(1.0)]
        );
        assert_eq!(conversion.summed_rounded, 1);
        let big = [vec![60_000.0_f32], vec![60_000.0_f32]];
        assert!(summed_taps(&big, 1, 1, &mut conversion).is_err());
    }

    /// The merge order is the oracle's, and the merger's strided read (`ldx = 4 · hidden`) of row
    /// `r` covers tokens `4r .. 4r + 4`: merged cell `r` in row-major order, its four patches.
    #[test]
    fn the_merge_order_and_the_merged_stride_are_the_oracles() {
        for (grid_w, grid_h) in [(2_usize, 2_usize), (8, 6), (6, 8), (32, 32), (128, 4)] {
            for index in 0..grid_w * grid_h {
                assert_eq!(
                    merge_position(index, grid_w),
                    tenta_vision_tower::position::merge_group_position(index, grid_w),
                );
            }
            let cells = grid_w / 2;
            for r in 0..grid_w * grid_h / VISION_GROUP {
                let (cell_row, cell_col) = (r / cells, r % cells);
                let mut covered: Vec<(usize, usize)> = (0..VISION_GROUP)
                    .map(|i| merge_position(r * VISION_GROUP + i, grid_w))
                    .collect();
                covered.sort_unstable();
                assert_eq!(
                    covered,
                    vec![
                        (2 * cell_row, 2 * cell_col),
                        (2 * cell_row, 2 * cell_col + 1),
                        (2 * cell_row + 1, 2 * cell_col),
                        (2 * cell_row + 1, 2 * cell_col + 1),
                    ]
                );
            }
        }
    }

    /// The position rows are the oracle's interpolation (its `f64` blend rounded to `f32` once),
    /// taken in merge-group order, at the table's own size and at grids smaller and larger.
    #[test]
    fn the_position_rows_are_the_oracles_interpolation_in_merge_order() {
        let (side, hidden) = (6_usize, 3_usize);
        let table: Vec<f32> = (0..side * side * hidden)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
            .collect();
        for (grid_w, grid_h) in [(6_usize, 6_usize), (2, 4), (8, 6), (12, 10)] {
            let ours = position_rows(&table, side, hidden, grid_w, grid_h);
            let raster = tenta_vision_tower::position::interpolate_table(
                &table, side, hidden, grid_w, grid_h,
            )
            .expect("interpolates");
            for t in 0..grid_w * grid_h {
                let (row, col) = merge_position(t, grid_w);
                let cell = row * grid_w + col;
                for i in 0..hidden {
                    assert_eq!(
                        ours[t * hidden + i].to_bits(),
                        (raster[cell * hidden + i] as f32).to_bits(),
                        "grid {grid_w}x{grid_h} token {t} channel {i}"
                    );
                }
            }
        }
    }

    /// The rotary table's rows: pairs `j < 18` turn by the patch row at frequency `θ^(−2j/36)`,
    /// pairs `j ≥ 18` by the patch column restarting at `θ⁰`; cosines first, then sines.
    #[test]
    fn the_rotary_table_turns_the_first_half_by_the_row_and_the_second_by_the_column() {
        let (grid_w, grid_h, pairs) = (8_usize, 6_usize, 36_usize);
        let table = rotary_rows(grid_w, grid_h, pairs, 10_000.0);
        assert_eq!(table.len(), grid_w * grid_h * 2 * pairs);
        for t in 0..grid_w * grid_h {
            let (row, col) = merge_position(t, grid_w);
            let at = t * 2 * pairs;
            for j in 0..pairs {
                let (position, k) = if j < 18 { (row, j) } else { (col, j - 18) };
                let angle = position as f64 * 10_000_f64.powf(-2.0 * k as f64 / 36.0);
                assert_eq!(table[at + j], angle.cos() as f32, "token {t} pair {j}");
                assert_eq!(
                    table[at + pairs + j],
                    angle.sin() as f32,
                    "token {t} pair {j}"
                );
            }
        }
        // token 1 is patch (0, 1): its row pairs do not turn, its column pair 18 turns by one radian
        let at = 2 * pairs;
        assert_eq!(table[at], 1.0);
        assert_eq!(table[at + pairs], 0.0);
        assert_eq!(table[at + 18], 1.0_f64.cos() as f32);
    }

    fn fake_planes(shape: &AmdVisionShape) -> TowerPlanes {
        let (h, d, f, m) = (shape.hidden, shape.padded(), shape.ffn, shape.merged());
        let p = |n: usize, k: usize| Product {
            w: 0x1_0000_0000,
            bias: 0x2_0000_0000,
            n: n as u32,
            k: k as u32,
        };
        let g = Gain {
            gain: 0x3_0000_0000,
            bias: 0x3_0000_1000,
        };
        TowerPlanes {
            patch: p(h, shape.patch_values),
            blocks: (0..shape.blocks)
                .map(|_| BlockPlanes {
                    ln1: g,
                    query: p(d, h),
                    key: p(d, h),
                    value: p(d, h),
                    out: p(h, d),
                    ln2: g,
                    up: p(f, h),
                    down: p(h, f),
                })
                .collect(),
            post_ln: g,
            merger_up: p(m, m),
            merger_down: p(shape.output_width, m),
        }
    }

    fn fake_scratch() -> ScratchAddresses {
        let at = |i: u64| 0x10_0000_0000 + i * 0x1_0000_0000;
        ScratchAddresses {
            patches: at(0),
            positions: at(1),
            table: at(2),
            x: at(3),
            h: at(4),
            q: at(5),
            k: at(6),
            vt: at(7),
            attended: at(8),
            ff: at(9),
            out: at(10),
        }
    }

    /// **Every program takes every window up to 16,384 patches** at the tower's shapes (`k` 768,
    /// 1152, 1280, 4304, 4608; `n` 1152, 1280, 4304, 4608, 5120), with no card: 301 dispatches, the
    /// key and value products and the keys' rotary beside the dispatch before them, the merger's
    /// products reading `h` and `ff` at the merged stride.
    #[test]
    fn the_chain_forms_for_every_window_up_to_the_largest() {
        let shape = tiny_shape();
        shape.admit().expect("the Qwen 3.8 tower's shape");
        let planes = fake_planes(&shape);
        let whole = 0..shape.blocks + 2;
        for tokens in [4_usize, 12, 36, 48, 1024, 4096, 16_384] {
            let dispatches =
                chain(&shape, &planes, &fake_scratch(), tokens, &whole).expect("forms");
            assert_eq!(dispatches.len(), 1 + 27 * 11 + 1 + 2, "tokens {tokens}");
            // its parts, one after another, are the same dispatches in the same order
            for cuts in [vec![0, 1, 29], vec![0, 7, 8, 28, 29], (0..=29).collect()] {
                let mut parts = Vec::new();
                for cut in cuts.windows(2) {
                    parts.extend(
                        chain(&shape, &planes, &fake_scratch(), tokens, &(cut[0]..cut[1]))
                            .expect("forms"),
                    );
                }
                assert!(
                    parts.len() == dispatches.len()
                        && parts.iter().zip(&dispatches).all(|(a, b)| a.args == b.args
                            && a.kernel == b.kernel
                            && a.groups == b.groups
                            && a.beside == b.beside),
                    "{cuts:?}"
                );
            }
            let beside = dispatches.iter().filter(|d| d.beside).count();
            assert_eq!(beside, 27 * 3);
            let rotaries = dispatches
                .iter()
                .filter(|d| d.kernel == WhisperKernel::RotaryTable)
                .count();
            assert_eq!(rotaries, 54);
            let last = &dispatches[dispatches.len() - 1];
            let word = |d: &Dispatch, at: usize| {
                u32::from_le_bytes(d.args[at..at + 4].try_into().expect("word"))
            };
            // mm.2: n 5120, m tokens / 4, k 4608, ldx 4608, ldc 5120
            assert_eq!(
                (word(last, 0x28), word(last, 0x2c), word(last, 0x30)),
                (5120, (tokens / 4) as u32, 4608)
            );
            assert_eq!((word(last, 0x38), word(last, 0x3c)), (4608, 5120));
            // mm.2 stores half rows (ADR-0065 Amendment A), with its bias and no GELU
            assert_eq!(
                word(last, 0x40),
                crate::emitter::whisper_program::WHISPER_GEMM_HALF
            );
            let up = &dispatches[dispatches.len() - 2];
            assert_eq!((word(up, 0x38), word(up, 0x3c)), (4608, 4608));
        }
        assert!(chain(&shape, &planes, &fake_scratch(), 6, &whole).is_err());
        assert!(chain(&shape, &planes, &fake_scratch(), 0, &whole).is_err());
    }

    #[test]
    fn a_shape_the_programs_do_not_compute_is_refused() {
        let mut shape = tiny_shape();
        assert!(shape.admit().is_ok());
        shape.heads = 18; // heads of 64
        assert!(shape.admit().is_err());
        let mut shape = tiny_shape();
        shape.ffn = 4300;
        assert!(shape.admit().is_err());
        let mut shape = tiny_shape();
        shape.hidden = 1440; // 20 heads of 72, wider than the LayerNorm's row
        shape.heads = 20;
        assert!(shape.admit().is_err());
    }

    #[test]
    fn the_arenas_hold_every_plane() {
        let shape = tiny_shape();
        // 27 blocks of q, k, v padded to 1280, out 1152 x 1280, up and down, then the merger
        let planes = 1152 * 768
            + 27 * (3 * 1280 * 1152 + 1152 * 1280 + 2 * 4304 * 1152)
            + 4608 * 4608
            + 5120 * 4608;
        assert_eq!(weights_bytes(&shape), planes * 2);
        assert!(constants_bytes(&shape) >= 4 * (1152 + 27 * (6 * 1152 + 3 * 1280 + 4304)));
    }
}
