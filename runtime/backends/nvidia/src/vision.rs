// =============================================================================
// File: vision.rs
// Description: The Qwen3-VL vision tower on NVIDIA (ADR-0065, TF-P02-136): patch vectors in merge-group order through
//              the patch projection, the interpolated learned position table, 27 blocks of full attention with the
//              two-section vision rotary and a GELU MLP, the post LayerNorm and the 2 x 2 merger, into image rows kept
//              in a seat's region as half precision. Half-precision planes on the matrix unit, `f32` everywhere else.
// Example: let mut engine = NvidiaVisionEngine::from_tensors(&card, shape, &mut tensors, 1, 16_384)?; engine.encode_window(0, 8, 6, &patches)?;
// =============================================================================

//! **The graph** is `tenta_vision_tower::VisionTower::forward`'s, the CPU oracle: (1) the two temporal convolution
//! weights of the patch embedding are applied to the same 768 values and so are one weight, their sum, plus the patch
//! bias; (2) the learned `side x side` position table is interpolated to the patch grid (bilinear, aligned corners,
//! ggml's `f32` coordinates) and added, both in merge-group order; (3) per block: LayerNorm, the fused QKV product, the
//! rotary (a patch's grid row for the first half of the pairs, its column for the second), non-causal attention over
//! the whole window, the output product and the residual, LayerNorm, up, tanh-GELU, down and the residual; (4) the post
//! LayerNorm; four consecutive patches (one merge group) read as one `4 * hidden` row; `mm.0`, GELU, `mm.2`.
//!
//! **Numerics.** A weight is rounded once to half precision (BF16 and the Q8_0 reconstruction are exact in `f32`; a BF16
//! weight is exact in half unless it is below about 6e-5, where half has fewer bits, and the load refuses one above 65,504;
//! the patch weight is a sum of two). An activation entering a
//! product is rounded to half once; the products accumulate in `f32` over 16-column steps. The residual stream, the
//! LayerNorms, the rotary, the attention softmax and the GELU are `f32`; the attention operands are half. A row's bits
//! depend on its own window alone, never on the other windows of a seat. No bit identity with another engine is claimed;
//! the oracle is the CPU tower.
//!
//! **Head width.** The tower's heads are 72 wide; the attention kernel is cut for 80, so the query, key and value
//! planes carry a head at a stride of 80 with zero padding (the padding adds nothing to a score or an output).
//!
//! The seats, their region of image rows and a window's admission are [`crate::vision_region`]'s.

use std::sync::Arc;

use crate::driver::{Arg, Card, DeviceBuffer, DeviceView, Function, LoadedModule, Stream};
use crate::emitter::kernels::{
    encoder_attention::NO_RADIUS, encoder_flash, f16_gemm, vision_kernels, whisper_kernels,
};
use crate::engine::held;
use crate::engine::{EngineError, e, f, fail, load_kernel};
use crate::kernel::Target;
use crate::vision_region::{NvidiaVisionEngine, PATCH_MERGE, RegionRows, TowerFrame, TowerGraph};
use crate::weight_fill::{EngineCut, Pull, Pulled, WeightFill, WeightForm};

type R<T> = Result<T, EngineError>;

/// The padded width of an attention head in the query, key and value planes.
const HEAD_PADDED: usize = 80;
/// The most rows a seat's region may hold (ABI 37: an image region has at most this many positions).
pub const VISION_MAX_ROWS: usize = 4096;

/// **The geometry of a tower.**
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NvidiaVisionShape {
    /// `clip.vision.embedding_length` (1152).
    pub hidden: usize,
    /// `clip.vision.attention.head_count` (16).
    pub heads: usize,
    /// `clip.vision.feed_forward_length` (4304).
    pub ffn: usize,
    /// `clip.vision.block_count` (27).
    pub blocks: usize,
    /// Values of one patch vector (768).
    pub patch_values: usize,
    /// The side of the learned position table (48).
    pub position_side: usize,
    /// The width of an image row, the text model's hidden width (5120).
    pub projection: usize,
    /// The LayerNorm epsilon.
    pub epsilon: f32,
    /// The vision rotary's frequency base.
    pub rope_theta: f64,
    /// The most rows a seat's region holds (4,096: ABI 37's bound for an image region).
    pub max_rows: usize,
}

impl NvidiaVisionShape {
    /// The geometry a tower's resident metadata names.
    ///
    /// # Errors
    /// A merge or a patch this tower does not read.
    pub(crate) fn of(vision: &tenta_execution_artifact::VisionMetadata) -> R<Self> {
        if vision.spatial_merge as usize != PATCH_MERGE || vision.channels != 3 {
            return Err(EngineError(
                "the NVIDIA tower merges 2 x 2 patches of 3 channels".into(),
            ));
        }
        let width = |value: u32| value as usize;
        Ok(Self {
            hidden: width(vision.hidden),
            heads: width(vision.heads),
            ffn: width(vision.feed_forward),
            blocks: width(vision.blocks),
            patch_values: width(vision.patch_values()),
            position_side: width(vision.position_side),
            projection: width(vision.projection),
            epsilon: f32::from_bits(vision.epsilon_bits),
            rope_theta: f64::from(f32::from_bits(vision.rope_theta_bits)),
            max_rows: width(vision.max_rows),
        })
    }

    /// **The bytes of every weight buffer the cut allocates**, each as it is asked for: what the pricing word answers
    /// before a load, and the build's own count holds it to (`engine::held`).
    pub(crate) fn weight_sizes(&self) -> Vec<u64> {
        let (hidden, merged) = (self.hidden, PATCH_MERGE * PATCH_MERGE * self.hidden);
        let product = |rows: usize, columns: usize| {
            [
                f16_gemm::f16_tile_major_bytes(rows, columns) as u64,
                rows as u64 * 4,
            ]
        };
        let norm = [hidden as u64 * 4; 2];
        let block = [
            norm,
            product(3 * hidden, hidden),
            product(hidden, hidden),
            norm,
            product(self.ffn_padded(), hidden),
            product(hidden, self.ffn_padded()),
        ];
        let table = (self.position_side * self.position_side * hidden) as u64 * 4;
        product(hidden, self.patch_values)
            .into_iter()
            .chain([table])
            .chain((0..self.blocks).flat_map(|_| block.into_iter().flatten()))
            .chain(norm)
            .chain(product(merged, merged))
            .chain(product(self.projection, merged))
            .collect()
    }

    /// The channels of one head.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        match self.hidden.checked_div(self.heads) {
            Some(width) => width,
            None => 0,
        }
    }

    /// Admits a geometry the kernels compute: the head width a multiple of four and at most 80, the products' widths
    /// multiples of 32 (the feed-forward width is padded here), a table of at least two cells a side.
    ///
    /// # Errors
    /// [`EngineError`] for another geometry.
    pub fn admit(&self) -> R<()> {
        let head = self.head_dim();
        if self.heads == 0
            || self.blocks == 0
            || head == 0
            || self.hidden != head * self.heads
            || !head.is_multiple_of(4)
            || head > HEAD_PADDED
            || !self.hidden.is_multiple_of(32)
            || !self.patch_values.is_multiple_of(32)
            || self.ffn == 0
            || self.position_side < 2
            || self.projection == 0
            || self.max_rows == 0
            || self.max_rows > VISION_MAX_ROWS
            || !(self.epsilon.is_finite() && self.epsilon > 0.0)
            || !(self.rope_theta.is_finite() && self.rope_theta > 0.0)
        {
            return Err(EngineError(
                "a vision tower geometry the NVIDIA kernels do not compute".into(),
            ));
        }
        if !(PATCH_MERGE * PATCH_MERGE * self.hidden).is_multiple_of(32) {
            return Err(EngineError(
                "a merged width that is not a multiple of 32".into(),
            ));
        }
        Ok(())
    }

    /// The feed-forward width padded to the product's 32-column steps.
    #[must_use]
    pub const fn ffn_padded(&self) -> usize {
        self.ffn.div_ceil(32) * 32
    }

    /// What the tower takes in windows of up to `max_patches` patches, and leaves.
    #[must_use]
    pub(crate) const fn frame(&self, max_patches: usize) -> TowerFrame {
        TowerFrame {
            patch_values: self.patch_values,
            projection: self.projection,
            max_patches,
            max_side: max_patches,
            most_rows: self.max_rows,
            // the pool's: two of the largest images
            seat_rows: 2 * self.max_rows,
            breaks: false,
        }
    }

    /// The device bytes the window buffers take for windows of up to `max_patches` patches.
    #[must_use]
    pub fn scratch_bytes(&self, max_patches: usize) -> u64 {
        self.window_sizes(max_patches).into_iter().sum()
    }

    fn window_sizes(&self, max_patches: usize) -> [u64; WINDOW_BUFFERS] {
        window_buffer_sizes(
            self.hidden,
            self.heads,
            self.ffn,
            self.patch_values,
            max_patches,
        )
    }

    /// **The bytes of every step buffer the cut allocates but the region pool**: a window's buffers and its block table.
    pub(crate) fn step_sizes(&self, max_patches: usize) -> Vec<u64> {
        self.window_sizes(max_patches)
            .into_iter()
            .chain([self.frame(max_patches).table_bytes()])
            .collect()
    }
}

/// The buffers of a window ([`Scratch`]).
const WINDOW_BUFFERS: usize = 11;

/// **The device bytes of each window buffer of a tower of this geometry**, for windows of up to `max_patches` patches, in
/// [`Scratch`]'s order: the residual stream, the wide `f32` products, a product's half input, the activation's half
/// output, the query, key and value planes, their attention's output, and the per-patch position, grid and rotary records.
fn window_buffer_sizes(
    hidden: usize,
    heads: usize,
    ffn: usize,
    patch_values: usize,
    max_patches: usize,
) -> [u64; WINDOW_BUFFERS] {
    let n = max_patches as u64;
    let ffn_padded = ffn.div_ceil(32) * 32;
    let tile = n.min(WINDOW_TILE_CAPACITY as u64);
    let plane = n * (heads * HEAD_PADDED) as u64 * 2;
    let pairs = hidden.checked_div(heads).unwrap_or(0) / 4;
    [
        n * hidden as u64 * 4,
        tile * ffn_padded.max(3 * hidden).max(patch_values) as u64 * 4,
        tile * hidden.max(patch_values) as u64 * 2,
        tile * ffn_padded.max(hidden) as u64 * 2,
        plane,
        plane,
        plane,
        2 * plane,
        n * 24,
        n * 8,
        n * pairs as u64 * 8,
    ]
}

/// The device bytes [`window_buffer_sizes`] names together.
#[must_use]
pub fn scratch_bytes_for(
    hidden: usize,
    heads: usize,
    ffn: usize,
    patch_values: usize,
    max_patches: usize,
) -> u64 {
    window_buffer_sizes(hidden, heads, ffn, patch_values, max_patches)
        .into_iter()
        .sum()
}

/// The rows of a window each row-independent stage takes at a time.
const WINDOW_TILE_ROWS: usize = 4096;

/// A tile may take a short remainder (at most this many rows) so that no tile is short enough to leave the tiled product
/// for the small-batch one.
const TILE_SLACK_ROWS: usize = f16_gemm::F16W_MATVEC_MAX_TOKENS as usize;

/// `total` rows cut into tiles of `limit` rows, the last one taking a remainder of at most [`TILE_SLACK_ROWS`] rows (a
/// longer remainder is a tile of its own).
fn tiles(total: usize, limit: usize) -> Vec<(usize, usize)> {
    let full = total / limit;
    let rest = total % limit;
    if full == 0 {
        return vec![(0, total)];
    }
    let mut cut: Vec<(usize, usize)> = (0..full).map(|i| (i * limit, (i + 1) * limit)).collect();
    if rest > TILE_SLACK_ROWS {
        cut.push((full * limit, total));
    } else if let Some(last) = cut.last_mut() {
        last.1 = total;
    }
    cut
}

/// The most rows of a window one tile can hold: the limit and the remainder a tile may take, counted in patches (a
/// merged row is four).
const WINDOW_TILE_CAPACITY: usize = WINDOW_TILE_ROWS + PATCH_MERGE * PATCH_MERGE * TILE_SLACK_ROWS;

/// One tensor widened to `f32`: `rows` (the last GGUF dimension) of `columns` values (the product of the others).
pub struct VisionMatrix {
    pub rows: usize,
    pub columns: usize,
    pub values: Vec<f32>,
}

/// The patch projection's two temporal taps, summed into its one weight.
const PATCH_TAPS: [&str; 2] = ["v.patch_embd.weight", "v.patch_embd.weight.1"];

/// Where the tower's tensors come from, by their GGUF names (`v.blk.0.attn_qkv.weight`, `mm.0.weight`, ...).
pub trait VisionTensors {
    /// A matrix widened exactly to `f32`.
    ///
    /// # Errors
    /// A missing tensor or one of a storage the source does not read.
    fn matrix(&mut self, name: &str) -> R<VisionMatrix>;
    /// A vector (norms, biases) widened to `f32`.
    ///
    /// # Errors
    /// A missing tensor or one of a storage the source does not read.
    fn vector(&mut self, name: &str) -> R<Vec<f32>>;
}

/// `value` rounded to nearest-even half precision, or `None` for a value that is not finite or overflows a half.
#[must_use]
pub fn f16_bits(value: f32) -> Option<u16> {
    if !value.is_finite() {
        return None;
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0 {
        return Some(sign);
    }
    let e = exponent - 127 + 15;
    if e >= 31 {
        return None;
    }
    if e <= 0 {
        if e < -10 {
            return Some(sign);
        }
        let m = mantissa | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rest = m & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let rounded = half + u32::from(rest > halfway || (rest == halfway && half & 1 == 1));
        return Some(sign | rounded as u16);
    }
    let half = ((e as u32) << 10) | (mantissa >> 13);
    let rest = mantissa & 0x1fff;
    let rounded = half + u32::from(rest > 0x1000 || (rest == 0x1000 && half & 1 == 1));
    if rounded >= 0x7c00 {
        return None;
    }
    Some(sign | rounded as u16)
}

/// A product's weights on the device: tile-major half precision, the `f32` bias, the padded contraction and row counts.
pub(crate) struct ProductMat {
    pub(crate) w: DeviceBuffer,
    pub(crate) bias: DeviceBuffer,
    pub(crate) k: u32,
    pub(crate) n: u32,
}

/// A LayerNorm's gain and bias.
pub(crate) struct Norm {
    pub(crate) gain: DeviceBuffer,
    pub(crate) bias: DeviceBuffer,
}

struct Block {
    ln1: Norm,
    qkv: ProductMat,
    out: ProductMat,
    ln2: Norm,
    up: ProductMat,
    down: ProductMat,
}

/// **The products of half-precision weights** with half-precision rows, a small batch by the program of its size.
pub(crate) struct HalfProducts {
    product: Function,
    matvec: [Function; 3],
}

impl HalfProducts {
    pub(crate) fn load(card: &Arc<Card>, keep: &mut Vec<Arc<LoadedModule>>) -> R<Self> {
        let t: Target = crate::engine::target_of(card)?;
        let (stages, blocks_per_sm) = f16_gemm::f16_gemm_stages_for(card.info().compute_capability);
        Ok(Self {
            product: load_kernel(
                card,
                e(f16_gemm::f16_gemm_variant(t, stages, blocks_per_sm))?,
                keep,
            )?,
            matvec: [
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(t, 1))?, keep)?,
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(t, 2))?, keep)?,
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(t, 4))?, keep)?,
            ],
        })
    }

    /// The product of `rows` rows of `x` with `w`'s `[columns, outputs]` tiles into `out` as `flags` say; `bias` is read
    /// under [`f16_gemm::FLAG_BIAS`] alone.
    pub(crate) fn launch(
        &self,
        stream: &Stream,
        [x, w, bias, out]: [Arg<'_>; 4],
        [columns, outputs, rows]: [u32; 3],
        flags: u32,
    ) -> R<()> {
        let args = [
            w,
            x,
            bias,
            out,
            Arg::U32(columns),
            Arg::U32(outputs),
            Arg::U32(rows),
            Arg::U32(flags),
            Arg::U32(outputs),
            Arg::U32(0),
        ];
        if let Some((groups, g)) = f16_gemm::f16_matvec_launch_config(columns, outputs, rows) {
            self.matvec[groups.trailing_zeros() as usize].launch(
                g.grid,
                g.block,
                0,
                &args,
                Some(stream),
            )?;
        } else {
            let g =
                f16_gemm::f16_gemm_launch_config(columns, outputs, rows).ok_or("product launch")?;
            self.product
                .launch(g.grid, g.block, 0, &args, Some(stream))?;
        }
        Ok(())
    }
}

struct Kernels {
    _modules: Vec<Arc<LoadedModule>>,
    products: HalfProducts,
    to_half: Function,
    layer_norm_half: Function,
    pos_add: Function,
    rotary_split: Function,
    flash: Function,
    compact: Function,
    gelu: Function,
    scatter: Function,
}

/// The device buffers of one window, cut for windows of `max_patches` patches.
struct Scratch {
    /// The residual stream: `[patch][hidden]`, `f32`.
    x: DeviceBuffer,
    /// The wide `f32` products: the fused QKV, the feed-forward's up, the merger's `mm.0`, the patch input.
    big: DeviceBuffer,
    /// A product's half-precision input, one row tile.
    half: DeviceBuffer,
    /// The activation's half-precision output, one row tile.
    activated: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    /// The attention output, `f32`, at the padded head stride.
    attended: DeviceBuffer,
    /// A patch's bilinear position record: 24 bytes.
    pos_coords: DeviceBuffer,
    /// A patch's grid row and column.
    grid_coords: DeviceBuffer,
    /// The rotary's `(cos, sin)` by position and pair.
    cs: DeviceBuffer,
}

/// **The Qwen3-VL tower's graph on one card.**
struct QwenGraph {
    shape: NvidiaVisionShape,
    kernels: Kernels,
    patch: ProductMat,
    positions: DeviceBuffer,
    blocks: Vec<Block>,
    post_ln: Norm,
    merger_up: ProductMat,
    merger_down: ProductMat,
    scratch: Scratch,
}

/// **`bytes` of zeros written at the cut** into `buffer` from `at`: a padding the fill never names.
pub(crate) fn zeros_at(buffer: &DeviceBuffer, at: usize, bytes: usize) -> R<()> {
    if bytes == 0 {
        return Ok(());
    }
    buffer
        .alias(at, bytes)
        .and_then(|window| window.write(&vec![0_u8; bytes]))
        .map_err(|error| EngineError(format!("a padding written at the cut: {error}")))
}

/// **A vector cut**: `values` `f32` values named in `fill` at `at` of `buffer` (their length is the fill's to hold).
pub(crate) fn vector_at(
    fill: &mut WeightFill,
    name: &str,
    buffer: &DeviceBuffer,
    at: usize,
    values: usize,
) -> R<()> {
    fill.name(
        name,
        buffer,
        (at * 4, values * 4),
        (WeightForm::Copy, Pull::F32s),
    )
}

/// **A norm cut**: its gain and its bias, `width` values each, allocated unwritten and named in `fill`.
pub(crate) fn norm_cut(
    card: &Arc<Card>,
    fill: &mut WeightFill,
    prefix: &str,
    width: usize,
) -> R<Norm> {
    let (gain, bias) = (
        held::weight_of(card, width * 4)?,
        held::weight_of(card, width * 4)?,
    );
    vector_at(fill, &format!("{prefix}.weight"), &gain, 0, width)?;
    vector_at(fill, &format!("{prefix}.bias"), &bias, 0, width)?;
    Ok(Norm { gain, bias })
}

/// **A table cut**: an `f32` matrix of `rows` by `columns` kept as its values, allocated unwritten and named in `fill`.
pub(crate) fn table_cut(
    card: &Arc<Card>,
    fill: &mut WeightFill,
    name: &str,
    rows: usize,
    columns: usize,
) -> R<DeviceBuffer> {
    let bytes = rows * columns * 4;
    let table = held::weight_of(card, bytes)?;
    fill.name(
        name,
        &table,
        (0, bytes),
        (
            WeightForm::F32Rows {
                rows: u32::try_from(rows).map_err(fail)?,
                columns: u32::try_from(columns).map_err(fail)?,
            },
            Pull::F32Matrix,
        ),
    )?;
    Ok(table)
}

/// **A product cut** of the parts `parts` stacked in order, each `rows` rows of `columns` (`f32` in the file) with its
/// bias or zeros: their half-precision tiles padded to `padded_rows` rows of `padded_columns` (stacked parts are
/// padded by neither, and their rows are whole tiles), the bias padded with zeros, all allocated unwritten and named in
/// `fill`; the zeros are written at the cut.
pub(crate) fn product_cut(
    card: &Arc<Card>,
    fill: &mut WeightFill,
    parts: &[(&str, Option<&str>)],
    (rows, columns): (usize, usize),
    (padded_rows, padded_columns): (usize, usize),
) -> R<ProductMat> {
    let stacked = parts.len() > 1;
    if !padded_columns.is_multiple_of(32)
        || padded_columns < columns
        || padded_rows < rows
        || parts.is_empty()
        || (stacked
            && (padded_rows != rows || padded_columns != columns || !rows.is_multiple_of(16)))
    {
        return Err(EngineError(format!(
            "{}: {} parts of {rows} by {columns} padded to {padded_rows} by {padded_columns}",
            parts.first().map_or("a product", |(weight, _)| weight),
            parts.len()
        )));
    }
    let part_bytes = f16_gemm::f16_tile_major_bytes(padded_rows, padded_columns);
    let narrow = |value: usize| u32::try_from(value).map_err(fail);
    let form = (
        WeightForm::F16Tiles {
            rows: narrow(rows)?,
            padded_rows: narrow(padded_rows)?,
            k: narrow(padded_columns)?,
            columns: narrow(columns)?,
        },
        Pull::F32Matrix,
    );
    let w = held::weight_of(card, part_bytes * parts.len())?;
    let bias = held::weight_of(card, padded_rows * parts.len() * 4)?;
    for (index, (weight, part_bias)) in parts.iter().enumerate() {
        fill.name(weight, &w, (index * part_bytes, part_bytes), form)?;
        let at = index * padded_rows;
        match part_bias {
            Some(name) => {
                vector_at(fill, name, &bias, at, rows)?;
                zeros_at(&bias, (at + rows) * 4, (padded_rows - rows) * 4)?;
            }
            None => zeros_at(&bias, at * 4, padded_rows * 4)?,
        }
    }
    Ok(ProductMat {
        w,
        bias,
        k: narrow(padded_columns)?,
        n: narrow(padded_rows * parts.len())?,
    })
}

/// **What a tower's tensors answer for a tensor the fill pulls**: an `f32` matrix or an `f32` vector's bytes.
///
/// # Errors
/// What the source refuses, or a pull of another kind.
/// **One tower tensor read whole as its destination pulls it**, the patch projection the sum of its two taps.
pub(crate) fn tower_pull(source: &mut dyn VisionTensors, name: &str, pull: Pull) -> R<Pulled> {
    if name != PATCH_TAPS[0] {
        return pull_tensor(source, name, pull);
    }
    let [first, second] = PATCH_TAPS.map(|tap| source.matrix(tap));
    let (first, second) = (first?, second?);
    if second.rows != first.rows || second.columns != first.columns {
        return Err(EngineError(
            "the patch projection's two taps are not one shape".into(),
        ));
    }
    Ok(Pulled::Floats {
        values: first
            .values
            .iter()
            .zip(&second.values)
            .map(|(a, b)| a + b)
            .collect(),
        rows: first.rows,
        columns: first.columns,
    })
}

pub(crate) fn pull_tensor(source: &mut dyn VisionTensors, name: &str, pull: Pull) -> R<Pulled> {
    match pull {
        Pull::F32Matrix => {
            let m = source.matrix(name)?;
            Ok(Pulled::Floats {
                values: m.values,
                rows: m.rows,
                columns: m.columns,
            })
        }
        Pull::F32s => Ok(Pulled::Bytes(f32_bytes(&source.vector(name)?))),
        other => Err(EngineError(format!(
            "{name}: a tower's tensors hold no {other:?}"
        ))),
    }
}

pub(crate) fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The product `{prefix}.weight` with its bias `{prefix}.bias`, cut.
fn matrix_of(
    card: &Arc<Card>,
    fill: &mut WeightFill,
    prefix: &str,
    inputs: usize,
    outputs: usize,
    padded_outputs: usize,
    padded_inputs: usize,
) -> R<ProductMat> {
    product_cut(
        card,
        fill,
        &[(&format!("{prefix}.weight"), Some(&format!("{prefix}.bias")))],
        (outputs, inputs),
        (padded_outputs, padded_inputs),
    )
}

/// ggml's aligned-corners source coordinate of destination index `i` (of `destination`) in a table of `source` cells: the
/// lower cell, the upper cell and the fraction between them, in `f32`.
fn axis_coordinate(i: usize, destination: usize, source: usize) -> (u32, u32, f32) {
    let factor = if destination > 1 && source > 1 {
        (destination - 1) as f32 / (source - 1) as f32
    } else {
        destination as f32 / source as f32
    };
    let x = i as f32 / factor;
    let floor = x.floor();
    let last = source.saturating_sub(1);
    let x0 = if floor <= 0.0 {
        0
    } else {
        (floor as usize).min(last)
    };
    let x1 = (x0 + 1).min(last);
    let fraction = (x - x0 as f32).clamp(0.0, 1.0);
    (x0 as u32, x1 as u32, fraction)
}

/// The grid `(row, column)` of patch `index` in merge-group order, for a grid `grid_w` patches wide.
const fn merge_group_cell(index: usize, grid_w: usize) -> (usize, usize) {
    let cells_per_row = grid_w / PATCH_MERGE;
    let cell = index / (PATCH_MERGE * PATCH_MERGE);
    let within = index % (PATCH_MERGE * PATCH_MERGE);
    (
        (cell / cells_per_row) * PATCH_MERGE + within / PATCH_MERGE,
        (cell % cells_per_row) * PATCH_MERGE + within % PATCH_MERGE,
    )
}

fn u32s(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

impl NvidiaVisionEngine {
    /// Loads the tower of `source` onto `card` for `seats` seats and windows of at most `max_patches` patches.
    ///
    /// # Errors
    /// A geometry the kernels do not compute, a tensor missing, of another width or holding a value half precision cannot
    /// hold, or a driver refusal.
    #[allow(clippy::too_many_lines)]
    pub fn from_tensors(
        card: &Arc<Card>,
        shape: NvidiaVisionShape,
        source: &mut dyn VisionTensors,
        seats: usize,
        max_patches: usize,
        pool_blocks: usize,
    ) -> R<Self> {
        Self::cut(card, shape, seats, max_patches, pool_blocks)?
            .filled_with(&mut |name, pull| tower_pull(source, name, pull))
    }

    /// **The tower cut, for its weights to be placed as they arrive** ([`EngineCut`]): what [`Self::from_tensors`] builds
    /// before a tensor is read; its shapes are the tower's own.
    ///
    /// # Errors
    /// As [`Self::from_tensors`], but for what the tensors' values refuse.
    pub(crate) fn cut(
        card: &Arc<Card>,
        shape: NvidiaVisionShape,
        seats: usize,
        max_patches: usize,
        pool_blocks: usize,
    ) -> R<EngineCut<Self>> {
        shape.admit()?;
        if max_patches == 0 || max_patches > shape.max_rows * PATCH_MERGE * PATCH_MERGE {
            return Err(EngineError("windows the tower does not hold".into()));
        }
        Self::cut_of(
            card,
            shape.frame(max_patches),
            (seats, pool_blocks),
            |fill| QwenGraph::cut(card, fill, shape, max_patches),
        )
    }
}

impl QwenGraph {
    /// The weights allocated and named in `fill`, then the buffers of windows of up to `max_patches` patches.
    #[allow(clippy::too_many_lines)]
    fn cut(
        card: &Arc<Card>,
        fill: &mut WeightFill,
        shape: NvidiaVisionShape,
        max_patches: usize,
    ) -> R<Self> {
        let t: Target = crate::engine::target_of(card)?;
        let mut keep = Vec::new();
        let kernels = Kernels {
            products: HalfProducts::load(card, &mut keep)?,
            to_half: load_kernel(card, e(encoder_flash::f32_to_f16_rows(t))?, &mut keep)?,
            layer_norm_half: load_kernel(
                card,
                e(whisper_kernels::layer_norm_f32(t, true))?,
                &mut keep,
            )?,
            pos_add: load_kernel(card, e(vision_kernels::pos_add_f32(t))?, &mut keep)?,
            rotary_split: load_kernel(card, e(vision_kernels::rotary_split_f16(t))?, &mut keep)?,
            flash: load_kernel(
                card,
                e(encoder_flash::encoder_flash_attention_f16(
                    t,
                    HEAD_PADDED as u32,
                ))?,
                &mut keep,
            )?,
            compact: load_kernel(card, e(vision_kernels::compact_f16(t))?, &mut keep)?,
            gelu: load_kernel(card, e(vision_kernels::gelu_tanh_f16(t))?, &mut keep)?,
            scatter: load_kernel(card, e(vision_kernels::region_scatter_f16(t))?, &mut keep)?,
            _modules: keep,
        };
        let (hidden, ffn, ffn_padded) = (shape.hidden, shape.ffn, shape.ffn_padded());
        let merged = PATCH_MERGE * PATCH_MERGE * hidden;

        // the patch projection: the two temporal taps share one input, so the weight is their sum (taken in the pull)
        let patch = product_cut(
            card,
            fill,
            &[(PATCH_TAPS[0], Some("v.patch_embd.bias"))],
            (hidden, shape.patch_values),
            (hidden, shape.patch_values),
        )?;
        let positions = table_cut(
            card,
            fill,
            "v.position_embd.weight",
            shape.position_side * shape.position_side,
            hidden,
        )?;

        let mut blocks = Vec::with_capacity(shape.blocks);
        for l in 0..shape.blocks {
            let p = format!("v.blk.{l}");
            blocks.push(Block {
                ln1: norm_cut(card, fill, &format!("{p}.ln1"), hidden)?,
                qkv: matrix_of(
                    card,
                    fill,
                    &format!("{p}.attn_qkv"),
                    hidden,
                    3 * hidden,
                    3 * hidden,
                    hidden,
                )?,
                out: matrix_of(
                    card,
                    fill,
                    &format!("{p}.attn_out"),
                    hidden,
                    hidden,
                    hidden,
                    hidden,
                )?,
                ln2: norm_cut(card, fill, &format!("{p}.ln2"), hidden)?,
                up: matrix_of(
                    card,
                    fill,
                    &format!("{p}.ffn_up"),
                    hidden,
                    ffn,
                    ffn_padded,
                    hidden,
                )?,
                down: matrix_of(
                    card,
                    fill,
                    &format!("{p}.ffn_down"),
                    ffn,
                    hidden,
                    hidden,
                    ffn_padded,
                )?,
            });
        }
        let post_ln = norm_cut(card, fill, "v.post_ln", hidden)?;
        let merger_up = matrix_of(card, fill, "mm.0", merged, merged, merged, merged)?;
        let merger_down = matrix_of(
            card,
            fill,
            "mm.2",
            merged,
            shape.projection,
            shape.projection,
            merged,
        )?;

        // (the list the pricing word answers from)
        let [
            x,
            big,
            half,
            activated,
            q,
            k,
            v,
            attended,
            pos_coords,
            grid_coords,
            cs,
        ] = shape.window_sizes(max_patches);
        let zeros = |bytes: u64| held::step_zeros(card, usize::try_from(bytes).map_err(fail)?);
        let scratch = Scratch {
            x: zeros(x)?,
            big: zeros(big)?,
            half: zeros(half)?,
            activated: zeros(activated)?,
            q: zeros(q)?,
            k: zeros(k)?,
            v: zeros(v)?,
            attended: zeros(attended)?,
            pos_coords: zeros(pos_coords)?,
            grid_coords: zeros(grid_coords)?,
            cs: zeros(cs)?,
        };
        Ok(Self {
            shape,
            kernels,
            patch,
            positions,
            blocks,
            post_ln,
            merger_up,
            merger_down,
            scratch,
        })
    }

    fn convert(&self, stream: &Stream, input: Arg<'_>, output: Arg<'_>, count: u32) -> R<()> {
        let c = encoder_flash::convert_launch_config(count).ok_or("convert launch")?;
        self.kernels.to_half.launch(
            c.grid,
            c.block,
            0,
            &[input, output, Arg::U32(count)],
            Some(stream),
        )?;
        Ok(())
    }

    /// The product of `rows` rows of `x` (half precision, `w.k` columns) with `w` and its bias, into `out` as the flags say.
    fn gemm(
        &self,
        stream: &Stream,
        x: Arg<'_>,
        w: &ProductMat,
        out: Arg<'_>,
        rows: u32,
        flags: u32,
    ) -> R<()> {
        self.kernels.products.launch(
            stream,
            [x, Arg::Ptr(&w.w), Arg::Ptr(&w.bias), out],
            [w.k, w.n, rows],
            flags | f16_gemm::FLAG_BIAS,
        )
    }

    fn layer_norm_half(
        &self,
        stream: &Stream,
        x: Arg<'_>,
        n: &Norm,
        y: Arg<'_>,
        rows: u32,
    ) -> R<()> {
        let c = whisper_kernels::layer_norm_launch_config(rows).ok_or("layer norm launch")?;
        self.kernels.layer_norm_half.launch(
            c.grid,
            c.block,
            0,
            &[
                x,
                Arg::Ptr(&n.gain),
                Arg::Ptr(&n.bias),
                y,
                Arg::U32(u32::try_from(self.shape.hidden).map_err(fail)?),
                f(self.shape.epsilon),
            ],
            Some(stream),
        )?;
        Ok(())
    }

    /// Uploads a window's per-patch position records and the rotary table.
    fn upload_window_tables(&self, grid_w: usize, grid_h: usize) -> R<()> {
        let n = grid_w * grid_h;
        let side = self.shape.position_side;
        let rows_axis: Vec<_> = (0..grid_h)
            .map(|i| axis_coordinate(i, grid_h, side))
            .collect();
        let columns_axis: Vec<_> = (0..grid_w)
            .map(|i| axis_coordinate(i, grid_w, side))
            .collect();
        let mut records = Vec::with_capacity(n * 24);
        let mut grid = Vec::with_capacity(n * 2);
        for index in 0..n {
            let (row, column) = merge_group_cell(index, grid_w);
            let (y0, y1, dy) = rows_axis[row];
            let (x0, x1, dx) = columns_axis[column];
            for word in [y0, y1, x0, x1, dy.to_bits(), dx.to_bits()] {
                records.extend_from_slice(&word.to_le_bytes());
            }
            grid.extend_from_slice(&[row as u32, column as u32]);
        }
        self.scratch.pos_coords.write(&records).map_err(fail)?;
        self.scratch.grid_coords.write(&u32s(&grid)).map_err(fail)?;
        let head_dim = self.shape.head_dim();
        let (pairs, half) = (head_dim / 4, (head_dim / 2) as f64);
        let longest = grid_w.max(grid_h);
        let mut table = Vec::with_capacity(longest * pairs * 8);
        for position in 0..longest {
            for pair in 0..pairs {
                let angle = position as f64 * self.shape.rope_theta.powf(-2.0 * pair as f64 / half);
                let (sin, cos) = angle.sin_cos();
                table.extend_from_slice(&(cos as f32).to_le_bytes());
                table.extend_from_slice(&(sin as f32).to_le_bytes());
            }
        }
        self.scratch.cs.write(&table).map_err(fail)?;
        Ok(())
    }

    /// The rows of the stream from patch `first` to `end`.
    fn stream_rows(&self, first: usize, end: usize) -> R<DeviceView<'_>> {
        let bytes = self.shape.hidden * 4;
        self.scratch
            .x
            .view(first * bytes, (end - first) * bytes)
            .map_err(fail)
    }

    fn gelu_to_half(&self, stream: &Stream, input: Arg<'_>, output: Arg<'_>, count: u32) -> R<()> {
        let c = vision_kernels::elements_launch_config(count).ok_or("gelu launch")?;
        self.kernels.gelu.launch(
            c.grid,
            c.block,
            0,
            &[input, output, Arg::U32(count)],
            Some(stream),
        )?;
        Ok(())
    }
}

impl TowerGraph for QwenGraph {
    fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// The patch projection and the interpolated position table.
    fn start(&self, stream: &Stream, [grid_w, grid_h]: [usize; 2], patches: &[f32]) -> R<()> {
        let (s, shape) = (&self.scratch, &self.shape);
        let n = u32::try_from(grid_w * grid_h).map_err(fail)?;
        let hidden = shape.hidden as u32;
        if shape.projection * 2 > PATCH_MERGE * PATCH_MERGE * shape.hidden * 4 {
            return Err("merged rows outgrow the stream".into());
        }
        self.upload_window_tables(grid_w, grid_h)?;
        for (first, end) in tiles(n as usize, WINDOW_TILE_ROWS) {
            let rows = (end - first) as u32;
            let values = shape.patch_values;
            s.big
                .write(&f32_bytes(&patches[first * values..end * values]))
                .map_err(fail)?;
            self.convert(
                stream,
                Arg::Ptr(&s.big),
                Arg::Ptr(&s.half),
                rows * values as u32,
            )?;
            let out = self.stream_rows(first, end)?;
            self.gemm(
                stream,
                Arg::Ptr(&s.half),
                &self.patch,
                Arg::View(&out),
                rows,
                0,
            )?;
        }
        let c = vision_kernels::pos_add_launch_config(n, hidden).ok_or("position launch")?;
        self.kernels.pos_add.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&s.x),
                Arg::Ptr(&self.positions),
                Arg::Ptr(&s.pos_coords),
                Arg::U32(hidden),
                Arg::U32(shape.position_side as u32),
            ],
            Some(stream),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn block(&self, stream: &Stream, [grid_w, grid_h]: [usize; 2], at: usize) -> R<()> {
        let (s, shape) = (&self.scratch, &self.shape);
        let block = &self.blocks[at];
        let n = u32::try_from(grid_w * grid_h).map_err(fail)?;
        let heads = shape.heads as u32;
        let (head_dim, padded) = (shape.head_dim() as u32, HEAD_PADDED as u32);
        let tile_rows = tiles(n as usize, WINDOW_TILE_ROWS);
        let plane_bytes = shape.heads * HEAD_PADDED * 2;
        let attended_bytes = shape.heads * HEAD_PADDED * 4;
        for &(first, end) in &tile_rows {
            let rows = (end - first) as u32;
            let stream_rows = self.stream_rows(first, end)?;
            self.layer_norm_half(
                stream,
                Arg::View(&stream_rows),
                &block.ln1,
                Arg::Ptr(&s.half),
                rows,
            )?;
            self.gemm(
                stream,
                Arg::Ptr(&s.half),
                &block.qkv,
                Arg::Ptr(&s.big),
                rows,
                0,
            )?;
            let split_total = rows * heads * padded;
            let coords = s
                .grid_coords
                .view(first * 8, rows as usize * 8)
                .map_err(fail)?;
            let span = rows as usize * plane_bytes;
            let q = s.q.view(first * plane_bytes, span).map_err(fail)?;
            let k = s.k.view(first * plane_bytes, span).map_err(fail)?;
            let v = s.v.view(first * plane_bytes, span).map_err(fail)?;
            let c = vision_kernels::elements_launch_config(split_total).ok_or("split launch")?;
            self.kernels.rotary_split.launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&s.big),
                    Arg::Ptr(&s.cs),
                    Arg::View(&coords),
                    Arg::View(&q),
                    Arg::View(&k),
                    Arg::View(&v),
                    Arg::U32(split_total),
                    Arg::U32(heads),
                    Arg::U32(head_dim),
                    Arg::U32(padded),
                ],
                Some(stream),
            )?;
        }
        let a = encoder_flash::flash_launch_config(n, heads).ok_or("flash launch")?;
        self.kernels.flash.launch(
            a.grid,
            a.block,
            0,
            &[
                Arg::Ptr(&s.q),
                Arg::Ptr(&s.k),
                Arg::Ptr(&s.v),
                Arg::Ptr(&s.attended),
                Arg::U32(n),
                Arg::U32(heads),
                Arg::U32(heads),
                Arg::U32(0),
                Arg::U32(NO_RADIUS),
                f(1.0 / (head_dim as f32).sqrt()),
                Arg::U32(0),
            ],
            Some(stream),
        )?;
        for &(first, end) in &tile_rows {
            let rows = (end - first) as u32;
            let compact_total = rows * heads * head_dim;
            let attended = s
                .attended
                .view(first * attended_bytes, rows as usize * attended_bytes)
                .map_err(fail)?;
            let c =
                vision_kernels::elements_launch_config(compact_total).ok_or("compact launch")?;
            self.kernels.compact.launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::View(&attended),
                    Arg::Ptr(&s.half),
                    Arg::U32(compact_total),
                    Arg::U32(heads),
                    Arg::U32(head_dim),
                    Arg::U32(padded),
                ],
                Some(stream),
            )?;
            let stream_rows = self.stream_rows(first, end)?;
            self.gemm(
                stream,
                Arg::Ptr(&s.half),
                &block.out,
                Arg::View(&stream_rows),
                rows,
                f16_gemm::FLAG_ACCUMULATE,
            )?;
        }
        for &(first, end) in &tile_rows {
            let rows = (end - first) as u32;
            let stream_rows = self.stream_rows(first, end)?;
            self.layer_norm_half(
                stream,
                Arg::View(&stream_rows),
                &block.ln2,
                Arg::Ptr(&s.half),
                rows,
            )?;
            self.gemm(
                stream,
                Arg::Ptr(&s.half),
                &block.up,
                Arg::Ptr(&s.big),
                rows,
                0,
            )?;
            self.gelu_to_half(
                stream,
                Arg::Ptr(&s.big),
                Arg::Ptr(&s.activated),
                rows * shape.ffn_padded() as u32,
            )?;
            self.gemm(
                stream,
                Arg::Ptr(&s.activated),
                &block.down,
                Arg::View(&stream_rows),
                rows,
                f16_gemm::FLAG_ACCUMULATE,
            )?;
        }
        Ok(())
    }

    /// The post LayerNorm, then four consecutive patches read as one row; the merged rows are produced at the front of
    /// the residual stream, below the rows still to be read, and laid into the seat's blocks by one scatter.
    fn land(
        &self,
        stream: &Stream,
        [grid_w, grid_h]: [usize; 2],
        region: &RegionRows<'_>,
    ) -> R<()> {
        let (s, shape) = (&self.scratch, &self.shape);
        let group = PATCH_MERGE * PATCH_MERGE;
        let merged_rows = grid_w * grid_h / group;
        let row_bytes = shape.projection * 2;
        for (first, end) in tiles(merged_rows, WINDOW_TILE_ROWS / group) {
            let rows = (end - first) as u32;
            let stream_rows = self.stream_rows(first * group, end * group)?;
            self.layer_norm_half(
                stream,
                Arg::View(&stream_rows),
                &self.post_ln,
                Arg::Ptr(&s.half),
                rows * group as u32,
            )?;
            self.gemm(
                stream,
                Arg::Ptr(&s.half),
                &self.merger_up,
                Arg::Ptr(&s.big),
                rows,
                0,
            )?;
            self.gelu_to_half(
                stream,
                Arg::Ptr(&s.big),
                Arg::Ptr(&s.activated),
                rows * self.merger_up.n,
            )?;
            let produced =
                s.x.view(first * row_bytes, rows as usize * row_bytes)
                    .map_err(fail)?;
            self.gemm(
                stream,
                Arg::Ptr(&s.activated),
                &self.merger_down,
                Arg::View(&produced),
                rows,
                f16_gemm::FLAG_HALF_OUT,
            )?;
        }
        let width = shape.projection as u32;
        let total = u32::try_from(merged_rows).map_err(fail)? * width;
        let c = vision_kernels::elements_launch_config(total).ok_or("scatter launch")?;
        self.kernels.scatter.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&s.x),
                Arg::Ptr(region.pool),
                Arg::Ptr(region.table),
                Arg::U32(region.first),
                Arg::U32(total),
                Arg::U32(width),
            ],
            Some(stream),
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_conversion_rounds_to_nearest_even_and_refuses_overflow() {
        assert_eq!(f16_bits(1.0), Some(0x3c00));
        assert_eq!(f16_bits(-2.0), Some(0xc000));
        assert_eq!(f16_bits(65504.0), Some(0x7bff));
        assert_eq!(f16_bits(65520.0), None);
        assert_eq!(f16_bits(f32::NAN), None);
        // 1 + 2^-11 is the halfway point between 1 and 1 + 2^-10: ties to even keeps 1
        assert_eq!(f16_bits(1.0 + 2.0_f32.powi(-11)), Some(0x3c00));
        assert_eq!(f16_bits(1.0 + 3.0 * 2.0_f32.powi(-11)), Some(0x3c02));
        // the smallest subnormal and the halfway point under it
        assert_eq!(f16_bits(2.0_f32.powi(-24)), Some(0x0001));
        assert_eq!(f16_bits(2.0_f32.powi(-25)), Some(0x0000));
        assert_eq!(f16_bits(1.5 * 2.0_f32.powi(-25)), Some(0x0001));
        assert_eq!(f16_bits(-0.0), Some(0x8000));
    }

    #[test]
    fn merge_group_order_is_four_patches_a_cell() {
        // a grid 4 wide: cell 0 is rows 0-1 x columns 0-1, cell 1 is rows 0-1 x columns 2-3, cell 2 starts row 2
        assert_eq!(merge_group_cell(0, 4), (0, 0));
        assert_eq!(merge_group_cell(1, 4), (0, 1));
        assert_eq!(merge_group_cell(2, 4), (1, 0));
        assert_eq!(merge_group_cell(3, 4), (1, 1));
        assert_eq!(merge_group_cell(4, 4), (0, 2));
        assert_eq!(merge_group_cell(8, 4), (2, 0));
    }

    #[test]
    fn the_table_coordinate_is_the_identity_at_the_tables_own_size() {
        for i in 0..48 {
            assert_eq!(
                axis_coordinate(i, 48, 48),
                (i as u32, (i as u32 + 1).min(47), 0.0)
            );
        }
        // upscaling a table of 48 to a grid of 8: the ends land on the table's ends
        assert_eq!(axis_coordinate(0, 8, 48).0, 0);
        let (x0, x1, dx) = axis_coordinate(7, 8, 48);
        assert_eq!((x0, x1), (47, 47));
        assert_eq!(dx, 0.0);
    }
}
