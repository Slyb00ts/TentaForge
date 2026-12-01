// =============================================================================
// File: graph_conv_mma.rs
// Description: The graph Conv as an implicit GEMM on the matrix unit: every input value an output pixel reads and every
//              weight of a filter is carried as two `f16` terms (the rounded value and the rounded remainder) as it is
//              staged; `mma.m16n8k16` multiplies the terms and sums in `f32`, the bias added last in `f32`.
// Example: graph_conv_mma::conv_mma(Target::Sm86, None)?
// =============================================================================

//! **Definition.** Every operand `v` (an input value, a weight) is carried as two binary16 terms: `hi = rn16(v)` and
//! `lo = rn16(v - hi)` (round to nearest even, `hi` clamped to the binary16 range first so a large value does not overflow; a padding tap and a position
//! past `K` are an exact zero). For a Conv of one group, with `k = (c, i, j)` running over `C * kh * kw` in the weights' own
//! order (channel, kernel row, kernel column), an output is
//! `bias[m] + sum_k (x_lo * w_hi + x_hi * w_lo + x_hi * w_hi)` where every product of two binary16 values is exact in `f32`
//! and **each 16-step of `k` is three `mma.m16n8k16` instructions in that order into one `f32` accumulator, steps ascending**;
//! the term `x_lo * w_lo` is dropped. The pair holds an operand to 2^-22 of its value where `|v| >= 1/8` and to 2^-25 absolute
//! below (the remainder is then a binary16 subnormal: a weight of 0.01 is held to about 2^-18), against 2^-11 for one
//! rounding: the answers sit near the exact `f32` kernels' own summation noise, where a single rounding moves a thresholded
//! detector's box or a recognised character. A value beyond about 131,000 overflows the remainder into a NaN (the `f32` kernels stay finite
//! and right), and an infinity becomes a NaN, not an infinity. The bias is added after the last step with
//! a plain `f32` add (none when the Conv has no bias). An output is a function of its own pixel row and filter alone (no
//! split of `k`, no atomic, no tile-dependent order), so its bits do not depend on the batch, the grid or the seats: only the
//! unit's own summation inside one instruction is architecture-defined (hence the per-architecture goldens).
//!
//! **Layout.** A block of 128 threads computes 64 pixels by 64 filters in stages of 32 `k`: each thread loads 16 input and
//! 16 weight values, rounds them into the two terms in shared memory (four tiles, rows of 20 words against bank conflicts),
//! then four warps of 32 pixels by 32 filters run 24 `mma` per 16 `k`. The loads of the next stage are in flight while the
//! products of this one run. Dilated, strided and padded Convs take the same kernel: a tap's position is computed from the
//! output pixel and the tap.

use super::graph_program::{CONV_WORDS, ChainStep, emit_chain_steps};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, Target};

/// Threads of one block.
pub const CONV_MMA_BLOCK: u32 = 128;
/// Pixels one block computes.
pub const CONV_MMA_PIXELS: u64 = 64;
/// Filters one block computes.
pub const CONV_MMA_FILTERS: u64 = 64;
const STAGE_K: u32 = 32;
const ROW_WORDS: u32 = 20;
const ROW_BYTES: u32 = ROW_WORDS * 4;
const TILE_BYTES: u32 = 64 * ROW_BYTES;

/// The threads a launch needs for a Conv with `total` outputs and `filters` output channels: a block of
/// [`CONV_MMA_BLOCK`] for each tile of [`CONV_MMA_PIXELS`] pixels by [`CONV_MMA_FILTERS`] filters.
#[must_use]
pub fn conv_mma_threads(total: u64, filters: u64) -> u64 {
    let pixels = total / filters.max(1);
    pixels.div_ceil(CONV_MMA_PIXELS)
        * filters.div_ceil(CONV_MMA_FILTERS)
        * u64::from(CONV_MMA_BLOCK)
}

/// The shortest sum (`channels * kernel_h * kernel_w`) of a one-group Conv that runs on the matrix unit: one 16-step.
pub const CONV_MMA_MIN_TAPS: u64 = 16;

/// The fewest multiply-adds (outputs times sum length) of a 1x1 Conv that runs on the matrix unit: below it the exact
/// pointwise kernels' small tiles are as fast or faster (measured on a 3090: 12.5 million multiply-adds 0.9x, 24.9 million 1.3x).
pub const CONV_MMA_MIN_POINTWISE_MACS: u64 = 1 << 24;

/// The fewest 64 x 64 tiles one image of a Conv needs for the matrix unit to beat the exact kernels, by compute capability (a
/// block runs its stages serially, so a Conv with few tiles leaves most of the card idle where the exact kernels, a thread an
/// output, do not). Measured: an RTX 3090 (sm_86) loses at 1-4 tiles (0.63-0.66x) and wins from 8 (1.26x). A GB10 (sm_121a)
/// takes the same 8 since 2026-12-01: `examples/graph_conv_mma_check` runs its 8-tile 5x5 Conv 2.68x faster than the exact
/// kernel (1.00-1.25x at 1-4 tiles), and served YOLOX-tiny answers 26 % more requests at 32 clients at 8 than at the 32 the row
/// held before (`evidence/TF-P02-104/gb10-conv-mma-min-tiles-20261201.md`). Every capability takes 8 today; the parameter stays
/// so that an architecture that measures otherwise gets a row of its own, keyed like the goldens in `tests/sm86_graph_conv_mma.rs`.
#[must_use]
pub const fn conv_mma_min_tiles(_capability: (u32, u32)) -> u64 {
    8
}

/// Whether a Conv of `group` groups over `channels` input channels with `kernel`, producing `pixels` positions of `filters`
/// values in one image, runs [`conv_mma`] on a card whose [`conv_mma_min_tiles`] is `min_tiles`: one group (a tile of filters
/// never spans two), a sum of at least [`CONV_MMA_MIN_TAPS`] terms, at least `min_tiles` tiles, and for a 1x1 kernel enough work
/// to fill them ([`CONV_MMA_MIN_POINTWISE_MACS`]). The shape of one image decides, never the batch, so an image's bits do not
/// depend on how many travel with it.
#[must_use]
pub fn conv_mma_applies(
    group: u64,
    channels: u64,
    kernel: [u64; 2],
    filters: u64,
    pixels: u64,
    min_tiles: u64,
) -> bool {
    let taps = channels * kernel[0] * kernel[1];
    let tiles = pixels.div_ceil(CONV_MMA_PIXELS) * filters.div_ceil(CONV_MMA_FILTERS);
    group == 1
        && taps >= CONV_MMA_MIN_TAPS
        && tiles >= min_tiles
        && (kernel != [1, 1]
            || (pixels * filters).saturating_mul(taps) >= CONV_MMA_MIN_POINTWISE_MACS)
}

/// **How the operands are carried on the matrix unit.** Every mode multiplies two values whose product is exact in `f32` and sums
/// in `f32`, the 16-steps of `k` ascending into one accumulator; they differ in how much of an operand they keep.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConvMmaOperands {
    /// Two binary16 terms an operand (the module's definition): three products a 16-step, near the exact kernels. The graph's
    /// Conv road (`graph_conv_mma_f16x3`).
    HalfPair,
    /// One binary16 term, `rn16(v)` with `v` clamped to the binary16 range first: one product a 16-step (`graph_conv_mma_f16`).
    Half,
    /// One bfloat16 term, `v` rounded to nearest even (`cvt.rn.bf16x2.f32`, the `f32` range): one product a 16-step
    /// (`graph_conv_mma_bf16`).
    Brain,
}

impl ConvMmaOperands {
    /// The Conv kernel's name without a tail.
    #[must_use]
    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::HalfPair => "graph_conv_mma_f16x3",
            Self::Half => "graph_conv_mma_f16",
            Self::Brain => "graph_conv_mma_bf16",
        }
    }

    /// The split Conv kernel's name ([`conv_mma_split`]).
    #[must_use]
    pub const fn split_kernel_name(self) -> &'static str {
        match self {
            Self::HalfPair => "graph_conv_mma_split_f16x3",
            Self::Half => "graph_conv_mma_split_f16",
            Self::Brain => "graph_conv_mma_split_bf16",
        }
    }

    /// The MatMul kernel's name ([`matmul_mma`]).
    #[must_use]
    pub const fn matmul_kernel_name(self) -> &'static str {
        match self {
            Self::HalfPair => "graph_matmul_mma_f16x3",
            Self::Half => "graph_matmul_mma_f16",
            Self::Brain => "graph_matmul_mma_bf16",
        }
    }
}

struct Residual {
    h: [Reg; 2],
    f: [Reg; 2],
    packed: Reg,
}

/// The residual of `v` after its rounding to the half pair `hi`: `packed` holds `v - round16(v)` as a half pair.
fn emit_residual(k: &mut KernelBuilder, v: &[Reg; 2], hi: Reg, out: &Residual) {
    k.line(format!("mov.b32 {{{}, {}}}, {hi};", out.h[0], out.h[1]));
    k.line(format!("cvt.f32.f16 {}, {};", out.f[0], out.h[0]));
    k.line(format!("cvt.f32.f16 {}, {};", out.f[1], out.h[1]));
    k.line(format!("sub.rn.f32 {}, {}, {};", out.f[0], v[0], out.f[0]));
    k.line(format!("sub.rn.f32 {}, {}, {};", out.f[1], v[1], out.f[1]));
    k.line(format!(
        "cvt.rn.f16x2.f32 {}, {}, {};",
        out.packed, out.f[1], out.f[0]
    ));
}

fn r32(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::B32)
}

fn rd(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::B64)
}

fn pred(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::Pred)
}

fn f32r(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::F32)
}

/// How a fused tail reads one of its inputs for the output element a thread holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TailInput {
    /// The Conv's own result (the register the bias was just added to).
    Conv,
    /// A tensor of the output's shape, read at the output element.
    Element,
    /// One value a filter (an operand of `[filters]` broadcast over the pixels), read at the element's filter.
    Channel,
    /// One value for every element.
    Scalar,
}

/// An elementwise chain run on each output element in the epilogue, after the bias, in place of a second kernel that would read the Conv's result back:
/// `inputs` classes the chain's inputs in the order its steps number them, `steps` are the chain's. The kernel is named `name`; its pointers are
/// `x w bias out` (`out` receives the chain's result, the Conv's own result is never written) then `tin{k}` for each input `k` that is not
/// [`TailInput::Conv`], then the words of the plain kernel.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ConvTail {
    pub name: String,
    pub inputs: Vec<TailInput>,
    pub steps: Vec<ChainStep>,
}

/// Builds the matrix unit's Conv of `operands` ([`ConvMmaOperands::kernel_name`]; NCHW, weights `[M][C][kh][kw]`, one group): pointers `x w bias
/// out`, words [`CONV_WORDS`]; launch [`conv_mma_threads`] threads in blocks of [`CONV_MMA_BLOCK`]. With a `tail` the kernel also runs that chain on
/// each output element and writes the chain's result (see [`ConvTail`]); the Conv's sums and the chain's operations are exactly those of the two
/// kernels it replaces.
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn conv_mma(
    target: Target,
    operands: ConvMmaOperands,
    tail: Option<&ConvTail>,
) -> Result<PtxKernel, EmitError> {
    mma_kernel(
        target,
        operands,
        tail,
        Road::Conv,
        tail.map_or(operands.kernel_name(), |tail| tail.name.as_str()),
    )
}

/// The words of [`conv_mma_split`]: [`CONV_WORDS`], then `split_k`, the length of one split's share of the sum (a multiple of
/// [`CONV_MMA_SPLIT_UNIT`]).
pub const CONV_MMA_SPLIT_WORDS: [&str; 19] = {
    let mut words = [""; 19];
    let mut at = 0;
    while at < CONV_WORDS.len() {
        words[at] = CONV_WORDS[at];
        at += 1;
    }
    words[18] = "split_k";
    words
};

/// The unit a split's share of the sum is a multiple of: one stage, so no stage straddles two splits.
pub const CONV_MMA_SPLIT_UNIT: u32 = STAGE_K;

/// Builds the matrix unit's Conv of `operands` cut along its sum ([`ConvMmaOperands::split_kernel_name`]): pointers `x w bias out`,
/// words [`CONV_MMA_SPLIT_WORDS`]. Split `s` (the block's index over the tiles) sums the stages of `[s split_k, min((s + 1) split_k,
/// k))` ascending, as [`conv_mma`] sums the whole, into one `f32` accumulator from `+0.0`, and stores it, with no bias and no tail, to
/// `out + s total` in the output's own layout: `out` holds `S` slices of `total`. The combine adds the slices `0..S` in order, then the
/// bias, then the tail. `has_bias` and `bias` are read by no instruction. Launch [`conv_mma_split_blocks`] blocks of [`CONV_MMA_BLOCK`].
///
/// # Errors
/// Only a builder error.
pub fn conv_mma_split(target: Target, operands: ConvMmaOperands) -> Result<PtxKernel, EmitError> {
    mma_kernel(
        target,
        operands,
        None,
        Road::Split,
        operands.split_kernel_name(),
    )
}

/// The `split_k` word of [`conv_mma_split`] that cuts a sum of `k` into at most `splits` shares of whole stages, and the number of
/// splits it makes (the launch's `S`): `split_k = round_up(ceil(k / splits), 32)`, `S = ceil(k / split_k)`. A function of the sum's
/// length and the wanted count alone.
#[must_use]
pub fn conv_mma_split_k(k: u64, splits: u64) -> (u64, u64) {
    let unit = u64::from(CONV_MMA_SPLIT_UNIT);
    let split_k = k.div_ceil(splits.max(1)).div_ceil(unit).max(1) * unit;
    (split_k, k.div_ceil(split_k).max(1))
}

/// The blocks of [`conv_mma_split`] for `total` outputs of `filters` filters cut into `splits`: [`conv_mma_threads`]' tiles once a split.
#[must_use]
pub fn conv_mma_split_blocks(total: u64, filters: u64, splits: u64) -> u64 {
    splits * conv_mma_threads(total, filters) / u64::from(CONV_MMA_BLOCK)
}

/// A row of [`conv_mma_split_rule`]: a sum of at least `min_k` terms over at most `max_tiles` tiles of one image splits `splits` ways.
struct SplitRow {
    min_k: u64,
    max_tiles: u64,
    splits: u64,
}

/// The GB10's rows, measured with the combine by `examples/graph_conv_mma_split_rows`
/// (`evidence/TF-P02-104/gb10-conv-mma-split-rows-20261201.md`): each gains at one image and does not lose at four, the most a served
/// YOLOv8n-pose or YOLOv11n-face call carries (their loads take four requests a call). A call of eight images or more loses at these rows,
/// so a graph whose calls carry more is to be measured before it reaches them.
const SM121A_SPLIT_ROWS: [SplitRow; 3] = [
    SplitRow {
        min_k: 1024,
        max_tiles: 16,
        splits: 4,
    },
    SplitRow {
        min_k: 1024,
        max_tiles: 32,
        splits: 3,
    },
    SplitRow {
        min_k: 2048,
        max_tiles: 72,
        splits: 2,
    },
];

/// The RTX 3090's rows, measured with the combine by `examples/graph_conv_mma_split_rows` on card 2
/// (`evidence/TF-P02-104/sm86-conv-mma-split-rows-20261201.md`): each gains at one image and does not lose at four, as the GB10's. They
/// also split a sum of 288 to 1023 terms over at most 28 tiles and a sum of 1024 to 2047 over 33 to 72 tiles, which the GB10's rows
/// leave whole, and take no four-way split; a call of eight images or more loses on the third row, so a graph whose calls carry more is
/// to be measured before it reaches it.
const SM86_SPLIT_ROWS: [SplitRow; 3] = [
    SplitRow {
        min_k: 1024,
        max_tiles: 32,
        splits: 3,
    },
    SplitRow {
        min_k: 1024,
        max_tiles: 72,
        splits: 2,
    },
    SplitRow {
        min_k: 288,
        max_tiles: 28,
        splits: 3,
    },
];

/// The rows of `target`, first match wins.
const fn split_rows(target: Target) -> &'static [SplitRow] {
    match target {
        Target::Sm121a => &SM121A_SPLIT_ROWS,
        Target::Sm86 => &SM86_SPLIT_ROWS,
        Target::Sm89 => &[],
    }
}

/// The tiles of one image of `filters` filters over `pixels` positions.
const fn tiles_of_one_image(filters: u64, pixels: u64) -> u64 {
    pixels.div_ceil(CONV_MMA_PIXELS) * filters.div_ceil(CONV_MMA_FILTERS)
}

/// **How many ways the matrix unit's Conv cuts its sum on `target`**: `Some(S)` where a one-group Conv whose sum is `k` terms
/// (`channels * kernel_h * kernel_w`), of `filters` filters over `pixels` positions **of one image**, runs [`conv_mma_split`] into `S`
/// shares (the wanted count of [`conv_mma_split_k`]) and the combine, `None` where it runs [`conv_mma`] whole. A constant table of the
/// target, the sum and the tiles of one image: never of the images of a call, the seats or the card, so an output's bits are one function of
/// its own row on every card of an architecture (a split changes the order of the sum; it is not the whole Conv's bits).
///
/// | target | rows |
/// | --- | --- |
/// | `Sm121a` | k >= 1024 at most 16 tiles: 4; k >= 1024 at most 32 tiles: 3; k >= 2048 at most 72 tiles: 2. Measured for calls of one to four images (`SM121A_SPLIT_ROWS`) |
/// | `Sm86` | k >= 1024 at most 32 tiles: 3; k >= 1024 at most 72 tiles: 2; k >= 288 at most 28 tiles: 3. Measured for calls of one to four images (`SM86_SPLIT_ROWS`) |
/// | `Sm89` | none until a 4090 measures its rows |
#[must_use]
pub fn conv_mma_split_rule(target: Target, k: u64, filters: u64, pixels: u64) -> Option<u64> {
    let tiles = tiles_of_one_image(filters, pixels);
    split_rows(target)
        .iter()
        .find(|row| k >= row.min_k && tiles <= row.max_tiles)
        .map(|row| row.splits)
        .filter(|_| tiles > 0)
}

/// **The most elements the shares of [`conv_mma_split_rule`] hold for one image** of a Conv whose sum is `k` terms, of `filters` filters,
/// at most `pixels` positions an image: the bound of `S * filters * p` over every image size `p` up to `pixels` that the rule splits (zero
/// where none does), so a load sizes its shares' region once, before any binding.
#[must_use]
pub fn conv_mma_split_elements(target: Target, k: u64, filters: u64, pixels: u64) -> u64 {
    let filter_tiles = filters.div_ceil(CONV_MMA_FILTERS).max(1);
    split_rows(target)
        .iter()
        .filter(|row| k >= row.min_k)
        .map(|row| {
            // the most positions of an image whose tiles stay inside the row, and the shares it writes
            let positions = (row.max_tiles / filter_tiles * CONV_MMA_PIXELS).min(pixels);
            row.splits.saturating_mul(filters).saturating_mul(positions)
        })
        .max()
        .unwrap_or(0)
}

/// Which product the kernel body computes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Road {
    /// A Conv, its whole sum a block.
    Conv,
    /// A Conv, one split of its sum a block, stored raw ([`conv_mma_split`]).
    Split,
    /// A MatMul, one batch a block ([`matmul_mma`]).
    MatMul,
}

/// The words of [`matmul_mma`], `graph_matmul_f32`'s: `m` rows, `n` columns, `k` the sum's length, `batch0` the output's last batch
/// extent, the element strides `a1 a0 b1 b0` of the two batch axes (zero for a broadcast axis) and `total` outputs.
pub const MATMUL_MMA_WORDS: [&str; 9] = ["m", "n", "k", "batch0", "a1", "a0", "b1", "b0", "total"];

/// Builds the matrix unit's MatMul of `operands` ([`ConvMmaOperands::matmul_kernel_name`]): pointers `x` (the right operand, `[k][n]`
/// row-major a batch), `w` (the left, `[m][k]` row-major a batch) and `out` (`[m][n]` a batch, batches in order), words
/// [`MATMUL_MMA_WORDS`]. The sums are [`conv_mma`]'s for a 1x1 Conv of `k` channels, `m` filters and `n` pixels: each output's `k` in
/// 16-steps ascending into one `f32` accumulator, no bias. A block computes a tile of 64 rows by 64 columns of one batch; launch
/// [`matmul_mma_blocks`] blocks of [`CONV_MMA_BLOCK`] threads.
///
/// # Errors
/// Only a builder error.
pub fn matmul_mma(target: Target, operands: ConvMmaOperands) -> Result<PtxKernel, EmitError> {
    mma_kernel(
        target,
        operands,
        None,
        Road::MatMul,
        operands.matmul_kernel_name(),
    )
}

/// The blocks of [`matmul_mma`] for `m` rows, `n` columns and `batches` batches: a block a 64 x 64 tile of one batch.
#[must_use]
pub fn matmul_mma_blocks(m: u64, n: u64, batches: u64) -> u64 {
    batches * m.div_ceil(CONV_MMA_FILTERS) * n.div_ceil(CONV_MMA_PIXELS)
}

/// The kernel behind [`conv_mma`] and [`matmul_mma`]: a MatMul is a 1x1 Conv of one batch a block, its batch's operand offsets added
/// to the input's and the weights' addresses and its output offset to the store's.
#[allow(clippy::too_many_lines)]
fn mma_kernel(
    target: Target,
    operands: ConvMmaOperands,
    tail: Option<&ConvTail>,
    road: Road,
    name: &str,
) -> Result<PtxKernel, EmitError> {
    let (matmul, split) = (road == Road::MatMul, road == Road::Split);
    debug_assert!(!split || tail.is_none(), "a split's tail is the combine's");
    let pair = operands == ConvMmaOperands::HalfPair;
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([CONV_MMA_BLOCK, 1, 1])?;
    let pointers: &[&str] = if matmul {
        &["x", "w", "out"]
    } else {
        &["x", "w", "bias", "out"]
    };
    for pointer in pointers {
        k.param(pointer, ArgKind::Ptr)?;
    }
    if let Some(tail) = tail {
        for (which, class) in tail.inputs.iter().enumerate() {
            if *class != TailInput::Conv {
                k.param(&format!("tin{which}"), ArgKind::Ptr)?;
            }
        }
    }
    for word in match road {
        Road::MatMul => &MATMUL_MMA_WORDS[..],
        Road::Split => &CONV_MMA_SPLIT_WORDS[..],
        Road::Conv => &CONV_WORDS[..],
    } {
        k.param(word, ArgKind::U32)?;
    }
    k.shared(4 * TILE_BYTES, 0);
    let (x, w, out) = (k.ld_param("x")?, k.ld_param("w")?, k.ld_param("out")?);
    // a MatMul has no bias: its pointer is the output's and `has_bias` is zero
    let bias = if matmul { out } else { k.ld_param("bias")? };
    let (
        channels,
        height,
        width,
        filters,
        cg,
        kh,
        kw,
        ho,
        wo,
        pt,
        pl_pad,
        sh,
        sw,
        has_bias,
        total,
        dh,
        dw,
    ) = if matmul {
        // a MatMul read as a 1x1 Conv of `k` channels, `m` filters and a one-row input of `n` pixels
        let (kk, n, m, total) = (
            k.ld_param("k")?,
            k.ld_param("n")?,
            k.ld_param("m")?,
            k.ld_param("total")?,
        );
        let (zero, one) = (r32(&mut k), r32(&mut k));
        k.line(format!("mov.u32 {zero}, 0;"));
        k.line(format!("mov.u32 {one}, 1;"));
        (
            kk, one, n, m, kk, one, one, one, n, zero, zero, one, one, zero, total, one, one,
        )
    } else {
        let mut word = |name: &str| k.ld_param(name);
        (
            word("channels")?,
            word("height")?,
            word("width")?,
            word("filters")?,
            word("per_channels")?,
            word("kernel_h")?,
            word("kernel_w")?,
            word("out_h")?,
            word("out_w")?,
            word("pad_top")?,
            word("pad_left")?,
            word("stride_h")?,
            word("stride_w")?,
            word("has_bias")?,
            word("total")?,
            word("dilation_h")?,
            word("dilation_w")?,
        )
    };
    let (tid, blk) = (r32(&mut k), r32(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {blk}, %ctaid.x;"));
    // geometry shared by every stage
    let (npix, nbx, by, bx, hw, plane, ktot, taps, image) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    // a MatMul's batch is the block's: its tile index, its operands' offsets and its output's
    let (a_off, b_off, out_off) = (r32(&mut k), r32(&mut k), r32(&mut k));
    if matmul {
        k.line(format!("mov.u32 {npix}, {width};"));
    } else {
        k.line(format!("div.u32 {npix}, {total}, {filters};"));
    }
    k.line(format!("add.u32 {nbx}, {npix}, {};", CONV_MMA_PIXELS - 1));
    k.line(format!("div.u32 {nbx}, {nbx}, {CONV_MMA_PIXELS};"));
    if matmul {
        let (nby, tiles, bi, t) = (r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k));
        let (batch0, a1, a0, b1, b0) = (
            k.ld_param("batch0")?,
            k.ld_param("a1")?,
            k.ld_param("a0")?,
            k.ld_param("b1")?,
            k.ld_param("b0")?,
        );
        k.line(format!(
            "add.u32 {nby}, {filters}, {};",
            CONV_MMA_FILTERS - 1
        ));
        k.line(format!("div.u32 {nby}, {nby}, {CONV_MMA_FILTERS};"));
        k.line(format!("mul.lo.u32 {tiles}, {nbx}, {nby};"));
        k.line(format!("div.u32 {bi}, {blk}, {tiles};"));
        k.line(format!("rem.u32 {blk}, {blk}, {tiles};"));
        // the batch indices: bb0 = bi % batch0 (strides a0, b0), bb1 = bi / batch0 (strides a1, b1)
        k.line(format!("rem.u32 {t}, {bi}, {batch0};"));
        k.line(format!("mul.lo.u32 {a_off}, {t}, {a0};"));
        k.line(format!("mul.lo.u32 {b_off}, {t}, {b0};"));
        k.line(format!("div.u32 {t}, {bi}, {batch0};"));
        k.line(format!("mad.lo.u32 {a_off}, {t}, {a1}, {a_off};"));
        k.line(format!("mad.lo.u32 {b_off}, {t}, {b1}, {b_off};"));
        k.line(format!("mul.lo.u32 {out_off}, {filters}, {width};"));
        k.line(format!("mul.lo.u32 {out_off}, {out_off}, {bi};"));
    }
    // a split's index is the block's over the tiles: its slice of the output and the start of its share of the sum; it adds no bias
    let kbase0 = r32(&mut k);
    let split_k = if split {
        Some(k.ld_param("split_k")?)
    } else {
        None
    };
    if let Some(split_k) = split_k {
        let (nby, tiles, si) = (r32(&mut k), r32(&mut k), r32(&mut k));
        // a share is whole stages, at least one: no stage is summed by two splits, whatever the word
        k.line(format!("add.u32 {split_k}, {split_k}, {};", STAGE_K - 1));
        k.line(format!("and.b32 {split_k}, {split_k}, {};", !(STAGE_K - 1)));
        k.line(format!("max.u32 {split_k}, {split_k}, {STAGE_K};"));
        k.line(format!(
            "add.u32 {nby}, {filters}, {};",
            CONV_MMA_FILTERS - 1
        ));
        k.line(format!("div.u32 {nby}, {nby}, {CONV_MMA_FILTERS};"));
        k.line(format!("mul.lo.u32 {tiles}, {nbx}, {nby};"));
        k.line(format!("div.u32 {si}, {blk}, {tiles};"));
        k.line(format!("rem.u32 {blk}, {blk}, {tiles};"));
        k.line(format!("mul.lo.u32 {out_off}, {si}, {total};"));
        k.line(format!("mul.lo.u32 {kbase0}, {si}, {split_k};"));
        k.line(format!("mov.u32 {has_bias}, 0;"));
    } else {
        k.line(format!("mov.u32 {kbase0}, 0;"));
    }
    k.line(format!("div.u32 {by}, {blk}, {nbx};"));
    k.line(format!("rem.u32 {bx}, {blk}, {nbx};"));
    k.line(format!("mul.lo.u32 {hw}, {ho}, {wo};"));
    k.line(format!("mul.lo.u32 {plane}, {height}, {width};"));
    k.line(format!("mul.lo.u32 {taps}, {kh}, {kw};"));
    k.line(format!("mul.lo.u32 {ktot}, {cg}, {taps};"));
    // the end of this block's share of the sum: the whole, or a split's
    let kend = if split { r32(&mut k) } else { ktot };
    if let Some(split_k) = split_k {
        k.line(format!("add.u32 {kend}, {kbase0}, {split_k};"));
        k.line(format!("min.u32 {kend}, {kend}, {ktot};"));
    }
    k.line(format!("mul.lo.u32 {image}, {channels}, {plane};"));
    // staging roles: pixel/filter `pl + 8 i` of the tile, the k pair `kp` of the stage
    let (lo, kp) = (r32(&mut k), r32(&mut k));
    k.line(format!("and.b32 {lo}, {tid}, 7;"));
    k.line(format!("shr.u32 {kp}, {tid}, 3;"));
    let tile_pixel0 = r32(&mut k);
    k.line(format!(
        "mad.lo.u32 {tile_pixel0}, {bx}, {CONV_MMA_PIXELS}, {lo};"
    ));
    let tile_filter0 = r32(&mut k);
    k.line(format!(
        "mad.lo.u32 {tile_filter0}, {by}, {CONV_MMA_FILTERS}, {lo};"
    ));
    let mut pixel_valid = Vec::new();
    let mut row0 = Vec::new();
    let mut col0 = Vec::new();
    let mut image_base = Vec::new();
    let mut filter_valid = Vec::new();
    let mut filter_base = Vec::new();
    let (t0, t1, oh, ow, n) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    for i in 0..8_u32 {
        let (valid, r0, c0, nb, fvalid, fb) = (
            pred(&mut k),
            r32(&mut k),
            r32(&mut k),
            r32(&mut k),
            pred(&mut k),
            r32(&mut k),
        );
        k.line(format!("add.u32 {t0}, {tile_pixel0}, {};", 8 * i));
        k.line(format!("setp.lt.u32 {valid}, {t0}, {npix};"));
        k.line(format!("rem.u32 {ow}, {t0}, {wo};"));
        k.line(format!("div.u32 {t1}, {t0}, {wo};"));
        k.line(format!("rem.u32 {oh}, {t1}, {ho};"));
        k.line(format!("div.u32 {n}, {t1}, {ho};"));
        k.line(format!("mul.lo.u32 {r0}, {oh}, {sh};"));
        k.line(format!("sub.u32 {r0}, {r0}, {pt};"));
        k.line(format!("mul.lo.u32 {c0}, {ow}, {sw};"));
        k.line(format!("sub.u32 {c0}, {c0}, {pl_pad};"));
        k.line(format!("mul.lo.u32 {nb}, {n}, {image};"));
        if matmul {
            k.line(format!("add.u32 {nb}, {nb}, {b_off};"));
        }
        k.line(format!("add.u32 {t0}, {tile_filter0}, {};", 8 * i));
        k.line(format!("setp.lt.u32 {fvalid}, {t0}, {filters};"));
        k.line(format!("mul.lo.u32 {fb}, {t0}, {ktot};"));
        if matmul {
            k.line(format!("add.u32 {fb}, {fb}, {a_off};"));
        }
        pixel_valid.push(valid);
        row0.push(r0);
        col0.push(c0);
        image_base.push(nb);
        filter_valid.push(fvalid);
        filter_base.push(fb);
    }
    // shared addresses: the staging store base and the fragment bases
    let sm = rd(&mut k);
    k.line(format!("mov.u64 {sm}, smem;"));
    let (stage_off, warp, lane, g, t, wm, wn) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("mad.lo.u32 {stage_off}, {lo}, {ROW_WORDS}, {kp};"));
    k.line(format!("shl.b32 {stage_off}, {stage_off}, 2;"));
    let stage_a = rd(&mut k);
    k.line(format!("cvt.u64.u32 {stage_a}, {stage_off};"));
    k.line(format!("add.u64 {stage_a}, {stage_a}, {sm};"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    k.line(format!("and.b32 {wm}, {warp}, 1;"));
    k.line(format!("shr.u32 {wn}, {warp}, 1;"));
    let (frag_a, frag_b, tmp) = (rd(&mut k), rd(&mut k), r32(&mut k));
    k.line(format!("mul.lo.u32 {tmp}, {wm}, 32;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {g};"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, {ROW_WORDS}, {t};"));
    k.line(format!("shl.b32 {tmp}, {tmp}, 2;"));
    k.line(format!("cvt.u64.u32 {frag_a}, {tmp};"));
    k.line(format!("add.u64 {frag_a}, {frag_a}, {sm};"));
    k.line(format!("mul.lo.u32 {tmp}, {wn}, 32;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {g};"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, {ROW_WORDS}, {t};"));
    k.line(format!("shl.b32 {tmp}, {tmp}, 2;"));
    k.line(format!("cvt.u64.u32 {frag_b}, {tmp};"));
    k.line(format!("add.u64 {frag_b}, {frag_b}, {sm};"));
    k.line(format!("add.u64 {frag_b}, {frag_b}, {TILE_BYTES};"));
    // accumulators
    let acc: [[[Reg; 4]; 4]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| f32r(&mut k))));
    for mt in &acc {
        for nt in mt {
            for c in nt {
                k.line(format!("mov.f32 {c}, 0f00000000;"));
            }
        }
    }
    // the loads of one stage: this thread's k pair (channel, kernel row, kernel column of each) for the 8 pixels and the 8
    // filters it stages, into `loaded_x` and `loaded_w`
    let kk = [r32(&mut k), r32(&mut k)];
    let kvalid = [pred(&mut k), pred(&mut k)];
    let (c0r, r0r, i0r, j0r) = (r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k));
    let (c1r, i1r, j1r, wrap_j, wrap_i) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        pred(&mut k),
        pred(&mut k),
    );
    let (dy, dx, coff) = (
        [r32(&mut k), r32(&mut k)],
        [r32(&mut k), r32(&mut k)],
        [r32(&mut k), r32(&mut k)],
    );
    let (row, col, idx, ok, ok2) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        pred(&mut k),
        pred(&mut k),
    );
    let addr = rd(&mut k);
    let loaded_x: [[Reg; 2]; 8] = std::array::from_fn(|_| [f32r(&mut k), f32r(&mut k)]);
    let loaded_w: [[Reg; 2]; 8] = std::array::from_fn(|_| [f32r(&mut k), f32r(&mut k)]);
    let emit_loads = |k: &mut KernelBuilder, base: Reg| {
        k.line(format!("mad.lo.u32 {}, {kp}, 2, {base};", kk[0]));
        k.line(format!("add.u32 {}, {}, 1;", kk[1], kk[0]));
        for e in 0..2 {
            k.line(format!("setp.lt.u32 {}, {}, {ktot};", kvalid[e], kk[e]));
        }
        k.line(format!("div.u32 {c0r}, {}, {taps};", kk[0]));
        k.line(format!("mul.lo.u32 {r0r}, {c0r}, {taps};"));
        k.line(format!("sub.u32 {r0r}, {}, {r0r};", kk[0]));
        k.line(format!("div.u32 {i0r}, {r0r}, {kw};"));
        k.line(format!("mul.lo.u32 {j0r}, {i0r}, {kw};"));
        k.line(format!("sub.u32 {j0r}, {r0r}, {j0r};"));
        k.line(format!("add.u32 {j1r}, {j0r}, 1;"));
        k.line(format!("setp.eq.u32 {wrap_j}, {j1r}, {kw};"));
        k.line(format!("@{wrap_j} mov.u32 {j1r}, 0;"));
        k.line(format!("mov.u32 {i1r}, {i0r};"));
        k.line(format!("@{wrap_j} add.u32 {i1r}, {i0r}, 1;"));
        k.line(format!("setp.eq.u32 {wrap_i}, {i1r}, {kh};"));
        k.line(format!("@{wrap_i} mov.u32 {i1r}, 0;"));
        k.line(format!("mov.u32 {c1r}, {c0r};"));
        k.line(format!("@{wrap_i} add.u32 {c1r}, {c0r}, 1;"));
        let (cs, is, js) = ([c0r, c1r], [i0r, i1r], [j0r, j1r]);
        for e in 0..2 {
            k.line(format!("mul.lo.u32 {}, {}, {dh};", dy[e], is[e]));
            k.line(format!("mul.lo.u32 {}, {}, {dw};", dx[e], js[e]));
            k.line(format!("mul.lo.u32 {}, {}, {plane};", coff[e], cs[e]));
        }
        for i in 0..8_usize {
            for e in 0..2 {
                let v = loaded_x[i][e];
                k.line(format!("mov.f32 {v}, 0f00000000;"));
                k.line(format!("add.u32 {row}, {}, {};", row0[i], dy[e]));
                k.line(format!("add.u32 {col}, {}, {};", col0[i], dx[e]));
                k.line(format!("setp.lt.u32 {ok}, {row}, {height};"));
                k.line(format!("setp.lt.u32 {ok2}, {col}, {width};"));
                k.line(format!("and.pred {ok}, {ok}, {ok2};"));
                k.line(format!("and.pred {ok}, {ok}, {};", pixel_valid[i]));
                k.line(format!("and.pred {ok}, {ok}, {};", kvalid[e]));
                k.line(format!("mad.lo.u32 {idx}, {row}, {width}, {col};"));
                k.line(format!("add.u32 {idx}, {idx}, {};", image_base[i]));
                k.line(format!("add.u32 {idx}, {idx}, {};", coff[e]));
                k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {x};"));
                k.line(format!("@{ok} ld.global.f32 {v}, [{addr}];"));
            }
        }
        for i in 0..8_usize {
            for e in 0..2 {
                let v = loaded_w[i][e];
                k.line(format!("mov.f32 {v}, 0f00000000;"));
                k.line(format!(
                    "and.pred {ok}, {}, {};",
                    filter_valid[i], kvalid[e]
                ));
                k.line(format!("add.u32 {idx}, {}, {};", filter_base[i], kk[e]));
                k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {w};"));
                k.line(format!("@{ok} ld.global.f32 {v}, [{addr}];"));
            }
        }
    };
    // the stage loop: the loads of the next stage are in flight while this stage's products run
    let (kbase, done, knext) = (r32(&mut k), pred(&mut k), r32(&mut k));
    k.line(format!("mov.u32 {kbase}, {kbase0};"));
    emit_loads(&mut k, kbase);
    k.label("LK")?;
    k.line(format!("setp.ge.u32 {done}, {kbase}, {kend};"));
    k.line(format!("@{done} bra LKEND;"));
    // round the loaded values into the staged terms (a half pair: the value's term and its remainder's)
    let packed = r32(&mut k);
    let clamp = [f32r(&mut k), f32r(&mut k)];
    let lo_regs = pair.then(|| Residual {
        h: [k.reg(RegClass::B16), k.reg(RegClass::B16)],
        f: [f32r(&mut k), f32r(&mut k)],
        packed: r32(&mut k),
    });
    for (values, tile, lo_tile) in [(&loaded_x, 0, 2), (&loaded_w, 1, 3)] {
        for (i, two) in values.iter().enumerate() {
            if operands == ConvMmaOperands::Brain {
                k.line(format!(
                    "cvt.rn.bf16x2.f32 {packed}, {}, {};",
                    two[1], two[0]
                ));
            } else {
                for (clamped, value) in clamp.iter().zip(two) {
                    k.line(format!("min.NaN.f32 {clamped}, {value}, 0f477fe000;"));
                    k.line(format!("max.NaN.f32 {clamped}, {clamped}, 0fc77fe000;"));
                }
                k.line(format!(
                    "cvt.rn.f16x2.f32 {packed}, {}, {};",
                    clamp[1], clamp[0]
                ));
            }
            k.line(format!(
                "st.shared.b32 [{stage_a}+{}], {packed};",
                tile * TILE_BYTES + i as u32 * 8 * ROW_BYTES
            ));
            if let Some(lo_regs) = &lo_regs {
                emit_residual(&mut k, two, packed, lo_regs);
                k.line(format!(
                    "st.shared.b32 [{stage_a}+{}], {};",
                    lo_tile * TILE_BYTES + i as u32 * 8 * ROW_BYTES,
                    lo_regs.packed
                ));
            }
        }
    }
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {knext}, {kbase}, {STAGE_K};"));
    emit_loads(&mut k, knext);
    // two 16-steps of k
    let a = [
        [r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k)],
        [r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k)],
    ];
    let b = [
        [r32(&mut k), r32(&mut k)],
        [r32(&mut k), r32(&mut k)],
        [r32(&mut k), r32(&mut k)],
        [r32(&mut k), r32(&mut k)],
    ];
    let a_lo = [
        [r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k)],
        [r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k)],
    ];
    let b_lo = [
        [r32(&mut k), r32(&mut k)],
        [r32(&mut k), r32(&mut k)],
        [r32(&mut k), r32(&mut k)],
        [r32(&mut k), r32(&mut k)],
    ];

    for ks in 0..(STAGE_K / 16) {
        for (mt, frag) in a.iter().enumerate() {
            let base = mt as u32 * 16 * ROW_BYTES + ks * 32;
            k.line(format!("ld.shared.b32 {}, [{frag_a}+{base}];", frag[0]));
            k.line(format!(
                "ld.shared.b32 {}, [{frag_a}+{}];",
                frag[1],
                base + 8 * ROW_BYTES
            ));
            k.line(format!(
                "ld.shared.b32 {}, [{frag_a}+{}];",
                frag[2],
                base + 16
            ));
            k.line(format!(
                "ld.shared.b32 {}, [{frag_a}+{}];",
                frag[3],
                base + 8 * ROW_BYTES + 16
            ));
        }
        for (nt, frag) in b.iter().enumerate() {
            let base = nt as u32 * 8 * ROW_BYTES + ks * 32;
            k.line(format!("ld.shared.b32 {}, [{frag_b}+{base}];", frag[0]));
            k.line(format!(
                "ld.shared.b32 {}, [{frag_b}+{}];",
                frag[1],
                base + 16
            ));
        }
        if !pair {
            for mt in 0..2 {
                for nt in 0..4 {
                    if operands == ConvMmaOperands::Brain {
                        k.mma_bf16_m16n8k16(acc[mt][nt], a[mt], b[nt])?;
                    } else {
                        k.mma_f16_m16n8k16_to(acc[mt][nt], a[mt], b[nt], acc[mt][nt])?;
                    }
                }
            }
            continue;
        }
        for (mt, frag) in a_lo.iter().enumerate() {
            let base = 2 * TILE_BYTES + mt as u32 * 16 * ROW_BYTES + ks * 32;
            k.line(format!("ld.shared.b32 {}, [{frag_a}+{base}];", frag[0]));
            k.line(format!(
                "ld.shared.b32 {}, [{frag_a}+{}];",
                frag[1],
                base + 8 * ROW_BYTES
            ));
            k.line(format!(
                "ld.shared.b32 {}, [{frag_a}+{}];",
                frag[2],
                base + 16
            ));
            k.line(format!(
                "ld.shared.b32 {}, [{frag_a}+{}];",
                frag[3],
                base + 8 * ROW_BYTES + 16
            ));
        }
        for (nt, frag) in b_lo.iter().enumerate() {
            let base = 2 * TILE_BYTES + nt as u32 * 8 * ROW_BYTES + ks * 32;
            k.line(format!("ld.shared.b32 {}, [{frag_b}+{base}];", frag[0]));
            k.line(format!(
                "ld.shared.b32 {}, [{frag_b}+{}];",
                frag[1],
                base + 16
            ));
        }
        for mt in 0..2 {
            for nt in 0..4 {
                k.mma_f16_m16n8k16_to(acc[mt][nt], a_lo[mt], b[nt], acc[mt][nt])?;
                k.mma_f16_m16n8k16_to(acc[mt][nt], a[mt], b_lo[nt], acc[mt][nt])?;
                k.mma_f16_m16n8k16_to(acc[mt][nt], a[mt], b[nt], acc[mt][nt])?;
            }
        }
    }
    k.line("bar.sync 0;");
    k.line(format!("mov.u32 {kbase}, {knext};"));
    k.line("bra LK;");
    k.label("LKEND")?;
    // the epilogue: output `(n, f, pix)` of pixel row `p` and filter `f` of this thread's fragment
    let has_bias_p = pred(&mut k);
    k.line(format!("setp.ne.u32 {has_bias_p}, {has_bias}, 0;"));
    let (f_base, fh, pr, pix, nimg) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (fok, store, bload) = (pred(&mut k), pred(&mut k), pred(&mut k));
    let (fidx, zero_index) = (r32(&mut k), r32(&mut k));
    k.line(format!("mov.u32 {zero_index}, 0;"));
    // the four pixel rows of this thread's fragment (mt, h): whether the row exists and the offset of its first filter's output
    let row_ok: [[Reg; 2]; 2] = std::array::from_fn(|_| std::array::from_fn(|_| pred(&mut k)));
    let row_off: [[Reg; 2]; 2] = std::array::from_fn(|_| std::array::from_fn(|_| r32(&mut k)));
    for mt in 0..2_u32 {
        for h in 0..2_u32 {
            k.line(format!("mad.lo.u32 {pr}, {wm}, 32, {};", mt * 16 + h * 8));
            k.line(format!("add.u32 {pr}, {pr}, {g};"));
            k.line(format!("mad.lo.u32 {pr}, {bx}, {CONV_MMA_PIXELS}, {pr};"));
            k.line(format!(
                "setp.lt.u32 {}, {pr}, {npix};",
                row_ok[mt as usize][h as usize]
            ));
            k.line(format!("div.u32 {nimg}, {pr}, {hw};"));
            k.line(format!("mul.lo.u32 {pix}, {nimg}, {hw};"));
            k.line(format!("sub.u32 {pix}, {pr}, {pix};"));
            let off = row_off[mt as usize][h as usize];
            k.line(format!("mul.lo.u32 {off}, {nimg}, {filters};"));
            k.line(format!("mad.lo.u32 {off}, {off}, {hw}, {pix};"));
            if matmul || split {
                k.line(format!("add.u32 {off}, {off}, {out_off};"));
            }
        }
    }
    for nt in 0..4_u32 {
        for e in 0..2_u32 {
            // filter of (nt, e) for this lane
            k.line(format!("mad.lo.u32 {f_base}, {wn}, 32, {};", nt * 8 + e));
            k.line(format!("mad.lo.u32 {f_base}, {t}, 2, {f_base};"));
            k.line(format!(
                "mad.lo.u32 {f_base}, {by}, {CONV_MMA_FILTERS}, {f_base};"
            ));
            k.line(format!("setp.lt.u32 {fok}, {f_base}, {filters};"));
            k.line(format!("and.pred {bload}, {fok}, {has_bias_p};"));
            k.line(format!("mul.lo.u32 {fh}, {f_base}, {hw};"));
            let bvr = f32r(&mut k);
            k.line(format!("mov.f32 {bvr}, 0f00000000;"));
            k.line(format!("mad.wide.u32 {addr}, {f_base}, 4, {bias};"));
            k.line(format!("@{bload} ld.global.f32 {bvr}, [{addr}];"));
            for mt in 0..2_u32 {
                for h in 0..2_u32 {
                    k.line(format!(
                        "and.pred {store}, {}, {fok};",
                        row_ok[mt as usize][h as usize]
                    ));
                    k.line(format!(
                        "add.u32 {fidx}, {}, {fh};",
                        row_off[mt as usize][h as usize]
                    ));
                    k.line(format!("mad.wide.u32 {addr}, {fidx}, 4, {out};"));
                    let c = acc[mt as usize][nt as usize][(h * 2 + e) as usize];
                    k.line(format!("@{has_bias_p} add.rn.f32 {c}, {c}, {bvr};"));
                    let result = if let Some(tail) = tail {
                        emit_chain_steps(
                            &mut k,
                            tail.inputs.len(),
                            &tail.steps,
                            &format!("t{nt}{e}{mt}{h}"),
                            &mut |k, which| {
                                let class = *tail.inputs.get(which).ok_or(EmitError::BadName(
                                    "a tail input out of range".to_owned(),
                                ))?;
                                let index = match class {
                                    TailInput::Conv => return Ok(c),
                                    TailInput::Element => fidx,
                                    TailInput::Channel => f_base,
                                    TailInput::Scalar => zero_index,
                                };
                                let base = k.ld_param(&format!("tin{which}"))?;
                                let (value, at) = (f32r(k), rd(k));
                                k.line(format!("mov.f32 {value}, 0f00000000;"));
                                k.line(format!("mad.wide.u32 {at}, {index}, 4, {base};"));
                                k.line(format!("@{store} ld.global.f32 {value}, [{at}];"));
                                Ok(value)
                            },
                        )?
                    } else {
                        c
                    };
                    k.line(format!("@{store} st.global.f32 [{addr}], {result};"));
                }
            }
        }
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **One 16-step is twenty-four `mma` a warp (three products of eight tiles), two steps a stage**, the operands rounded to
    /// nearest even into a term and a remainder.
    ///
    /// **Mutation.** Change the tile, the step count, the product order or the rounding of the conversion: a count or a
    /// modifier below fails.
    #[test]
    fn the_kernel_is_forty_eight_mma_a_stage_of_two_half_terms() {
        let kernel = conv_mma(Target::Sm86, ConvMmaOperands::HalfPair, None).expect("kernel");
        let text = kernel.image.text();
        assert_eq!(
            text.matches("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32")
                .count(),
            48
        );
        assert!(text.contains("cvt.rn.f16x2.f32"));
        // the remainder of a rounding is exact in f32, the bias a plain add after the last step: nothing is fused
        assert!(text.contains("sub.rn.f32"));
        assert!(text.contains("add.rn.f32"));
        assert!(!text.contains("fma"));
        assert_eq!(kernel.descriptor.name, "graph_conv_mma_f16x3");
    }

    /// **A one-term mode is sixteen `mma` a stage of its own type**: f16 operands clamped to the binary16 range then rounded to
    /// nearest even, bf16 operands rounded to nearest even with no clamp, no remainder term and no subtraction in either.
    ///
    /// **Mutation.** Keep the remainder's products, take the other type's instruction or conversion, or drop the f16 clamp: a count
    /// or a pattern below fails.
    #[test]
    fn a_one_term_mode_is_sixteen_mma_a_stage_of_its_type() {
        for (operands, mma, cvt, clamped) in [
            (
                ConvMmaOperands::Half,
                "m16n8k16.row.col.f32.f16.f16.f32",
                "cvt.rn.f16x2.f32",
                true,
            ),
            (
                ConvMmaOperands::Brain,
                "m16n8k16.row.col.f32.bf16.bf16.f32",
                "cvt.rn.bf16x2.f32",
                false,
            ),
        ] {
            let kernel = conv_mma(Target::Sm121a, operands, None).expect("kernel");
            let text = kernel.image.text();
            assert_eq!(
                text.matches("mma.sync.aligned.").count(),
                16,
                "{operands:?}"
            );
            assert_eq!(text.matches(mma).count(), 16, "{operands:?}");
            assert!(text.contains(cvt), "{operands:?}");
            assert_eq!(text.contains("min.NaN.f32"), clamped, "{operands:?}");
            assert!(!text.contains("sub.rn.f32"), "{operands:?}");
            assert!(!text.contains("fma"), "{operands:?}");
            assert_eq!(kernel.descriptor.name, operands.kernel_name());
        }
    }

    /// **Mutation caught.** The MatMul mode reading a Conv's words or a bias, its batch offsets left off an operand or the output, its
    /// launch counted without its batches, or its mode's products changed.
    #[test]
    fn the_matmul_mode_is_the_conv_of_one_batch_a_block() {
        for (operands, mmas) in [
            (ConvMmaOperands::HalfPair, 48),
            (ConvMmaOperands::Half, 16),
            (ConvMmaOperands::Brain, 16),
        ] {
            let kernel = matmul_mma(Target::Sm121a, operands).expect("kernel");
            let text = kernel.image.text();
            assert_eq!(kernel.descriptor.name, operands.matmul_kernel_name());
            assert_eq!(
                text.matches("mma.sync.aligned.").count(),
                mmas,
                "{operands:?}"
            );
            for word in MATMUL_MMA_WORDS {
                assert!(
                    text.contains(&format!("_param_{word}")) || text.contains(&format!("{word}]")),
                    "{word}"
                );
            }
            assert!(!text.contains("has_bias"), "{operands:?}");
            assert!(!text.contains("_bias"), "{operands:?}");
        }
        assert_eq!(matmul_mma_blocks(96, 90, 8), 8 * 2 * 2);
        assert_eq!(matmul_mma_blocks(1, 1, 1), 1);
        assert_eq!(matmul_mma_blocks(65, 64, 3), 3 * 2);
    }

    /// **Mutation caught.** The split reading a bias or running a tail, its share's end not clamped to the sum, its slice not
    /// offset, its words not `CONV_WORDS` then `split_k`, or its launch not a tile set a split.
    #[test]
    fn the_split_is_the_conv_over_a_share_of_its_sum_stored_raw() {
        assert_eq!(CONV_MMA_SPLIT_WORDS[..18], CONV_WORDS);
        assert_eq!(CONV_MMA_SPLIT_WORDS[18], "split_k");
        for (operands, mmas) in [
            (ConvMmaOperands::HalfPair, 48),
            (ConvMmaOperands::Half, 16),
            (ConvMmaOperands::Brain, 16),
        ] {
            let kernel = conv_mma_split(Target::Sm121a, operands).expect("kernel");
            let text = kernel.image.text();
            assert_eq!(kernel.descriptor.name, operands.split_kernel_name());
            assert_eq!(
                text.matches("mma.sync.aligned.").count(),
                mmas,
                "{operands:?}"
            );
            assert!(text.contains("split_k"), "{operands:?}");
            assert!(text.contains("min.u32"), "{operands:?}");
            // `has_bias` is overwritten with zero: every bias load and add is predicated off
            let has_bias = text
                .lines()
                .find(|line| line.contains("ld.param.u32") && line.contains("has_bias"))
                .and_then(|line| line.split_whitespace().nth(1))
                .map(|reg| reg.trim_end_matches(',').to_owned())
                .expect("the has_bias load");
            assert!(
                text.contains(&format!("mov.u32 {has_bias}, 0;")),
                "{operands:?}"
            );
            let whole = conv_mma(Target::Sm121a, operands, None).expect("kernel");
            assert!(!whole.image.text().contains("split_k"), "{operands:?}");
            assert_eq!(
                text.matches("st.global.f32").count(),
                whole.image.text().matches("st.global.f32").count()
            );
        }
        assert_eq!(conv_mma_split_blocks(2 * 96 * 512, 512, 4), 4 * 3 * 8);
        assert_eq!(conv_mma_split_blocks(1, 1, 1), 1);
        assert_eq!(CONV_MMA_SPLIT_UNIT, STAGE_K);
        assert_eq!(conv_mma_split_k(2048, 4), (512, 4));
        assert_eq!(conv_mma_split_k(96, 2), (64, 2));
        assert_eq!(conv_mma_split_k(40, 8), (32, 2));
        assert_eq!(conv_mma_split_k(1, 1), (32, 1));
        assert_eq!(conv_mma_split_k(100, 0), (128, 1));
    }

    #[test]
    fn the_launch_is_a_block_a_tile_and_applies_to_a_long_enough_sum_of_one_group() {
        // 1x96x52x52 outputs of 96 filters: 43 pixel tiles by 2 filter tiles
        let total = 96 * 52 * 52;
        assert_eq!(conv_mma_threads(total, 96), 43 * 2 * 128);
        assert_eq!(conv_mma_threads(1, 1), 128);
        let sm86 = conv_mma_min_tiles((8, 6));
        assert!(conv_mma_applies(1, 3, [3, 3], 16, 1519, sm86));
        assert!(!conv_mma_applies(1, 15, [1, 1], 64, 1 << 20, sm86));
        assert!(!conv_mma_applies(32, 96, [3, 3], 96, 676, sm86));
        // a 1x1 Conv needs the work: 2,704 pixels of 96 filters over 96 channels runs, 676 pixels over 192 channels does not
        assert!(conv_mma_applies(1, 96, [1, 1], 96, 2704, sm86));
        assert!(!conv_mma_applies(1, 192, [1, 1], 96, 676, sm86));
        // a Conv of too few tiles stays exact; eight tiles run, on the GB10 as on sm_86
        assert!(!conv_mma_applies(1, 64, [3, 3], 64, 196, sm86));
        assert!(conv_mma_applies(1, 17, [5, 5], 33, 460, sm86));
        assert_eq!(conv_mma_min_tiles((12, 1)), sm86);
        // a card with a larger entry would ask for more of them
        assert!(!conv_mma_applies(1, 17, [5, 5], 33, 460, 32));
    }

    #[test]
    fn the_split_follows_the_sum_and_the_tiles_of_one_image_by_target() {
        // the GB10's rows: a long sum over few tiles splits, the fewer tiles the more ways
        let gb10 = Target::Sm121a;
        // 128 -> 128 3x3 at 20 x 20: 7 x 2 = 14 tiles, k 1152
        assert_eq!(conv_mma_split_rule(gb10, 1152, 128, 400), Some(4));
        // 128 -> 64 3x3 at 40 x 40: 25 tiles
        assert_eq!(conv_mma_split_rule(gb10, 1152, 64, 1600), Some(3));
        // 128 -> 128 3x3 at 40 x 40: 50 tiles, a sum too short for the third row
        assert_eq!(conv_mma_split_rule(gb10, 1152, 128, 1600), None);
        // the vocoder's 2048 -> 512 at 576 positions: 72 tiles
        assert_eq!(conv_mma_split_rule(gb10, 2048, 512, 576), Some(2));
        assert_eq!(conv_mma_split_rule(gb10, 2048, 512, 577), None);
        // a short sum never splits, however few its tiles
        assert_eq!(conv_mma_split_rule(gb10, 576, 64, 1600), None);
        assert_eq!(conv_mma_split_rule(gb10, 1023, 64, 64), None);
        assert_eq!(conv_mma_split_rule(gb10, 1152, 64, 0), None);
        // the 3090's rows: three ways up to 32 tiles of a long sum, two up to 72, and three for a sum from 288 terms up to 28 tiles
        let sm86 = Target::Sm86;
        assert_eq!(conv_mma_split_rule(sm86, 1152, 128, 400), Some(3));
        assert_eq!(conv_mma_split_rule(sm86, 1152, 256, 400), Some(3));
        // the estimator's 2048 -> 512 at 96 positions: 16 tiles
        assert_eq!(conv_mma_split_rule(sm86, 2048, 512, 96), Some(3));
        assert_eq!(conv_mma_split_rule(sm86, 2048, 512, 256), Some(3));
        assert_eq!(conv_mma_split_rule(sm86, 1152, 128, 1600), Some(2));
        assert_eq!(conv_mma_split_rule(sm86, 2048, 512, 576), Some(2));
        assert_eq!(conv_mma_split_rule(sm86, 2048, 512, 577), None);
        assert_eq!(conv_mma_split_rule(sm86, 576, 64, 1600), Some(3));
        assert_eq!(conv_mma_split_rule(sm86, 288, 32, 1600), Some(3));
        assert_eq!(conv_mma_split_rule(sm86, 512, 256, 400), Some(3));
        // a short sum, or a middle one over more than 28 tiles, stays whole: the 4-image cells lose there
        assert_eq!(conv_mma_split_rule(sm86, 256, 256, 400), None);
        assert_eq!(conv_mma_split_rule(sm86, 576, 128, 1600), None);
        assert_eq!(conv_mma_split_rule(sm86, 384, 128, 1600), None);
        // the estimator's 512 -> 2048 at 96 positions: 64 tiles of a sum of 512
        assert_eq!(conv_mma_split_rule(sm86, 512, 2048, 96), None);
        assert_eq!(conv_mma_split_rule(sm86, 1152, 64, 0), None);
        // no other target has rows yet
        assert_eq!(conv_mma_split_rule(Target::Sm89, 1152, 128, 400), None);
        // the bound covers every image size up to the largest
        for (k, filters, largest) in [
            (1152_u64, 128_u64, 6400_u64),
            (2048, 512, 576),
            (2048, 512, 96),
            (1152, 51, 1600),
            (4096, 8, 100_000),
            (576, 64, 6400),
            (288, 32, 6400),
            (512, 256, 1600),
        ] {
            for target in [gb10, sm86] {
                let bound = conv_mma_split_elements(target, k, filters, largest);
                for pixels in 1..=largest {
                    let need = conv_mma_split_rule(target, k, filters, pixels)
                        .map_or(0, |splits| conv_mma_split_k(k, splits).1 * filters * pixels);
                    assert!(
                        need <= bound,
                        "{target:?} k {k} filters {filters} at {pixels}: {need} > {bound}"
                    );
                }
            }
        }
        assert_eq!(conv_mma_split_elements(gb10, 576, 64, 1600), 0);
        assert_eq!(conv_mma_split_elements(sm86, 256, 256, 1600), 0);
        assert_eq!(conv_mma_split_elements(Target::Sm89, 1152, 128, 1600), 0);
    }
}
