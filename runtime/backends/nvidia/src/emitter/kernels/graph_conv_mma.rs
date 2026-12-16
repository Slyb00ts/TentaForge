// =============================================================================
// File: graph_conv_mma.rs
// Description: The graph Conv as an implicit GEMM on the matrix unit: every input value an output pixel reads and every
//              weight of a filter is carried as two `f16` terms (the rounded value and the rounded remainder) as it is
//              staged; `mma.m16n8k16` multiplies the terms and sums in `f32`, the bias added last in `f32`.
// Example: graph_conv_mma::conv_mma(Target::Sm86, ConvMmaOperands::HalfPair, ConvMmaTile::Wide, None)?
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
//! **Layout.** A block of 128 threads computes a tile of pixels by filters ([`ConvMmaTile`]: 64 by 64, or 128 by 32, 24 or 16)
//! in stages of 32 `k`: each thread loads two `k` of an eighth of the tile's pixels and of its filters, rounds them into the
//! terms in shared memory (rows of 20 words against bank conflicts), then four warps of 32 pixels by 8 to 32 filters run three
//! `mma` a fragment per 16 `k`. The loads of the next stage are in flight while the products of this one run. The tile decides
//! which outputs a block computes, never an output's sum, so every tile answers the same bits. Dilated, strided and padded Convs take the same kernel: a tap's position is computed from the
//! output pixel and the tap.

use super::graph_program::{
    Ahead, CONV_WORDS, ChainStep, Stored, conv_operands, emit_chain_steps, emit_load, emit_store,
    emit_stored_address, matmul_operands, stored_name, tail_inputs, tail_width, width_of,
};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, Target};

/// Threads of one block.
pub const CONV_MMA_BLOCK: u32 = 128;
/// Pixels of the wide tile ([`ConvMmaTile::Wide`]), the tile the split's and the matrix unit's rules count in.
pub const CONV_MMA_PIXELS: u64 = 64;
/// Filters of the wide tile ([`ConvMmaTile::Wide`]).
pub const CONV_MMA_FILTERS: u64 = 64;
const STAGE_K: u32 = 32;
const ROW_WORDS: u32 = 20;
const ROW_BYTES: u32 = ROW_WORDS * 4;

/// **The pixels by filters one block of the matrix unit's Conv computes.** Four warps of 32 pixels each: the wide tile sets them two
/// by two over 32 filters a warp, a narrow tile stacks them along 128 pixels, each warp over all of the tile's filters. Every output is
/// a function of its own pixel and filter alone (the module's definition), so a tile moves no bit; a narrow tile only leaves out the
/// filters a Conv of few filters does not have, which the wide tile computes as padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConvMmaTile {
    /// 64 pixels by 64 filters: the split's and the MatMul's tile, and a whole Conv's where the target's rule names no other.
    Wide,
    /// 128 pixels by 32 filters.
    Narrow32,
    /// 128 pixels by 24 filters.
    Narrow24,
    /// 128 pixels by 16 filters.
    Narrow16,
}

/// Every tile, in the order a load builds them.
pub const CONV_MMA_TILES: [ConvMmaTile; 4] = [
    ConvMmaTile::Wide,
    ConvMmaTile::Narrow16,
    ConvMmaTile::Narrow24,
    ConvMmaTile::Narrow32,
];

impl ConvMmaTile {
    /// Pixels a block computes.
    #[must_use]
    pub const fn pixels(self) -> u64 {
        match self {
            Self::Wide => CONV_MMA_PIXELS,
            Self::Narrow32 | Self::Narrow24 | Self::Narrow16 => 128,
        }
    }

    /// Filters a block computes.
    #[must_use]
    pub const fn filters(self) -> u64 {
        match self {
            Self::Wide => CONV_MMA_FILTERS,
            Self::Narrow32 => 32,
            Self::Narrow24 => 24,
            Self::Narrow16 => 16,
        }
    }

    /// The warps set along the pixels (the rest along the filters).
    const fn warps_on_pixels(self) -> u32 {
        match self {
            Self::Wide => 2,
            Self::Narrow32 | Self::Narrow24 | Self::Narrow16 => 4,
        }
    }

    /// The `n8` fragments of filters one warp computes.
    #[allow(clippy::cast_possible_truncation)]
    const fn warp_fragments(self) -> u32 {
        (self.filters() / 8) as u32 / (4 / self.warps_on_pixels())
    }

    /// The tile's name in a kernel's: none for the wide tile.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Wide => "",
            Self::Narrow32 => "_128x32",
            Self::Narrow24 => "_128x24",
            Self::Narrow16 => "_128x16",
        }
    }
}

/// The Conv kernel's name of `operands` on `tile`, without a tail: [`ConvMmaOperands::kernel_name`] then the tile's
/// [`ConvMmaTile::label`].
#[must_use]
pub fn conv_mma_name(operands: ConvMmaOperands, tile: ConvMmaTile) -> String {
    format!("{}{}", operands.kernel_name(), tile.label())
}

/// The threads a launch needs for a Conv with `total` outputs and `filters` output channels on `tile`: a block of
/// [`CONV_MMA_BLOCK`] for each tile of pixels by filters.
#[must_use]
pub fn conv_mma_threads(total: u64, filters: u64, tile: ConvMmaTile) -> u64 {
    let pixels = total / filters.max(1);
    pixels.div_ceil(tile.pixels()) * filters.div_ceil(tile.filters()) * u64::from(CONV_MMA_BLOCK)
}

/// A row of [`conv_mma_tile`]: a Conv of at most `max_filters` filters over at least `min_pixels` positions of one image runs `tile`.
struct TileRow {
    max_filters: u64,
    min_pixels: u64,
    tile: ConvMmaTile,
}

/// The RTX 3090's rows, measured by `examples/conv_mma_tile_rows` on card 4, one and four images a launch, on PP-OCR v5 detection's Convs of
/// 12 to 48 filters and on Convs of 16 and 32 filters of the YOLO family's shapes (`evidence/TF-P02-104/sm86-conv-mma-narrow-tiles-20261201.md`):
/// a tile as wide as the filters wins over many positions, and over few the 128 x 16 tile, whose more blocks fill the card; 48 filters keep
/// the wide tile.
const SM86_TILE_ROWS: [TileRow; 4] = [
    TileRow {
        max_filters: 16,
        min_pixels: 0,
        tile: ConvMmaTile::Narrow16,
    },
    TileRow {
        max_filters: 24,
        min_pixels: 14_400,
        tile: ConvMmaTile::Narrow24,
    },
    TileRow {
        max_filters: 32,
        min_pixels: 25_600,
        tile: ConvMmaTile::Narrow32,
    },
    TileRow {
        max_filters: 32,
        min_pixels: 0,
        tile: ConvMmaTile::Narrow16,
    },
];

/// The GB10's rows, measured by `examples/conv_mma_tile_rows` twice, one and four images a launch, on the same shapes
/// (`evidence/TF-P02-104/gb10-conv-mma-narrow-tiles-20261202.md`): a tile as wide as the filters is fastest or within 10 % of the fastest
/// up to 24 filters at every size timed, and 32 filters take the 128 x 32 tile from 3,600 positions (sm_86 from 25,600); below, the
/// 128 x 16 tile; 48 filters keep the wide tile.
const SM121A_TILE_ROWS: [TileRow; 4] = [
    TileRow {
        max_filters: 16,
        min_pixels: 0,
        tile: ConvMmaTile::Narrow16,
    },
    TileRow {
        max_filters: 24,
        min_pixels: 0,
        tile: ConvMmaTile::Narrow24,
    },
    TileRow {
        max_filters: 32,
        min_pixels: 3_600,
        tile: ConvMmaTile::Narrow32,
    },
    TileRow {
        max_filters: 32,
        min_pixels: 0,
        tile: ConvMmaTile::Narrow16,
    },
];

/// The rows of `target`, first match wins.
const fn tile_rows(target: Target) -> &'static [TileRow] {
    match target {
        Target::Sm86 => &SM86_TILE_ROWS,
        Target::Sm121a => &SM121A_TILE_ROWS,
        Target::Sm89 => &[],
    }
}

/// **The tile a whole matrix-unit Conv of `filters` filters over `pixels` positions of one image runs on `target`**: the first row of the
/// target's constant table that holds both, else [`ConvMmaTile::Wide`]. A function of the target and the shape of one image alone, never of
/// the batch; since a tile moves no bit, the table is speed only. A split Conv and a MatMul run the wide tile.
///
/// | target | rows |
/// | --- | --- |
/// | `Sm86` | up to 16 filters: 128 x 16; up to 24 from 14,400 positions: 128 x 24; up to 32 from 25,600 positions: 128 x 32; up to 32 below: 128 x 16 (`SM86_TILE_ROWS`) |
/// | `Sm121a` | up to 16 filters: 128 x 16; up to 24: 128 x 24; up to 32 from 3,600 positions: 128 x 32; up to 32 below: 128 x 16 (`SM121A_TILE_ROWS`) |
/// | `Sm89` | none until the card measures its rows |
#[must_use]
pub fn conv_mma_tile(target: Target, filters: u64, pixels: u64) -> ConvMmaTile {
    tile_rows(target)
        .iter()
        .find(|row| filters <= row.max_filters && pixels >= row.min_pixels)
        .map_or(ConvMmaTile::Wide, |row| row.tile)
}

/// The tiles a load builds on `target`: the wide tile, then every tile its rows name, once each.
#[must_use]
pub fn conv_mma_tiles(target: Target) -> Vec<ConvMmaTile> {
    let mut tiles = vec![ConvMmaTile::Wide];
    for row in tile_rows(target) {
        if !tiles.contains(&row.tile) {
            tiles.push(row.tile);
        }
    }
    tiles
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
    /// The input (a MatMul's right operand) as [`Self::Half`]'s one term and the weights (its left operand) as [`Self::HalfPair`]'s
    /// two: two products a 16-step, `x * w_lo` then `x * w_hi`, the order of the pair road's lean stage (`graph_conv_mma_f16x2`; the
    /// speech word of the ADR-0050 amendment of 2026-12-16). A `binary16` input with no infinity answers the pair road's bits.
    WeightPair,
}

impl ConvMmaOperands {
    /// The Conv kernel's name without a tail.
    #[must_use]
    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::HalfPair => "graph_conv_mma_f16x3",
            Self::Half => "graph_conv_mma_f16",
            Self::Brain => "graph_conv_mma_bf16",
            Self::WeightPair => "graph_conv_mma_f16x2",
        }
    }

    /// The split Conv kernel's name ([`conv_mma_split`]).
    #[must_use]
    pub const fn split_kernel_name(self) -> &'static str {
        match self {
            Self::HalfPair => "graph_conv_mma_split_f16x3",
            Self::Half => "graph_conv_mma_split_f16",
            Self::Brain => "graph_conv_mma_split_bf16",
            Self::WeightPair => "graph_conv_mma_split_f16x2",
        }
    }

    /// The MatMul kernel's name ([`matmul_mma`]).
    #[must_use]
    pub const fn matmul_kernel_name(self) -> &'static str {
        match self {
            Self::HalfPair => "graph_matmul_mma_f16x3",
            Self::Half => "graph_matmul_mma_f16",
            Self::Brain => "graph_matmul_mma_bf16",
            Self::WeightPair => "graph_matmul_mma_f16x2",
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
    /// One value an image's pixel (an operand of `[N, 1, H, W]` broadcast over the filters, a speech model's mask over its frames), read at
    /// `n * H * W + pixel` of the output element `(n, filter, pixel)`.
    Position,
    /// One value a pixel, the same in every image (an operand of `[H, W]` broadcast over the images and the filters; a MatMul's `[n]` bias
    /// over its rows and batches), read at the `pixel` of the output element `(n, filter, pixel)`.
    Pixel,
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

/// Builds the matrix unit's Conv of `operands` on `tile` ([`conv_mma_name`]; NCHW, weights `[M][C][kh][kw]`, one group): pointers `x w bias
/// out`, words [`CONV_WORDS`]; launch [`conv_mma_threads`] of the same tile in blocks of [`CONV_MMA_BLOCK`]. With a `tail` the kernel also runs that chain on
/// each output element and writes the chain's result (see [`ConvTail`]); the Conv's sums and the chain's operations are exactly those of the two
/// kernels it replaces. `widths` are the stored widths of `x`, `out` and the tail's inputs ([`conv_operands`], [`Stored`]): a `binary16` input
/// is rounded into its terms in `binary16` (`hi` clamped to ±65504, `lo = h - hi`), the bits the `binary32` road gives its widened value, so
/// its sums are those of the `binary32` kernel on the same values. Its remainder is `+0` but for an infinity or a NaN, and a stage whose
/// every staged remainder of the input is `+0` (the barrier's OR) skips the products `x_lo * w_hi`: their terms are exact zeros (or a NaN where
/// `w_hi` is one, which `x_hi * w_hi` carries too) and an accumulator is never `-0`, so no bit moves.
///
/// # Errors
/// A builder error, or more widths than activation operands.
#[allow(clippy::too_many_lines)]
pub fn conv_mma(
    target: Target,
    operands: ConvMmaOperands,
    tile: ConvMmaTile,
    tail: Option<&ConvTail>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    let name = tail.map_or_else(|| conv_mma_name(operands, tile), |tail| tail.name.clone());
    mma_kernel(
        target,
        (operands, tile),
        tail,
        Road::Conv,
        &stored_name(&name, widths, conv_operands(tail))?,
        MmaWidths {
            x: width_of(widths, 0),
            w: Stored::F32,
            out: width_of(widths, 1),
            tins: tail_inputs(widths, 2),
        },
    )
}

/// The stored widths of [`mma_kernel`]'s operands: the input, the weights (a MatMul's left operand), the output and a tail's inputs.
#[derive(Clone, Copy)]
struct MmaWidths<'a> {
    x: Stored,
    w: Stored,
    out: Stored,
    tins: &'a [Stored],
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
/// `widths` is the stored width of `x` alone: the slices are sums and stay `binary32`.
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn conv_mma_split(
    target: Target,
    operands: ConvMmaOperands,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    mma_kernel(
        target,
        (operands, ConvMmaTile::Wide),
        None,
        Road::Split,
        &stored_name(operands.split_kernel_name(), widths, 1)?,
        MmaWidths {
            x: width_of(widths, 0),
            w: Stored::F32,
            out: Stored::F32,
            tins: &[],
        },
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
    splits * conv_mma_threads(total, filters, ConvMmaTile::Wide) / u64::from(CONV_MMA_BLOCK)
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
/// [`matmul_mma_blocks`] blocks of [`CONV_MMA_BLOCK`] threads. `widths` are the stored widths of `x`, `w` and `out` (both operands of a
/// MatMul are graph values).
///
/// # Errors
/// A builder error, or more widths than activation operands.
pub fn matmul_mma(
    target: Target,
    operands: ConvMmaOperands,
    tail: Option<&ConvTail>,
    widths: &[Stored],
) -> Result<PtxKernel, EmitError> {
    mma_kernel(
        target,
        (operands, ConvMmaTile::Wide),
        tail,
        Road::MatMul,
        &stored_name(
            tail.map_or(operands.matmul_kernel_name(), |tail| tail.name.as_str()),
            widths,
            matmul_operands(tail),
        )?,
        MmaWidths {
            x: width_of(widths, 0),
            w: width_of(widths, 1),
            out: width_of(widths, 2),
            tins: widths.get(3..).unwrap_or(&[]),
        },
    )
}

/// **Whether a graph's MatMul of `m` rows by `n` columns a batch runs [`matmul_mma`] in `operands`**: one term on every shape (the
/// word of the ADR-0050 amendment of 2026-12-01); the pairs where one batch's product fills a 64 x 64 tile on both sides, `m` and `n`
/// at least 64 (the amendment of 2026-12-04). A function of one batch's shape alone, never of the batches, so a request's rows answer
/// the same bits alone and beside others. Measured on the GB10 by `examples/matmul_mma_speech`: the pairs run Supertonic-3's estimator's
/// MatMuls of 64 rows and columns and more 1.2 to 2.5 times faster than the exact tiled kernel, and its 50-row style MatMul 0.8 times.
#[must_use]
pub fn matmul_mma_applies(operands: ConvMmaOperands, m: u64, n: u64) -> bool {
    match operands {
        ConvMmaOperands::HalfPair | ConvMmaOperands::WeightPair => {
            m >= CONV_MMA_FILTERS && n >= CONV_MMA_PIXELS
        }
        ConvMmaOperands::Half | ConvMmaOperands::Brain => true,
    }
}

/// The blocks of [`matmul_mma`] for `m` rows, `n` columns and `batches` batches: a block a 64 x 64 tile of one batch.
#[must_use]
pub fn matmul_mma_blocks(m: u64, n: u64, batches: u64) -> u64 {
    batches * m.div_ceil(CONV_MMA_FILTERS) * n.div_ceil(CONV_MMA_PIXELS)
}

/// The kernel behind [`conv_mma`] and [`matmul_mma`]: a MatMul is a 1x1 Conv of one batch a block, its batch's operand offsets added
/// to the input's and the weights' addresses and its output offset to the store's. A split and a MatMul run the wide tile.
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn mma_kernel(
    target: Target,
    (operands, tile): (ConvMmaOperands, ConvMmaTile),
    tail: Option<&ConvTail>,
    road: Road,
    name: &str,
    widths: MmaWidths<'_>,
) -> Result<PtxKernel, EmitError> {
    let (matmul, split) = (road == Road::MatMul, road == Road::Split);
    debug_assert!(!split || tail.is_none(), "a split's tail is the combine's");
    if matmul && tail.is_some_and(|tail| tail.inputs.contains(&TailInput::Position)) {
        return Err(EmitError::BadOperand(
            "a MatMul's tail reads no value an image's pixel",
        ));
    }
    debug_assert!(road == Road::Conv || tile == ConvMmaTile::Wide);
    // the weights carry two terms under the pairs and under `WeightPair`, the input two under the pairs alone
    let pair = matches!(
        operands,
        ConvMmaOperands::HalfPair | ConvMmaOperands::WeightPair
    );
    let x_pair = operands == ConvMmaOperands::HalfPair;
    // the tile: its pixels and filters, the staging slots of a thread (a row each eighth), the shared tiles' offsets and a warp's share
    let (tile_pixels, tile_filters) = (tile.pixels(), tile.filters());
    let (pixel_slots, filter_slots) = ((tile_pixels / 8) as usize, (tile_filters / 8) as usize);
    let (x_tile, w_tile) = (0, tile_pixels as u32 * ROW_BYTES);
    let lo_offset = (tile_pixels + tile_filters) as u32 * ROW_BYTES;
    let fragments = tile.warp_fragments() as usize;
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
    k.shared(2 * lo_offset, 0);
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
    k.line(format!("add.u32 {nbx}, {npix}, {};", tile_pixels - 1));
    k.line(format!("div.u32 {nbx}, {nbx}, {tile_pixels};"));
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
    // staging roles: pixel/filter `lo + 8 i` of the tile, the k pair `kp` of the stage
    let (lo, kp) = (r32(&mut k), r32(&mut k));
    k.line(format!("and.b32 {lo}, {tid}, 7;"));
    k.line(format!("shr.u32 {kp}, {tid}, 3;"));
    let tile_pixel0 = r32(&mut k);
    k.line(format!(
        "mad.lo.u32 {tile_pixel0}, {bx}, {tile_pixels}, {lo};"
    ));
    let tile_filter0 = r32(&mut k);
    k.line(format!(
        "mad.lo.u32 {tile_filter0}, {by}, {tile_filters}, {lo};"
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
    for i in 0..pixel_slots as u32 {
        let (valid, r0, c0, nb) = (pred(&mut k), r32(&mut k), r32(&mut k), r32(&mut k));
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
        pixel_valid.push(valid);
        row0.push(r0);
        col0.push(c0);
        image_base.push(nb);
    }
    for i in 0..filter_slots as u32 {
        let (fvalid, fb) = (pred(&mut k), r32(&mut k));
        k.line(format!("add.u32 {t0}, {tile_filter0}, {};", 8 * i));
        k.line(format!("setp.lt.u32 {fvalid}, {t0}, {filters};"));
        k.line(format!("mul.lo.u32 {fb}, {t0}, {ktot};"));
        if matmul {
            k.line(format!("add.u32 {fb}, {fb}, {a_off};"));
        }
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
    if tile.warps_on_pixels() == 4 {
        k.line(format!("mov.u32 {wm}, {warp};"));
        k.line(format!("mov.u32 {wn}, 0;"));
    } else {
        k.line(format!("and.b32 {wm}, {warp}, 1;"));
        k.line(format!("shr.u32 {wn}, {warp}, 1;"));
    }
    let (frag_a, frag_b, tmp) = (rd(&mut k), rd(&mut k), r32(&mut k));
    k.line(format!("mul.lo.u32 {tmp}, {wm}, 32;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {g};"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, {ROW_WORDS}, {t};"));
    k.line(format!("shl.b32 {tmp}, {tmp}, 2;"));
    k.line(format!("cvt.u64.u32 {frag_a}, {tmp};"));
    k.line(format!("add.u64 {frag_a}, {frag_a}, {sm};"));
    k.line(format!("mul.lo.u32 {tmp}, {wn}, {};", 8 * fragments));
    k.line(format!("add.u32 {tmp}, {tmp}, {g};"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, {ROW_WORDS}, {t};"));
    k.line(format!("shl.b32 {tmp}, {tmp}, 2;"));
    k.line(format!("cvt.u64.u32 {frag_b}, {tmp};"));
    k.line(format!("add.u64 {frag_b}, {frag_b}, {sm};"));
    k.line(format!("add.u64 {frag_b}, {frag_b}, {w_tile};"));
    // accumulators: two `m16` fragments of pixels by the warp's `n8` fragments of filters
    let acc: [Vec<[Reg; 4]>; 2] = std::array::from_fn(|_| {
        (0..fragments)
            .map(|_| std::array::from_fn(|_| f32r(&mut k)))
            .collect()
    });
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
    // a load lands a stage ahead of its staging (a `binary16` one in a register of its own, [`Ahead`])
    let ahead = |k: &mut KernelBuilder, width: Stored| -> [Ahead; 2] {
        let pair = [f32r(k), f32r(k)];
        pair.map(|value| Ahead::new(k, value, width))
    };
    let loaded_x: Vec<[Ahead; 2]> = (0..pixel_slots).map(|_| ahead(&mut k, widths.x)).collect();
    let loaded_w: Vec<[Ahead; 2]> = (0..filter_slots).map(|_| ahead(&mut k, widths.w)).collect();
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
        for i in 0..pixel_slots {
            for e in 0..2 {
                let v = loaded_x[i][e];
                v.zero(k);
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
                emit_stored_address(k, addr, x, idx, widths.x);
                v.load(k, &format!("@{ok} "), &addr.to_string());
            }
        }
        for i in 0..filter_slots {
            for e in 0..2 {
                let v = loaded_w[i][e];
                v.zero(k);
                k.line(format!(
                    "and.pred {ok}, {}, {};",
                    filter_valid[i], kvalid[e]
                ));
                k.line(format!("add.u32 {idx}, {}, {};", filter_base[i], kk[e]));
                emit_stored_address(k, addr, w, idx, widths.w);
                v.load(k, &format!("@{ok} "), &addr.to_string());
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
    // a `binary16` operand staged as binary16 terms is rounded in its own type: `hi = clamp(h)` to ±65504 and `lo = h - hi`, the bits
    // of the `binary32` road on its widened value (a finite value is its own term and its remainder `+0`, an infinity ±65504 and the
    // infinity, a NaN the canonical NaN in both terms), with no conversion
    let half_terms =
        operands != ConvMmaOperands::Brain && (widths.x == Stored::F16 || widths.w == Stored::F16);
    let bounds = half_terms.then(|| {
        let (top, bottom, raw) = (r32(&mut k), r32(&mut k), r32(&mut k));
        k.line(format!("mov.b32 {top}, 0x7bff7bff;"));
        k.line(format!("mov.b32 {bottom}, 0xfbfffbff;"));
        (top, bottom, raw)
    });
    // a `binary16` input's remainders are `+0` but for an infinity or a NaN: a stage whose every remainder of the block's input is `+0`
    // skips the products `x_lo * w_hi` (the barrier's OR of the threads' remainder bits), whose terms are exact zeros (or a NaN where
    // `w_hi` is one, and `x_hi * w_hi` is then that NaN too): an accumulator is `+0` or nonzero, never `-0`, so adding them moves no bit
    let lean =
        (x_pair && widths.x == Stored::F16).then(|| (r32(&mut k), pred(&mut k), pred(&mut k)));
    if let Some((bits, _, _)) = lean {
        k.line(format!("mov.b32 {bits}, 0;"));
    }
    for (values, hi_at, width) in [(&loaded_x, x_tile, widths.x), (&loaded_w, w_tile, widths.w)] {
        let x_operand = hi_at == x_tile;
        for (i, ahead) in values.iter().enumerate() {
            let at = hi_at + i as u32 * 8 * ROW_BYTES;
            if let Some((top, bottom, raw)) = bounds.filter(|_| width == Stored::F16) {
                k.line(format!(
                    "mov.b32 {raw}, {{{}, {}}};",
                    ahead[0].raw, ahead[1].raw
                ));
                k.line(format!("min.NaN.f16x2 {packed}, {raw}, {top};"));
                k.line(format!("max.NaN.f16x2 {packed}, {packed}, {bottom};"));
                k.line(format!("st.shared.b32 [{stage_a}+{at}], {packed};"));
                if pair && (x_pair || !x_operand) {
                    k.line(format!("sub.rn.f16x2 {raw}, {raw}, {packed};"));
                    k.line(format!(
                        "st.shared.b32 [{stage_a}+{}], {raw};",
                        lo_offset + at
                    ));
                    if let Some((bits, _, _)) = lean.filter(|_| x_operand) {
                        k.line(format!("or.b32 {bits}, {bits}, {raw};"));
                    }
                }
                continue;
            }
            for one in ahead {
                one.widen(&mut k);
            }
            let two = [ahead[0].value, ahead[1].value];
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
            k.line(format!("st.shared.b32 [{stage_a}+{at}], {packed};"));
            if let Some(lo_regs) = lo_regs.as_ref().filter(|_| x_pair || !x_operand) {
                emit_residual(&mut k, &two, packed, lo_regs);
                k.line(format!(
                    "st.shared.b32 [{stage_a}+{}], {};",
                    lo_offset + at,
                    lo_regs.packed
                ));
            }
        }
    }
    if let Some((bits, mine, any)) = lean {
        k.line(format!("setp.ne.b32 {mine}, {bits}, 0;"));
        k.line(format!("bar.red.or.pred {any}, 0, {mine};"));
    } else {
        k.line("bar.sync 0;");
    }
    k.line(format!("add.u32 {knext}, {kbase}, {STAGE_K};"));
    emit_loads(&mut k, knext);
    // two 16-steps of k
    let a = [
        [r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k)],
        [r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k)],
    ];
    let b: Vec<[Reg; 2]> = (0..fragments).map(|_| [r32(&mut k), r32(&mut k)]).collect();
    let a_lo = [
        [r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k)],
        [r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k)],
    ];
    let b_lo: Vec<[Reg; 2]> = (0..fragments).map(|_| [r32(&mut k), r32(&mut k)]).collect();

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
                for nt in 0..fragments {
                    if operands == ConvMmaOperands::Brain {
                        k.mma_bf16_m16n8k16(acc[mt][nt], a[mt], b[nt])?;
                    } else {
                        k.mma_f16_m16n8k16_to(acc[mt][nt], a[mt], b[nt], acc[mt][nt])?;
                    }
                }
            }
            continue;
        }
        // one term of the input: the lean road's products, `x * w_lo` then `x * w_hi`, on every stage
        if !x_pair {
            for (nt, frag) in b_lo.iter().enumerate() {
                let base = lo_offset + nt as u32 * 8 * ROW_BYTES + ks * 32;
                k.line(format!("ld.shared.b32 {}, [{frag_b}+{base}];", frag[0]));
                k.line(format!(
                    "ld.shared.b32 {}, [{frag_b}+{}];",
                    frag[1],
                    base + 16
                ));
            }
            for mt in 0..2 {
                for nt in 0..fragments {
                    k.mma_f16_m16n8k16_to(acc[mt][nt], a[mt], b_lo[nt], acc[mt][nt])?;
                    k.mma_f16_m16n8k16_to(acc[mt][nt], a[mt], b[nt], acc[mt][nt])?;
                }
            }
            continue;
        }
        // the lean road (every remainder of the stage's input `+0`): the products of `x_hi` alone, in the same order; the vote is the
        // barrier's reduction, the same in every thread of the block, so its branch is uniform (`bra.uni`)
        if let Some((_, _, any)) = lean {
            for (nt, frag) in b_lo.iter().enumerate() {
                let base = lo_offset + nt as u32 * 8 * ROW_BYTES + ks * 32;
                k.line(format!("ld.shared.b32 {}, [{frag_b}+{base}];", frag[0]));
                k.line(format!(
                    "ld.shared.b32 {}, [{frag_b}+{}];",
                    frag[1],
                    base + 16
                ));
            }
            k.line(format!("@{any} bra.uni LFULL{ks};"));
            for mt in 0..2 {
                for nt in 0..fragments {
                    k.mma_f16_m16n8k16_to(acc[mt][nt], a[mt], b_lo[nt], acc[mt][nt])?;
                    k.mma_f16_m16n8k16_to(acc[mt][nt], a[mt], b[nt], acc[mt][nt])?;
                }
            }
            k.line(format!("bra.uni LDONE{ks};"));
            k.label(&format!("LFULL{ks}"))?;
        }
        for (mt, frag) in a_lo.iter().enumerate() {
            let base = lo_offset + mt as u32 * 16 * ROW_BYTES + ks * 32;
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
        if lean.is_none() {
            for (nt, frag) in b_lo.iter().enumerate() {
                let base = lo_offset + nt as u32 * 8 * ROW_BYTES + ks * 32;
                k.line(format!("ld.shared.b32 {}, [{frag_b}+{base}];", frag[0]));
                k.line(format!(
                    "ld.shared.b32 {}, [{frag_b}+{}];",
                    frag[1],
                    base + 16
                ));
            }
        }
        for mt in 0..2 {
            for nt in 0..fragments {
                k.mma_f16_m16n8k16_to(acc[mt][nt], a_lo[mt], b[nt], acc[mt][nt])?;
                k.mma_f16_m16n8k16_to(acc[mt][nt], a[mt], b_lo[nt], acc[mt][nt])?;
                k.mma_f16_m16n8k16_to(acc[mt][nt], a[mt], b[nt], acc[mt][nt])?;
            }
        }
        if lean.is_some() {
            k.label(&format!("LDONE{ks}"))?;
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
    // the index `n * hw + pixel` of each row, where the tail reads a value an image's pixel, and the row's pixel, where it reads one value a
    // pixel of every image (a MatMul's row is a column of one batch: its image is zero, its pixel the column)
    let positions = tail.is_some_and(|tail| tail.inputs.contains(&TailInput::Position));
    let pixels = tail.is_some_and(|tail| tail.inputs.contains(&TailInput::Pixel));
    let row_at: [[Reg; 2]; 2] = std::array::from_fn(|_| std::array::from_fn(|_| r32(&mut k)));
    let row_pix: [[Reg; 2]; 2] = std::array::from_fn(|_| std::array::from_fn(|_| r32(&mut k)));
    for mt in 0..2_u32 {
        for h in 0..2_u32 {
            k.line(format!("mad.lo.u32 {pr}, {wm}, 32, {};", mt * 16 + h * 8));
            k.line(format!("add.u32 {pr}, {pr}, {g};"));
            k.line(format!("mad.lo.u32 {pr}, {bx}, {tile_pixels}, {pr};"));
            k.line(format!(
                "setp.lt.u32 {}, {pr}, {npix};",
                row_ok[mt as usize][h as usize]
            ));
            if positions {
                k.line(format!(
                    "mov.u32 {}, {pr};",
                    row_at[mt as usize][h as usize]
                ));
            }
            k.line(format!("div.u32 {nimg}, {pr}, {hw};"));
            k.line(format!("mul.lo.u32 {pix}, {nimg}, {hw};"));
            k.line(format!("sub.u32 {pix}, {pr}, {pix};"));
            if pixels {
                k.line(format!(
                    "mov.u32 {}, {pix};",
                    row_pix[mt as usize][h as usize]
                ));
            }
            let off = row_off[mt as usize][h as usize];
            k.line(format!("mul.lo.u32 {off}, {nimg}, {filters};"));
            k.line(format!("mad.lo.u32 {off}, {off}, {hw}, {pix};"));
            if matmul || split {
                k.line(format!("add.u32 {off}, {off}, {out_off};"));
            }
        }
    }
    for nt in 0..fragments as u32 {
        for e in 0..2_u32 {
            // filter of (nt, e) for this lane
            k.line(format!(
                "mad.lo.u32 {f_base}, {wn}, {}, {};",
                8 * fragments,
                nt * 8 + e
            ));
            k.line(format!("mad.lo.u32 {f_base}, {t}, 2, {f_base};"));
            k.line(format!(
                "mad.lo.u32 {f_base}, {by}, {tile_filters}, {f_base};"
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
                    emit_stored_address(&mut k, addr, out, fidx, widths.out);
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
                                    TailInput::Position => row_at[mt as usize][h as usize],
                                    TailInput::Pixel => row_pix[mt as usize][h as usize],
                                };
                                let base = k.ld_param(&format!("tin{which}"))?;
                                let (value, at) = (f32r(k), rd(k));
                                let width = tail_width(tail, which, widths.tins, 0);
                                k.line(format!("mov.f32 {value}, 0f00000000;"));
                                emit_stored_address(k, at, base, index, width);
                                emit_load(k, &format!("@{store} "), value, &at.to_string(), width);
                                Ok(value)
                            },
                        )?
                    } else {
                        c
                    };
                    emit_store(
                        &mut k,
                        &format!("@{store} "),
                        &addr.to_string(),
                        result,
                        widths.out,
                    );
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
        let kernel = conv_mma(
            Target::Sm86,
            ConvMmaOperands::HalfPair,
            ConvMmaTile::Wide,
            None,
            &[],
        )
        .expect("kernel");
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
            let kernel =
                conv_mma(Target::Sm121a, operands, ConvMmaTile::Wide, None, &[]).expect("kernel");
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
            (ConvMmaOperands::WeightPair, 32),
        ] {
            let kernel = matmul_mma(Target::Sm121a, operands, None, &[]).expect("kernel");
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

    /// **A `binary16` input of the half pairs is staged in its own type and skips its zero remainders' products by a block's vote**: the
    /// input's terms are clamped and subtracted as `f16x2` (no `cvt.f32.f16` for it), the stage's barrier is `bar.red.or.pred` over the
    /// remainders' bits, and each 16-step has a lean road of two products a fragment beside the full road of three. A `binary32` input
    /// keeps `bar.sync` and three products a fragment, and the one-term modes keep their one (`WeightPair` its two, no vote).
    ///
    /// **Mutation.** Vote with `bar.sync`, drop the full road, take the lean road for a `binary32` input or for a one-term mode, or widen
    /// the input before rounding it: a count or a pattern below fails.
    #[test]
    fn a_half_input_of_the_pairs_skips_its_zero_remainders_by_a_vote() {
        use crate::emitter::kernels::graph_program::Stored::{F16, F32};
        for tile in CONV_MMA_TILES {
            let fragments = tile.warp_fragments() as usize;
            let half = conv_mma(
                Target::Sm121a,
                ConvMmaOperands::HalfPair,
                tile,
                None,
                &[F16, F32],
            )
            .expect("kernel");
            let text = half.image.text();
            assert_eq!(text.matches("bar.red.or.pred").count(), 1, "{tile:?}");
            assert_eq!(
                text.matches("mma.sync.aligned.").count(),
                2 * (2 * 2 + 2 * 3) * fragments,
                "{tile:?}"
            );
            assert!(text.contains("min.NaN.f16x2") && text.contains("sub.rn.f16x2"));
            // only the weights' remainders unpack a pair: the input is never widened
            let plain = conv_mma(Target::Sm121a, ConvMmaOperands::HalfPair, tile, None, &[])
                .expect("kernel");
            assert_eq!(
                text.matches("cvt.f32.f16").count(),
                plain.image.text().matches("cvt.f32.f16").count() * tile.filters() as usize
                    / (tile.pixels() + tile.filters()) as usize,
                "{tile:?}"
            );
            let wide = conv_mma(
                Target::Sm121a,
                ConvMmaOperands::HalfPair,
                tile,
                None,
                &[F32, F16],
            )
            .expect("kernel");
            let text = wide.image.text();
            assert!(!text.contains("bar.red"), "{tile:?}");
            assert_eq!(
                text.matches("mma.sync.aligned.").count(),
                2 * 2 * 3 * fragments
            );
            for operands in [
                ConvMmaOperands::Half,
                ConvMmaOperands::Brain,
                ConvMmaOperands::WeightPair,
            ] {
                let one =
                    conv_mma(Target::Sm121a, operands, tile, None, &[F16, F32]).expect("kernel");
                assert!(
                    !one.image.text().contains("bar.red"),
                    "{operands:?} {tile:?}"
                );
            }
        }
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
            (ConvMmaOperands::WeightPair, 32),
        ] {
            let kernel = conv_mma_split(Target::Sm121a, operands, &[]).expect("kernel");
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
            let whole =
                conv_mma(Target::Sm121a, operands, ConvMmaTile::Wide, None, &[]).expect("kernel");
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

    /// **A tile runs three `mma` a fragment a 16-step over its own fragments, two steps a stage, and stages its own rows**: 48 a
    /// stage for a warp of four `n8` fragments (the wide tile, 128 x 32), 36 for three (128 x 24), 24 for two (128 x 16); the shared
    /// memory holds the two terms of the tile's pixels and filters; the name carries the tile.
    ///
    /// **Mutation caught.** A tile given another warp's fragment count, the shared tiles sized for the wide tile, or two tiles that
    /// share a name.
    #[test]
    fn every_tile_runs_its_own_fragments() {
        for (tile, mmas, shared, name) in [
            (
                ConvMmaTile::Wide,
                48,
                2 * 128 * ROW_BYTES,
                "graph_conv_mma_f16x3",
            ),
            (
                ConvMmaTile::Narrow32,
                48,
                2 * 160 * ROW_BYTES,
                "graph_conv_mma_f16x3_128x32",
            ),
            (
                ConvMmaTile::Narrow24,
                36,
                2 * 152 * ROW_BYTES,
                "graph_conv_mma_f16x3_128x24",
            ),
            (
                ConvMmaTile::Narrow16,
                24,
                2 * 144 * ROW_BYTES,
                "graph_conv_mma_f16x3_128x16",
            ),
        ] {
            let kernel =
                conv_mma(Target::Sm86, ConvMmaOperands::HalfPair, tile, None, &[]).expect("kernel");
            let text = kernel.image.text();
            assert_eq!(
                text.matches("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32")
                    .count(),
                mmas,
                "{tile:?}"
            );
            assert!(
                text.contains(&format!(".shared .align 16 .b8 smem[{shared}];")),
                "{tile:?}"
            );
            assert_eq!(kernel.descriptor.name, name);
            // four warps of 32 pixels and the tile's filters, a block of the tile's pixels by its filters
            assert_eq!(
                u64::from(tile.warps_on_pixels())
                    * 32
                    * u64::from(tile.warp_fragments())
                    * 8
                    * u64::from(4 / tile.warps_on_pixels()),
                tile.pixels() * tile.filters(),
                "{tile:?}"
            );
            assert_eq!(
                conv_mma_threads(24 * 240 * 240, 24, tile),
                (240 * 240_u64).div_ceil(tile.pixels()) * 24_u64.div_ceil(tile.filters()) * 128
            );
        }
    }

    /// **A target's rule names only a tile its load builds, by the filters and the positions of one image**; a target with no rows
    /// runs the wide tile.
    ///
    /// **Mutation caught.** A row whose tile the load does not build, a row's bound moved, the rows' order changed, or a target given
    /// rows it has not measured.
    #[test]
    fn the_tile_rule_names_a_built_tile() {
        for target in [Target::Sm86, Target::Sm121a, Target::Sm89] {
            let built = conv_mma_tiles(target);
            assert_eq!(built[0], ConvMmaTile::Wide);
            for filters in 1..=200 {
                for pixels in [0, 1, 900, 3600, 14_399, 14_400, 25_599, 25_600, 230_400] {
                    let tile = conv_mma_tile(target, filters, pixels);
                    assert!(
                        built.contains(&tile),
                        "{target:?} {filters} {pixels}: {tile:?}"
                    );
                }
            }
        }
        let sm86 = Target::Sm86;
        assert_eq!(conv_mma_tiles(sm86), CONV_MMA_TILES);
        for (filters, pixels, tile) in [
            (1, 0, ConvMmaTile::Narrow16),
            (16, 230_400, ConvMmaTile::Narrow16),
            (17, 14_400, ConvMmaTile::Narrow24),
            (24, 57_600, ConvMmaTile::Narrow24),
            (24, 14_399, ConvMmaTile::Narrow16),
            (24, 3600, ConvMmaTile::Narrow16),
            (25, 25_600, ConvMmaTile::Narrow32),
            (32, 230_400, ConvMmaTile::Narrow32),
            (32, 25_599, ConvMmaTile::Narrow16),
            (32, 14_400, ConvMmaTile::Narrow16),
            (33, 230_400, ConvMmaTile::Wide),
            (48, 900, ConvMmaTile::Wide),
        ] {
            assert_eq!(
                conv_mma_tile(sm86, filters, pixels),
                tile,
                "{filters} {pixels}"
            );
        }
        let gb10 = Target::Sm121a;
        assert_eq!(conv_mma_tiles(gb10), CONV_MMA_TILES);
        for (filters, pixels, tile) in [
            (1, 0, ConvMmaTile::Narrow16),
            (16, 230_400, ConvMmaTile::Narrow16),
            (17, 0, ConvMmaTile::Narrow24),
            (24, 900, ConvMmaTile::Narrow24),
            (24, 57_600, ConvMmaTile::Narrow24),
            (25, 3600, ConvMmaTile::Narrow32),
            (32, 230_400, ConvMmaTile::Narrow32),
            (32, 3599, ConvMmaTile::Narrow16),
            (32, 900, ConvMmaTile::Narrow16),
            (33, 230_400, ConvMmaTile::Wide),
            (48, 57_600, ConvMmaTile::Wide),
        ] {
            assert_eq!(
                conv_mma_tile(gb10, filters, pixels),
                tile,
                "{filters} {pixels}"
            );
        }
        assert_eq!(conv_mma_tiles(Target::Sm89), [ConvMmaTile::Wide]);
        assert_eq!(conv_mma_tile(Target::Sm89, 24, 57_600), ConvMmaTile::Wide);
    }

    #[test]
    fn the_launch_is_a_block_a_tile_and_applies_to_a_long_enough_sum_of_one_group() {
        // 1x96x52x52 outputs of 96 filters: 43 pixel tiles by 2 filter tiles
        let total = 96 * 52 * 52;
        assert_eq!(conv_mma_threads(total, 96, ConvMmaTile::Wide), 43 * 2 * 128);
        assert_eq!(conv_mma_threads(1, 1, ConvMmaTile::Wide), 128);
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
