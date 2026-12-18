// =============================================================================
// File: q8_gemm_f16.rs
// Description: The Q8_0 product for prompt-sized batches with the activations kept at half precision: tile-major `s8`
//              weights against `f16` activations (the `f32` values rounded once by `f32_to_f16_rows`), so an input's
//              activations lose 11 bits a value, not the 7 of a per-32-block `s8` quantisation. Used by the encoders.
// Example: q8_gemm_f16_tiled(Target::Sm121a)?
// =============================================================================

//! **Arithmetic.** A weight code (`-128..=127`) is exact in `f16`, so a Q8_0 block's dot product is one pair of
//! `mma.m16n8k16.f16` over the block's 32 elements, accumulated in `f32`, and the block's `f32` scale is applied
//! after it: `out = sum over blocks, ascending, of fma(block_dot, scale, running)`. The activations are `f16` values (`f32`
//! values rounded to nearest-even once, by the caller: the only rounding in the product besides the `f32` accumulation). A weight word's
//! four codes are turned into two `f16x2` by the magic constant `1024 + (code + 128)`: no multiplication, the result
//! exact. The `k` order inside a block is permuted (lane `t` holds elements `4t..4t+3` of each half), which a dot
//! product does not see.
//!
//! **Tiling** as [`super::q8_gemm::q8_gemm_s8_tiled`]: a block is 128 weight rows by 64 tokens (eight warps of 16
//! rows), two `cp.async` stages of one block of 32 elements of `k` (the affine product's stage holds two blocks); for few
//! tokens ([`f16_small`]) the same kernel is built on blocks of 64 rows by 16 tokens with three stages. Parameters `w_codes` (tile-major as
//! [`super::q8_gemm::q8_tile_major_repack`]), `w_scale` (`f32`, `K / 32` a row), `x` (`f16`, `[M][K]`), `out`
//! (`f32`, `[M][N]`), `k`, `n`, `m`. `K` a multiple of 32, `N` of 16.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Weight rows a block covers.
pub const F16_TILE_ROWS: u32 = 128;
/// Tokens a block covers.
pub const F16_TILE_TOKENS: u32 = 64;
/// Warps (of 16 weight rows each) and tokens of a block of the small-token kernels. A product of few tokens is a serial
/// chain of `k / 64` stage iterations that costs the same whatever its tokens (15 ms of a 5-token jina encode on the
/// large tile), and the token tiles of eight a block walks are most of an iteration: the small kernels run blocks of 64
/// rows and 16 tokens, so a product of up to [`F16_SMALL_LIMIT`] tokens is more blocks of fewer tiles. The accumulation of
/// every output element is the large kernel's, block after block in ascending order, so the two kernels answer the same
/// bits (`examples/f16_small_product_check.rs`); above the limit the large tile's reuse of a weight tile across 64 tokens wins.
pub const F16_SMALL_WARPS: u32 = 4;
pub const F16_SMALL_TOKENS: u32 = 16;
/// The most tokens a product runs on the small-token kernels (measured on an RTX 3090: jina 5 tokens 15 -> 5 ms of product
/// time, 70 tokens 15 -> 5.4, 200 tokens 16.2 -> 10.2, 330 tokens 15.4 against about 17; at 565 tokens the large tile is 17.7 against 27.5).
pub const F16_SMALL_LIMIT: u32 = 320;
/// Whether a product of `m` tokens is within the small-token kernels' limit (it also needs a `k` of whole stages:
/// [`f16_small_launch_config`] answers `Some` for both).
#[must_use]
pub const fn f16_small(m: u32) -> bool {
    m <= F16_SMALL_LIMIT
}

/// The block geometry of a kernel: `warps` of 16 weight rows, `tokens` a block (a multiple of 8), the `stages` of its
/// `cp.async` ring and whether it is the small-token kernel (which names it).
#[derive(Clone, Copy)]
struct Geometry {
    warps: u32,
    tokens: u32,
    stages: u32,
    small: bool,
    /// Blocks of 32 elements of `k` one stage of the Q8 and of the affine product holds.
    q8_blocks: u32,
    affine_blocks: u32,
    /// The 16-row weight fragments a warp answers (1, or 2: each token fragment it reads feeds two `mma`).
    frags: u32,
    /// The activations staged by 8-byte copies in the order a lane reads them (its four halves of each `k16` half side
    /// by side), so one 16-byte read gives both halves of a token fragment.
    paired: bool,
}

impl Geometry {
    const LARGE: Self = Self {
        warps: F16_TILE_ROWS / 16,
        tokens: F16_TILE_TOKENS,
        stages: 2,
        small: false,
        q8_blocks: 1,
        affine_blocks: 2,
        frags: 1,
        paired: false,
    };
    /// The wide step tile ([`q8_step_gemm_f16_wide`]): 128 weight rows by 128 tokens, two blocks of `k` a stage.
    const STEPS_WIDE: Self = Self {
        warps: F16_TILE_ROWS / 16,
        tokens: STEP_WIDE_TOKENS,
        stages: 2,
        small: false,
        q8_blocks: 2,
        affine_blocks: 2,
        frags: 1,
        paired: false,
    };
    // three stages: 4.5 ms of product time on a 5-token jina encode against 5.4 with two
    /// The tiny step tile ([`q8_step_gemm_f16_tiny`]): one warp of 16 weight rows by 8 tokens, eight stages, the most
    /// blocks a short product's weights can be read by.
    const STEPS_TINY: Self = Self {
        warps: 1,
        tokens: 8,
        stages: 8,
        small: true,
        q8_blocks: 4,
        affine_blocks: 4,
        frags: 1,
        paired: false,
    };
    /// The pairs step tile ([`q8_step_gemm_f16_pairs`]): four warps of two 16-row fragments (128 rows) by
    /// [`STEP_PAIRS_TOKENS`] tokens, four stages, the activations paired.
    const STEPS_PAIRS: Self = Self {
        warps: 4,
        tokens: STEP_PAIRS_TOKENS,
        stages: 4,
        small: false,
        q8_blocks: 1,
        affine_blocks: 1,
        frags: 2,
        paired: true,
    };
    /// The half pairs step tile ([`q8_step_gemm_f16_pairs_half`]): two warps (64 rows), three stages, twice the blocks
    /// of a plane of few rows.
    const STEPS_PAIRS_HALF: Self = Self {
        warps: 2,
        stages: 3,
        ..Self::STEPS_PAIRS
    };
    /// The short half pairs step tile ([`q8_step_gemm_f16_pairs_half_short`]): the half tile on
    /// [`STEP_PAIRS_SHORT_TOKENS`] tokens.
    const STEPS_PAIRS_HALF_SHORT: Self = Self {
        tokens: STEP_PAIRS_SHORT_TOKENS,
        ..Self::STEPS_PAIRS_HALF
    };
    /// The long pairs step tile ([`StepTile::PairsLong`]): the pairs tile on [`STEP_PAIRS_LONG_TOKENS`] tokens.
    const STEPS_PAIRS_LONG: Self = Self {
        tokens: STEP_PAIRS_LONG_TOKENS,
        ..Self::STEPS_PAIRS
    };
    const SMALL: Self = Self {
        warps: F16_SMALL_WARPS,
        tokens: F16_SMALL_TOKENS,
        stages: 3,
        small: true,
        q8_blocks: 4,
        affine_blocks: 4,
        frags: 1,
        paired: false,
    };
    /// The geometry's `Q4_K` form: a stage of two blocks of `k` at least ([`StageLayout::of`]), so the four-warp pairs
    /// tile keeps three stages (the same `k` in flight as its Q8 form's four, within the 48 KB of a static array).
    const fn for_q4(self) -> Self {
        if self.paired && self.warps == 4 {
            Self { stages: 3, ..self }
        } else {
            self
        }
    }
    const fn threads(self) -> u32 {
        32 * self.warps
    }
    const fn rows(self) -> u32 {
        16 * self.warps * self.frags
    }
    /// Bytes of one 32-element block of the stage's weights (paired: each tile's rows laid whole, [`PAIRED_ROW_BYTES`]
    /// apart).
    const fn a_block(self) -> u32 {
        if self.paired {
            16 * PAIRED_ROW_BYTES * self.warps * self.frags
        } else {
            512 * self.warps * self.frags
        }
    }
}

/// **A `Q4_K` stage's block sums shared by its warps** (`build`): the registers that address them and their layout, a
/// unit (block `b`, token tile `j`) being `u = b tiles + j`, its eight floats rows `2u` and `2u + 1` of the pad, `stride`
/// bytes a row.
struct SharedSums {
    /// The lane's sums of the stage being read, and of the warp's first unit.
    read: Reg,
    write: Reg,
    /// The warp's first unit's token fragments in the stage being read.
    frags: Reg,
    /// The same three in the ring's first stage.
    lane_at: Reg,
    warp_at: Reg,
    frag_at: Reg,
    /// Lanes 0 to 3, which store a unit's sums (every row of a sum of ones holds the same eight).
    first: Reg,
    stride: u32,
    tiles: u32,
    /// The units a warp sums a stage.
    per: u32,
    warps: u32,
}

impl SharedSums {
    /// Loads the sums of tokens `2t`, `2t + 1` of block `block`'s token tile `j` into `dst`.
    fn read_into(&self, k: &mut KernelBuilder, dst: [Reg; 2], block: u32, j: u32) {
        k.line(format!(
            "ld.shared.v2.f32 {{{},{}}}, [{}+{}];",
            dst[0],
            dst[1],
            self.read,
            2 * (block * self.tiles + j) * self.stride
        ));
    }
}

/// The bytes a paired stage lays a weight row's 32 codes in: 48, so the eight rows of an `ldmatrix` read fall on distinct
/// banks.
const PAIRED_ROW_BYTES: u32 = 48;

/// Token tiles a group of CTAs walks together (see the grid decode).
const TOKEN_GROUP: u32 = 16;
/// The layout of one stage: `bps` Q8_0 blocks of 32 elements of `k` (the geometry's `q8_blocks` or `affine_blocks`; the
/// affine product reads its tokens' block sums in groups of two blocks at least), the weights, the activations (rows padded by 16 bytes against bank conflicts),
/// the block scales and, for the affine product, the block biases and the tokens' block sums.
struct StageLayout {
    bps: u32,
    b_row_bytes: u32,
    b_off: u32,
    sa_off: u32,
    sb_off: u32,
    sx_off: u32,
    bytes: u32,
}

impl StageLayout {
    /// The stage of `weights` on `shape`. A `Q4_K` stage holds whole runs, two blocks of `k` at least, and in place of
    /// the block scales each row's 16-byte step header (`d`, `dmin`, the packed scales and minima), decoded at its use.
    const fn of(weights: Weights, shape: Geometry) -> Self {
        let bps = match weights {
            Weights::Affine => shape.affine_blocks,
            Weights::Q4kSteps if shape.q8_blocks < 2 => 2,
            _ => shape.q8_blocks,
        };
        let q4 = matches!(weights, Weights::Q4kSteps);
        let b_row_bytes = if shape.paired {
            bps * 64
        } else {
            bps * 64 + 16
        };
        let a_bytes = shape.a_block() * if q4 { bps / 2 } else { bps };
        let b_bytes = shape.tokens * b_row_bytes;
        let sa_bytes = shape.rows() * if q4 { 16 } else { 4 * bps };
        let sa_off = a_bytes + b_bytes;
        let sb_off = sa_off + sa_bytes;
        let sx_off = sb_off + sa_bytes;
        Self {
            bps,
            b_row_bytes,
            b_off: a_bytes,
            sa_off,
            sb_off,
            sx_off,
            bytes: if matches!(weights, Weights::Affine) {
                sx_off + shape.tokens * bps * 4
            } else {
                sb_off
            },
        }
    }
}

/// Builds `q8_gemm_f16_tiled`.
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn q8_gemm_f16_tiled(target: Target) -> Result<PtxKernel, EmitError> {
    build(
        target,
        Weights::TileMajor,
        Geometry::LARGE,
        StepEpilogue::Store,
    )
}

/// Builds `q8_step_gemm_f16`: [`q8_gemm_f16_tiled`] over a resident drafter matrix in its image's own layout
/// (`tenta_execution_artifact::dflash_q8_step_offset`: rows in groups of 32, each row's 256-column steps of eight `f16`
/// block scales and 256 biased codes), so no tile-major copy of it is held. Each lane copies its fragment's four words
/// from the row-major steps into the slot the tile-major copy would have filled, and each row's block scale as the `f16`
/// pair word that holds it, read as `f32` at its use: every `mma` and `fma` takes the tiled kernel's operands in its order,
/// so the two answer the same bits. Parameters `w` (the matrix's first byte), `x` (`f16`, `[M][K]`), `out` (`f32`,
/// `[M][N]`), `k`, `n`, `m`; `K` a multiple of 256, `N` of 32. Launch [`f16_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn q8_step_gemm_f16(target: Target) -> Result<PtxKernel, EmitError> {
    build(target, Weights::Steps, Geometry::LARGE, StepEpilogue::Store)
}

/// Builds `q8_step_gemm_f16_small`: [`q8_step_gemm_f16`] on the small-token blocks of [`q8_gemm_f16_small`] (launch
/// [`f16_small_launch_config`]): every output's blocks in the same ascending order by the same `mma` and `fma`, so the
/// three step kernels answer the same bits.
///
/// # Errors
/// Only a builder error.
pub fn q8_step_gemm_f16_small(target: Target) -> Result<PtxKernel, EmitError> {
    build(target, Weights::Steps, Geometry::SMALL, StepEpilogue::Store)
}

/// The most tokens [`q8_step_gemm_f16_tiny`] takes ([`f16_tiny_launch_config`]): past 32 its blocks read a plane at 31 to
/// 100 GB/s on the GB10, where the small tile reads 46 to 167 (VoxCPM2's layers at 44 to 176 tokens).
pub const F16_TINY_LIMIT: u32 = 32;

/// Builds `q8_step_gemm_f16_tiny`: [`q8_step_gemm_f16`] on blocks of one warp (16 weight rows by 8 tokens, eight stages
/// of four blocks of `k`), so a product of a few tokens is read by many more blocks: on the GB10 its weights read at
/// 150 to 190 GB/s where the small tile reads 120 to 140 (VoxCPM2's shapes, 1 to 16 tokens). Every output's blocks in the
/// same ascending order by the same `mma` and `fma`, so the four step kernels answer the same bits.
///
/// # Errors
/// Only a builder error.
pub fn q8_step_gemm_f16_tiny(target: Target) -> Result<PtxKernel, EmitError> {
    build(
        target,
        Weights::Steps,
        Geometry::STEPS_TINY,
        StepEpilogue::Store,
    )
}

/// The launch of [`q8_step_gemm_f16_tiny`] for `m` tokens, within [`F16_TINY_LIMIT`].
#[must_use]
pub fn f16_tiny_launch_config(k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    (m <= F16_TINY_LIMIT)
        .then(|| launch_config(Geometry::STEPS_TINY, k, n, m))
        .flatten()
}

/// Tokens a block of [`q8_step_gemm_f16_pairs`] and [`q8_step_gemm_f16_pairs_half`] covers: at 32 a plane's weights are
/// dequantised for too few tokens (the GB10, VoxCPM2's DiT at 88 and 176 tokens: 1.3 to 2 times slower).
pub const STEP_PAIRS_TOKENS: u32 = 64;
// a pairs block holds two fragments a warp, one block of `k` a stage, and a thread for each of its rows' scales
const _: () = {
    let mut at = 0;
    let both = [
        Geometry::STEPS_PAIRS,
        Geometry::STEPS_PAIRS_HALF,
        Geometry::STEPS_PAIRS_HALF_SHORT,
        Geometry::STEPS_PAIRS_LONG,
    ];
    while at < both.len() {
        let shape = both[at];
        assert!(
            shape.frags == 2
                && shape.paired
                && shape.q8_blocks == 1
                && shape.affine_blocks == 1
                && shape.rows() <= shape.threads()
        );
        at += 1;
    }
};

/// Builds `q8_step_gemm_f16_pairs`: [`q8_step_gemm_f16`] on warps of two 16-row fragments by [`STEP_PAIRS_TOKENS`]
/// tokens (four warps a block, launch [`f16_step_pairs_launch_config`]). A weight row's codes are copied whole, 16 bytes
/// a lane, and a fragment read by one `ldmatrix`; the activations are staged in the order a lane reads them, so it reads
/// both `k16` halves of a token fragment at once, and each token fragment feeds both of its warp's fragments. Every
/// `mma` takes the one-fragment tiles' operands and every output's blocks the same ascending order, so it answers their
/// bits, with a quarter of their shared-memory instructions an `mma` (the narrow tile stalled on them: Nsight Compute's
/// MIO throttle, the tensor pipe 19 % busy, VoxCPM2's DiT gate|up at 176 tokens on the GB10).
///
/// # Errors
/// Only a builder error.
pub fn q8_step_gemm_f16_pairs(target: Target) -> Result<PtxKernel, EmitError> {
    build(
        target,
        Weights::Steps,
        Geometry::STEPS_PAIRS,
        StepEpilogue::Store,
    )
}

/// The launch of [`q8_step_gemm_f16_pairs`] for `m` tokens against `n` rows of `k` elements.
#[must_use]
pub fn f16_step_pairs_launch_config(k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    launch_config(Geometry::STEPS_PAIRS, k, n, m)
}

/// Builds `q8_step_gemm_f16_pairs_half`: [`q8_step_gemm_f16_pairs`] on blocks of two warps (64 rows, three stages), so a
/// plane of few rows is read by twice the blocks (launch [`f16_step_pairs_half_launch_config`]); the same bits.
///
/// # Errors
/// Only a builder error.
pub fn q8_step_gemm_f16_pairs_half(target: Target) -> Result<PtxKernel, EmitError> {
    build(
        target,
        Weights::Steps,
        Geometry::STEPS_PAIRS_HALF,
        StepEpilogue::Store,
    )
}

/// The launch of [`q8_step_gemm_f16_pairs_half`] for `m` tokens against `n` rows of `k` elements.
#[must_use]
pub fn f16_step_pairs_half_launch_config(k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    launch_config(Geometry::STEPS_PAIRS_HALF, k, n, m)
}

/// Tokens a block of [`q8_step_gemm_f16_pairs_half_short`] covers: twice the blocks of the half pairs tile, on a plane
/// of few rows (the 3090: VoxCPM2's DiT o and down at 176 tokens 25.0 and 52.2 us against the half tile's 34.5 and 69.0).
pub const STEP_PAIRS_SHORT_TOKENS: u32 = 32;

/// Builds `q8_step_gemm_f16_pairs_half_short`: [`q8_step_gemm_f16_pairs_half`] on [`STEP_PAIRS_SHORT_TOKENS`] tokens a
/// block (launch [`f16_step_pairs_half_short_launch_config`]); the same bits.
///
/// # Errors
/// Only a builder error.
pub fn q8_step_gemm_f16_pairs_half_short(target: Target) -> Result<PtxKernel, EmitError> {
    build(
        target,
        Weights::Steps,
        Geometry::STEPS_PAIRS_HALF_SHORT,
        StepEpilogue::Store,
    )
}

/// The launch of [`q8_step_gemm_f16_pairs_half_short`] for `m` tokens against `n` rows of `k` elements.
#[must_use]
pub fn f16_step_pairs_half_short_launch_config(k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    launch_config(Geometry::STEPS_PAIRS_HALF_SHORT, k, n, m)
}

/// **Tokens a block of the long pairs tile covers** ([`StepTile::PairsLong`]): a plane's row of blocks at 88 tokens where
/// the pairs tile's 64 would take a wave more of the card's multiprocessors. A block's time is its weights' copy and
/// dequantisation more than its `mma`, whatever its live tokens (the 3090, VoxCPM2's DiT gate|up at 129 tokens: the pairs
/// tile 70.7 us, 75.1 with a fragment past `m` skipped), so fewer and longer blocks win a wave: the DiT gate|up at 176
/// tokens (eight seats) 64.8 us against the pairs tile's 74.4, 128 blocks against 192 on 82 SMs. 88 tokens is the most a
/// Q8 stage of four holds in a static array (48 KB); the `Q4_K` form names its stages as dynamic shared memory
/// ([`StepTile::q4k_launch_config`]).
pub const STEP_PAIRS_LONG_TOKENS: u32 = 88;

/// **The dynamic shared memory a step tile's stages need** of `weights` on `shape` (its `Q4_K` form's, [`Geometry::for_q4`],
/// for a `Q4_K` plane): all of them past the 48 KB a static array may take (the kernel then declares them dynamic,
/// [`build`]), else none. Held to every tile's declaration by `step_dynamic_bytes_are_the_kernels`.
const fn step_dynamic_bytes(weights: Weights, shape: Geometry) -> u32 {
    let shape = if matches!(weights, Weights::Q4kSteps) {
        shape.for_q4()
    } else {
        shape
    };
    let bytes = shape.stages * StageLayout::of(weights, shape).bytes;
    if bytes > 48 * 1024 { bytes } else { 0 }
}

/// Tokens a block of [`q8_step_gemm_f16_wide`] covers.
pub const STEP_WIDE_TOKENS: u32 = 128;
/// The dynamic shared memory of [`q8_step_gemm_f16_wide`]: its two stages, past the 48 KB a static array may take.
pub const STEP_WIDE_SHARED_BYTES: u32 =
    Geometry::STEPS_WIDE.stages * StageLayout::of(Weights::Steps, Geometry::STEPS_WIDE).bytes;

/// Builds `q8_step_gemm_f16_wide`: [`q8_step_gemm_f16`] on blocks of 128 weight rows by [`STEP_WIDE_TOKENS`] tokens with two
/// blocks of 32 elements of `k` a stage (two stages, [`STEP_WIDE_SHARED_BYTES`] of dynamic shared memory; launch
/// [`f16_step_wide_launch_config`]). Every output's blocks are accumulated in the same ascending order by the same `mma`
/// and `fma`, so the two kernels answer the same bits. A block holds a multiprocessor's shared memory alone, so the tile
/// wins only where its grid fills the card ([`step_wide`]). Measured on the GB10 (sm_121a, 48 multiprocessors) over
/// 2,048 rows: a `5376 x 5376` product 3.37 -> 2.07 ms, `5376 -> 1024` 0.70 -> 0.43 ms (`examples/q8_step_bench.rs`).
///
/// # Errors
/// Only a builder error.
pub fn q8_step_gemm_f16_wide(target: Target) -> Result<PtxKernel, EmitError> {
    build(
        target,
        Weights::Steps,
        Geometry::STEPS_WIDE,
        StepEpilogue::Store,
    )
}

/// Builds `q4k_step_gemm_f16` on step tile `tile`: the step product over a `Q4_K` plane in the resident interleaved layout (ADR-0016's
/// code 7 at VoxCPM2's padding of 32 rows: rows in groups of 32, each row's 256-column steps ggml's 144-byte block as
/// stored), against `f16` activations, the sums in `f32`. A weight of sub-block `j` is `d sc_j q - dmin m_j` with the code
/// `q` in `0..=15`, so a block's term is `scale (sum q x) + bias (sum x)`: `scale = d sc_j` and `bias = -(dmin m_j)`, both
/// exact in `f32` (an `f16` by a six-bit integer), decoded from the row's step header at their use (ggml's
/// `get_scale_min_k4`). A copy unit of a stage is a 32-byte run of the step's codes, the low nibbles sub-block `2c` and the
/// high ones `2c + 1`, so a lane's word gives four codes of each, at the places a Q8 word gives four: the activations,
/// their staging and the token fragments are the Q8 step product's. A nibble is turned into an `f16` by the magic constant
/// (`1024 + q`, or `1024 + 16 q` scaled by `1/16` and less 64), exact. The block's sum of activations is an `mma` of a
/// fragment of ones against the block's token fragments, in the tile, so no launch computes it and every tile reads it in
/// the same order: `out = sum over blocks, ascending, of fma(bias, sum, fma(dot, scale, running))`. A tile whose warps
/// would each sum more than four pairs a stage over again sums each block and token tile once a stage, its warps in turn,
/// and reads the sums from pad bytes of the stage (`SharedSums`): the same `mma`, the same bits, a quarter to an eighth
/// of the matrix unit's sums (the LMs' gate|up at 352 tokens on the pairs tile 469.5 -> 384.2 us on the GB10, L2 cold,
/// diagnostic). Every step tile of the
/// Q8 step product ([`StepTile`]) has its `Q4_K` form (named the tile's Q8 kernel with `q4k` for `q8`) under every
/// epilogue ([`StepEpilogue`], its suffix after the name), the same bits at any row count. Parameters as
/// [`q8_step_gemm_f16_fused`]'s; `K` a multiple of 256, `N` of 16. Launch [`StepTile::q4k_launch_config`].
///
/// # Errors
/// Only a builder error.
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
pub(crate) fn q4k_step_gemm_f16(
    target: Target,
    tile: StepTile,
    epilogue: StepEpilogue,
) -> Result<PtxKernel, EmitError> {
    build(target, Weights::Q4kSteps, tile.geometry(), epilogue)
}

/// **Whether a step product of `m` tokens against `n` rows runs [`q8_step_gemm_f16_wide`]** on a card of
/// `multiprocessors`: where its grid holds at least two thirds of them (the GB10's crossover: 24 wide blocks lose to the
/// narrow tile's 48, 40 win against its 80). The two kernels answer the same bits, so the choice moves none.
#[must_use]
pub const fn step_wide(n: u32, m: u32, multiprocessors: u32) -> bool {
    let blocks = n.div_ceil(F16_TILE_ROWS) as u64 * m.div_ceil(STEP_WIDE_TOKENS) as u64;
    3 * blocks >= 2 * multiprocessors as u64
}

/// Builds `q8_gemm_f16_small`: [`q8_gemm_f16_tiled`] on blocks of [`F16_SMALL_WARPS`] warps and [`F16_SMALL_TOKENS`]
/// tokens, for the products of [`f16_small`] tokens (launch [`f16_small_launch_config`]); the same bits.
///
/// # Errors
/// Only a builder error.
pub fn q8_gemm_f16_small(target: Target) -> Result<PtxKernel, EmitError> {
    build(
        target,
        Weights::TileMajor,
        Geometry::SMALL,
        StepEpilogue::Store,
    )
}

/// Builds `affine_gemm_f16_small`: [`affine_gemm_f16_tiled`] on the small-token blocks.
///
/// # Errors
/// Only a builder error.
pub fn affine_gemm_f16_small(target: Target) -> Result<PtxKernel, EmitError> {
    build(
        target,
        Weights::Affine,
        Geometry::SMALL,
        StepEpilogue::Store,
    )
}

/// Builds `affine_gemm_f16_tiled`: the same product over MLX affine weights. A weight is `scale * q + bias` with
/// the code `q` unsigned (`0..=255`, exact in `f16`), so a block's contribution is
/// `scale * (sum q x) + bias * (sum x)`: the code dot product on the matrix unit as above, and the bias applied
/// to the block's sum of activations (`x_sum`, [`block_sums_f16`], `f32`, `[M][K / 32]`). Parameters as the Q8
/// kernel's with `w_bias` (as `w_scale`, `f32`, `K / 32` a row, a group's value repeated for each of its blocks)
/// after `w_scale` and `x_sum` after `x`. `out = sum over blocks, ascending, of fma(bias, x_sum, fma(dot, scale,
/// running))`.
///
/// # Errors
/// Only a builder error.
pub fn affine_gemm_f16_tiled(target: Target) -> Result<PtxKernel, EmitError> {
    build(
        target,
        Weights::Affine,
        Geometry::LARGE,
        StepEpilogue::Store,
    )
}

/// Builds `block_sums_f16`: `out[row][block] = sum of the 32 f16 values x[row][32 block ..]` as `f32` (added in
/// ascending order, from zero). One thread a block; parameters `x, out, blocks_total`; block 256.
///
/// # Errors
/// Only a builder error.
pub fn block_sums_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "block_sums_f16")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("total", ArgKind::U32)?;
    let (x, out, total) = (k.ld_param("x")?, k.ld_param("out")?, k.ld_param("total")?);
    let (tid, idx) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (past, a) = (k.reg(RegClass::Pred), k.reg(RegClass::B64));
    let (acc, v) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    let (pair, lo, hi) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B16),
        k.reg(RegClass::B16),
    );
    let (flo, fhi) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    let _ = v;
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 64, {x};"));
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    for i in 0..16 {
        k.line(format!("ld.global.b32 {pair}, [{a}+{}];", 4 * i));
        k.line(format!("mov.b32 {{{lo}, {hi}}}, {pair};"));
        k.line(format!("cvt.f32.f16 {flo}, {lo};"));
        k.line(format!("cvt.f32.f16 {fhi}, {hi};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {flo};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {fhi};"));
    }
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {out};"));
    k.line(format!("st.global.f32 [{a}], {acc};"));
    k.line("ret;");
    k.finish()
}

/// The launch of `block_sums_f16` for `total` blocks.
#[must_use]
pub fn block_sums_launch_config(total: u32) -> Option<LaunchConfig> {
    (total > 0).then(|| LaunchConfig {
        grid: [total.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// **The weights a product reads**: `Q8_0` codes tile-major and `f32` scales, MLX affine codes with scales and biases, a
/// drafter image's 256-column steps ([`q8_step_gemm_f16`]), or `Q4_K` steps ([`q4k_step_gemm_f16`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Weights {
    TileMajor,
    Affine,
    Steps,
    Q4kSteps,
}

impl Weights {
    /// Bytes of one row's 256-column step: a Q8 step's eight `f16` scales and 256 biased codes, or ggml's `Q4_K` block.
    const fn step_bytes(self) -> u32 {
        if matches!(self, Self::Q4kSteps) {
            Q4K_STEP_BYTES
        } else {
            STEP_BYTES
        }
    }

    /// The 32-byte runs of codes a row's step holds, each a copy unit of a stage: eight blocks of 32 codes, or four
    /// pairs of `Q4_K` sub-blocks (the low nibbles of a run sub-block `2c`, the high ones `2c + 1`).
    const fn runs_a_step(self) -> u32 {
        if matches!(self, Self::Q4kSteps) { 4 } else { 8 }
    }
}

/// **A `Q4_K` product's registers**: the block's place in its step (`place`, `0..8`), its field's bit offset in a
/// header word (`shift`) and whether it is past the fourth (`high`); a row's header, its fields and halves and floats;
/// two token tiles' block sums in flight, and the pairs tiles' block sums of every token tile.
struct Q4Regs {
    place: Reg,
    shift: Reg,
    high: Reg,
    header: [Reg; 4],
    fields: [Reg; 5],
    halves: [Reg; 2],
    floats: [Reg; 4],
    sums: [[Reg; 4]; 2],
    tile_sums: Vec<[Reg; 2]>,
}

impl Q4Regs {
    /// **The scale and bias of the block at `place`** of the row whose step header lies at `[at + offset]`: ggml's
    /// `get_scale_min_k4` (sub-block `j < 4`: the scale `q[j] & 63`, the minimum `q[j + 4] & 63`; else the scale
    /// `(q[j + 4] & 15) | (q[j - 4] >> 6) << 4`, the minimum `(q[j + 4] >> 4) | (q[j] >> 6) << 4`), then
    /// `scale = d sc` and `bias = -(dmin m)`, each exact in `f32`.
    fn scale_and_bias(&self, k: &mut KernelBuilder, at: Reg, offset: u32, scale: Reg, bias: Reg) {
        let [h0, h1, h2, h3] = self.header;
        let [a, b, c, sc, mn] = self.fields;
        let [d_half, dmin_half] = self.halves;
        let [d, dmin, sc_f, mn_f] = self.floats;
        let (shift, high) = (self.shift, self.high);
        k.line(format!(
            "ld.shared.v4.b32 {{{h0},{h1},{h2},{h3}}}, [{at}+{offset}];"
        ));
        // bytes `j % 4` of the scale words 0, 1, 2 (`q[j % 4]`, `q[4 + j % 4]`, `q[8 + j % 4]`)
        k.line(format!("bfe.u32 {a}, {h1}, {shift}, 8;"));
        k.line(format!("bfe.u32 {b}, {h2}, {shift}, 8;"));
        k.line(format!("bfe.u32 {c}, {h3}, {shift}, 8;"));
        // the high sub-blocks' fields: four bits of `c`, two of `a` (`b`) above them
        k.line(format!("shr.b32 {sc}, {a}, 6;"));
        k.line(format!("shl.b32 {sc}, {sc}, 4;"));
        k.line(format!("and.b32 {mn}, {c}, 15;"));
        k.line(format!("or.b32 {sc}, {sc}, {mn};"));
        k.line(format!("shr.b32 {mn}, {b}, 6;"));
        k.line(format!("shl.b32 {mn}, {mn}, 4;"));
        k.line(format!("shr.b32 {c}, {c}, 4;"));
        k.line(format!("or.b32 {mn}, {mn}, {c};"));
        // the low sub-blocks' six bits
        k.line(format!("and.b32 {a}, {a}, 63;"));
        k.line(format!("and.b32 {b}, {b}, 63;"));
        k.line(format!("selp.b32 {sc}, {sc}, {a}, {high};"));
        k.line(format!("selp.b32 {mn}, {mn}, {b}, {high};"));
        k.line(format!("mov.b32 {{{d_half}, {dmin_half}}}, {h0};"));
        k.line(format!("cvt.f32.f16 {d}, {d_half};"));
        k.line(format!("cvt.f32.f16 {dmin}, {dmin_half};"));
        k.line(format!("cvt.rn.f32.u32 {sc_f}, {sc};"));
        k.line(format!("cvt.rn.f32.u32 {mn_f}, {mn};"));
        k.line(format!("mul.rn.f32 {scale}, {d}, {sc_f};"));
        k.line(format!("mul.rn.f32 {bias}, {dmin}, {mn_f};"));
        k.line(format!("neg.f32 {bias}, {bias};"));
    }
}

/// **What a step product does with its sums.** The fused epilogues run, on the sums in registers, the instructions of the
/// element-wise kernel that followed the product, so a row's bits are those of the product and that kernel, and two
/// launches and the `f32` plane between them go. A fused plane's rows are read in another order (the logical rows of a
/// tile's fragment, `g` and `g + 8`, are the two values the epilogue joins), and every row's sum is its own blocks in the
/// same ascending order, so the order moves no bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepEpilogue {
    /// `out[token][row]` in `f32`.
    Store,
    /// A fused gate and up plane (`n = 2 width`: the gate rows, then the up rows): `out[token][j] = silu(gate_j) up_j`
    /// in `f16`, `width` a row (the instructions of [`super::voxcpm2::vox_silu_gate`]). Logical row `16 T + w` reads gate
    /// row `8 T + w` for `w < 8` and up row `8 T + w - 8` for the others; `width` a multiple of 32.
    SiluGate,
    /// A fused `[q | k | v]` plane of heads of [`super::voxcpm2::HEAD_WIDTH`]: [`super::voxcpm2::vox_rope_store`]'s
    /// rotation by the row's position and its stores (the query rotated in place in `out`; the key rotated and the value
    /// to the cache at the row's place, or in place where `keys` is 0), and every key and value also in place unrotated,
    /// as the product left them. Logical row `16 T + w` of head `h = T / 8` reads its pair `i = 8 (T % 8) + w % 8`:
    /// row `128 h + i` for `w < 8`, `128 h + i + 64` for the others.
    RopeStore,
}

impl StepEpilogue {
    const fn suffix(self) -> &'static str {
        match self {
            Self::Store => "",
            Self::SiluGate => "_silu_gate",
            Self::RopeStore => "_rope_store",
        }
    }
}

/// **The step tiles** ([`q8_step_gemm_f16`] and its seven other blocks): one order, the same bits whatever a launch holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
pub(crate) enum StepTile {
    Narrow,
    Small,
    Tiny,
    Pairs,
    PairsHalf,
    PairsHalfShort,
    Wide,
    PairsLong,
}

#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
impl StepTile {
    /// Every tile.
    pub(crate) const ALL: [Self; 8] = [
        Self::Narrow,
        Self::Small,
        Self::Tiny,
        Self::Pairs,
        Self::PairsHalf,
        Self::PairsHalfShort,
        Self::Wide,
        Self::PairsLong,
    ];

    const fn geometry(self) -> Geometry {
        match self {
            Self::Narrow => Geometry::LARGE,
            Self::Small => Geometry::SMALL,
            Self::Tiny => Geometry::STEPS_TINY,
            Self::Pairs => Geometry::STEPS_PAIRS,
            Self::PairsHalf => Geometry::STEPS_PAIRS_HALF,
            Self::PairsHalfShort => Geometry::STEPS_PAIRS_HALF_SHORT,
            Self::Wide => Geometry::STEPS_WIDE,
            Self::PairsLong => Geometry::STEPS_PAIRS_LONG,
        }
    }

    /// The tile's launch for `m` tokens against `n` rows of `k` elements (`None`: none, or past the tile's tokens).
    #[must_use]
    pub(crate) fn launch_config(self, k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
        match self {
            Self::Tiny => f16_tiny_launch_config(k, n, m),
            Self::Small => f16_small_launch_config(k, n, m),
            Self::Wide => f16_step_wide_launch_config(k, n, m),
            Self::Narrow => f16_launch_config(k, n, m),
            tile => launch_config(tile.geometry(), k, n, m).map(|c| LaunchConfig {
                dynamic_shared_bytes: step_dynamic_bytes(Weights::Steps, tile.geometry()),
                ..c
            }),
        }
    }

    /// The `Q4_K` form's launch ([`q4k_step_gemm_f16`]): the Q8 form's, but the wide tile's two stages of one run are a
    /// static array (48 KB), so it names no dynamic shared memory, and a pairs tile names what its own stages need (the
    /// long pairs tile's three, 58,368 B).
    #[must_use]
    pub(crate) fn q4k_launch_config(self, k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
        match self {
            Self::Wide => launch_config(Geometry::STEPS_WIDE, k, n, m),
            Self::Pairs | Self::PairsHalf | Self::PairsHalfShort | Self::PairsLong => {
                launch_config(self.geometry(), k, n, m).map(|c| LaunchConfig {
                    dynamic_shared_bytes: step_dynamic_bytes(Weights::Q4kSteps, self.geometry()),
                    ..c
                })
            }
            tile => tile.launch_config(k, n, m),
        }
    }
}

/// Builds the step tile `tile` with the epilogue `epilogue` (named the tile's kernel and the epilogue's suffix). Parameters
/// `w`, `x`, `out`, then for [`StepEpilogue::RopeStore`] `rope`, `positions`, `places`, `keys`, `values`; then `k`, `n`,
/// `m`, and for [`StepEpilogue::RopeStore`] `q_heads`, `kv_heads`. Launch [`StepTile::launch_config`].
///
/// # Errors
/// Only a builder error.
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
pub(crate) fn q8_step_gemm_f16_fused(
    target: Target,
    tile: StepTile,
    epilogue: StepEpilogue,
) -> Result<PtxKernel, EmitError> {
    build(target, Weights::Steps, tile.geometry(), epilogue)
}

/// **The operands of [`StepEpilogue::RopeStore`]'s stores**, loaded once a thread.
struct RopeOperands {
    rope: Reg,
    positions: Reg,
    places: Reg,
    keys: Reg,
    values: Reg,
    q_heads: Reg,
    kv_heads: Reg,
    /// `q_heads + kv_heads`: the heads rotated.
    rotated: Reg,
    /// Whether the plane has a table (`rope` not 0), and whether its keys and values go to the cache (`keys` not 0).
    table: Reg,
    cached: Reg,
}

/// **One of a thread's tokens** for [`StepEpilogue::RopeStore`]: its row, whether it is below `m`, and its position and
/// place (`0` where the pass has no cache), read before any frame's rotation.
struct RopeToken {
    token: Reg,
    live: Reg,
    position: Reg,
    place: Reg,
}

impl RopeOperands {
    fn load(k: &mut KernelBuilder) -> Self {
        let p = |k: &mut KernelBuilder, name: &str| k.ld_param(name).expect("a declared parameter");
        let (rope, positions, places, keys, values) = (
            p(k, "rope"),
            p(k, "positions"),
            p(k, "places"),
            p(k, "keys"),
            p(k, "values"),
        );
        let (q_heads, kv_heads) = (p(k, "q_heads"), p(k, "kv_heads"));
        let rotated = k.reg(RegClass::B32);
        k.line(format!("add.u32 {rotated}, {q_heads}, {kv_heads};"));
        let (table, cached) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
        k.line(format!("setp.ne.u64 {table}, {rope}, 0;"));
        k.line(format!("setp.ne.u64 {cached}, {keys}, 0;"));
        Self {
            rope,
            positions,
            places,
            keys,
            values,
            q_heads,
            kv_heads,
            rotated,
            table,
            cached,
        }
    }

    /// **The thread's tokens** (`first + 8 j + q` for the `tiles` token tiles and the lane's two tokens of each): every
    /// position and place read at once, so their latencies overlap (a token past `m` reads row `m - 1` and stores nothing).
    fn tokens(&self, k: &mut KernelBuilder, first: Reg, tiles: usize, m: Reg) -> Vec<RopeToken> {
        let (m_less, row) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
        let at = k.reg(RegClass::B64);
        k.line(format!("sub.u32 {m_less}, {m}, 1;"));
        let mut tokens = Vec::with_capacity(2 * tiles);
        for j in 0..tiles {
            for q in 0..2 {
                let (token, position, place) = (
                    k.reg(RegClass::B32),
                    k.reg(RegClass::B32),
                    k.reg(RegClass::B32),
                );
                let live = k.reg(RegClass::Pred);
                k.line(format!("add.u32 {token}, {first}, {};", 8 * j + q));
                k.line(format!("setp.lt.u32 {live}, {token}, {m};"));
                k.line(format!("min.u32 {row}, {token}, {m_less};"));
                k.line(format!("mul.wide.u32 {at}, {row}, 4;"));
                k.line(format!("add.u64 {at}, {at}, {};", self.positions));
                k.line(format!("ld.global.u32 {position}, [{at}];"));
                k.line(format!("mov.u32 {place}, 0;"));
                k.line(format!("mul.wide.u32 {at}, {row}, 4;"));
                k.line(format!("add.u64 {at}, {at}, {};", self.places));
                k.line(format!("@{} ld.global.u32 {place}, [{at}];", self.cached));
                tokens.push(RopeToken {
                    token,
                    live,
                    position,
                    place,
                });
            }
        }
        tokens
    }

    /// **One fragment's pairs for every token** (`sums[j]` the token tile `j`'s sums: `[lo, lo, hi, hi]` of the lane's
    /// two tokens; elements `i` and `i + 64` of head `head`; `okr` the fragment's row below `n`), as
    /// [`super::voxcpm2::vox_rope_store`] answers them: a query rotated in place; a key rotated and a value to the cache at
    /// the row's place, or both in place where `keys` is 0; and in the cache's pass every key and value also in place as
    /// the product left it. The table's words of every token are read first, then rotated (`a = lo c - hi s`,
    /// `b = hi c + lo s`, its products unfused; a value or a pass without a table keeps its sums) and stored under
    /// predicates.
    #[allow(clippy::too_many_lines)]
    fn emit_fragment(
        &self,
        k: &mut KernelBuilder,
        sums: &[[Reg; 4]],
        tokens: &[RopeToken],
        (i, head, okr): (Reg, Reg, Reg),
        (n, out): (Reg, Reg),
    ) {
        const HALF: u32 = super::voxcpm2::HEAD_WIDTH / 2;
        let width = super::voxcpm2::HEAD_WIDTH;
        let pred = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
        let (rot, query, kv, ok, store) = (pred(k), pred(k), pred(k), pred(k), pred(k));
        k.line(format!("setp.lt.u32 {rot}, {head}, {};", self.rotated));
        k.line(format!("and.pred {rot}, {rot}, {};", self.table));
        k.line(format!("setp.lt.u32 {query}, {head}, {};", self.q_heads));
        k.line(format!("not.pred {kv}, {query};"));
        // the key head `head - q_heads` of the keys, or the value head `- kv_heads` of the values
        let (kh, dest, row, cell) = (
            k.reg(RegClass::B32),
            k.reg(RegClass::B64),
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
        );
        let past = pred(k);
        k.line(format!("sub.u32 {kh}, {head}, {};", self.q_heads));
        k.line(format!("mov.u64 {dest}, {};", self.keys));
        k.line(format!("setp.ge.u32 {past}, {kh}, {};", self.kv_heads));
        k.line(format!("@{past} sub.u32 {kh}, {kh}, {};", self.kv_heads));
        k.line(format!("@{past} mov.u64 {dest}, {};", self.values));
        // the table's words of every token
        let at = k.reg(RegClass::B64);
        let words: Vec<(Reg, Reg)> = tokens
            .iter()
            .map(|t| {
                let (c, s) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
                k.line(format!("mov.b32 {c}, 0f00000000;"));
                k.line(format!("mov.b32 {s}, 0f00000000;"));
                k.line(format!("mad.lo.u32 {row}, {}, {width}, {i};", t.position));
                k.line(format!("mad.wide.u32 {at}, {row}, 4, {};", self.rope));
                k.line(format!("@{rot} ld.global.f32 {c}, [{at}];"));
                k.line(format!("@{rot} ld.global.f32 {s}, [{at}+{}];", 4 * HALF));
                (c, s)
            })
            .collect();
        let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
        let (a, b, t) = (f(k), f(k), f(k));
        let (hl, hh) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
        for (j, tile) in sums.iter().enumerate() {
            for q in 0..2 {
                let token = &tokens[2 * j + q];
                let (c, s) = words[2 * j + q];
                let (lo, hi) = (tile[q], tile[2 + q]);
                k.line(format!("and.pred {ok}, {okr}, {};", token.live));
                k.line(format!("mul.rn.f32 {a}, {lo}, {c};"));
                k.line(format!("mul.rn.f32 {t}, {hi}, {s};"));
                k.line(format!("sub.rn.f32 {a}, {a}, {t};"));
                k.line(format!("mul.rn.f32 {b}, {hi}, {c};"));
                k.line(format!("mul.rn.f32 {t}, {lo}, {s};"));
                k.line(format!("add.rn.f32 {b}, {b}, {t};"));
                k.line(format!("selp.f32 {a}, {a}, {lo}, {rot};"));
                k.line(format!("selp.f32 {b}, {b}, {hi}, {rot};"));
                // elements 128 head + i and + 64 of the token's row
                k.line(format!("mad.lo.u32 {row}, {head}, {width}, {i};"));
                k.line(format!("mad.lo.u32 {row}, {}, {n}, {row};", token.token));
                k.line(format!("mad.wide.u32 {at}, {row}, 4, {out};"));
                // a query rotated, or (a segment's pass) a key rotated and a value as it is, in place
                k.line(format!("and.pred {store}, {ok}, {query};"));
                k.line(format!("@!{} or.pred {store}, {store}, {ok};", self.cached));
                k.line(format!("@{store} st.global.f32 [{at}], {a};"));
                k.line(format!("@{store} st.global.f32 [{at}+{}], {b};", 4 * HALF));
                // the cache's pass: the key or value as the product left it, in place, then to the cache
                k.line(format!("and.pred {store}, {ok}, {kv};"));
                k.line(format!("and.pred {store}, {store}, {};", self.cached));
                k.line(format!("@{store} st.global.f32 [{at}], {lo};"));
                k.line(format!("@{store} st.global.f32 [{at}+{}], {hi};", 4 * HALF));
                // element ((block * kv_heads + kh) * 16 + slot) * 128 + i of the place's block and slot
                k.line(format!("shr.u32 {row}, {}, 4;", token.place));
                k.line(format!("and.b32 {cell}, {}, 15;", token.place));
                k.line(format!("mad.lo.u32 {row}, {row}, {}, {kh};", self.kv_heads));
                k.line(format!(
                    "mad.lo.u32 {row}, {row}, {}, {cell};",
                    super::voxcpm2::CACHE_BLOCK
                ));
                k.line(format!("mad.lo.u32 {row}, {row}, {width}, {i};"));
                k.line(format!("mad.wide.u32 {at}, {row}, 2, {dest};"));
                k.line(format!("cvt.rn.f16.f32 {hl}, {a};"));
                k.line(format!("cvt.rn.f16.f32 {hh}, {b};"));
                k.line(format!("@{store} st.global.b16 [{at}], {hl};"));
                k.line(format!("@{store} st.global.b16 [{at}+{}], {hh};", 2 * HALF));
            }
        }
    }
}

/// **The plane row a fused epilogue's logical row `row` reads**, in place ([`StepEpilogue`]'s orders; `half_n` the gate
/// rows of [`StepEpilogue::SiluGate`]); nothing for [`StepEpilogue::Store`].
fn emit_plane_row(k: &mut KernelBuilder, epilogue: StepEpilogue, row: Reg, half_n: Reg) {
    if epilogue == StepEpilogue::Store {
        return;
    }
    let (w, tile, low) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    // logical row 16 T + w: 8 T + w % 8, and the second half of the fragment's rows (w / 8) on
    k.line(format!("and.b32 {w}, {row}, 15;"));
    k.line(format!("shr.u32 {tile}, {row}, 4;"));
    k.line(format!("shl.b32 {row}, {tile}, 3;"));
    k.line(format!("and.b32 {low}, {w}, 7;"));
    k.line(format!("add.u32 {row}, {row}, {low};"));
    k.line(format!("shr.u32 {w}, {w}, 3;"));
    if epilogue == StepEpilogue::SiluGate {
        k.line(format!("mad.lo.u32 {row}, {w}, {half_n}, {row};"));
    } else {
        // head T / 8 of 128 rows: 8 T + 64 (T / 8) = 128 (T / 8) + 8 (T % 8), then the pair's half 64 rows on
        k.line(format!("shr.u32 {tile}, {tile}, 3;"));
        k.line(format!("mad.lo.u32 {row}, {tile}, 64, {row};"));
        k.line(format!("mad.lo.u32 {row}, {w}, 64, {row};"));
    }
}

/// Bytes of one 256-column step of a drafter image row (`tenta_execution_artifact::DFLASH_Q8_STEP_BYTES`): eight `f16`
/// scales, then the codes.
const STEP_BYTES: u32 = 272;
/// Bytes of one `Q4_K` step (ggml's block of 256 values): `d` and `dmin` (`f16`), twelve bytes of six-bit scales and
/// minima, then 128 bytes of codes. Its codes start 16 bytes in, as a Q8 step's do.
const Q4K_STEP_BYTES: u32 = 144;
/// Rows of one interleaved group of a drafter image (`tenta_execution_artifact::INTERLEAVE_ROWS`).
const STEP_GROUP_ROWS: u32 = 32;

#[allow(clippy::too_many_lines)]
fn build(
    target: Target,
    weights: Weights,
    shape: Geometry,
    epilogue: StepEpilogue,
) -> Result<PtxKernel, EmitError> {
    let affine = weights == Weights::Affine;
    let q4 = weights == Weights::Q4kSteps;
    let steps_layout = matches!(weights, Weights::Steps | Weights::Q4kSteps);
    let shape = if q4 { shape.for_q4() } else { shape };
    let fused = epilogue != StepEpilogue::Store;
    // a fused epilogue reads a step plane, Q8 or `Q4_K` ([`q8_step_gemm_f16_fused`], [`q4k_step_gemm_f16`])
    debug_assert!(!fused || steps_layout);
    let StageLayout {
        bps,
        b_row_bytes,
        b_off,
        sa_off,
        sb_off,
        sx_off,
        bytes: stage_bytes,
    } = StageLayout::of(weights, shape);
    let (threads, tile_rows, tile_tokens, a_block) =
        (shape.threads(), shape.rows(), shape.tokens, shape.a_block());
    let (small, stages) = (shape.small, shape.stages);
    let (step_bytes, runs_a_step) = (weights.step_bytes(), weights.runs_a_step());
    // the copy units of a stage's weights: its blocks, or its runs of two `Q4_K` sub-blocks
    let units = if q4 { bps / 2 } else { bps };
    let step_name = |tile: &str| -> String {
        let family = if q4 {
            "q4k_step_gemm_f16"
        } else {
            "q8_step_gemm_f16"
        };
        if tile.is_empty() {
            family.to_owned()
        } else {
            format!("{family}_{tile}")
        }
    };
    let name: String = match (weights, small) {
        (Weights::Affine, false) => "affine_gemm_f16_tiled".to_owned(),
        (Weights::TileMajor, false) => "q8_gemm_f16_tiled".to_owned(),
        (Weights::Affine, true) => "affine_gemm_f16_small".to_owned(),
        (Weights::TileMajor, true) => "q8_gemm_f16_small".to_owned(),
        (Weights::Steps | Weights::Q4kSteps, _)
            if shape.frags == 2 && shape.warps == 4 && shape.tokens == STEP_PAIRS_LONG_TOKENS =>
        {
            step_name("pairs_long")
        }
        (Weights::Steps | Weights::Q4kSteps, _)
            if shape.frags == 2 && shape.warps == 2 && shape.tokens == STEP_PAIRS_SHORT_TOKENS =>
        {
            step_name("pairs_half_short")
        }
        (Weights::Steps | Weights::Q4kSteps, _) if shape.frags == 2 && shape.warps == 2 => {
            step_name("pairs_half")
        }
        (Weights::Steps | Weights::Q4kSteps, _) if shape.frags == 2 => step_name("pairs"),
        (Weights::Steps | Weights::Q4kSteps, _) if shape.tokens == STEP_WIDE_TOKENS => {
            step_name("wide")
        }
        (Weights::Steps | Weights::Q4kSteps, _) if shape.warps == 1 => step_name("tiny"),
        (Weights::Steps | Weights::Q4kSteps, _) => step_name(""),
    };
    let name = name.as_str();
    let frags = shape.frags as usize;
    let name = format!("{name}{}", epilogue.suffix());
    let mut k = KernelBuilder::new(target, &name)?;
    k.exact_block([threads, 1, 1])?;
    if stages * stage_bytes > 48 * 1024 {
        k.shared(0, stages * stage_bytes);
    } else {
        k.shared(stages * stage_bytes, 0);
    }
    let pointers: &[&str] = match weights {
        Weights::Affine => &["w_codes", "w_scale", "w_bias", "x", "x_sum", "out"],
        Weights::TileMajor => &["w_codes", "w_scale", "x", "out"],
        Weights::Steps | Weights::Q4kSteps => &["w_codes", "x", "out"],
    };
    let rope_pointers: &[&str] = if epilogue == StepEpilogue::RopeStore {
        &["rope", "positions", "places", "keys", "values"]
    } else {
        &[]
    };
    for name in pointers.iter().chain(rope_pointers) {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    if epilogue == StepEpilogue::RopeStore {
        for name in ["q_heads", "kv_heads"] {
            k.param(name, ArgKind::U32)?;
        }
    }
    let (w_codes, x, out) = (k.ld_param("w_codes")?, k.ld_param("x")?, k.ld_param("out")?);
    let w_scale = if steps_layout {
        None
    } else {
        Some(k.ld_param("w_scale")?)
    };
    let (w_bias, x_sum) = if affine {
        (Some(k.ld_param("w_bias")?), Some(k.ld_param("x_sum")?))
    } else {
        (None, None)
    };
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let empty = pr(&mut k);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    let (blocks, chunks, n_less, m_less, tiles_less, row_bytes) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("shr.u32 {blocks}, {kk}, 5;"));
    k.line(format!(
        "shr.u32 {chunks}, {blocks}, {};",
        bps.trailing_zeros()
    ));
    k.line(format!("setp.eq.u32 {empty}, {chunks}, 0;"));
    k.line(format!("@{empty} ret;"));
    k.line(format!("sub.u32 {n_less}, {n}, 1;"));
    k.line(format!("sub.u32 {m_less}, {m}, 1;"));
    k.line(format!("shr.u32 {tiles_less}, {n}, 4;"));
    k.line(format!("sub.u32 {tiles_less}, {tiles_less}, 1;"));
    k.line(format!("shl.b32 {row_bytes}, {kk}, 1;"));
    let (tid, wid, lane, g, t, row_base, tok_base) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    // Tiles are visited in groups of `TOKEN_GROUP` token tiles: inside a group the row tiles go one after another,
    // so the CTAs in flight share a few token tiles' activations (and a few row tiles' weights) in the L2 instead of
    // every wave streaming all the activations past one row tile.
    {
        let (tx, ry, id, gsz, grp, first, width, rem, rt, tt) = (
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
        );
        k.line(format!("mov.u32 {tx}, %nctaid.x;"));
        k.line(format!("mov.u32 {ry}, %nctaid.y;"));
        k.line(format!("mov.u32 {id}, %ctaid.y;"));
        k.line(format!("mad.lo.u32 {id}, {id}, {tx}, 0;"));
        k.line(format!("mov.u32 {rem}, %ctaid.x;"));
        k.line(format!("add.u32 {id}, {id}, {rem};"));
        k.line(format!("mul.lo.u32 {gsz}, {ry}, {TOKEN_GROUP};"));
        k.line(format!("div.u32 {grp}, {id}, {gsz};"));
        k.line(format!("mul.lo.u32 {first}, {grp}, {TOKEN_GROUP};"));
        k.line(format!("sub.u32 {width}, {tx}, {first};"));
        k.line(format!("min.u32 {width}, {width}, {TOKEN_GROUP};"));
        k.line(format!("mul.lo.u32 {rem}, {grp}, {gsz};"));
        k.line(format!("sub.u32 {rem}, {id}, {rem};"));
        k.line(format!("div.u32 {rt}, {rem}, {width};"));
        k.line(format!("rem.u32 {tt}, {rem}, {width};"));
        k.line(format!("add.u32 {tt}, {tt}, {first};"));
        k.line(format!("mul.lo.u32 {row_base}, {rt}, {tile_rows};"));
        k.line(format!("mul.lo.u32 {tok_base}, {tt}, {tile_tokens};"));
    }
    let sbase = r(&mut k);
    k.line(format!("mov.u32 {sbase}, smem;"));

    // ---- the copies of a stage ----
    let tmp = r(&mut k);
    // weights: bps blocks of each of a warp's `frags` 16-row tiles: piece `tid % 32` of tile `(tid / 32) * frags + f`
    let gas: Vec<Reg> = (0..frags).map(|_| rd(&mut k)).collect();
    let das: Vec<Reg> = (0..frags).map(|_| r(&mut k)).collect();
    let (ga, da) = (gas[0], das[0]);
    // a drafter image's steps: the step row of the lane's row `g` of its warp's tile (its word at column `4t` folded in),
    // the rows' group stride, and the next block a copy issues
    let (step_stride, next_block) = (r(&mut k), r(&mut k));
    // a fused plane's gate rows, and the bytes from a lane's row to its second
    let (half_n, pair_off) = (r(&mut k), rd(&mut k));
    if steps_layout {
        let (tile, lane_p, row, wide) = (r(&mut k), r(&mut k), r(&mut k), rd(&mut k));
        k.line(format!("shr.u32 {step_stride}, {kk}, 8;"));
        k.line(format!(
            "mul.lo.u32 {step_stride}, {step_stride}, {};",
            STEP_GROUP_ROWS * step_bytes
        ));
        if fused {
            // a lane's second row of a fused plane: the up row `n / 2` rows on, or the pair's `i + 64` two groups on
            k.line(format!("shr.u32 {half_n}, {n}, 1;"));
            let groups = r(&mut k);
            if epilogue == StepEpilogue::SiluGate {
                k.line(format!(
                    "shr.u32 {groups}, {half_n}, {};",
                    STEP_GROUP_ROWS.trailing_zeros()
                ));
            } else {
                k.line(format!("mov.u32 {groups}, {};", 64 / STEP_GROUP_ROWS));
            }
            k.line(format!("mul.wide.u32 {pair_off}, {groups}, {step_stride};"));
        }
        for f in 0..frags {
            let (ga, da) = (gas[f], das[f]);
            k.line(format!("shr.u32 {tile}, {tid}, 5;"));
            k.line(format!("mul.lo.u32 {tile}, {tile}, {frags};"));
            k.line(format!("add.u32 {tile}, {tile}, {f};"));
            // the tile's place in the stage, before it is clamped to the matrix's last
            k.line(format!("and.b32 {lane_p}, {tid}, 31;"));
            if shape.paired {
                // row `lane / 2` of the tile, its half `lane % 2`, at the row's place
                k.line(format!(
                    "mul.lo.u32 {da}, {tile}, {};",
                    16 * PAIRED_ROW_BYTES
                ));
                k.line(format!("shr.u32 {tmp}, {lane_p}, 1;"));
                k.line(format!("mad.lo.u32 {da}, {tmp}, {PAIRED_ROW_BYTES}, {da};"));
                k.line(format!("and.b32 {tmp}, {lane_p}, 1;"));
                k.line(format!("mad.lo.u32 {da}, {tmp}, 16, {da};"));
                k.line(format!("shr.u32 {tmp}, {row_base}, 4;"));
                k.line(format!("add.u32 {tile}, {tile}, {tmp};"));
                k.line(format!("min.u32 {tile}, {tile}, {tiles_less};"));
                k.line(format!("shl.b32 {row}, {tile}, 4;"));
                k.line(format!("shr.u32 {tmp}, {lane_p}, 1;"));
                k.line(format!("add.u32 {row}, {row}, {tmp};"));
                emit_plane_row(&mut k, epilogue, row, half_n);
                k.line(format!("shr.u32 {tmp}, {row}, 5;"));
                k.line(format!("mul.wide.u32 {wide}, {tmp}, {step_stride};"));
                k.line(format!("add.u64 {ga}, {w_codes}, {wide};"));
                k.line(format!("and.b32 {tmp}, {row}, {};", STEP_GROUP_ROWS - 1));
                k.line(format!("mul.lo.u32 {tmp}, {tmp}, {step_bytes};"));
                k.line(format!("and.b32 {lane_p}, {lane_p}, 1;"));
                k.line(format!("mad.lo.u32 {tmp}, {lane_p}, 16, {tmp};"));
                k.line(format!("add.u32 {tmp}, {tmp}, 16;"));
                k.line(format!("cvt.u64.u32 {wide}, {tmp};"));
                k.line(format!("add.u64 {ga}, {ga}, {wide};"));
                continue;
            }
            k.line(format!("shl.b32 {da}, {tile}, 9;"));
            k.line(format!("mad.lo.u32 {da}, {lane_p}, 16, {da};"));
            k.line(format!("shr.u32 {tmp}, {row_base}, 4;"));
            k.line(format!("add.u32 {tile}, {tile}, {tmp};"));
            k.line(format!("min.u32 {tile}, {tile}, {tiles_less};"));
            k.line(format!("shl.b32 {row}, {tile}, 4;"));
            k.line(format!("shr.u32 {tmp}, {lane_p}, 2;"));
            k.line(format!("add.u32 {row}, {row}, {tmp};"));
            emit_plane_row(&mut k, epilogue, row, half_n);
            k.line(format!("shr.u32 {tmp}, {row}, 5;"));
            k.line(format!("mul.wide.u32 {wide}, {tmp}, {step_stride};"));
            k.line(format!("add.u64 {ga}, {w_codes}, {wide};"));
            k.line(format!("and.b32 {tmp}, {row}, {};", STEP_GROUP_ROWS - 1));
            k.line(format!("mul.lo.u32 {tmp}, {tmp}, {step_bytes};"));
            k.line(format!("and.b32 {lane_p}, {lane_p}, 3;"));
            k.line(format!("mad.lo.u32 {tmp}, {lane_p}, 4, {tmp};"));
            k.line(format!("add.u32 {tmp}, {tmp}, 16;"));
            k.line(format!("cvt.u64.u32 {wide}, {tmp};"));
            k.line(format!("add.u64 {ga}, {ga}, {wide};"));
        }
        k.line(format!("mov.u32 {next_block}, 0;"));
    } else {
        let (tile, lane_p, wide) = (r(&mut k), r(&mut k), rd(&mut k));
        k.line(format!("shr.u32 {tile}, {tid}, 5;"));
        k.line(format!("and.b32 {lane_p}, {tid}, 31;"));
        k.line(format!("shr.u32 {tmp}, {row_base}, 4;"));
        k.line(format!("add.u32 {tile}, {tile}, {tmp};"));
        k.line(format!("min.u32 {tile}, {tile}, {tiles_less};"));
        k.line(format!("mul.lo.u32 {tile}, {tile}, {blocks};"));
        k.line(format!("mad.wide.u32 {ga}, {tile}, 512, {w_codes};"));
        k.line(format!("mul.wide.u32 {wide}, {lane_p}, 16;"));
        k.line(format!("add.u64 {ga}, {ga}, {wide};"));
        k.line(format!("shl.b32 {da}, {tid}, 4;"));
    }
    // activations: the stage's tokens of bps * 64 bytes, 16-byte pieces `tid + threads * j` (paired: 8-byte pieces, the
    // lane `t`'s halves of a block's two `k16` halves side by side at `16 t`)
    let piece_bytes = if shape.paired { 8 } else { 16 };
    let piece_total = tile_tokens * bps * 64 / piece_bytes;
    let pieces_b = piece_total.div_ceil(threads) as usize;
    let (token_shift, part_mask) = (
        (bps * 64 / piece_bytes).trailing_zeros(),
        bps * 64 / piece_bytes - 1,
    );
    let gbs: Vec<Reg> = (0..pieces_b).map(|_| rd(&mut k)).collect();
    let dbs: Vec<Reg> = (0..pieces_b).map(|_| r(&mut k)).collect();
    // a thread past the stage's pieces (the small blocks have more threads than a Q8 stage has pieces) copies none
    let guarded = piece_total % threads != 0;
    let duty_b: Vec<Reg> = (0..pieces_b).map(|_| pr(&mut k)).collect();
    // the bytes a piece reads: all of it for a token below `m`, none past it (its slot zero-filled): a token past `m` is
    // never stored and an `mma`'s columns are independent, so no stored bit moves, where the clamped re-reads of the last
    // token cost a plane's product up to three times its time (the 3090, one token on the tiny tile: 141 against 40 us)
    let size_b: Vec<Reg> = (0..pieces_b).map(|_| r(&mut k)).collect();
    {
        let (token, part, row, wide) = (r(&mut k), r(&mut k), r(&mut k), rd(&mut k));
        let live = pr(&mut k);
        for j in 0..pieces_b {
            let (gb, db) = (gbs[j], dbs[j]);
            k.line(format!("add.u32 {token}, {tid}, {};", threads * j as u32));
            if guarded {
                k.line(format!(
                    "setp.lt.u32 {}, {token}, {piece_total};",
                    duty_b[j]
                ));
            }
            k.line(format!("and.b32 {part}, {token}, {part_mask};"));
            k.line(format!("shr.u32 {token}, {token}, {token_shift};"));
            k.line(format!("add.u32 {row}, {tok_base}, {token};"));
            k.line(format!("setp.lt.u32 {live}, {row}, {m};"));
            k.line(format!("selp.u32 {}, {piece_bytes}, 0, {live};", size_b[j]));
            k.line(format!("min.u32 {row}, {row}, {m_less};"));
            k.line(format!("mul.wide.u32 {gb}, {row}, {row_bytes};"));
            k.line(format!("add.u64 {gb}, {gb}, {x};"));
            k.line(format!("mul.wide.u32 {wide}, {part}, {piece_bytes};"));
            k.line(format!("add.u64 {gb}, {gb}, {wide};"));
            k.line(format!("mad.lo.u32 {db}, {token}, {b_row_bytes}, {b_off};"));
            if shape.paired {
                // piece `q` of block `q / 8`: half `(q / 4) % 2`, lane `q % 4`, laid at `64 (q / 8) + 16 (q % 4) + 8 ((q / 4) % 2)`
                let lane_q = r(&mut k);
                k.line(format!("and.b32 {lane_q}, {part}, 3;"));
                k.line(format!("mad.lo.u32 {db}, {lane_q}, 16, {db};"));
                k.line(format!("shr.u32 {lane_q}, {part}, 2;"));
                if bps > 1 {
                    k.line(format!("and.b32 {lane_q}, {lane_q}, 1;"));
                }
                k.line(format!("mad.lo.u32 {db}, {lane_q}, 8, {db};"));
                if bps > 1 {
                    k.line(format!("shr.u32 {lane_q}, {part}, 3;"));
                    k.line(format!("mad.lo.u32 {db}, {lane_q}, 64, {db};"));
                }
            } else {
                k.line(format!("mad.lo.u32 {db}, {part}, 16, {db};"));
            }
        }
    }
    // the block scales of the stage's rows: one thread a row, bps words each
    let (gs, ds, scale_duty) = (rd(&mut k), r(&mut k), pr(&mut k));
    {
        let row = r(&mut k);
        k.line(format!("setp.lt.u32 {scale_duty}, {tid}, {tile_rows};"));
        k.line(format!("add.u32 {row}, {row_base}, {tid};"));
        k.line(format!("min.u32 {row}, {row}, {n_less};"));
        if let Some(w_scale) = w_scale {
            k.line(format!("mul.lo.u32 {row}, {row}, {blocks};"));
            k.line(format!("mad.wide.u32 {gs}, {row}, 4, {w_scale};"));
        } else {
            // the row's first step: its scales are the step's first 16 bytes
            emit_plane_row(&mut k, epilogue, row, half_n);
            let wide = rd(&mut k);
            k.line(format!("shr.u32 {tmp}, {row}, 5;"));
            k.line(format!("mul.wide.u32 {wide}, {tmp}, {step_stride};"));
            k.line(format!("add.u64 {gs}, {w_codes}, {wide};"));
            k.line(format!("and.b32 {tmp}, {row}, {};", STEP_GROUP_ROWS - 1));
            k.line(format!("mul.wide.u32 {wide}, {tmp}, {step_bytes};"));
            k.line(format!("add.u64 {gs}, {gs}, {wide};"));
        }
        // a Q8 row's `bps` scale words, or a `Q4_K` row's 16-byte step header
        k.line(format!(
            "mul.lo.u32 {ds}, {tid}, {};",
            if q4 { 16 } else { 4 * bps }
        ));
        k.line(format!("add.u32 {ds}, {ds}, {sa_off};"));
    }
    // affine: the rows' block biases the same way, and the tokens' block sums (one thread a token, bps words each)
    let (gbi, dbi, gxs, dxs, sum_duty) = (rd(&mut k), r(&mut k), rd(&mut k), r(&mut k), pr(&mut k));
    if let (Some(w_bias), Some(x_sum)) = (w_bias, x_sum) {
        let row = r(&mut k);
        k.line(format!("add.u32 {row}, {row_base}, {tid};"));
        k.line(format!("min.u32 {row}, {row}, {n_less};"));
        k.line(format!("mul.lo.u32 {row}, {row}, {blocks};"));
        k.line(format!("mad.wide.u32 {gbi}, {row}, 4, {w_bias};"));
        k.line(format!("mul.lo.u32 {dbi}, {tid}, {};", 4 * bps));
        k.line(format!("add.u32 {dbi}, {dbi}, {sb_off};"));
        k.line(format!("setp.lt.u32 {sum_duty}, {tid}, {tile_tokens};"));
        k.line(format!("add.u32 {row}, {tok_base}, {tid};"));
        k.line(format!("min.u32 {row}, {row}, {m_less};"));
        k.line(format!("mul.lo.u32 {row}, {row}, {blocks};"));
        k.line(format!("mad.wide.u32 {gxs}, {row}, 4, {x_sum};"));
        k.line(format!("mul.lo.u32 {dxs}, {tid}, {};", 4 * bps));
        k.line(format!("add.u32 {dxs}, {dxs}, {sx_off};"));
    }
    let (step_at, step_off, step_tmp) = (rd(&mut k), r(&mut k), r(&mut k));
    let pair_at = rd(&mut k);
    let issue = |k: &mut KernelBuilder, stage: Reg, dst: Reg| {
        for (&ga, &da) in gas.iter().zip(&das) {
            for block in 0..units {
                k.line(format!("add.u32 {dst}, {da}, {stage};"));
                k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
                k.line(format!("add.u32 {dst}, {dst}, {};", a_block * block));
                if steps_layout {
                    // the unit's step and its place in it: the lane's words of rows g and g + 8 at columns 4t and 16 + 4t
                    // (a `Q4_K` run is the stage's first block over two, plus `block`)
                    if q4 {
                        k.line(format!("shr.u32 {step_tmp}, {next_block}, 1;"));
                        k.line(format!("add.u32 {step_tmp}, {step_tmp}, {block};"));
                    } else {
                        k.line(format!("add.u32 {step_tmp}, {next_block}, {block};"));
                    }
                    k.line(format!(
                        "shr.u32 {step_off}, {step_tmp}, {};",
                        runs_a_step.trailing_zeros()
                    ));
                    k.line(format!(
                        "mul.lo.u32 {step_off}, {step_off}, {};",
                        STEP_GROUP_ROWS * step_bytes
                    ));
                    k.line(format!(
                        "and.b32 {step_tmp}, {step_tmp}, {};",
                        runs_a_step - 1
                    ));
                    k.line(format!(
                        "mad.lo.u32 {step_off}, {step_tmp}, 32, {step_off};"
                    ));
                    k.line(format!("cvt.u64.u32 {step_at}, {step_off};"));
                    k.line(format!("add.u64 {step_at}, {step_at}, {ga};"));
                    if shape.paired {
                        k.line(format!(
                            "cp.async.cg.shared.global [{dst}], [{step_at}], 16;"
                        ));
                        continue;
                    }
                    if fused {
                        // the second row `pair_off` bytes on (another group of the plane)
                        k.line(format!("add.u64 {pair_at}, {step_at}, {pair_off};"));
                        for (word, (from, at)) in
                            [(step_at, 0), (pair_at, 0), (step_at, 16), (pair_at, 16)]
                                .into_iter()
                                .enumerate()
                        {
                            k.line(format!(
                                "cp.async.ca.shared.global [{dst}+{}], [{from}+{at}], 4;",
                                4 * word
                            ));
                        }
                        continue;
                    }
                    for (word, at) in [0, 8 * step_bytes, 16, 8 * step_bytes + 16]
                        .into_iter()
                        .enumerate()
                    {
                        k.line(format!(
                            "cp.async.ca.shared.global [{dst}+{}], [{step_at}+{at}], 4;",
                            4 * word
                        ));
                    }
                } else {
                    k.line(format!(
                        "cp.async.cg.shared.global [{dst}], [{ga}+{}], 16;",
                        512 * block
                    ));
                }
            }
            if !steps_layout {
                k.line(format!("add.u64 {ga}, {ga}, {};", 512 * bps));
            }
        }
        for j in 0..pieces_b {
            k.line(format!("add.u32 {dst}, {}, {stage};", dbs[j]));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            let guard = if guarded {
                format!("@{} ", duty_b[j])
            } else {
                String::new()
            };
            if shape.paired {
                k.line(format!(
                    "{guard}cp.async.ca.shared.global [{dst}], [{}], 8, {};",
                    gbs[j], size_b[j]
                ));
            } else {
                k.line(format!(
                    "{guard}cp.async.cg.shared.global [{dst}], [{}], 16, {};",
                    gbs[j], size_b[j]
                ));
            }
        }
        for gb in &gbs {
            k.line(format!("add.u64 {gb}, {gb}, {};", 64 * bps));
        }
        if q4 {
            // the rows' step header (`d`, `dmin`, the packed scales and minima) of the step the stage's blocks lie in
            k.line(format!("add.u32 {dst}, {ds}, {stage};"));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            k.line(format!("shr.u32 {step_off}, {next_block}, 3;"));
            k.line(format!(
                "mul.lo.u32 {step_off}, {step_off}, {};",
                STEP_GROUP_ROWS * step_bytes
            ));
            k.line(format!("cvt.u64.u32 {step_at}, {step_off};"));
            k.line(format!("add.u64 {step_at}, {step_at}, {gs};"));
            k.line(format!(
                "@{scale_duty} cp.async.cg.shared.global [{dst}], [{step_at}], 16;"
            ));
        }
        for block in 0..if q4 { 0 } else { bps } {
            k.line(format!("add.u32 {dst}, {ds}, {stage};"));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            if steps_layout {
                // the word of the block's step header that holds its scale (the pair of blocks `2j`, `2j + 1`)
                k.line(format!("add.u32 {step_tmp}, {next_block}, {block};"));
                k.line(format!("shr.u32 {step_off}, {step_tmp}, 3;"));
                k.line(format!(
                    "mul.lo.u32 {step_off}, {step_off}, {};",
                    STEP_GROUP_ROWS * step_bytes
                ));
                k.line(format!("and.b32 {step_tmp}, {step_tmp}, 6;"));
                k.line(format!("mad.lo.u32 {step_off}, {step_tmp}, 2, {step_off};"));
                k.line(format!("cvt.u64.u32 {step_at}, {step_off};"));
                k.line(format!("add.u64 {step_at}, {step_at}, {gs};"));
                k.line(format!(
                    "@{scale_duty} cp.async.ca.shared.global [{dst}+{}], [{step_at}], 4;",
                    4 * block
                ));
            } else {
                k.line(format!(
                    "@{scale_duty} cp.async.ca.shared.global [{dst}+{}], [{gs}+{}], 4;",
                    4 * block,
                    4 * block
                ));
            }
        }
        if steps_layout {
            k.line(format!("add.u32 {next_block}, {next_block}, {bps};"));
        } else {
            k.line(format!("add.u64 {gs}, {gs}, {};", 4 * bps));
        }
        if affine {
            for block in 0..bps {
                k.line(format!("add.u32 {dst}, {dbi}, {stage};"));
                k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
                k.line(format!(
                    "@{scale_duty} cp.async.ca.shared.global [{dst}+{}], [{gbi}+{}], 4;",
                    4 * block,
                    4 * block
                ));
            }
            k.line(format!("add.u64 {gbi}, {gbi}, {};", 4 * bps));
            k.line(format!("add.u32 {dst}, {dxs}, {stage};"));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            k.line(format!(
                "@{sum_duty} cp.async.ca.shared.global [{dst}], [{gxs}], {};",
                4 * bps
            ));
            k.line(format!("add.u64 {gxs}, {gxs}, {};", 4 * bps));
        }
        k.line("cp.async.commit_group;");
    };
    let (stage_reg, dst, more, issued) = (r(&mut k), r(&mut k), pr(&mut k), r(&mut k));
    k.line(format!("mov.u32 {issued}, 0;"));
    for s in 0..stages - 1 {
        k.line(format!("setp.lt.u32 {more}, {issued}, {chunks};"));
        k.line(format!("@!{more} bra SKIP{s};"));
        k.line(format!("mov.u32 {stage_reg}, {};", s * stage_bytes));
        issue(&mut k, stage_reg, dst);
        k.line(format!("bra DONE{s};"));
        k.label(&format!("SKIP{s}"))?;
        k.line("cp.async.commit_group;");
        k.label(&format!("DONE{s}"))?;
        k.line(format!("add.u32 {issued}, {issued}, 1;"));
    }

    // ---- accumulators and constants ----
    let tiles = (tile_tokens / 8) as usize;
    let acc: Vec<[Reg; 4]> = (0..tiles * frags)
        .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
        .collect();
    for c in &acc {
        for reg in c {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
        }
    }
    let zero = [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)];
    for reg in zero {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    let (magic, c1152) = (r(&mut k), r(&mut k));
    k.line(format!("mov.b32 {magic}, 0x64646464;"));
    // signed codes are biased by 128 (xor 0x80) and read as 1024 + (code + 128); unsigned ones as 1024 + q
    k.line(format!(
        "mov.b32 {c1152}, {};",
        if affine || q4 {
            "0x64006400"
        } else {
            "0x64806480"
        }
    ));
    // `Q4_K`: a high nibble read as 1024 + 16 q is scaled by 1/16 and less 64; a fragment of ones sums a block's
    // activations on the matrix unit
    let (sixteenth, less64) = (r(&mut k), r(&mut k));
    let ones = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    if q4 {
        k.line(format!("mov.b32 {sixteenth}, 0x2C002C00;"));
        k.line(format!("mov.b32 {less64}, 0xD400D400;"));
        for reg in ones {
            k.line(format!("mov.b32 {reg}, 0x3C003C00;"));
        }
    }
    // this thread's addresses inside a stage
    let (fa, fsa, fb) = (r(&mut k), r(&mut k), r(&mut k));
    if shape.paired {
        // lane `l` names row `l % 8 + 8 ((l / 8) % 2)` of its warp's first tile at byte `16 (l / 16)`: the matrices are
        // the words of rows g and g + 8 at columns 4t, then at 16 + 4t, as the one-fragment tiles read them
        k.line(format!(
            "mad.lo.u32 {fa}, {wid}, {}, {sbase};",
            16 * PAIRED_ROW_BYTES * shape.frags
        ));
        k.line(format!("and.b32 {tmp}, {lane}, 7;"));
        k.line(format!("mad.lo.u32 {fa}, {tmp}, {PAIRED_ROW_BYTES}, {fa};"));
        k.line(format!("shr.u32 {tmp}, {lane}, 3;"));
        k.line(format!("and.b32 {tmp}, {tmp}, 1;"));
        k.line(format!(
            "mad.lo.u32 {fa}, {tmp}, {}, {fa};",
            8 * PAIRED_ROW_BYTES
        ));
        k.line(format!("shr.u32 {tmp}, {lane}, 4;"));
        k.line(format!("mad.lo.u32 {fa}, {tmp}, 16, {fa};"));
    } else {
        k.line(format!(
            "mad.lo.u32 {fa}, {wid}, {}, {sbase};",
            512 * shape.frags
        ));
        k.line(format!("mad.lo.u32 {tmp}, {lane}, 16, 0;"));
        k.line(format!("add.u32 {fa}, {fa}, {tmp};"));
    }
    // a row's scale words in a stage: `bps` words, or a `Q4_K` row's 16-byte header
    let row_scale_bytes = if q4 { 16 } else { 4 * bps };
    k.line(format!(
        "mad.lo.u32 {fsa}, {wid}, {}, {sbase};",
        16 * row_scale_bytes * shape.frags
    ));
    k.line(format!("mad.lo.u32 {fsa}, {g}, {row_scale_bytes}, {fsa};"));
    k.line(format!("add.u32 {fsa}, {fsa}, {sa_off};"));
    k.line(format!("mad.lo.u32 {fb}, {g}, {b_row_bytes}, {sbase};"));
    k.line(format!(
        "mad.lo.u32 {fb}, {t}, {}, {fb};",
        if shape.paired { 16 } else { 8 }
    ));
    k.line(format!("add.u32 {fb}, {fb}, {b_off};"));
    let (read_off, write_off, cnt) = (r(&mut k), r(&mut k), r(&mut k));
    let ring = stages * stage_bytes;
    k.line(format!("mov.u32 {read_off}, 0;"));
    k.line(format!(
        "mov.u32 {write_off}, {};",
        (stages - 1) * stage_bytes
    ));
    k.line(format!("mov.u32 {cnt}, 0;"));
    let (wrap, again) = (pr(&mut k), pr(&mut k));
    // fragment registers
    let words = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let afr: [[Reg; 4]; 2] = [
        [r(&mut k), r(&mut k), r(&mut k), r(&mut k)],
        [r(&mut k), r(&mut k), r(&mut k), r(&mut k)],
    ];
    let (s_lo, s_hi) = (fr(&mut k), fr(&mut k));
    let (scale_shift, scale_word) = (r(&mut k), r(&mut k));
    let (scale_half, scale_high) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
    let (b_lo, b_hi, fba, fx) = (fr(&mut k), fr(&mut k), r(&mut k), r(&mut k));
    let sx = [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)];
    if affine {
        // this thread's bias addresses inside a stage (as the scales') and its sums': token `2t` of an 8-token tile
        k.line(format!("sub.u32 {fba}, {fsa}, {sa_off};"));
        k.line(format!("add.u32 {fba}, {fba}, {sb_off};"));
        k.line(format!("mad.lo.u32 {fx}, {t}, {}, {sbase};", 8 * bps));
        k.line(format!("add.u32 {fx}, {fx}, {sx_off};"));
    }
    let bf = [[r(&mut k), r(&mut k)], [r(&mut k), r(&mut k)]];
    let dd: Vec<[Reg; 4]> = (0..tiles)
        .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
        .collect();
    let pair = r(&mut k);
    // paired: a block's token fragments, both `k16` halves of tile `j` in `bq[j]`
    let bq: Vec<[Reg; 4]> = if shape.paired {
        (0..tiles)
            .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
            .collect()
    } else {
        Vec::new()
    };
    // `Q4_K`: the block's place in its step, the header's words and their fields, the block sums of two token tiles
    // in flight (one-fragment tiles) or of every token tile's two tokens (the pairs tiles)
    let q4_regs = q4.then(|| Q4Regs {
        place: r(&mut k),
        shift: r(&mut k),
        high: pr(&mut k),
        header: [r(&mut k), r(&mut k), r(&mut k), r(&mut k)],
        fields: [r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k)],
        halves: [k.reg(RegClass::B16), k.reg(RegClass::B16)],
        floats: [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)],
        sums: [
            [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)],
            [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)],
        ],
        tile_sums: if shape.paired {
            (0..tiles).map(|_| [fr(&mut k), fr(&mut k)]).collect()
        } else {
            Vec::new()
        },
    });
    // `Q4_K` on more than one warp: a stage's block sums are summed once, the units (block, token tile) shared out over
    // the warps in turn, each by the tile's own two `mma` of ones, and laid in pad bytes the stage holds anyway (a paired
    // weight row's last 16 of 48, an activation row's 16 past its blocks), so every warp reads the same bits it summed
    // itself before, at a load and a barrier a stage in place of an `mma` pair a token tile and block. Only where a warp
    // is spared more than four pairs a stage: the short half tile (two warps, four token tiles, four pairs spared) ran 2
    // to 5 % slower shared below 44 tokens on the GB10, the barrier costing more than the pairs (diagnostic, 2026-12-18).
    // Only where the units share out evenly: the long pairs tile's eleven token tiles do not over four warps, so each of
    // its warps sums its own, the same bits
    let tiles_u = tile_tokens / 8;
    let spared = bps * tiles_u - bps * tiles_u / shape.warps;
    let shares_out = (bps * tiles_u).is_multiple_of(shape.warps)
        && (tiles_u.is_multiple_of(shape.warps) || shape.warps.is_multiple_of(tiles_u));
    let shared_sums = (q4 && shape.warps > 1 && spared > 4 && shares_out).then(|| {
        let warps = shape.warps;
        let (stride, base) = if shape.paired {
            (PAIRED_ROW_BYTES, 32)
        } else {
            (b_row_bytes, b_off + 64 * bps)
        };
        let sums = SharedSums {
            read: r(&mut k),
            write: r(&mut k),
            frags: r(&mut k),
            lane_at: r(&mut k),
            warp_at: r(&mut k),
            frag_at: r(&mut k),
            first: pr(&mut k),
            stride,
            tiles: tiles_u,
            per: bps * tiles_u / warps,
            warps,
        };
        // the lane's tokens `2t`, `2t + 1` of a unit: float `8 u + 2t` lies in row `(8 u + 2t) / 4`, at `4 ((2t) % 4)`
        k.line(format!("shr.u32 {tmp}, {t}, 1;"));
        k.line(format!(
            "mad.lo.u32 {}, {tmp}, {stride}, {sbase};",
            sums.lane_at
        ));
        k.line(format!("and.b32 {tmp}, {t}, 1;"));
        k.line(format!(
            "mad.lo.u32 {}, {tmp}, 8, {};",
            sums.lane_at, sums.lane_at
        ));
        k.line(format!(
            "add.u32 {}, {}, {base};",
            sums.lane_at, sums.lane_at
        ));
        // the warp's first unit is `wid`: its sums two rows a unit on, its fragments at tile `wid % tiles`, block `wid / tiles`
        k.line(format!(
            "mul.lo.u32 {}, {wid}, {};",
            sums.warp_at,
            2 * stride
        ));
        k.line(format!("and.b32 {tmp}, {wid}, {};", tiles_u - 1));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {};", 8 * b_row_bytes));
        k.line(format!("add.u32 {}, {fb}, {tmp};", sums.frag_at));
        k.line(format!(
            "shr.u32 {tmp}, {wid}, {};",
            tiles_u.trailing_zeros()
        ));
        k.line(format!(
            "mad.lo.u32 {}, {tmp}, 64, {};",
            sums.frag_at, sums.frag_at
        ));
        k.line(format!("setp.lt.u32 {}, {lane}, 4;", sums.first));
        sums
    });

    k.label("LOOP")?;
    k.line(format!("cp.async.wait_group {};", stages - 2));
    k.line("bar.sync 0;");
    k.line(format!("setp.lt.u32 {more}, {issued}, {chunks};"));
    k.line(format!("@!{more} bra SKIPL;"));
    issue(&mut k, write_off, dst);
    k.line("bra DONEL;");
    k.label("SKIPL")?;
    k.line("cp.async.commit_group;");
    k.label("DONEL")?;
    k.line(format!("add.u32 {issued}, {issued}, 1;"));
    if let (Some(sums), Some(q)) = (&shared_sums, &q4_regs) {
        k.line(format!(
            "add.u32 {}, {}, {read_off};",
            sums.read, sums.lane_at
        ));
        k.line(format!(
            "add.u32 {}, {}, {};",
            sums.write, sums.read, sums.warp_at
        ));
        k.line(format!(
            "add.u32 {}, {}, {read_off};",
            sums.frags, sums.frag_at
        ));
        for i in 0..sums.per {
            // unit `wid + warps i`: `warps i` past the warp's first, a whole number of tiles or of blocks
            let d = sums.warps * i;
            let frag_off = (d % sums.tiles) * 8 * b_row_bytes + 64 * (d / sums.tiles);
            let s = q.sums[i as usize % 2];
            if shape.paired {
                let b = bq[i as usize % bq.len()];
                k.line(format!(
                    "ld.shared.v4.b32 {{{},{},{},{}}}, [{}+{frag_off}];",
                    b[0], b[1], b[2], b[3], sums.frags
                ));
                k.mma_f16_m16n8k16_to(s, ones, [b[0], b[1]], zero)?;
                k.mma_f16_m16n8k16_to(s, ones, [b[2], b[3]], s)?;
            } else {
                for half in 0..2u32 {
                    let b = bf[half as usize];
                    k.line(format!(
                        "ld.shared.v2.b32 {{{},{}}}, [{}+{}];",
                        b[0],
                        b[1],
                        sums.frags,
                        frag_off + 32 * half
                    ));
                    k.mma_f16_m16n8k16_to(s, ones, b, if half == 0 { zero } else { s })?;
                }
            }
            k.line(format!(
                "@{} st.shared.v2.f32 [{}+{}], {{{},{}}};",
                sums.first,
                sums.write,
                2 * d * sums.stride,
                s[0],
                s[1]
            ));
        }
        k.line("bar.sync 0;");
    }
    for block in 0..bps {
        if let Some(q) = &q4_regs {
            // `Q4_K`: the block is nibble `block % 2` of run `block / 2`; its place in the step picks its scale and minimum
            let (run, nibble) = (block / 2, block % 2);
            k.line(format!("mad.lo.u32 {}, {cnt}, {bps}, {block};", q.place));
            k.line(format!("and.b32 {}, {}, 7;", q.place, q.place));
            k.line(format!("setp.ge.u32 {}, {}, 4;", q.high, q.place));
            k.line(format!("and.b32 {}, {}, 3;", q.shift, q.place));
            k.line(format!("shl.b32 {}, {}, 3;", q.shift, q.shift));
            let convert = |k: &mut KernelBuilder, words: &[Reg; 4]| {
                for half in 0..2usize {
                    let (w_row_g, w_row_g8) = (words[2 * half], words[2 * half + 1]);
                    for (slot, (word, selector)) in [
                        (w_row_g, 0x5140u32),
                        (w_row_g8, 0x5140),
                        (w_row_g, 0x5342),
                        (w_row_g8, 0x5342),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let a = afr[half][slot];
                        k.line(format!("prmt.b32 {pair}, {word}, {magic}, 0x{selector:x};"));
                        if nibble == 0 {
                            k.line(format!("and.b32 {pair}, {pair}, 0xFF0FFF0F;"));
                            k.line(format!("sub.rn.f16x2 {a}, {pair}, {c1152};"));
                        } else {
                            k.line(format!("and.b32 {pair}, {pair}, 0xFFF0FFF0;"));
                            k.line(format!("fma.rn.f16x2 {a}, {pair}, {sixteenth}, {less64};"));
                        }
                    }
                }
            };
            if shape.paired {
                // the block's token fragments and their sums once, then each of the warp's fragments
                k.line(format!("add.u32 {tmp}, {fb}, {read_off};"));
                for (j, b) in bq.iter().enumerate() {
                    k.line(format!(
                        "ld.shared.v4.b32 {{{},{},{},{}}}, [{tmp}+{}];",
                        b[0],
                        b[1],
                        b[2],
                        b[3],
                        j as u32 * 8 * b_row_bytes + 64 * block
                    ));
                    if let Some(sums) = &shared_sums {
                        sums.read_into(&mut k, q.tile_sums[j], block, j as u32);
                        continue;
                    }
                    let s = q.sums[j % 2];
                    k.mma_f16_m16n8k16_to(s, ones, [b[0], b[1]], zero)?;
                    k.mma_f16_m16n8k16_to(s, ones, [b[2], b[3]], s)?;
                    k.line(format!("mov.b32 {}, {};", q.tile_sums[j][0], s[0]));
                    k.line(format!("mov.b32 {}, {};", q.tile_sums[j][1], s[1]));
                }
                for f in 0..frags {
                    k.line(format!("add.u32 {tmp}, {fa}, {read_off};"));
                    k.line(format!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{},{},{},{}}}, [{tmp}+{}];",
                        words[0],
                        words[1],
                        words[2],
                        words[3],
                        a_block * run + 16 * PAIRED_ROW_BYTES * f as u32
                    ));
                    convert(&mut k, &words);
                    k.line(format!("add.u32 {tmp}, {fsa}, {read_off};"));
                    let rows_at = 16 * 16 * f as u32;
                    q.scale_and_bias(&mut k, tmp, rows_at, s_lo, b_lo);
                    q.scale_and_bias(&mut k, tmp, rows_at + 8 * 16, s_hi, b_hi);
                    for half in 0..2usize {
                        for (j, b) in bq.iter().enumerate() {
                            let operand = [b[2 * half], b[2 * half + 1]];
                            if half == 0 {
                                k.mma_f16_m16n8k16_to(dd[j], afr[0], operand, zero)?;
                            } else {
                                k.mma_f16_m16n8k16_to(dd[j], afr[1], operand, dd[j])?;
                            }
                        }
                    }
                    for j in 0..tiles {
                        let c = acc[f * tiles + j];
                        let sums = q.tile_sums[j];
                        for (i, (scale, bias, sum)) in [
                            (s_lo, b_lo, sums[0]),
                            (s_lo, b_lo, sums[1]),
                            (s_hi, b_hi, sums[0]),
                            (s_hi, b_hi, sums[1]),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            k.line(format!(
                                "fma.rn.f32 {}, {}, {scale}, {};",
                                c[i], dd[j][i], c[i]
                            ));
                            k.line(format!("fma.rn.f32 {}, {bias}, {sum}, {};", c[i], c[i]));
                        }
                    }
                }
                continue;
            }
            // one fragment a warp: the run's words once (the low nibbles' block reads them, the high one keeps them)
            if nibble == 0 {
                k.line(format!("add.u32 {tmp}, {fa}, {read_off};"));
                k.line(format!(
                    "ld.shared.v4.u32 {{{},{},{},{}}}, [{tmp}+{}];",
                    words[0],
                    words[1],
                    words[2],
                    words[3],
                    a_block * run
                ));
            }
            convert(&mut k, &words);
            k.line(format!("add.u32 {tmp}, {fsa}, {read_off};"));
            q.scale_and_bias(&mut k, tmp, 0, s_lo, b_lo);
            q.scale_and_bias(&mut k, tmp, 8 * 16, s_hi, b_hi);
            k.line(format!("add.u32 {tmp}, {fb}, {read_off};"));
            // each token tile's two `mma` of codes and two of ones, then its scaled sums, the sums alternating
            for (j, c) in acc.iter().enumerate() {
                let s = q.sums[j % 2];
                for half in 0..2usize {
                    k.line(format!(
                        "ld.shared.v2.b32 {{{},{}}}, [{tmp}+{}];",
                        bf[j % 2][0],
                        bf[j % 2][1],
                        j as u32 * 8 * b_row_bytes + 64 * block + 32 * half as u32
                    ));
                    let summed = shared_sums.is_some();
                    if half == 0 {
                        k.mma_f16_m16n8k16_to(dd[j], afr[0], bf[j % 2], zero)?;
                        if !summed {
                            k.mma_f16_m16n8k16_to(s, ones, bf[j % 2], zero)?;
                        }
                    } else {
                        k.mma_f16_m16n8k16_to(dd[j], afr[1], bf[j % 2], dd[j])?;
                        if !summed {
                            k.mma_f16_m16n8k16_to(s, ones, bf[j % 2], s)?;
                        }
                    }
                }
                if let Some(sums) = &shared_sums {
                    sums.read_into(&mut k, [s[0], s[1]], block, j as u32);
                }
                for (i, (scale, bias, sum)) in [
                    (s_lo, b_lo, s[0]),
                    (s_lo, b_lo, s[1]),
                    (s_hi, b_hi, s[0]),
                    (s_hi, b_hi, s[1]),
                ]
                .into_iter()
                .enumerate()
                {
                    k.line(format!(
                        "fma.rn.f32 {}, {}, {scale}, {};",
                        c[i], dd[j][i], c[i]
                    ));
                    k.line(format!("fma.rn.f32 {}, {bias}, {sum}, {};", c[i], c[i]));
                }
            }
            continue;
        }
        if shape.paired {
            // the block's token fragments once, then each of the warp's fragments: the same `mma` and `fma` as the
            // one-fragment tiles, each output's blocks in the same order
            k.line(format!("add.u32 {tmp}, {fb}, {read_off};"));
            for (j, b) in bq.iter().enumerate() {
                k.line(format!(
                    "ld.shared.v4.b32 {{{},{},{},{}}}, [{tmp}+{}];",
                    b[0],
                    b[1],
                    b[2],
                    b[3],
                    j as u32 * 8 * b_row_bytes + 64 * block
                ));
            }
            k.line(format!("mad.lo.u32 {scale_shift}, {cnt}, {bps}, {block};"));
            k.line(format!("and.b32 {scale_shift}, {scale_shift}, 1;"));
            k.line(format!("shl.b32 {scale_shift}, {scale_shift}, 4;"));
            for f in 0..frags {
                k.line(format!("add.u32 {tmp}, {fa}, {read_off};"));
                k.line(format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{},{},{},{}}}, [{tmp}+{}];",
                    words[0],
                    words[1],
                    words[2],
                    words[3],
                    a_block * block + 16 * PAIRED_ROW_BYTES * f as u32
                ));
                for half in 0..2usize {
                    let (w_row_g, w_row_g8) = (words[2 * half], words[2 * half + 1]);
                    for (slot, (word, selector)) in [
                        (w_row_g, 0x5140u32),
                        (w_row_g8, 0x5140),
                        (w_row_g, 0x5342),
                        (w_row_g8, 0x5342),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        k.line(format!("prmt.b32 {pair}, {word}, {magic}, 0x{selector:x};"));
                        k.line(format!(
                            "sub.rn.f16x2 {}, {pair}, {c1152};",
                            afr[half][slot]
                        ));
                    }
                }
                k.line(format!("add.u32 {tmp}, {fsa}, {read_off};"));
                let rows_at = 16 * 4 * bps * f as u32;
                for (scale, at) in [
                    (s_lo, rows_at + 4 * block),
                    (s_hi, rows_at + 8 * 4 * bps + 4 * block),
                ] {
                    k.line(format!("ld.shared.b32 {scale_word}, [{tmp}+{at}];"));
                    k.line(format!(
                        "shr.b32 {scale_word}, {scale_word}, {scale_shift};"
                    ));
                    k.line(format!(
                        "mov.b32 {{{scale_half}, {scale_high}}}, {scale_word};"
                    ));
                    k.line(format!("cvt.f32.f16 {scale}, {scale_half};"));
                }
                for half in 0..2usize {
                    for (j, b) in bq.iter().enumerate() {
                        let operand = [b[2 * half], b[2 * half + 1]];
                        if half == 0 {
                            k.mma_f16_m16n8k16_to(dd[j], afr[0], operand, zero)?;
                        } else {
                            k.mma_f16_m16n8k16_to(dd[j], afr[1], operand, dd[j])?;
                        }
                    }
                }
                for j in 0..tiles {
                    let c = acc[f * tiles + j];
                    for (i, scale) in [s_lo, s_lo, s_hi, s_hi].into_iter().enumerate() {
                        k.line(format!(
                            "fma.rn.f32 {}, {}, {scale}, {};",
                            c[i], dd[j][i], c[i]
                        ));
                    }
                }
            }
            continue;
        }
        // the warp's weight fragment: four words, turned into the f16x2 pairs of two mma
        k.line(format!("add.u32 {tmp}, {fa}, {read_off};"));
        k.line(format!(
            "ld.shared.v4.u32 {{{},{},{},{}}}, [{tmp}+{}];",
            words[0],
            words[1],
            words[2],
            words[3],
            a_block * block
        ));
        // (a drafter image holds its codes biased already)
        if weights == Weights::TileMajor {
            for word in words {
                k.line(format!("xor.b32 {word}, {word}, 0x80808080;"));
            }
        }
        for half in 0..2usize {
            let (w_row_g, w_row_g8) = (words[2 * half], words[2 * half + 1]);
            // a0 = low pair of the row g word, a1 = low pair of the row g + 8 word, a2/a3 the high pairs
            for (slot, (word, selector)) in [
                (w_row_g, 0x5140u32),
                (w_row_g8, 0x5140),
                (w_row_g, 0x5342),
                (w_row_g8, 0x5342),
            ]
            .into_iter()
            .enumerate()
            {
                k.line(format!("prmt.b32 {pair}, {word}, {magic}, 0x{selector:x};"));
                k.line(format!(
                    "sub.rn.f16x2 {}, {pair}, {c1152};",
                    afr[half][slot]
                ));
            }
        }
        k.line(format!("add.u32 {tmp}, {fsa}, {read_off};"));
        if steps_layout {
            // the pair word of each row's scale, its half by the block's parity, widened exactly to `f32`
            k.line(format!("mad.lo.u32 {scale_shift}, {cnt}, {bps}, {block};"));
            k.line(format!("and.b32 {scale_shift}, {scale_shift}, 1;"));
            k.line(format!("shl.b32 {scale_shift}, {scale_shift}, 4;"));
            for (scale, at) in [(s_lo, 4 * block), (s_hi, 8 * 4 * bps + 4 * block)] {
                k.line(format!("ld.shared.b32 {scale_word}, [{tmp}+{at}];"));
                k.line(format!(
                    "shr.b32 {scale_word}, {scale_word}, {scale_shift};"
                ));
                k.line(format!(
                    "mov.b32 {{{scale_half}, {scale_high}}}, {scale_word};"
                ));
                k.line(format!("cvt.f32.f16 {scale}, {scale_half};"));
            }
        } else {
            k.line(format!("ld.shared.f32 {s_lo}, [{tmp}+{}];", 4 * block));
            k.line(format!(
                "ld.shared.f32 {s_hi}, [{tmp}+{}];",
                8 * 4 * bps + 4 * block
            ));
        }
        if affine {
            k.line(format!("add.u32 {tmp}, {fba}, {read_off};"));
            k.line(format!("ld.shared.f32 {b_lo}, [{tmp}+{}];", 4 * block));
            k.line(format!(
                "ld.shared.f32 {b_hi}, [{tmp}+{}];",
                8 * 4 * bps + 4 * block
            ));
        }
        k.line(format!("add.u32 {tmp}, {fb}, {read_off};"));
        // all token tiles' first mma, then all second ones, then the scaled sums: independent mma in flight
        for half in 0..2usize {
            for j in 0..tiles {
                k.line(format!(
                    "ld.shared.v2.b32 {{{},{}}}, [{tmp}+{}];",
                    bf[j % 2][0],
                    bf[j % 2][1],
                    j as u32 * 8 * b_row_bytes + 64 * block + 32 * half as u32
                ));
                if half == 0 {
                    k.mma_f16_m16n8k16_to(dd[j], afr[0], bf[j % 2], zero)?;
                } else {
                    k.mma_f16_m16n8k16_to(dd[j], afr[1], bf[j % 2], dd[j])?;
                }
            }
        }
        if affine {
            k.line(format!("add.u32 {tmp}, {fx}, {read_off};"));
        }
        for (j, c) in acc.iter().enumerate() {
            // the block's dot products scaled by the rows' block scales and added to the running sums, in block order
            for (i, scale) in [s_lo, s_lo, s_hi, s_hi].into_iter().enumerate() {
                k.line(format!(
                    "fma.rn.f32 {}, {}, {scale}, {};",
                    c[i], dd[j][i], c[i]
                ));
            }
            if affine {
                // then the rows' block biases times the tokens' sums of the block's activations
                let (tok_a, tok_b) = if bps == 2 {
                    k.line(format!(
                        "ld.shared.v4.f32 {{{},{},{},{}}}, [{tmp}+{}];",
                        sx[0],
                        sx[1],
                        sx[2],
                        sx[3],
                        j as u32 * 8 * 4 * bps
                    ));
                    (sx[block as usize], sx[2 + block as usize])
                } else {
                    // the lane's two tokens' sums of this block, `bps` floats apart
                    for (reg, at) in [(sx[0], 4 * block), (sx[1], 4 * bps + 4 * block)] {
                        k.line(format!(
                            "ld.shared.f32 {reg}, [{tmp}+{}];",
                            j as u32 * 8 * 4 * bps + at
                        ));
                    }
                    (sx[0], sx[1])
                };
                for (i, (bias, sum)) in [(b_lo, tok_a), (b_lo, tok_b), (b_hi, tok_a), (b_hi, tok_b)]
                    .into_iter()
                    .enumerate()
                {
                    k.line(format!("fma.rn.f32 {}, {bias}, {sum}, {};", c[i], c[i]));
                }
            }
        }
    }
    k.line(format!("add.u32 {read_off}, {read_off}, {stage_bytes};"));
    k.line(format!("setp.eq.u32 {wrap}, {read_off}, {ring};"));
    k.line(format!("@{wrap} mov.u32 {read_off}, 0;"));
    k.line(format!("add.u32 {write_off}, {write_off}, {stage_bytes};"));
    k.line(format!("setp.eq.u32 {wrap}, {write_off}, {ring};"));
    k.line(format!("@{wrap} mov.u32 {write_off}, 0;"));
    k.line(format!("add.u32 {cnt}, {cnt}, 1;"));
    k.line(format!("setp.lt.u32 {again}, {cnt}, {chunks};"));
    k.line(format!("@{again} bra LOOP;"));
    let _ = row_bytes;

    // ---- out[token][row] ----
    let (row0, row1, tok0, tok1, idx) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (okr0, okr1, okt0, okt1, ok) = (pr(&mut k), pr(&mut k), pr(&mut k), pr(&mut k), pr(&mut k));
    let addr = rd(&mut k);
    let rope = (epilogue == StepEpilogue::RopeStore).then(|| RopeOperands::load(&mut k));
    k.line(format!("add.u32 {tmp}, {t}, {t};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {tok_base};"));
    let rope_tokens = rope
        .as_ref()
        .map(|rope| rope.tokens(&mut k, tmp, tiles, m))
        .unwrap_or_default();
    for f in 0..frags {
        k.line(format!(
            "mad.lo.u32 {row0}, {wid}, {}, {row_base};",
            16 * shape.frags
        ));
        k.line(format!("add.u32 {row0}, {row0}, {};", 16 * f));
        k.line(format!("add.u32 {row0}, {row0}, {g};"));
        k.line(format!("add.u32 {row1}, {row0}, 8;"));
        k.line(format!("setp.lt.u32 {okr0}, {row0}, {n};"));
        k.line(format!("setp.lt.u32 {okr1}, {row1}, {n};"));
        // a fused plane's two rows of the thread: gate j and up j, or a head's pair i and i + 64 (logical row0 < n holds both)
        let pair = if fused {
            let (j, head) = (r(&mut k), r(&mut k));
            k.line(format!("shr.u32 {head}, {row0}, 4;"));
            k.line(format!("and.b32 {idx}, {row0}, 7;"));
            if epilogue == StepEpilogue::SiluGate {
                k.line(format!("mad.lo.u32 {j}, {head}, 8, {idx};"));
            } else {
                // the pair's i = 8 (T % 8) + g of head T / 8
                k.line(format!("and.b32 {j}, {head}, 7;"));
                k.line(format!("mad.lo.u32 {j}, {j}, 8, {idx};"));
                k.line(format!("shr.u32 {head}, {head}, 3;"));
            }
            Some((j, head))
        } else {
            None
        };
        if let (Some(rope), Some((i, head))) = (rope.as_ref(), pair)
            && epilogue == StepEpilogue::RopeStore
        {
            rope.emit_fragment(
                &mut k,
                &acc[f * tiles..(f + 1) * tiles],
                &rope_tokens,
                (i, head, okr0),
                (n, out),
            );
            continue;
        }
        for (jt, c) in acc[f * tiles..(f + 1) * tiles].iter().enumerate() {
            k.line(format!("add.u32 {tok0}, {tmp}, {};", 8 * jt));
            k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
            k.line(format!("setp.lt.u32 {okt0}, {tok0}, {m};"));
            k.line(format!("setp.lt.u32 {okt1}, {tok1}, {m};"));
            match (epilogue, pair) {
                (StepEpilogue::SiluGate, Some((j, _))) => {
                    // out[token][j] = silu(gate) up, `f16`, n / 2 a row (`vox_silu_gate`'s instructions)
                    for (gate, up, token, okt) in
                        [(c[0], c[2], tok0, okt0), (c[1], c[3], tok1, okt1)]
                    {
                        k.line(format!("and.pred {ok}, {okr0}, {okt};"));
                        let res = super::elementwise::emit_silu_gate(&mut k, gate, up);
                        let h = k.reg(RegClass::B16);
                        k.line(format!("cvt.rn.f16.f32 {h}, {res};"));
                        k.line(format!("mad.lo.u32 {idx}, {token}, {half_n}, {j};"));
                        k.line(format!("mad.wide.u32 {addr}, {idx}, 2, {out};"));
                        k.line(format!("@{ok} st.global.b16 [{addr}], {h};"));
                    }
                }
                // stored by `emit_fragment` above
                (StepEpilogue::RopeStore, Some(_)) => {}
                _ => {
                    for (value, token, row, okr, okt) in [
                        (c[0], tok0, row0, okr0, okt0),
                        (c[1], tok1, row0, okr0, okt1),
                        (c[2], tok0, row1, okr1, okt0),
                        (c[3], tok1, row1, okr1, okt1),
                    ] {
                        k.line(format!("and.pred {ok}, {okr}, {okt};"));
                        k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
                        k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
                        k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
                    }
                }
            }
        }
    }
    k.line("ret;");
    k.finish()
}

/// The launch of `q8_gemm_f16_tiled` / `affine_gemm_f16_tiled` for `m` tokens against `n` rows of `k` elements.
#[must_use]
pub fn f16_launch_config(k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    launch_config(Geometry::LARGE, k, n, m)
}

/// The launch of [`q8_step_gemm_f16_wide`] for `m` tokens against `n` rows of `k` elements (a multiple of 64), its dynamic
/// shared memory named.
#[must_use]
pub fn f16_step_wide_launch_config(k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    launch_config(Geometry::STEPS_WIDE, k, n, m).map(|c| LaunchConfig {
        dynamic_shared_bytes: STEP_WIDE_SHARED_BYTES,
        ..c
    })
}

/// The launch of `q8_gemm_f16_small` / `affine_gemm_f16_small` for `m` tokens (at most [`F16_SMALL_LIMIT`]) against `n` rows
/// of `k` elements; `None` for a `k` that is not a whole number of their stages (the caller takes the large tile).
#[must_use]
pub fn f16_small_launch_config(k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    f16_small(m)
        .then(|| launch_config(Geometry::SMALL, k, n, m))
        .flatten()
}

/// **The 32-bit index of a product of `m` tokens against `n` rows of `k` elements that would wrap**, named, or `None`: the
/// kernels of this file form in 32 bits an output's `token n + row` (at most `m n - 1`; the fused epilogues' indices are
/// no larger), a row's or a token's first block `row (k / 32)` (scales, biases, block sums, a tile-major tile's codes) and
/// a step group's stride, `k / 256` steps of [`STEP_GROUP_ROWS`] rows of at most [`STEP_BYTES`]. Every launch of this
/// file refuses a shape it names ([`launch_config`]): past one, an output's index wraps onto token 0's.
#[must_use]
pub fn wrapping_index(k: u32, n: u32, m: u32) -> Option<&'static str> {
    let (k, n, m) = (u64::from(k), u64::from(n), u64::from(m));
    let most = u64::from(u32::MAX);
    if (m * n).saturating_sub(1) > most {
        Some("output index token n + row")
    } else if n.max(m).saturating_sub(1) * (k / 32) > most {
        Some("first block row (k / 32)")
    } else if k / 256 * u64::from(STEP_GROUP_ROWS * STEP_BYTES) > most {
        Some("step group stride")
    } else {
        None
    }
}

fn launch_config(shape: Geometry, k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    // a stage holds `q8_blocks` (Q8) or `affine_blocks` blocks of 32 elements of `k`: `k` is a whole number of stages of
    // either, and no index the kernel forms passes 32 bits
    (k > 0
        && k.is_multiple_of(32 * shape.q8_blocks.max(shape.affine_blocks))
        && n > 0
        && n.is_multiple_of(16)
        && m > 0
        && wrapping_index(k, n, m).is_none())
    .then(|| LaunchConfig {
        grid: [m.div_ceil(shape.tokens), n.div_ceil(shape.rows()), 1],
        block: [shape.threads(), 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The CPU definition of one output: `weights` the `s8` codes of a row (`k` of them), `scales` its block scales,
/// `x` the `f32` activations of a token. Each activation is rounded to `f16`, each block's dot is accumulated in `f32`
/// in the order of the pairs of `mma` (any order: the codes are exact and the products of an `f16` pair exact in
/// `f32`, so the sum differs from this one only in the last bits of the `f32` additions), and the blocks are
/// added by `fma` with their scales.
#[must_use]
pub fn q8_f16_reference(weights: &[i8], scales: &[f32], x: &[f32]) -> f32 {
    let half = |v: f32| half_round(v);
    let mut total = 0f32;
    for (b, scale) in scales.iter().enumerate() {
        let mut dot = 0f32;
        for i in 0..32 {
            dot += f32::from(weights[b * 32 + i]) * half(x[b * 32 + i]);
        }
        total = dot.mul_add(*scale, total);
    }
    total
}

/// `v` rounded to nearest-even `f16` and back.
fn half_round(v: f32) -> f32 {
    let bits = v.to_bits();
    let sign = bits & 0x8000_0000;
    let magnitude = bits & 0x7fff_ffff;
    if magnitude >= 0x477f_f000 {
        // past the largest half (65504 rounds up to infinity at 65520)
        return if magnitude > 0x7f80_0000 {
            v
        } else {
            f32::from_bits(sign | 0x7f80_0000)
        };
    }
    let exponent = (magnitude >> 23) as i32 - 127;
    // the unit in the last place of a half: 2^(exponent - 10) for normals, 2^-24 under 2^-14
    let ulp_exponent = exponent.max(-14) - 10;
    let ulp = f64::from(2f32.powi(ulp_exponent));
    let scaled = f64::from(f32::from_bits(magnitude)) / ulp;
    let rounded = scaled.round_ties_even() * ulp;
    let rounded = rounded as f32;
    if sign == 0 { rounded } else { -rounded }
}

/// The CPU definition of one output of [`affine_gemm_f16_tiled`] in `f64`: the dequantised weights
/// `scale * q + bias` against the activations rounded to half. The kernel's `f32` block arithmetic agrees with it
/// to a few `2^-24` of the block terms.
#[must_use]
pub fn affine_f16_reference(codes: &[u8], scales: &[f32], biases: &[f32], x: &[f32]) -> f64 {
    let mut total = 0f64;
    for b in 0..scales.len() {
        for i in 0..32 {
            let w = f64::from(scales[b]) * f64::from(codes[b * 32 + i]) + f64::from(biases[b]);
            total += w * f64::from(half_round(x[b * 32 + i]));
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_half_rounding_is_nearest_even_with_the_halfs_range() {
        assert_eq!(half_round(1.0), 1.0);
        assert_eq!(half_round(0.1), 0.099_975_586);
        assert_eq!(half_round(-300.123), -300.0);
        assert_eq!(half_round(65504.0), 65504.0);
        assert!(half_round(65520.0).is_infinite());
        // 2049 is halfway between the halves 2048 and 2050: the even mantissa, 2048
        assert_eq!(half_round(2049.0), 2048.0);
        assert_eq!(half_round(2051.0), 2052.0);
        // the smallest subnormal half, and half of it (ties to even: zero)
        assert_eq!(half_round(2f32.powi(-24)), 2f32.powi(-24));
        assert_eq!(half_round(2f32.powi(-25)), 0.0);
    }

    #[test]
    fn the_kernel_builds_and_its_launch_covers_every_row_and_token() {
        let kernel = q8_gemm_f16_tiled(Target::Sm121a).expect("the product builds");
        assert_eq!(kernel.descriptor.bounds.exact_block, Some([256, 1, 1]));
        let launch = f16_launch_config(1024, 304, 65).expect("a launch");
        assert_eq!(launch.grid, [2, 3, 1]);
        assert!(f16_launch_config(100, 16, 1).is_none());
        assert!(f16_launch_config(64, 17, 1).is_none());
        assert!(f16_launch_config(64, 16, 0).is_none());
    }

    #[test]
    fn the_reference_is_the_block_scaled_sum_of_codes_by_rounded_activations() {
        let weights: Vec<i8> = (0..64).map(|i| i as i8 - 32).collect();
        let x: Vec<f32> = (0..64).map(|i| i as f32 * 0.5).collect();
        let want: f32 = (0..2)
            .map(|b| {
                let dot: f32 = (0..32)
                    .map(|i| f32::from(weights[b * 32 + i]) * x[b * 32 + i])
                    .sum();
                dot * [0.5f32, 0.25][b]
            })
            .sum();
        let got = q8_f16_reference(&weights, &[0.5, 0.25], &x);
        assert!((got - want).abs() < 1e-3, "{got} against {want}");
    }

    #[test]
    fn the_affine_kernels_build_with_the_stage_the_q8_kernel_does_not_have() {
        let q8 = q8_gemm_f16_tiled(Target::Sm121a).expect("builds");
        let affine = affine_gemm_f16_tiled(Target::Sm121a).expect("builds");
        assert_eq!(affine.descriptor.name, "affine_gemm_f16_tiled");
        assert_ne!(q8.image.text(), affine.image.text());
        assert!(affine.image.text().contains("0x64006400"));
        assert!(q8.image.text().contains("0x64806480"));
        assert!(block_sums_f16(Target::Sm121a).is_ok());
        assert_eq!(
            block_sums_launch_config(513).expect("a launch").grid,
            [3, 1, 1]
        );
        assert!(block_sums_launch_config(0).is_none());
    }

    #[test]
    fn the_affine_reference_is_the_dequantised_dot_product() {
        let codes: Vec<u8> = (0..32).collect();
        let x = vec![1.0_f32; 32];
        // sum of (0.5 q - 7.75) over q = 0..31 = 0.5 * 496 - 7.75 * 32 = 0
        let want = affine_f16_reference(&codes, &[0.5], &[-7.75], &x);
        assert_eq!(want, 0.0);
        assert_eq!(
            affine_f16_reference(&codes, &[2.0], &[1.0], &x),
            2.0 * 496.0 + 32.0
        );
    }
}

#[cfg(test)]
mod dynamic_shared_tests {
    use super::*;

    /// **No launch admits a shape whose 32-bit indices wrap** (`wrapping_index`): the review's `k` 256, `n` 65,536 and
    /// `m` 65,537 (token 65,536's outputs on token 0's) refused by every tile in both forms, and the largest that fits,
    /// `m n = 2^32`, admitted by every tile that takes its tokens; each index named at its own edge.
    #[test]
    fn a_shape_past_the_32_bit_indices_is_refused() {
        assert_eq!(
            wrapping_index(256, 65_536, 65_537),
            Some("output index token n + row")
        );
        assert_eq!(wrapping_index(256, 65_536, 65_536), None);
        for tile in StepTile::ALL {
            assert!(
                tile.launch_config(256, 65_536, 65_537).is_none(),
                "{tile:?}"
            );
            assert!(
                tile.q4k_launch_config(256, 65_536, 65_537).is_none(),
                "{tile:?}"
            );
            if matches!(tile, StepTile::Tiny | StepTile::Small) {
                // at most 32 and 320 tokens: the most rows that fit at their limit, and 16 more
                let m = if tile == StepTile::Tiny {
                    F16_TINY_LIMIT
                } else {
                    F16_SMALL_LIMIT
                };
                let n = (u32::MAX / m + 1) / 16 * 16;
                assert!(tile.launch_config(256, n, m).is_some(), "{tile:?}");
                assert!(tile.launch_config(256, n + 16, m).is_none(), "{tile:?}");
                continue;
            }
            assert!(
                tile.launch_config(256, 65_536, 65_536).is_some(),
                "{tile:?}"
            );
            assert!(
                tile.q4k_launch_config(256, 65_536, 65_536).is_some(),
                "{tile:?}"
            );
        }
        // a row's first block: `(n - 1) (k / 32)` at 2^32 - 1, then past it
        let k = 32 * 65_537;
        assert_eq!(wrapping_index(k, 65_536, 1), None);
        assert_eq!(
            wrapping_index(k, 65_552, 1),
            Some("first block row (k / 32)")
        );
        // a step group's stride: 32 rows of 272 bytes a step
        let steps = u32::MAX / (STEP_GROUP_ROWS * STEP_BYTES);
        assert_eq!(wrapping_index(256 * steps, 16, 1), None);
        assert_eq!(
            wrapping_index(256 * (steps + 1), 16, 1),
            Some("step group stride")
        );
    }

    /// **A step tile's launch names the dynamic shared memory its kernel declares**, in each form and with each epilogue
    /// (`step_dynamic_bytes`): none where the stages fit a static array, all of them where they do not (the long pairs
    /// tile's `Q4_K` form, 58,368 B).
    #[test]
    fn step_dynamic_bytes_are_the_kernels() {
        for target in Target::ALL {
            for tile in StepTile::ALL {
                for epilogue in [
                    StepEpilogue::Store,
                    StepEpilogue::SiluGate,
                    StepEpilogue::RopeStore,
                ] {
                    let q8 = q8_step_gemm_f16_fused(target, tile, epilogue).expect("the Q8 tile");
                    let q4k = q4k_step_gemm_f16(target, tile, epilogue).expect("the Q4_K tile");
                    for (kernel, config) in [
                        (&q8, tile.launch_config(1024, 8192, 176)),
                        (&q4k, tile.q4k_launch_config(1024, 8192, 176)),
                    ] {
                        // the tiny and small tiles take no 176-token launch
                        let Some(config) = config else {
                            continue;
                        };
                        assert_eq!(
                            config.dynamic_shared_bytes,
                            kernel.descriptor.bounds.max_dynamic_shared_bytes,
                            "{target:?} {tile:?} {epilogue:?} {}",
                            kernel.descriptor.name
                        );
                    }
                }
            }
        }
        assert_eq!(
            step_dynamic_bytes(Weights::Q4kSteps, Geometry::STEPS_PAIRS_LONG),
            58_368
        );
    }
}
