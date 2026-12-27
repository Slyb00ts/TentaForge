// =============================================================================
// File: token_int8.rs
// Description: The host side of the token-int8 products (`token_int8.metal`): the quantiser of a token's row to int8 under one f16 scale, and its product against a one-run Q4_K plane, the few-row vector product and the prompt product on the matrix units, each the bits of `tenta_quant::token_int8`.
// Example: let quantize = kernels.token_int8_quantize((tokens, columns), &input, &mut codes, &mut sums, &mut scales)?;
// =============================================================================

//! **The definition** is `tenta_quant::token_int8` (meta's `INT8a` recipe, the owner's serving default of 2026-12-19
//! for Muse Glimmer): [`KernelSet::token_int8_quantize`] answers `quantize_token_int8`'s codes, run sums and scale, and
//! [`KernelSet::token_int8_product`] answers `q4_k_runs_int8_product`, bit for bit, at any token count and in any
//! batch: a run's integer dot is exact in any order, and every kernel runs the one `fma` chain over the runs in K order
//! (`token_int8_tests` holds both). The plane is admitted once by [`Q4kRunsShape::admit`] over the shared load rule and read
//! where the file lays it (row-major 144-byte `block_q4_K`) or in the tiles [`Q4kRunsShape::lay_tile`] made of it: every
//! kernel is built for both orders (`_laid`).
//!
//! **Which kernel.** One token runs the vector product (`token_int8_q4k_vec_t<TB>_l<lanes>`, a weight row's lanes
//! reading its blocks where they lie and summing each run's dot exactly in `f32`); more run the matrix units
//! (`token_int8_q4k_gemm_<BM>_<BN>`, each run's 256 codes staged as int8 and multiplied into `int32` in one call), a
//! tile by the count and the plane ([`TokenInt8Kernel::of`]). Two to eight tokens run them over the file's own nibbles
//! (`token_int8_q4k_native_<S>`), against codes the quantiser splits by their sign for such a pass
//! ([`crate::placement::token_int8_code_bytes`]). No choice moves a bit.

use super::{
    KernelInput, KernelOutput, KernelSet, MetalBinding, MetalDispatch, MetalError, MetalPipeline,
    at_least, fixed_threads, gemma4_post_norm_threads, words,
};
use crate::placement::{TOKEN_INT8_NATIVE_TOKENS, token_int8_code_bytes};
use crate::shape::{Q4kRunsShape, RmsNormShape};

/// The Metal source of the token-int8 kernels, compiled after [`super::MPP_SOURCE`] (its MPP headers, `nan_max` and
/// `nan_simd_max`) and [`super::KERNEL_SOURCE`] (`q4k_half`).
pub const TOKEN_INT8_SOURCE: &str = include_str!("../token_int8.metal");

/// The tokens a threadgroup of `token_int8_q4k_vec_t<TB>_l<lanes>` holds.
const VECTOR_TOKEN_TILES: [u32; 4] = [1, 2, 4, 8];

/// The lanes a weight row of the vector product takes: 8 (eight a run) or 32 (eight a run, four runs a step).
const VECTOR_ROW_LANES: [u32; 2] = [8, 32];

/// The tiles of the matrix units (`token_int8_q4k_gemm_<BM>_<BN>`): tokens by weight rows. The tiles of
/// 16 and 32 rows read the next run's codes while a run's product runs; the 64-row prompt tiles do not.
const MATRIX_TILES: [(u32, u32); 7] = [
    (16, 16),
    (32, 16),
    (32, 32),
    (64, 16),
    (64, 32),
    (64, 64),
    (128, 64),
];

/// The weight rows of a native tile (`TI8_NATIVE_ROWS` of the source).
const NATIVE_ROWS: usize = 16;

/// The SIMD groups a native tile deals a row's runs to (`token_int8_q4k_native_<S>`).
const NATIVE_GROUPS: [u32; 2] = [2, 4];

/// A plane of at most this many rows is narrow: its products have too few rows to fill the device a row a lane group.
const NARROW_ROWS: u32 = 1024;

/// A plane past the narrow ones of at most this many rows is short: its one-token product takes 8 lanes a row (a row
/// a lane group fills the device there), and its vector product runs to 3 tokens.
const SHORT_ROWS: u32 = 4096;

/// A laid plane of at most this many runs over all its tiles of sixteen rows is light (Muse Glimmer's q, gate and o
/// hold 6,656, its feed-forward planes 32,448): its passes of 9 to 64 tokens take tiles of fewer rows.
const LIGHT_PLANE_RUNS: u32 = 16_384;

/// A plane of at least this many rows is a head: its few-token products take the 32-token tile.
const HEAD_ROWS: u32 = 100_000;

/// A row of at most this many columns has too few runs for four SIMD groups of a native tile: it takes two.
const FEW_COLUMNS: u32 = 4096;

/// `TI8_VEC_SIMD_GROUPS` of the source: the SIMD groups of a vector product's threadgroup.
const VECTOR_SIMD_GROUPS: usize = 2;

/// `TI8_QUANTIZE_THREADS` of the source: one threadgroup a token.
const QUANTIZE_THREADS: usize = 256;

/// `TI8_NORM_COLUMNS` of the source: the widest row [`KernelSet::token_int8_post_norm`] takes.
const POST_NORM_COLUMNS: u32 = 8192;
/// `TI8_NORM_HELD` of the source: the columns a thread of that launch holds.
const POST_NORM_HELD: usize = 16;

/// `TI8_GATE_THREADS` of the source: a run a SIMD group, so the sigmoid gate takes rows of at most 256 columns each.
const GATE_THREADS: usize = 512;

/// The product's pipelines over planes of one order.
struct ProductPipelines {
    /// `token_int8_q4k_vec_t<TB>_l<lanes>`, by [`VECTOR_TOKEN_TILES`] then [`VECTOR_ROW_LANES`].
    vector: Vec<MetalPipeline>,
    /// `token_int8_q4k_gemm_<BM>_<BN>`, by [`MATRIX_TILES`].
    gemm: Vec<MetalPipeline>,
    /// `token_int8_q4k_native_<S>`, by [`NATIVE_GROUPS`].
    native: Vec<MetalPipeline>,
}

/// The token-int8 pipelines, built with the matrix-unit library.
pub(super) struct TokenInt8Pipelines {
    quantize: MetalPipeline,
    /// The product over planes as the file lays them, and over laid ones ([`Q4kRunsShape::is_laid`]).
    filed: ProductPipelines,
    laid: ProductPipelines,
    sigmoid_gate: MetalPipeline,
    post_norm: MetalPipeline,
    silu_peaks: MetalPipeline,
    quantize_peaked: MetalPipeline,
}

impl ProductPipelines {
    fn build(
        pipeline: &impl Fn(&str) -> Result<MetalPipeline, MetalError>,
        order: &str,
    ) -> Result<Self, MetalError> {
        Ok(Self {
            vector: VECTOR_TOKEN_TILES
                .iter()
                .flat_map(|tokens| {
                    VECTOR_ROW_LANES
                        .iter()
                        .map(move |lanes| format!("token_int8_q4k_vec_t{tokens}_l{lanes}{order}"))
                })
                .map(|name| pipeline(&name))
                .collect::<Result<_, _>>()?,
            gemm: MATRIX_TILES
                .iter()
                .map(|(tokens, rows)| {
                    pipeline(&format!("token_int8_q4k_gemm_{tokens}_{rows}{order}"))
                })
                .collect::<Result<_, _>>()?,
            native: NATIVE_GROUPS
                .iter()
                .map(|groups| pipeline(&format!("token_int8_q4k_native_{groups}{order}")))
                .collect::<Result<_, _>>()?,
        })
    }
}

impl TokenInt8Pipelines {
    pub(super) fn build(
        pipeline: impl Fn(&str) -> Result<MetalPipeline, MetalError>,
    ) -> Result<Self, MetalError> {
        Ok(Self {
            quantize: pipeline("token_int8_quantize")?,
            filed: ProductPipelines::build(&pipeline, "")?,
            laid: ProductPipelines::build(&pipeline, "_laid")?,
            sigmoid_gate: pipeline("token_int8_sigmoid_gate")?,
            post_norm: pipeline("token_int8_post_norm")?,
            silu_peaks: pipeline("token_int8_silu_peaks")?,
            quantize_peaked: pipeline("token_int8_quantize_peaked")?,
        })
    }
}

/// The kernel a token-int8 product runs on ([`KernelSet::token_int8_product_on`]); every one gives the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenInt8Kernel {
    /// `token_int8_q4k_vec_t<tokens>_l<lanes>`: `tokens` one of 1, 2, 4, 8 a threadgroup (more tokens take more
    /// threadgroups), `lanes` 8 or 32 a weight row.
    Vector { tokens: u32, lanes: u32 },
    /// `token_int8_q4k_gemm_<tokens>_<rows>`, a tile of [`MATRIX_TILES`].
    Matrix { tokens: u32, rows: u32 },
    /// `token_int8_q4k_native_<groups>`: a pass of [`TOKEN_INT8_NATIVE_TOKENS`] over the file's own nibbles, a row's runs dealt to
    /// `groups` SIMD groups, one of [`NATIVE_GROUPS`].
    Native { groups: u32 },
}

impl TokenInt8Kernel {
    /// **The kernel [`KernelSet::token_int8_product`] runs for `tokens` of `shape`**, a function of the shape and the
    /// count alone; every choice gives the same bits. Chosen from `token_int8_tests::token_int8_kernel_grid` on the M5
    /// Max over Muse Glimmer's shapes (2026-12-26, one grid, diagnostic, sustained, ms):
    /// - one token: the vector product, 8 lanes a row on a short plane (q 6,656 -> 4,096: 0.033 against 0.035 at 32),
    ///   32 lanes elsewhere (k 6,656 -> 256 0.007 against 0.015, the head 1.305 against 1.346, the rest ties);
    /// - a narrow plane: the vector product, 32 lanes, to 3 tokens (0.015 against 0.022), the native tile to 8 (0.021
    ///   against 0.034), the 32 x 16 tile to 16 and the 32 x 32 tile past them;
    /// - two tokens: the vector product, 8 lanes (q 0.035 against 0.039 on the native tile, ffn 0.162 against 0.171, the
    ///   head 1.35 against 1.50), but on a plane that reduces the native tile (down 0.186 against 0.196);
    /// - 3 to 8 tokens: the native tile (at 8 against the best other: q 0.039 and 0.062, o 0.043 and 0.049, ffn 0.177 and
    ///   0.212, down 0.196 and 0.300, the head 1.57 and 1.68), over two SIMD groups where a row is short, else four;
    /// - to 16 tokens the 16 x 16 tile, the head the 32 x 16 tile; to 32 the 32 x 32 tile; to 64 the 64 x 64 tile (the
    ///   head 32 x 32: 2.71 against 3.01), and past 64 the 128 x 64 tile.
    ///
    /// A laid plane has its own row of choices (`token_int8_tests::token_int8_order_speed` and one grid of its tiles,
    /// 2026-12-27, M5 Max, diagnostic, sustained, compilers beside it, us in the file's order and laid): the native tile
    /// from two tokens on (at 8: q 39.6 and 36.2, k 20.4 and 17.7, o 39.6 and 36.0, ffn 176 and 149, down 196 and 181);
    /// past 8 the narrow and the light planes on tiles of fewer rows, whose next run is read ahead (at 64: q 82 and 78,
    /// k 51 and 44, o 67 and 57; on the file order's tiles they lose 15 to 35 %), and the 64 x 64 tile for every
    /// longer pass (at 512: ffn 1,566 and 1,518, down 1,777 and 1,643).
    #[must_use]
    pub fn of(shape: Q4kRunsShape, tokens: u32) -> Self {
        let rows = shape.rows();
        let vector = |lanes: u32| Self::Vector {
            tokens: VECTOR_TOKEN_TILES
                .into_iter()
                .find(|tile| *tile >= tokens)
                .unwrap_or(8),
            lanes,
        };
        let matrix = |tokens: u32, rows: u32| Self::Matrix { tokens, rows };
        let narrow = rows <= NARROW_ROWS;
        let short = !narrow && rows <= SHORT_ROWS;
        let head = rows >= HEAD_ROWS;
        let native = |groups: u32| Self::Native { groups };
        if shape.is_laid() && tokens > *TOKEN_INT8_NATIVE_TOKENS.end() {
            let light = shape.rows() / 16 * (shape.columns() / 256) <= LIGHT_PLANE_RUNS;
            match tokens {
                _ if narrow => matrix(64, 16),
                0..=16 if light => matrix(32, 16),
                17..=32 if short => matrix(32, 16),
                0..=16 => matrix(16, 16),
                17..=32 => matrix(32, 32),
                33..=64 if light => matrix(64, 32),
                _ => matrix(64, 64),
            }
        } else if tokens <= 1 {
            vector(if short { 8 } else { 32 })
        } else if narrow {
            match tokens {
                0..=3 => vector(32),
                4..=8 => native(4),
                9..=16 => matrix(32, 16),
                _ => matrix(32, 32),
            }
        } else if tokens == 2 && !shape.is_laid() && shape.columns() < 2 * rows {
            vector(8)
        } else {
            match tokens {
                0..=8 if shape.is_laid() => native(if short { 2 } else { 4 }),
                0..=8 => native(if shape.columns() <= FEW_COLUMNS { 2 } else { 4 }),
                9..=16 if head => matrix(32, 16),
                9..=16 => matrix(16, 16),
                17..=32 => matrix(32, 32),
                33..=64 if head => matrix(32, 32),
                33..=64 => matrix(64, 64),
                _ => matrix(128, 64),
            }
        }
    }
}

fn refuse(kernel: &'static str, reason: String) -> MetalError {
    MetalError::InvalidShape { kernel, reason }
}

/// `TI8_SPREAD_RUNS` of the source: the runs a threadgroup of the spread launches takes, one a SIMD group.
const SPREAD_RUNS: usize = 8;

/// The bytes of `tokens` rows of `columns` floats, whole runs of 256.
fn token_int8_float_bytes(
    kernel: &'static str,
    (tokens, columns): (u32, u32),
) -> Result<usize, MetalError> {
    if tokens == 0 || columns == 0 || !columns.is_multiple_of(256) {
        return Err(refuse(
            kernel,
            format!("{tokens} rows of {columns} columns"),
        ));
    }
    (tokens as usize)
        .checked_mul(columns as usize * 4)
        .ok_or_else(|| refuse(kernel, format!("{tokens} x {columns} overflows")))
}

impl KernelSet {
    /// **Whether the token-int8 kernels serve on this device**: they compile with the matrix-unit library.
    #[must_use]
    pub fn token_int8_serves(&self) -> bool {
        self.mpp.is_some()
    }

    fn token_int8_pipelines(
        &self,
        kernel: &'static str,
    ) -> Result<&TokenInt8Pipelines, MetalError> {
        Ok(&self.mpp_or_refuse(kernel)?.token_int8)
    }

    /// **Quantises `tokens` rows of `columns` floats** (`token_int8_quantize`, `tenta_quant::quantize_token_int8`): each
    /// token's int8 codes in element order (behind them, for a pass of [`TOKEN_INT8_NATIVE_TOKENS`], the split codes), the exact code sum of each run of 256 (`i32`, `tokens × columns / 256`) and
    /// its scale (`f32`, one a token). Refused for no tokens or a width that is not whole runs.
    pub fn token_int8_quantize<'a>(
        &'a self,
        (tokens, columns): (u32, u32),
        input: impl KernelInput<'a>,
        codes: impl KernelOutput<'a>,
        run_sums: impl KernelOutput<'a>,
        scales: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const KERNEL: &str = "token_int8_quantize";
        let pipelines = self.token_int8_pipelines(KERNEL)?;
        let params = Self::token_int8_rows(
            KERNEL,
            (tokens, columns),
            (codes.byte_len(), run_sums.byte_len(), scales.byte_len()),
        )?;
        at_least(
            "input",
            input.byte_len(),
            tokens as usize * columns as usize * 4,
        )?;
        Ok(MetalDispatch::checked(
            &pipelines.quantize,
            vec![
                input.bind(),
                codes.bind(),
                run_sums.bind(),
                scales.bind(),
                MetalBinding::Inline(words(&params)),
            ],
            [tokens as usize, 1, 1],
            [fixed_threads(&pipelines.quantize, QUANTIZE_THREADS)?, 1, 1],
        ))
    }

    /// **What a quantiser of `tokens` rows of `columns` writes**, held to its buffers: its parameter words
    /// (`TokenInt8QuantizeParams`).
    fn token_int8_rows(
        kernel: &'static str,
        (tokens, columns): (u32, u32),
        (codes, run_sums, scales): (usize, usize, usize),
    ) -> Result<[u32; 3], MetalError> {
        if tokens == 0 {
            return Err(refuse(kernel, "no tokens".to_owned()));
        }
        if columns == 0 || !columns.is_multiple_of(256) {
            return Err(refuse(
                kernel,
                format!("{columns} columns are not whole runs of 256"),
            ));
        }
        let count = (tokens as usize)
            .checked_mul(columns as usize)
            .ok_or_else(|| refuse(kernel, format!("{tokens} x {columns} overflows")))?;
        let code_bytes = token_int8_code_bytes(tokens as usize, columns as usize);
        at_least("codes", codes, code_bytes)?;
        at_least("run_sums", run_sums, count / 256 * 4)?;
        at_least("scales", scales, tokens as usize * 4)?;
        Ok([tokens, columns, u32::from(code_bytes > count)])
    }

    /// **Whether [`Self::token_int8_post_norm`] takes rows of `columns`**: whole runs, no wider than it holds.
    #[must_use]
    pub fn token_int8_post_norm_serves(&self, columns: u32) -> bool {
        let threads = gemma4_post_norm_threads(columns);
        columns.is_multiple_of(256)
            && (1..=POST_NORM_COLUMNS).contains(&columns)
            && columns as usize <= threads * POST_NORM_HELD
            && self.mpp.as_ref().is_some_and(|mpp| {
                mpp.token_int8.post_norm.max_threads_per_threadgroup() >= threads
            })
    }

    /// **[`Self::gemma4_post_norm_f32`] with a next norm, and [`Self::token_int8_quantize`] of that norm, in one launch**
    /// (`token_int8_post_norm`): `sum = h + rms(x) * weight`, then the codes, run sums and scales of
    /// `rms(sum) * next_weight` (its epsilon `next.1`), the bits the two give in turn. The norm's floats are not written.
    #[allow(clippy::too_many_arguments)]
    pub fn token_int8_post_norm<'a, W: KernelInput<'a>>(
        &'a self,
        shape: RmsNormShape,
        x: impl KernelInput<'a>,
        weight: impl KernelInput<'a>,
        h: impl KernelInput<'a>,
        sum: impl KernelOutput<'a>,
        (next_weight, next_epsilon): (W, f32),
        codes: impl KernelOutput<'a>,
        run_sums: impl KernelOutput<'a>,
        scales: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const KERNEL: &str = "token_int8_post_norm";
        let pipelines = self.token_int8_pipelines(KERNEL)?;
        let columns = shape.columns();
        if shape.input_stride() != columns || !self.token_int8_post_norm_serves(columns) {
            return Err(refuse(KERNEL, format!("rows of {columns} columns")));
        }
        at_least("x", x.byte_len(), shape.matrix_bytes())?;
        at_least("weight", weight.byte_len(), shape.weight_bytes())?;
        at_least("h", h.byte_len(), shape.matrix_bytes())?;
        at_least("sum", sum.byte_len(), shape.matrix_bytes())?;
        at_least("next weight", next_weight.byte_len(), shape.weight_bytes())?;
        let [tokens, columns, split] = Self::token_int8_rows(
            KERNEL,
            (shape.rows(), columns),
            (codes.byte_len(), run_sums.byte_len(), scales.byte_len()),
        )?;
        let threads = gemma4_post_norm_threads(columns);
        Ok(MetalDispatch::checked(
            &pipelines.post_norm,
            vec![
                x.bind(),
                weight.bind(),
                h.bind(),
                sum.bind(),
                next_weight.bind(),
                codes.bind(),
                run_sums.bind(),
                scales.bind(),
                MetalBinding::Inline(words(&[
                    tokens,
                    columns,
                    split,
                    shape.epsilon().to_bits(),
                    next_epsilon.to_bits(),
                ])),
            ],
            [tokens as usize, 1, 1],
            [fixed_threads(&pipelines.post_norm, threads)?, 1, 1],
        ))
    }

    /// **Whether [`Self::token_int8_sigmoid_gate`] takes rows of `columns`**: whole runs, no more than its SIMD groups.
    #[must_use]
    pub fn token_int8_sigmoid_gate_serves(&self, columns: u32) -> bool {
        columns.is_multiple_of(256)
            && (1..=GATE_THREADS / 32).contains(&(columns as usize / 256))
            && self.mpp.as_ref().is_some_and(|mpp| {
                mpp.token_int8.sigmoid_gate.max_threads_per_threadgroup() >= GATE_THREADS
            })
    }

    /// **[`Self::sigmoid_gate_f32`] and [`Self::token_int8_quantize`] of its rows in one launch**
    /// (`token_int8_sigmoid_gate`): the codes, run sums and scales of `values / (1 + e^(-gate))`, the bits the two give in
    /// turn. The gated floats are not written.
    pub fn token_int8_sigmoid_gate<'a>(
        &'a self,
        (tokens, columns): (u32, u32),
        gate: impl KernelInput<'a>,
        values: impl KernelInput<'a>,
        codes: impl KernelOutput<'a>,
        run_sums: impl KernelOutput<'a>,
        scales: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const KERNEL: &str = "token_int8_sigmoid_gate";
        let pipelines = self.token_int8_pipelines(KERNEL)?;
        let params = Self::token_int8_rows(
            KERNEL,
            (tokens, columns),
            (codes.byte_len(), run_sums.byte_len(), scales.byte_len()),
        )?;
        if !self.token_int8_sigmoid_gate_serves(columns) {
            return Err(refuse(KERNEL, format!("rows of {columns} columns")));
        }
        let bytes = token_int8_float_bytes(KERNEL, (tokens, columns))?;
        at_least("gate", gate.byte_len(), bytes)?;
        at_least("values", values.byte_len(), bytes)?;
        Ok(MetalDispatch::checked(
            &pipelines.sigmoid_gate,
            vec![
                gate.bind(),
                values.bind(),
                codes.bind(),
                run_sums.bind(),
                scales.bind(),
                MetalBinding::Inline(words(&params)),
            ],
            [tokens as usize, 1, 1],
            [fixed_threads(&pipelines.sigmoid_gate, GATE_THREADS)?, 1, 1],
        ))
    }

    /// **`gemma4_silu_gate_f32` with every run's largest magnitude** (`token_int8_silu_peaks`): `values = silu(x) * other`,
    /// the gate's bits, and `peaks` (`f32`, `tokens x columns / 256`), which [`Self::token_int8_quantize_peaked`] reads.
    pub fn token_int8_silu_peaks<'a>(
        &'a self,
        (tokens, columns): (u32, u32),
        x: impl KernelInput<'a>,
        other: impl KernelInput<'a>,
        values: impl KernelOutput<'a>,
        peaks: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const KERNEL: &str = "token_int8_silu_peaks";
        let pipelines = self.token_int8_pipelines(KERNEL)?;
        let bytes = token_int8_float_bytes(KERNEL, (tokens, columns))?;
        at_least("gate", x.byte_len(), bytes)?;
        at_least("other", other.byte_len(), bytes)?;
        at_least("values", values.byte_len(), bytes)?;
        at_least("peaks", peaks.byte_len(), bytes / 256)?;
        Ok(MetalDispatch::checked(
            &pipelines.silu_peaks,
            vec![
                x.bind(),
                other.bind(),
                values.bind(),
                peaks.bind(),
                MetalBinding::Inline(words(&[tokens, columns, 0])),
            ],
            [
                (columns as usize / 256).div_ceil(SPREAD_RUNS),
                tokens as usize,
                1,
            ],
            [
                fixed_threads(&pipelines.silu_peaks, SPREAD_RUNS * 32)?,
                1,
                1,
            ],
        ))
    }

    /// **[`Self::token_int8_quantize`] of rows whose runs' largest magnitudes a launch before left in `peaks`**
    /// ([`Self::token_int8_silu_peaks`]): the same codes, sums and scales, a row spread over many threadgroups.
    pub fn token_int8_quantize_peaked<'a>(
        &'a self,
        (tokens, columns): (u32, u32),
        input: impl KernelInput<'a>,
        peaks: impl KernelInput<'a>,
        codes: impl KernelOutput<'a>,
        run_sums: impl KernelOutput<'a>,
        scales: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const KERNEL: &str = "token_int8_quantize_peaked";
        let pipelines = self.token_int8_pipelines(KERNEL)?;
        let params = Self::token_int8_rows(
            KERNEL,
            (tokens, columns),
            (codes.byte_len(), run_sums.byte_len(), scales.byte_len()),
        )?;
        let bytes = token_int8_float_bytes(KERNEL, (tokens, columns))?;
        at_least("input", input.byte_len(), bytes)?;
        at_least("peaks", peaks.byte_len(), bytes / 256)?;
        Ok(MetalDispatch::checked(
            &pipelines.quantize_peaked,
            vec![
                input.bind(),
                peaks.bind(),
                codes.bind(),
                run_sums.bind(),
                scales.bind(),
                MetalBinding::Inline(words(&params)),
            ],
            [
                (columns as usize / 256).div_ceil(SPREAD_RUNS),
                tokens as usize,
                1,
            ],
            [
                fixed_threads(&pipelines.quantize_peaked, SPREAD_RUNS * 32)?,
                1,
                1,
            ],
        ))
    }

    /// **The product of an admitted one-run `Q4_K` plane and `tokens` quantised tokens**
    /// (`tenta_quant::q4_k_runs_int8_product`): `output[token × rows + row]` from [`Self::token_int8_quantize`]'s codes,
    /// run sums and scales. The kernel is [`TokenInt8Kernel::of`]'s; every kernel gives the same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn token_int8_product<'a>(
        &'a self,
        shape: Q4kRunsShape,
        tokens: u32,
        weights: impl KernelInput<'a>,
        codes: impl KernelInput<'a>,
        run_sums: impl KernelInput<'a>,
        scales: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        self.token_int8_product_on(
            TokenInt8Kernel::of(shape, tokens),
            shape,
            tokens,
            (weights, codes, run_sums, scales),
            output,
        )
    }

    /// [`Self::token_int8_product`] on the kernel named (tests hold every kernel to the same bits, diagnostics price
    /// them).
    pub fn token_int8_product_on<'a>(
        &'a self,
        kernel: TokenInt8Kernel,
        shape: Q4kRunsShape,
        tokens: u32,
        (weights, codes, run_sums, scales): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const KERNEL: &str = "token_int8_product";
        let pipelines = self.token_int8_pipelines(KERNEL)?;
        let products = if shape.is_laid() {
            &pipelines.laid
        } else {
            &pipelines.filed
        };
        if tokens == 0 {
            return Err(refuse(KERNEL, "no tokens".to_owned()));
        }
        let (rows, columns) = (shape.rows() as usize, shape.columns() as usize);
        let count = (tokens as usize)
            .checked_mul(columns)
            .ok_or_else(|| refuse(KERNEL, format!("{tokens} x {columns} overflows")))?;
        at_least("weights", weights.byte_len(), shape.weight_bytes())?;
        at_least(
            "codes",
            codes.byte_len(),
            match kernel {
                TokenInt8Kernel::Native { .. } => token_int8_code_bytes(tokens as usize, columns),
                _ => count,
            },
        )?;
        at_least("run_sums", run_sums.byte_len(), count / 256 * 4)?;
        at_least("scales", scales.byte_len(), tokens as usize * 4)?;
        at_least("output", output.byte_len(), tokens as usize * rows * 4)?;
        let (pipeline, grid, threads) = match kernel {
            TokenInt8Kernel::Vector {
                tokens: tile,
                lanes,
            } => {
                let at = VECTOR_TOKEN_TILES
                    .iter()
                    .position(|t| *t == tile)
                    .zip(VECTOR_ROW_LANES.iter().position(|l| *l == lanes))
                    .ok_or_else(|| {
                        refuse(
                            KERNEL,
                            format!("no vector kernel of {tile} tokens and {lanes} lanes a row"),
                        )
                    })?;
                // a laid plane's threadgroup takes a tile whole
                let (rows_a_group, threads) = if shape.is_laid() {
                    (
                        Q4kRunsShape::LAID_ROWS,
                        Q4kRunsShape::LAID_ROWS * lanes as usize,
                    )
                } else {
                    (
                        VECTOR_SIMD_GROUPS * 32 / lanes as usize,
                        VECTOR_SIMD_GROUPS * 32,
                    )
                };
                (
                    &products.vector[at.0 * VECTOR_ROW_LANES.len() + at.1],
                    [
                        rows.div_ceil(rows_a_group),
                        (tokens as usize).div_ceil(tile as usize),
                        1,
                    ],
                    threads,
                )
            }
            TokenInt8Kernel::Matrix {
                tokens: tile,
                rows: tile_rows,
            } => {
                let at = MATRIX_TILES
                    .iter()
                    .position(|t| *t == (tile, tile_rows))
                    .ok_or_else(|| {
                        refuse(
                            KERNEL,
                            format!("no matrix tile of {tile} tokens by {tile_rows} rows"),
                        )
                    })?;
                (
                    &products.gemm[at],
                    [
                        rows.div_ceil(tile_rows as usize),
                        (tokens as usize).div_ceil(tile as usize),
                        1,
                    ],
                    tile as usize / 16 * 32,
                )
            }
            TokenInt8Kernel::Native { groups } => {
                let at = NATIVE_GROUPS
                    .iter()
                    .position(|g| *g == groups)
                    .filter(|_| TOKEN_INT8_NATIVE_TOKENS.contains(&tokens))
                    .ok_or_else(|| {
                        refuse(
                            KERNEL,
                            format!("no native tile of {groups} SIMD groups for {tokens} tokens"),
                        )
                    })?;
                (
                    &products.native[at],
                    [rows.div_ceil(NATIVE_ROWS), 1, 1],
                    groups as usize * 32,
                )
            }
        };
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                weights.bind(),
                codes.bind(),
                run_sums.bind(),
                scales.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[tokens, shape.rows(), shape.columns()])),
            ],
            grid,
            [fixed_threads(pipeline, threads)?, 1, 1],
        ))
    }
}
