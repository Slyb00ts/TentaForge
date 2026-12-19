// =============================================================================
// File: token_int8.rs
// Description: The host side of the token-int8 products (`token_int8.metal`): the quantiser of a token's row to int8 under one f16 scale, and its product against a one-run Q4_K plane, the few-row vector product and the prompt product on the matrix units, each the bits of `tenta_quant::token_int8`.
// Example: let quantize = kernels.token_int8_quantize((tokens, columns), &input, &mut codes, &mut sums, &mut scales)?;
// =============================================================================

//! **The definition** is `tenta_quant::token_int8` (meta's `INT8a` recipe, the owner's serving default of 2026-12-19
//! for Muse Glimmer): [`KernelSet::token_int8_quantize`] answers `quantize_token_int8`'s codes, run sums and scale, and
//! [`KernelSet::token_int8_product`] answers `q4_k_runs_int8_product`, bit for bit, at any token count and in any
//! batch: a run's integer dot is exact in any order, and every kernel runs the one `fma` chain over the runs in K order
//! (`token_int8_tests` holds both). The plane is read where the file lays it (row-major 144-byte `block_q4_K`), admitted
//! once by [`Q4kRunsShape::admit`] over the shared load rule.
//!
//! **Which kernel.** One token runs the vector product (`token_int8_q4k_vec_t<TB>_l<lanes>`, a weight row's lanes
//! reading its blocks where they lie and summing each run's dot exactly in `f32`); more run the matrix units
//! (`token_int8_q4k_gemm_<BM>_<BN>`, each run's 256 codes staged as int8 and multiplied into `int32` in one call), a
//! tile by the count and the plane ([`TokenInt8Kernel::of`]). No choice moves a bit.

use super::{
    KernelInput, KernelOutput, KernelSet, MetalBinding, MetalDispatch, MetalError, MetalPipeline,
    at_least, fixed_threads, words,
};
use crate::shape::Q4kRunsShape;

/// The Metal source of the token-int8 kernels, compiled after [`super::MPP_SOURCE`] (its MPP headers, `nan_max` and
/// `nan_simd_max`) and [`super::KERNEL_SOURCE`] (`q4k_half`).
pub const TOKEN_INT8_SOURCE: &str = include_str!("../token_int8.metal");

/// The tokens a threadgroup of `token_int8_q4k_vec_t<TB>_l<lanes>` holds.
const VECTOR_TOKEN_TILES: [u32; 4] = [1, 2, 4, 8];

/// The lanes a weight row of the vector product takes: 8 (eight a run) or 32 (eight a run, four runs a step).
const VECTOR_ROW_LANES: [u32; 2] = [8, 32];

/// The tiles of the matrix units (`token_int8_q4k_gemm_<BM>_<BN>`): tokens by weight rows. The 16-, 32- and 32-row
/// tiles of 16 and 32 tokens read the next run's codes while a run's product runs; the 64-row prompt tiles do not.
const MATRIX_TILES: [(u32, u32); 5] = [(16, 16), (32, 16), (32, 32), (64, 64), (128, 64)];

/// A plane of at most this many rows is narrow: its products have too few rows to fill the device a row a lane group.
const NARROW_ROWS: u32 = 1024;

/// A plane past the narrow ones of at most this many rows is short: its one-token product takes 8 lanes a row (a row
/// a lane group fills the device there), and its vector product runs to 3 tokens.
const SHORT_ROWS: u32 = 4096;

/// A plane of at least this many rows is a head: its few-token products take the 32-token tile.
const HEAD_ROWS: u32 = 100_000;

/// `TI8_VEC_SIMD_GROUPS` of the source: the SIMD groups of a vector product's threadgroup.
const VECTOR_SIMD_GROUPS: usize = 2;

/// `TI8_QUANTIZE_THREADS` of the source: one threadgroup a token.
const QUANTIZE_THREADS: usize = 256;

/// The token-int8 pipelines, built with the matrix-unit library.
pub(super) struct TokenInt8Pipelines {
    quantize: MetalPipeline,
    /// `token_int8_q4k_vec_t<TB>_l<lanes>`, by [`VECTOR_TOKEN_TILES`] then [`VECTOR_ROW_LANES`].
    vector: Vec<MetalPipeline>,
    /// `token_int8_q4k_gemm_<BM>_<BN>`, by [`MATRIX_TILES`].
    gemm: Vec<MetalPipeline>,
}

impl TokenInt8Pipelines {
    pub(super) fn build(
        pipeline: impl Fn(&str) -> Result<MetalPipeline, MetalError>,
    ) -> Result<Self, MetalError> {
        Ok(Self {
            quantize: pipeline("token_int8_quantize")?,
            vector: VECTOR_TOKEN_TILES
                .iter()
                .flat_map(|tokens| {
                    VECTOR_ROW_LANES
                        .iter()
                        .map(move |lanes| format!("token_int8_q4k_vec_t{tokens}_l{lanes}"))
                })
                .map(|name| pipeline(&name))
                .collect::<Result<_, _>>()?,
            gemm: MATRIX_TILES
                .iter()
                .map(|(tokens, rows)| pipeline(&format!("token_int8_q4k_gemm_{tokens}_{rows}")))
                .collect::<Result<_, _>>()?,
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
}

impl TokenInt8Kernel {
    /// **The kernel [`KernelSet::token_int8_product`] runs for `tokens` of `shape`**, a function of the shape and the
    /// count alone; every choice gives the same bits. Chosen from `token_int8_tests::token_int8_kernel_grid` on the M5
    /// Max over Muse Glimmer's shapes (2026-12-19, the vector product's codes made halves by their bits; diagnostic,
    /// sustained, the least of three grids, ms):
    /// - one token: the vector product, 8 lanes a row on a short plane (q 6,656 -> 4,096: 0.0307 against 0.0352 at
    ///   32), 32 lanes elsewhere (k 6,656 -> 256 0.0065 against 0.0144, ffn 0.1355 against 0.1387, down 0.1400 against
    ///   0.1445, the head 1.277 against 1.293, o a tie at 0.0326; the best matrix tile 0.040 to 1.46);
    /// - a narrow plane: the vector product, 32 lanes, up to 8 tokens (0.034 at 8 against 0.042), then the 32 x 16 tile
    ///   to 16 tokens and the 32 x 32 tile past them (512 tokens 0.053 against 0.070 on 128 x 64);
    /// - two tokens, and three on a short plane: the vector product, 8 lanes (two: q 0.035, o 0.038, ffn 0.157, down
    ///   0.192, the head 1.34 against 0.043 to 1.59 on the best tile; three: q 0.049 against 0.059, o and down a tie);
    /// - up to 16 tokens: the 16 x 16 tile (o 0.047, ffn 0.197, down 0.289 at 8 against 0.109 to 0.620 on the vector
    ///   product), the head the 32 x 16 tile (1.94 against 2.24 on 16 x 16);
    /// - up to 32 the 32 x 32 tile, up to 64 the 64 x 64 tile (the head 32 x 32: 2.56 against 2.99), and the 128 x 64
    ///   tile past 64 (ffn 512 tokens 1.48, down 1.57; the 64 x 64 tile 1.53, 1.64).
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
        if tokens <= 1 {
            vector(if short { 8 } else { 32 })
        } else if narrow {
            match tokens {
                0..=8 => vector(32),
                9..=16 => matrix(32, 16),
                _ => matrix(32, 32),
            }
        } else if tokens == 2 || (tokens == 3 && short) {
            vector(8)
        } else {
            match tokens {
                0..=16 if head => matrix(32, 16),
                0..=16 => matrix(16, 16),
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
    /// token's int8 codes in element order, the exact code sum of each run of 256 (`i32`, `tokens × columns / 256`) and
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
        if tokens == 0 {
            return Err(refuse(KERNEL, "no tokens".to_owned()));
        }
        if columns == 0 || !columns.is_multiple_of(256) {
            return Err(refuse(
                KERNEL,
                format!("{columns} columns are not whole runs of 256"),
            ));
        }
        let count = (tokens as usize)
            .checked_mul(columns as usize)
            .ok_or_else(|| refuse(KERNEL, format!("{tokens} x {columns} overflows")))?;
        at_least("input", input.byte_len(), count * 4)?;
        at_least("codes", codes.byte_len(), count)?;
        at_least("run_sums", run_sums.byte_len(), count / 256 * 4)?;
        at_least("scales", scales.byte_len(), tokens as usize * 4)?;
        Ok(MetalDispatch::checked(
            &pipelines.quantize,
            vec![
                input.bind(),
                codes.bind(),
                run_sums.bind(),
                scales.bind(),
                MetalBinding::Inline(words(&[tokens, columns])),
            ],
            [tokens as usize, 1, 1],
            [fixed_threads(&pipelines.quantize, QUANTIZE_THREADS)?, 1, 1],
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
        if tokens == 0 {
            return Err(refuse(KERNEL, "no tokens".to_owned()));
        }
        let (rows, columns) = (shape.rows() as usize, shape.columns() as usize);
        let count = (tokens as usize)
            .checked_mul(columns)
            .ok_or_else(|| refuse(KERNEL, format!("{tokens} x {columns} overflows")))?;
        at_least("weights", weights.byte_len(), shape.weight_bytes())?;
        at_least("codes", codes.byte_len(), count)?;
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
                let rows_a_group = VECTOR_SIMD_GROUPS * 32 / lanes as usize;
                (
                    &pipelines.vector[at.0 * VECTOR_ROW_LANES.len() + at.1],
                    [
                        rows.div_ceil(rows_a_group),
                        (tokens as usize).div_ceil(tile as usize),
                        1,
                    ],
                    VECTOR_SIMD_GROUPS * 32,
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
                    &pipelines.gemm[at],
                    [
                        rows.div_ceil(tile_rows as usize),
                        (tokens as usize).div_ceil(tile as usize),
                        1,
                    ],
                    tile as usize / 16 * 32,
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
