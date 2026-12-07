// =============================================================================
// File: gemma4_oracle.rs
// Description: The CPU oracle's Gemma 4 products as functions of plain slices (ADR-0016 amendment of 2026-12-02, decision 9): the Q8 activation quantizer, the Q4_0 and Q6_K integer products and the exact F16 product, exactly as the Gemma 4 engine runs them, for the GPU backends' card checks.
// Example: let out = tenta_backend_cpu::gemma4_oracle::q4_0_product(&plane, rows, columns, &values, tokens)?;
// =============================================================================

//! **What this is.** The definitions a GPU backend's Gemma 4 products are held to, bit for bit: each function runs
//! the code `dense_engine::gemma4` runs (the quantizer and the integer product of `encoder_int`, the exact
//! product of `dense_kernels`), over a plane of row-major blocks and token-major activation rows; the norm and
//! the GELU-tanh are the engine's own, which a GPU's kernels are held to within a tolerance; the rotary, the tables'
//! gather and the per-layer inputs are the engine's too. Nothing here is a second implementation.

use crate::dense_kernels::{Quant, product, read_out, shared};
use crate::encoder_int::{
    Activations, IntFormat, Job, PlaneGeometry, Q4_0_STEP_BYTES, product_group,
};
use std::io;
use tenta_core_types::encoding_code::Q4_0_SOURCE;

/// Bytes of one 256-column step of a `Q6_K` row.
const Q6_K_STEP_BYTES: usize = 210;
/// The `Q6_K` destination encoding of a Gemma 4 image.
const Q6_K_ENCODING: u32 = tenta_execution_artifact::GEMMA4_Q6_K;

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

/// **The activation quantizer**: `tokens` rows of `columns` values in `Q8` blocks of `block` (32 for a `Q4_0` plane,
/// 256 for a `Q6_K` one); answers the codes (row-major), one scale a block, and the sum of every sixteen codes.
///
/// # Errors
///
/// A block that is neither or a row that is not whole blocks. A block holding a NaN or an infinity is no error: it takes a
/// NaN scale and no code, so its products are NaN.
pub fn q8_blocks(
    values: &[f32],
    tokens: usize,
    columns: usize,
    block: usize,
) -> io::Result<(Vec<i8>, Vec<f32>, Vec<i32>)> {
    let format = match block {
        32 => IntFormat::Q8,
        256 => IntFormat::Q6,
        _ => return Err(invalid("a Gemma 4 activation block is 32 or 256 values")),
    };
    let activations = Activations::quantise(values, tokens, columns, format)?;
    Ok((activations.q, activations.scale, activations.sums))
}

/// The integer product of a plane of `rows` rows of `columns` columns in `encoding` against `tokens` rows of
/// `values`, token-major (`out[t · rows + o]`), as the engine's `products` runs it.
#[allow(clippy::too_many_arguments)]
fn integer_product(
    plane: &[u8],
    encoding: u32,
    step_bytes: usize,
    format: IntFormat,
    rows: usize,
    columns: usize,
    values: &[f32],
    tokens: usize,
) -> io::Result<Vec<f32>> {
    if rows == 0 || tokens == 0 || !columns.is_multiple_of(256) {
        return Err(invalid(
            "a Gemma 4 product of no row or token, or of a row not whole steps",
        ));
    }
    let length = rows * (columns / 256) * step_bytes;
    if plane.len() < length {
        return Err(invalid("a Gemma 4 plane shorter than its rows"));
    }
    let geometry = PlaneGeometry {
        encoding,
        rows,
        padding: 0,
        columns,
        block_bytes: step_bytes,
        length: length as u64,
        offset: 0,
    };
    let activations = Activations::quantise(values, tokens, columns, format)?;
    let mut out = vec![0.0_f32; tokens * rows];
    let job = Job::over(&geometry, plane, 0, rows, &activations, &mut out, None)?;
    product_group(&[job])?;
    Ok(out)
}

/// **The `Q4_0` product**: the file's row-major `Q4_0` blocks against the activations in `Q8` blocks of 32.
///
/// # Errors
///
/// A shape [`q8_blocks`] or the product refuses.
pub fn q4_0_product(
    plane: &[u8],
    rows: usize,
    columns: usize,
    values: &[f32],
    tokens: usize,
) -> io::Result<Vec<f32>> {
    integer_product(
        plane,
        Q4_0_SOURCE,
        Q4_0_STEP_BYTES,
        IntFormat::Q8,
        rows,
        columns,
        values,
        tokens,
    )
}

/// **The `Q6_K` product**: the file's row-major `Q6_K` blocks against the activations in `Q8` blocks of 256.
///
/// # Errors
///
/// A shape [`q8_blocks`] or the product refuses.
pub fn q6_k_product(
    plane: &[u8],
    rows: usize,
    columns: usize,
    values: &[f32],
    tokens: usize,
) -> io::Result<Vec<f32>> {
    integer_product(
        plane,
        Q6_K_ENCODING,
        Q6_K_STEP_BYTES,
        IntFormat::Q6,
        rows,
        columns,
        values,
        tokens,
    )
}

/// **The exact `F16` product**: row-major half-precision rows against binary32 rows, the dense decoder's sixteen
/// lanes and fixed tree.
///
/// # Errors
///
/// A plane shorter than its rows or activations shorter than their tokens.
pub fn f16_product(
    plane: &[u8],
    rows: usize,
    columns: usize,
    values: &[f32],
    tokens: usize,
) -> io::Result<Vec<f32>> {
    if plane.len() < rows * columns * 2 || values.len() < tokens * columns {
        return Err(invalid("a Gemma 4 F16 product's operands are short"));
    }
    let cells = shared(tokens * rows);
    product(
        crate::encoder_kernels::kernel_isa(),
        Quant::F16,
        &plane[..rows * columns * 2],
        rows,
        columns,
        &values[..tokens * columns],
        tokens,
        &cells,
    );
    let mut out = vec![0.0_f32; tokens * rows];
    read_out(&cells, &mut out);
    Ok(out)
}

/// **The engine's root-mean-square norm of one row**: `x · (1 / sqrt(Σx² / n + ε)) · w`, the squares added in
/// ascending order.
///
/// # Errors
///
/// A weight or output of another length than the row.
pub fn rms_norm(row: &[f32], weight: &[f32], epsilon: f32) -> io::Result<Vec<f32>> {
    if weight.len() != row.len() {
        return Err(invalid("a Gemma 4 norm's weight is not its row's length"));
    }
    let mut out = vec![0.0_f32; row.len()];
    crate::dense_kernels::rms_norm(row, weight, epsilon, &mut out);
    Ok(out)
}

/// **The engine's GELU-tanh**: `0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))` in `f64`, rounded once.
#[must_use]
pub fn gelu_tanh(value: f32) -> f32 {
    crate::dense_engine::gemma4::gelu_tanh(value)
}

/// **The engine's rotary**: every head of `row` (heads of `angles.len()` values) turned by `angles` (the pairs'
/// cosines, then their sines; [`tenta_schedule::rotary::rotary_angles`]), pair `i` the values `i` and `i + half`.
pub fn rotate_halves(row: &mut [f32], angles: &[f32]) {
    crate::dense_engine::gemma4::rotate_halves(row, angles);
}

/// **A `Q6_K` table's rows gathered by token**: `table` holds `rows` rows of `columns` values (whole 256-value steps);
/// each token's row as `f32` times `scale`, token-major.
///
/// # Errors
///
/// A table shorter than its rows, a width not whole steps, or a token past the table.
pub fn gathered_rows(
    table: &[u8],
    rows: usize,
    columns: usize,
    tokens: &[u32],
    scale: f32,
) -> io::Result<Vec<f32>> {
    let row_bytes = columns / 256 * Q6_K_STEP_BYTES;
    if !columns.is_multiple_of(256) || table.len() < rows * row_bytes {
        return Err(invalid("a Gemma 4 table shorter than its rows"));
    }
    let mut out = vec![0.0_f32; tokens.len() * columns];
    for (token, to) in tokens.iter().zip(out.chunks_exact_mut(columns)) {
        let at = *token as usize;
        if at >= rows {
            return Err(invalid("a token past the Gemma 4 table"));
        }
        crate::dense_engine::gemma4::gathered_row(
            &table[at * row_bytes..(at + 1) * row_bytes],
            scale,
            to,
        );
    }
    Ok(out)
}

/// **The engine's scaled sum** over `x` (and `y`): `(x + y) · s`, or `x · s` with no `y`.
///
/// # Errors
///
/// A `y` of another length than `x`.
pub fn scaled_sum(x: &[f32], y: Option<&[f32]>, scale: f32) -> io::Result<Vec<f32>> {
    match y {
        Some(y) if y.len() != x.len() => {
            Err(invalid("a Gemma 4 scaled sum's operands differ in length"))
        }
        Some(y) => Ok(x
            .iter()
            .zip(y)
            .map(|(x, y)| crate::dense_engine::gemma4::scaled_sum(*x, Some(*y), scale))
            .collect()),
        None => Ok(x
            .iter()
            .map(|x| crate::dense_engine::gemma4::scaled_sum(*x, None, scale))
            .collect()),
    }
}

/// **The engine's per-layer inputs** of `tokens`' rows of `state` (rows of `hidden`): `projection` the `F16` plane of
/// `layers · per_layer` rows, `table` the `Q6_K` token table of `vocabulary` rows of `layers · per_layer` values,
/// `norm` the projection's norm.
///
/// # Errors
///
/// Operands shorter than their figures, or a token past the table.
#[allow(clippy::too_many_arguments)]
pub fn per_layer_inputs(
    projection: &[u8],
    table: &[u8],
    vocabulary: usize,
    norm: &[f32],
    epsilon: f32,
    hidden: usize,
    per_layer: usize,
    layers: usize,
    state: &[f32],
    tokens: &[u32],
) -> io::Result<Vec<f32>> {
    let width = layers * per_layer;
    let row_bytes = width / 256 * Q6_K_STEP_BYTES;
    if projection.len() < width * hidden * 2
        || table.len() < vocabulary * row_bytes
        || norm.len() != per_layer
        || state.len() < tokens.len() * hidden
        || !width.is_multiple_of(256)
    {
        return Err(invalid("a Gemma 4 per-layer input's operands are short"));
    }
    let row = |token: u32| -> io::Result<&[u8]> {
        let at = token as usize;
        if at >= vocabulary {
            return Err(invalid("a token past the Gemma 4 table"));
        }
        Ok(&table[at * row_bytes..(at + 1) * row_bytes])
    };
    crate::dense_engine::gemma4::per_layer_inputs(
        crate::encoder_kernels::kernel_isa(),
        crate::dense_engine::gemma4::PerLayerInput {
            projection: &projection[..width * hidden * 2],
            table: &row,
            norm,
            epsilon,
            hidden,
            per_layer,
            layers,
        },
        &state[..tokens.len() * hidden],
        tokens,
    )
}

/// **The logits of one seat stepped by the CPU's dense program** (Gemma 4's body, or the dense body that steps a
/// Llama-shaped decoder such as Bielik): the program of `metadata` and `constants` over the
/// weights arena `weights`, a seat of `capacity` positions, the prompt in one step and then every decode token alone;
/// answers the logits row of the prompt's last token, then one a decode token. The same program, seat and words the
/// CPU engine serves by under `--prompt-precision exact`: every plane by the exact `f32` product (the dequantised rows
/// against `f32` activations, sixteen lanes and the fixed tree), never the integer one, whose `Q8` activation blocks
/// put each product 1e-3 to 5e-3 off the exact one on the 31B (the coordinator's ruling of 2026-12-05; a GPU's
/// half-precision activations put it 1e-4 off). A GPU backend's whole step is held to it within a stated tolerance.
///
/// # Errors
///
/// Metadata the dense program does not read, a weights arena short of its planes, an empty prompt, or a refused step.
pub fn model_logits(
    metadata: &tenta_execution_artifact::ResidentMetadata,
    constants: &[u8],
    weights: &[u8],
    capacity: usize,
    prompt: &[u32],
    decodes: &[u32],
) -> io::Result<Vec<Vec<f32>>> {
    if prompt.is_empty() {
        return Err(invalid(
            "the oracle's logits read a prompt of one token or more",
        ));
    }
    let mut program = crate::dense_engine::DenseProgram::new(metadata, constants)?;
    // the exact `f32` product: a reference no noisier than the device it holds (the coordinator's ruling of 2026-12-05)
    program.compute = crate::encoder_int::Compute::Exact;
    #[cfg(feature = "drift-control")]
    if DECLARED_PRODUCTS.get() == DeclaredProducts::IntegerQ8 {
        program.compute = crate::encoder_int::Compute::Int;
    }
    // the dense body's half operands: its planes rounded once to half, owned by this program and gone with it
    #[cfg(feature = "drift-control")]
    if declared_half_operands() {
        program.halved = Some(crate::dense_engine::HalvedPlanes::default());
    }
    program.admit_arena(weights.len())?;
    let mut seat = program.seat(capacity)?;
    let mut rows = Vec::with_capacity(1 + decodes.len());
    let mut row = vec![0.0_f32; program.vocabulary];
    program.step(weights, &mut seat, prompt, 0, Some(&mut row))?;
    rows.push(row.clone());
    for (index, token) in decodes.iter().enumerate() {
        program.step(
            weights,
            &mut seat,
            &[*token],
            prompt.len() + index,
            Some(&mut row),
        )?;
        rows.push(row.clone());
    }
    Ok(rows)
}

#[cfg(feature = "drift-control")]
thread_local! {
    /// **The drift control's fault**: while set on the stepping thread to a pattern, the last bit of the values that
    /// pattern picks among those the engine's norms answer (`Gemma4Body::normed`, and the dense body's: the attention,
    /// feed-forward and final norms) is flipped ([`flip_last_bits`]).
    pub(crate) static NORM_LAST_BIT_FLIPPED: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(feature = "drift-control")]
thread_local! {
    /// **The declared products**: while set on the stepping thread, the products step this arithmetic in place of the
    /// exact one ([`DeclaredProducts`]).
    static DECLARED_PRODUCTS: std::cell::Cell<DeclaredProducts> = const { std::cell::Cell::new(DeclaredProducts::Exact) };
}

#[cfg(feature = "drift-control")]
thread_local! {
    /// **The declared attention in half**: while set on the stepping thread, every attention reads its query rounded once
    /// to half before the scores and its weights rounded once to half before they weigh the values, the softmax's total
    /// in `f32`.
    static ATTENTION_IN_HALF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the stepping thread's exact products read their activations rounded once to half ([`model_logits_drawn`]
/// under [`DeclaredProducts::HalfOperands`]).
#[cfg(feature = "drift-control")]
pub(crate) fn declared_half_operands() -> bool {
    DECLARED_PRODUCTS.get() == DeclaredProducts::HalfOperands
}

/// Whether the stepping thread's attention rounds its query and its weights once to half ([`model_logits_drawn`] under
/// [`DeclaredArithmetic::attention_in_half`]).
#[cfg(feature = "drift-control")]
pub(crate) fn declared_attention_in_half() -> bool {
    ATTENTION_IN_HALF.get()
}

/// **What a device's products compute** (ADR-0016 amendment of 2026-12-05, its note of 2026-12-06): one part of its
/// [`DeclaredArithmetic`].
#[cfg(feature = "drift-control")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeclaredProducts {
    /// The exact `f32` product of the dequantised rows.
    Exact,
    /// The integer product: activations in `Q8` blocks of 32 (of 256 for `Q6_K`) with an `f32` scale against the
    /// weights' own codes, the scales applied in `f32`.
    IntegerQ8,
    /// Every product's activations once in half against weights the half holds (`half(q - 8) · d`), sums in `f32`.
    HalfOperands,
}

/// **The arithmetic a device declares for Gemma 4** (ADR-0016 amendment of 2026-12-05, its note of 2026-12-06): what its
/// products compute and whether its attention rounds in half, two independent parts, which the oracle's drift draws
/// repeat.
#[cfg(feature = "drift-control")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeclaredArithmetic {
    /// The products' arithmetic.
    pub products: DeclaredProducts,
    /// The attention's query once in half before `Q·K`, its weights once in half before `P·V`, the softmax's total in
    /// `f32`.
    pub attention_in_half: bool,
}

/// **Each backend's declared arithmetic** (one rule, the drift's draws are the arithmetic the device declares; read from
/// each backend's kernels: AMD's `asm/q4_0_gemm_f16*_gfx1201_v1.s`, the Apple GPU's `kernels_mpp.metal`, NVIDIA's
/// `q4_0_gemm.rs`, `gemma4_head.rs`, and its attention's query and weights in `paged_flash_decode.rs` and
/// `paged_flash_split.rs`). NVIDIA's sm_86 accumulates its attention in half by default; no other GPU does, so it is not
/// declared (rule 4 of the amendment): its default is held by its goldens.
///
/// AMD's row holds its dense engine too (Bielik, `asm/q4_gemm_f16*` and `asm/q6_gemm_f16*`: every activation once in
/// half against the weight `d·sc·q − dmin·m` folded into the half operand, sums in `f32`, which the dense body's draws
/// repeat as every dequantised weight rounded once to half; the prompt attention's query
/// and weights in half on the matrix unit, `attention_flash`; the decode attention reads the half cache into `f32` sums,
/// `attention_decode_fused`'s `v_fma_mix_f32`, so the declared half attention is the larger of its two roads).
#[cfg(feature = "drift-control")]
pub const DECLARED_ARITHMETIC: [(&str, DeclaredArithmetic); 3] = [
    (
        "amd",
        DeclaredArithmetic {
            products: DeclaredProducts::HalfOperands,
            attention_in_half: true,
        },
    ),
    (
        "apple-gpu",
        DeclaredArithmetic {
            products: DeclaredProducts::HalfOperands,
            attention_in_half: true,
        },
    ),
    (
        "nvidia",
        DeclaredArithmetic {
            products: DeclaredProducts::IntegerQ8,
            attention_in_half: true,
        },
    ),
];

/// The declared arithmetic of the backend `name` in [`DECLARED_ARITHMETIC`]; `None` for a backend the table does not
/// list (a device is held to the oracle only once its arithmetic is written there).
#[cfg(feature = "drift-control")]
#[must_use]
pub fn declared_arithmetic_of(name: &str) -> Option<DeclaredArithmetic> {
    DECLARED_ARITHMETIC
        .iter()
        .find(|(backend, _)| *backend == name)
        .map(|(_, arithmetic)| *arithmetic)
}

/// **The phases of the norms' fault**: the last bit of every third value from the first, the second or the third.
#[cfg(feature = "drift-control")]
pub const NORM_FLIP_PHASES: usize = 3;

/// **The patterns of the norms' fault the declared arithmetic is drawn under**: the three phases, then six patterns a
/// hash picks (fixed seeds, so the draws are the same bits on every run).
#[cfg(feature = "drift-control")]
pub const DECLARED_PATTERNS: usize = 9;

/// **The draws of the oracle's drift**: each phase of the norms' fault in the exact arithmetic, then each of
/// [`DECLARED_PATTERNS`] in the device's declared arithmetic (the ADR-0016 amendment of 2026-12-05).
#[cfg(feature = "drift-control")]
pub const DRIFT_DRAWS: usize = NORM_FLIP_PHASES + DECLARED_PATTERNS;

/// **The norms' fault under a pattern**: patterns 0 to 2 flip the last bit of every third value from that one; a later
/// pattern flips each value a hash of the pattern and the value's place picks, one in three on average.
#[cfg(feature = "drift-control")]
pub(crate) fn flip_last_bits(values: &mut [f32], pattern: usize) {
    for (at, value) in values.iter_mut().enumerate() {
        let picked = if pattern < NORM_FLIP_PHASES {
            at % NORM_FLIP_PHASES == pattern
        } else {
            let mut hash =
                ((pattern as u64) << 32) ^ (at as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            hash ^= hash >> 31;
            hash.is_multiple_of(3)
        };
        if picked {
            *value = f32::from_bits(value.to_bits() ^ 1);
        }
    }
}

/// **One draw of the oracle's drift** (below [`DRIFT_DRAWS`]): [`model_logits`] with the norms' fault
/// ([`flip_last_bits`]) at phase `draw` for the first [`NORM_FLIP_PHASES`] draws, in the exact arithmetic; from there
/// on under pattern `draw - NORM_FLIP_PHASES` in the arithmetic the device declares ([`DeclaredArithmetic`]).
///
/// **The bound a device is held to** (ADR-0016 amendment of 2026-12-05, one definition for every device and model): a
/// row within twice its largest distance from [`model_logits`]' over the draws, and its greedy token the oracle's
/// wherever the oracle's top two lie farther apart than twice the largest change of that gap over the draws. One draw is
/// one sample of how a rounding's errors fall, which a row that amplifies its input (Gemma 4 E2B's text prompt at
/// layers 8 to 13) scatters over an order of magnitude; nine declared patterns hold that row's estimate where 57 draws
/// put it, at a median growth of the other rows' drift of 1.10 over six draws.
///
/// # Errors
///
/// As [`model_logits`]; a draw past [`DRIFT_DRAWS`].
#[cfg(feature = "drift-control")]
#[allow(clippy::too_many_arguments)]
pub fn model_logits_drawn(
    metadata: &tenta_execution_artifact::ResidentMetadata,
    constants: &[u8],
    weights: &[u8],
    capacity: usize,
    prompt: &[u32],
    decodes: &[u32],
    draw: usize,
    arithmetic: DeclaredArithmetic,
) -> io::Result<Vec<Vec<f32>>> {
    if draw >= DRIFT_DRAWS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a drift draw past the oracle's draws",
        ));
    }
    let declared = draw >= NORM_FLIP_PHASES;
    NORM_LAST_BIT_FLIPPED.set(Some(if declared {
        draw - NORM_FLIP_PHASES
    } else {
        draw
    }));
    DECLARED_PRODUCTS.set(if declared {
        arithmetic.products
    } else {
        DeclaredProducts::Exact
    });
    ATTENTION_IN_HALF.set(declared && arithmetic.attention_in_half);
    let rows = model_logits(metadata, constants, weights, capacity, prompt, decodes);
    NORM_LAST_BIT_FLIPPED.set(None);
    DECLARED_PRODUCTS.set(DeclaredProducts::Exact);
    ATTENTION_IN_HALF.set(false);
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The quantizer as it was defined before a non-finite block took a NaN scale: every finite block keeps these bits.
    fn finite_definition(values: &[f32], block: usize) -> (Vec<i8>, Vec<f32>) {
        let mut codes = vec![0_i8; values.len()];
        let mut scales = vec![0.0_f32; values.len() / block];
        for (index, (x, codes)) in values
            .chunks_exact(block)
            .zip(codes.chunks_exact_mut(block))
            .enumerate()
        {
            let largest = x.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            if largest > 0.0 {
                let inverse = 127.0 / largest;
                for (code, &value) in codes.iter_mut().zip(x) {
                    *code = (value * inverse).round_ties_even().clamp(-127.0, 127.0) as i8;
                }
                scales[index] = largest / 127.0;
            }
        }
        (codes, scales)
    }

    /// Deterministic values over many magnitudes, a tiny block holding an exact zero, a subnormal block and a zero block.
    fn finite_values(count: usize) -> Vec<f32> {
        let mut state = 0x2545_f491_u32;
        let mut values: Vec<f32> = (0..count)
            .map(|index| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let unit = (state >> 8) as f32 / (1 << 24) as f32 - 0.5;
                unit * 2.0_f32.powi((index / 32 % 24) as i32 - 12)
            })
            .collect();
        for (index, value) in values[32..64].iter_mut().enumerate() {
            *value = (index as f32 - 16.0) * 1.0e-38;
        }
        values[40] = 0.0;
        values[41] = -0.0;
        for (index, value) in values[64..96].iter_mut().enumerate() {
            let sign = if index % 3 == 0 { -1.0 } else { 1.0 };
            *value = sign * f32::from_bits(0x0000_1000 + 0x37 * index as u32);
        }
        values[70] = 0.0;
        values[96..128].fill(0.0);
        values
    }

    #[test]
    fn every_finite_block_keeps_its_bits_and_the_tiny_zero_its_code() {
        for block in [32, 256] {
            let values = finite_values(4 * 512);
            let (codes, scales, _) = q8_blocks(&values, 4, 512, block).expect("quantised");
            let (want_codes, want_scales) = finite_definition(&values, block);
            assert_eq!(codes, want_codes, "block {block}");
            let bits = |s: &[f32]| s.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&scales), bits(&want_scales), "block {block}");
            assert_eq!(codes[40], 0, "the tiny block's zero");
            assert_eq!(codes[70], 0, "the subnormal block's zero");
        }
    }

    fn q4_0_plane(rows: usize, columns: usize) -> Vec<u8> {
        let mut plane = Vec::new();
        for block in 0..rows * columns / 32 {
            plane.extend_from_slice(&0x2c00_u16.to_le_bytes());
            plane.extend((0..16).map(|byte| ((block * 7 + byte * 13) % 256) as u8));
        }
        plane
    }

    fn q6_k_plane(rows: usize, columns: usize) -> Vec<u8> {
        let mut plane = Vec::new();
        for step in 0..rows * columns / 256 {
            plane.extend((0..208).map(|byte| ((step * 11 + byte * 29) % 256) as u8));
            plane.extend_from_slice(&0x1c00_u16.to_le_bytes());
        }
        plane
    }

    fn f16_plane(rows: usize, columns: usize) -> Vec<u8> {
        (0..rows * columns)
            .flat_map(|index| (0x3000_u16 + (index % 997) as u16).to_le_bytes())
            .collect()
    }

    #[test]
    fn a_block_with_a_nan_or_an_infinity_answers_nan_and_leaves_the_other_tokens_alone() {
        let (rows, columns) = (8, 512);
        let finite = finite_values(columns);
        let mut values = finite.clone();
        let mut with_nan = finite.clone();
        with_nan[300] = f32::NAN;
        let mut with_infinity = finite.clone();
        with_infinity[5] = f32::NEG_INFINITY;
        values.extend_from_slice(&with_nan);
        values.extend_from_slice(&with_infinity);
        for block in [32, 256] {
            let (codes, scales, sums) = q8_blocks(&values, 3, columns, block).expect("quantised");
            for (token, at) in [(1, 300), (2, 5)] {
                let first = token * columns + at / block * block;
                assert!(scales[first / block].is_nan(), "block {block}");
                assert!(codes[first..first + block].iter().all(|&c| c == 0));
                assert!(
                    sums[first / 16..(first + block) / 16]
                        .iter()
                        .all(|&s| s == 0)
                );
            }
        }
        type Product = fn(&[u8], usize, usize, &[f32], usize) -> io::Result<Vec<f32>>;
        let products: [(&str, Vec<u8>, Product); 3] = [
            ("Q4_0", q4_0_plane(rows, columns), q4_0_product),
            ("Q6_K", q6_k_plane(rows, columns), q6_k_product),
            ("F16", f16_plane(rows, columns), f16_product),
        ];
        for (name, plane, product) in products {
            let alone = product(&plane, rows, columns, &finite, 1).expect("alone");
            assert!(alone.iter().all(|v| v.is_finite()), "{name}");
            let out = product(&plane, rows, columns, &values, 3).expect("batch");
            let bits = |s: &[f32]| s.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&out[..rows]), bits(&alone), "{name}: the finite token");
            // the integer products' blocks take a NaN scale; the exact product carries the values as IEEE does
            let carried = |v: &f32| {
                if name == "F16" {
                    !v.is_finite()
                } else {
                    v.is_nan()
                }
            };
            assert!(
                out[rows..].iter().all(carried),
                "{name}: {:?}",
                &out[rows..]
            );
            assert!(
                out[rows..2 * rows].iter().all(|v| v.is_nan()),
                "{name}: the NaN token"
            );
        }
    }
}
