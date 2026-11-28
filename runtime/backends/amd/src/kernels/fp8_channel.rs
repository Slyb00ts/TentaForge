// =============================================================================
// File: fp8_channel.rs
// Description: The host side of the FP8 W8A8 product of a release's FP8 matrices as released (resident code 199, fp8-e4m3-channel, TF-P02-139): the programs' geometry, the dispatches of the per-token activation quantizer and of the product at every width, and the definition both are held to.
// Example: let quantize = activation(half, tokens, columns, tiled, codes, scales); let product = product(&plane, ..);
// =============================================================================

//! **The definition** (kernel-forge `fp8_channel`, `evidence/TF-P02-139/qwen38-27b-nvfp4-fp8-as-released-20261113.md`
//! §8): token `t`'s scale `s_t = max(max_c |x[t, c]| / 448, FLOOR)`, its codes
//! `e4m3(min(max(x / s_t, -448), 448))` (each quotient correctly rounded, then nearest even), and
//! `y[t, r] = (acc · scale[r]) · s_t`, `acc` one accumulator over the sixteen-value groups in
//! ascending order, each group one `v_wmma_f32_16x16x16_fp8_fp8` into it. A NaN element makes its
//! token's scale and row NaN; a zero row takes the floor.
//!
//! **The matrix unit's own sum is the hardware's.** Window a49-fp8k measured it on gfx1201: a
//! group's sixteen products and its accumulator are exact where they span few binades (every
//! value of codes from one binade band, of small integers, and a cancellation of `448 · 448`
//! leaving `2^-18`), and over a wide range of magnitudes the unit's sum is not the exact sum
//! rounded once, nor any of the orders fitted to it so far (about 80 % of random sixteen-product
//! sums agree with it). [`matrix_element`] is the exact-once model: it reproduces the unit
//! wherever the sum is exact in every order, which is what the host tests and the card's placement
//! test use; a row's bits otherwise are the instruction sequence's on this architecture, pinned by
//! the card test of every width (bits equal within an architecture, not across, as the owner rule
//! of 2026-11-03 has it).
//!
//! **One definition for every width.** The prompt product (128 rows by 256 tokens) and the narrow
//! products (32 or 64 rows by 16 or 64 tokens, a single step's token stored alone) compute every
//! value the same way, so the choice by width moves no bit: a row's bits are the same alone and in any
//! batch, and a decode token answers what its prompt row would.

use super::program::{Dispatch, Program};

/// Rows one workgroup of the prompt product answers.
pub const PROMPT_ROWS_PER_GROUP: usize = 128;
/// Tokens one workgroup of the prompt product answers.
pub const PROMPT_TOKENS_PER_TILE: usize = 256;
/// Rows a workgroup and tokens a tile of the narrow products.
pub const R32_ROWS_PER_GROUP: usize = 32;
pub const R64_ROWS_PER_GROUP: usize = 64;
pub const T16_TOKENS_PER_TILE: usize = 16;
pub const T64_TOKENS_PER_TILE: usize = 64;
/// The prompt product's group segment: two 64-value slab buffers of 128 rows.
pub const PROMPT_SEGMENT_BYTES: usize = 16_384;
/// The activation quantizer's group segment: a word a thread, a word a lane, the maximum.
pub const ACTIVATION_GROUP_SEGMENT: usize = 1_280;
/// The narrow products' group segments: two slab buffers of the rows' and the tokens' groups.
pub const R32_T16_SEGMENT_BYTES: usize = 6_144;
pub const R64_T16_SEGMENT_BYTES: usize = 10_240;
pub const R64_T64_SEGMENT_BYTES: usize = 16_384;
/// Threads one workgroup of the activation quantizer runs: one workgroup a token.
pub const ACTIVATION_THREADS: usize = 256;
/// The smallest token scale, `1 / (448 · 512)` rounded once to `f32`, as its bits.
pub const FLOOR_BITS: u32 = 0x3692_4925;
const _: () = assert!((1.0f32 / (448.0 * 512.0)).to_bits() == FLOOR_BITS);

/// The products' argument words beyond the shared block (`0x00` output, `0x08` weights, `0x10` the
/// E4M3 tile, `0x18` steps, `0x1c` the output row stride, `0x20`/`0x24` token tiles as a shift and
/// a mask).
pub const TOKEN_SCALES_WORD: usize = 0x38;
pub const ROW_SCALES_WORD: usize = 0x40;
pub const ACCUMULATE_WORD: usize = 0x50;
/// The mirror's rows in the high word of the eight bytes at `0x68` (BF16 values under
/// `qwen::GEMM_MXFP4_MIRROR_BF16`), the mirror's address at `0x70`.
pub const MIRROR_ROWS_WORD: usize = 0x68;
pub const MIRROR_WORD: usize = 0x70;
pub const GROUP_SHIFT_WORD: usize = 0x78;
pub const STORED_TOKENS_WORD: usize = 0x98;

/// Bytes one row of a 256-column step occupies in the record: its codes.
pub const RECORD_STEP_BYTES: usize = 256;
/// The record's row interleave and its shift.
pub const INTERLEAVE: usize = 32;
pub const GROUP_SHIFT: u64 = 5;

/// **The per-token activation quantizer over `tokens` tokens of `columns` halves at `half`**, in
/// the tile layout where `tiled` (a pass's sixteen-token tiles) or the row layout (a single step's
/// row, or a batched step's flat rows), writing the E4M3 tile at `codes` and one `f32` scale a token
/// at `scales`.
#[must_use]
pub fn activation(
    half: u64,
    tokens: usize,
    columns: usize,
    tiled: bool,
    codes: u64,
    scales: u64,
) -> Dispatch {
    Dispatch {
        program: Program::Fp8ChannelActivation,
        barrier: true,
        workgroups: tokens as u32,
        arguments: vec![
            (0, half),
            (8, (tokens * columns / 32) as u64),
            (12, (columns / 32) as u64),
            (16, u64::from(tiled)),
            (20, (columns / 256) as u64),
            (24, codes),
            (32, scales),
            (ACTIVATION_MAXIMA_WORD, 0),
        ],
    }
}

/// **[`activation`] under a tensor group's gathered maxima** (TF-P02-139, owner decision of
/// 2026-11-13: one token scale over the whole row): `maxima` holds `ranks` cards' maxima of their
/// shares of each token's row, `stride` bytes apart, one `f32` a token, and the token's maximum is
/// the largest of them — the whole row's, exactly — so this card's codes of its share are the codes
/// one card writes for those columns.
#[must_use]
pub fn activation_gathered(
    half: u64,
    tokens: usize,
    columns: usize,
    tiled: bool,
    (codes, scales): (u64, u64),
    (maxima, ranks, stride): (u64, u32, u32),
) -> Dispatch {
    let mut dispatch = activation(half, tokens, columns, tiled, codes, scales);
    dispatch
        .arguments
        .retain(|(at, _)| *at != ACTIVATION_MAXIMA_WORD);
    dispatch.arguments.extend([
        (ACTIVATION_MAXIMA_WORD, maxima),
        (
            ACTIVATION_MAXIMA_WORD + 8,
            u64::from(ranks) | (u64::from(stride) << 32),
        ),
    ]);
    dispatch
}

/// **The first half of a tensor group's quantization** (TF-P02-139): each token's maximum over this
/// card's share of its row (`columns` halves at `half`, the layout [`activation`] reads), written as
/// one `f32` a token at `own` and at `peer` (the other card's buffer, zero for none).
#[must_use]
pub fn maximum(
    half: u64,
    tokens: usize,
    columns: usize,
    tiled: bool,
    own: u64,
    peer: u64,
) -> Dispatch {
    let mut dispatch = activation(half, tokens, columns, tiled, own, peer);
    dispatch.program = Program::Fp8ChannelMaximum;
    dispatch
        .arguments
        .retain(|(at, _)| *at != ACTIVATION_MAXIMA_WORD);
    dispatch
}

/// Where [`activation`] reads a tensor group's gathered maxima (zero: the row's own), and eight
/// bytes on the ranks and the bytes between two ranks' maxima (kernel-forge
/// `fp8_channel::ACTIVATION_MAXIMA_ARGUMENT`).
pub const ACTIVATION_MAXIMA_WORD: usize = 0x28;

/// **Where a row-parallel FP8 product of a tensor group names its gathered maxima**, past every word
/// the program reads: the address at `0xa0`, the ranks and the stride at `0xa8`; the rewrite hands
/// them to the product's quantization ([`activation_gathered`]) and clears them.
pub const PRODUCT_MAXIMA_ARGUMENT: usize = 0xa0;
pub const PRODUCT_MAXIMA_SHAPE_ARGUMENT: usize = 0xa8;

/// One FP8 plane as a product reads it: its stored rows (a multiple of 128), its columns (a multiple
/// of 512, so a narrow product's steps are even), and the record's address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fp8Plane {
    pub rows: usize,
    pub columns: usize,
    pub weights: u64,
}

impl Fp8Plane {
    /// Where the record's row scales start: after the stored rows' codes.
    #[must_use]
    pub const fn row_scales(self) -> u64 {
        self.weights + (self.rows * self.columns) as u64
    }
}

/// **Which program answers a product of `tokens` tokens, its rows a workgroup and tokens a tile**: a
/// pass of 256 tokens or more the prompt product; one token or a pass of up to 16 the 32-row by
/// 16-token shape (one token stored alone); 32 the 64-row one over two tiles; 64 to 128 the 64-row
/// by 64-token one. Every shape answers a value the same bits.
#[must_use]
pub const fn program(tokens: usize) -> (Program, usize, usize) {
    if tokens >= PROMPT_TOKENS_PER_TILE {
        (
            Program::Fp8ChannelT256,
            PROMPT_ROWS_PER_GROUP,
            PROMPT_TOKENS_PER_TILE,
        )
    } else if tokens >= T64_TOKENS_PER_TILE {
        (
            Program::Fp8ChannelR64T64,
            R64_ROWS_PER_GROUP,
            T64_TOKENS_PER_TILE,
        )
    } else if tokens == 2 * T16_TOKENS_PER_TILE {
        (
            Program::Fp8ChannelR64T16,
            R64_ROWS_PER_GROUP,
            T16_TOKENS_PER_TILE,
        )
    } else {
        (
            Program::Fp8ChannelR32T16,
            R32_ROWS_PER_GROUP,
            T16_TOKENS_PER_TILE,
        )
    }
}

/// **The product of `plane` over `tokens` tokens of the E4M3 tile `codes` under the token `scales`**
/// into `output` (`f32 [token][row]`, `stride` floats a token), added to what it holds where
/// `accumulate`, mirrored into `mirror` (`mirror_rows` tokens, its BF16 bit included) where nonzero.
/// `None` for a width that is not one token or a power of two of at least 16, a plane whose rows are
/// not a multiple of 128 or whose columns are not a multiple of 512.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(crate) fn product(
    plane: Fp8Plane,
    codes: u64,
    scales: u64,
    output: u64,
    stride: usize,
    tokens: usize,
    accumulate: bool,
    mirror: u64,
    mirror_rows: u64,
) -> Option<Dispatch> {
    if !(tokens == 1 || (tokens >= 16 && tokens.is_power_of_two()))
        || !plane.rows.is_multiple_of(PROMPT_ROWS_PER_GROUP)
        || !plane.columns.is_multiple_of(512)
    {
        return None;
    }
    let (program, rows_a_group, tokens_a_tile) = program(tokens);
    let tiles = tokens.max(tokens_a_tile) / tokens_a_tile;
    Some(Dispatch {
        program,
        barrier: true,
        workgroups: u32::try_from(plane.rows / rows_a_group * tiles).ok()?,
        arguments: vec![
            (0, output),
            (8, plane.weights),
            (16, codes),
            (24, (plane.columns / 256) as u64),
            (28, stride as u64),
            (32, u64::from(tiles.trailing_zeros())),
            (36, (tiles - 1) as u64),
            (TOKEN_SCALES_WORD, scales),
            (ROW_SCALES_WORD, plane.row_scales()),
            (ACCUMULATE_WORD, u64::from(accumulate)),
            (MIRROR_ROWS_WORD, mirror_rows << 32),
            (MIRROR_WORD, mirror),
            (GROUP_SHIFT_WORD, GROUP_SHIFT),
            (STORED_TOKENS_WORD, u64::from(tokens == 1)),
        ],
    })
}

/// Whether `program` is one of the FP8 products.
#[must_use]
pub const fn is_product(program: Program) -> bool {
    matches!(
        program,
        Program::Fp8ChannelT256
            | Program::Fp8ChannelR32T16
            | Program::Fp8ChannelR64T16
            | Program::Fp8ChannelR64T64
    )
}

fn word(dispatch: &Dispatch, offset: usize) -> u64 {
    dispatch
        .arguments
        .iter()
        .rev()
        .find(|(at, _)| *at == offset)
        .map_or(0, |(_, value)| *value)
}

fn set(dispatch: &mut Dispatch, offset: usize, value: u64) {
    dispatch.arguments.retain(|(at, _)| *at != offset);
    dispatch.arguments.push((offset, value));
}

/// **The tokens an FP8 product answers**, read from its program and its token tiles: a narrow
/// product that stores one token answers one.
#[must_use]
pub fn product_tokens(dispatch: &Dispatch) -> usize {
    let tiles = word(dispatch, 36) as usize + 1;
    match dispatch.program {
        Program::Fp8ChannelT256 => PROMPT_TOKENS_PER_TILE * tiles,
        Program::Fp8ChannelR64T64 => T64_TOKENS_PER_TILE * tiles,
        _ if word(dispatch, STORED_TOKENS_WORD) == 1 => 1,
        _ => T16_TOKENS_PER_TILE * tiles,
    }
}

/// **A device region a pass may hold an FP8 product's E4M3 tile and token scales in** while the
/// product runs: a working buffer the pass leaves dead around it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CodeRegion {
    pub address: u64,
    pub bytes: u64,
}

impl CodeRegion {
    const fn holds(self, address: u64) -> bool {
        address >= self.address && address < self.address + self.bytes
    }
}

/// The E4M3 tile of `tokens` tokens of `columns` values and their scales after it, in bytes: the
/// tile (whole sixteen-token tiles) rounded to 256, then one `f32` a held token.
#[must_use]
pub const fn scratch_bytes(tokens: usize, columns: usize) -> u64 {
    let held = if tokens > 16 { tokens } else { 16 };
    ((held * columns).next_multiple_of(256) + 4 * held) as u64
}

/// **Quantizes each FP8 product's activation before it** (TF-P02-139): every FP8 product a plan
/// builder planned over a half-precision activation (named at
/// [`super::product::FP8_HALF_ACTIVATION_ARGUMENT`]) is given the E4M3 tile and token scales
/// [`activation`] writes from it, into the first `scratch` region that holds neither the activation
/// nor the product's output and is large enough; a run of FP8 products over the same activation,
/// width and tokens, one after another, shares one quantization. The quantization waits for every
/// dispatch before it (its halves, and whatever last used the region), the first product waits for
/// the quantization, and the first dispatch after the run waits for the run, so nothing else touches
/// the region while its codes are read. A row's codes are a function of its own halves, so the
/// sharing moves no bit.
///
/// # Errors
///
/// `InvalidInput` for an FP8 product no region can hold: a plan builder that named its activation
/// or its output in every region, or a pass wider than the regions were cut for.
pub(crate) fn rewrite(plan: &mut Vec<Dispatch>, scratch: &[CodeRegion]) -> std::io::Result<()> {
    use super::product::FP8_HALF_ACTIVATION_ARGUMENT;
    if !plan.iter().any(|dispatch| {
        is_product(dispatch.program) && word(dispatch, FP8_HALF_ACTIVATION_ARGUMENT) != 0
    }) {
        return Ok(());
    }
    let old = std::mem::take(plan);
    plan.reserve(old.len() + old.len() / 4);
    // the run's activation, tokens and columns, and where its codes and scales are
    let mut run: Option<(u64, usize, usize, CodeRegion)> = None;
    for mut dispatch in old {
        let half = word(&dispatch, FP8_HALF_ACTIVATION_ARGUMENT);
        if !is_product(dispatch.program) || half == 0 {
            if run.take().is_some() {
                dispatch.barrier = true;
            }
            plan.push(dispatch);
            continue;
        }
        let tokens = product_tokens(&dispatch);
        let columns = word(&dispatch, 24) as usize * 256;
        let output = word(&dispatch, 0);
        let maxima = word(&dispatch, PRODUCT_MAXIMA_ARGUMENT);
        let maxima_shape = word(&dispatch, PRODUCT_MAXIMA_SHAPE_ARGUMENT);
        let shared = run
            .filter(|(held, held_tokens, held_columns, region)| {
                *held == half
                    && *held_tokens == tokens
                    && *held_columns == columns
                    && !region.holds(output)
            })
            .filter(|_| maxima == 0);
        let region = match shared {
            Some((_, _, _, region)) => region,
            None => {
                let need = scratch_bytes(tokens, columns);
                let region = *scratch
                    .iter()
                    .find(|region| !region.holds(half) && !region.holds(output) && region.bytes >= need)
                    .ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            format!(
                                "an FP8 product of {tokens} tokens over {columns} values has no region for its \
                                 {need}-byte E4M3 tile: every region holds its activation or its output, or is too small"
                            ),
                        )
                    })?;
                let codes_bytes = (tokens.max(16) * columns).next_multiple_of(256) as u64;
                plan.push(if maxima == 0 {
                    activation(
                        half,
                        tokens,
                        columns,
                        tokens > 1,
                        region.address,
                        region.address + codes_bytes,
                    )
                } else {
                    activation_gathered(
                        half,
                        tokens,
                        columns,
                        tokens > 1,
                        (region.address, region.address + codes_bytes),
                        (maxima, maxima_shape as u32, (maxima_shape >> 32) as u32),
                    )
                });
                dispatch.barrier = true;
                run = Some((half, tokens, columns, region));
                region
            }
        };
        let codes_bytes = (tokens.max(16) * columns).next_multiple_of(256) as u64;
        set(&mut dispatch, 16, region.address);
        set(
            &mut dispatch,
            TOKEN_SCALES_WORD,
            region.address + codes_bytes,
        );
        dispatch.arguments.retain(|(at, _)| {
            *at != FP8_HALF_ACTIVATION_ARGUMENT
                && *at != PRODUCT_MAXIMA_ARGUMENT
                && *at != PRODUCT_MAXIMA_SHAPE_ARGUMENT
        });
        plan.push(dispatch);
    }
    Ok(())
}

/// **Whether a plan still holds an FP8 product that was never given its E4M3 tile**: one that names
/// its half-precision activation, which the program does not read, so it would multiply whatever the
/// tile word points at. The runner refuses such a plan.
#[must_use]
pub fn unquantized(plan: &[Dispatch]) -> bool {
    plan.iter().any(|dispatch| {
        is_product(dispatch.program)
            && word(dispatch, super::product::FP8_HALF_ACTIVATION_ARGUMENT) != 0
    })
}

/// **An OCP E4M3 code as a number**, `None` for the NaN codes (`S.1111.111`).
#[must_use]
pub fn e4m3_value(code: u8) -> Option<f64> {
    let (exponent, mantissa) = (i32::from((code >> 3) & 0x0f), f64::from(code & 7));
    if exponent == 0x0f && code & 7 == 7 {
        return None;
    }
    let magnitude = if exponent == 0 {
        mantissa * 2f64.powi(-9)
    } else {
        (8.0 + mantissa) * 2f64.powi(exponent - 10)
    };
    Some(if code & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    })
}

/// **An `f32` as an E4M3 code, nearest even** (the conversion `v_cvt_pk_fp8_f32` makes of a value
/// the programs clamped to ±448), a NaN the NaN code with its sign.
#[must_use]
pub fn e4m3_code(value: f32) -> u8 {
    let sign = ((value.to_bits() >> 31) as u8) << 7;
    if value.is_nan() || value.abs() >= 464.0 {
        return sign | 0x7f;
    }
    let magnitude = f64::from(value.abs());
    let mut best = 0_u8;
    for code in 1..=0x7e_u8 {
        let here = (e4m3_value(code).unwrap_or(f64::NAN) - magnitude).abs();
        let held = (e4m3_value(best).unwrap_or(f64::NAN) - magnitude).abs();
        if here < held || (here == held && code % 2 == 0) {
            best = code;
        }
    }
    sign | best
}

/// IEEE 754-2019 `maximum`/`minimum` (`v_maximum_f32`/`v_minimum_f32`): a NaN operand answers NaN,
/// `-0` below `+0`.
fn extreme(a: f32, b: f32, maximum: bool) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::NAN;
    }
    let below = a < b || (a == b && a.is_sign_negative() && b.is_sign_positive());
    if below == maximum { b } else { a }
}

/// **Token `row`'s scale and codes by the definition** (`row` the token's values as the halves hold
/// them, widened exactly).
#[must_use]
pub fn quantize_token(row: &[f32]) -> (f32, Vec<u8>) {
    let maximum = row
        .iter()
        .fold(0.0_f32, |held, value| extreme(value.abs(), held, true));
    let scale = extreme(maximum / 448.0, f32::from_bits(FLOOR_BITS), true);
    let codes = row
        .iter()
        .map(|value| e4m3_code(extreme(extreme(value / scale, -448.0, true), 448.0, false)))
        .collect();
    (scale, codes)
}

/// **One element of `v_wmma_f32_16x16x16_fp8_fp8` by the definition**: `C` plus the sixteen products
/// of the two rows of codes, the exact sum rounded once to `f32` nearest even (the sixteen products
/// sum exactly in `f64`, the sum with `C` is rounded to odd in `f64` and then to nearest even). A NaN
/// code or a NaN `C` answers NaN; an infinite `C` answers itself. kernel-forge's wave interpreter
/// models the instruction by the same function (`wave::fp8_wmma_element`).
#[must_use]
pub fn matrix_element(left: &[u8], right: &[u8], c: f32) -> f32 {
    let mut sum = 0.0_f64;
    for (l, r) in left.iter().zip(right) {
        match (e4m3_value(*l), e4m3_value(*r)) {
            (Some(x), Some(y)) => sum += x * y,
            _ => return f32::NAN,
        }
    }
    let c = f64::from(c);
    if c.is_nan() {
        return f32::NAN;
    }
    if c.is_infinite() {
        return c as f32;
    }
    let total = c + sum;
    let error = (c - (total - (total - c))) + (sum - (total - c));
    let mut odd = total;
    if error != 0.0 && odd.to_bits() & 1 == 0 {
        let toward = if (error > 0.0) == (total > 0.0) {
            1
        } else {
            -1_i64
        };
        odd = f64::from_bits((total.to_bits() as i64 + toward) as u64);
    }
    odd as f32
}

/// **One output by the definition**: one accumulator from `+0` over the sixteen-value groups in
/// ascending order, then `(acc · row) · token`.
#[must_use]
pub fn product_value(weights: &[u8], activations: &[u8], row: f32, token: f32) -> f32 {
    let mut acc = 0.0_f32;
    for (left, right) in weights
        .as_chunks::<16>()
        .0
        .iter()
        .zip(activations.as_chunks::<16>().0)
    {
        acc = matrix_element(left, right, acc);
    }
    (acc * row) * token
}

/// **The code-199 record of a plane of codes and row scales** (rows a multiple of 128): rows in
/// groups of 32, step-major, 256 codes a row and step, then one `f32` scale a stored row — what the
/// producer lays out (`tenta_execution_artifact::FP8_CHANNEL_STEP_BYTES`).
#[must_use]
pub fn record(codes: &[Vec<u8>], scales: &[f32]) -> Vec<u8> {
    let (rows, columns) = (codes.len(), codes.first().map_or(0, Vec::len));
    let steps = columns / RECORD_STEP_BYTES;
    let mut bytes = vec![0_u8; rows * columns + 4 * rows];
    for (r, row) in codes.iter().enumerate() {
        for (c, code) in row.iter().enumerate() {
            bytes[(r / INTERLEAVE) * steps * INTERLEAVE * RECORD_STEP_BYTES
                + (c / RECORD_STEP_BYTES) * INTERLEAVE * RECORD_STEP_BYTES
                + (r % INTERLEAVE) * RECORD_STEP_BYTES
                + c % RECORD_STEP_BYTES] = *code;
        }
    }
    for (r, scale) in scales.iter().enumerate() {
        let at = rows * columns + 4 * r;
        bytes[at..at + 4].copy_from_slice(&scale.to_le_bytes());
    }
    bytes
}

/// **The byte of the E4M3 tile that holds code `column` of token `token`**: 256 bytes a sixteen-token
/// by sixteen-value tile, lane `l` byte `b` the code of token `l % 16` at value `8 (l / 16) + b`.
#[must_use]
pub const fn tile_at(token: usize, column: usize, columns: usize) -> usize {
    ((token / 16) * (columns / 16) + column / 16) * 256
        + ((token % 16) + 16 * ((column % 16) / 8)) * 8
        + column % 8
}

#[cfg(test)]
mod tests {
    use super::{Dispatch, Program, e4m3_code, e4m3_value, matrix_element, program, record};

    /// **Every finite code round-trips through the conversion**, and the conversion rounds a
    /// midpoint to the even code.
    #[test]
    fn every_finite_code_round_trips() {
        for code in 0..=255_u8 {
            match e4m3_value(code) {
                Some(value) if code != 0x80 => assert_eq!(e4m3_code(value as f32), code),
                Some(_) => assert_eq!(e4m3_code(-0.0), 0x80),
                None => assert_eq!(code & 0x7f, 0x7f),
            }
        }
        // between 1.0 (0x38) and 1.125 (0x39): the even one
        assert_eq!(e4m3_code(1.0625), 0x38);
        assert_eq!(e4m3_code(448.0), 0x7e);
    }

    /// **The matrix element is the exact sum rounded once**: a cancellation keeps the remainder the
    /// largest product would have swallowed, and the sum with `C` rounds once.
    #[test]
    fn the_matrix_element_is_the_exact_sum_rounded_once() {
        let mut left = [0_u8; 16];
        let mut right = [0_u8; 16];
        left[0] = 0x7e;
        right[0] = 0x7e;
        left[1] = 0xfe;
        right[1] = 0x7e;
        left[2] = 0x01;
        right[2] = 0x01;
        assert_eq!(matrix_element(&left, &right, 0.0), 2f32.powi(-18));
        assert_eq!(
            matrix_element(&left, &right, 2f32.powi(24)),
            2f32.powi(24),
            "2^24 + 2^-18 rounds to 2^24"
        );
    }

    /// **The rewrite quantizes before a run of products over one activation and shares it**: q, k
    /// and v over one half-precision row are one quantization, into the region that holds neither
    /// the activation nor an output; the next product over another activation takes a second, the
    /// dispatch after a run waits for it, and a product no region can hold is refused.
    #[test]
    fn the_rewrite_quantizes_once_a_run_into_a_free_region() {
        use super::super::product::FP8_HALF_ACTIVATION_ARGUMENT;
        use super::{CodeRegion, Fp8Plane, product, rewrite, unquantized};
        let plane = Fp8Plane {
            rows: 256,
            columns: 5_120,
            weights: 0x1000_0000,
        };
        let planned = |half: u64, output: u64, tokens: usize| {
            let mut dispatch =
                product(plane, 0, 0, output, plane.rows, tokens, false, 0, 0).expect("a width");
            dispatch.barrier = false;
            dispatch
                .arguments
                .push((FP8_HALF_ACTIVATION_ARGUMENT, half));
            dispatch
        };
        let other = Dispatch {
            program: Program::CopyFlat,
            barrier: false,
            workgroups: 1,
            arguments: vec![],
        };
        let (half_hidden, half_feed, feed_a) = (0x2000_0000_u64, 0x3000_0000_u64, 0x4000_0000_u64);
        let scratch = [
            CodeRegion {
                address: half_feed,
                bytes: 1 << 24,
            },
            CodeRegion {
                address: feed_a,
                bytes: 1 << 26,
            },
        ];
        let mut plan = vec![
            planned(half_hidden, 0x5000_0000, 64),
            planned(half_hidden, 0x5100_0000, 64),
            planned(half_hidden, 0x5200_0000, 64),
            other.clone(),
            planned(half_feed, 0x5300_0000, 64),
            other,
        ];
        assert!(unquantized(&plan));
        rewrite(&mut plan, &scratch).expect("rewritten");
        assert!(!unquantized(&plan));
        let programs: Vec<Program> = plan.iter().map(|dispatch| dispatch.program).collect();
        assert_eq!(
            programs,
            [
                Program::Fp8ChannelActivation,
                Program::Fp8ChannelR64T64,
                Program::Fp8ChannelR64T64,
                Program::Fp8ChannelR64T64,
                Program::CopyFlat,
                Program::Fp8ChannelActivation,
                Program::Fp8ChannelR64T64,
                Program::CopyFlat,
            ]
        );
        assert_eq!(
            super::word(&plan[0], 24),
            half_feed,
            "the half's codes in half_feed"
        );
        assert_eq!(
            super::word(&plan[5], 24),
            feed_a,
            "half_feed's codes in feed_a"
        );
        assert!(plan[1].barrier && !plan[2].barrier && plan[4].barrier && plan[7].barrier);
        assert_eq!(super::word(&plan[3], 16), half_feed);
        let mut refused = vec![planned(half_feed, feed_a + 64, 64)];
        assert!(rewrite(&mut refused, &scratch).is_err());
    }

    /// **A row-parallel product's gathered maxima reach its quantization and are cleared**
    /// (TF-P02-139): the product that names them is quantized alone (no run shares its quantization),
    /// by the gathered form, which reads the ranks' maxima at the named address and stride.
    #[test]
    fn a_named_maxima_product_is_quantized_under_the_gathered_maxima() {
        use super::super::product::FP8_HALF_ACTIVATION_ARGUMENT;
        use super::{
            ACTIVATION_MAXIMA_WORD, CodeRegion, Fp8Plane, PRODUCT_MAXIMA_ARGUMENT,
            PRODUCT_MAXIMA_SHAPE_ARGUMENT, product, rewrite,
        };
        let plane = Fp8Plane {
            rows: 256,
            columns: 8_704,
            weights: 0x1000_0000,
        };
        let half = 0x2000_0000_u64;
        let mut dispatch =
            product(plane, 0, 0, 0x5000_0000, plane.rows, 16, true, 0, 0).expect("a width");
        dispatch.arguments.extend([
            (FP8_HALF_ACTIVATION_ARGUMENT, half),
            (PRODUCT_MAXIMA_ARGUMENT, 0x6000_0000),
            (PRODUCT_MAXIMA_SHAPE_ARGUMENT, 2 | (1024 << 32)),
        ]);
        let mut plan = vec![dispatch.clone(), dispatch];
        let scratch = [CodeRegion {
            address: 0x3000_0000,
            bytes: 1 << 24,
        }];
        rewrite(&mut plan, &scratch).expect("rewritten");
        let programs: Vec<Program> = plan.iter().map(|dispatch| dispatch.program).collect();
        assert_eq!(
            programs,
            [
                Program::Fp8ChannelActivation,
                Program::Fp8ChannelR32T16,
                Program::Fp8ChannelActivation,
                Program::Fp8ChannelR32T16,
            ]
        );
        assert_eq!(super::word(&plan[0], ACTIVATION_MAXIMA_WORD), 0x6000_0000);
        assert_eq!(
            super::word(&plan[0], ACTIVATION_MAXIMA_WORD + 8),
            2 | (1024 << 32)
        );
        assert_eq!(super::word(&plan[1], PRODUCT_MAXIMA_ARGUMENT), 0);
    }

    /// The width chooses the program the module names, and the record puts a row's codes where the
    /// products read them.
    #[test]
    fn the_width_chooses_the_shape_and_the_record_is_the_producers() {
        assert_eq!(program(1).0, Program::Fp8ChannelR32T16);
        assert_eq!(program(16).0, Program::Fp8ChannelR32T16);
        assert_eq!(program(32).0, Program::Fp8ChannelR64T16);
        assert_eq!(program(64).0, Program::Fp8ChannelR64T64);
        assert_eq!(program(128).0, Program::Fp8ChannelR64T64);
        assert_eq!(program(256).0, Program::Fp8ChannelT256);
        let codes: Vec<Vec<u8>> = (0..128)
            .map(|r| (0..512).map(|c| (r * 7 + c) as u8).collect())
            .collect();
        let bytes = record(&codes, &vec![1.0; 128]);
        // row 33, column 300: group 1, step 1, row 1 of its group
        assert_eq!(bytes[2 * 8192 + 8192 + 256 + 44], codes[33][300]);
        assert_eq!(bytes.len(), 128 * 512 + 4 * 128);
    }
}
