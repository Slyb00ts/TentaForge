// =============================================================================
// File: definition.rs
// Description: The W4A8 definition (ADR-0050 amendment of 2026-11-12, version 1) as plain scalar Rust on canonical inputs: the weight and its scale, Q8B32, the block integer and partial, the pieces and the balanced tree, the SiLU, and one expert. The statement every kernel of the crate is tested against.
// Example: let (q, d) = definition::q8b32_vec(&x)?; let o = definition::product_row(&codes, &e8m0, &q, &d)?;
// =============================================================================

//! **Canonical inputs.** A weight row is its `K` E2M1 codes, one a byte (low four bits: bit 3 the
//! sign, bits 0–2 the magnitude index), and its `K/32` E8M0 bytes; an activation is its `K` int8
//! codes and `K/32` binary32 scales. Every function follows the numbered step of the amendment it
//! names; nothing here is tuned. Every float operation is one IEEE binary32 operation rounded to
//! nearest even (Rust never fuses `a * b + c`), and `mul_add` is the one fused operation the text
//! writes.

use crate::{BLOCK_LEN, CANONICAL_NAN, W4a8Error, blocks_of};

/// `2 · M(m)` for the magnitude index `m` (§3: `M = [0, 0.5, 1, 1.5, 2, 3, 4, 6]`).
pub const TWICE_E2M1: [i32; 8] = [0, 1, 2, 3, 4, 6, 8, 12];

/// `-log2 e` rounded to binary32 (§6).
pub const SILU_L2E: f32 = f32::from_bits(0xbfb8_aa3b);

/// `c1 .. c5` of the `2^f` polynomial (§6): `SAMPLED_WEIGHT_POLYNOMIAL` of ABI 45, as bits.
pub const SILU_POLYNOMIAL: [u32; 5] = [
    0x3f31_725d,
    0x3e75_edb4,
    0x3d64_8e33,
    0x3c13_bcbc,
    0x3af4_ba64,
];

/// `2^-100`, the zero-block threshold of §4.3.
pub const ZERO_BLOCK_BELOW: f32 = f32::from_bits(0x0d80_0000);

/// `2^-128`, the scale of E8M0 byte 0 (a subnormal binary32).
pub const SCALE_OF_ZERO_BYTE: f32 = f32::from_bits(0x0020_0000);

/// `x`, with every NaN replaced by the canonical quiet NaN (§2).
#[inline(always)]
#[must_use]
pub fn canonical(x: f32) -> f32 {
    if x.is_nan() {
        f32::from_bits(CANONICAL_NAN)
    } else {
        x
    }
}

/// §3: the integer weight of a code, `(-1)^sign · 2 · M(m)`; a zero magnitude's sign is ignored.
#[inline(always)]
#[must_use]
pub fn weight(code: u8) -> i32 {
    let magnitude = match code & 7 {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 6,
        6 => 8,
        _ => 12,
    };
    if code & 8 != 0 { -magnitude } else { magnitude }
}

/// §3: `s = 2^(e − 128)`, an exact binary32 power of two (`e = 0` gives `2^-128` and `e = 1`
/// gives `2^-127`, both subnormal). `None` for `e = 255`.
#[inline(always)]
#[must_use]
pub fn weight_scale(e: u8) -> Option<f32> {
    match e {
        255 => None,
        0 => Some(SCALE_OF_ZERO_BYTE),
        1 => Some(f32::from_bits(0x0040_0000)),
        // 2^(e - 128) = 2^((e - 1) - 127): a normal number whose biased exponent is e - 1.
        _ => Some(f32::from_bits(u32::from(e - 1) << 23)),
    }
}

/// §4 for one block: the codes into `q`, the scale returned.
#[must_use]
pub fn q8b32_block(v: &[f32; BLOCK_LEN], q: &mut [i8; BLOCK_LEN]) -> f32 {
    // 1. m = max |v|, a NaN propagating.
    let mut m = 0.0_f32;
    let mut nan = false;
    for x in v {
        let magnitude = x.abs();
        if magnitude.is_nan() {
            nan = true;
        } else if magnitude > m {
            m = magnitude;
        }
    }
    // 2. NaN or infinite block.
    if nan || m == f32::INFINITY {
        *q = [0; BLOCK_LEN];
        return f32::from_bits(CANONICAL_NAN);
    }
    // 3. Zero block.
    if m < ZERO_BLOCK_BELOW {
        *q = [0; BLOCK_LEN];
        return 0.0;
    }
    // 4. Otherwise.
    let d = m / 127.0;
    let rcp = 127.0 / m;
    for (code, x) in q.iter_mut().zip(v) {
        let t = x * rcp;
        let rounded = t.round_ties_even().clamp(-127.0, 127.0);
        // `rounded` is an integer in -127..=127.
        *code = rounded as i8;
    }
    d
}

/// §4 over a whole vector into caller buffers: `q.len() == v.len()`, `d.len() == v.len() / 32`.
///
/// # Errors
///
/// A width that is not a nonzero multiple of 32, or buffers of the wrong length.
pub fn q8b32(v: &[f32], q: &mut [i8], d: &mut [f32]) -> Result<(), W4a8Error> {
    let blocks = blocks_of(v.len())?;
    if q.len() != v.len() {
        return Err(W4a8Error::Length {
            what: "the codes",
            got: q.len(),
            needed: v.len(),
        });
    }
    if d.len() != blocks {
        return Err(W4a8Error::Length {
            what: "the scales",
            got: d.len(),
            needed: blocks,
        });
    }
    let (values, _) = v.as_chunks::<BLOCK_LEN>();
    let (codes, _) = q.as_chunks_mut::<BLOCK_LEN>();
    for ((block, codes), scale) in values.iter().zip(codes).zip(d.iter_mut()) {
        *scale = q8b32_block(block, codes);
    }
    Ok(())
}

/// [`q8b32`] into new vectors.
///
/// # Errors
///
/// A width that is not a nonzero multiple of 32.
pub fn q8b32_vec(v: &[f32]) -> Result<(Vec<i8>, Vec<f32>), W4a8Error> {
    let mut q = vec![0_i8; v.len()];
    let mut d = vec![0.0_f32; v.len() / BLOCK_LEN];
    q8b32(v, &mut q, &mut d)?;
    Ok((q, d))
}

/// §5.1: the block integer `I = Σ w·q`, exact.
#[inline(always)]
#[must_use]
pub fn block_integer(codes: &[u8; BLOCK_LEN], q: &[i8; BLOCK_LEN]) -> i32 {
    codes
        .iter()
        .zip(q)
        .map(|(c, x)| weight(*c) * i32::from(*x))
        .sum()
}

/// §5.2–§5.3: the block partial `p = f32(f32(I) · f32(d · s))`.
#[inline(always)]
#[must_use]
pub fn block_partial(integer: i32, d: f32, s: f32) -> f32 {
    let c = d * s;
    // |I| < 2^24, so the conversion is exact.
    (integer as f32) * c
}

/// The pieces a contraction of `blocks` blocks is summed in (§5.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pieces {
    /// How many: 8, or 4, 2 or 1 when fewer than eight blocks would leave a piece empty.
    pub count: usize,
    /// The bounds: piece `k` is the blocks `bounds[k] .. bounds[k + 1]`; unused bounds are `blocks`.
    pub bounds: [usize; 9],
}

impl Pieces {
    /// The canonical pieces of `blocks` blocks: `floor(k·B/P)` at the deepest depth (at most
    /// three) whose pieces are all non-empty, as ADR-0049's `canonical_pieces` cuts.
    #[must_use]
    pub fn of(blocks: usize) -> Pieces {
        let count = match blocks {
            0 | 1 => 1,
            2 | 3 => 2,
            4..=7 => 4,
            _ => 8,
        };
        let mut bounds = [blocks; 9];
        for (k, bound) in bounds.iter_mut().enumerate().take(count + 1) {
            *bound = k * blocks / count;
        }
        Pieces { count, bounds }
    }

    /// The pieces' block ranges, in order.
    pub fn ranges(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        self.bounds.windows(2).take(self.count).map(|w| match w {
            [start, end] => *start..*end,
            _ => 0..0,
        })
    }
}

/// §5.5: the balanced tree over `count` piece sums (8, 4, 2 or 1), each addition rounded:
/// `((S0 + S1) + (S2 + S3)) + ((S4 + S5) + (S6 + S7))` for eight. NaN canonical.
#[inline(always)]
#[must_use]
pub fn tree(sums: &[f32; 8], count: usize) -> f32 {
    let [s0, s1, s2, s3, s4, s5, s6, s7] = *sums;
    let out = match count {
        8 => ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)),
        4 => (s0 + s1) + (s2 + s3),
        2 => s0 + s1,
        _ => s0,
    };
    canonical(out)
}

/// §5: `P(W, q, d)` for one weight row in canonical form.
///
/// # Errors
///
/// Lengths that disagree, a width that is not a multiple of 32, or a scale byte 255.
pub fn product_row(codes: &[u8], e8m0: &[u8], q: &[i8], d: &[f32]) -> Result<f32, W4a8Error> {
    let blocks = blocks_of(codes.len())?;
    if e8m0.len() != blocks || q.len() != codes.len() || d.len() != blocks {
        return Err(W4a8Error::Shape {
            what: "a weight row and its activation differ in width",
        });
    }
    let (code_blocks, _) = codes.as_chunks::<BLOCK_LEN>();
    let (q_blocks, _) = q.as_chunks::<BLOCK_LEN>();
    let pieces = Pieces::of(blocks);
    let mut sums = [0.0_f32; 8];
    for (sum, range) in sums.iter_mut().zip(pieces.ranges()) {
        // S[k]: the piece's partials in ascending block order from +0.0.
        let mut acc = 0.0_f32;
        for b in range {
            let (Some(c), Some(x), Some(e), Some(scale)) =
                (code_blocks.get(b), q_blocks.get(b), e8m0.get(b), d.get(b))
            else {
                return Err(W4a8Error::Shape {
                    what: "a block past the row",
                });
            };
            let s = weight_scale(*e).ok_or(W4a8Error::NanScale { row: 0, block: b })?;
            acc += block_partial(block_integer(c, x), *scale, s);
        }
        *sum = acc;
    }
    Ok(tree(&sums, pieces.count))
}

/// §5 over a matrix: `codes` row-major `rows × K`, `e8m0` row-major `rows × K/32`; one output a row.
///
/// # Errors
///
/// As [`product_row`]; a refused scale names its row.
pub fn product(
    codes: &[u8],
    e8m0: &[u8],
    rows: usize,
    q: &[i8],
    d: &[f32],
) -> Result<Vec<f32>, W4a8Error> {
    let columns = q.len();
    let blocks = blocks_of(columns)?;
    if codes.len() != rows * columns || e8m0.len() != rows * blocks {
        return Err(W4a8Error::Shape {
            what: "a matrix's codes or scales do not cover its rows",
        });
    }
    codes
        .chunks_exact(columns)
        .zip(e8m0.chunks_exact(blocks))
        .enumerate()
        .map(|(row, (c, e))| {
            product_row(c, e, q, d).map_err(|err| match err {
                W4a8Error::NanScale { block, .. } => W4a8Error::NanScale { row, block },
                other => other,
            })
        })
        .collect()
}

/// §6: `silu(g)`.
#[must_use]
pub fn silu(g: f32) -> f32 {
    if g.is_nan() {
        return f32::from_bits(CANONICAL_NAN);
    }
    let t = g * SILU_L2E;
    let e = if t >= 128.0 {
        f32::INFINITY
    } else if t < -32.0 {
        0.0
    } else {
        let n = t.floor();
        let f = t - n;
        let [c1, c2, c3, c4, c5] = SILU_POLYNOMIAL.map(f32::from_bits);
        let q = c5
            .mul_add(f, c4)
            .mul_add(f, c3)
            .mul_add(f, c2)
            .mul_add(f, c1)
            .mul_add(f, 1.0);
        // -32 <= n <= 127: 2^n is the normal binary32 of biased exponent n + 127.
        let power = f32::from_bits(((n as i32 + 127) as u32) << 23);
        q * power
    };
    let denominator = 1.0 + e;
    canonical(g / denominator)
}

/// §7.2: `a = f32(silu(g) · u)`, NaN canonical.
#[inline(always)]
#[must_use]
pub fn gated(g: f32, u: f32) -> f32 {
    canonical(silu(g) * u)
}

/// §7: one expert on canonical planes: `gate_up` the `2I × H` codes and scales (the `I` gate rows
/// first), `down` the `H × I` ones, `(q_x, d_x)` one row's quantized input. The `H` outputs.
///
/// # Errors
///
/// As [`product`].
pub fn expert(
    gate_up: (&[u8], &[u8]),
    down: (&[u8], &[u8]),
    intermediate: usize,
    q_x: &[i8],
    d_x: &[f32],
) -> Result<Vec<f32>, W4a8Error> {
    let hidden = q_x.len();
    let gu = product(gate_up.0, gate_up.1, 2 * intermediate, q_x, d_x)?;
    let (g, u) = gu.split_at(intermediate.min(gu.len()));
    let a: Vec<f32> = g.iter().zip(u).map(|(g, u)| gated(*g, *u)).collect();
    let (q_a, d_a) = q8b32_vec(&a)?;
    product(down.0, down.1, hidden, &q_a, &d_a)
}
