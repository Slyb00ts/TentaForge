// =============================================================================
// File: encoder_kquant.rs
// Description: The K-quant matrices (Q4_K, Q5_K, Q6_K) of a whole-input encoder, unpacked on the host into the MLX affine
//              form the encoder's half-precision product already reads: unsigned 8-bit codes under an `f32` scale and an
//              `f32` bias a 32-element block (`w = scale * code + bias`), so no new device kernel is needed. A Q6_K block
//              (16-element sub-blocks, each with its own scale) becomes two such matrices whose outputs add.
// Example: let first = unpack_q6k_half(&raw, n, k, false);
// =============================================================================

//! **Q4_K / Q5_K.** A ggml super-block of 256 elements holds eight sub-blocks of 32, each `d * sc * q - dmin * m` with `q` the 4- or
//! 5-bit code: that is the affine form with `scale = d * sc` and `bias = -(dmin * m)` (both rounded to `f32` as the CPU
//! reference rounds them), the codes unchanged. The unpacking order is ggml's (`decode_q4_q5` of the CPU encoder).
//!
//! **Q6_K.** A sub-block is 16 elements under a signed scale, and the product's block is 32: sub-blocks `2g` and `2g + 1` share a block.
//! Two matrices cover it, each keeping one half real and the other half neutral: the first holds the codes of the even
//! sub-block with `scale = d * sc` and `bias = -32 * scale`, and the code 32 (value `32 * scale - 32 * scale`, exactly zero) in the odd half; the
//! second the reverse. The product of the pair is the sum of the two outputs.

/// Elements of a ggml super-block.
const SUPER: usize = 256;
/// Elements of a product block.
const AFFINE_GROUP: usize = 32;

/// One matrix in the affine form: `n` rows of `k` codes, and a scale and a bias per 32-element block of a row.
pub(crate) struct Unpacked {
    pub(crate) codes: Vec<u8>,
    pub(crate) scales: Vec<f32>,
    pub(crate) biases: Vec<f32>,
}

impl Unpacked {
    fn new(n: usize, k: usize) -> Self {
        Self {
            codes: vec![0; n * k],
            scales: vec![0.0; n * k / AFFINE_GROUP],
            biases: vec![0.0; n * k / AFFINE_GROUP],
        }
    }
}

/// The IEEE half at `block[at..at + 2]` as an `f32`, exactly (subnormals, infinities and NaN included).
fn half(block: &[u8], at: usize) -> f32 {
    let bits = u32::from(u16::from_le_bytes([block[at], block[at + 1]]));
    let (sign, exponent, fraction) = (bits >> 15 & 1, bits >> 10 & 0x1f, bits & 0x3ff);
    let magnitude = match exponent {
        0 => fraction as f32 * (1.0 / 16_777_216.0),
        31 => {
            if fraction == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => f32::from_bits(((exponent + 112) << 23) | (fraction << 13)),
    };
    if sign == 1 { -magnitude } else { magnitude }
}

/// The 6-bit scale and minimum of sub-block `index` of a Q4_K or Q5_K block's 12 packed bytes (ggml's `get_scale_min_k4`).
fn scale_and_minimum(packed: &[u8], index: usize) -> (u8, u8) {
    if index < 4 {
        (packed[index] & 63, packed[index + 4] & 63)
    } else {
        (
            (packed[index + 4] & 0x0f) | ((packed[index - 4] >> 6) << 4),
            (packed[index + 4] >> 4) | ((packed[index] >> 6) << 4),
        )
    }
}

/// Unpacks `n` ggml rows of `k` elements of Q4_K (144-byte blocks) or Q5_K (176-byte blocks).
///
/// # Panics
/// When `raw` is not `n * k / 256` whole blocks or `k` is not a multiple of 256.
#[must_use]
pub(crate) fn unpack_q4_q5(raw: &[u8], n: usize, k: usize, five_bit: bool) -> Unpacked {
    let block_bytes = if five_bit { 176 } else { 144 };
    let blocks = k / SUPER;
    assert!(k.is_multiple_of(SUPER) && raw.len() == n * blocks * block_bytes);
    let mut out = Unpacked::new(n, k);
    for (index, block) in raw.chunks_exact(block_bytes).enumerate() {
        let (d, dmin) = (half(block, 0), half(block, 2));
        let packed = &block[4..16];
        let (high, codes) = if five_bit {
            (&block[16..48], &block[48..176])
        } else {
            (&block[0..0], &block[16..144])
        };
        let first = index * SUPER;
        for group in 0..4 {
            for (half_of_group, sub) in [(0_usize, 2 * group), (1, 2 * group + 1)] {
                let (sc, m) = scale_and_minimum(packed, sub);
                let at = (first + sub * AFFINE_GROUP) / AFFINE_GROUP;
                out.scales[at] = d * f32::from(sc);
                out.biases[at] = -(dmin * f32::from(m));
                for lane in 0..AFFINE_GROUP {
                    let byte = codes[group * 32 + lane];
                    let mut code = if half_of_group == 0 {
                        byte & 0x0f
                    } else {
                        byte >> 4
                    };
                    if five_bit && (high[lane] >> sub) & 1 == 1 {
                        code += 16;
                    }
                    out.codes[first + sub * AFFINE_GROUP + lane] = code;
                }
            }
        }
    }
    out
}

/// **One of the pair of matrices that add up to `n` ggml rows of `k` elements of Q6_K** (210-byte blocks): the even
/// half, or the odd one where `second`, unpacking no other.
///
/// # Panics
/// When `raw` is not `n * k / 256` whole blocks or `k` is not a multiple of 256.
#[must_use]
pub(crate) fn unpack_q6k_half(raw: &[u8], n: usize, k: usize, second: bool) -> Unpacked {
    let (even, odd) = unpack_q6k_halves(raw, n, k, (!second, second));
    if second { odd } else { even }.expect("the half asked is built")
}

#[allow(clippy::chunks_exact_to_as_chunks)]
fn unpack_q6k_halves(
    raw: &[u8],
    n: usize,
    k: usize,
    (want_even, want_odd): (bool, bool),
) -> (Option<Unpacked>, Option<Unpacked>) {
    assert!(k.is_multiple_of(SUPER) && raw.len() == n * (k / SUPER) * 210);
    let (mut even, mut odd) = (
        want_even.then(|| Unpacked::new(n, k)),
        want_odd.then(|| Unpacked::new(n, k)),
    );
    for (index, block) in raw.chunks_exact(210).enumerate() {
        let (low, high, scales) = (&block[0..128], &block[128..192], &block[192..208]);
        let d = half(block, 208);
        let first = index * SUPER;
        // the 256 codes in element order (0..=63), then the 16 sub-block scales
        let mut codes = [0_u8; SUPER];
        for part in 0..2 {
            for lane in 0..32 {
                let (ql, ql2, qh) = (
                    low[part * 64 + lane],
                    low[part * 64 + lane + 32],
                    high[part * 32 + lane],
                );
                let base = part * 128;
                codes[base + lane] = (ql & 0x0f) | ((qh & 3) << 4);
                codes[base + lane + 32] = (ql2 & 0x0f) | (((qh >> 2) & 3) << 4);
                codes[base + lane + 64] = (ql >> 4) | (((qh >> 4) & 3) << 4);
                codes[base + lane + 96] = (ql2 >> 4) | (((qh >> 6) & 3) << 4);
            }
        }
        for group in 0..SUPER / AFFINE_GROUP {
            // elements `32 * group ..` of the block: half `group / 4`, part `group % 4`; its two sub-blocks' scales
            let (part_half, part) = (group / 4, group % 4);
            let scale_at = |sub: usize| f32::from(scales[part_half * 8 + sub + 2 * part] as i8);
            let (a, b) = (d * scale_at(0), d * scale_at(1));
            let at = (first + group * AFFINE_GROUP) / AFFINE_GROUP;
            for (matrix, scale, own_half) in [(&mut even, a, 0), (&mut odd, b, 1)] {
                let Some(matrix) = matrix.as_mut() else {
                    continue;
                };
                matrix.scales[at] = scale;
                matrix.biases[at] = -32.0 * scale;
                for lane in 0..AFFINE_GROUP {
                    let real = lane / 16 == own_half;
                    matrix.codes[first + group * AFFINE_GROUP + lane] = if real {
                        codes[group * AFFINE_GROUP + lane]
                    } else {
                        32
                    };
                }
            }
        }
    }
    (even, odd)
}

/// Row `row` of a ggml K-quant matrix decoded to `f32` **with the CPU reference's own operations** (`d * sc` first, then `d_sc * code - dmin_m` for
/// Q4_K and Q5_K, `d * scale * code` for Q6_K): the value the CPU encoder and the hybrid CPU engine read.
///
/// # Panics
/// When `row` is outside `raw` or `k` is not a multiple of 256.
#[must_use]
#[allow(clippy::chunks_exact_to_as_chunks)]
pub(crate) fn dequantize_row(raw: &[u8], k: usize, row: usize, quant: EncoderKQuant) -> Vec<f32> {
    let bytes = quant.block_bytes();
    let blocks = k / SUPER;
    let row_raw = &raw[row * blocks * bytes..(row + 1) * blocks * bytes];
    let mut out = vec![0.0_f32; k];
    for (block, into) in row_raw.chunks_exact(bytes).zip(out.chunks_exact_mut(SUPER)) {
        match quant {
            EncoderKQuant::Q4 | EncoderKQuant::Q5 => {
                let five = quant == EncoderKQuant::Q5;
                let (d, dmin) = (half(block, 0), half(block, 2));
                let packed = &block[4..16];
                let (high, codes) = if five {
                    (&block[16..48], &block[48..176])
                } else {
                    (&block[0..0], &block[16..144])
                };
                for group in 0..4 {
                    let (sc_low, m_low) = scale_and_minimum(packed, 2 * group);
                    let (sc_high, m_high) = scale_and_minimum(packed, 2 * group + 1);
                    let (d_low, min_low) = (d * f32::from(sc_low), dmin * f32::from(m_low));
                    let (d_high, min_high) = (d * f32::from(sc_high), dmin * f32::from(m_high));
                    for lane in 0..32 {
                        let byte = codes[group * 32 + lane];
                        let (mut low, mut upper) = (f32::from(byte & 0x0f), f32::from(byte >> 4));
                        if five {
                            if (high[lane] >> (2 * group)) & 1 == 1 {
                                low += 16.0;
                            }
                            if (high[lane] >> (2 * group + 1)) & 1 == 1 {
                                upper += 16.0;
                            }
                        }
                        into[group * 64 + lane] = d_low * low - min_low;
                        into[group * 64 + 32 + lane] = d_high * upper - min_high;
                    }
                }
            }
            EncoderKQuant::Q6 => {
                let (low, high, scales) = (&block[0..128], &block[128..192], &block[192..208]);
                let d = half(block, 208);
                for part in 0..2 {
                    for lane in 0..32 {
                        let (ql, ql2, qh) = (
                            low[part * 64 + lane],
                            low[part * 64 + lane + 32],
                            high[part * 32 + lane],
                        );
                        let sub = lane / 16;
                        let q = [
                            i32::from((ql & 0x0f) | ((qh & 3) << 4)) - 32,
                            i32::from((ql2 & 0x0f) | (((qh >> 2) & 3) << 4)) - 32,
                            i32::from((ql >> 4) | (((qh >> 4) & 3) << 4)) - 32,
                            i32::from((ql2 >> 4) | (((qh >> 6) & 3) << 4)) - 32,
                        ];
                        for (n, code) in q.iter().enumerate() {
                            let scale = f32::from(scales[part * 8 + sub + 2 * n] as i8);
                            into[part * 128 + n * 32 + lane] = d * scale * *code as f32;
                        }
                    }
                }
            }
        }
    }
    out
}

/// Which K-quant a matrix is stored as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EncoderKQuant {
    Q4,
    Q5,
    Q6,
}

impl EncoderKQuant {
    /// Bytes of one 256-element block.
    #[must_use]
    pub(crate) const fn block_bytes(self) -> usize {
        match self {
            Self::Q4 => 144,
            Self::Q5 => 176,
            Self::Q6 => 210,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both halves of one unpack.
    fn both(raw: &[u8], n: usize, k: usize) -> (Unpacked, Unpacked) {
        let (even, odd) = unpack_q6k_halves(raw, n, k, (true, true));
        (even.expect("the even half"), odd.expect("the odd half"))
    }

    /// **One half of a Q6_K unpack is the pair's half**, bit for bit, the other never built.
    ///
    /// **Mutation.** Return the even half where the odd is asked: no even half was built, so the odd differs.
    #[test]
    fn one_q6k_half_is_the_pairs_half() {
        let (n, k) = (16, 512);
        let raw: Vec<u8> = (0..n * k / 256 * 210)
            .map(|i| (i * 131 + 17) as u8)
            .collect();
        let (even, odd) = both(&raw, n, k);
        for (second, pair) in [(false, &even), (true, &odd)] {
            let half = unpack_q6k_half(&raw, n, k, second);
            assert_eq!(half.codes, pair.codes, "second {second}");
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&half.scales), bits(&pair.scales), "second {second}");
            assert_eq!(bits(&half.biases), bits(&pair.biases), "second {second}");
        }
    }

    fn block(seed: &mut u64, bytes: usize) -> Vec<u8> {
        (0..bytes)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (*seed >> 33) as u8
            })
            .collect()
    }

    /// ggml's definition, element by element (the CPU encoder's `decode_q6`), against the pair of matrices.
    #[test]
    fn q6k_pair_adds_up_to_the_definition() {
        let mut seed = 7;
        let mut raw = block(&mut seed, 210);
        // a plain f16 scale
        raw[208..210].copy_from_slice(&0x2c00_u16.to_le_bytes());
        let (even, odd) = both(&raw, 1, 256);
        let low = &raw[0..128];
        let high = &raw[128..192];
        let scales = &raw[192..208];
        let d = half(&raw, 208);
        for half_index in 0..2 {
            for lane in 0..32 {
                let (ql, ql2, qh) = (
                    low[half_index * 64 + lane],
                    low[half_index * 64 + lane + 32],
                    high[half_index * 32 + lane],
                );
                let sub = lane / 16;
                let scale = |offset: usize| f32::from(scales[half_index * 8 + sub + offset] as i8);
                let q = [
                    i32::from((ql & 0x0f) | ((qh & 3) << 4)) - 32,
                    i32::from((ql2 & 0x0f) | (((qh >> 2) & 3) << 4)) - 32,
                    i32::from((ql >> 4) | (((qh >> 4) & 3) << 4)) - 32,
                    i32::from((ql2 >> 4) | (((qh >> 6) & 3) << 4)) - 32,
                ];
                for (part, value) in q.iter().enumerate() {
                    let element = half_index * 128 + part * 32 + lane;
                    let expect = d * scale(2 * part) * *value as f32;
                    let at = element / AFFINE_GROUP;
                    let got = even.scales[at] * f32::from(even.codes[element])
                        + even.biases[at]
                        + odd.scales[at] * f32::from(odd.codes[element])
                        + odd.biases[at];
                    assert!(
                        (got - expect).abs() <= expect.abs() * 1e-6 + 1e-9,
                        "element {element}: {got} against {expect}"
                    );
                }
            }
        }
    }

    /// ggml's `dequantize_row_q4_K` / `dequantize_row_q5_K` as written there (the `u1`/`u2` high-bit masks, scales read two at a time),
    /// against the affine unpacking, on random blocks with a plain f16 `d` and `dmin`.
    #[test]
    fn q4k_and_q5k_unpack_to_ggmls_values() {
        let mut seed = 11;
        for five in [false, true] {
            let bytes = if five { 176 } else { 144 };
            let mut raw = Vec::new();
            for _ in 0..3 {
                let mut b = block(&mut seed, bytes);
                b[0..2].copy_from_slice(&0x2e66_u16.to_le_bytes());
                b[2..4].copy_from_slice(&0x2866_u16.to_le_bytes());
                raw.extend(b);
            }
            let got = unpack_q4_q5(&raw, 3, 256, five);
            for (row, b) in raw.chunks_exact(bytes).enumerate() {
                let (d, min) = (half(b, 0), half(b, 2));
                let scales = &b[4..16];
                let (qh, mut ql) = if five {
                    (&b[16..48], &b[48..])
                } else {
                    (&b[0..0], &b[16..])
                };
                let (mut is, mut u1, mut u2) = (0, 1_u8, 2_u8);
                for j in (0..256).step_by(64) {
                    let (s1, m1) = scale_and_minimum(scales, is);
                    let (s2, m2) = scale_and_minimum(scales, is + 1);
                    let (d1, mm1) = (d * f32::from(s1), min * f32::from(m1));
                    let (d2, mm2) = (d * f32::from(s2), min * f32::from(m2));
                    for l in 0..32 {
                        let hi1 = if five && qh[l] & u1 != 0 { 16.0 } else { 0.0 };
                        let hi2 = if five && qh[l] & u2 != 0 { 16.0 } else { 0.0 };
                        let want1 = d1 * (f32::from(ql[l] & 0x0f) + hi1) - mm1;
                        let want2 = d2 * (f32::from(ql[l] >> 4) + hi2) - mm2;
                        for (offset, want) in [(l, want1), (32 + l, want2)] {
                            let element = j + offset;
                            let at = row * 8 + element / 32;
                            let have = got.scales[at] * f32::from(got.codes[row * 256 + element])
                                + got.biases[at];
                            assert!(
                                (have - want).abs() <= want.abs() * 1e-6 + 1e-6,
                                "q{} row {row} element {element}: {have} against {want}",
                                if five { 5 } else { 4 }
                            );
                        }
                    }
                    ql = &ql[32..];
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
    }
}
