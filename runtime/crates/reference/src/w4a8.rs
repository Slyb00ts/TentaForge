// =============================================================================
// File: w4a8.rs
// Description: The W4A8 int8 expert product of the ADR-0050 amendment of 2026-11-12, definition version 1, written from the amendment's text alone (ADR-0002): the MXFP4 weight, the Q8B32 activation quantizer, the block product with its eight canonical pieces and balanced tree, the SiLU of the five-FMA 2^f polynomial, and one expert.
// Example: let (q, d) = q8b32(&x); let o = product_row(&codes, &e8m0, &q, &d);
// =============================================================================

//! **Independence.** This module shares no code with `tenta-w4a8` or any backend kernel: it reads
//! the canonical inputs (one E2M1 code a byte, one E8M0 byte a block) and follows the numbered
//! steps of `decisions/ADR-0050-amendment-2026-11-12-w4a8-int8-expert-product.md` §3–§7 one by one.
//! Every float operation is one IEEE binary32 operation rounded to nearest even; `mul_add` is the
//! one fused operation the text writes (`fma`). A NaN this text produces is `0x7fc0_0000`.

/// Elements under one E8M0 weight scale and one activation scale.
pub const W4A8_BLOCK: usize = 32;

/// The canonical quiet NaN (§2).
pub const W4A8_NAN: u32 = 0x7fc0_0000;

/// `-log2 e` rounded to binary32 (§6).
pub const SILU_L2E: u32 = 0xbfb8_aa3b;

/// `c1 .. c5` of the `2^f` polynomial (§6, `SAMPLED_WEIGHT_POLYNOMIAL`).
pub const SILU_POLYNOMIAL: [u32; 5] = [
    0x3f31_725d,
    0x3e75_edb4,
    0x3d64_8e33,
    0x3c13_bcbc,
    0x3af4_ba64,
];

fn canonical(x: f32) -> f32 {
    if x.is_nan() {
        f32::from_bits(W4A8_NAN)
    } else {
        x
    }
}

/// §3: a code's integer weight `(-1)^sign * 2 * M(m)`.
#[must_use]
pub fn weight(code: u8) -> i32 {
    // 2 * [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    const TWICE: [i32; 8] = [0, 1, 2, 3, 4, 6, 8, 12];
    let magnitude = TWICE[usize::from(code & 7)];
    if code & 8 != 0 { -magnitude } else { magnitude }
}

/// §3: `s = 2^(e - 128)`, exact (`e = 0` and `e = 1` are subnormal). `None` for `e = 255`, which
/// is refused at load.
#[must_use]
pub fn weight_scale(e: u8) -> Option<f32> {
    if e == 255 {
        return None;
    }
    // 2^(e - 128) built as a product of exact powers of two: 2^(e - 127) is normal for e >= 1,
    // and halving a power of two whose half is representable is exact.
    let exponent = i32::from(e) - 128;
    let mut value = 1.0_f32;
    if exponent >= 0 {
        for _ in 0..exponent {
            value *= 2.0;
        }
    } else {
        for _ in 0..(-exponent) {
            value *= 0.5;
        }
    }
    Some(value)
}

/// `2^n` built by `f32::powi`. Rust leaves `powi`'s precision unspecified, so the result is
/// checked to be the exact normal power of two (zero sign and mantissa, exponent field `n + 127`).
fn exact_power_of_two(n: i32) -> f32 {
    let p = 2.0_f32.powi(n);
    let bits = p.to_bits();
    assert!(
        (-126..=127).contains(&n) && bits & 0x807f_ffff == 0 && (bits >> 23) as i32 - 127 == n,
        "2^{n} is not exact"
    );
    p
}

/// §4.1: the block's largest magnitude, a NaN element making it NaN. `f32::max` drops a NaN
/// operand, so the NaN is carried explicitly through the fold.
fn block_magnitude(block: &[f32]) -> f32 {
    block.iter().fold(0.0_f32, |acc, &x| {
        if acc.is_nan() || x.is_nan() {
            f32::from_bits(W4A8_NAN)
        } else {
            acc.max(x.abs())
        }
    })
}

/// §4: `Q8B32` of `v` (`v.len()` a multiple of 32): the codes and one scale a block.
///
/// # Panics
///
/// When `v.len()` is not a multiple of 32.
#[must_use]
pub fn q8b32(v: &[f32]) -> (Vec<i8>, Vec<f32>) {
    assert!(
        v.len().is_multiple_of(W4A8_BLOCK),
        "Q8B32 needs a multiple of {W4A8_BLOCK} elements, got {}",
        v.len()
    );
    let zero_below = exact_power_of_two(-100);
    let mut codes = vec![0_i8; v.len()];
    let mut scales = Vec::with_capacity(v.len() / W4A8_BLOCK);
    let (blocks, _) = v.as_chunks::<W4A8_BLOCK>();
    let (outs, _) = codes.as_chunks_mut::<W4A8_BLOCK>();
    for (block, out) in blocks.iter().zip(outs) {
        let m = block_magnitude(block);
        let d = if m.is_nan() || m == f32::INFINITY {
            // 2. NaN or infinite block: the codes stay zero.
            f32::from_bits(W4A8_NAN)
        } else if m < zero_below {
            // 3. Zero block.
            0.0
        } else {
            // 4. Otherwise.
            let rcp = 127.0_f32 / m;
            for (q, &x) in out.iter_mut().zip(block) {
                let t = x * rcp;
                *q = t.round_ties_even().clamp(-127.0, 127.0) as i8;
            }
            m / 127.0_f32
        };
        scales.push(d);
    }
    (codes, scales)
}

/// §5.4: the bounds of the pieces of a contraction of `blocks` blocks.
#[must_use]
pub fn piece_bounds(blocks: usize) -> Vec<usize> {
    let pieces = if blocks >= 8 {
        8
    } else if blocks >= 4 {
        4
    } else if blocks >= 2 {
        2
    } else {
        1
    };
    (0..=pieces).map(|k| k * blocks / pieces).collect()
}

fn balanced(values: &[f32]) -> f32 {
    if values.len() == 1 {
        return values[0];
    }
    let half = values.len() / 2;
    balanced(&values[..half]) + balanced(&values[half..])
}

/// §5: `o[r] = P(W, q, d)` for one weight row: `codes` its `K` codes, `e8m0` its `K/32` scale
/// bytes, `(q, d)` one quantized activation.
///
/// # Panics
///
/// When the lengths disagree or a scale byte is 255.
#[must_use]
pub fn product_row(codes: &[u8], e8m0: &[u8], q: &[i8], d: &[f32]) -> f32 {
    let blocks = codes.len() / W4A8_BLOCK;
    assert_eq!(codes.len(), blocks * W4A8_BLOCK);
    assert_eq!(e8m0.len(), blocks);
    assert_eq!(q.len(), codes.len());
    assert_eq!(d.len(), blocks);
    let partial = |b: usize| -> f32 {
        // 1. Block integer, exact.
        let mut integer = 0_i32;
        for i in 0..W4A8_BLOCK {
            integer += weight(codes[b * W4A8_BLOCK + i]) * i32::from(q[b * W4A8_BLOCK + i]);
        }
        // 2. Block scale.
        let s = weight_scale(e8m0[b]).expect("E8M0 255 is refused at load");
        let c = d[b] * s;
        // 3. Block partial.
        (integer as f32) * c
    };
    let bounds = piece_bounds(blocks);
    let sums: Vec<f32> = bounds
        .windows(2)
        .map(|w| {
            let mut sum = 0.0_f32;
            for b in w[0]..w[1] {
                sum += partial(b);
            }
            sum
        })
        .collect();
    // 5. The balanced tree.
    canonical(balanced(&sums))
}

/// §5 over a whole matrix: `codes` row-major `rows × K`, `e8m0` row-major `rows × K/32`.
#[must_use]
pub fn product(codes: &[u8], e8m0: &[u8], rows: usize, q: &[i8], d: &[f32]) -> Vec<f32> {
    let columns = q.len();
    let blocks = columns / W4A8_BLOCK;
    (0..rows)
        .map(|r| {
            product_row(
                &codes[r * columns..(r + 1) * columns],
                &e8m0[r * blocks..(r + 1) * blocks],
                q,
                d,
            )
        })
        .collect()
}

/// §6: `silu(g)`.
#[must_use]
pub fn silu(g: f32) -> f32 {
    if g.is_nan() {
        return f32::from_bits(W4A8_NAN);
    }
    let t = g * f32::from_bits(SILU_L2E);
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
        q * exact_power_of_two(n as i32)
    };
    let d = 1.0_f32 + e;
    // silu(-inf) is inf / inf: the hardware's default NaN (x86 sets its sign) becomes §2's NaN.
    canonical(g / d)
}

/// §7: one expert. `gate_up` is the `2I × H` matrix (gate rows first), `down` the `H × I` one;
/// `(q_x, d_x)` the row's quantized input. Returns the `H` outputs.
#[must_use]
pub fn expert(
    gate_up: (&[u8], &[u8]),
    down: (&[u8], &[u8]),
    intermediate: usize,
    q_x: &[i8],
    d_x: &[f32],
) -> Vec<f32> {
    let hidden = q_x.len();
    let gu = product(gate_up.0, gate_up.1, 2 * intermediate, q_x, d_x);
    let a: Vec<f32> = (0..intermediate)
        .map(|j| silu(gu[j]) * gu[intermediate + j])
        .collect();
    let (q_a, d_a) = q8b32(&a);
    product(down.0, down.1, hidden, &q_a, &d_a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_weights_and_scales_are_the_ocp_values() {
        let values: Vec<i32> = (0..16).map(weight).collect();
        assert_eq!(
            values,
            [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]
        );
        assert_eq!(weight_scale(0).map(f32::to_bits), Some(0x0020_0000));
        assert_eq!(weight_scale(1).map(f32::to_bits), Some(0x0040_0000));
        assert_eq!(weight_scale(128), Some(1.0));
        assert_eq!(weight_scale(254), Some(2.0_f32.powi(126)));
        assert_eq!(weight_scale(255), None);
    }

    #[test]
    fn the_pieces_follow_the_written_widths() {
        let lengths =
            |b: usize| -> Vec<usize> { piece_bounds(b).windows(2).map(|w| w[1] - w[0]).collect() };
        assert_eq!(lengths(80), [10; 8]);
        assert_eq!(lengths(20), [2, 3, 2, 3, 2, 3, 2, 3]);
        assert_eq!(lengths(10), [1, 1, 1, 2, 1, 1, 1, 2]);
        assert_eq!(lengths(5), [1, 1, 1, 2]);
        assert_eq!(lengths(3), [1, 2]);
        assert_eq!(lengths(1), [1]);
    }

    #[test]
    fn q8b32_treats_the_special_blocks_by_the_text() {
        let mut v = vec![0.0_f32; 96];
        v[3] = f32::NAN;
        v[40] = f32::NEG_INFINITY;
        v[70] = 1.0e-31;
        let (codes, scales) = q8b32(&v);
        assert_eq!(scales[0].to_bits(), W4A8_NAN);
        assert_eq!(scales[1].to_bits(), W4A8_NAN);
        assert_eq!(scales[2].to_bits(), 0);
        assert!(codes.iter().all(|c| *c == 0));
        let block: Vec<f32> = (0..32).map(|i| i as f32 - 16.0).collect();
        let (codes, scales) = q8b32(&block);
        assert_eq!(scales[0], 16.0 / 127.0);
        assert_eq!(codes[0], -127);
        assert_eq!(codes[16], 0);
    }

    #[test]
    fn silu_meets_its_ieee_edges() {
        assert_eq!(silu(f32::INFINITY), f32::INFINITY);
        assert_eq!(silu(f32::NEG_INFINITY).to_bits(), W4A8_NAN);
        assert_eq!(silu(f32::NAN).to_bits(), W4A8_NAN);
        assert_eq!(silu(0.0).to_bits(), 0);
        assert!((silu(1.0) - 0.731_058_6).abs() < 1.0e-6);
        assert!((silu(-1.0) + 0.268_941_4).abs() < 1.0e-6);
        assert_eq!(silu(-200.0).to_bits(), (-0.0_f32).to_bits());
    }
}
