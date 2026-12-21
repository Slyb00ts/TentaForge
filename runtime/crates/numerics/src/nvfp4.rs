// =============================================================================
// File: nvfp4.rs
// Description: The NVFP4 W4A4 definition every backend is held to (ADR-0012 amendment of 2026-12-11): the activation quantiser with a release's static global scale, bit for bit, and the exact value of a product a card's block-scaled matrix instruction is held to within a bound.
// Example: tenta_numerics::nvfp4::quantise(&row, input_scale, &mut codes, &mut scales);
// =============================================================================
//! **The activation quantiser.** A row is quantised in blocks of sixteen. Each value is first divided by the release's
//! static global scale `g` (ModelOpt's `input_scale`; `1.0` where a release carries none, so that division is exact
//! and the quantiser is the one the GB10's Qwen road has run since 2026-11-13). Then, per block:
//!
//! - `amax` is the largest magnitude, a NaN propagating;
//! - a block holding an infinity or a NaN gets scale byte `0x7f` (the E4M3 NaN) and every code zero;
//! - otherwise the scale byte is `amax / 6` rounded to an unsigned E4M3 to nearest even, saturated at 448
//!   ([`e4m3_byte`]), and `s` its value;
//! - each element's `y = x / s` (zero where `s` is zero) is rounded to E2M1 by [`E2M1_THRESHOLDS`] (ties to the even
//!   code, saturated at 6), its sign kept for a nonzero code.
//!
//! Every division is one IEEE binary32 division rounded to nearest even. A block's eight code bytes hold element `j` in
//! the low nibble and element `j + 8` in the high one of byte `j`.
//!
//! **The product.** A weight row of ggml `NVFP4` blocks (its matrix's global scale `w` beside it) against a quantised
//! activation row has the exact value `w · g · Σ e2m1(q_w) · e4m3(s_w) · e2m1(q_x) · e4m3(s_x)` over the row
//! ([`product_reference`], summed in binary64). A card's block-scaled matrix instruction sums its terms in its own
//! order, so a card is held to that value within a bound, never bit for bit; its own kernels are held to each other's
//! bytes and to a row's bytes alone and in any batch by their own tests.

/// Elements a group of one E4M3 scale covers.
pub const SCALE_GROUP: usize = 16;
/// Elements one ggml `NVFP4` block covers: four groups.
pub const BLOCK: usize = 64;
/// Bytes of one ggml `NVFP4` block: four scale bytes, then four groups of eight code bytes.
pub const BLOCK_BYTES: usize = 36;

/// The seven E2M1 thresholds `(value, inclusive)`: a magnitude's code is the number of thresholds it passes, a
/// magnitude equal to a threshold passing it only where the tie goes to the even code above.
pub const E2M1_THRESHOLDS: [(f32, bool); 7] = [
    (0.25, false),
    (0.75, true),
    (1.25, false),
    (1.75, true),
    (2.5, false),
    (3.5, true),
    (5.0, false),
];

/// The value of an E2M1 code (bit 3 the sign).
#[must_use]
pub fn e2m1_value(code: u8) -> f32 {
    let magnitude = match code & 7 {
        0 => 0.0,
        1 => 0.5,
        2 => 1.0,
        3 => 1.5,
        4 => 2.0,
        5 => 3.0,
        6 => 4.0,
        _ => 6.0,
    };
    if code & 8 == 0 { magnitude } else { -magnitude }
}

/// `2^exponent` for an exponent of a normal binary32 number.
const fn power_of_two(exponent: i32) -> f32 {
    f32::from_bits(((exponent + 127) as u32) << 23)
}

/// The value of an OCP E4M3 byte (bias 7, no infinity); `NaN` for `0x7f` and `0xff`.
#[must_use]
pub fn e4m3_value(byte: u8) -> f32 {
    let exponent = i32::from((byte >> 3) & 15);
    let mantissa = f32::from(byte & 7);
    if exponent == 15 && byte & 7 == 7 {
        return f32::NAN;
    }
    let magnitude = if exponent == 0 {
        mantissa * power_of_two(-9)
    } else {
        (1.0 + mantissa / 8.0) * power_of_two(exponent - 7)
    };
    if byte & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// `significand >> shift` rounded to nearest even.
pub(crate) const fn shift_to_even(significand: u64, shift: u32) -> u64 {
    if shift == 0 {
        return significand;
    }
    if shift > 40 {
        return 0;
    }
    let kept = significand >> shift;
    let rest = significand & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    if rest > half || (rest == half && kept & 1 == 1) {
        kept + 1
    } else {
        kept
    }
}

/// **A non-negative `f32` rounded to an unsigned E4M3 byte**, to nearest even, saturated at 448 (`0x7e`), as PTX's
/// `cvt.rn.satfinite.e4m3x2.f32` rounds it; a NaN is `0x7f`. Integer arithmetic on the binary32 bits only.
#[must_use]
pub fn e4m3_byte(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7f;
    }
    if value >= 448.0 {
        return 0x7e;
    }
    let bits = value.to_bits();
    let field = (bits >> 23) & 255;
    if value <= 0.0 || field == 0 {
        // zero, a negative number, or a binary32 subnormal (far under E4M3's least step)
        return 0;
    }
    let exponent = field as i32 - 127;
    let significand = u64::from((bits & 0x007f_ffff) | 0x0080_0000);
    if exponent < -6 {
        // steps of 2^-9: the significand's 24 bits stand for 2^exponent; a step of 8 is the least normal, 0x08
        return shift_to_even(significand, (14 - exponent) as u32) as u8;
    }
    let mut steps = shift_to_even(significand, 20) - 8;
    let mut exponent = exponent;
    if steps == 8 {
        steps = 0;
        exponent += 1;
    }
    let field = exponent + 7;
    if field > 15 || (field == 15 && steps == 7) {
        return 0x7e;
    }
    ((field as u8) << 3) | steps as u8
}

/// **Quantises `values` (a whole number of sixteen-element blocks) under the global scale `global`**, as the module
/// documentation defines it: `codes` take eight bytes a block, `scales` one byte a block.
///
/// # Panics
///
/// A row that is not whole blocks, or outputs of other lengths.
pub fn quantise(values: &[f32], global: f32, codes: &mut [u8], scales: &mut [u8]) {
    assert!(
        values.len().is_multiple_of(SCALE_GROUP),
        "an NVFP4 row of whole sixteen-element blocks"
    );
    assert_eq!(codes.len(), values.len() / 2, "eight code bytes a block");
    assert_eq!(
        scales.len(),
        values.len() / SCALE_GROUP,
        "one scale byte a block"
    );
    for ((block, codes), scale_byte) in values
        .as_chunks::<SCALE_GROUP>()
        .0
        .iter()
        .zip(codes.as_chunks_mut::<8>().0)
        .zip(scales.iter_mut())
    {
        let scaled = block.map(|value| value / global);
        let amax = scaled.iter().fold(0.0_f32, |most, value| {
            if most.is_nan() || value.is_nan() {
                f32::NAN
            } else {
                most.max(value.abs())
            }
        });
        let nonfinite = !amax.is_finite();
        let raw = if nonfinite { 0.0 } else { amax / 6.0 };
        let byte = e4m3_byte(raw);
        let scale = e4m3_value(byte);
        let code_of = |value: f32| -> u8 {
            let y = if nonfinite || scale == 0.0 {
                0.0
            } else {
                value / scale
            };
            let magnitude = y.abs();
            let mut code = E2M1_THRESHOLDS
                .iter()
                .filter(|(threshold, inclusive)| {
                    if *inclusive {
                        magnitude >= *threshold
                    } else {
                        magnitude > *threshold
                    }
                })
                .count() as u8;
            if y < 0.0 && code != 0 {
                code |= 8;
            }
            code
        };
        let (low, high) = scaled.split_at(8);
        for ((byte, low), high) in codes.iter_mut().zip(low).zip(high) {
            *byte = code_of(*low) | (code_of(*high) << 4);
        }
        *scale_byte = if nonfinite { 0x7f } else { byte };
    }
}

/// **The exact value of one weight row against one quantised activation row**: `row` the weight row's ggml `NVFP4`
/// blocks, `weight_global` its matrix's global scale, `codes` and `scales` the activation row as [`quantise`] wrote it
/// under `input_global`; the terms summed in binary64 (each term is exact there), times both global scales. A NaN
/// scale byte on either side makes the value NaN.
///
/// # Panics
///
/// Rows of other lengths.
#[must_use]
pub fn product_reference(
    row: &[u8],
    weight_global: f32,
    codes: &[u8],
    scales: &[u8],
    input_global: f32,
) -> f64 {
    terms(row, codes, scales, false) * f64::from(weight_global) * f64::from(input_global)
}

/// **The magnitude a card's answer is held to beside [`product_reference`]**: the same terms' magnitudes summed, times
/// both global scales' magnitudes (a card's error is a few roundings of a binary32 accumulator over them).
///
/// # Panics
///
/// Rows of other lengths.
#[must_use]
pub fn product_magnitude(
    row: &[u8],
    weight_global: f32,
    codes: &[u8],
    scales: &[u8],
    input_global: f32,
) -> f64 {
    terms(row, codes, scales, true) * f64::from(weight_global.abs()) * f64::from(input_global.abs())
}

/// The row's terms summed in binary64, each term's magnitude where `absolute`.
fn terms(row: &[u8], codes: &[u8], scales: &[u8], absolute: bool) -> f64 {
    assert!(
        row.len().is_multiple_of(BLOCK_BYTES),
        "whole ggml NVFP4 blocks"
    );
    let columns = row.len() / BLOCK_BYTES * BLOCK;
    assert_eq!(
        codes.len(),
        columns / 2,
        "an activation row as long as the weight row"
    );
    assert_eq!(
        scales.len(),
        columns / SCALE_GROUP,
        "an activation row as long as the weight row"
    );
    let value = |code: u8| -> f64 {
        let value = f64::from(e2m1_value(code));
        if absolute { value.abs() } else { value }
    };
    let scale = |byte: u8| -> f64 {
        let value = f64::from(e4m3_value(byte));
        if absolute { value.abs() } else { value }
    };
    let mut total = 0.0_f64;
    let mut inputs = codes.as_chunks::<8>().0.iter().zip(scales);
    for ggml in row.as_chunks::<BLOCK_BYTES>().0 {
        let (weight_scales, weight_codes) = ggml.split_at(4);
        for (weight_scale, weights) in weight_scales.iter().zip(weight_codes.as_chunks::<8>().0) {
            let Some((input_codes, input_scale)) = inputs.next() else {
                break;
            };
            let sum: f64 = weights
                .iter()
                .zip(input_codes)
                .map(|(weights, inputs)| {
                    value(weights & 15) * value(inputs & 15)
                        + value(weights >> 4) * value(inputs >> 4)
                })
                .sum();
            total += sum * scale(*weight_scale) * scale(*input_scale);
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every E4M3 byte's value rounds back to the byte**, and a value halfway between two bytes goes to the even one.
    ///
    /// **Mutation caught.** Ties away from zero; the subnormal steps taken as normal ones; no saturation.
    #[test]
    fn every_e4m3_byte_rounds_back_and_ties_go_even() {
        for byte in 0_u8..0x7f {
            assert_eq!(e4m3_byte(e4m3_value(byte)), byte, "byte {byte:#04x}");
        }
        // 1.0 + 1/16 lies halfway between 0x38 (1.0) and 0x39 (1.125): to 0x38, the even mantissa
        assert_eq!(e4m3_byte(1.0625), 0x38);
        assert_eq!(e4m3_byte(1.1875), 0x3a);
        // halfway between the subnormals 1 and 2 (2^-9 steps): to 2
        assert_eq!(e4m3_byte(1.5 * power_of_two(-9)), 0x02);
        // the largest subnormal step rounds up into the least normal number
        assert_eq!(e4m3_byte(7.5 * power_of_two(-9)), 0x08);
        assert_eq!(e4m3_byte(1000.0), 0x7e);
        assert_eq!(e4m3_byte(f32::NAN), 0x7f);
        assert_eq!(e4m3_byte(0.0), 0x00);
    }

    /// **A block quantises as defined**: its scale `amax / 6` in E4M3, each code the nearest E2M1 of `x / s` with
    /// ties to the even code, and a global scale divides every value first (the codes of `x` under `g` are the codes
    /// of `x / g` under one); a block holding a NaN takes the NaN scale and zero codes.
    ///
    /// **Mutation caught.** The global scale multiplied in; a negative zero code given its sign bit; element `j + 8` in
    /// the low nibble.
    #[test]
    fn a_block_quantises_as_defined() {
        let mut values = [0.0_f32; 16];
        values[0] = 6.0;
        values[1] = -3.0;
        values[2] = 0.75;
        values[3] = 0.25;
        values[8] = -0.1;
        values[9] = 1.25;
        let (mut codes, mut scales) = ([0_u8; 8], [0_u8; 1]);
        quantise(&values, 1.0, &mut codes, &mut scales);
        assert_eq!(scales[0], e4m3_byte(1.0));
        assert_eq!(codes[0] & 15, 7);
        assert_eq!(codes[1] & 15, 8 | 5);
        assert_eq!(codes[2] & 15, 2, "0.75 goes up to the even code 1.0");
        assert_eq!(codes[3] & 15, 0, "0.25 goes down to 0");
        assert_eq!(codes[0] >> 4, 0, "-0.1 is a zero code without its sign");
        assert_eq!(codes[1] >> 4, 2, "1.25 goes down to 1.0");
        let scaled = values.map(|value| value * 4.0);
        let (mut under, mut under_scales) = ([0_u8; 8], [0_u8; 1]);
        quantise(&scaled, 4.0, &mut under, &mut under_scales);
        assert_eq!((under, under_scales), (codes, scales));
        values[5] = f32::NAN;
        quantise(&values, 1.0, &mut codes, &mut scales);
        assert_eq!((codes, scales), ([0; 8], [0x7f]));
    }

    /// **The reference sums every term once**: a weight row of ones against an activation row of sixes is the row's
    /// length times six times both global scales.
    ///
    /// **Mutation caught.** A group's scale taken from the next group; the high nibble skipped.
    #[test]
    fn the_reference_sums_every_term_once() {
        let one_scale = e4m3_byte(1.0);
        let mut row = [0_u8; 2 * BLOCK_BYTES];
        for block in row.as_chunks_mut::<BLOCK_BYTES>().0 {
            block[..4].fill(one_scale);
            block[4..].fill(0x22);
        }
        // 3.0 under 0.5 is 6.0: scale 1.0, code 6.0 everywhere
        let values = [3.0_f32; 2 * BLOCK];
        let (mut codes, mut scales) = ([0_u8; BLOCK], [0_u8; 8]);
        quantise(&values, 0.5, &mut codes, &mut scales);
        assert!(scales.iter().all(|scale| *scale == one_scale));
        let value = product_reference(&row, 3.0, &codes, &scales, 0.5);
        assert_eq!(value, 128.0 * 6.0 * 3.0 * 0.5);
        assert_eq!(product_magnitude(&row, 3.0, &codes, &scales, 0.5), value);
    }
}
