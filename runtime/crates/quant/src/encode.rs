//! **The Q8_0 weight encoder** (TF-P02-079 slice 4, PM decision 1 of 2026-10-06): a 16-bit
//! safetensors model is served on AMD with its weight matrices converted to `Q8_0`.
//!
//! The layout is ggml's `block_q8_0`, which this crate already decodes ([`crate::Q8_0_BLOCK_BYTES`]):
//! a little-endian half-precision scale, then 32 signed bytes. The encoder follows the published
//! reference quantizer: the scale is the block's largest magnitude divided by 127, computed in
//! `f32`; each code is `value / scale` rounded half away from zero; the stored scale is that `f32`
//! scale rounded to the nearest half-precision value, ties to even. The conversion is lossy and is
//! recorded as such where it is admitted (`tenta_core_types::frozen_model::WeightLineage`).

use crate::{Q8_0_BLOCK_BYTES, Q8_0_ELEMENTS};

/// `f32` to IEEE 754 binary16 bits, round to nearest, ties to even. Overflow becomes infinity and a
/// `NaN` stays a quiet `NaN`.
#[must_use]
pub fn f32_to_fp16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | if mantissa == 0 { 0 } else { 0x0200 };
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    let (significand, shift) = if unbiased >= -14 {
        // A normal half keeps ten of the 23 fraction bits; the carry of rounding may move it to
        // the next binade or to infinity, which the addition below does by itself.
        (((unbiased + 15) as u32) << 10 | (mantissa >> 13), 13_u32)
    } else if unbiased >= -25 {
        // A subnormal half: the whole significand, shifted by how far below 2^-14 it is.
        ((mantissa | 0x80_0000) >> (-unbiased - 1) as u32, 0)
    } else {
        return sign;
    };
    let (kept, dropped, half) = if shift == 13 {
        (significand, mantissa & 0x1fff, 0x1000)
    } else {
        let width = (-unbiased - 1) as u32;
        let full = mantissa | 0x80_0000;
        (significand, full & ((1 << width) - 1), 1 << (width - 1))
    };
    let rounded = if dropped > half || (dropped == half && kept & 1 == 1) {
        kept + 1
    } else {
        kept
    };
    sign | rounded as u16
}

/// **Encodes 32 values as one `Q8_0` block.** `None` for a value that is not finite: a weight that
/// is not a number is refused by the caller rather than coded.
#[must_use]
pub fn encode_q8_0_block(values: &[f32; Q8_0_ELEMENTS]) -> Option<[u8; Q8_0_BLOCK_BYTES]> {
    if values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let largest = values
        .iter()
        .fold(0.0_f32, |largest, value| largest.max(value.abs()));
    let scale = largest / 127.0;
    let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
    let mut block = [0_u8; Q8_0_BLOCK_BYTES];
    let (head, codes) = block.split_at_mut(2);
    head.copy_from_slice(&f32_to_fp16(scale).to_le_bytes());
    for (code, value) in codes.iter_mut().zip(values) {
        *code = ((value * inverse).round().clamp(-127.0, 127.0) as i8).to_le_bytes()[0];
    }
    Some(block)
}

#[cfg(test)]
mod tests {
    use super::{encode_q8_0_block, f32_to_fp16};
    use crate::fp16_to_f32;

    /// **Rounding to half precision is to nearest, ties to even**, in the normal and subnormal
    /// ranges and at overflow. `1 + 2⁻¹¹` is exactly between 1 and its successor and goes to 1;
    /// `1 + 3·2⁻¹¹` goes up; `2⁻²⁵` is half the smallest subnormal and goes to zero; `3·2⁻²⁵` goes
    /// to two subnormal steps; 65,520 overflows; `2⁻¹⁴ − 2⁻²⁵` is a tie that carries into the first
    /// normal. Every half value round-trips.
    #[test]
    fn half_precision_rounds_to_nearest_even() {
        assert_eq!(f32_to_fp16(1.0), 0x3c00);
        assert_eq!(f32_to_fp16(1.0 + 2.0_f32.powi(-11)), 0x3c00);
        assert_eq!(f32_to_fp16(1.0 + 3.0 * 2.0_f32.powi(-11)), 0x3c02);
        assert_eq!(f32_to_fp16(2.0_f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_fp16(3.0 * 2.0_f32.powi(-25)), 0x0002);
        assert_eq!(f32_to_fp16(-(2.0_f32.powi(-24))), 0x8001);
        assert_eq!(f32_to_fp16(2.0_f32.powi(-14) - 2.0_f32.powi(-25)), 0x0400);
        assert_eq!(f32_to_fp16(65_504.0), 0x7bff);
        assert_eq!(f32_to_fp16(65_520.0), 0x7c00);
        assert_eq!(f32_to_fp16(f32::NEG_INFINITY), 0xfc00);
        assert_eq!(f32_to_fp16(2.0_f32.powi(-26)), 0x0000);
        for bits in 0_u16..0x7c00 {
            assert_eq!(f32_to_fp16(fp16_to_f32(bits)), bits, "{bits:#06x}");
            assert_eq!(f32_to_fp16(-fp16_to_f32(bits)), bits | 0x8000, "-{bits:#06x}");
        }
    }

    /// **A block stores `max|x| / 127` and the nearest code of each value.** With 127 at the
    /// front the scale is 1 (0x3c00): 0.5 rounds away from zero to 1, −1.5 to −2, and −127 stays.
    /// A block of zeros stores a zero scale and zero codes; a `NaN` is refused.
    #[test]
    fn a_block_codes_each_value_by_its_nearest_step() {
        let mut values = [0.0_f32; 32];
        values[0] = 127.0;
        values[1] = 0.5;
        values[2] = -1.5;
        values[31] = -127.0;
        let block = encode_q8_0_block(&values).expect("finite values");
        assert_eq!(&block[..5], &[0x00, 0x3c, 127, 1, 0xfe]);
        assert_eq!(block[33], 0x81);
        assert_eq!(encode_q8_0_block(&[0.0; 32]), Some([0; 34]));
        let mut bad = [0.0_f32; 32];
        bad[7] = f32::NAN;
        assert_eq!(encode_q8_0_block(&bad), None);
    }
}
