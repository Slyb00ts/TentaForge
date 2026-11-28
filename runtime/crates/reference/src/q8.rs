// =============================================================================
// File: q8.rs
// Description: The Q8_0 weight conversion as the reference simulates it — blocks of 32 values, one half-precision scale `max|x| / 127` and 32 signed bytes `round(x / scale)` — rounded through and back to `f32`, so the reference can measure what serving a 16-bit model as Q8_0 costs.
// Example: let mut row = vec![0.5_f32; 64]; round_trip_q8_0(&mut row)?;
// =============================================================================

//! **Independent of the engine (ADR-0002).** The engine's converter and this one are written
//! separately from the same published layout (ggml `block_q8_0`): the scale is computed from the
//! block's largest magnitude in `f32`, each code is `x / scale` rounded half away from zero, and
//! the stored scale is that `f32` scale rounded to the nearest half-precision value, ties to even.
//! Decoding multiplies each code by the stored scale.

/// Values per Q8_0 block.
pub const Q8_0_BLOCK: usize = 32;

/// **Rounds every block of `values` through Q8_0 and back.** Refused when the length is not a
/// whole number of blocks or a value is not finite.
pub fn round_trip_q8_0(values: &mut [f32]) -> Result<(), &'static str> {
    if !values.len().is_multiple_of(Q8_0_BLOCK) {
        return Err("a length that is not a whole number of 32-value blocks");
    }
    for block in values.chunks_mut(Q8_0_BLOCK) {
        if block.iter().any(|value| !value.is_finite()) {
            return Err("a value that is not finite");
        }
        let largest = block
            .iter()
            .fold(0.0_f32, |largest, value| largest.max(value.abs()));
        let scale = largest / 127.0;
        let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        let stored = f16_to_f32(f32_to_f16(scale));
        for value in block.iter_mut() {
            let code = (*value * inverse).round().clamp(-127.0, 127.0);
            *value = code * stored;
        }
    }
    Ok(())
}

/// `f32` to IEEE 754 binary16 bits, round to nearest, ties to even; overflow becomes infinity.
#[must_use]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        // Normal half: keep 10 mantissa bits, round on the 13 dropped.
        let half = (((unbiased + 15) as u32) << 10) | (mantissa >> 13);
        let rest = mantissa & 0x1fff;
        let rounded = if rest > 0x1000 || (rest == 0x1000 && half & 1 == 1) {
            half + 1
        } else {
            half
        };
        return sign | rounded as u16;
    }
    if unbiased < -25 {
        return sign;
    }
    // Subnormal half: the full significand shifted right.
    let significand = mantissa | 0x80_0000;
    let shift = (-14 - unbiased + 13) as u32;
    let half = significand >> shift;
    let rest = significand & ((1 << shift) - 1);
    let midpoint = 1 << (shift - 1);
    let rounded = if rest > midpoint || (rest == midpoint && half & 1 == 1) {
        half + 1
    } else {
        half
    };
    sign | rounded as u16
}

/// IEEE 754 binary16 bits to `f32`, exactly.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0_f32 } else { -1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let fraction = f32::from(bits & 0x3ff);
    match exponent {
        0 => sign * fraction * 2.0_f32.powi(-24),
        0x1f if fraction == 0.0 => sign * f32::INFINITY,
        0x1f => f32::NAN,
        _ => sign * (1.0 + fraction / 1024.0) * 2.0_f32.powi(exponent - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::{f16_to_f32, f32_to_f16, round_trip_q8_0};

    /// **Half precision rounds to nearest, ties to even**, through normals, subnormals and
    /// overflow: 1 + 2⁻¹¹ is a tie between 1 and 1 + 2⁻¹⁰ and goes to 1 (even); 1 + 3·2⁻¹¹ goes to
    /// 1 + 2·2⁻¹⁰; 2⁻²⁵ is half the smallest subnormal and goes to zero (even); 3·2⁻²⁵ goes to two
    /// subnormal steps; 65520 overflows.
    #[test]
    fn half_precision_rounds_to_nearest_even() {
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 2.0_f32.powi(-11)), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2.0_f32.powi(-11)), 0x3c02);
        assert_eq!(f32_to_f16(2.0_f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(3.0 * 2.0_f32.powi(-25)), 0x0002);
        assert_eq!(f32_to_f16(-2.0_f32.powi(-24)), 0x8001);
        assert_eq!(f32_to_f16(65_504.0), 0x7bff);
        assert_eq!(f32_to_f16(65_520.0), 0x7c00);
        for bits in [0x0001_u16, 0x03ff, 0x0400, 0x3555, 0x7bff, 0xbc00] {
            assert_eq!(
                f32_to_f16(f16_to_f32(bits)),
                bits,
                "{bits:#06x} round-trips"
            );
        }
    }

    /// **A Q8_0 block keeps its largest value exactly up to the scale's rounding and codes the rest
    /// by the nearest step.** Block: 127 at index 0, then 0.5, −1.5 and zeros: scale 1, so 0.5
    /// rounds away from zero to 1 and −1.5 to −2.
    #[test]
    fn a_q8_0_block_rounds_each_value_to_its_step() {
        let mut block = vec![0.0_f32; 32];
        block[0] = 127.0;
        block[1] = 0.5;
        block[2] = -1.5;
        round_trip_q8_0(&mut block).expect("one block");
        assert_eq!(&block[..3], &[127.0, 1.0, -2.0]);
        assert!(round_trip_q8_0(&mut [0.0; 31]).is_err());
        let mut zeros = vec![0.0_f32; 32];
        round_trip_q8_0(&mut zeros).expect("a zero block");
        assert!(zeros.iter().all(|value| *value == 0.0));
    }
}
