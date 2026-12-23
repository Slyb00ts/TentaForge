// =============================================================================
// File: block_int16.rs
// Description: The one definition of `Q16B32` activations, sixteen-bit codes with a scale of their own every 32 columns, and of their product with a stored matrix row: the quantizer, the two signed bytes a device's INT8 unit reads of a code, the exact integer of a block and the sum over the blocks. Every backend's kernels are held to these bits.
// Example: let (codes, scale) = quantize_block_int16(&values); sum = block.step(&codes, scale, sum);
// =============================================================================

//! **The definition** (ADR-0050, the decode rows of NemoChonk Nano; TF-P02-142).
//!
//! *Activations*, a block of 32 columns of one row ([`quantize_block_int16`]): `m = max |x|`, `d = m / 32639`,
//! `r = 32639 / m`, each rounded once, and the codes `q = rne(x · r)`. A block below `2^-100` has the scale `+0.0` and
//! codes of zero. A block that holds a value that is not finite has the scale NaN and codes of zero.
//!
//! *Halves* ([`int16_halves`]): `q = 256 · high + low`, both signed bytes, `high = (q + 128) >> 8` and `low` in
//! `-128..=127`. `32639 = 256 · 127 + 127` is the largest code whose upper half stays in `-127..=127`.
//!
//! *Product*, a matrix row and a token row: `acc = +0.0`, then for every block of 32 columns in ascending order
//! ([`Int16Block::step`]) the exact integer `I = g0 · Σ a q + g1 · Σ a q` over its first and its last sixteen columns,
//! `a` the matrix codes and `g` the integer scales of a group (one where the type has none), and
//!
//! - `acc = fma(f32(I) · d, w, acc)`, `w` the block's FP32 scale;
//! - a type with a minimum `n` below its codes: `acc = fma(fma(f32(Σ q), -n, f32(I) · w), d, acc)`.
//!
//! Every operation rounds once, to nearest even, and keeps numbers below the normal ones. `f32(I)` is `I` rounded once.
//!
//! **The integer's width.** It runs over one block and never over a row, so a row's length bounds nothing. A half is at
//! most 128, so the integer of one half is at most `32 · |a| · |g| · 128`: `2^24` for `Q6_K`, the largest of all types
//! ([`Int16Block::HALF_MOST`]). Both halves' integers are therefore exact in FP32, and `fma(f32(I_high), 256, f32(I_low))`
//! is `f32(I)` with its one rounding: that is how a device joins them. Joined in 32 bits instead, `I` fits for every type
//! but `Q6_K`, whose `32 · 32 · 128 · 32639` needs 33.
//!
//! **No number.** A scale of NaN makes every sum over the block NaN, so a row with a value that is not finite answers
//! NaN in every column of its product, and no other row's.

/// Columns under one scale.
pub const INT16_BLOCK: usize = 32;

/// The largest code magnitude: `256 · 127 + 127`.
pub const INT16_MOST: f32 = 32_639.0;

/// A block whose largest magnitude is below this, `2^-100`, is a block of zeros.
pub const INT16_ZERO_BELOW: f32 = f32::from_bits(0x0d80_0000);

/// The codes of a block of a row and their scale.
#[must_use]
pub fn quantize_block_int16(values: &[f32; INT16_BLOCK]) -> ([i16; INT16_BLOCK], f32) {
    let most = values
        .iter()
        .fold(0_u32, |most, v| most.max(v.to_bits() & 0x7fff_ffff));
    let most = f32::from_bits(most);
    if !most.is_finite() {
        return ([0; INT16_BLOCK], f32::NAN);
    }
    if most < INT16_ZERO_BELOW {
        return ([0; INT16_BLOCK], 0.0);
    }
    let back = INT16_MOST / most;
    // |v · back| is at most 32639 and a hair, which rounds to 32639
    #[allow(clippy::cast_possible_truncation)]
    let codes = values.map(|v| (v * back).round_ties_even() as i16);
    (codes, most / INT16_MOST)
}

/// The upper and the lower signed byte of a code: `code = 256 · upper + lower`.
#[must_use]
pub fn int16_halves(code: i16) -> [i8; 2] {
    let upper = (i32::from(code) + 128) >> 8;
    let lower = i32::from(code) - 256 * upper;
    // both lie in -128..=127 for a code of at most 32639
    #[allow(clippy::cast_possible_truncation)]
    let halves = [upper as i8, lower as i8];
    halves
}

/// 32 columns of a stored matrix row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Int16Block {
    /// The matrix codes.
    pub codes: [i8; INT16_BLOCK],
    /// The integer scales of the first and the last sixteen columns, one where the type has none.
    pub groups: [i8; 2],
    /// The FP32 scale of the block.
    pub scale: f32,
    /// What a type with a minimum takes off every value.
    pub minimum: Option<f32>,
}

impl Int16Block {
    /// The most the integer of one half reaches over the stored types.
    pub const HALF_MOST: i64 = 1 << 24;

    /// The exact integer of the block with a row's codes.
    #[must_use]
    pub fn integer(&self, codes: &[i16; INT16_BLOCK]) -> i64 {
        let halves = self.codes.chunks(16).zip(codes.chunks(16));
        halves
            .zip(self.groups)
            .map(|((matrix, row), group)| {
                let dot: i64 = { matrix.iter().zip(row) }
                    .map(|(&a, &q)| i64::from(a) * i64::from(q))
                    .sum();
                i64::from(group) * dot
            })
            .sum()
    }

    /// The row's sum behind this block.
    #[must_use]
    pub fn step(&self, codes: &[i16; INT16_BLOCK], scale: f32, sum: f32) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        let integer = self.integer(codes) as f32;
        match self.minimum {
            None => (integer * scale).mul_add(self.scale, sum),
            Some(minimum) => {
                let count: i32 = codes.iter().map(|&q| i32::from(q)).sum();
                // at most 32 · 32639, which FP32 holds
                #[allow(clippy::cast_precision_loss)]
                let count = count as f32;
                count
                    .mul_add(-minimum, integer * self.scale)
                    .mul_add(scale, sum)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every code is its two halves, and the upper one never reaches -128.
    #[test]
    fn a_code_is_its_halves() {
        for code in -32_639..=32_639_i16 {
            let [upper, lower] = int16_halves(code);
            assert_eq!(256 * i32::from(upper) + i32::from(lower), i32::from(code));
            assert!(upper > -128);
        }
    }

    /// The largest value of a block takes the largest code, whatever its size.
    #[test]
    fn a_blocks_peak_takes_the_last_code() {
        for exponent in -100..128 {
            for fraction in [0, 1, 0x2a_aaaa, 0x55_5555, 0x7f_fffe, 0x7f_ffff] {
                let peak = f32::from_bits((((exponent + 127) as u32) << 23) | fraction);
                let mut values = [peak / 3.; INT16_BLOCK];
                values[7] = peak;
                values[20] = -peak;
                let (codes, scale) = quantize_block_int16(&values);
                assert_eq!((codes[7], codes[20]), (32_639, -32_639), "{peak:e}");
                assert!(codes.iter().all(|q| q.unsigned_abs() <= 32_639));
                assert!(scale.is_finite() && scale > 0.);
            }
        }
    }

    /// Blocks of nothing, of the smallest numbers and with no number.
    #[test]
    fn blocks_without_codes() {
        let none = [0; INT16_BLOCK];
        assert_eq!(quantize_block_int16(&[-0.; INT16_BLOCK]), (none, 0.));
        let small = f32::from_bits(INT16_ZERO_BELOW.to_bits() - 1);
        assert_eq!(quantize_block_int16(&[small; INT16_BLOCK]), (none, 0.));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut values = [1.; INT16_BLOCK];
            values[31] = bad;
            let (codes, scale) = quantize_block_int16(&values);
            assert_eq!(codes, none);
            assert!(scale.is_nan());
            for minimum in [None, Some(0.), Some(0.5)] {
                let block = Int16Block {
                    codes: [3; 32],
                    groups: [1; 2],
                    scale: 0.,
                    minimum,
                };
                assert!(block.step(&codes, scale, 1.).is_nan());
            }
        }
    }

    /// The integers of the halves, each exact in FP32, join to the integer rounded once: at the ends of every stored
    /// type, `Q6_K`'s among them, and over any codes.
    #[test]
    fn halves_join_with_one_rounding() {
        // the largest code of the matrix and the largest scale of a group: Q8_0, Q6_K, IQ4_XS, IQ3_XXS, IQ2_XS, Q5_K,
        // Q3_K, Q4_K, MXFP4
        let types = [
            (-128, 1),
            (-32, -128),
            (-127, 1),
            (62, 1),
            (43, 31),
            (31, 1),
            (-4, -32),
            (15, 1),
            (12, 1),
        ];
        let mut state = 1_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as i64
        };
        for (most, group) in types {
            for round in 0..4_000 {
                let ends = round % 4 == 0;
                let draw = |bound: i64, by: i64| {
                    if ends {
                        bound
                    } else {
                        by % (bound.abs() + 1) * bound.signum()
                    }
                };
                let block = Int16Block {
                    codes: std::array::from_fn(|_| draw(most, next()) as i8),
                    groups: std::array::from_fn(|_| draw(group, next()) as i8),
                    scale: 1.,
                    minimum: None,
                };
                let codes: [i16; 32] = std::array::from_fn(|_| {
                    let code = if ends {
                        -32_640 + 1 + round / 4 % 300
                    } else {
                        next() % 65_279 - 32_639
                    };
                    code as i16
                });
                let of =
                    |half: usize| block.integer(&codes.map(|q| i16::from(int16_halves(q)[half])));
                let halves = [of(0), of(1)];
                assert!(
                    halves
                        .iter()
                        .all(|half| half.abs() <= Int16Block::HALF_MOST)
                );
                let joined = (halves[0] as f32).mul_add(256., halves[1] as f32);
                assert_eq!(joined.to_bits(), (block.integer(&codes) as f32).to_bits());
            }
        }
    }
}
