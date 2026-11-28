// =============================================================================
// File: mlx.rs
// Description: The reference's own reading of MLX's affine quantization: the packed codes of a weight as one little-endian bit stream per row, and each value `scale * q + bias`, computed exactly and rounded once to f32.
// Example: let values = dequantize(&words, &scales, &biases, Affine::new(4, 64)?, rows, columns)?;
// =============================================================================

//! **Independent by construction (ADR-0002).** Nothing here is shared with the engine: the bit
//! stream, the group arithmetic and the roundings are written from MLX's published algorithm
//! (`mlx/ops.cpp`, `affine_dequantize`, at `ml-explore/mlx` `2b2bb497`) and checked against MLX's
//! own answers, recorded as evidence by `evidence/TF-P02-079/scripts/mlx_reference.py`.
//!
//! **The format.** A weight of logical shape `[rows, columns]` is stored as three tensors:
//! `weight`, `u32 [rows, columns · bits / 32]`; `scales` and `biases`, `[rows, columns / group]`
//! in the model's dtype. One row's words are one bit stream, least significant bit first, and code
//! `k` is bits `k · bits` to `k · bits + bits − 1` of it — for 3, 5 and 6 bits a code straddles
//! two words. A value is `scale · q + bias` for its group's scale and bias.
//!
//! **The arithmetic.** `scale · q` is exact in `f64` for every scale an MLX file can carry (an
//! `f32` mantissa of 24 bits times a code of at most 8). The sum with the bias is then taken
//! exactly — the `f64` sum and its error, by Knuth's two-sum — and rounded once to `f32`
//! ([`correctly_rounded_sum`]), so the value is `scale · q + bias` correctly rounded: what a fused
//! multiply-add in `f32` answers. Rounding the `f64` sum alone would round twice when the bias is
//! far smaller than the product and the sum lands on an `f32` midpoint (TF-P02-079 speed review,
//! L-2).
//! [`round_native`] answers it rounded again into the file's own dtype, and [`two_step_native`]
//! the other order MLX's kernels can take — a rounding into that dtype after the product and again
//! after the sum — so a comparison can name which one MLX computed.

use std::fmt;

/// The bit widths MLX's affine quantization has.
pub const AFFINE_BITS: [u32; 6] = [2, 3, 4, 5, 6, 8];
/// The group sizes it has.
pub const AFFINE_GROUPS: [usize; 3] = [32, 64, 128];

/// One affine quantization: bits a code, values a scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Affine {
    bits: u32,
    group: usize,
}

impl Affine {
    /// The affine quantization of `bits` a code and `group` values a scale, refused outside MLX's
    /// own values.
    pub fn new(bits: u32, group: usize) -> Result<Self, ReferenceMlxError> {
        if !AFFINE_BITS.contains(&bits) || !AFFINE_GROUPS.contains(&group) {
            return Err(ReferenceMlxError::Parameters { bits, group });
        }
        Ok(Self { bits, group })
    }

    /// **The quantization a stored weight's shapes imply for its declared width**: bits from the
    /// words a row holds, group from the scales a row holds. The shapes alone cannot answer it —
    /// four bits at group 64 and eight at group 32 store the same shapes — which is why `columns`
    /// is the model's declared width and never read off the weight.
    pub fn of_shapes(
        columns: usize,
        words: usize,
        scales: usize,
    ) -> Result<Self, ReferenceMlxError> {
        let refused = || ReferenceMlxError::Shapes {
            columns,
            words,
            scales,
        };
        if columns == 0
            || scales == 0
            || !(words * 32).is_multiple_of(columns)
            || !columns.is_multiple_of(scales)
        {
            return Err(refused());
        }
        let bits = u32::try_from(words * 32 / columns).map_err(|_| refused())?;
        Self::new(bits, columns / scales).map_err(|_| refused())
    }

    #[must_use]
    pub const fn bits(self) -> u32 {
        self.bits
    }

    #[must_use]
    pub const fn group(self) -> usize {
        self.group
    }

    /// Words one row of `columns` values packs into.
    #[must_use]
    pub const fn words_per_row(self, columns: usize) -> usize {
        columns * self.bits as usize / 32
    }
}

/// **The codes of one row**, `columns` of them, from its words read as one bit stream.
#[must_use]
pub fn unpack_row(words: &[u32], bits: u32, columns: usize) -> Vec<u32> {
    let mask = (1_u64 << bits) - 1;
    (0..columns)
        .map(|index| {
            let bit = index * bits as usize;
            let (word, shift) = (bit / 32, bit % 32);
            let low = u64::from(words[word]);
            let high = words.get(word + 1).map_or(0, |next| u64::from(*next));
            (((high << 32 | low) >> shift) & mask) as u32
        })
        .collect()
}

/// **Every value of a stored weight**, `rows · columns` of them row-major, each `scale · q +
/// bias` rounded once to `f32`.
pub fn dequantize(
    words: &[u32],
    scales: &[f32],
    biases: &[f32],
    affine: Affine,
    rows: usize,
    columns: usize,
) -> Result<Vec<f32>, ReferenceMlxError> {
    let per_row = affine.words_per_row(columns);
    let groups = columns / affine.group;
    if !columns.is_multiple_of(affine.group)
        || words.len() != rows * per_row
        || scales.len() != rows * groups
        || biases.len() != rows * groups
    {
        return Err(ReferenceMlxError::Lengths {
            rows,
            columns,
            words: words.len(),
            scales: scales.len(),
        });
    }
    let mut values = Vec::with_capacity(rows * columns);
    for row in 0..rows {
        let codes = unpack_row(
            &words[row * per_row..(row + 1) * per_row],
            affine.bits,
            columns,
        );
        for (index, code) in codes.into_iter().enumerate() {
            let group = row * groups + index / affine.group;
            let product = f64::from(code) * f64::from(scales[group]);
            values.push(correctly_rounded_sum(product, f64::from(biases[group])));
        }
    }
    Ok(values)
}

/// **`a + b` correctly rounded to `f32`**, for `f64` values whose exact sum the two-sum below
/// holds: the `f64` sum `s` and its exact error `e`; when `s` is exactly halfway between two
/// `f32` neighbours and `e` is not zero, the exact sum is on `e`'s side of the midpoint, not on it.
#[must_use]
pub fn correctly_rounded_sum(a: f64, b: f64) -> f32 {
    let sum = a + b;
    let back = sum - a;
    let error = (a - (sum - back)) + (b - back);
    let rounded = sum as f32;
    if error == 0.0 || !sum.is_finite() {
        return rounded;
    }
    let (below, above) = if f64::from(rounded) <= sum {
        (rounded, step(rounded, true))
    } else {
        (step(rounded, false), rounded)
    };
    // **An infinite neighbour stands for 2^128**, where rounding to nearest places the overflow
    // threshold: the midpoint between `f32::MAX` and infinity is `2^128 - 2^103`, and an exact sum
    // just below it is `f32::MAX`, not infinity.
    let at = |value: f32| {
        if value.is_infinite() {
            2.0_f64.powi(128).copysign(f64::from(value))
        } else {
            f64::from(value)
        }
    };
    let middle = (at(below) + at(above)) / 2.0;
    if sum != middle {
        return rounded;
    }
    if error > 0.0 { above } else { below }
}

/// The finite `f32` next to `value`, up or down (the workspace's Rust has no `next_up`).
fn step(value: f32, up: bool) -> f32 {
    if value == 0.0 {
        let smallest = f32::from_bits(1);
        return if up { smallest } else { -smallest };
    }
    let bits = value.to_bits();
    let away = (value > 0.0) == up;
    f32::from_bits(if away { bits + 1 } else { bits - 1 })
}

/// The dtype an MLX file carries its scales and biases in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleType {
    F16,
    Bf16,
    F32,
}

/// **A value rounded into the file's own dtype** (nearest, ties to even), widened back to `f32`.
#[must_use]
pub fn round_native(value: f32, dtype: ScaleType) -> f32 {
    match dtype {
        ScaleType::F32 => value,
        ScaleType::Bf16 => {
            let bits = value.to_bits();
            if value.is_nan() {
                return value;
            }
            let rounding = 0x7fff + ((bits >> 16) & 1);
            f32::from_bits((bits.wrapping_add(rounding)) & 0xffff_0000)
        }
        ScaleType::F16 => half_to_f32(f32_to_half(value)),
    }
}

/// **`scale · q + bias` rounded into the file's dtype after the product and again after the
/// sum**: the other order a kernel computing in that dtype can take.
#[must_use]
pub fn two_step_native(code: u32, scale: f32, bias: f32, dtype: ScaleType) -> f32 {
    let product = round_native((f64::from(code) * f64::from(scale)) as f32, dtype);
    round_native((f64::from(product) + f64::from(bias)) as f32, dtype)
}

/// `f32` to IEEE half, nearest with ties to even, overflow to infinity.
#[must_use]
pub fn f32_to_half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let half_mantissa = mantissa >> 13;
        let rest = mantissa & 0x1fff;
        let mut half = u32::from(sign) | (((unbiased + 15) as u32) << 10) | half_mantissa;
        if rest > 0x1000 || (rest == 0x1000 && half_mantissa & 1 == 1) {
            half += 1;
        }
        return half as u16;
    }
    if unbiased < -25 {
        return sign;
    }
    let full = mantissa | 0x0080_0000;
    let shift = (-14 - unbiased + 13) as u32;
    let half_mantissa = full >> shift;
    let rest = full & ((1 << shift) - 1);
    let middle = 1 << (shift - 1);
    let mut half = u32::from(sign) | half_mantissa;
    if rest > middle || (rest == middle && half_mantissa & 1 == 1) {
        half += 1;
    }
    half as u16
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let fraction = f32::from(bits & 0x3ff);
    match exponent {
        0 => sign * fraction * 2.0_f32.powi(-24),
        31 if fraction == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + fraction / 1024.0) * 2.0_f32.powi(exponent - 15),
    }
}

/// Why an MLX weight was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReferenceMlxError {
    Parameters {
        bits: u32,
        group: usize,
    },
    Shapes {
        columns: usize,
        words: usize,
        scales: usize,
    },
    Lengths {
        rows: usize,
        columns: usize,
        words: usize,
        scales: usize,
    },
}

impl fmt::Display for ReferenceMlxError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parameters { bits, group } => write!(
                formatter,
                "an affine quantization of {bits} bits at group {group}, which MLX does not have"
            ),
            Self::Shapes {
                columns,
                words,
                scales,
            } => write!(
                formatter,
                "a weight of {columns} columns stored as {words} words and {scales} scales a row \
                 implies no affine quantization MLX has"
            ),
            Self::Lengths {
                rows,
                columns,
                words,
                scales,
            } => write!(
                formatter,
                "{words} words and {scales} scales do not hold {rows} rows of {columns}"
            ),
        }
    }
}

impl std::error::Error for ReferenceMlxError {}

#[cfg(test)]
mod tests {
    use super::{Affine, ScaleType, dequantize, round_native, two_step_native, unpack_row};

    /// Packs codes LSB first into one bit stream, the way MLX's `affine_quantize` lays a row.
    fn pack(codes: &[u32], bits: u32) -> Vec<u32> {
        let mut words = vec![0_u32; codes.len() * bits as usize / 32];
        for (index, code) in codes.iter().enumerate() {
            let bit = index * bits as usize;
            let wide = u64::from(*code) << (bit % 32);
            words[bit / 32] |= wide as u32;
            if let Some(next) = words.get_mut(bit / 32 + 1) {
                *next |= (wide >> 32) as u32;
            }
        }
        words
    }

    /// **Every bit width unpacks what it packed, straddling words where it must** (3, 5 and 6
    /// bits), and the values are `scale · q + bias` per group. The codes walk every value a code
    /// can take.
    ///
    /// Mutation caught: reading a code from its word's high end, losing the straddled bits, or
    /// taking the next group's scale one value early.
    #[test]
    fn every_width_unpacks_the_stream_it_packed() {
        for bits in [2_u32, 3, 4, 5, 6, 8] {
            let columns = 256;
            let codes: Vec<u32> = (0..columns as u32)
                .map(|i| (i * 7 + 3) % (1 << bits))
                .collect();
            let words = pack(&codes, bits);
            assert_eq!(unpack_row(&words, bits, columns), codes, "{bits} bits");
            let affine = Affine::new(bits, 64).expect("an affine quantization");
            let (scales, biases) = ([0.5_f32, 0.25, 2.0, -1.0], [1.0_f32, -3.0, 0.0, 0.5]);
            let values = dequantize(&words, &scales, &biases, affine, 1, columns).expect("one row");
            for (index, value) in values.iter().enumerate() {
                let group = index / 64;
                assert_eq!(
                    *value,
                    codes[index] as f32 * scales[group] + biases[group],
                    "{bits} bits, value {index}"
                );
            }
        }
    }

    /// The bit order of the first word of a four-bit row, written by hand: code `k` sits at bit
    /// `4k`, so `0x76543210` holds the codes 0 to 7 in order.
    #[test]
    fn four_bit_codes_start_at_the_low_nibble() {
        assert_eq!(
            unpack_row(&[0x7654_3210], 4, 8),
            vec![0, 1, 2, 3, 4, 5, 6, 7]
        );
        // three bits: 0b101_011 is codes 3 then 5
        assert_eq!(unpack_row(&[0b101_011, 0, 0], 3, 2), vec![3, 5]);
    }

    /// **Bits and group come from the declared width**: Qwen3-0.6B's 1024-wide rows at four bits
    /// and group 64 are 128 words and 16 scales; the same shapes over a declared 2048 would be two
    /// bits at group 128. A width the shapes cannot hold is refused.
    #[test]
    fn the_quantization_is_read_off_the_declared_width() {
        assert_eq!(
            Affine::of_shapes(1024, 128, 16),
            Ok(Affine::new(4, 64).unwrap())
        );
        assert_eq!(
            Affine::of_shapes(2048, 128, 16),
            Ok(Affine::new(2, 128).unwrap())
        );
        assert_eq!(
            Affine::of_shapes(1024, 96, 16),
            Ok(Affine::new(3, 64).unwrap())
        );
        assert!(Affine::of_shapes(1000, 128, 16).is_err());
        assert!(Affine::of_shapes(1024, 128, 256).is_err(), "group 4");
        assert!(Affine::new(7, 64).is_err());
    }

    /// **A sum on an `f32` midpoint is rounded by its exact value, not twice** (review L-2):
    /// `1 + 2^-24` is the midpoint of 1 and its successor; an `f64` addend that lands the `f64` sum
    /// on it while the exact sum lies just above must round up, where `f64`-then-`f32` rounds down.
    #[test]
    fn a_sum_on_a_midpoint_is_rounded_by_its_exact_value() {
        use super::correctly_rounded_sum;
        let midpoint = 1.0 + 2.0_f64.powi(-24);
        let tiny = 2.0_f64.powi(-80);
        assert_eq!((midpoint + tiny) as f32, 1.0, "f64 then f32 rounds twice");
        assert_eq!(
            correctly_rounded_sum(midpoint, tiny),
            f32::from_bits(1.0_f32.to_bits() + 1)
        );
        assert_eq!(correctly_rounded_sum(midpoint, -tiny), 1.0);
        assert_eq!(correctly_rounded_sum(1.5, 0.25), 1.75);
        // The overflow threshold `2^128 - 2^103`, approached from either side: just below it is
        // `f32::MAX`, on it or above it is infinity; and the same, negated.
        let threshold = 2.0_f64.powi(128) - 2.0_f64.powi(103);
        let below = 2.0_f64.powi(-149);
        assert_eq!(correctly_rounded_sum(threshold, -below), f32::MAX);
        assert_eq!(correctly_rounded_sum(threshold, 0.0), f32::INFINITY);
        assert_eq!(correctly_rounded_sum(threshold, below), f32::INFINITY);
        assert_eq!(correctly_rounded_sum(-threshold, below), -f32::MAX);
        assert_eq!(correctly_rounded_sum(-threshold, -below), f32::NEG_INFINITY);
    }

    /// The two native roundings: a value exactly between two BF16 neighbours goes to the even one,
    /// and the two-step order rounds the product first.
    #[test]
    fn native_roundings_go_to_even() {
        let between = f32::from_bits(0x3f80_8000); // 1 + 2^-8, halfway between 1.0 and 1.0078125
        assert_eq!(round_native(between, ScaleType::Bf16), 1.0);
        assert_eq!(round_native(1.000_976_6, ScaleType::F16), 1.000_976_6);
        assert_eq!(round_native(1.000_488_3, ScaleType::F16), 1.0);
        assert_eq!(
            two_step_native(3, 0.1, 0.0, ScaleType::F32),
            (3.0_f64 * f64::from(0.1_f32)) as f32
        );
    }
}
