// =============================================================================
// File: release_nemochonk_values.rs
// Description: The values NemoChonk Nano's release leaves to be derived from its stored BF16 numbers, each the exact result rounded once to binary32 (ADR-0016 amendment of 2026-12-31).
// Example: assert_eq!(Rule::Sigmoid.value(0), Some(0.5_f32.to_bits()));
// =============================================================================

//! **Why not `f32::exp`.** A host's `exp` differs in its last bit between libraries, and rounding an `f64` result
//! again can go the wrong way: the sigmoid of `2^-23` lies `2^-75` below the middle of two binary32 numbers. Here a
//! result is an integer with 120 fraction bits and a bound on its error. Both ends of that bound must round to the same
//! number, or the value is refused.

/// How a stored number gives a value of the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rule {
    /// The number itself.
    Widen,
    /// `sigmoid(x)`: a residual read's weight.
    Sigmoid,
    /// `2 sigmoid(x)`: a residual write's weight.
    TwiceSigmoid,
    /// `1 - 0.1 sigmoid(-x)`: what a residual keeps, the diagonal of a matrix that is zero elsewhere.
    Retention,
    /// `-exp(x)`: a recurrence's decay from its logarithm.
    MinusExp,
}

const FRACTION: u32 = 120;
const ONE: u128 = 1 << FRACTION;
/// `ln 2` with [`FRACTION`] fraction bits, rounded down.
const LN_2: u128 = 0x00b1_7217_f7d1_cf79_abc9_e3b3_9803_f2f6;
/// More than any result here is off by, in units of its last fraction bit: at most 289 from `LN_2`'s rounding, one for each
/// of the series' 40 terms, and both again through one division.
const ERROR: u128 = 1 << 13;
/// Past this size of `x` every result is 0, 1, 0.9 or refused.
const LARGEST: u128 = 200 << FRACTION;

impl Rule {
    /// The binary32 bits this rule gives for the BF16 number `bits`; `None` when either is not finite.
    pub(super) fn value(self, bits: u16) -> Option<u32> {
        if bits & 0x7f80 == 0x7f80 {
            return None;
        }
        if self == Self::Widen {
            return Some(u32::from(bits) << 16);
        }
        let negative = bits >> 15 == 1;
        let size = magnitude(bits);
        // exp(-size) = part * 2^-halvings, part in [1, 2)
        let (part, halvings) = exp_minus(size);
        // 1 + exp(-size)
        let denominator = ONE + part.checked_shr(halvings).unwrap_or(0);
        let exponent = -(FRACTION as i32);
        // sigmoid(size) and sigmoid(-size)
        let above = (quotient(ONE, denominator), exponent);
        let below = (quotient(part, denominator), exponent - halvings as i32);
        let (sigmoid, opposite) = if negative {
            (below, above)
        } else {
            (above, below)
        };
        match self {
            Self::Widen => None,
            Self::Sigmoid => rounded(sigmoid.0, sigmoid.1),
            Self::TwiceSigmoid => rounded(sigmoid.0, sigmoid.1 + 1),
            Self::Retention => {
                let shift = (exponent - opposite.1) as u32;
                let forgotten = opposite.0.checked_shr(shift).unwrap_or(0) / 10;
                rounded(ONE - forgotten, exponent)
            }
            Self::MinusExp => {
                let (mantissa, exponent) = if negative {
                    (part, exponent - halvings as i32)
                } else {
                    // 1 / (part * 2^-halvings)
                    (quotient(ONE, part), exponent + halvings as i32)
                };
                Some(rounded(mantissa, exponent)? | 1 << 31)
            }
        }
    }
}

/// `|x|` with [`FRACTION`] fraction bits, at most [`LARGEST`]. A size below `2^-64` counts as zero: it moves a result by
/// less than `2^-63` of itself from its value at zero, and none of those (0.5, 1, 0.95) is that near a middle.
fn magnitude(bits: u16) -> u128 {
    let exponent = i32::from(bits >> 7 & 0xff) - 127;
    if exponent < -64 {
        return 0;
    }
    if exponent > 7 {
        return LARGEST;
    }
    // the significand has seven fraction bits
    let shift = (FRACTION as i32 - 7 + exponent) as u32;
    (u128::from(bits & 0x7f | 0x80) << shift).min(LARGEST)
}

/// `exp(-size)` as `(part, halvings)`: `part * 2^-halvings`, `part` in `[1, 2)`.
fn exp_minus(size: u128) -> (u128, u32) {
    if size == 0 {
        return (ONE, 0);
    }
    let halvings = size / LN_2 + 1;
    let rest = LN_2 - size % LN_2;
    let (mut term, mut sum) = (ONE, ONE);
    for n in 1..=40 {
        term = product(term, rest) / n;
        sum += term;
    }
    (sum, halvings as u32)
}

/// `a * b` with [`FRACTION`] fraction bits, rounded down, for factors below 4.
fn product(a: u128, b: u128) -> u128 {
    const HALF: u128 = u64::MAX as u128;
    let (a1, a0, b1, b0) = (a >> 64, a & HALF, b >> 64, b & HALF);
    let low = a0 * b0;
    let middle = a1 * b0 + (low >> 64);
    let other = a0 * b1 + (middle & HALF);
    let high = a1 * b1 + (middle >> 64) + (other >> 64);
    high << (128 - FRACTION) | (other & HALF) >> (FRACTION - 64)
}

/// `a / b` with [`FRACTION`] fraction bits, rounded down, for `a < 2 b`.
fn quotient(a: u128, b: u128) -> u128 {
    let (mut rest, mut result) = (a, 0);
    for _ in 0..=FRACTION {
        result <<= 1;
        if rest >= b {
            rest -= b;
            result |= 1;
        }
        rest <<= 1;
    }
    result
}

/// The binary32 number both ends of `mantissa +- ERROR` round to; `None` where they differ or it is infinite.
fn rounded(mantissa: u128, exponent: i32) -> Option<u32> {
    let low = nearest(mantissa - ERROR, exponent);
    (low == nearest(mantissa + ERROR, exponent) && low < 0x7f80_0000).then_some(low)
}

/// `mantissa * 2^exponent` rounded to the nearest binary32, ties to even, for a mantissa of 100 to 127 bits.
fn nearest(mantissa: u128, exponent: i32) -> u32 {
    let top = 127 - mantissa.leading_zeros() as i32 + exponent;
    // the exponent of the result's last bit: a subnormal's is fixed
    let last = (top - 23).max(-149);
    let shift = (last - exponent) as u32;
    if shift > 127 {
        return 0;
    }
    let (kept, rest) = (mantissa >> shift, mantissa & ((1 << shift) - 1));
    let half = 1 << (shift - 1);
    let up = rest > half || (rest == half && kept & 1 == 1);
    // a normal number's leading bit adds one to the exponent field, and a carry out of the significand one more
    (((last + 149) as u32) << 23) + kept as u32 + u32::from(up)
}

#[cfg(test)]
mod tests {
    use super::Rule;
    use sha2::{Digest, Sha256};

    /// **Every BF16 input of every rule gives the value an independent computation gives**: `nano_release_values.py`
    /// (`evidence/TF-P02-142`) computes them in decimal arithmetic of 200 digits and prints these digests over the
    /// results in the order of the input's bits, `ffffffff` for a refusal.
    ///
    /// **Mutation.** Compute a rule in `f64` and round it to `f32`: the digest differs.
    #[test]
    fn every_input_gives_the_correctly_rounded_value() {
        for (rule, expected) in [
            (
                Rule::Sigmoid,
                "77c373279fc4a2d28c8efe58ddabd7737630ae28c2c4b6bca48124f9abfb3d5c",
            ),
            (
                Rule::TwiceSigmoid,
                "999151f848a03c394401a72c907773e89aa61165bea1bafb5262cd41d6b98144",
            ),
            (
                Rule::Retention,
                "42ad10e581817d71a578a1eba33c0b8b9ed68da74b7888870f7d8bd1c978adc2",
            ),
            (
                Rule::MinusExp,
                "c4ee5dca0b42f496223f3e92583809c662892c5e08907e0c349f13275a824ece",
            ),
        ] {
            let mut digest = Sha256::new();
            for bits in 0..=u16::MAX {
                digest.update(rule.value(bits).unwrap_or(u32::MAX).to_le_bytes());
            }
            let digest: String = digest
                .finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(digest, expected, "{rule:?}");
        }
    }

    /// **The hard cases by name**: exact values, a value next to a middle, the smallest and the largest results.
    #[test]
    fn hard_cases_round_once() {
        let of = |rule: Rule, x: f32| {
            let bits = x.to_bits();
            assert_eq!(bits & 0xffff, 0, "a BF16 number");
            rule.value((bits >> 16) as u16)
        };
        for (rule, x, expected) in [
            (Rule::Sigmoid, 0.0, 0x3f00_0000),
            (Rule::TwiceSigmoid, -0.0, 0x3f80_0000),
            (Rule::Retention, 0.0, 0x3f73_3333),
            (Rule::MinusExp, 0.0, 0xbf80_0000),
            (Rule::Sigmoid, f32::from_bits(0x3400_0000), 0x3f00_0000),
            (Rule::Sigmoid, f32::from_bits(0xb440_0000), 0x3eff_ffff),
            (Rule::Retention, f32::from_bits(0x3540_0000), 0x3f73_3333),
            (Rule::Retention, f32::from_bits(0x3650_0000), 0x3f73_3334),
            (Rule::MinusExp, f32::from_bits(0x3380_0000), 0xbf80_0001),
            (Rule::MinusExp, f32::from_bits(0xb3c0_0000), 0xbf7f_ffff),
        ] {
            assert_eq!(of(rule, x), Some(expected), "{rule:?} of {x:e}");
        }
        assert_eq!(of(Rule::MinusExp, 89.0), None, "past binary32");
        for bits in [0x7f80, 0xff80, 0x7fc0, 0xffff, 0x7f81] {
            for rule in [
                Rule::Widen,
                Rule::Sigmoid,
                Rule::TwiceSigmoid,
                Rule::Retention,
                Rule::MinusExp,
            ] {
                assert_eq!(rule.value(bits), None);
            }
        }
        for bits in (0..=u16::MAX).filter(|bits| bits & 0x7f80 != 0x7f80) {
            let wide = f32::from_bits(Rule::Widen.value(bits).unwrap());
            assert_eq!(wide.to_bits(), crate::bf16_to_f32(bits).to_bits());
        }
    }
}
