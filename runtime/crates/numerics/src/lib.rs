// =============================================================================
// File: lib.rs
// Description: Numeric primitives whose results are fixed to the bit by a project contract, so every platform and every caller computes the same value: `tenta-exp` v1, a binary64 exponential built from + − × and exact powers of two.
// Example: let w = tenta_numerics::tenta_exp(f64::from(b2)) * 8.0;
// =============================================================================
#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! **Why this crate exists.** The platform's `exp` differs between libm versions (TF-P02-080 S3
//! implementation review, LOW-3), so a value computed with it is not the same on every machine.
//! The S4 processors need `exp` for box sizes (YuNet, YOLOX), and the S4 contract fixes one
//! algorithm whose every step is an IEEE operation with a single rounding:
//! `evidence/TF-P02-080/s4-onnx-processors-readiness-20261007/processors.md` §4.1. It lives in this
//! one low crate from the start (decision S4-7), so that a later reference or kernel calls the same
//! function rather than copying its constants.
//!
//! **ADR-0002.** A reference shares no code with a kernel. `tenta-exp` is a numeric primitive like
//! IEEE `sqrt`: its result is fixed by the contract, not by this implementation, and the
//! independent oracle (`tools/s4_oracle.py`) transcribes it from the contract text. The packet's
//! review compared all 2³² binary32 inputs, widened, with a correctly rounded `exp`: at most 1 ulp,
//! and identical bits on x86_64 and on an Apple M4.
//!
//! **No standard library.** Only `+ − ×`, comparisons and bit construction are used, so the crate
//! is `no_std` and reaches any caller, an assembly emitter included.

mod functions;
pub mod nano_cache;
pub mod nvfp4;
pub use functions::*;

/// The contract version of [`tenta_exp`]. A processor that calls it carries this version in its own
/// fingerprint (processors.md §2: a version bumps on any change of behaviour).
pub const TENTA_EXP_VERSION: u32 = 1;

/// `ln(2)`, high part (fdlibm's `ln2_hi`): its low 21 bits are zero, so its significand has 32
/// bits and `k · LN2_HI` is exact for every `|k| < 2²¹`; the reduction produces `|k| ≤ 1075`.
/// (processors.md §4.1 said "low 32 bits"; the bits are `0x3FE62E42FEE00000` either way.)
const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
/// `ln(2) − LN2_HI`, rounded to binary64.
const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);
/// `1 / ln(2)`, rounded to binary64.
pub const INV_LN2: f64 = f64::from_bits(0x3FF7_1547_652B_82FE);
/// `ln(DBL_MAX)`: above it the result is `+∞`.
pub const OVERFLOW_BOUND: f64 = f64::from_bits(0x4086_2E42_FEFA_39EF);
/// `ln(2⁻¹⁰⁷⁵)`: below it the result is `+0`.
pub const UNDERFLOW_BOUND: f64 = f64::from_bits(0xC087_4910_D52D_3052);

/// `cₙ = 1/n!` rounded to binary64, for `n = 0 … 13`: the Taylor polynomial of degree 13. The
/// goldens' `exp-coeff` line holds the same 14 values; the oracle derives them from exact
/// fractions.
pub const TENTA_EXP_COEFFICIENTS: [f64; 14] = [
    f64::from_bits(0x3FF0_0000_0000_0000),
    f64::from_bits(0x3FF0_0000_0000_0000),
    f64::from_bits(0x3FE0_0000_0000_0000),
    f64::from_bits(0x3FC5_5555_5555_5555),
    f64::from_bits(0x3FA5_5555_5555_5555),
    f64::from_bits(0x3F81_1111_1111_1111),
    f64::from_bits(0x3F56_C16C_16C1_6C17),
    f64::from_bits(0x3F2A_01A0_1A01_A01A),
    f64::from_bits(0x3EFA_01A0_1A01_A01A),
    f64::from_bits(0x3EC7_1DE3_A556_C734),
    f64::from_bits(0x3E92_7E4F_B778_9F5C),
    f64::from_bits(0x3E5A_E645_67F5_44E4),
    f64::from_bits(0x3E21_EED8_EFF8_D898),
    f64::from_bits(0x3DE6_1246_13A8_6D09),
];

/// `2ᵏ` for a `k` in the normal range `[−1022, 1023]`, built from its bits: exact, with no
/// rounding and no library call. Every exponent [`tenta_exp`] passes is in that range (see its
/// scaling step).
const fn power_of_two(k: i64) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// `floor(y)` for a finite `y` with `|y| < 2⁶²`. The reduction's `y` is within `±1100`, so the
/// truncating conversion is exact and the one correction below is the whole floor.
fn floor_to_integer(y: f64) -> i64 {
    let truncated = y as i64;
    if truncated as f64 > y {
        truncated - 1
    } else {
        truncated
    }
}

/// **`tenta-exp` v1**: `eˣ` in binary64, the same bits on every IEEE platform (processors.md
/// §4.1).
///
/// 1. NaN returns its input; `x > ln(DBL_MAX)` returns `+∞`; `x < ln(2⁻¹⁰⁷⁵)` returns `+0`.
/// 2. `k = floor(x · INV_LN2 + 0.5)`.
/// 3. `r = (x − k · LN2_HI) − k · LN2_LO`.
/// 4. Horner over the 14 coefficients, from `c₁₃` down to `c₀`.
/// 5. The scaling, so that at most one multiplication rounds: for `k > 1023`,
///    `(p · 2¹⁰²³) · 2^(k − 1023)`; for `k < −1021`, `(p · 2^(k + 1000)) · 2⁻¹⁰⁰⁰`; otherwise
///    `p · 2ᵏ`. Inside the bounds of step 1, `k` lies in `[−1075, 1024]`, so every power of two
///    built here is a normal number.
///
/// Every operation is a separate IEEE operation with no fused multiply-add: Rust does not
/// contract `a * b + c` on its own.
#[must_use]
pub fn tenta_exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > OVERFLOW_BOUND {
        return f64::INFINITY;
    }
    if x < UNDERFLOW_BOUND {
        return 0.0;
    }
    let k = floor_to_integer(x * INV_LN2 + 0.5);
    let kf = k as f64;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    // Horner from c₁₃ down: the first step is 0 · r + c₁₃, which is exactly c₁₃ for the finite
    // r the reduction produces.
    let p = TENTA_EXP_COEFFICIENTS
        .iter()
        .rev()
        .fold(0.0_f64, |p, &c| p * r + c);
    if k > 1023 {
        (p * power_of_two(1023)) * power_of_two(k - 1023)
    } else if k < -1021 {
        (p * power_of_two(k + 1000)) * power_of_two(-1000)
    } else {
        p * power_of_two(k)
    }
}

/// **`tenta-exp` v1 without branches**: [`tenta_exp`]'s value, bit for bit, for every input — the
/// special cases, the reduction, the Horner steps and the three scalings computed side by side and
/// one selected, with wrapping integer steps where a discarded case would leave the range. It
/// exists so that a loop over many values compiles to vector selects (a caller's `#[inline]`
/// lane-parallel loop at a vector ISA level); `tenta_exp` stays the definition, and
/// `the_branchless_form_is_tenta_exp` holds this one to it over the goldens and a sweep of every
/// exponent.
#[must_use]
#[inline(always)]
pub fn tenta_exp_branchless(x: f64) -> f64 {
    let y = x * INV_LN2 + 0.5;
    let truncated = y as i64;
    let k = if truncated as f64 > y {
        truncated.wrapping_sub(1)
    } else {
        truncated
    };
    let kf = k as f64;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    let p = TENTA_EXP_COEFFICIENTS
        .iter()
        .rev()
        .fold(0.0_f64, |p, &c| p * r + c);
    let power = |k: i64| f64::from_bits((k.wrapping_add(1023) as u64) << 52);
    let high = (p * power(1023)) * power(k.wrapping_sub(1023));
    let low = (p * power(k.wrapping_add(1000))) * power(-1000);
    let middle = p * power(k);
    let scaled = if k > 1023 {
        high
    } else if k < -1021 {
        low
    } else {
        middle
    };
    let bounded = if x > OVERFLOW_BOUND {
        f64::INFINITY
    } else if x < UNDERFLOW_BOUND {
        0.0
    } else {
        scaled
    };
    if x.is_nan() { x } else { bounded }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The branchless form is `tenta_exp`, bit for bit**: the goldens' special values, every
    /// exponent of binary64 at many significands of both signs (NaNs, infinities, zeros,
    /// subnormals, both bounds and the scaling edges included), and two million values of the
    /// range a model's activations reach.
    ///
    /// **Mutation caught:** a scaling case selected on the wrong `k`, a bound compared the wrong
    /// way, a NaN not returned as itself, a Horner step in another order.
    #[test]
    fn the_branchless_form_is_tenta_exp() {
        let check = |x: f64| {
            assert_eq!(
                tenta_exp_branchless(x).to_bits(),
                tenta_exp(x).to_bits(),
                "x = {x:e} ({:016x})",
                x.to_bits()
            );
        };
        for (input, _) in SPECIAL {
            check(f64::from_bits(input));
        }
        for bound in [OVERFLOW_BOUND, UNDERFLOW_BOUND] {
            for step in -4_i64..=4 {
                check(f64::from_bits(bound.to_bits().wrapping_add_signed(step)));
            }
        }
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for exponent in 0_u64..2048 {
            for _ in 0..64 {
                let bits = (exponent << 52) | (next() & ((1 << 52) - 1));
                check(f64::from_bits(bits));
                check(f64::from_bits(bits | (1 << 63)));
            }
        }
        for _ in 0..2_000_000 {
            let unit = (next() >> 11) as f64 / (1_u64 << 53) as f64;
            check((unit - 0.5) * 120.0);
        }
    }

    /// The goldens' special values (`exp` lines of `s4-goldens.txt`), as literals: input bits,
    /// output bits. The full golden file, the sweep digest included, is checked again by
    /// `tenta-tensor-processors`' golden tests.
    const SPECIAL: [(u64, u64); 28] = [
        (0x0000_0000_0000_0000, 0x3FF0_0000_0000_0000),
        (0x8000_0000_0000_0000, 0x3FF0_0000_0000_0000),
        (0x3FF0_0000_0000_0000, 0x4005_BF0A_8B14_576A),
        (0xBFF0_0000_0000_0000, 0x3FD7_8B56_362C_EF38),
        (0x3FE0_0000_0000_0000, 0x3FFA_6129_8E1E_069C),
        (0x01A5_6E1F_C2F8_F359, 0x3FF0_0000_0000_0000),
        (0x81A5_6E1F_C2F8_F359, 0x3FF0_0000_0000_0000),
        (0x3C30_0000_0000_0000, 0x3FF0_0000_0000_0000),
        (0x4086_2800_0000_0000, 0x7FDD_422D_2BE5_DC9B),
        (0x4086_2E3D_70A3_D70A, 0x7FEF_E9CE_5C4C_52B4),
        (0x4086_2E42_FEFA_39EF, 0x7FEF_FFFF_FFFF_FF2A),
        (0x4086_2E42_FEFA_39F0, 0x7FF0_0000_0000_0000),
        (0xC086_2000_0000_0000, 0x0017_C8AB_2288_C9AC),
        (0xC086_8000_0000_0000, 0x0000_0009_93B4_DC95),
        (0xC087_4800_0000_0000, 0x0000_0000_0000_0001),
        (0xC087_4999_9999_999A, 0x0000_0000_0000_0000),
        (0x4056_0000_0000_0000, 0x47DF_1056_DC7B_F22D),
        (0xC056_0000_0000_0000, 0x3800_7B71_12BC_1FFE),
        (0x4025_0000_0000_0000, 0x40E1_BB70_15E8_4D3B),
        (0xC025_0000_0000_0000, 0x3EFC_DFC2_63F6_A0BA),
        (0x3FE6_2E42_FEFA_39EF, 0x4000_0000_0000_0000),
        (0x7FF0_0000_0000_0000, 0x7FF0_0000_0000_0000),
        (0xFFF0_0000_0000_0000, 0x0000_0000_0000_0000),
        (0x7FF8_0000_0000_0000, 0x7FF8_0000_0000_0000),
        (0x4008_0000_0000_0000, 0x4034_15E5_BF6F_B106),
        (0x3FC0_0000_0000_0000, 0x3FF2_2160_45B6_F5CD),
        (0x4049_0000_0000_0000, 0x4471_9103_E408_0B45),
        (0xC049_0000_0000_0000, 0x3B6D_257D_547E_083F),
    ];

    #[test]
    fn the_golden_special_values_are_what_tenta_exp_computes() {
        for (input, expected) in SPECIAL {
            let got = tenta_exp(f64::from_bits(input)).to_bits();
            assert_eq!(
                got, expected,
                "exp({input:016x}) = {got:016x}, golden {expected:016x}"
            );
        }
    }

    #[test]
    fn the_split_constant_makes_every_reduction_product_exact() {
        // LN2_HI's low 21 bits are zero (a 32-bit significand), and every k the reduction meets
        // is at most 1075 in magnitude (11 bits), so k · LN2_HI needs at most 43 bits: exact.
        assert!(LN2_HI.to_bits().trailing_zeros() >= 21);
        assert_eq!(floor_to_integer(UNDERFLOW_BOUND * INV_LN2 + 0.5), -1075);
        assert_eq!(floor_to_integer(OVERFLOW_BOUND * INV_LN2 + 0.5), 1024);
        // The two parts of ln 2 sum to ln 2 rounded to binary64.
        assert_eq!(LN2_HI + LN2_LO, core::f64::consts::LN_2);
    }

    #[test]
    fn the_floor_and_the_powers_of_two_are_exact() {
        for (y, k) in [
            (0.0, 0),
            (0.5, 0),
            (-0.5, -1),
            (-1.0, -1),
            (1074.9, 1074),
            (-1074.5, -1075),
        ] {
            assert_eq!(floor_to_integer(y), k, "floor({y})");
        }
        assert_eq!(power_of_two(0), 1.0);
        assert_eq!(power_of_two(-1022), f64::MIN_POSITIVE);
        assert_eq!(power_of_two(1023), f64::MAX / (2.0 - f64::EPSILON));
    }

    #[test]
    fn the_coefficients_are_the_reciprocal_factorials() {
        // cₙ · n! is 1 to within half an ulp of cₙ, scaled: |cₙ · n! − 1| ≤ n! · ulp(cₙ) / 2.
        let mut factorial = 1.0_f64;
        for (n, c) in TENTA_EXP_COEFFICIENTS.iter().enumerate() {
            if n > 0 {
                factorial *= n as f64;
            }
            let ulp = f64::from_bits(c.to_bits() + 1) - c;
            assert!((c * factorial - 1.0).abs() <= factorial * ulp, "c{n}");
        }
    }
}
