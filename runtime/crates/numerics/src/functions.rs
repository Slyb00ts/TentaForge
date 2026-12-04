// =============================================================================
// File: functions.rs
// Description: `tenta-erf` v2 (binary32, two polynomials) and `tenta-tanh`, `tenta-sin`, `tenta-cos` and `tenta-softplus` v1 (binary64 from + - * /, comparisons, bit construction and `tenta-exp`), so every platform, the CPU oracle and the PTX kernels compute the same bits.
// Example: let y = tenta_numerics::tenta_erf_f32(x);
// =============================================================================

//! **The transcendental functions of the Supertonic-3 graphs** (ADR-0045 amendment of 2026-11-01, profile version 6).
//!
//! Like [`crate::tenta_exp`], each is a pinned algorithm whose every step is one IEEE operation, so the result is the contract's and not the
//! platform's. A binary32 operator widens its input, calls the function and rounds **once** to binary32. The CPU oracle calls these; the PTX
//! kernels transcribe them step for step with the same coefficients (embedded from the constants below) and `div.rn.f64`, `mul.rn.f64`,
//! `add.rn.f64`, never a fused multiply-add. Their accuracy against the true function is measured in the evidence; their definition is
//! these steps.

use crate::{TENTA_EXP_VERSION, tenta_exp};

/// The contract version of every function of this module (they change together or not at all).
pub const TENTA_FUNCTIONS_VERSION: u32 = 1;

/// The contract version of `tenta-erf`: 2 since the owner's decision of 2026-11-02 (the binary64 series of version 1, which the 4090 ran at a sixty-fourth of its
/// rate, is gone; there is no compatibility path).
pub const TENTA_ERF_VERSION: u32 = 2;
/// `erf` is `+-1` from here (binary32 bits of 3.92): `1 - erf(3.92)` is below half an ulp of 1.
pub const ERF_SATURATION_BITS: u32 = 0x407A_E148;
/// The binary32 bits of the coefficients of the polynomial for `|x| < 1`, constant term first: `erf(x) / x` in `t = 2 x^2 - 1`.
pub const ERF_NEAR_BITS: [u32; 10] = [
    0x3F77_28F6,
    0xBE0F_E8B1,
    0x3CA2_A1B4,
    0xBB15_C816,
    0x3964_1552,
    0xB793_1CC9,
    0x35A4_326C,
    0xB3A1_4F68,
    0x318E_34B9,
    0xAF60_50A4,
];
/// The binary32 bits of `2 / (3.92 - 1)` and `(1 + 3.92) / (3.92 - 1)`, the scale and shift of `t = a * scale - shift` for `1 <= |x| < 3.92`.
pub const ERF_FAR_SCALE_BITS: u32 = 0x3F2F_57AC;
/// See [`ERF_FAR_SCALE_BITS`].
pub const ERF_FAR_SHIFT_BITS: u32 = 0x3FD7_ABD6;
/// The binary32 bits of the coefficients of the polynomial for `1 <= |x| < 3.92`, constant term first: `erf(x)` in `t`.
pub const ERF_FAR_BITS: [u32; 15] = [
    0x3F7F_DF03,
    0x3B7E_27E8,
    0xBC64_3668,
    0x3CFA_AC72,
    0xBD38_8367,
    0x3D38_C34D,
    0xBCE9_0C2B,
    0x3BD4_B623,
    0x3BF0_D391,
    0xBC13_DC7B,
    0x3B5A_7FFC,
    0x3ACF_644C,
    0xBAD4_CBBE,
    0x3774_7A27,
    0x3964_B69F,
];

/// Horner's rule in binary32, highest coefficient first: `acc = acc * t`, then `acc = acc + c`, each rounded on its own (never fused).
fn horner_f32(coefficients: &[u32], t: f32) -> f32 {
    let mut rest = coefficients.iter().rev();
    let mut acc = rest.next().map_or(0.0, |bits| f32::from_bits(*bits));
    for bits in rest {
        acc *= t;
        acc += f32::from_bits(*bits);
    }
    acc
}

/// **`tenta-erf` v2** `erf(x)` in binary32, every step one IEEE binary32 operation (no fused multiply-add), so the CPU oracle and the PTX kernels give the same bits.
///
/// 1. NaN returns its input. `a = |x|` (the sign bit cleared); `a >= 3.92` gives 1.
/// 2. `a < 1`: `z = a * a`, `t = z * 2 - 1` (the product exact, the difference rounded), `y = a * horner(`[`ERF_NEAR_BITS`]`, t)`.
/// 3. Otherwise `t = a * scale - shift` ([`ERF_FAR_SCALE_BITS`], [`ERF_FAR_SHIFT_BITS`]), `y = min(horner(`[`ERF_FAR_BITS`]`, t), 1)`.
/// 4. The sign of `x` is put back on `y` (a zero keeps its sign).
///
/// The coefficients are minimax fits (the near one to a relative error of 2.3e-14, the far one to an absolute error of 6.6e-9) rounded to binary32. Measured against
/// the true function over every binary32 input in the evidence: at most 2 ulp, 0.4 on average.
#[must_use]
pub fn tenta_erf_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000;
    let a = f32::from_bits(bits & 0x7FFF_FFFF);
    let y = if a >= f32::from_bits(ERF_SATURATION_BITS) {
        1.0
    } else if a < 1.0 {
        let z = a * a;
        let t = z * 2.0 - 1.0;
        a * horner_f32(&ERF_NEAR_BITS, t)
    } else {
        let t = a * f32::from_bits(ERF_FAR_SCALE_BITS) - f32::from_bits(ERF_FAR_SHIFT_BITS);
        let y = horner_f32(&ERF_FAR_BITS, t);
        if y > 1.0 { 1.0 } else { y }
    };
    f32::from_bits(y.to_bits() | sign)
}

/// `tanh` is `+-1` from here: `1 - tanh(20)` is `8.5e-18`.
pub const TANH_SATURATION: f64 = 20.0;
/// Below this magnitude the odd Taylor series is used (above it, the exponential form loses at most 16 bits of the result's 53).
pub const TANH_SERIES_BOUND: f64 = 0.0625;
/// The Taylor coefficients of `tanh(x) / x` in `x^2`, from `x^0` to `x^7`: `1, -1/3, 2/15, -17/315, 62/2835, -1382/155925, 21844/6081075,
/// -929569/638512875`, each one binary64 division of the two integers.
pub const TENTA_TANH_COEFFICIENTS: [f64; 8] = [
    1.0,
    -1.0 / 3.0,
    2.0 / 15.0,
    -17.0 / 315.0,
    62.0 / 2835.0,
    -1382.0 / 155_925.0,
    21_844.0 / 6_081_075.0,
    -929_569.0 / 638_512_875.0,
];

/// **`tenta-tanh` v1** `tanh(x)` in binary64.
///
/// 1. NaN returns its input; `|x| >= 20` returns `+-1`.
/// 2. `a = |x|`. For `a < 0.0625`: `y = x * P(x * x)` with `P` the Horner polynomial of [`TENTA_TANH_COEFFICIENTS`] (highest first,
///    starting from 0): `y` keeps the sign of `x`, zero included.
/// 3. Otherwise `e = tenta_exp(2 * a)`, `y = 1 - 2 / (e + 1)`, with the sign of `x`.
#[must_use]
pub fn tenta_tanh(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let a = if x < 0.0 { -x } else { x };
    if a >= TANH_SATURATION {
        return if x < 0.0 { -1.0 } else { 1.0 };
    }
    if a < TANH_SERIES_BOUND {
        let q = x * x;
        let p = TENTA_TANH_COEFFICIENTS
            .iter()
            .rev()
            .fold(0.0_f64, |p, &c| p * q + c);
        return x * p;
    }
    let e = tenta_exp(2.0 * a);
    let y = 1.0 - 2.0 / (e + 1.0);
    if x < 0.0 { -y } else { y }
}

/// `pi / 2`, three parts of 33 bits each (fdlibm's `pio2_1`, `pio2_2`, `pio2_3`): `k * part` is exact for `|k| < 2^20`.
pub const PIO2_1: f64 = f64::from_bits(0x3FF9_21FB_5440_0000);
/// See [`PIO2_1`].
pub const PIO2_2: f64 = f64::from_bits(0x3DD0_B461_1A60_0000);
/// See [`PIO2_1`].
pub const PIO2_3: f64 = f64::from_bits(0x3BA3_198A_2E00_0000);
/// `2 / pi` rounded to binary64.
pub const TWO_OVER_PI: f64 = f64::from_bits(0x3FE4_5F30_6DC9_C883);
/// `sin` and `cos` return NaN from here: the reduction is defined for `|x| < 2^40`.
pub const TRIG_LIMIT: f64 = f64::from_bits(0x4270_0000_0000_0000);

/// The Taylor coefficients of `sin(r) / r` in `r^2`, `x^0` to `x^9`: `(-1)^n / (2n + 1)!`, each one binary64 division of the signed integers.
pub const TENTA_SIN_COEFFICIENTS: [f64; 10] = [
    1.0,
    -1.0 / 6.0,
    1.0 / 120.0,
    -1.0 / 5_040.0,
    1.0 / 362_880.0,
    -1.0 / 39_916_800.0,
    1.0 / 6_227_020_800.0,
    -1.0 / 1_307_674_368_000.0,
    1.0 / 355_687_428_096_000.0,
    -1.0 / 121_645_100_408_832_000.0,
];

/// The Taylor coefficients of `cos(r)` in `r^2`, `x^0` to `x^9`: `(-1)^n / (2n)!`.
pub const TENTA_COS_COEFFICIENTS: [f64; 10] = [
    1.0,
    -1.0 / 2.0,
    1.0 / 24.0,
    -1.0 / 720.0,
    1.0 / 40_320.0,
    -1.0 / 3_628_800.0,
    1.0 / 479_001_600.0,
    -1.0 / 87_178_291_200.0,
    1.0 / 20_922_789_888_000.0,
    -1.0 / 6_402_373_705_728_000.0,
];

/// The quadrant `k = floor(x * (2/pi) + 0.5)` and the reduced argument `r = ((x - k * pio2_1) - k * pio2_2) - k * pio2_3`, `|r| <= pi/4 + 2^-30`.
fn reduce(x: f64) -> (i64, f64) {
    let y = x * TWO_OVER_PI + 0.5;
    let truncated = y as i64;
    let k = if truncated as f64 > y {
        truncated - 1
    } else {
        truncated
    };
    let kf = k as f64;
    let r = ((x - kf * PIO2_1) - kf * PIO2_2) - kf * PIO2_3;
    (k, r)
}

fn horner(coefficients: &[f64; 10], q: f64) -> f64 {
    coefficients.iter().rev().fold(0.0_f64, |p, &c| p * q + c)
}

/// `sin(r)` on the reduced argument: `r * P(r * r)`.
fn sin_poly(r: f64) -> f64 {
    r * horner(&TENTA_SIN_COEFFICIENTS, r * r)
}

/// `cos(r)` on the reduced argument: `P(r * r)`.
fn cos_poly(r: f64) -> f64 {
    horner(&TENTA_COS_COEFFICIENTS, r * r)
}

/// **`tenta-sin` v1** `sin(x)` in binary64 (`x` in radians).
///
/// 1. NaN and infinities return NaN; `|x| >= 2^40` returns NaN (outside the definition). `sin(+-0) = +-0`.
/// 2. `(k, r)` by the reduction above; the quadrant is `k mod 4` taken as the two low bits of the two's complement integer:
///    0: `sin(r)`, 1: `cos(r)`, 2: `-sin(r)`, 3: `-cos(r)`; each is the Horner polynomial of the Taylor coefficients above.
#[must_use]
pub fn tenta_sin(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() || x >= TRIG_LIMIT || x <= -TRIG_LIMIT {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let (k, r) = reduce(x);
    match k & 3 {
        0 => sin_poly(r),
        1 => cos_poly(r),
        2 => -sin_poly(r),
        _ => -cos_poly(r),
    }
}

/// **`tenta-cos` v1** `cos(x)` in binary64: the quadrants 0 to 3 give `cos(r)`, `-sin(r)`, `-cos(r)`, `sin(r)`. NaN, infinities and `|x| >= 2^40` return NaN.
#[must_use]
pub fn tenta_cos(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() || x >= TRIG_LIMIT || x <= -TRIG_LIMIT {
        return f64::NAN;
    }
    let (k, r) = reduce(x);
    match k & 3 {
        0 => cos_poly(r),
        1 => -sin_poly(r),
        2 => -cos_poly(r),
        _ => sin_poly(r),
    }
}

/// Below this `|x|` [`tenta_sin_cos`] is `(x, 1)`: `2^-27`.
pub const SIN_COS_FIRST_TERM: f64 = f64::from_bits(0x3E40_0000_0000_0000);

/// **`tenta-sin` v1 and `tenta-cos` v1 of one `x`**, `(sin, cos)`: the bits of [`tenta_sin`] and [`tenta_cos`], from
/// one reduction and both polynomials, the quadrant picked without a branch, and `(x, 1)` below
/// [`SIN_COS_FIRST_TERM`]. Gemma 4's rotary table (half its full layers' pairs turn by about `10^-30`) is computed in
/// 0.37 of the time the two functions took (2026-12-03, 2,048 positions of E2B's frequencies on the AMD host: 4.7
/// against 12.6 ms): the quadrant varies from value to value, so their branches on it were mispredicted.
#[must_use]
pub fn tenta_sin_cos(x: f64) -> (f64, f64) {
    if x.is_nan() || x.is_infinite() || x >= TRIG_LIMIT || x <= -TRIG_LIMIT {
        return (f64::NAN, f64::NAN);
    }
    // below 2^-27 the reduction leaves r = x and both polynomials end at their first coefficient: every Horner step
    // adds a term under half an ulp of the coefficient it meets (r^2 < 2^-54), so sin(x) = x * 1 and cos(x) = 1
    if x.abs() < SIN_COS_FIRST_TERM {
        return (x, 1.0);
    }
    let (k, r) = reduce(x);
    let (sine, cosine) = (sin_poly(r), cos_poly(r));
    // quadrant 0: (s, c), 1: (c, -s), 2: (-s, -c), 3: (-c, s); a negation is the sign bit's flip
    let swap = k & 1 != 0;
    let (low, high) = (
        if swap { cosine } else { sine },
        if swap { sine } else { cosine },
    );
    let sign = |negated: bool| u64::from(negated) << 63;
    let sin = f64::from_bits(low.to_bits() ^ sign(k & 2 != 0));
    let cos = f64::from_bits(high.to_bits() ^ sign((k + 1) & 2 != 0));
    // sin(+-0) = +-0 (the polynomial gives it too: r = x and r * 1 = r)
    (if x == 0.0 { x } else { sin }, cos)
}

/// `softplus(x) = x` from here: `ln(1 + e^x) - x = e^-x` is below `2^-53 x`.
pub const SOFTPLUS_LINEAR: f64 = 38.0;
/// `softplus(x) = e^x` below here (`ln(1 + y) = y` to binary64 for `y < 2^-53`... with margin).
pub const SOFTPLUS_TINY: f64 = -40.0;
/// Below this `y = e^x` the series `ln(1 + y)` is used.
pub const LN1P_SERIES_BOUND: f64 = 0.0625;
/// `ln(1 + y) / y` in `y`, `x^0` to `x^15`: `(-1)^n / (n + 1)`, each one binary64 division.
pub const TENTA_LN1P_COEFFICIENTS: [f64; 16] = [
    1.0,
    -1.0 / 2.0,
    1.0 / 3.0,
    -1.0 / 4.0,
    1.0 / 5.0,
    -1.0 / 6.0,
    1.0 / 7.0,
    -1.0 / 8.0,
    1.0 / 9.0,
    -1.0 / 10.0,
    1.0 / 11.0,
    -1.0 / 12.0,
    1.0 / 13.0,
    -1.0 / 14.0,
    1.0 / 15.0,
    -1.0 / 16.0,
];
/// `ln(m) = 2 s P(s * s)`, `s = (m - 1) / (m + 1)`: the coefficients `1 / (2n + 1)`, `n = 0 .. 11`.
pub const TENTA_LN_COEFFICIENTS: [f64; 12] = [
    1.0,
    1.0 / 3.0,
    1.0 / 5.0,
    1.0 / 7.0,
    1.0 / 9.0,
    1.0 / 11.0,
    1.0 / 13.0,
    1.0 / 15.0,
    1.0 / 17.0,
    1.0 / 19.0,
    1.0 / 21.0,
    1.0 / 23.0,
];
/// `sqrt(2)` rounded to binary64, the split of the mantissa range.
pub const SQRT_2: f64 = f64::from_bits(0x3FF6_A09E_667F_3BCD);
/// `ln 2`, high and low parts (the parts of [`crate::tenta_exp`]).
pub const LN2_HI_PART: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
/// See [`LN2_HI_PART`].
pub const LN2_LO_PART: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);

/// `ln(u)` for a normal `u > 0`, `u = m * 2^(e - lowered)` with `m` in `[sqrt(2)/2, sqrt(2))`, `s = (m - 1) / (m + 1)`,
/// `ln m = 2 * s * P(s * s)` over the first `terms` coefficients, `ln u = e * LN2_HI + (e * LN2_LO + ln m)`.
fn ln_of_normal(u: f64, lowered: i64, terms: usize) -> f64 {
    let bits = u.to_bits();
    let mut exponent = ((bits >> 52) & 0x7FF) as i64 - 1023 - lowered;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if m > SQRT_2 {
        m *= 0.5;
        exponent += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let q = s * s;
    let p = TENTA_LN_COEFFICIENTS
        .iter()
        .take(terms)
        .rev()
        .fold(0.0_f64, |p, &c| p * q + c);
    let ln_m = (2.0 * s) * p;
    let e = exponent as f64;
    (e * LN2_HI_PART) + ((e * LN2_LO_PART) + ln_m)
}

/// `1 / ln(10)` rounded to binary64: `log10(x) = ln(x) * LOG10_E`.
pub const LOG10_E: f64 = f64::from_bits(0x3FDB_CB7B_1526_E50E);
/// `2^54`, exact: a subnormal binary64 is scaled by it into the normal range.
const TWO_POW_54: f64 = f64::from_bits(0x4350_0000_0000_0000);
/// The terms of the series of [`tenta_log10_f32`]: its remainder, `s^14 / 15` with `s^2 <= 0.0295`, is below `1.3e-12` of the sum, far under a binary32 ulp.
const LOG10_F32_TERMS: usize = 7;

/// **`tenta-ln` v1** `ln(x)` in binary64, every step one IEEE operation, so the result is the contract's and not the platform's `libm`'s.
///
/// 1. NaN and `x < 0` return NaN; `+-0` returns `-inf`; `+inf` returns `+inf`. A subnormal `x` is multiplied by `2^54` (exact) and its exponent lowered by 54.
/// 2. `x = m * 2^e` with `m` in `[sqrt(2)/2, sqrt(2))`, `s = (m - 1) / (m + 1)`, `ln m = 2 s P(s * s)` with the Horner polynomial of [`TENTA_LN_COEFFICIENTS`],
///    `ln x = e * LN2_HI + (e * LN2_LO + ln m)`. Never a fused multiply-add.
#[must_use]
pub fn tenta_ln(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return x;
    }
    if x < f64::MIN_POSITIVE {
        return ln_of_normal(x * TWO_POW_54, 54, TENTA_LN_COEFFICIENTS.len());
    }
    ln_of_normal(x, 0, TENTA_LN_COEFFICIENTS.len())
}

/// **`tenta-log10-f32` v1** `log10(x)` in binary32 for the log-mel front end, rounded once from binary64.
///
/// 1. NaN and `x < 0` return NaN; `+-0` returns `-inf`; `+inf` returns `+inf`.
/// 2. `u = x` widened (a binary32 subnormal is a normal binary64): `ln u` as in [`tenta_ln`] with the series cut after [`LOG10_F32_TERMS`] terms,
///    `y = ln u * LOG10_E` in binary64, and the one rounding to binary32. `x = 1` gives `+0`.
#[must_use]
pub fn tenta_log10_f32(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return x;
    }
    (ln_of_normal(f64::from(x), 0, LOG10_F32_TERMS) * LOG10_E) as f32
}

/// **`tenta-softplus` v1** `ln(1 + e^x)` in binary64.
///
/// 1. NaN returns its input; `x >= 38` returns `x`; `x <= -40` returns `tenta_exp(x)`.
/// 2. `y = tenta_exp(x)`. For `y < 0.0625`: `y * P(y)` with the Horner polynomial of [`TENTA_LN1P_COEFFICIENTS`].
/// 3. Otherwise `ln(1 + y)` by the mantissa split above.
#[must_use]
pub fn tenta_softplus(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x >= SOFTPLUS_LINEAR {
        return x;
    }
    if x <= SOFTPLUS_TINY {
        return tenta_exp(x);
    }
    let y = tenta_exp(x);
    if y < LN1P_SERIES_BOUND {
        let p = TENTA_LN1P_COEFFICIENTS
            .iter()
            .rev()
            .fold(0.0_f64, |p, &c| p * y + c);
        return y * p;
    }
    ln_of_normal(1.0 + y, 0, TENTA_LN_COEFFICIENTS.len())
}

/// The contract version of `tenta-tanh-f32`: 1 since 2026-12-04 (ABI 71's soft-cap, the coordinator's word).
pub const TENTA_TANH_F32_VERSION: u32 = 1;
/// Below this magnitude (binary32 bits of `2^-12`) `tanh(a)` rounds to `a`.
pub const TANH_F32_SMALL_BITS: u32 = 0x3980_0000;
/// From this magnitude (binary32 bits of 0.625) the far form `1 - 2 / (exp(2a) + 1)` is taken.
pub const TANH_F32_NEAR_BITS: u32 = 0x3F20_0000;
/// From this magnitude (binary32 bits of 9.5) `tanh` is 1: `1 - tanh(9.5)` is under a quarter ulp of 1.
pub const TANH_F32_SATURATION_BITS: u32 = 0x4118_0000;
/// The binary32 bits of `P(z)`, constant term first: `tanh(a) = a + (a z) P(z)`, `z = a^2`, for `a < 0.625`.
pub const TANH_F32_NEAR_COEFFICIENTS: [u32; 6] = [
    0xBEAA_AAAB,
    0x3E08_8874,
    0xBD5D_043C,
    0x3CB2_5297,
    0xBC08_A8A2,
    0x3B16_0F69,
];
/// The binary32 bits of `Q(r)`, constant term first: `exp(r) = 1 + (r + r^2 Q(r))` for `|r| <= ln 2 / 2`.
pub const TANH_F32_EXP_COEFFICIENTS: [u32; 5] = [
    0x3F00_0000,
    0x3E2A_AA6F,
    0x3D2A_AAF5,
    0x3C09_057E,
    0x3AB6_1BF5,
];
/// The binary32 bits of `1 / ln 2`, of `ln 2`'s high part (nine trailing zero bits, so `k * hi` is exact for every
/// `k` the far form reaches) and of its low part `ln 2 - hi`.
pub const TANH_F32_INV_LN2_BITS: u32 = 0x3FB8_AA3B;
/// See [`TANH_F32_INV_LN2_BITS`].
pub const TANH_F32_LN2_HI_BITS: u32 = 0x3F31_7200;
/// See [`TANH_F32_INV_LN2_BITS`].
pub const TANH_F32_LN2_LO_BITS: u32 = 0x35BF_BE8E;
/// `1.5 * 2^23`: a binary32 below `2^22` added to it and taken away is rounded to an integer, ties to even.
const ROUNDING_SHIFT: f32 = 12_582_912.0;

/// **`tenta-tanh-f32` v1** `tanh(t)` in binary32, every step one IEEE binary32 addition, subtraction, product or
/// quotient rounded to nearest (no fused multiply-add), so the host, the card and every SIMD width give the same bits.
///
/// 1. NaN returns its input. `a = |t|` (the sign bit cleared).
/// 2. `a <` [`TANH_F32_SMALL_BITS`]: `y = a`. `a >=` [`TANH_F32_SATURATION_BITS`]: `y = 1`.
/// 3. `a <` [`TANH_F32_NEAR_BITS`]: `z = a * a`, `p = horner(`[`TANH_F32_NEAR_COEFFICIENTS`]`, z)`, `w = a * z`,
///    `y = a + w * p`.
/// 4. Otherwise `u = a + a`, `h = u * inv_ln2`, `k = (h + 1.5 * 2^23) - 1.5 * 2^23` (to the nearest integer, ties
///    to even), `r = (u - k * hi) - k * lo`, `s = r * r`,
///    `q = horner(`[`TANH_F32_EXP_COEFFICIENTS`]`, r)`, `e = (1 + (r + s * q)) * 2^k` (an exact power of two), and
///    `y = 1 - 2 / (e + 1)`.
/// 5. The sign of `t` is put back on `y`.
///
/// Horner's rule is `acc = acc * x`, then `acc = acc + c`, each rounded on its own, from the highest coefficient. Measured
/// against the binary64 `tanh` over every binary32 input in `[0, 9.5]`: at most 1.34 ulp, 0.03 on average.
#[must_use]
pub fn tenta_tanh_f32(t: f32) -> f32 {
    if t.is_nan() {
        return t;
    }
    let a = f32::from_bits(t.to_bits() & 0x7FFF_FFFF);
    let y = if a < f32::from_bits(TANH_F32_SMALL_BITS) {
        a
    } else if a >= f32::from_bits(TANH_F32_SATURATION_BITS) {
        1.0
    } else if a < f32::from_bits(TANH_F32_NEAR_BITS) {
        let z = a * a;
        let p = horner_f32(&TANH_F32_NEAR_COEFFICIENTS, z);
        let w = a * z;
        a + w * p
    } else {
        let u = a + a;
        // round to the nearest integer, ties to even: `h` is below 28, so adding and taking away `1.5 * 2^23` is exact
        // but for that rounding (the card's `v_rndne_f32` answers the same)
        let h = u * f32::from_bits(TANH_F32_INV_LN2_BITS);
        let k = (h + ROUNDING_SHIFT) - ROUNDING_SHIFT;
        let r = (u - k * f32::from_bits(TANH_F32_LN2_HI_BITS))
            - k * f32::from_bits(TANH_F32_LN2_LO_BITS);
        let s = r * r;
        let q = horner_f32(&TANH_F32_EXP_COEFFICIENTS, r);
        // `k` is in `1..=28`, so `2^k` is an exact binary32 power of two and the product only scales
        let scale = f32::from_bits(((127 + k as i32) as u32) << 23);
        let e = (1.0 + (r + s * q)) * scale;
        1.0 - 2.0 / (e + 1.0)
    };
    f32::from_bits(y.to_bits() | (t.to_bits() & 0x8000_0000))
}

/// The contract version of `tenta-soft-cap`: 2 since 2026-12-04, the binary32 form (version 1's binary64 division and
/// tanh cost 8.9 % of a 32-client sampled decode on the card; it is gone, with no compatibility path).
pub const TENTA_SOFT_CAP_VERSION: u32 = 2;

/// **`tenta-soft-cap` v2** a model's final logit soft-cap, `cap · tanh(x / cap)`, in binary32.
///
/// 1. `cap == 0` (no cap), NaN and both infinities return `x` (a masked `-inf` stays masked, a `+inf` or NaN keeps
///    the no-token rule of the pick that reads it).
/// 2. Otherwise `t = x / cap` (one IEEE binary32 quotient), `y = `[`tenta_tanh_f32`]`(t)`, and the answer is `cap * y`
///    (one binary32 product).
///
/// The pick definitions read a capped row through this function (ADR-0016 amendment of 2026-12-02, decision 8; ABI 71's
/// `SamplingParamsRepr::soft_cap`); a device that draws on the card computes these bits.
#[must_use]
pub fn tenta_soft_cap(x: f32, cap: f32) -> f32 {
    if cap == 0.0 || !x.is_finite() {
        return x;
    }
    cap * tenta_tanh_f32(x / cap)
}

/// The version of `tenta-exp` these functions are built on: a change there is a change here.
pub const BUILT_ON_EXP_VERSION: u32 = TENTA_EXP_VERSION;

#[cfg(test)]
mod tests {
    /// **`tenta-tanh-f32` answers the bits of its definition**, pinned at points of every branch against an independent
    /// binary32 emulation of the same steps (numpy, round to nearest, no fusion); it is odd, monotone and within 1.5
    /// ulp of the binary64 `tanh` on a stride of every binary32 input below the saturation.
    #[test]
    fn the_binary32_tanh_is_its_definition_and_within_its_ulps() {
        let pinned: [(f32, u32); 12] = [
            (0.0, 0x0000_0000),
            (1e-30, 0x0DA2_4260),
            (0.000_244_140_62, 0x3980_0000),
            (0.3, 0x3E95_26EE),
            (0.6249, 0x3F0D_F5B5),
            (0.625, 0x3F0D_FA40),
            (0.63, 0x3F0E_DC82),
            (1.0, 0x3F42_F7D6),
            (3.0, 0x3F7E_BBE9),
            (9.4999, 0x3F80_0000),
            (9.5, 0x3F80_0000),
            (30.0, 0x3F80_0000),
        ];
        for (t, bits) in pinned {
            assert_eq!(tenta_tanh_f32(t).to_bits(), bits, "{t}");
            assert_eq!(tenta_tanh_f32(-t).to_bits(), bits | 0x8000_0000, "-{t}");
        }
        assert!(tenta_tanh_f32(f32::NAN).is_nan());
        assert_eq!(tenta_tanh_f32(f32::INFINITY), 1.0);
        assert_eq!(tenta_tanh_f32(f32::NEG_INFINITY), -1.0);
        let saturation = f32::from_bits(TANH_F32_SATURATION_BITS);
        let (mut last, mut worst) = (0.0_f32, 0.0_f64);
        let mut bits = 0_u32;
        while f32::from_bits(bits) < saturation {
            let t = f32::from_bits(bits);
            let y = tenta_tanh_f32(t);
            assert!(y >= last, "the tanh fell at {t}");
            last = y;
            let exact = f64::from(t).tanh();
            let ulp = f64::from((exact as f32).next_up() - exact as f32);
            worst = worst.max((f64::from(y) - exact).abs() / ulp);
            bits += 4099;
        }
        assert!(worst <= 1.5, "{worst} ulp");
    }

    /// **`tenta-soft-cap` v2 is `cap * tenta_tanh_f32(x / cap)`** in binary32, and leaves what it must: a zero cap, NaN and
    /// both infinities answer `x`, a signed zero keeps its sign, the answer never passes the cap and never falls as `x`
    /// rises.
    #[test]
    fn the_soft_cap_is_tanh_scaled_once_and_leaves_what_it_must() {
        assert_eq!(tenta_soft_cap(12.5, 0.0).to_bits(), 12.5_f32.to_bits());
        assert_eq!(tenta_soft_cap(f32::NEG_INFINITY, 30.0), f32::NEG_INFINITY);
        assert_eq!(tenta_soft_cap(f32::INFINITY, 30.0), f32::INFINITY);
        assert!(tenta_soft_cap(f32::NAN, 30.0).is_nan());
        assert_eq!(tenta_soft_cap(0.0, 30.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(tenta_soft_cap(-0.0, 30.0).to_bits(), (-0.0_f32).to_bits());
        for x in [
            -1000.0_f32,
            -45.5,
            -3.25,
            1e-3,
            0.7,
            7.0,
            29.9,
            30.0,
            61.0,
            600.0,
            3.0e38,
        ] {
            let want = 30.0 * tenta_tanh_f32(x / 30.0);
            assert_eq!(tenta_soft_cap(x, 30.0).to_bits(), want.to_bits(), "{x}");
            assert!(tenta_soft_cap(x, 30.0).abs() <= 30.0, "{x}");
            // within a few f32 ulps of the binary64 form
            let wide = (30.0 * (f64::from(x) / 30.0).tanh()) as f32;
            assert!(
                (tenta_soft_cap(x, 30.0) - wide).abs() <= 4.0 * f32::EPSILON * 30.0,
                "{x}"
            );
        }
        // monotone over a sweep
        let mut last = f32::NEG_INFINITY;
        for step in -4000..4000 {
            let value = tenta_soft_cap(step as f32 * 0.05, 30.0);
            assert!(value >= last, "{step}");
            last = value;
        }
    }

    use super::*;

    fn close(got: f64, want: f64, relative: f64) -> bool {
        (got - want).abs() <= relative * want.abs().max(1e-300)
    }

    /// Reference values of `erf` to 16 digits, to a few binary32 ulps.
    #[test]
    fn erf_matches_known_values() {
        for (x, want) in [
            (0.1_f32, 0.112_462_916_018_284_9_f64),
            (0.5, 0.520_499_877_813_046_5),
            (0.999_999_9, 0.842_700_737_277_368),
            (1.0, 0.842_700_792_949_714_9),
            (1.5, 0.966_105_146_475_310_7),
            (2.0, 0.995_322_265_018_952_7),
            (3.0, 0.999_977_909_503_001_4),
            (3.9, 0.999_999_999_999_999),
        ] {
            let got = tenta_erf_f32(x);
            let ulp = f64::from(f32::from_bits(want as f32 as u32 + 1) - want as f32).abs();
            assert!(
                (f64::from(got) - want).abs() <= 3.0 * ulp,
                "erf({x}) = {got}, want {want}"
            );
            assert_eq!(tenta_erf_f32(-x).to_bits(), (-got).to_bits());
        }
        assert_eq!(tenta_erf_f32(0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(tenta_erf_f32(-0.0).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(tenta_erf_f32(3.92), 1.0);
        assert_eq!(tenta_erf_f32(f32::INFINITY), 1.0);
        assert_eq!(tenta_erf_f32(f32::NEG_INFINITY), -1.0);
        assert!(tenta_erf_f32(f32::NAN).is_nan());
        // a tiny argument: erf(x) = 2/sqrt(pi) x, a subnormal one included
        let tiny = tenta_erf_f32(1e-20);
        assert!((f64::from(tiny) / 1e-20 - core::f64::consts::FRAC_2_SQRT_PI).abs() < 1e-6);
        assert!(tenta_erf_f32(f32::from_bits(1)) >= 0.0);
        // the function never exceeds one and never decreases over the whole range
        let mut previous = 0.0_f32;
        let mut x = 0.0_f32;
        while x < 4.0 {
            let y = tenta_erf_f32(x);
            assert!((0.0..=1.0).contains(&y), "erf({x}) = {y}");
            assert!(
                y >= previous - 1e-7,
                "erf is not monotone at {x}: {y} after {previous}"
            );
            previous = y;
            x += 1e-3;
        }
    }

    /// The binary32 result is within three ulps of the binary64 series at every thousandth binary32 pattern between 0 and the saturation.
    #[test]
    fn erf_stays_within_three_ulps_of_the_series() {
        fn series(x: f64) -> f64 {
            // erf(x) = 2/sqrt(pi) * exp(-x^2) * sum x^(2n+1) 2^n / (1 * 3 * ... * (2n+1)), positive terms
            let (q, b) = (x * x, 2.0 * x * x);
            let (mut term, mut sum) = (x, x);
            for n in 0..400 {
                term = term * b / f64::from(2 * n + 3);
                sum += term;
                if term < sum * 1e-18 {
                    break;
                }
            }
            core::f64::consts::FRAC_2_SQRT_PI * libm_exp(-q) * sum
        }
        // exp(-q) by repeated squaring of exp(-q / 2^k) from its Taylor series: accurate to a few ulps of binary64
        fn libm_exp(x: f64) -> f64 {
            let reduced = x / 1024.0;
            let mut term = 1.0;
            let mut sum = 1.0;
            for n in 1..30 {
                term *= reduced / f64::from(n);
                sum += term;
            }
            (0..10).fold(sum, |value, _| value * value)
        }
        let mut worst = 0.0_f64;
        let mut bits = 1_u32;
        while bits < 0x407A_E148 {
            let x = f32::from_bits(bits);
            let want = series(f64::from(x));
            let got = f64::from(tenta_erf_f32(x));
            let ulp = f64::from(f32::from_bits((want as f32).to_bits() + 1) - want as f32).abs();
            worst = worst.max((got - want).abs() / ulp);
            bits += 997;
        }
        assert!(worst < 3.0, "worst error {worst} ulp");
    }

    /// `tanh` against the platform's, within a few ulps of binary64 (the platform's is not the contract; the sweep checks the agreement).
    #[test]
    fn tanh_follows_the_platform_closely() {
        let mut x = -19.9_f64;
        while x < 19.9 {
            assert!(close(tenta_tanh(x), x.tanh(), 2e-15), "tanh({x})");
            x += 0.0137;
        }
        for x in [1e-8, 0.03, 0.0624, 0.0625, 0.0626, 0.5] {
            assert!(close(tenta_tanh(x), x.tanh(), 2e-15), "tanh({x})");
        }
        assert_eq!(tenta_tanh(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(tenta_tanh(25.0), 1.0);
        assert_eq!(tenta_tanh(f64::NEG_INFINITY), -1.0);
        assert!(tenta_tanh(f64::NAN).is_nan());
    }

    /// **`tenta-ln` v1 and `tenta-log10-f32` v1 are the contract's bits**: the fixtures were generated by an independent transcription of the contract
    /// text (Python floats, the same IEEE operations; no code shared with this file) and the accuracy against the true function by 60-digit decimal
    /// arithmetic: `ln` is within one ulp of binary64 at every fixture and `log10` equals the correctly rounded binary32 at every one of 20,000 sampled
    /// inputs. The sweeps hash 50,000 pseudo-random inputs each (every binary64 exponent, every binary32 value class including subnormals).
    #[test]
    fn ln_and_log10_are_the_contracts_bits() {
        for (x, want) in [
            (0x0000_0000_0000_0001_u64, 0xC087_4385_446D_71C3_u64),
            (0x0000_1268_8B70_E62B, 0xC086_4E69_394D_9508),
            (0x0011_FA18_2C40_C60D, 0xC086_223D_4599_F226),
            (0x3DDB_7CDF_D9D7_BDBB, 0xC037_069E_2AA2_AA5B),
            (0x3FB9_9999_9999_999A, 0xC002_6BB1_BBB5_5515),
            (0x3FE0_0000_0000_0000, 0xBFE6_2E42_FEFA_39EF),
            (0x3FE6_A09E_667F_3BCD, 0xBFD6_2E42_FEFA_39ED),
            (0x3FEF_FFFF_FFFF_FFFF, 0xBCA0_0000_0000_0000),
            (0x3FF0_0000_0000_0000, 0x0000_0000_0000_0000),
            (0x3FF0_0000_0000_0001, 0x3CB0_0000_0000_0000),
            (0x3FF8_0000_0000_0000, 0x3FD9_F323_ECBF_984C),
            (0x4000_0000_0000_0000, 0x3FE6_2E42_FEFA_39EF),
            (0x4009_21FB_5444_2D18, 0x3FF2_50D0_48E7_A1BD),
            (0x4019_9999_9999_999A, 0x3FFD_B365_8584_03A3),
            (0x4024_0000_0000_0000, 0x4002_6BB1_BBB5_5516),
            (0x4059_0000_0000_0000, 0x4012_6BB1_BBB5_5516),
            (0x4093_4A45_6D5C_FAAD, 0x401C_7951_D517_91D7),
            (0x4202_A05F_2000_0000, 0x4037_069E_2AA2_AA5B),
            (0x7E37_E43C_8800_759C, 0x4085_9634_47F8_7FB5),
            (0x7FEF_FFFF_FFFF_FFFF, 0x4086_2E42_FEFA_39EF),
        ] {
            assert_eq!(tenta_ln(f64::from_bits(x)).to_bits(), want, "ln of {x:#x}");
        }
        for (x, want) in [
            (0x0000_0001_u32, 0xC233_69F4_u32),
            (0x0001_16C2, 0xC220_0001),
            (0x0080_0000, 0xC217_B818),
            (0x2EDB_E6FF, 0xC120_0000),
            (0x34AB_CC77, 0xC0CF_D5D0),
            (0x3A83_126F, 0xC040_0000),
            (0x3C49_85F0, 0xBFF4_7DFD),
            (0x3F00_0000, 0xBE9A_209B),
            (0x3F7F_FFFE, 0xB35E_5BDA),
            (0x3F80_0000, 0x0000_0000),
            (0x3F80_0001, 0x335E_5BD8),
            (0x3FC0_0000, 0x3E34_5144),
            (0x4000_0000, 0x3E9A_209B),
            (0x40E9_999A, 0x3F5D_02BA),
            (0x42C8_0000, 0x4000_0000),
            (0x461C_4000, 0x4080_0000),
            (0x4640_E6B6, 0x4082_EDB1),
            (0x7F7F_FFFF, 0x421A_209B),
        ] {
            assert_eq!(
                tenta_log10_f32(f32::from_bits(x)).to_bits(),
                want,
                "log10 of {x:#x}"
            );
        }
        // the special values
        assert!(tenta_ln(-1.0).is_nan() && tenta_ln(f64::NAN).is_nan());
        assert_eq!(tenta_ln(0.0), f64::NEG_INFINITY);
        assert_eq!(tenta_ln(-0.0), f64::NEG_INFINITY);
        assert_eq!(tenta_ln(f64::INFINITY), f64::INFINITY);
        assert!(tenta_log10_f32(-1.0).is_nan() && tenta_log10_f32(f32::NAN).is_nan());
        assert_eq!(tenta_log10_f32(0.0), f32::NEG_INFINITY);
        assert_eq!(tenta_log10_f32(f32::INFINITY), f32::INFINITY);
        // the sweeps
        let step = |state: u64| {
            state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407)
        };
        let fold = |hash: u64, value: u64, width: usize| {
            (0..width).fold(hash, |h, i| {
                (h ^ ((value >> (8 * i)) & 0xFF)).wrapping_mul(0x0000_0100_0000_01B3)
            })
        };
        let (mut state, mut hash) = (12_345_u64, 0xCBF2_9CE4_8422_2325_u64);
        for _ in 0..50_000 {
            state = step(state);
            let x = f64::from_bits(1 + (state >> 1) % 0x7FEF_FFFF_FFFF_FFFF);
            hash = fold(hash, tenta_ln(x).to_bits(), 8);
        }
        assert_eq!(hash, 0x3F67_A2A3_442A_020D, "the ln sweep");
        let (mut state, mut hash) = (999_u64, 0xCBF2_9CE4_8422_2325_u64);
        for _ in 0..50_000 {
            state = step(state);
            let x = f32::from_bits(1 + ((state >> 33) % 0x7F7F_FFFE) as u32);
            hash = fold(hash, u64::from(tenta_log10_f32(x).to_bits()), 4);
        }
        assert_eq!(hash, 0x25FB_737C_500B_9BAE, "the log10 sweep");
        // the platform's functions agree to within a few ulps (the platform's are not the contract)
        let mut x = 1e-30_f64;
        while x < 1e30 {
            assert!(
                close(tenta_ln(x), x.ln(), 4e-15) || x.ln().abs() < 1e-3,
                "ln({x})"
            );
            x *= 1.37;
        }
    }

    #[test]
    fn the_pi_over_two_parts_sum_to_pi_over_two() {
        assert!(close(
            PIO2_1 + PIO2_2 + PIO2_3,
            core::f64::consts::FRAC_PI_2,
            2e-16
        ));
        assert!(PIO2_1.to_bits().trailing_zeros() >= 20);
        assert!(PIO2_2.to_bits().trailing_zeros() >= 20);
        assert!(PIO2_3.to_bits().trailing_zeros() >= 20);
        assert!(close(TWO_OVER_PI, 2.0 / core::f64::consts::PI, 2e-16));
        assert!(close(SQRT_2, core::f64::consts::SQRT_2, 1e-16));
    }

    /// `sin` and `cos` against the platform's over the range a time embedding meets and well beyond, within a few ulps of the *argument-scaled* error.
    #[test]
    fn sin_and_cos_follow_the_platform() {
        let mut x = -2000.0_f64;
        while x < 2000.0 {
            let (s, c) = (tenta_sin(x), tenta_cos(x));
            assert!((s - x.sin()).abs() < 3e-15, "sin({x}) {s} {}", x.sin());
            assert!((c - x.cos()).abs() < 3e-15, "cos({x}) {c} {}", x.cos());
            x += 0.37;
        }
        for x in [
            1e-9,
            0.5,
            core::f64::consts::FRAC_PI_2,
            core::f64::consts::PI,
            100_000.0,
            1_000_000.0,
        ] {
            assert!((tenta_sin(x) - x.sin()).abs() < 5e-15, "sin({x})");
            assert!((tenta_cos(x) - x.cos()).abs() < 5e-15, "cos({x})");
        }
        assert_eq!(tenta_sin(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert!(tenta_sin(f64::INFINITY).is_nan() && tenta_cos(f64::NAN).is_nan());
        assert!(tenta_sin(1e300).is_nan());
    }

    /// `tenta_sin_cos` answers the bits of `tenta_sin` and `tenta_cos`: every quadrant on both sides of zero, the
    /// quadrants' edges, both zeros, the rotary's tiny angles, the limit and what lies past the definition.
    #[test]
    fn sin_cos_answers_the_two_functions_bits() {
        let same = |x: f64| {
            let (s, c) = tenta_sin_cos(x);
            assert_eq!(
                (s.to_bits(), c.to_bits()),
                (tenta_sin(x).to_bits(), tenta_cos(x).to_bits()),
                "x = {x:e}"
            );
        };
        let mut x = -4000.0_f64;
        while x < 4000.0 {
            same(x);
            x += 0.0137;
        }
        let mut k = -64_i32;
        while k <= 64 {
            let edge = f64::from(k) * core::f64::consts::FRAC_PI_4;
            for x in [
                edge,
                f64::from_bits(edge.to_bits() + 1),
                f64::from_bits(edge.to_bits().wrapping_sub(1)),
            ] {
                same(x);
            }
            k += 1;
        }
        for x in [
            0.0,
            -0.0,
            1e-30,
            -1e-30,
            5e-324,
            32_767.0 * 1e-9,
            123_456.789,
            1e12,
            f64::from_bits(TRIG_LIMIT.to_bits() - 1),
            -f64::from_bits(TRIG_LIMIT.to_bits() - 1),
        ] {
            same(x);
        }
        // the first-term road and its edge, every binade below it
        let edge = SIN_COS_FIRST_TERM;
        for step in 0..4096_u64 {
            for x in [
                f64::from_bits(edge.to_bits() - 1 - step * 997),
                f64::from_bits(edge.to_bits() + step * 997),
            ] {
                same(x);
                same(-x);
            }
        }
        let mut x = edge;
        while x > 1e-300 {
            same(x * 0.73);
            same(-x * 0.91);
            x *= 0.5;
        }
        for x in [
            TRIG_LIMIT,
            -TRIG_LIMIT,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            let (s, c) = tenta_sin_cos(x);
            assert!(s.is_nan() && c.is_nan(), "x = {x:e}");
        }
    }

    #[test]
    fn softplus_follows_the_platform() {
        let mut x = -39.0_f64;
        while x < 37.0 {
            let want = x.max(0.0) + (-(x.abs())).exp().ln_1p();
            assert!(close(tenta_softplus(x), want, 4e-15), "softplus({x})");
            x += 0.173;
        }
        assert_eq!(tenta_softplus(50.0), 50.0);
        assert!(close(tenta_softplus(-50.0), (-50.0_f64).exp(), 1e-15));
        assert!(close(tenta_softplus(0.0), core::f64::consts::LN_2, 2e-16));
        assert!(tenta_softplus(f64::NAN).is_nan());
        assert_eq!(tenta_softplus(f64::INFINITY), f64::INFINITY);
        assert_eq!(tenta_softplus(f64::NEG_INFINITY), 0.0);
    }

    /// The binary32 operators round once: widen, call, narrow. A sweep of binary32 inputs stays within one ulp of binary32 of the true function.
    #[test]
    fn rounded_to_binary32_the_functions_are_within_an_ulp() {
        let ulp = |v: f32| (f32::from_bits(v.to_bits() + 1) - v).abs();
        let mut bits = 0x3380_0000_u32; // 6e-8
        while bits < 0x41F0_0000 {
            let x = f32::from_bits(bits);
            let wide = f64::from(x);
            for (name, got, want) in [
                ("tanh", tenta_tanh(wide) as f32, wide.tanh() as f32),
                ("sin", tenta_sin(wide) as f32, wide.sin() as f32),
                ("cos", tenta_cos(wide) as f32, wide.cos() as f32),
            ] {
                assert!(
                    (got - want).abs() <= ulp(want).max(f32::MIN_POSITIVE),
                    "{name}({x})"
                );
            }
            bits += 0x3_1357;
        }
    }
}
