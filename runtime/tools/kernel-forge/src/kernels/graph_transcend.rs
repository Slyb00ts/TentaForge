// =============================================================================
// File: graph_transcend.rs
// Description: The transcendental program of a tensor graph (TF-P02-080/082, profile version 6): Erf-13 (`tenta-erf` v2 in binary32), Tanh-13, Sin-7, Cos-7, Exp-13 and Softplus-1 (`tenta-tanh`, `tenta-sin`, `tenta-cos`, `tenta-exp` and `tenta-softplus` v1 in binary64), one f32 element a thread, every step one IEEE operation in the order `tenta_numerics` states it, never fused.
// Example: kernel-forge graph-transcend backends/amd/asm/graph_transcend_gfx1201_v1.s
// =============================================================================

//! **The definitions are `tenta_numerics`'** (ADR-0045 amendment of 2026-11-01). A binary32 operator
//! widens its input (`v_cvt_f64_f32`, exact), runs the binary64 steps and rounds once
//! (`v_cvt_f32_f64`, to nearest even with denormals kept); Erf runs its binary32 steps directly. Each
//! step is one `v_mul_f64`, `v_add_f64` (a subtraction is the addition of the negated operand, the same
//! IEEE result), a correctly rounded quotient (the division idiom of `v_div_scale_f64`, two Newton
//! steps, `v_div_fmas_f64` and `v_div_fixup_f64`), an exact `v_floor_f64`, or bit construction. The
//! branches of a definition are computed side by side and one is selected, so every lane runs every
//! path; a path a lane does not take may compute anything (an infinity, a NaN) and is discarded.
//!
//! **TranscendConstants.** The binary64 constants are written into a rotating set of SGPR pairs (two
//! `s_mov_b32` each) just before the instruction that reads them, because a VOP3 operand cannot carry a
//! 64-bit literal. The coefficient arrays below are `tenta_numerics`' expressions transcribed; a test
//! holds them to the crate bit for bit.
//!
//! Kernarg block (32 bytes; the backend's `graph_program::TranscendArguments`): `dst` (8), `src` (8),
//! `count` (4), `operation` (4: [`ERF`], [`TANH`], [`SIN`], [`COS`], [`EXP`], [`SOFTPLUS`]), two words of
//! padding.

use super::graph_common::flat_prologue;
use crate::asm::Source;

/// The selector word: Erf-13.
pub const ERF: u32 = 0;
/// The selector word: Tanh-13.
pub const TANH: u32 = 1;
/// The selector word: Sin-7.
pub const SIN: u32 = 2;
/// The selector word: Cos-7.
pub const COS: u32 = 3;
/// The selector word: Exp-13.
pub const EXP: u32 = 4;
/// The selector word: Softplus-1.
pub const SOFTPLUS: u32 = 5;

// ---- the constants, transcribed from `tenta_numerics` ---------------------------------------------

/// `tenta-erf` v2: `erf` is `±1` from here.
pub(crate) const ERF_SATURATION_BITS: u32 = 0x407A_E148;
/// `tenta-erf` v2: the near polynomial, constant term first.
pub(crate) const ERF_NEAR_BITS: [u32; 10] = [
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
/// `tenta-erf` v2: the far argument's scale and shift.
pub(crate) const ERF_FAR_SCALE_BITS: u32 = 0x3F2F_57AC;
pub(crate) const ERF_FAR_SHIFT_BITS: u32 = 0x3FD7_ABD6;
/// `tenta-erf` v2: the far polynomial, constant term first.
pub(crate) const ERF_FAR_BITS: [u32; 15] = [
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

/// `tenta-exp` v1: `1 / ln 2`, `ln 2` high and low, the overflow and the underflow bound.
pub(crate) const EXP_INV_LN2: u64 = 0x3FF7_1547_652B_82FE;
pub(crate) const EXP_LN2_HI: u64 = 0x3FE6_2E42_FEE0_0000;
pub(crate) const EXP_LN2_LO: u64 = 0x3DEA_39EF_3579_3C76;
pub(crate) const EXP_OVERFLOW: u64 = 0x4086_2E42_FEFA_39EF;
pub(crate) const EXP_UNDERFLOW: u64 = 0xC087_4910_D52D_3052;
/// `tenta-exp` v1: `1/n!` for `n = 0 … 13` (`tenta_numerics::TENTA_EXP_COEFFICIENTS`).
pub(crate) const EXP_COEFFICIENTS: [u64; 14] = [
    0x3FF0_0000_0000_0000,
    0x3FF0_0000_0000_0000,
    0x3FE0_0000_0000_0000,
    0x3FC5_5555_5555_5555,
    0x3FA5_5555_5555_5555,
    0x3F81_1111_1111_1111,
    0x3F56_C16C_16C1_6C17,
    0x3F2A_01A0_1A01_A01A,
    0x3EFA_01A0_1A01_A01A,
    0x3EC7_1DE3_A556_C734,
    0x3E92_7E4F_B778_9F5C,
    0x3E5A_E645_67F5_44E4,
    0x3E21_EED8_EFF8_D898,
    0x3DE6_1246_13A8_6D09,
];

/// `tenta-tanh` v1.
pub(crate) const TANH_SATURATION: f64 = 20.0;
pub(crate) const TANH_SERIES_BOUND: f64 = 0.0625;
pub(crate) const TANH_COEFFICIENTS: [f64; 8] = [
    1.0,
    -1.0 / 3.0,
    2.0 / 15.0,
    -17.0 / 315.0,
    62.0 / 2835.0,
    -1382.0 / 155_925.0,
    21_844.0 / 6_081_075.0,
    -929_569.0 / 638_512_875.0,
];

/// `tenta-sin` and `tenta-cos` v1.
pub(crate) const PIO2_1: u64 = 0x3FF9_21FB_5440_0000;
pub(crate) const PIO2_2: u64 = 0x3DD0_B461_1A60_0000;
pub(crate) const PIO2_3: u64 = 0x3BA3_198A_2E00_0000;
pub(crate) const TWO_OVER_PI: u64 = 0x3FE4_5F30_6DC9_C883;
pub(crate) const TRIG_LIMIT: u64 = 0x4270_0000_0000_0000;
pub(crate) const SIN_COEFFICIENTS: [f64; 10] = [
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
pub(crate) const COS_COEFFICIENTS: [f64; 10] = [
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

/// `tenta-softplus` v1.
pub(crate) const SOFTPLUS_LINEAR: f64 = 38.0;
pub(crate) const SOFTPLUS_TINY: f64 = -40.0;
pub(crate) const LN1P_SERIES_BOUND: f64 = 0.0625;
pub(crate) const LN1P_COEFFICIENTS: [f64; 16] = [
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
pub(crate) const LN_COEFFICIENTS: [f64; 12] = [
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
pub(crate) const SQRT_2: u64 = 0x3FF6_A09E_667F_3BCD;

// ---- the registers ----------------------------------------------------------------------------------

/// `v[4:5]`: the widened argument.
const X: u32 = 4;
/// `v[6:7]`: the binary64 result before the rounding to binary32.
const Y: u32 = 6;
/// Where [`softplus`] finds its argument and leaves its value.
pub(super) const SOFTPLUS_IN: u32 = X;
pub(super) const SOFTPLUS_OUT: u32 = Y;
/// `v[8:9]` the input of [`tenta_exp`], `v[10:11]` its result, `v[12:27]` its scratch.
const EXP_IN: u32 = 8;
const EXP_OUT: u32 = 10;
const EXP_SCRATCH: u32 = 12;
/// `v[28:…]`: the paths' own values.
const WORK: u32 = 28;
/// `v[50:61]`: the division's scratch.
const DIVIDE_SCRATCH: u32 = 50;
/// The SGPR masks: NaN, and three a path uses.
const MASK_NAN: u32 = 30;
const MASK_A: u32 = 31;
const MASK_B: u32 = 32;
const MASK_C: u32 = 33;
/// The masks [`tenta_exp`] uses.
const EXP_MASKS: [u32; 3] = [34, 35, 36];
/// The first of the rotating constant pairs, and how many there are.
const CONSTANTS_AT: u32 = 40;
const CONSTANT_PAIRS: u32 = 16;

fn pair(base: u32) -> String {
    format!("v[{base}:{}]", base + 1)
}

/// The binary64 constants, each written into the next SGPR pair of a rotating set just before it is
/// read.
#[derive(Default)]
pub(super) struct TranscendConstants {
    next: u32,
}

impl TranscendConstants {
    fn get(&mut self, out: &mut Source, bits: u64) -> String {
        let at = CONSTANTS_AT + 2 * (self.next % CONSTANT_PAIRS);
        self.next += 1;
        out.line(&format!("s_mov_b32 s{at}, 0x{:08x}", bits as u32));
        out.line(&format!(
            "s_mov_b32 s{}, 0x{:08x}",
            at + 1,
            (bits >> 32) as u32
        ));
        format!("s[{at}:{}]", at + 1)
    }

    fn value(&mut self, out: &mut Source, value: f64) -> String {
        self.get(out, value.to_bits())
    }
}

/// `v[dst]` (a pair) = the binary64 constant `bits`, by two moves.
fn move_f64(out: &mut Source, dst: u32, bits: u64) {
    out.line(&format!("v_mov_b32 v{dst}, 0x{:08x}", bits as u32));
    out.line(&format!(
        "v_mov_b32 v{}, 0x{:08x}",
        dst + 1,
        (bits >> 32) as u32
    ));
}

/// `v[dst]` = `condition ? v[when] : v[dst]` on a pair, `condition` an SGPR mask.
fn select_f64(out: &mut Source, dst: u32, when: u32, condition: &str) {
    out.line(&format!(
        "v_cndmask_b32_e64 v{dst}, v{dst}, v{when}, {condition}"
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{}, v{}, v{}, {condition}",
        dst + 1,
        dst + 1,
        when + 1
    ));
}

/// The sign of the pair `v[dst]` flipped where `condition` holds (an exact negation).
fn negate_where(out: &mut Source, dst: u32, scratch: u32, condition: &str) {
    out.line(&format!("v_xor_b32 v{scratch}, 0x80000000, v{}", dst + 1));
    out.line(&format!(
        "v_cndmask_b32_e64 v{}, v{}, v{scratch}, {condition}",
        dst + 1,
        dst + 1
    ));
}

/// **Horner's rule in binary64**, highest coefficient first: `acc = c_last`, then `acc = acc · var`,
/// `acc = acc + c` for every lower coefficient, each rounded on its own. The definitions start from
/// `0` and take `0 · var + c_last` first, which is `c_last` for the finite `var` every caller passes.
fn horner(
    out: &mut Source,
    constants: &mut TranscendConstants,
    coefficients: &[f64],
    var: u32,
    acc: u32,
) {
    let mut rest = coefficients.iter().rev();
    if let Some(last) = rest.next() {
        move_f64(out, acc, last.to_bits());
    }
    for c in rest {
        out.line(&format!(
            "v_mul_f64 {}, {}, {}",
            pair(acc),
            pair(acc),
            pair(var)
        ));
        let constant = constants.value(out, *c);
        out.line(&format!(
            "v_add_f64 {}, {constant}, {}",
            pair(acc),
            pair(acc)
        ));
    }
}

/// **The correctly rounded binary64 quotient** `v[result] = v[numerator] / v[denominator]` (pairs):
/// `v_div_scale_f64`, the reciprocal with two Newton steps, the scaled quotient with one correction,
/// `v_div_fmas_f64` and `v_div_fixup_f64` — the IEEE division LLVM emits for an `fdiv double`. Its
/// scratch is the twelve VGPRs from [`DIVIDE_SCRATCH`].
pub(super) fn divide_f64(out: &mut Source, result: u32, numerator: u32, denominator: u32) {
    let s = DIVIDE_SCRATCH;
    let (scaled_den, reciprocal, error, scaled_num, quotient, residual) =
        (s, s + 2, s + 4, s + 6, s + 8, s + 10);
    let (num, den) = (pair(numerator), pair(denominator));
    out.line(&format!(
        "v_div_scale_f64 {}, null, {den}, {den}, {num}",
        pair(scaled_den)
    ));
    out.line(&format!(
        "v_rcp_f64 {}, {}",
        pair(reciprocal),
        pair(scaled_den)
    ));
    out.line("s_nop 3");
    for _ in 0..2 {
        out.line(&format!(
            "v_fma_f64 {}, -{}, {}, 1.0",
            pair(error),
            pair(scaled_den),
            pair(reciprocal)
        ));
        out.line(&format!(
            "v_fma_f64 {}, {}, {}, {}",
            pair(reciprocal),
            pair(reciprocal),
            pair(error),
            pair(reciprocal)
        ));
    }
    out.line(&format!(
        "v_div_scale_f64 {}, vcc_lo, {num}, {den}, {num}",
        pair(scaled_num)
    ));
    out.line(&format!(
        "v_mul_f64 {}, {}, {}",
        pair(quotient),
        pair(scaled_num),
        pair(reciprocal)
    ));
    out.line(&format!(
        "v_fma_f64 {}, -{}, {}, {}",
        pair(residual),
        pair(scaled_den),
        pair(quotient),
        pair(scaled_num)
    ));
    out.line(&format!(
        "v_div_fmas_f64 {}, {}, {}, {}",
        pair(residual),
        pair(residual),
        pair(reciprocal),
        pair(quotient)
    ));
    out.line(&format!(
        "v_div_fixup_f64 {}, {}, {den}, {num}",
        pair(result),
        pair(residual)
    ));
}

/// **`tenta-exp` v1** of `v[EXP_IN]` into `v[EXP_OUT]`; `v[12:27]` and the [`EXP_MASKS`] are clobbered.
///
/// 1. `k = floor(x · INV_LN2 + 0.5)` (`v_floor_f64` is exact; the definition's truncation and one
///    correction give the same integer for every `|y| < 2⁶²`);
/// 2. `r = (x − k · LN2_HI) − k · LN2_LO`;
/// 3. Horner from `c₁₃` down to `c₀`;
/// 4. the scaling `(p · 2ᵃ) · 2ᵇ` with `(a, b)` = `(1023, k − 1023)` for `k > 1023`,
///    `(k + 1000, −1000)` for `k < −1021`, otherwise `(k, 0)` (the multiplication by `2⁰` is exact);
/// 5. NaN answers `x`, `x > ln(DBL_MAX)` answers `+∞`, `x < ln(2⁻¹⁰⁷⁵)` answers `+0`, as selects.
fn tenta_exp(out: &mut Source, constants: &mut TranscendConstants) {
    let x = pair(EXP_IN);
    let t = EXP_SCRATCH;
    let (k, k_int, r, tmp, a, b, big, small, power_a, power_b) = (
        t,
        t + 2,
        t + 4,
        t + 6,
        t + 8,
        t + 9,
        t + 10,
        t + 11,
        t + 12,
        t + 14,
    );
    let [nan, over, under] = EXP_MASKS;
    out.comment("tenta-exp: the masks of NaN, above the overflow and below the underflow bound");
    out.line(&format!("v_cmp_u_f64_e64 s{nan}, {x}, {x}"));
    let bound = constants.get(out, EXP_OVERFLOW);
    out.line(&format!("v_cmp_lt_f64_e64 s{over}, {bound}, {x}"));
    let bound = constants.get(out, EXP_UNDERFLOW);
    out.line(&format!("v_cmp_gt_f64_e64 s{under}, {bound}, {x}"));
    out.comment("k = floor(x * INV_LN2 + 0.5)");
    let inv = constants.get(out, EXP_INV_LN2);
    out.line(&format!("v_mul_f64 {}, {inv}, {x}", pair(k)));
    out.line(&format!("v_add_f64 {}, 0.5, {}", pair(k), pair(k)));
    out.line(&format!("v_floor_f64 {}, {}", pair(k), pair(k)));
    out.line(&format!("v_cvt_i32_f64 v{k_int}, {}", pair(k)));
    out.comment("r = (x - k * LN2_HI) - k * LN2_LO");
    let hi = constants.get(out, EXP_LN2_HI);
    out.line(&format!("v_mul_f64 {}, {hi}, {}", pair(r), pair(k)));
    out.line(&format!("v_add_f64 {}, {x}, -{}", pair(r), pair(r)));
    let lo = constants.get(out, EXP_LN2_LO);
    out.line(&format!("v_mul_f64 {}, {lo}, {}", pair(tmp), pair(k)));
    out.line(&format!(
        "v_add_f64 {}, {}, -{}",
        pair(r),
        pair(r),
        pair(tmp)
    ));
    out.comment("Horner from c13 down");
    let coefficients: Vec<f64> = EXP_COEFFICIENTS
        .iter()
        .map(|b| f64::from_bits(*b))
        .collect();
    horner(out, constants, &coefficients, r, EXP_OUT);
    out.comment("the scaling: a and b, then p = (p * 2^a) * 2^b");
    out.line(&format!("v_mov_b32 v{a}, v{k_int}"));
    out.line(&format!("v_mov_b32 v{b}, 0"));
    out.line(&format!("v_mov_b32 v{big}, 0x3ff"));
    out.line(&format!("v_add_nc_u32 v{small}, 0xfffffc01, v{k_int}"));
    out.line(&format!("v_cmp_lt_i32 vcc_lo, 0x3ff, v{k_int}"));
    out.line(&format!("v_cndmask_b32 v{a}, v{a}, v{big}, vcc_lo"));
    out.line(&format!("v_cndmask_b32 v{b}, v{b}, v{small}, vcc_lo"));
    out.line(&format!("v_mov_b32 v{big}, 0xfffffc18"));
    out.line(&format!("v_add_nc_u32 v{small}, 0x3e8, v{k_int}"));
    out.line(&format!("v_cmp_gt_i32 vcc_lo, 0xfffffc03, v{k_int}"));
    out.line(&format!("v_cndmask_b32 v{a}, v{a}, v{small}, vcc_lo"));
    out.line(&format!("v_cndmask_b32 v{b}, v{b}, v{big}, vcc_lo"));
    out.line(&format!("v_add_nc_u32 v{a}, 0x3ff, v{a}"));
    out.line(&format!("v_lshlrev_b32 v{}, 20, v{a}", power_a + 1));
    out.line(&format!("v_mov_b32 v{power_a}, 0"));
    out.line(&format!("v_add_nc_u32 v{b}, 0x3ff, v{b}"));
    out.line(&format!("v_lshlrev_b32 v{}, 20, v{b}", power_b + 1));
    out.line(&format!("v_mov_b32 v{power_b}, 0"));
    let y = pair(EXP_OUT);
    out.line(&format!("v_mul_f64 {y}, {y}, {}", pair(power_a)));
    out.line(&format!("v_mul_f64 {y}, {y}, {}", pair(power_b)));
    out.comment("below the underflow bound +0, above the overflow bound +inf, NaN itself");
    let (y_lo, y_hi) = (EXP_OUT, EXP_OUT + 1);
    out.line(&format!("v_cndmask_b32_e64 v{y_lo}, v{y_lo}, 0, s{under}"));
    out.line(&format!("v_cndmask_b32_e64 v{y_hi}, v{y_hi}, 0, s{under}"));
    out.line(&format!("v_cndmask_b32_e64 v{y_lo}, v{y_lo}, 0, s{over}"));
    out.line(&format!("v_mov_b32 v{big}, 0x7ff00000"));
    out.line(&format!(
        "v_cndmask_b32_e64 v{y_hi}, v{y_hi}, v{big}, s{over}"
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{y_lo}, v{y_lo}, v{EXP_IN}, s{nan}"
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{y_hi}, v{y_hi}, v{}, s{nan}",
        EXP_IN + 1
    ));
}

/// Horner's rule in binary32 over coefficient bits, highest first, into `v{acc}` (each product and
/// sum rounded on its own).
fn horner_f32(out: &mut Source, coefficients: &[u32], var: u32, acc: u32) {
    let mut rest = coefficients.iter().rev();
    if let Some(last) = rest.next() {
        out.line(&format!("v_mov_b32 v{acc}, 0x{last:08x}"));
    }
    for c in rest {
        out.line(&format!("v_mul_f32 v{acc}, v{acc}, v{var}"));
        out.line(&format!("v_add_f32 v{acc}, 0x{c:08x}, v{acc}"));
    }
}

/// **Erf-13, `tenta-erf` v2** on the binary32 `v3`, in place.
fn erf(out: &mut Source) {
    erf_in_place(out, 3, WORK, MASK_NAN);
}

/// **Erf-13, `tenta-erf` v2** on the binary32 `v{x}`, in place: six work registers from `v{work}`,
/// the NaN mask in `s{nan}`, `vcc` clobbered. The one sequence every program that computes Erf-13
/// emits.
pub(crate) fn erf_in_place(out: &mut Source, x: u32, work: u32, nan: u32) {
    let (sign, a, t, near, far, one) = (work, work + 1, work + 2, work + 3, work + 4, work + 5);
    out.comment("erf: a = |x|, the sign kept apart; a NaN answers itself");
    out.line(&format!("v_cmp_u_f32_e64 s{nan}, v{x}, v{x}"));
    out.line(&format!("v_and_b32 v{sign}, 0x80000000, v{x}"));
    out.line(&format!("v_and_b32 v{a}, 0x7fffffff, v{x}"));
    out.comment("a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)");
    out.line(&format!("v_mul_f32 v{t}, v{a}, v{a}"));
    out.line(&format!("v_mul_f32 v{t}, 2.0, v{t}"));
    out.line(&format!("v_add_f32 v{t}, -1.0, v{t}"));
    horner_f32(out, &ERF_NEAR_BITS, t, near);
    out.line(&format!("v_mul_f32 v{near}, v{a}, v{near}"));
    out.comment("otherwise: t = a * scale - shift, y = min(far(t), 1)");
    out.line(&format!("v_mul_f32 v{t}, 0x{ERF_FAR_SCALE_BITS:08x}, v{a}"));
    out.line(&format!(
        "v_add_f32 v{t}, 0x{:08x}, v{t}",
        ERF_FAR_SHIFT_BITS | 0x8000_0000
    ));
    horner_f32(out, &ERF_FAR_BITS, t, far);
    out.line(&format!("v_mov_b32 v{one}, 1.0"));
    out.line(&format!("v_cmp_lt_f32 vcc_lo, 1.0, v{far}"));
    out.line(&format!("v_cndmask_b32 v{far}, v{far}, v{one}, vcc_lo"));
    out.comment("the path of a, then the saturation from 3.92 (+inf included)");
    out.line(&format!("v_cmp_gt_f32 vcc_lo, 1.0, v{a}"));
    out.line(&format!("v_cndmask_b32 v{far}, v{far}, v{near}, vcc_lo"));
    out.line(&format!(
        "v_cmp_le_f32 vcc_lo, 0x{ERF_SATURATION_BITS:08x}, v{a}"
    ));
    out.line(&format!("v_cndmask_b32 v{far}, v{far}, v{one}, vcc_lo"));
    out.comment("the sign put back; a NaN answers itself");
    out.line(&format!("v_or_b32 v{far}, v{far}, v{sign}"));
    out.line(&format!("v_cndmask_b32_e64 v{x}, v{far}, v{x}, s{nan}"));
}

/// **Tanh-13, `tenta-tanh` v1** of `v[X]` into `v[Y]`.
fn tanh(out: &mut Source, constants: &mut TranscendConstants) {
    let (a, q, series, scratch) = (WORK, WORK + 2, WORK + 4, WORK + 6);
    let (one, denominator, quotient) = (WORK + 8, WORK + 10, WORK + 12);
    let x = pair(X);
    out.comment("tanh: the masks of NaN and x < 0; a = x < 0 ? -x : x");
    out.line(&format!("v_cmp_u_f64_e64 s{MASK_NAN}, {x}, {x}"));
    out.line(&format!("v_cmp_gt_f64_e64 s{MASK_A}, 0, {x}"));
    out.line(&format!("v_mov_b32 v{a}, v{X}"));
    out.line(&format!("v_mov_b32 v{}, v{}", a + 1, X + 1));
    negate_where(out, a, scratch, &format!("s{MASK_A}"));
    let bound = constants.value(out, TANH_SATURATION);
    out.line(&format!("v_cmp_le_f64_e64 s{MASK_B}, {bound}, {}", pair(a)));
    let bound = constants.value(out, TANH_SERIES_BOUND);
    out.line(&format!("v_cmp_gt_f64_e64 s{MASK_C}, {bound}, {}", pair(a)));
    out.comment("a < 0.0625: y = x * P(x * x)");
    out.line(&format!("v_mul_f64 {}, {x}, {x}", pair(q)));
    horner(out, constants, &TANH_COEFFICIENTS, q, series);
    out.line(&format!(
        "v_mul_f64 {}, {x}, {}",
        pair(series),
        pair(series)
    ));
    out.comment("otherwise: e = tenta_exp(2 * a), y = 1 - 2 / (e + 1), the sign of x");
    out.line(&format!("v_mul_f64 {}, 2.0, {}", pair(EXP_IN), pair(a)));
    tenta_exp(out, constants);
    out.line(&format!(
        "v_add_f64 {}, 1.0, {}",
        pair(denominator),
        pair(EXP_OUT)
    ));
    move_f64(out, one, 2.0_f64.to_bits());
    divide_f64(out, quotient, one, denominator);
    out.line(&format!("v_add_f64 {}, 1.0, -{}", pair(Y), pair(quotient)));
    negate_where(out, Y, scratch, &format!("s{MASK_A}"));
    out.comment("the series below 0.0625, +-1 from 20, NaN itself");
    select_f64(out, Y, series, &format!("s{MASK_C}"));
    move_f64(out, one, 1.0_f64.to_bits());
    negate_where(out, one, scratch, &format!("s{MASK_A}"));
    select_f64(out, Y, one, &format!("s{MASK_B}"));
    select_f64(out, Y, X, &format!("s{MASK_NAN}"));
}

/// **Sin-7 and Cos-7, `tenta-sin` and `tenta-cos` v1** of `v[X]` into `v[Y]`.
fn trig(out: &mut Source, constants: &mut TranscendConstants, sine: bool) {
    let (a, k, r, tmp, q) = (WORK, WORK + 2, WORK + 4, WORK + 6, WORK + 8);
    let (sin_r, cos_r, quadrant, scratch) = (WORK + 10, WORK + 12, WORK + 14, WORK + 15);
    let x = pair(X);
    out.comment("the masks: outside the definition (NaN, an infinity, |x| >= 2^40)");
    out.line(&format!("v_mov_b32 v{a}, v{X}"));
    out.line(&format!("v_and_b32 v{}, 0x7fffffff, v{}", a + 1, X + 1));
    let limit = constants.get(out, TRIG_LIMIT);
    out.line(&format!(
        "v_cmp_nlt_f64_e64 s{MASK_NAN}, {}, {limit}",
        pair(a)
    ));
    out.comment("k = floor(x * 2/pi + 0.5); r = ((x - k * pio2_1) - k * pio2_2) - k * pio2_3");
    let two_over_pi = constants.get(out, TWO_OVER_PI);
    out.line(&format!("v_mul_f64 {}, {two_over_pi}, {x}", pair(k)));
    out.line(&format!("v_add_f64 {}, 0.5, {}", pair(k), pair(k)));
    out.line(&format!("v_floor_f64 {}, {}", pair(k), pair(k)));
    let part = constants.get(out, PIO2_1);
    out.line(&format!("v_mul_f64 {}, {part}, {}", pair(tmp), pair(k)));
    out.line(&format!("v_add_f64 {}, {x}, -{}", pair(r), pair(tmp)));
    let part = constants.get(out, PIO2_2);
    out.line(&format!("v_mul_f64 {}, {part}, {}", pair(tmp), pair(k)));
    out.line(&format!(
        "v_add_f64 {}, {}, -{}",
        pair(r),
        pair(r),
        pair(tmp)
    ));
    let part = constants.get(out, PIO2_3);
    out.line(&format!("v_mul_f64 {}, {part}, {}", pair(tmp), pair(k)));
    out.line(&format!(
        "v_add_f64 {}, {}, -{}",
        pair(r),
        pair(r),
        pair(tmp)
    ));
    out.comment("the quadrant k mod 4 (exact: k - 4 * floor(k / 4)), as an integer");
    out.line(&format!("v_mul_f64 {}, 0.25, {}", pair(tmp), pair(k)));
    out.line(&format!("v_floor_f64 {}, {}", pair(tmp), pair(tmp)));
    out.line(&format!("v_mul_f64 {}, 4.0, {}", pair(tmp), pair(tmp)));
    out.line(&format!(
        "v_add_f64 {}, {}, -{}",
        pair(tmp),
        pair(k),
        pair(tmp)
    ));
    out.line(&format!("v_cvt_i32_f64 v{quadrant}, {}", pair(tmp)));
    out.comment("sin(r) = r * S(r * r), cos(r) = C(r * r)");
    out.line(&format!("v_mul_f64 {}, {}, {}", pair(q), pair(r), pair(r)));
    horner(out, constants, &SIN_COEFFICIENTS, q, sin_r);
    out.line(&format!(
        "v_mul_f64 {}, {}, {}",
        pair(sin_r),
        pair(r),
        pair(sin_r)
    ));
    horner(out, constants, &COS_COEFFICIENTS, q, cos_r);
    out.comment("odd quadrants take the other polynomial");
    out.line(&format!("v_and_b32 v{scratch}, 1, v{quadrant}"));
    out.line(&format!("v_cmp_ne_u32_e64 s{MASK_A}, 0, v{scratch}"));
    let (even, odd) = if sine { (sin_r, cos_r) } else { (cos_r, sin_r) };
    out.line(&format!("v_mov_b32 v{}, v{even}", Y));
    out.line(&format!("v_mov_b32 v{}, v{}", Y + 1, even + 1));
    select_f64(out, Y, odd, &format!("s{MASK_A}"));
    if sine {
        out.comment("sin negates in quadrants 2 and 3");
        out.line(&format!("v_and_b32 v{scratch}, 2, v{quadrant}"));
    } else {
        out.comment("cos negates in quadrants 1 and 2: bit 0 xor bit 1");
        out.line(&format!("v_lshrrev_b32 v{scratch}, 1, v{quadrant}"));
        out.line(&format!("v_xor_b32 v{scratch}, v{scratch}, v{quadrant}"));
        out.line(&format!("v_and_b32 v{scratch}, 1, v{scratch}"));
    }
    out.line(&format!("v_cmp_ne_u32_e64 s{MASK_B}, 0, v{scratch}"));
    negate_where(out, Y, scratch, &format!("s{MASK_B}"));
    if sine {
        out.comment("sin(+-0) = +-0");
        out.line(&format!("v_cmp_eq_f64_e64 s{MASK_C}, 0, {x}"));
        select_f64(out, Y, X, &format!("s{MASK_C}"));
    }
    out.comment("outside the definition: NaN");
    move_f64(out, tmp, 0x7ff8_0000_0000_0000);
    select_f64(out, Y, tmp, &format!("s{MASK_NAN}"));
}

/// **Exp-13, `tenta-exp` v1** of `v[X]` into `v[Y]`.
fn exp(out: &mut Source, constants: &mut TranscendConstants) {
    out.line(&format!("v_mov_b32 v{EXP_IN}, v{X}"));
    out.line(&format!("v_mov_b32 v{}, v{}", EXP_IN + 1, X + 1));
    tenta_exp(out, constants);
    out.line(&format!("v_mov_b32 v{Y}, v{EXP_OUT}"));
    out.line(&format!("v_mov_b32 v{}, v{}", Y + 1, EXP_OUT + 1));
}

/// **Softplus-1, `tenta-softplus` v1** of `v[X]` into `v[Y]`.
pub(super) fn softplus(out: &mut Source, constants: &mut TranscendConstants) {
    let (series, u, m, half, exponent, scratch) =
        (WORK, WORK + 2, WORK + 4, WORK + 6, WORK + 8, WORK + 9);
    let (numerator, denominator, s, q, p, ln_m) = (
        WORK + 10,
        WORK + 12,
        WORK + 14,
        WORK + 16,
        WORK + 18,
        WORK + 2,
    );
    let e = WORK + 20;
    let x = pair(X);
    out.comment("softplus: y = tenta_exp(x)");
    out.line(&format!("v_mov_b32 v{EXP_IN}, v{X}"));
    out.line(&format!("v_mov_b32 v{}, v{}", EXP_IN + 1, X + 1));
    tenta_exp(out, constants);
    let y = pair(EXP_OUT);
    out.line(&format!("v_cmp_u_f64_e64 s{MASK_NAN}, {x}, {x}"));
    let bound = constants.value(out, SOFTPLUS_LINEAR);
    out.line(&format!("v_cmp_le_f64_e64 s{MASK_A}, {bound}, {x}"));
    let bound = constants.value(out, SOFTPLUS_TINY);
    out.line(&format!("v_cmp_ge_f64_e64 s{MASK_B}, {bound}, {x}"));
    let bound = constants.value(out, LN1P_SERIES_BOUND);
    out.line(&format!("v_cmp_gt_f64_e64 s{MASK_C}, {bound}, {y}"));
    out.comment("y < 0.0625: y * P(y)");
    horner(out, constants, &LN1P_COEFFICIENTS, EXP_OUT, series);
    out.line(&format!(
        "v_mul_f64 {}, {y}, {}",
        pair(series),
        pair(series)
    ));
    out.comment("otherwise ln(u), u = 1 + y = m * 2^e with m in [sqrt(2)/2, sqrt(2))");
    out.line(&format!("v_add_f64 {}, 1.0, {y}", pair(u)));
    out.line(&format!("v_bfe_u32 v{exponent}, v{}, 20, 11", u + 1));
    out.line(&format!(
        "v_add_nc_u32 v{exponent}, 0xfffffc01, v{exponent}"
    ));
    out.line(&format!("v_mov_b32 v{m}, v{u}"));
    out.line(&format!("v_and_b32 v{}, 0x000fffff, v{}", m + 1, u + 1));
    out.line(&format!("v_or_b32 v{}, 0x3ff00000, v{}", m + 1, m + 1));
    let root = constants.get(out, SQRT_2);
    out.line(&format!("v_cmp_lt_f64_e32 vcc_lo, {root}, {}", pair(m)));
    out.line(&format!("v_mul_f64 {}, 0.5, {}", pair(half), pair(m)));
    out.line(&format!("v_cndmask_b32 v{m}, v{m}, v{half}, vcc_lo"));
    out.line(&format!(
        "v_cndmask_b32 v{}, v{}, v{}, vcc_lo",
        m + 1,
        m + 1,
        half + 1
    ));
    out.line(&format!("v_add_nc_u32 v{scratch}, 1, v{exponent}"));
    out.line(&format!(
        "v_cndmask_b32 v{exponent}, v{exponent}, v{scratch}, vcc_lo"
    ));
    out.comment("s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)");
    out.line(&format!("v_add_f64 {}, -1.0, {}", pair(numerator), pair(m)));
    out.line(&format!(
        "v_add_f64 {}, 1.0, {}",
        pair(denominator),
        pair(m)
    ));
    divide_f64(out, s, numerator, denominator);
    out.line(&format!("v_mul_f64 {}, {}, {}", pair(q), pair(s), pair(s)));
    horner(out, constants, &LN_COEFFICIENTS, q, p);
    out.line(&format!("v_mul_f64 {}, 2.0, {}", pair(s), pair(s)));
    out.line(&format!(
        "v_mul_f64 {}, {}, {}",
        pair(ln_m),
        pair(s),
        pair(p)
    ));
    out.comment("ln u = e * LN2_HI + (e * LN2_LO + ln m)");
    out.line(&format!("v_cvt_f64_i32 {}, v{exponent}", pair(e)));
    let lo = constants.get(out, EXP_LN2_LO);
    out.line(&format!("v_mul_f64 {}, {lo}, {}", pair(q), pair(e)));
    out.line(&format!(
        "v_add_f64 {}, {}, {}",
        pair(ln_m),
        pair(q),
        pair(ln_m)
    ));
    let hi = constants.get(out, EXP_LN2_HI);
    out.line(&format!("v_mul_f64 {}, {hi}, {}", pair(q), pair(e)));
    out.line(&format!(
        "v_add_f64 {}, {}, {}",
        pair(Y),
        pair(q),
        pair(ln_m)
    ));
    out.comment("the series below 0.0625, e^x from -40 down, x from 38 up, NaN itself");
    select_f64(out, Y, series, &format!("s{MASK_C}"));
    select_f64(out, Y, EXP_OUT, &format!("s{MASK_B}"));
    select_f64(out, Y, X, &format!("s{MASK_A}"));
    select_f64(out, Y, X, &format!("s{MASK_NAN}"));
}

/// **The six operators on the binary32 `v3`, in place**, chosen by the selector in `s{selector}`
/// ([`ERF`] to [`SOFTPLUS`]); `prefix` names the labels, so a program may carry the block once more
/// beside its own. The block clobbers `v4`–`v61`, `s30`–`s36`, `s40`–`s71` and `vcc`, and ends at the
/// label `.L{prefix}end`.
pub fn operators(out: &mut Source, selector: u32, prefix: &str) {
    let mut constants = TranscendConstants { next: 0 };
    out.line(&format!("s_cmp_eq_u32 s{selector}, {ERF}"));
    out.line(&format!("s_cbranch_scc1 .L{prefix}erf"));
    out.comment("the binary64 operators: x widened exactly");
    out.line(&format!("v_cvt_f64_f32 {}, v3", pair(X)));
    for (op, name) in [(TANH, "tanh"), (SIN, "sin"), (COS, "cos"), (EXP, "exp")] {
        out.line(&format!("s_cmp_eq_u32 s{selector}, {op}"));
        out.line(&format!("s_cbranch_scc1 .L{prefix}{name}"));
    }
    softplus(out, &mut constants);
    out.line(&format!("s_branch .L{prefix}round"));
    out.label(&format!(".L{prefix}tanh"));
    tanh(out, &mut constants);
    out.line(&format!("s_branch .L{prefix}round"));
    out.label(&format!(".L{prefix}sin"));
    trig(out, &mut constants, true);
    out.line(&format!("s_branch .L{prefix}round"));
    out.label(&format!(".L{prefix}cos"));
    trig(out, &mut constants, false);
    out.line(&format!("s_branch .L{prefix}round"));
    out.label(&format!(".L{prefix}exp"));
    exp(out, &mut constants);
    out.label(&format!(".L{prefix}round"));
    out.comment("rounded once to binary32");
    out.line(&format!("v_cvt_f32_f64 v3, {}", pair(Y)));
    out.line(&format!("s_branch .L{prefix}end"));
    out.label(&format!(".L{prefix}erf"));
    erf(out);
    out.label(&format!(".L{prefix}end"));
    const { assert!(DIVIDE_SCRATCH + 12 <= 64) };
    const { assert!(WORK + 22 <= DIVIDE_SCRATCH) };
}

/// **The transcendental program.**
pub fn write() -> String {
    let mut out = Source::new(
        "graph_transcend_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph transcendental pass: Erf-13 (tenta-erf v2, binary32), Tanh-13, Sin-7, Cos-7, Exp-13 and Softplus-1 (tenta-tanh, tenta-sin, tenta-cos, tenta-exp and tenta-softplus v1 in IEEE binary64, rounded once to binary32), every step one rounded operation in the definition's order and none fused, one f32 element a thread, denormals kept.",
    );
    out.comment("s[4:5] dst, s[6:7] src, s8 count, s9 operation (0 Erf, 1 Tanh, 2 Sin, 3 Cos, 4 Exp, 5 Softplus)");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[8:9], s[0:1], 0x10");
    out.line("s_waitcnt lgkmcnt(0)");
    flat_prologue(&mut out, 1, 8, 12, 13);
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    operators(&mut out, 9, "");
    out.line("global_store_dword v2, v3, s[4:5]");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// `tenta-tanh-f32` v1's constants, transcribed (the test holds them to `tenta_numerics` bit for bit).
const TANH_F32_SMALL_BITS: u32 = 0x3980_0000;
const TANH_F32_NEAR_BITS: u32 = 0x3F20_0000;
const TANH_F32_SATURATION_BITS: u32 = 0x4118_0000;
const TANH_F32_NEAR_COEFFICIENTS: [u32; 6] = [
    0xBEAA_AAAB,
    0x3E08_8874,
    0xBD5D_043C,
    0x3CB2_5297,
    0xBC08_A8A2,
    0x3B16_0F69,
];
const TANH_F32_EXP_COEFFICIENTS: [u32; 5] = [
    0x3F00_0000,
    0x3E2A_AA6F,
    0x3D2A_AAF5,
    0x3C09_057E,
    0x3AB6_1BF5,
];
const TANH_F32_INV_LN2_BITS: u32 = 0x3FB8_AA3B;
const TANH_F32_LN2_HI_BITS: u32 = 0x3F31_7200;
const TANH_F32_LN2_LO_BITS: u32 = 0x35BF_BE8E;

/// **The final logit soft-cap of a sampled row** (`gemma4-soft-cap`, ABI 71, ADR-0016 amendment of 2026-12-02 decision
/// 8), `tenta-soft-cap` v2: `tenta_numerics::tenta_soft_cap` over a sampled row in place,
/// one element a thread, every step one IEEE binary32 operation rounded to nearest with denormals kept: the quotient by
/// the exact twelve-instruction idiom, `tenta-tanh-f32` v1's forms (the far one, with its second quotient, only on the
/// lanes that take it) chosen by the
/// magnitude, the sign put back and one product by the cap. A NaN and both infinities are stored as they were. The caller
/// dispatches it only under a cap above zero.
///
/// Kernarg block (16 bytes): the row (8), the count (4), the cap's binary32 bits (4).
pub fn soft_cap() -> String {
    use super::sampling::divide_f32;
    let mut out = Source::new(
        "gemma4_soft_cap_gfx1201_v2.s",
        "Project-owned gfx1201 final logit soft-cap of a sampled row (tenta-soft-cap v2, ABI 71): in place, one f32 element a thread, x finite becomes cap * tenta_tanh_f32(x / cap) in IEEE binary32 (the correctly rounded quotient, the small and near forms side by side, the far form only on its lanes, no fused multiply-add), a NaN and both infinities kept, denormals kept.",
    );
    let lit = |bits: u32| format!("0x{bits:08x}");
    let horner = |out: &mut Source, acc: u32, x: u32, coefficients: &[u32]| {
        let mut rest = coefficients.iter().rev();
        let top = rest.next().copied().unwrap_or(0);
        out.line(&format!("v_mov_b32 v{acc}, {}", lit(top)));
        for bits in rest {
            out.line(&format!("v_mul_f32 v{acc}, v{acc}, v{x}"));
            out.line(&format!("v_add_f32 v{acc}, {}, v{acc}", lit(*bits)));
        }
    };
    out.comment("s[4:5] row, s6 count, s7 cap (binary32 bits, finite and above zero)");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    flat_prologue(&mut out, 1, 6, 12, 13);
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("global_load_dword v3, v2, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("t = x / cap (v6), correctly rounded; a = |t| (v7)");
    out.line("v_mov_b32 v5, s7");
    divide_f32(&mut out, 6, 3, 5, [30, 31, 32, 33, 34]);
    out.line("v_and_b32 v7, 0x7fffffff, v6");
    out.comment("near: z = a * a, p = horner(z), w = a * z, a + w * p (v10)");
    out.line("v_mul_f32 v8, v7, v7");
    horner(&mut out, 9, 8, &TANH_F32_NEAR_COEFFICIENTS);
    out.line("v_mul_f32 v10, v7, v8");
    out.line("v_mul_f32 v10, v10, v9");
    out.line("v_add_f32 v10, v7, v10");
    out.comment(
        "the far form only on the lanes at 0.625 and past it (a wave of near logits skips it)",
    );
    out.line(&format!(
        "v_cmp_le_f32 vcc_lo, {}, v7",
        lit(TANH_F32_NEAR_BITS)
    ));
    out.line("s_and_saveexec_b32 s14, vcc_lo");
    out.line("s_cbranch_execz .Lnear");
    out.comment(
        "far: u = a + a, k = (u * inv_ln2 + 1.5 * 2^23) - 1.5 * 2^23, r = (u - k * hi) - k * lo",
    );
    out.line("v_add_f32 v11, v7, v7");
    out.line(&format!(
        "v_mul_f32 v12, {}, v11",
        lit(TANH_F32_INV_LN2_BITS)
    ));
    out.line("v_add_f32 v12, 0x4b400000, v12");
    out.line("v_subrev_f32 v12, 0x4b400000, v12");
    out.line(&format!(
        "v_mul_f32 v13, {}, v12",
        lit(TANH_F32_LN2_HI_BITS)
    ));
    out.line("v_sub_f32 v14, v11, v13");
    out.line(&format!(
        "v_mul_f32 v13, {}, v12",
        lit(TANH_F32_LN2_LO_BITS)
    ));
    out.line("v_sub_f32 v14, v14, v13");
    out.comment("e = (1 + (r + r * r * q)) * 2^k, then 1 - 2 / (e + 1) (v18)");
    out.line("v_mul_f32 v15, v14, v14");
    horner(&mut out, 16, 14, &TANH_F32_EXP_COEFFICIENTS);
    out.line("v_mul_f32 v15, v15, v16");
    out.line("v_add_f32 v15, v14, v15");
    out.line("v_add_f32 v15, 1.0, v15");
    out.line("v_cvt_i32_f32 v16, v12");
    out.line("v_add_nc_u32 v16, 0x7f, v16");
    out.line("v_lshlrev_b32 v16, 23, v16");
    out.line("v_mul_f32 v15, v15, v16");
    out.line("v_add_f32 v15, 1.0, v15");
    out.line("v_mov_b32 v17, 2.0");
    divide_f32(&mut out, 18, 17, 15, [30, 31, 32, 33, 34]);
    out.line("v_sub_f32 v18, 1.0, v18");
    out.label(".Lnear");
    out.line("s_mov_b32 exec_lo, s14");
    out.comment("y: far, the near form below 0.625, a below 2^-12, 1 from 9.5 (v19); the sign of t put back");
    out.line(&format!(
        "v_cmp_gt_f32 vcc_lo, {}, v7",
        lit(TANH_F32_NEAR_BITS)
    ));
    out.line("v_cndmask_b32 v19, v18, v10, vcc_lo");
    out.line(&format!(
        "v_cmp_gt_f32 vcc_lo, {}, v7",
        lit(TANH_F32_SMALL_BITS)
    ));
    out.line("v_cndmask_b32 v19, v19, v7, vcc_lo");
    out.line("v_mov_b32 v20, 1.0");
    out.line(&format!(
        "v_cmp_le_f32 vcc_lo, {}, v7",
        lit(TANH_F32_SATURATION_BITS)
    ));
    out.line("v_cndmask_b32 v19, v19, v20, vcc_lo");
    out.line("v_and_b32 v21, 0x80000000, v6");
    out.line("v_or_b32 v19, v19, v21");
    out.comment("cap * y, one product; a NaN and both infinities stored as they were");
    out.line("v_mul_f32 v19, s7, v19");
    out.line("v_and_b32 v22, 0x7fffffff, v3");
    out.line("v_cmp_gt_u32 vcc_lo, 0x7f800000, v22");
    out.line("v_cndmask_b32 v3, v3, v19, vcc_lo");
    out.line("global_store_dword v2, v3, s[4:5]");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The transcribed constants are `tenta_numerics`' bit for bit**, so the program cannot drift
    /// from the definition the CPU oracle runs.
    #[test]
    fn the_constants_are_the_definitions() {
        use tenta_numerics as n;
        assert_eq!(ERF_SATURATION_BITS, n::ERF_SATURATION_BITS);
        assert_eq!(ERF_NEAR_BITS, n::ERF_NEAR_BITS);
        assert_eq!(ERF_FAR_SCALE_BITS, n::ERF_FAR_SCALE_BITS);
        assert_eq!(ERF_FAR_SHIFT_BITS, n::ERF_FAR_SHIFT_BITS);
        assert_eq!(ERF_FAR_BITS, n::ERF_FAR_BITS);
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(EXP_COEFFICIENTS.to_vec(), bits(&n::TENTA_EXP_COEFFICIENTS));
        assert_eq!(EXP_LN2_HI, n::LN2_HI_PART.to_bits());
        assert_eq!(EXP_LN2_LO, n::LN2_LO_PART.to_bits());
        assert_eq!(bits(&TANH_COEFFICIENTS), bits(&n::TENTA_TANH_COEFFICIENTS));
        assert_eq!(TANH_SATURATION, n::TANH_SATURATION);
        assert_eq!(TANH_SERIES_BOUND, n::TANH_SERIES_BOUND);
        assert_eq!(bits(&SIN_COEFFICIENTS), bits(&n::TENTA_SIN_COEFFICIENTS));
        assert_eq!(bits(&COS_COEFFICIENTS), bits(&n::TENTA_COS_COEFFICIENTS));
        assert_eq!(PIO2_1, n::PIO2_1.to_bits());
        assert_eq!(PIO2_2, n::PIO2_2.to_bits());
        assert_eq!(PIO2_3, n::PIO2_3.to_bits());
        assert_eq!(TWO_OVER_PI, n::TWO_OVER_PI.to_bits());
        assert_eq!(TRIG_LIMIT, n::TRIG_LIMIT.to_bits());
        assert_eq!(SOFTPLUS_LINEAR, n::SOFTPLUS_LINEAR);
        assert_eq!(SOFTPLUS_TINY, n::SOFTPLUS_TINY);
        assert_eq!(LN1P_SERIES_BOUND, n::LN1P_SERIES_BOUND);
        assert_eq!(bits(&LN1P_COEFFICIENTS), bits(&n::TENTA_LN1P_COEFFICIENTS));
        assert_eq!(bits(&LN_COEFFICIENTS), bits(&n::TENTA_LN_COEFFICIENTS));
        assert_eq!(SQRT_2, n::SQRT_2.to_bits());
        assert_eq!(TANH_F32_SMALL_BITS, n::TANH_F32_SMALL_BITS);
        assert_eq!(TANH_F32_NEAR_BITS, n::TANH_F32_NEAR_BITS);
        assert_eq!(TANH_F32_SATURATION_BITS, n::TANH_F32_SATURATION_BITS);
        assert_eq!(TANH_F32_NEAR_COEFFICIENTS, n::TANH_F32_NEAR_COEFFICIENTS);
        assert_eq!(TANH_F32_EXP_COEFFICIENTS, n::TANH_F32_EXP_COEFFICIENTS);
        assert_eq!(TANH_F32_INV_LN2_BITS, n::TANH_F32_INV_LN2_BITS);
        assert_eq!(TANH_F32_LN2_HI_BITS, n::TANH_F32_LN2_HI_BITS);
        assert_eq!(TANH_F32_LN2_LO_BITS, n::TANH_F32_LN2_LO_BITS);
        // exp's private constants, through its value at the points that pin them
        assert_eq!(
            n::tenta_exp(f64::from_bits(EXP_OVERFLOW) * 1.000_000_1),
            f64::INFINITY
        );
        assert_eq!(
            n::tenta_exp(f64::from_bits(EXP_UNDERFLOW) * 1.000_000_1),
            0.0
        );
        assert_eq!(f64::from_bits(EXP_INV_LN2), 1.0 / core::f64::consts::LN_2);
    }
}
