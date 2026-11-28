// =============================================================================
// File: graph_common.rs
// Description: What the tensor-graph programs (TF-P02-080 S6 and profile version 3) share: the workgroup width, the exact unsigned division by a host-computed multiplier, the flat-index prologue, the Relu select, the sigmoid sequence the S6 packet fixes, the HardSigmoid selects and the correctly rounded square root, each written once so the programs cannot drift apart.
// Example: kernels::graph_common::sigmoid(&mut out, 3, 4)
// =============================================================================

use crate::asm::Source;

/// Threads of every graph program's workgroup, one output element (or pixel) a thread.
///
/// Bound to the backend's `GRAPH_THREADS` by `--check`'s constant table: the host turns an element
/// count into a workgroup count by this number and the program turns a workgroup identifier back
/// into the first element by the same shift.
pub const THREADS: u32 = 256;

/// The shift that multiplies a workgroup identifier by [`THREADS`].
pub const THREADS_SHIFT: u32 = THREADS.trailing_zeros();

const _: () = assert!(THREADS.is_power_of_two());

/// **`q = v / d` for `v < 2³¹`, as `mulhi(2v, m) >> l`**, with the host's `m = ⌈2³¹⁺ˡ / d⌉` and
/// `l = ⌈log₂ d⌉` (the backend's `graph_program::Divisor`).
///
/// The error of `m` is below `d ≤ 2ˡ`, so `v · (m·d − 2³¹⁺ˡ) < 2³¹⁺ˡ` for every `v < 2³¹` and
/// the quotient is exact; `m < 2³²` for every `d ≥ 1`. The doubled numerator puts the shift at
/// `32 + l` instead of `31 + l`, so `d = 1` (`m = 2³¹`) needs no special case. No float
/// reciprocal is involved, so no correction step is needed and none can be one short.
///
/// Vector form: `quotient = value / divisor`, `value` a VGPR, `magic` and `shift` SGPRs.
pub fn divide_vector(out: &mut Source, value: u32, magic: u32, shift: u32, quotient: u32) {
    out.line(&format!("v_lshlrev_b32 v{quotient}, 1, v{value}"));
    out.line(&format!("v_mul_hi_u32 v{quotient}, v{quotient}, s{magic}"));
    out.line(&format!("v_lshrrev_b32 v{quotient}, s{shift}, v{quotient}"));
}

/// The same division on the scalar unit, for a workgroup identifier.
pub fn divide_scalar(out: &mut Source, value: &str, magic: u32, shift: u32, quotient: u32) {
    out.line(&format!("s_lshl_b32 s{quotient}, {value}, 1"));
    out.line(&format!("s_mul_hi_u32 s{quotient}, s{quotient}, s{magic}"));
    out.line(&format!("s_lshr_b32 s{quotient}, s{quotient}, s{shift}"));
}

/// **The flat element index and its bound**: `v{index} = ttmp9 · 256 + v0`, and the lanes at or
/// past `s{count}` leave the program. `s{scratch}` and `s{saved}` are clobbered.
pub fn flat_prologue(out: &mut Source, index: u32, count: u32, scratch: u32, saved: u32) {
    out.comment("the element this thread writes: the workgroup's first, then the lane");
    out.line(&format!("s_lshl_b32 s{scratch}, ttmp9, {THREADS_SHIFT}"));
    out.line(&format!("v_add_u32 v{index}, s{scratch}, v0"));
    out.line(&format!("v_cmp_gt_u32 vcc_lo, s{count}, v{index}"));
    out.line(&format!("s_and_saveexec_b32 s{saved}, vcc_lo"));
    out.line("s_cbranch_execz .Ldone");
}

/// **Relu-6 as a select, never a maximum**: `x` where `x > 0` or `x` is NaN, else `+0`.
///
/// `v_cmp_nge_f32 0, x` is `¬(0 ≥ x)`, true exactly for `x > 0` and for an unordered `x`, so a
/// NaN is kept and `−0` becomes `+0` (an IEEE `max(x, 0)` would keep `−0` or drop the NaN, the
/// packet's M3).
pub fn relu(out: &mut Source, value: u32) {
    out.line(&format!("v_cmp_nge_f32 vcc_lo, 0, v{value}"));
    out.line(&format!("v_cndmask_b32 v{value}, 0, v{value}, vcc_lo"));
}

/// The VGPRs [`sigmoid`] uses after its first, so a caller can place it.
pub const SIGMOID_SCRATCH: u32 = 9;

/// `log₂ e`'s leading twelve significant bits, `1.4423828125`.
pub const LOG2E_HIGH: &str = "0x3fb8a000";
/// The rest of `log₂ e`, `3.1222839e-4`; `LOG2E_HIGH + LOG2E_LOW` is `log₂ e` within `7.2e-12`.
pub const LOG2E_LOW: &str = "0x39a3b296";
/// The twelve-bit mask that leaves `t_hi` with at most twelve significant bits.
const HIGH_MASK: &str = "0xfffff000";
/// `256.0`: the magnitude past which σ is exactly `0` or `1` in binary32.
const CLAMP: &str = "0x43800000";
/// `−256.0`.
const CLAMP_NEGATIVE: &str = "0xc3800000";

/// **Sigmoid-6, the S6 packet's AMD sequence** (section 4), in place on `v{value}`, with the
/// [`SIGMOID_SCRATCH`] registers from `v{scratch}` clobbered.
///
/// 1. `t = −x`; `t_hi = t & 0xfffff000`; `t_lo = t − t_hi` (exact);
/// 2. `p_hi = t_hi · L_hi` (exact: twelve by twelve significant bits); `p_lo = t_lo · L_lo`, then
///    `fma(t_lo, L_hi, p_lo)`, then `fma(t_hi, L_lo, p_lo)`, in that order;
/// 3. `n = rndne(p_hi)`; `r = (p_hi − n) + p_lo`; `e = ldexp(exp2(r), n)`;
/// 4. `d = 1 + e`; `q = rcp(d)`; `err = fma(−d, q, 1)`; `y = fma(err, q, q)`.
///
/// **Two guards the packet's prose states and its step list did not deliver**, recorded in the
/// S6-AMD-1 evidence for the PM:
///
/// - `t` is held to `[−256, 256]` by compare-and-select before the split (a NaN compares false
///   and passes through). For `x = ±∞` the split itself gives `∞ − ∞ = NaN`; past `|x| = 256`
///   the binary64 reference is exactly `0` or `1` in binary32 and so is this sequence.
/// - where `e = +∞` (`p_hi ≥ 128`, `x ≤ −88.72`) the Newton step is `fma(−∞, 0, 1) = NaN`; the
///   packet's "`e = +∞` and `y = +0`" is applied as a select. There `|y_ref| < 2⁻¹²⁶`, which the
///   flush clause of `ulp4-or-flush` admits.
///
/// NaN propagates through every other step: every operation of the sequence is IEEE on a NaN.
pub fn sigmoid(out: &mut Source, value: u32, scratch: u32) {
    let [t, hi, lo, p_hi, p_lo, n, e, d, q] = std::array::from_fn(|k| scratch + k as u32);
    out.comment("sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)");
    out.line(&format!("v_xor_b32 v{t}, 0x80000000, v{value}"));
    out.line(&format!("v_mov_b32 v{hi}, {CLAMP}"));
    out.line(&format!("v_cmp_lt_f32 vcc_lo, {CLAMP}, v{t}"));
    out.line(&format!("v_cndmask_b32 v{t}, v{t}, v{hi}, vcc_lo"));
    out.line(&format!("v_mov_b32 v{hi}, {CLAMP_NEGATIVE}"));
    out.line(&format!("v_cmp_gt_f32 vcc_lo, {CLAMP_NEGATIVE}, v{t}"));
    out.line(&format!("v_cndmask_b32 v{t}, v{t}, v{hi}, vcc_lo"));
    out.comment("t_hi: twelve significant bits; t_lo = t - t_hi exactly");
    out.line(&format!("v_and_b32 v{hi}, {HIGH_MASK}, v{t}"));
    out.line(&format!("v_sub_f32 v{lo}, v{t}, v{hi}"));
    out.comment("p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo");
    out.line(&format!("v_mul_f32 v{p_hi}, {LOG2E_HIGH}, v{hi}"));
    out.line(&format!("v_mul_f32 v{p_lo}, {LOG2E_LOW}, v{lo}"));
    out.line(&format!("v_fmac_f32 v{p_lo}, {LOG2E_HIGH}, v{lo}"));
    out.line(&format!("v_fmac_f32 v{p_lo}, {LOG2E_LOW}, v{hi}"));
    out.comment("n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)");
    out.line(&format!("v_rndne_f32 v{n}, v{p_hi}"));
    out.line(&format!("v_sub_f32 v{p_hi}, v{p_hi}, v{n}"));
    out.line(&format!("v_add_f32 v{p_hi}, v{p_hi}, v{p_lo}"));
    out.line(&format!("v_exp_f32 v{e}, v{p_hi}"));
    out.line("s_nop 1");
    out.line(&format!("v_cvt_i32_f32 v{n}, v{n}"));
    out.line(&format!("v_ldexp_f32 v{e}, v{e}, v{n}"));
    out.comment("d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)");
    out.line(&format!("v_add_f32 v{d}, 1.0, v{e}"));
    out.line(&format!("v_rcp_f32 v{q}, v{d}"));
    out.line("s_nop 1");
    out.line(&format!("v_fma_f32 v{t}, -v{d}, v{q}, 1.0"));
    out.line(&format!("v_fma_f32 v{value}, v{t}, v{q}, v{q}"));
    out.comment("e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN");
    out.line(&format!("v_mov_b32 v{t}, 0"));
    out.line(&format!("v_cmp_eq_f32 vcc_lo, 0x7f800000, v{e}"));
    out.line(&format!("v_cndmask_b32 v{value}, v{value}, v{t}, vcc_lo"));
}

/// **HardSigmoid-6 (`hardsigmoid-6-s10-v1`)**, in place on `v{value}`: `v = f32(f32(alpha · x) + beta)`
/// (a `v_mul_f32` then a `v_add_f32`, never fused, the CPU oracle's two roundings), then
/// `t = 1` where `v > 1` or `v` is NaN, else `v`, then `t` where `t > 0`, else `+0`.
///
/// Both clamps are selects: `v_cmp_ge_f32 1, v` is false for a NaN, so a NaN becomes `1.0`, and
/// `v_cmp_lt_f32 0, t` is false for `−0`, so `−0` becomes `+0`, as the oracle's comparisons do (an
/// IEEE `min`/`max` would drop the NaN instead). `alpha` and `beta` are SGPRs.
pub fn hardsigmoid(out: &mut Source, value: u32, alpha: u32, beta: u32) {
    out.comment("hardsigmoid: v = (alpha * x) + beta, each rounded");
    out.line(&format!("v_mul_f32 v{value}, s{alpha}, v{value}"));
    out.line(&format!("v_add_f32 v{value}, s{beta}, v{value}"));
    out.comment("t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)");
    out.line(&format!("v_cmp_ge_f32 vcc_lo, 1.0, v{value}"));
    out.line(&format!("v_cndmask_b32 v{value}, 1.0, v{value}, vcc_lo"));
    out.comment("y = t > 0 ? t : +0");
    out.line(&format!("v_cmp_lt_f32 vcc_lo, 0, v{value}"));
    out.line(&format!("v_cndmask_b32 v{value}, 0, v{value}, vcc_lo"));
}

/// The VGPRs [`sqrt`] uses after its first.
pub const SQRT_SCRATCH: u32 = 5;

/// `2⁻⁹⁶`: below it the argument is scaled up before the hardware square root.
const SQRT_SCALE_THRESHOLD: &str = "0x0f800000";
/// `2³²`, the scale up.
const SQRT_SCALE_UP: &str = "0x4f800000";
/// `2⁻¹⁶`, the scale back down (the square root of `2⁻³²`).
const SQRT_SCALE_DOWN: &str = "0x37800000";
/// `v_cmp_class_f32`'s mask for `−0`, `+0` and `+∞` (bits 5, 6 and 9).
const SQRT_CLASS_ZERO_OR_INFINITY: &str = "0x260";

/// **The correctly rounded binary32 square root**, in place on `v{value}`, with the
/// [`SQRT_SCRATCH`] registers from `v{scratch}` and `s{saved}` clobbered: LLVM's AMDGPU
/// expansion of an IEEE `sqrt` with denormals kept (the one `-fno-fast-math` code gets).
///
/// `v_sqrt_f32` alone is within one ulp, not correctly rounded. So: an argument below `2⁻⁹⁶` is
/// scaled by `2³²` first (exactly, so a subnormal is a normal); `s = v_sqrt_f32(x)`; the
/// neighbours `s↓` and `s↑` one bit pattern either side give the residuals `x − s↓ · s` and
/// `x − s↑ · s` in one fused rounding each; `s↓` is taken where the first is at most zero and `s↑`
/// where the second is above zero; the scale is undone by `2⁻¹⁶` (exact); and a zero or `+∞`
/// argument answers itself. A negative argument and a NaN answer NaN (every compare on a NaN
/// residual is false). The on-card check holds it against the host's `f32::sqrt` bit for bit.
pub fn sqrt(out: &mut Source, value: u32, scratch: u32, saved: u32) {
    let [s, down, up, rd, ru] = std::array::from_fn(|k| scratch + k as u32);
    out.comment("sqrt: an argument below 2^-96 is scaled by 2^32 first");
    out.line(&format!(
        "v_cmp_gt_f32 vcc_lo, {SQRT_SCALE_THRESHOLD}, v{value}"
    ));
    out.line(&format!("s_mov_b32 s{saved}, vcc_lo"));
    out.line(&format!("v_mul_f32 v{s}, {SQRT_SCALE_UP}, v{value}"));
    out.line(&format!("v_cndmask_b32 v{value}, v{value}, v{s}, vcc_lo"));
    out.comment("s = v_sqrt_f32(x), within one ulp; its neighbours and their residuals");
    out.line(&format!("v_sqrt_f32 v{s}, v{value}"));
    out.line("s_nop 1");
    out.line(&format!("v_add_nc_u32 v{down}, -1, v{s}"));
    out.line(&format!("v_fma_f32 v{rd}, -v{down}, v{s}, v{value}"));
    out.line(&format!("v_add_nc_u32 v{up}, 1, v{s}"));
    out.line(&format!("v_fma_f32 v{ru}, -v{up}, v{s}, v{value}"));
    out.comment("s = residual(s-) <= 0 ? s- : s; then s = residual(s+) > 0 ? s+ : s");
    out.line(&format!("v_cmp_ge_f32 vcc_lo, 0, v{rd}"));
    out.line(&format!("v_cndmask_b32 v{s}, v{s}, v{down}, vcc_lo"));
    out.line(&format!("v_cmp_lt_f32 vcc_lo, 0, v{ru}"));
    out.line(&format!("v_cndmask_b32 v{s}, v{s}, v{up}, vcc_lo"));
    out.comment("the scale undone where it was applied");
    out.line(&format!("v_mul_f32 v{down}, {SQRT_SCALE_DOWN}, v{s}"));
    out.line(&format!("s_mov_b32 vcc_lo, s{saved}"));
    out.line(&format!("v_cndmask_b32 v{s}, v{s}, v{down}, vcc_lo"));
    out.comment("a zero or +inf argument answers itself");
    out.line(&format!("v_mov_b32 v{down}, {SQRT_CLASS_ZERO_OR_INFINITY}"));
    out.line(&format!("v_cmp_class_f32 vcc_lo, v{value}, v{down}"));
    out.line(&format!("v_cndmask_b32 v{value}, v{s}, v{value}, vcc_lo"));
}
