// =============================================================================
// File: vits.rs
// Description: The Piper VITS voice's gfx1201 programs (TF-P02-082, ABI 35 group 34): the 1-D convolution (groups, dilation, a leaky ReLU on its input, a bias and a residual), the strided transposed convolution, the channel LayerNorm, the pointwise steps (sums, the leaky and plain ReLU, a division, the flow's affine, the flip, the embedding, tanh, GELU, the WaveNet gate and the prior's expansion), the windowed relative-position attention and the inverse rational-quadratic spline. Every tensor is f32, [channels][time] row-major.
// Example: kernel-forge vits-conv backends/amd/asm/vits_conv_gfx1201_v1.s
// =============================================================================

//! **The order is the CPU voice's, rounding for rounding** (`tenta-reference::vits`). A convolution
//! output starts at `+0` and takes `acc = f32(acc + f32(w · x))` — a `v_mul_f32` then a
//! `v_add_f32`, never fused — over the group's input channels and then the kernel taps ascending, a
//! tap outside the input taking nothing; then the bias, then the residual. The transposed
//! convolution sums its input channels ascending, then its taps ascending. LayerNorm sums its
//! channels in order and divides and takes the square root correctly rounded. Every sum the voice
//! makes in a fixed order (the attention's dot products, its softmax denominator and its weighted
//! sum, the spline's softmax and knots) is made in that order here, one rounding a step.
//!
//! **Transcendentals are the contract's** (`tenta-numerics`): `exp` is `f32(tenta_exp(f64(x)))`,
//! `tanh` is `f32(tenta_tanh(f64(x)))`, the spline's `ln` is `tenta-numerics`' mantissa-split
//! logarithm of an argument at least one, and GELU's `erf` is the CPU voice's own Chebyshev form
//! with `tenta_exp` for its exponential, every step one IEEE binary64 operation in the order those
//! definitions state, never fused. The CPU voice calls the platform's `libm`, so where its
//! transcendental differs from the contract's in the last bit, the two voices differ there; the
//! backend's references (`kernels::piper`) state the contract's arithmetic exactly.
//!
//! **Kernel arguments.** Every program reads its block from `s[0:1]` and its workgroup from
//! `ttmp9`; the block layouts are documented at each program and mirrored by the backend's
//! `kernels::piper` builders.

use super::graph_common::{THREADS_SHIFT, divide_scalar, divide_vector, flat_prologue, sqrt};
use super::sampling::divide_f32;
use crate::asm::Source;

/// Output channels one convolution wave accumulates (the transposed one's too).
pub const CONV_TILE: u32 = 16;
/// Time steps one convolution wave covers: two a lane.
pub const CONV_STEPS: u32 = 64;
/// The convolutions' flag bits.
pub const CONV_BIAS: u32 = 1;
pub const CONV_RESIDUAL: u32 = 2;
pub const CONV_SLOPE: u32 = 4;

/// The pointwise program's operations.
pub const OP_ADD: u32 = 0;
pub const OP_SUB: u32 = 1;
pub const OP_RELU: u32 = 2;
pub const OP_LEAKY: u32 = 3;
pub const OP_DIVIDE: u32 = 4;
pub const OP_AFFINE: u32 = 5;
pub const OP_COPY: u32 = 6;
pub const OP_FLIP: u32 = 7;
pub const OP_EMBED: u32 = 8;
pub const OP_TANH: u32 = 9;
pub const OP_GELU: u32 = 10;
pub const OP_GATE: u32 = 11;
pub const OP_EXPAND: u32 = 12;

/// Bytes of the attention's local memory: the scaled query (up to 128 channels) and the scores
/// (up to [`ATTENTION_MAX_TOKENS`]).
pub const ATTENTION_MAX_TOKENS: u32 = 1024;
pub const ATTENTION_MAX_KEY_CHANNELS: u32 = 128;
pub const ATTENTION_LDS_BYTES: u32 = 4 * (ATTENTION_MAX_KEY_CHANNELS + ATTENTION_MAX_TOKENS);
const SCORES_AT: u32 = 4 * ATTENTION_MAX_KEY_CHANNELS;

// ---- binary64 helpers ------------------------------------------------------------------------

/// `tenta-exp` v1's constants (`tenta_numerics`' private constants, transcribed): `1 / ln 2`,
/// `ln 2` high and low, the overflow and the underflow bound.
const INV_LN2: u64 = 0x3FF7_1547_652B_82FE;
const LN2_HI: u64 = 0x3FE6_2E42_FEE0_0000;
const LN2_LO: u64 = 0x3DEA_39EF_3579_3C76;
const EXP_OVERFLOW: u64 = 0x4086_2E42_FEFA_39EF;
const EXP_UNDERFLOW: u64 = 0xC087_4910_D52D_3052;
/// `cₙ = 1/n!`, `n = 0 … 13` (`tenta_numerics::TENTA_EXP_COEFFICIENTS`).
const EXP_COEFFICIENTS: [u64; 14] = [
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

/// `tenta_numerics::TENTA_TANH_COEFFICIENTS`, each one binary64 division of two integers.
fn tanh_coefficients() -> [u64; 8] {
    [
        1.0_f64,
        -1.0 / 3.0,
        2.0 / 15.0,
        -17.0 / 315.0,
        62.0 / 2835.0,
        -1382.0 / 155_925.0,
        21_844.0 / 6_081_075.0,
        -929_569.0 / 638_512_875.0,
    ]
    .map(f64::to_bits)
}

/// `tenta_numerics::TENTA_LN_COEFFICIENTS`: `1 / (2n + 1)`, `n = 0 … 11`.
fn ln_coefficients() -> [u64; 12] {
    std::array::from_fn(|n| (1.0_f64 / (2 * n + 1) as f64).to_bits())
}

const SQRT_2_F64: u64 = 0x3FF6_A09E_667F_3BCD;

fn pair(base: u32) -> String {
    format!("v[{base}:{}]", base + 1)
}

/// `v[dst:dst+1] = bits`.
fn mov64(out: &mut Source, dst: u32, bits: u64) {
    out.line(&format!("v_mov_b32 v{dst}, 0x{:08x}", bits as u32));
    out.line(&format!(
        "v_mov_b32 v{}, 0x{:08x}",
        dst + 1,
        (bits >> 32) as u32
    ));
}

/// VGPRs [`exp64`] uses from its `base`.
const EXP64_SCRATCH: u32 = 14;

/// **`tenta-exp` v1** of `v[x:x+1]` into `v[result:result+1]`, every step one IEEE binary64
/// operation in `tenta_numerics::tenta_exp`'s order (the graph Softmax's port, its registers
/// named): `k = floor(x · INV_LN2 + 0.5)`, `r = (x − k·LN2_HI) − k·LN2_LO`, Horner from `c₁₃`, the
/// three-branch scaling, then NaN, overflow and underflow as selects. `x` and `result` are distinct;
/// `v[base..base+14)` and `s[mask..mask+3)` are clobbered.
fn exp64(out: &mut Source, x: u32, result: u32, base: u32, mask: u32) {
    let (c, k, r, tmp, pa, pb) = (base, base + 2, base + 4, base + 6, base + 8, base + 10);
    let (ki, kb) = (base + 12, base + 13);
    let (ia, ib, t2) = (tmp, tmp + 1, pb);
    let (nan, over, under) = (mask, mask + 1, mask + 2);
    out.comment("tenta-exp: NaN, above the overflow and below the underflow bound");
    out.line(&format!("v_cmp_u_f64_e64 s{nan}, {}, {}", pair(x), pair(x)));
    mov64(out, c, EXP_OVERFLOW);
    out.line(&format!(
        "v_cmp_lt_f64_e64 s{over}, {}, {}",
        pair(c),
        pair(x)
    ));
    mov64(out, c, EXP_UNDERFLOW);
    out.line(&format!(
        "v_cmp_gt_f64_e64 s{under}, {}, {}",
        pair(c),
        pair(x)
    ));
    out.comment("k = floor(x * INV_LN2 + 0.5)");
    mov64(out, c, INV_LN2);
    out.line(&format!("v_mul_f64 {}, {}, {}", pair(k), pair(c), pair(x)));
    out.line(&format!("v_add_f64 {}, 0.5, {}", pair(k), pair(k)));
    out.line(&format!("v_floor_f64 {}, {}", pair(k), pair(k)));
    out.line(&format!("v_cvt_i32_f64 v{ki}, {}", pair(k)));
    out.comment("r = (x - k * LN2_HI) - k * LN2_LO");
    mov64(out, c, LN2_HI);
    out.line(&format!("v_mul_f64 {}, {}, {}", pair(r), pair(c), pair(k)));
    out.line(&format!("v_add_f64 {}, {}, -{}", pair(r), pair(x), pair(r)));
    mov64(out, c, LN2_LO);
    out.line(&format!(
        "v_mul_f64 {}, {}, {}",
        pair(tmp),
        pair(c),
        pair(k)
    ));
    out.line(&format!(
        "v_add_f64 {}, {}, -{}",
        pair(r),
        pair(r),
        pair(tmp)
    ));
    out.comment("Horner from c13 down: p = c13, then p = p * r + c");
    mov64(out, result, EXP_COEFFICIENTS[13]);
    for n in (0..13).rev() {
        out.line(&format!(
            "v_mul_f64 {}, {}, {}",
            pair(result),
            pair(result),
            pair(r)
        ));
        mov64(out, c, EXP_COEFFICIENTS[n]);
        out.line(&format!(
            "v_add_f64 {}, {}, {}",
            pair(result),
            pair(c),
            pair(result)
        ));
    }
    out.comment("the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches");
    out.line(&format!("v_mov_b32 v{ia}, v{ki}"));
    out.line(&format!("v_mov_b32 v{ib}, 0"));
    out.line(&format!("v_mov_b32 v{kb}, 0x3ff"));
    out.line(&format!("v_add_nc_u32 v{t2}, 0xfffffc01, v{ki}"));
    out.line(&format!("v_cmp_lt_i32 vcc_lo, 0x3ff, v{ki}"));
    out.line(&format!("v_cndmask_b32 v{ia}, v{ia}, v{kb}, vcc_lo"));
    out.line(&format!("v_cndmask_b32 v{ib}, v{ib}, v{t2}, vcc_lo"));
    out.line(&format!("v_mov_b32 v{kb}, 0xfffffc18"));
    out.line(&format!("v_add_nc_u32 v{t2}, 0x3e8, v{ki}"));
    out.line(&format!("v_cmp_gt_i32 vcc_lo, 0xfffffc03, v{ki}"));
    out.line(&format!("v_cndmask_b32 v{ia}, v{ia}, v{t2}, vcc_lo"));
    out.line(&format!("v_cndmask_b32 v{ib}, v{ib}, v{kb}, vcc_lo"));
    out.line(&format!("v_add_nc_u32 v{ia}, 0x3ff, v{ia}"));
    out.line(&format!("v_lshlrev_b32 v{}, 20, v{ia}", pa + 1));
    out.line(&format!("v_mov_b32 v{pa}, 0"));
    out.line(&format!("v_add_nc_u32 v{ib}, 0x3ff, v{ib}"));
    out.line(&format!("v_lshlrev_b32 v{}, 20, v{ib}", pb + 1));
    out.line(&format!("v_mov_b32 v{pb}, 0"));
    out.line(&format!(
        "v_mul_f64 {}, {}, {}",
        pair(result),
        pair(result),
        pair(pa)
    ));
    out.line(&format!(
        "v_mul_f64 {}, {}, {}",
        pair(result),
        pair(result),
        pair(pb)
    ));
    out.comment("below the underflow bound +0, above the overflow bound +inf, NaN itself");
    out.line(&format!(
        "v_cndmask_b32_e64 v{result}, v{result}, 0, s{under}"
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{}, v{}, 0, s{under}",
        result + 1,
        result + 1
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{result}, v{result}, 0, s{over}"
    ));
    out.line(&format!("v_mov_b32 v{kb}, 0x7ff00000"));
    out.line(&format!(
        "v_cndmask_b32_e64 v{}, v{}, v{kb}, s{over}",
        result + 1,
        result + 1
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{result}, v{result}, v{x}, s{nan}"
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{}, v{}, v{}, s{nan}",
        result + 1,
        result + 1,
        x + 1
    ));
}

/// VGPRs [`divide64`] uses from its `base`.
const DIVIDE64_SCRATCH: u32 = 12;

/// `v[result] = v[num] / v[den]`, the correctly rounded binary64 quotient (the sampler's division
/// idiom, its scratch named). Clobbers `vcc_lo` and `v[base..base+12)`.
fn divide64(out: &mut Source, result: u32, num: u32, den: u32, base: u32) {
    let (a, b, c, d, e, f) = (base, base + 2, base + 4, base + 6, base + 8, base + 10);
    let (num, den) = (pair(num), pair(den));
    out.line(&format!(
        "v_div_scale_f64 {}, null, {den}, {den}, {num}",
        pair(a)
    ));
    out.line(&format!("v_rcp_f64 {}, {}", pair(b), pair(a)));
    out.line("s_nop 3");
    out.line(&format!(
        "v_fma_f64 {}, -{}, {}, 1.0",
        pair(c),
        pair(a),
        pair(b)
    ));
    out.line(&format!(
        "v_fma_f64 {}, {}, {}, {}",
        pair(b),
        pair(b),
        pair(c),
        pair(b)
    ));
    out.line(&format!(
        "v_fma_f64 {}, -{}, {}, 1.0",
        pair(c),
        pair(a),
        pair(b)
    ));
    out.line(&format!(
        "v_fma_f64 {}, {}, {}, {}",
        pair(b),
        pair(b),
        pair(c),
        pair(b)
    ));
    out.line(&format!(
        "v_div_scale_f64 {}, vcc_lo, {num}, {den}, {num}",
        pair(d)
    ));
    out.line(&format!("v_mul_f64 {}, {}, {}", pair(e), pair(d), pair(b)));
    out.line(&format!(
        "v_fma_f64 {}, -{}, {}, {}",
        pair(f),
        pair(a),
        pair(e),
        pair(d)
    ));
    out.line(&format!(
        "v_fma_f64 {}, {}, {}, {}",
        pair(e),
        pair(f),
        pair(b),
        pair(e)
    ));
    out.line(&format!(
        "v_fma_f64 {}, -{}, {}, {}",
        pair(f),
        pair(a),
        pair(e),
        pair(d)
    ));
    out.line(&format!(
        "v_div_fmas_f64 {}, {}, {}, {}",
        pair(f),
        pair(f),
        pair(b),
        pair(e)
    ));
    out.line(&format!(
        "v_div_fixup_f64 {}, {}, {den}, {num}",
        pair(result),
        pair(f)
    ));
}

/// VGPRs [`expf`] uses from its `base`: the argument and result pairs, then [`exp64`]'s.
const EXPF_SCRATCH: u32 = 4 + EXP64_SCRATCH;

/// `v{dst} = f32(tenta_exp(f64(v{src})))`. `dst` may be `src`.
fn expf(out: &mut Source, dst: u32, src: u32, base: u32, mask: u32) {
    out.line(&format!("v_cvt_f64_f32 {}, v{src}", pair(base)));
    exp64(out, base, base + 2, base + 4, mask);
    out.line(&format!("v_cvt_f32_f64 v{dst}, {}", pair(base + 2)));
}

/// VGPRs [`tanh64`] uses from its `base`.
const TANH64_SCRATCH: u32 = 22 + EXP64_SCRATCH + DIVIDE64_SCRATCH;

/// **`tenta-tanh` v1** of `v[x:x+1]` into `v[result:result+1]`: NaN itself, `±1` from `|x| ≥ 20`,
/// below `|x| < 0.0625` the odd series `x · P(x²)` (Horner from 0), otherwise `e = tenta_exp(2|x|)`,
/// `y = 1 − 2 / (e + 1)` with the sign of `x`. Both branches are computed and selected. Clobbers
/// `v[base..base+48)` and `s[mask..mask+6)`.
fn tanh64(out: &mut Source, x: u32, result: u32, base: u32, mask: u32) {
    let (a, q, p, c, ys, ta) = (base, base + 2, base + 4, base + 6, base + 8, base + 10);
    let (e, e1, two, d, y) = (base + 12, base + 14, base + 16, base + 18, base + 20);
    let (exp_scratch, divide_scratch) = (base + 22, base + 22 + EXP64_SCRATCH);
    let (saturated, small, negative) = (mask + 3, mask + 4, mask + 5);
    out.comment("tenta-tanh: a = |x|");
    out.line(&format!("v_mov_b32 v{a}, v{x}"));
    out.line(&format!("v_and_b32 v{}, 0x7fffffff, v{}", a + 1, x + 1));
    out.comment("the series: x * P(x * x), Horner from c7");
    out.line(&format!("v_mul_f64 {}, {}, {}", pair(q), pair(x), pair(x)));
    let coefficients = tanh_coefficients();
    mov64(out, p, coefficients[7]);
    for n in (0..7).rev() {
        out.line(&format!("v_mul_f64 {}, {}, {}", pair(p), pair(p), pair(q)));
        mov64(out, c, coefficients[n]);
        out.line(&format!("v_add_f64 {}, {}, {}", pair(p), pair(c), pair(p)));
    }
    out.line(&format!("v_mul_f64 {}, {}, {}", pair(ys), pair(x), pair(p)));
    out.comment("the exponential form: e = tenta_exp(2a), y = 1 - 2 / (e + 1), x's sign");
    out.line(&format!("v_add_f64 {}, {}, {}", pair(ta), pair(a), pair(a)));
    exp64(out, ta, e, exp_scratch, mask);
    out.line(&format!("v_add_f64 {}, 1.0, {}", pair(e1), pair(e)));
    mov64(out, two, 2.0_f64.to_bits());
    divide64(out, d, two, e1, divide_scratch);
    out.line(&format!("v_add_f64 {}, 1.0, -{}", pair(y), pair(d)));
    out.line(&format!("v_cmp_gt_f64_e64 s{negative}, 0, {}", pair(x)));
    out.line(&format!("v_xor_b32 v{c}, 0x80000000, v{}", y + 1));
    out.line(&format!(
        "v_cndmask_b32_e64 v{}, v{}, v{c}, s{negative}",
        y + 1,
        y + 1
    ));
    out.comment("the series below 0.0625, +-1 from 20, NaN itself");
    mov64(out, c, 0.0625_f64.to_bits());
    out.line(&format!(
        "v_cmp_gt_f64_e64 s{small}, {}, {}",
        pair(c),
        pair(a)
    ));
    mov64(out, c, 20.0_f64.to_bits());
    out.line(&format!(
        "v_cmp_le_f64_e64 s{saturated}, {}, {}",
        pair(c),
        pair(a)
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{result}, v{y}, v{ys}, s{small}"
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{}, v{}, v{}, s{small}",
        result + 1,
        y + 1,
        ys + 1
    ));
    out.line(&format!("v_mov_b32 v{c}, 0x3ff00000"));
    out.line(&format!("v_mov_b32 v{}, 0xbff00000", c + 1));
    out.line(&format!(
        "v_cndmask_b32_e64 v{c}, v{c}, v{}, s{negative}",
        c + 1
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{result}, v{result}, 0, s{saturated}"
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{}, v{}, v{c}, s{saturated}",
        result + 1,
        result + 1
    ));
    out.line(&format!(
        "v_cmp_u_f64_e64 s{saturated}, {}, {}",
        pair(x),
        pair(x)
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{result}, v{result}, v{x}, s{saturated}"
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{}, v{}, v{}, s{saturated}",
        result + 1,
        result + 1,
        x + 1
    ));
}

/// VGPRs [`tanhf`] uses from its `base`.
const TANHF_SCRATCH: u32 = 4 + TANH64_SCRATCH;

/// `v{dst} = f32(tenta_tanh(f64(v{src})))`. `dst` may be `src`.
fn tanhf(out: &mut Source, dst: u32, src: u32, base: u32, mask: u32) {
    out.line(&format!("v_cvt_f64_f32 {}, v{src}", pair(base)));
    tanh64(out, base, base + 2, base + 4, mask);
    out.line(&format!("v_cvt_f32_f64 v{dst}, {}", pair(base + 2)));
}

/// VGPRs [`lnf_at_least_one`] uses from its `base`.
const LNF_SCRATCH: u32 = 20 + DIVIDE64_SCRATCH;

/// `v{dst} = f32(ln(f64(v{src})))` for `v{src} ≥ 1` by `tenta-numerics`' mantissa split: `u = m ·
/// 2ᵉ` with `m` in `[√2/2, √2)`, `s = (m − 1) / (m + 1)`, `ln m = 2s · P(s²)` (Horner from `1/23`),
/// `ln u = e·LN2_HI + (e·LN2_LO + ln m)`; `+∞` answers itself. Clobbers `v[base..base+32)`, `vcc_lo`
/// and `s{mask}`.
fn lnf_at_least_one(out: &mut Source, dst: u32, src: u32, base: u32, mask: u32) {
    let (u, m, num, den, s, q, p, c) = (
        base,
        base + 2,
        base + 4,
        base + 6,
        base + 8,
        base + 10,
        base + 12,
        base + 14,
    );
    let (exponent, half) = (base + 16, base + 17);
    let result = base + 18;
    let divide_scratch = base + 20;
    out.comment("ln of an argument at least one: u = m * 2^e, m in [sqrt2/2, sqrt2)");
    out.line(&format!("v_cvt_f64_f32 {}, v{src}", pair(u)));
    out.line(&format!("v_bfe_u32 v{exponent}, v{}, 20, 11", u + 1));
    out.line(&format!(
        "v_add_nc_u32 v{exponent}, 0xfffffc01, v{exponent}"
    ));
    out.line(&format!("v_mov_b32 v{m}, v{u}"));
    out.line(&format!("v_and_b32 v{}, 0x000fffff, v{}", m + 1, u + 1));
    out.line(&format!("v_or_b32 v{}, 0x3ff00000, v{}", m + 1, m + 1));
    mov64(out, c, SQRT_2_F64);
    out.line(&format!(
        "v_cmp_lt_f64_e64 s{mask}, {}, {}",
        pair(c),
        pair(m)
    ));
    out.line(&format!("v_mul_f64 {}, 0.5, {}", pair(num), pair(m)));
    out.line(&format!("v_cndmask_b32_e64 v{m}, v{m}, v{num}, s{mask}"));
    out.line(&format!(
        "v_cndmask_b32_e64 v{}, v{}, v{}, s{mask}",
        m + 1,
        m + 1,
        num + 1
    ));
    out.line(&format!("v_add_nc_u32 v{half}, 1, v{exponent}"));
    out.line(&format!(
        "v_cndmask_b32_e64 v{exponent}, v{exponent}, v{half}, s{mask}"
    ));
    out.comment("s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)");
    out.line(&format!("v_add_f64 {}, -1.0, {}", pair(num), pair(m)));
    out.line(&format!("v_add_f64 {}, 1.0, {}", pair(den), pair(m)));
    divide64(out, s, num, den, divide_scratch);
    out.line(&format!("v_mul_f64 {}, {}, {}", pair(q), pair(s), pair(s)));
    let coefficients = ln_coefficients();
    mov64(out, p, coefficients[11]);
    for n in (0..11).rev() {
        out.line(&format!("v_mul_f64 {}, {}, {}", pair(p), pair(p), pair(q)));
        mov64(out, c, coefficients[n]);
        out.line(&format!("v_add_f64 {}, {}, {}", pair(p), pair(c), pair(p)));
    }
    out.line(&format!("v_add_f64 {}, {}, {}", pair(s), pair(s), pair(s)));
    out.line(&format!("v_mul_f64 {}, {}, {}", pair(p), pair(s), pair(p)));
    out.comment("ln u = e * LN2_HI + (e * LN2_LO + ln m)");
    out.line(&format!("v_cvt_f64_i32 {}, v{exponent}", pair(num)));
    mov64(out, c, LN2_LO);
    out.line(&format!(
        "v_mul_f64 {}, {}, {}",
        pair(den),
        pair(num),
        pair(c)
    ));
    out.line(&format!(
        "v_add_f64 {}, {}, {}",
        pair(den),
        pair(den),
        pair(p)
    ));
    mov64(out, c, LN2_HI);
    out.line(&format!(
        "v_mul_f64 {}, {}, {}",
        pair(q),
        pair(num),
        pair(c)
    ));
    out.line(&format!(
        "v_add_f64 {}, {}, {}",
        pair(result),
        pair(q),
        pair(den)
    ));
    out.line(&format!("v_cvt_f32_f64 v{dst}, {}", pair(result)));
    out.comment("+inf answers itself");
    out.line(&format!("v_cmp_eq_f32_e64 s{mask}, 0x7f800000, v{src}"));
    out.line(&format!(
        "v_cndmask_b32_e64 v{dst}, v{dst}, v{src}, s{mask}"
    ));
}

/// The CPU voice's Chebyshev fit of `erfc` (Numerical Recipes), innermost coefficient first.
const ERF_INNER: [f64; 9] = [
    0.170_872_77,
    -0.822_152_23,
    1.488_515_87,
    -1.135_203_98,
    0.278_868_07,
    -0.186_288_06,
    0.096_784_18,
    0.374_091_96,
    1.000_023_68,
];
const ERF_HEAD: f64 = 1.265_512_23;

/// VGPRs [`erff`] uses from its `base`.
const ERFF_SCRATCH: u32 = 18 + EXP64_SCRATCH + DIVIDE64_SCRATCH;

/// `v{dst} = erf(v{src})` as the CPU voice computes it, in binary64 with `tenta_exp`: `z = |x|`,
/// `t = 1 / (1 + 0.5 z)`, `poly = (−z·z − 1.26551223) + t·(1.00002368 + t·(… + t·0.17087277))`,
/// `erfc = t · exp(poly)`, `±(1 − erfc)` by `x ≥ 0`, rounded to `f32`. `dst` may be `src`.
fn erff(out: &mut Source, dst: u32, src: u32, base: u32, mask: u32) {
    let (z, hz, den, one, t, acc, c, head) = (
        base,
        base + 2,
        base + 4,
        base + 6,
        base + 8,
        base + 10,
        base + 12,
        base + 14,
    );
    let poly = base + 16;
    let (exp_scratch, divide_scratch) = (base + 18, base + 18 + EXP64_SCRATCH);
    let result = hz;
    out.comment("erf: z = |x|, t = 1 / (1 + 0.5 z)");
    out.line(&format!("v_cvt_f64_f32 {}, v{src}", pair(z)));
    out.line(&format!("v_and_b32 v{}, 0x7fffffff, v{}", z + 1, z + 1));
    out.line(&format!("v_mul_f64 {}, 0.5, {}", pair(hz), pair(z)));
    out.line(&format!("v_add_f64 {}, 1.0, {}", pair(den), pair(hz)));
    mov64(out, one, 1.0_f64.to_bits());
    divide64(out, t, one, den, divide_scratch);
    out.comment("the inner polynomial, innermost first: acc = c + t * acc");
    mov64(out, acc, ERF_INNER[0].to_bits());
    for coefficient in &ERF_INNER[1..] {
        out.line(&format!(
            "v_mul_f64 {}, {}, {}",
            pair(acc),
            pair(t),
            pair(acc)
        ));
        mov64(out, c, coefficient.to_bits());
        out.line(&format!(
            "v_add_f64 {}, {}, {}",
            pair(acc),
            pair(c),
            pair(acc)
        ));
    }
    out.comment("poly = ((-z) * z - 1.26551223) + t * acc");
    out.line(&format!(
        "v_mul_f64 {}, -{}, {}",
        pair(head),
        pair(z),
        pair(z)
    ));
    mov64(out, c, (-ERF_HEAD).to_bits());
    out.line(&format!(
        "v_add_f64 {}, {}, {}",
        pair(head),
        pair(head),
        pair(c)
    ));
    out.line(&format!(
        "v_mul_f64 {}, {}, {}",
        pair(acc),
        pair(t),
        pair(acc)
    ));
    out.line(&format!(
        "v_add_f64 {}, {}, {}",
        pair(poly),
        pair(head),
        pair(acc)
    ));
    exp64(out, poly, acc, exp_scratch, mask);
    out.comment("erfc = t * exp(poly); value = 1 - erfc, x's sign");
    out.line(&format!(
        "v_mul_f64 {}, {}, {}",
        pair(acc),
        pair(t),
        pair(acc)
    ));
    out.line(&format!("v_add_f64 {}, 1.0, -{}", pair(result), pair(acc)));
    out.line(&format!("v_xor_b32 v{c}, 0x80000000, v{}", result + 1));
    out.line(&format!("v_cmp_le_f32_e64 s{mask}, 0, v{src}"));
    out.line(&format!(
        "v_cndmask_b32_e64 v{}, v{c}, v{}, s{mask}",
        result + 1,
        result + 1
    ));
    out.line(&format!("v_cvt_f32_f64 v{dst}, {}", pair(result)));
}

/// `f32` bits of `√2`, the CPU voice's GELU divisor (`std::f32::consts::SQRT_2`).
const SQRT_2_F32: u32 = 0x3FB5_04F3;

/// VGPRs [`gelu`] uses from its `base`.
const GELU_SCRATCH: u32 = 8 + ERFF_SCRATCH;

/// `v{value} = (0.5 · x) · (1 + erf(x / √2))` in place, each `f32` step rounded.
fn gelu(out: &mut Source, value: u32, base: u32, mask: u32) {
    let (root, quotient, half) = (base, base + 1, base + 2);
    out.line(&format!("v_mov_b32 v{root}, 0x{SQRT_2_F32:08x}"));
    divide_f32(
        out,
        quotient,
        value,
        root,
        [base + 3, base + 4, base + 5, base + 6, base + 7],
    );
    erff(out, quotient, quotient, base + 8, mask);
    out.line(&format!("v_add_f32 v{quotient}, 1.0, v{quotient}"));
    out.line(&format!("v_mul_f32 v{half}, 0.5, v{value}"));
    out.line(&format!("v_mul_f32 v{value}, v{half}, v{quotient}"));
}

/// VGPRs [`sigmoid`] uses from its `base`.
const SIGMOID_SCRATCH: u32 = 8 + EXPF_SCRATCH;

/// `v{value} = 1 / (1 + exp(−x))` in place, `exp` the contract's.
fn sigmoid(out: &mut Source, value: u32, base: u32, mask: u32) {
    let (negated, one) = (base, base + 1);
    out.line(&format!("v_xor_b32 v{negated}, 0x80000000, v{value}"));
    expf(out, negated, negated, base + 8, mask);
    out.line(&format!("v_add_f32 v{negated}, 1.0, v{negated}"));
    out.line(&format!("v_mov_b32 v{one}, 1.0"));
    divide_f32(
        out,
        value,
        one,
        negated,
        [base + 2, base + 3, base + 4, base + 5, base + 6],
    );
}

// ---- the convolution ------------------------------------------------------------------------------

/// The accumulators of channel `j` of a tile: the first step's in even registers from `v16`, the
/// second step's in the odd ones beside them, so a product's register and the accumulator it is
/// added to are of opposite parity, as a dual-issue pair asks.
const fn acc0(j: u32) -> u32 {
    16 + 2 * j
}

const fn acc1(j: u32) -> u32 {
    17 + 2 * j
}

/// The two product registers of [`products`]: banks two and one, so neither shares a bank with a
/// step's input (`v7`/`v51` bank three, `v8`/`v52` bank zero).
const PRODUCT0: u32 = 10;
const PRODUCT1: u32 = 13;

/// **One tap's products and sums for the tile, as dual-issue pairs**: for each channel `j`, `p0 =
/// w_j · x0` and `p1 = w_j · x1` rounded, then `acc0_j += p0` and `acc1_j += p1` rounded, each
/// accumulator still taking its products one tap after another in tap order, never fused. A product
/// of channel `j` issues beside the sum of channel `j − 1` (or the same channel's other step), which
/// reads only a product made one pair earlier, so the two halves of a pair never depend on each
/// other. `s[weights..weights+16)` are the tap's weights.
fn products(out: &mut Source, weights: u32, x0: u32, x1: u32) {
    let (p0, p1) = (PRODUCT0, PRODUCT1);
    out.line(&format!("v_mul_f32 v{p0}, s{weights}, v{x0}"));
    out.line(&format!(
        "v_dual_mul_f32 v{p1}, s{weights}, v{x1} :: v_dual_add_f32 v{}, v{}, v{p0}",
        acc0(0),
        acc0(0)
    ));
    for j in 1..CONV_TILE {
        let w = weights + j;
        out.line(&format!(
            "v_dual_mul_f32 v{p0}, s{w}, v{x0} :: v_dual_add_f32 v{}, v{}, v{p1}",
            acc1(j - 1),
            acc1(j - 1)
        ));
        out.line(&format!(
            "v_dual_mul_f32 v{p1}, s{w}, v{x1} :: v_dual_add_f32 v{}, v{}, v{p0}",
            acc0(j),
            acc0(j)
        ));
    }
    out.line(&format!(
        "v_add_f32 v{}, v{}, v{p1}",
        acc1(CONV_TILE - 1),
        acc1(CONV_TILE - 1)
    ));
}

/// `v{value}` = the input at position `v{position}` of the row at `s[base:base+1]`, or `+0` outside
/// `[0, s{bound})` (a negative position wraps past the bound); `v9` and `s47` are clobbered.
fn masked_load(out: &mut Source, position: u32, value: u32, bound: u32, base: u32, label: &str) {
    out.line(&format!("v_mov_b32 v{value}, 0"));
    out.line(&format!("v_cmp_gt_u32 vcc_lo, s{bound}, v{position}"));
    out.line("s_and_saveexec_b32 s47, vcc_lo");
    out.line(&format!("s_cbranch_execz {label}"));
    out.line(&format!("v_lshlrev_b32 v9, 2, v{position}"));
    out.line(&format!(
        "global_load_dword v{value}, v9, s[{base}:{}]",
        base + 1
    ));
    out.label(label);
    out.line("s_mov_b32 exec_lo, s47");
}

/// The leaky ReLU on the inputs `values` where the flags in `s21` ask for it (slope `s22`):
/// `x >= 0 ? x : x * slope`, each rounded once.
fn input_slope(out: &mut Source, values: &[u32], label: &str) {
    out.line(&format!(
        "s_bitcmp1_b32 s21, {}",
        CONV_SLOPE.trailing_zeros()
    ));
    out.line(&format!("s_cbranch_scc0 {label}"));
    for value in values {
        out.line(&format!("v_mul_f32 v{PRODUCT0}, s22, v{value}"));
        out.line(&format!("v_cmp_le_f32 vcc_lo, 0, v{value}"));
        out.line(&format!(
            "v_cndmask_b32 v{value}, v{PRODUCT0}, v{value}, vcc_lo"
        ));
    }
    out.label(label);
}

/// **The 1-D convolution** (`vits-conv`), one wave a workgroup: [`CONV_TILE`] output channels of
/// one group by [`CONV_STEPS`] time steps (two a lane, `t` and `t + 32`).
///
/// Kernarg block (128 bytes; the backend's `piper::ConvArgs`): `dst`, `x`, `w`, `bias`, `residual`
/// (8 each; a pointer the flags do not name is not read), then `C/g`, `M` (all output channels),
/// `Tin`, `Tout`, `K`, the dilation, the padding, the flags ([`CONV_BIAS`], [`CONV_RESIDUAL`],
/// [`CONV_SLOPE`]), the input's leaky slope (f32 bits), `M/g`, the weight row's length, the tiles a
/// group, the time blocks with their multiplier and shift, the tiles a group's multiplier and
/// shift, and five words of padding.
///
/// `w` is the weight transposed on the host to `[g][C/g][K][row]` (the row a group's output
/// channels, zero-padded to a multiple of [`CONV_TILE`]), so one tap of a tile is one
/// `s_load_dwordx16`; `bias` is padded likewise. Workgroup `(group · tiles + tile) · blocks + block`.
pub fn conv() -> String {
    let mut out = Source::new(
        "vits_conv_gfx1201_v1.s",
        "Project-owned gfx1201 Piper VITS 1-D convolution, f32 [channels][time]: one wave a workgroup, sixteen output channels of a group by sixty-four time steps, input channels then taps ascending as acc + f32(w * x) from +0 (never fused) with the padding taking nothing, an optional leaky ReLU on the input, then the bias and the residual; single-precision denormals kept.",
    );
    out.comment("s[4:5] dst, s[6:7] x, s[8:9] w, s[10:11] bias, s[12:13] residual");
    out.comment("s14 C/g, s15 M, s16 Tin, s17 Tout, s18 K, s19 dilation, s20 pad, s21 flags");
    out.comment("s22 slope, s23 M/g, s24 row, s25 tiles, s26 blocks, s27/s28 their divisor");
    out.comment("s29/s30 the tiles' divisor");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_load_dwordx16 s[20:35], s[0:1], 0x40");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("s36 = wg / blocks, s37 = block; s38 = group, s39 = tile");
    divide_scalar(&mut out, "ttmp9", 27, 28, 36);
    out.line("s_mul_i32 s37, s36, s26");
    out.line("s_sub_u32 s37, ttmp9, s37");
    divide_scalar(&mut out, "s36", 29, 30, 38);
    out.line("s_mul_i32 s39, s38, s25");
    out.line("s_sub_u32 s39, s36, s39");
    out.comment("s40 = the tile's first channel in its group, s41 = how many are real");
    out.line(&format!("s_mul_i32 s40, s39, {CONV_TILE}"));
    out.line("s_sub_u32 s41, s23, s40");
    out.line(&format!("s_min_u32 s41, s41, {CONV_TILE}"));
    out.comment("s42 = the tile's first output channel overall");
    out.line("s_mul_i32 s42, s38, s23");
    out.line("s_add_u32 s42, s42, s40");
    out.comment("x moves to the group's first input row");
    out.line("s_mul_i32 s43, s38, s14");
    out.line("s_mul_i32 s44, s43, s16");
    out.line("s_lshl_b32 s44, s44, 2");
    out.line("s_add_u32 s6, s6, s44");
    out.line("s_addc_u32 s7, s7, 0");
    out.comment("w moves to the group's first row, at the tile's first channel");
    out.line("s_mul_i32 s44, s43, s18");
    out.line("s_mul_i32 s44, s44, s24");
    out.line("s_add_u32 s44, s44, s40");
    out.line("s_lshl_b32 s44, s44, 2");
    out.line("s_add_u32 s8, s8, s44");
    out.line("s_addc_u32 s9, s9, 0");
    out.comment("s43 = a weight row in bytes, s44 = an input row in bytes, s48 = an output row");
    out.line("s_lshl_b32 s43, s24, 2");
    out.line("s_lshl_b32 s44, s16, 2");
    out.line("s_lshl_b32 s48, s17, 2");
    out.comment("dst and residual move to the tile's first output row, bias to its channel");
    out.line("s_mul_i32 s49, s42, s48");
    out.line("s_add_u32 s4, s4, s49");
    out.line("s_addc_u32 s5, s5, 0");
    out.line("s_add_u32 s12, s12, s49");
    out.line("s_addc_u32 s13, s13, 0");
    out.line("s_lshl_b32 s49, s42, 2");
    out.line("s_add_u32 s10, s10, s49");
    out.line("s_addc_u32 s11, s11, 0");
    out.comment("v1 = t0, v2 = t1 = t0 + 32; v3/v4 = their first input positions, t - pad");
    out.line(&format!("s_mul_i32 s49, s37, {CONV_STEPS}"));
    out.line("v_add_nc_u32 v1, s49, v0");
    out.line("v_add_nc_u32 v2, 32, v1");
    out.line("v_subrev_nc_u32 v3, s20, v1");
    out.line("v_subrev_nc_u32 v4, s20, v2");
    for j in 0..2 * CONV_TILE {
        out.line(&format!("v_mov_b32 v{}, 0", 16 + j));
    }
    out.comment("s50 = two weight rows in bytes, s51 = two dilations");
    out.line("s_lshl_b32 s50, s43, 1");
    out.line("s_lshl_b32 s51, s19, 1");
    out.comment("input channels of the group, ascending");
    out.line("s_mov_b32 s45, 0");
    out.label(".Lchannel");
    out.line("v_mov_b32 v5, v3");
    out.line("v_mov_b32 v6, v4");
    out.line("s_mov_b32 s46, 0");
    out.label(".Ltap");
    out.line("s_cmp_ge_u32 s46, s18");
    out.line("s_cbranch_scc1 .Lnext");
    out.line("s_sub_u32 s52, s18, s46");
    out.line("s_cmp_lt_u32 s52, 2");
    out.line("s_cbranch_scc1 .Lsingle");
    out.comment("two taps a wait: k into s[64:79] and v7/v8, k + 1 into s[80:95] and v51/v52");
    out.line("s_load_dwordx16 s[64:79], s[8:9], 0x0");
    out.line("s_load_dwordx16 s[80:95], s[8:9], s43");
    out.line("v_add_nc_u32 v53, s19, v5");
    out.line("v_add_nc_u32 v54, s19, v6");
    masked_load(&mut out, 5, 7, 16, 6, ".Lpair0");
    masked_load(&mut out, 6, 8, 16, 6, ".Lpair1");
    masked_load(&mut out, 53, 51, 16, 6, ".Lpair2");
    masked_load(&mut out, 54, 52, 16, 6, ".Lpair3");
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    input_slope(&mut out, &[7, 8, 51, 52], ".Lpair_sloped");
    products(&mut out, 64, 7, 8);
    products(&mut out, 80, 51, 52);
    out.line("s_add_u32 s8, s8, s50");
    out.line("s_addc_u32 s9, s9, 0");
    out.line("v_add_nc_u32 v5, s51, v5");
    out.line("v_add_nc_u32 v6, s51, v6");
    out.line("s_add_u32 s46, s46, 2");
    out.line("s_branch .Ltap");
    out.label(".Lsingle");
    out.line("s_load_dwordx16 s[64:79], s[8:9], 0x0");
    masked_load(&mut out, 5, 7, 16, 6, ".Lone0");
    masked_load(&mut out, 6, 8, 16, 6, ".Lone1");
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    input_slope(&mut out, &[7, 8], ".Lone_sloped");
    products(&mut out, 64, 7, 8);
    out.line("s_add_u32 s8, s8, s43");
    out.line("s_addc_u32 s9, s9, 0");
    out.line("v_add_nc_u32 v5, s19, v5");
    out.line("v_add_nc_u32 v6, s19, v6");
    out.line("s_add_u32 s46, s46, 1");
    out.line("s_branch .Ltap");
    out.label(".Lnext");
    out.line("s_add_u32 s6, s6, s44");
    out.line("s_addc_u32 s7, s7, 0");
    out.line("s_add_u32 s45, s45, 1");
    out.line("s_cmp_lt_u32 s45, s14");
    out.line("s_cbranch_scc1 .Lchannel");
    conv_epilogue(&mut out, true);
    out.finish()
}

/// The bias after the whole sum, then (for the forward convolution) the residual, and one store a
/// real channel and step: `v1`/`v2` are the steps (`v12`/`v13` their byte offsets in a row), `s41`
/// the real channels, `s48` a row's bytes, `s[4:5]` the first row, `s[10:11]` the bias and
/// `s[12:13]` the residual.
fn conv_epilogue(out: &mut Source, residual: bool) {
    out.comment("the bias, after the whole sum");
    out.line(&format!(
        "s_bitcmp1_b32 s21, {}",
        CONV_BIAS.trailing_zeros()
    ));
    out.line("s_cbranch_scc0 .Lunbiased");
    out.line("s_load_dwordx16 s[64:79], s[10:11], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    for j in 0..CONV_TILE {
        out.line(&format!(
            "v_add_f32 v{}, v{}, s{}",
            acc0(j),
            acc0(j),
            64 + j
        ));
        out.line(&format!(
            "v_add_f32 v{}, v{}, s{}",
            acc1(j),
            acc1(j),
            64 + j
        ));
    }
    out.label(".Lunbiased");
    out.line("v_lshlrev_b32 v12, 2, v1");
    out.line("v_lshlrev_b32 v13, 2, v2");
    for j in 0..CONV_TILE {
        out.line(&format!("s_cmp_le_u32 s41, {j}"));
        out.line("s_cbranch_scc1 .Ldone");
        for (step, offset, accumulator) in [(1, 12, acc0(j)), (2, 13, acc1(j))] {
            let label = format!(".Lstored{j}_{step}");
            out.line(&format!("v_cmp_gt_u32 vcc_lo, s17, v{step}"));
            out.line("s_and_saveexec_b32 s47, vcc_lo");
            out.line(&format!("s_cbranch_execz {label}"));
            if residual {
                let added = format!(".Lresidual{j}_{step}");
                out.line(&format!(
                    "s_bitcmp1_b32 s21, {}",
                    CONV_RESIDUAL.trailing_zeros()
                ));
                out.line(&format!("s_cbranch_scc0 {added}"));
                out.line(&format!("global_load_dword v14, v{offset}, s[12:13]"));
                out.line("s_waitcnt vmcnt(0)");
                out.line(&format!("v_add_f32 v{accumulator}, v{accumulator}, v14"));
                out.label(&added);
            }
            out.line(&format!(
                "global_store_dword v{offset}, v{accumulator}, s[4:5]"
            ));
            out.label(&label);
            out.line("s_mov_b32 exec_lo, s47");
        }
        out.line("s_add_u32 s4, s4, s48");
        out.line("s_addc_u32 s5, s5, 0");
        if residual {
            out.line("s_add_u32 s12, s12, s48");
            out.line("s_addc_u32 s13, s13, 0");
        }
    }
    out.label(".Ldone");
    out.line("s_endpgm");
}

/// **The transposed 1-D convolution** (`vits-conv-transpose`), one wave a workgroup:
/// [`CONV_TILE`] output channels by the output steps of one phase `r` (`o + pad ≡ r` modulo the
/// stride), two a lane, so every lane of a wave reads the same taps and the weights arrive by one
/// `s_load_dwordx16` a tap.
///
/// Kernarg block (128 bytes; the backend's `piper::ConvTransposeArgs`): `dst`, `x`, `w`, `bias` (8
/// each), then `C`, `M`, `Tin`, `Tout`, `K`, the stride, the padding, the flags ([`CONV_BIAS`],
/// [`CONV_SLOPE`]), the slope (f32 bits), the weight row's length, the tiles, the step blocks, the
/// blocks' multiplier and shift, the stride's multiplier and shift, and eight words of padding.
///
/// `w` is transposed on the host to `[C][K][row]`. Output `o = q · stride + r − pad` sums, for `c`
/// ascending and then `k = r, r + stride, … < K` ascending, `w[c][k][m] · x[c][q − (k − r)/stride]`
/// wherever that input exists: the CPU voice's scatter order read from the output. Workgroup
/// `(tile · stride + r) · blocks + block`.
pub fn conv_transpose() -> String {
    let mut out = Source::new(
        "vits_conv_transpose_gfx1201_v1.s",
        "Project-owned gfx1201 Piper VITS strided transposed 1-D convolution, f32 [channels][time]: one wave a workgroup, sixteen output channels by sixty-four output steps of one stride phase, input channels then taps ascending as acc + f32(w * x) from +0 (never fused), an optional leaky ReLU on the input, then the bias; single-precision denormals kept.",
    );
    out.comment("s[4:5] dst, s[6:7] x, s[8:9] w, s[10:11] bias, s12 C, s13 M, s14 Tin, s15 Tout");
    out.comment("s16 K, s17 stride, s18 pad, s19 flags, s20 slope, s21 row, s22 tiles");
    out.comment("s23 blocks, s24/s25 their divisor, s26/s27 the stride's divisor");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_load_dwordx8 s[20:27], s[0:1], 0x40");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("the flags live where the forward convolution keeps them (s21), the slope in s22");
    out.line("s_mov_b32 s28, s21");
    out.line("s_mov_b32 s21, s19");
    out.line("s_mov_b32 s19, s28");
    out.line("s_mov_b32 s29, s22");
    out.line("s_mov_b32 s22, s20");
    out.comment("now s19 row, s21 flags, s22 slope, s29 tiles");
    out.comment("s36 = wg / blocks, s37 = block; s38 = tile, s39 = r");
    divide_scalar(&mut out, "ttmp9", 24, 25, 36);
    out.line("s_mul_i32 s37, s36, s23");
    out.line("s_sub_u32 s37, ttmp9, s37");
    divide_scalar(&mut out, "s36", 26, 27, 38);
    out.line("s_mul_i32 s39, s38, s17");
    out.line("s_sub_u32 s39, s36, s39");
    out.line(&format!("s_mul_i32 s40, s38, {CONV_TILE}"));
    out.line("s_sub_u32 s41, s13, s40");
    out.line(&format!("s_min_u32 s41, s41, {CONV_TILE}"));
    out.comment("w moves to the tile's channel; s43 = a weight row in bytes, s44 = an input row");
    out.line("s_lshl_b32 s49, s40, 2");
    out.line("s_add_u32 s8, s8, s49");
    out.line("s_addc_u32 s9, s9, 0");
    out.line("s_add_u32 s10, s10, s49");
    out.line("s_addc_u32 s11, s11, 0");
    out.line("s_lshl_b32 s43, s19, 2");
    out.line("s_lshl_b32 s44, s14, 2");
    out.line("s_lshl_b32 s48, s15, 2");
    out.line("s_mul_i32 s49, s40, s48");
    out.line("s_add_u32 s4, s4, s49");
    out.line("s_addc_u32 s5, s5, 0");
    out.comment("v3/v4 = q0, q1; v1/v2 = their outputs o = q * stride + r - pad");
    out.line(&format!("s_mul_i32 s49, s37, {CONV_STEPS}"));
    out.line("v_add_nc_u32 v3, s49, v0");
    out.line("v_add_nc_u32 v4, 32, v3");
    out.line("s_sub_u32 s49, s39, s18");
    for (q, o) in [(3, 1), (4, 2)] {
        out.line(&format!("v_mul_lo_u32 v{o}, v{q}, s17"));
        out.line(&format!("v_add_nc_u32 v{o}, s49, v{o}"));
    }
    for j in 0..2 * CONV_TILE {
        out.line(&format!("v_mov_b32 v{}, 0", 16 + j));
    }
    out.comment("s50 = a tap's byte step along the weight rows (stride rows), s57 = two taps'");
    out.line("s_mul_i32 s50, s43, s17");
    out.line("s_lshl_b32 s57, s50, 1");
    out.comment("input channels ascending");
    out.line("s_mov_b32 s45, 0");
    out.comment("s[52:53] = this channel's first weight row, at tap r");
    out.line("s_mul_i32 s51, s39, s43");
    out.line("s_add_u32 s52, s8, s51");
    out.line("s_addc_u32 s53, s9, 0");
    out.label(".Lchannel");
    out.line("s_mov_b32 s46, s39");
    out.line("s_mov_b32 s54, s52");
    out.line("s_mov_b32 s55, s53");
    out.line("v_mov_b32 v5, v3");
    out.line("v_mov_b32 v6, v4");
    out.label(".Ltap");
    out.line("s_cmp_ge_u32 s46, s16");
    out.line("s_cbranch_scc1 .Lnext");
    out.line("s_add_u32 s56, s46, s17");
    out.line("s_cmp_ge_u32 s56, s16");
    out.line("s_cbranch_scc1 .Lsingle");
    out.comment("two taps a wait: k and k + stride, the second's input one step back");
    out.line("s_load_dwordx16 s[64:79], s[54:55], 0x0");
    out.line("s_load_dwordx16 s[80:95], s[54:55], s50");
    out.line("v_add_nc_u32 v53, -1, v5");
    out.line("v_add_nc_u32 v54, -1, v6");
    masked_load(&mut out, 5, 7, 14, 6, ".Lpair0");
    masked_load(&mut out, 6, 8, 14, 6, ".Lpair1");
    masked_load(&mut out, 53, 51, 14, 6, ".Lpair2");
    masked_load(&mut out, 54, 52, 14, 6, ".Lpair3");
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    input_slope(&mut out, &[7, 8, 51, 52], ".Lpair_sloped");
    products(&mut out, 64, 7, 8);
    products(&mut out, 80, 51, 52);
    out.line("s_add_u32 s46, s56, s17");
    out.line("s_add_u32 s54, s54, s57");
    out.line("s_addc_u32 s55, s55, 0");
    out.line("v_add_nc_u32 v5, -2, v5");
    out.line("v_add_nc_u32 v6, -2, v6");
    out.line("s_branch .Ltap");
    out.label(".Lsingle");
    out.line("s_load_dwordx16 s[64:79], s[54:55], 0x0");
    masked_load(&mut out, 5, 7, 14, 6, ".Lone0");
    masked_load(&mut out, 6, 8, 14, 6, ".Lone1");
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    input_slope(&mut out, &[7, 8], ".Lone_sloped");
    products(&mut out, 64, 7, 8);
    out.comment("the next tap of this phase: k += stride, the input one step back");
    out.line("s_add_u32 s46, s46, s17");
    out.line("s_add_u32 s54, s54, s50");
    out.line("s_addc_u32 s55, s55, 0");
    out.line("v_add_nc_u32 v5, -1, v5");
    out.line("v_add_nc_u32 v6, -1, v6");
    out.line("s_branch .Ltap");
    out.label(".Lnext");
    out.comment("the next channel: its input row, its first weight row K rows on");
    out.line("s_add_u32 s6, s6, s44");
    out.line("s_addc_u32 s7, s7, 0");
    out.line("s_mul_i32 s51, s16, s43");
    out.line("s_add_u32 s52, s52, s51");
    out.line("s_addc_u32 s53, s53, 0");
    out.line("s_add_u32 s45, s45, 1");
    out.line("s_cmp_lt_u32 s45, s12");
    out.line("s_cbranch_scc1 .Lchannel");
    out.comment("the epilogue bounds the steps by Tout in s17");
    out.line("s_mov_b32 s17, s15");
    conv_epilogue(&mut out, false);
    out.finish()
}

// ---- LayerNorm ----------------------------------------------------------------------------------

/// Channels one LayerNorm batch loads before it waits.
const LAYER_NORM_BATCH: u32 = 8;

/// One pass of the LayerNorm over the channels of its column, ascending: [`LAYER_NORM_BATCH`] loads
/// a wait while a whole batch remains (`s27` channels), then one at a time; `body` takes each value
/// (a VGPR) in channel order, so every sum keeps the CPU voice's order. `v2`/`v4` and `s23` are the
/// pass's own.
fn channel_passes(out: &mut Source, label: &str, body: impl Fn(&mut Source, u32)) {
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("s_mov_b32 s23, 0");
    out.label(&format!("{label}8"));
    out.line("s_cmp_ge_u32 s23, s27");
    out.line(&format!("s_cbranch_scc1 {label}1"));
    for c in 0..LAYER_NORM_BATCH {
        out.line(&format!("global_load_dword v{}, v2, s[6:7]", 30 + c));
        out.line("v_add_nc_u32 v2, s22, v2");
    }
    out.line("s_waitcnt vmcnt(0)");
    for c in 0..LAYER_NORM_BATCH {
        body(out, 30 + c);
    }
    out.line(&format!("s_add_u32 s23, s23, {LAYER_NORM_BATCH}"));
    out.line(&format!("s_branch {label}8"));
    out.label(&format!("{label}1"));
    out.line("s_cmp_ge_u32 s23, s12");
    out.line(&format!("s_cbranch_scc1 {label}end"));
    out.line("global_load_dword v4, v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    body(out, 4);
    out.line("v_add_nc_u32 v2, s22, v2");
    out.line("s_add_u32 s23, s23, 1");
    out.line(&format!("s_branch {label}1"));
    out.label(&format!("{label}end"));
}

/// **The channel LayerNorm** (`vits-layer-norm`), one column a thread, 256 threads a workgroup.
///
/// Kernarg block (48 bytes; the backend's `piper::LayerNormArgs`): `dst`, `x`, `gamma`, `beta` (8
/// each), `rows`, `cols`, `rows` as an `f32`, `epsilon` (f32 bits). In the CPU voice's order:
/// `mean = (Σ x) / rows` from `+0` with the channels ascending, `var = (Σ (x − mean)²) / rows`,
/// `inv = 1 / sqrt(var + ε)` (both correctly rounded), `y = ((x − mean) · inv) · γ + β`.
pub fn layer_norm() -> String {
    let mut out = Source::new(
        "vits_layer_norm_gfx1201_v1.s",
        "Project-owned gfx1201 Piper VITS channel LayerNorm, f32 [channels][time]: one column a thread, the sums from +0 over the channels in order, the mean and the variance divided correctly rounded, 1 / sqrt(var + eps) with both correctly rounded, then ((x - mean) * inv) * gamma + beta, each step rounded; single-precision denormals kept.",
    );
    out.comment("s[4:5] dst, s[6:7] x, s[8:9] gamma, s[10:11] beta, s12 rows, s13 cols");
    out.comment("s14 rows as f32, s15 epsilon");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    flat_prologue(&mut out, 1, 13, 20, 21);
    out.line("s_lshl_b32 s22, s13, 2");
    out.line("v_mov_b32 v20, s14");
    out.comment("s27 = the channels the batches of eight cover");
    out.line("s_and_b32 s27, s12, 0xfffffff8");
    out.comment("pass 1: the sum, channels ascending, eight loads a wait");
    out.line("v_mov_b32 v3, 0");
    channel_passes(&mut out, ".Lsum", |out, value| {
        out.line(&format!("v_add_f32 v3, v3, v{value}"));
    });
    out.comment("mean = sum / rows");
    divide_f32(&mut out, 5, 3, 20, [10, 11, 12, 13, 14]);
    out.comment("pass 2: the variance's sum of (x - mean)^2");
    out.line("v_mov_b32 v6, 0");
    channel_passes(&mut out, ".Lvariance", |out, value| {
        out.line(&format!("v_sub_f32 v{value}, v{value}, v5"));
        out.line(&format!("v_mul_f32 v{value}, v{value}, v{value}"));
        out.line(&format!("v_add_f32 v6, v6, v{value}"));
    });
    divide_f32(&mut out, 7, 6, 20, [10, 11, 12, 13, 14]);
    out.comment("inv = 1 / sqrt(var + eps)");
    out.line("v_add_f32 v7, s15, v7");
    sqrt(&mut out, 7, 10, 24);
    out.line("v_mov_b32 v8, 1.0");
    divide_f32(&mut out, 9, 8, 7, [10, 11, 12, 13, 14]);
    out.comment("pass 3: y = ((x - mean) * inv) * gamma + beta, eight channels a wait");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("s_mov_b32 s23, 0");
    out.label(".Lnormal8");
    out.line("s_cmp_ge_u32 s23, s27");
    out.line("s_cbranch_scc1 .Lnormal1");
    out.line("v_mov_b32 v4, v2");
    for c in 0..LAYER_NORM_BATCH {
        out.line(&format!("global_load_dword v{}, v4, s[6:7]", 30 + c));
        out.line("v_add_nc_u32 v4, s22, v4");
    }
    out.line("s_load_dwordx8 s[40:47], s[8:9], 0x0");
    out.line("s_load_dwordx8 s[48:55], s[10:11], 0x0");
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    for c in 0..LAYER_NORM_BATCH {
        let value = 30 + c;
        out.line(&format!("v_sub_f32 v{value}, v{value}, v5"));
        out.line(&format!("v_mul_f32 v{value}, v{value}, v9"));
        out.line(&format!("v_mul_f32 v{value}, s{}, v{value}", 40 + c));
        out.line(&format!("v_add_f32 v{value}, s{}, v{value}", 48 + c));
        out.line(&format!("global_store_dword v2, v{value}, s[4:5]"));
        out.line("v_add_nc_u32 v2, s22, v2");
    }
    out.line(&format!("s_add_u32 s8, s8, {}", 4 * LAYER_NORM_BATCH));
    out.line("s_addc_u32 s9, s9, 0");
    out.line(&format!("s_add_u32 s10, s10, {}", 4 * LAYER_NORM_BATCH));
    out.line("s_addc_u32 s11, s11, 0");
    out.line(&format!("s_add_u32 s23, s23, {LAYER_NORM_BATCH}"));
    out.line("s_branch .Lnormal8");
    out.label(".Lnormal1");
    out.line("s_cmp_ge_u32 s23, s12");
    out.line("s_cbranch_scc1 .Ldone");
    out.line("global_load_dword v4, v2, s[6:7]");
    out.line("s_load_dword s25, s[8:9], 0x0");
    out.line("s_load_dword s26, s[10:11], 0x0");
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    out.line("v_sub_f32 v4, v4, v5");
    out.line("v_mul_f32 v4, v4, v9");
    out.line("v_mul_f32 v4, s25, v4");
    out.line("v_add_f32 v4, s26, v4");
    out.line("global_store_dword v2, v4, s[4:5]");
    out.line("v_add_nc_u32 v2, s22, v2");
    out.line("s_add_u32 s8, s8, 4");
    out.line("s_addc_u32 s9, s9, 0");
    out.line("s_add_u32 s10, s10, 4");
    out.line("s_addc_u32 s11, s11, 0");
    out.line("s_add_u32 s23, s23, 1");
    out.line("s_branch .Lnormal1");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

// ---- the pointwise steps ----------------------------------------------------------------------

/// The first VGPR of the pointwise program's transcendental scratch.
const POINTWISE_SCRATCH: u32 = 32;
/// The first SGPR of its transcendental masks.
const POINTWISE_MASKS: u32 = 40;

/// **The pointwise steps** (`vits-pointwise`), one element a thread, 256 threads a workgroup.
///
/// Kernarg block (64 bytes; the backend's `piper::PointwiseArgs`): `dst`, `a`, `b`, `c` (8 each),
/// then `n`, the operation and six parameter words `p0 … p5`:
///
/// | operation | element `i` |
/// | --- | --- |
/// | [`OP_ADD`] / [`OP_SUB`] | `a + b` / `a − b` |
/// | [`OP_RELU`] | `max(a, 0)` (a NaN answers 0, as `f32::max` does) |
/// | [`OP_LEAKY`] | `a ≥ 0 ? a : a · p0` |
/// | [`OP_DIVIDE`] | `a / p0`, correctly rounded |
/// | [`OP_AFFINE`] | `(a − p0) · p1` |
/// | [`OP_COPY`] | `a` |
/// | [`OP_FLIP`] | `a[(p0 − 1 − ch) · p1 + t]`, `ch = i / p1` (`p2`, `p3` its divisor) |
/// | [`OP_EMBED`] | `a[b[t] · p0 + ch] · p4`, `ch = i / p1`, `t = i mod p1` (`p2`, `p3`) |
/// | [`OP_TANH`] | `tanh(a)` |
/// | [`OP_GELU`] | `(0.5 a)(1 + erf(a / √2))` |
/// | [`OP_GATE`] | `tanh(a[i]) · σ(a[i + n])` |
/// | [`OP_EXPAND`] | `m + (d · exp(s)) · p5`, `m = a[ch·p3 + tok]`, `s = a[(p4 + ch)·p3 + tok]`, `d = c[i]`, `tok = b[f]`, `ch = i / p0`, `f = i mod p0` (`p1`, `p2` its divisor) |
pub fn pointwise() -> String {
    let mut out = Source::new(
        "vits_pointwise_gfx1201_v1.s",
        "Project-owned gfx1201 Piper VITS pointwise steps, f32, one element a thread: sums, ReLU, the leaky ReLU, a correctly rounded division, the flow's affine, a copy, the channel flip, the scaled embedding, and tanh, GELU, the WaveNet gate and the prior's expansion with the contract's binary64 exp, tanh and erf (tenta-numerics, never fused); single- and double-precision denormals kept.",
    );
    out.comment(
        "s[4:5] dst, s[6:7] a, s[8:9] b, s[10:11] c, s12 n, s13 operation, s14..s19 p0..p5",
    );
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    flat_prologue(&mut out, 1, 12, 20, 21);
    out.line("v_lshlrev_b32 v2, 2, v1");
    let scratch = POINTWISE_SCRATCH;
    let masks = POINTWISE_MASKS;
    let branches = [
        (OP_SUB, ".Lsub"),
        (OP_RELU, ".Lrelu"),
        (OP_LEAKY, ".Lleaky"),
        (OP_DIVIDE, ".Ldivide"),
        (OP_AFFINE, ".Laffine"),
        (OP_COPY, ".Lcopy"),
        (OP_FLIP, ".Lflip"),
        (OP_EMBED, ".Lembed"),
        (OP_TANH, ".Ltanh"),
        (OP_GELU, ".Lgelu"),
        (OP_GATE, ".Lgate"),
        (OP_EXPAND, ".Lexpand"),
    ];
    for (operation, label) in branches {
        out.line(&format!("s_cmp_eq_u32 s13, {operation}"));
        out.line(&format!("s_cbranch_scc1 {label}"));
    }
    out.comment("add: a + b");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("global_load_dword v4, v2, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_add_f32 v3, v3, v4");
    out.line("s_branch .Lstore");

    out.label(".Lsub");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("global_load_dword v4, v2, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_sub_f32 v3, v3, v4");
    out.line("s_branch .Lstore");

    out.label(".Lrelu");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_max_num_f32 v3, 0, v3");
    out.line("s_branch .Lstore");

    out.label(".Lleaky");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_f32 v4, s14, v3");
    out.line("v_cmp_le_f32 vcc_lo, 0, v3");
    out.line("v_cndmask_b32 v3, v4, v3, vcc_lo");
    out.line("s_branch .Lstore");

    out.label(".Ldivide");
    out.line("global_load_dword v4, v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mov_b32 v5, s14");
    divide_f32(&mut out, 3, 4, 5, [6, 7, 8, 9, 10]);
    out.line("s_branch .Lstore");

    out.label(".Laffine");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_subrev_f32 v3, s14, v3");
    out.line("v_mul_f32 v3, s15, v3");
    out.line("s_branch .Lstore");

    out.label(".Lcopy");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_branch .Lstore");

    out.label(".Lflip");
    out.comment("ch = i / cols, t = i - ch * cols; the source row is rows - 1 - ch");
    divide_vector(&mut out, 1, 16, 17, 4);
    out.line("v_mul_lo_u32 v5, v4, s15");
    out.line("v_sub_nc_u32 v5, v1, v5");
    out.line("s_sub_u32 s22, s14, 1");
    out.line("v_sub_nc_u32 v4, s22, v4");
    out.line("v_mul_lo_u32 v4, v4, s15");
    out.line("v_add_nc_u32 v4, v4, v5");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.line("global_load_dword v3, v4, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_branch .Lstore");

    out.label(".Lembed");
    out.comment("ch = i / T, t = i - ch * T; the value is table[ids[t] * H + ch] * scale");
    divide_vector(&mut out, 1, 16, 17, 4);
    out.line("v_mul_lo_u32 v5, v4, s15");
    out.line("v_sub_nc_u32 v5, v1, v5");
    out.line("v_lshlrev_b32 v5, 2, v5");
    out.line("global_load_dword v6, v5, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_lo_u32 v6, v6, s14");
    out.line("v_add_nc_u32 v6, v6, v4");
    out.line("v_lshlrev_b32 v6, 2, v6");
    out.line("global_load_dword v3, v6, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_f32 v3, s18, v3");
    out.line("s_branch .Lstore");

    out.label(".Ltanh");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    tanhf(&mut out, 3, 3, scratch, masks);
    out.line("s_branch .Lstore");

    out.label(".Lgelu");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    gelu(&mut out, 3, scratch, masks);
    out.line("s_branch .Lstore");

    out.label(".Lgate");
    out.comment("tanh(a[i]) * sigmoid(a[i + n])");
    out.line("s_lshl_b32 s22, s12, 2");
    out.line("v_add_nc_u32 v4, s22, v2");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("global_load_dword v5, v4, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    tanhf(&mut out, 3, 3, scratch, masks);
    sigmoid(&mut out, 5, scratch, masks);
    out.line("v_mul_f32 v3, v3, v5");
    out.line("s_branch .Lstore");

    out.label(".Lexpand");
    out.comment("ch = i / F, f = i - ch * F; tok = index[f]");
    divide_vector(&mut out, 1, 15, 16, 4);
    out.line("v_mul_lo_u32 v5, v4, s14");
    out.line("v_sub_nc_u32 v5, v1, v5");
    out.line("v_lshlrev_b32 v5, 2, v5");
    out.line("global_load_dword v6, v5, s[8:9]");
    out.line("global_load_dword v7, v2, s[10:11]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("mean at ch * T + tok, log scale at (C + ch) * T + tok");
    out.line("v_mul_lo_u32 v8, v4, s17");
    out.line("v_add_nc_u32 v8, v8, v6");
    out.line("v_lshlrev_b32 v8, 2, v8");
    out.line("v_add_nc_u32 v9, s18, v4");
    out.line("v_mul_lo_u32 v9, v9, s17");
    out.line("v_add_nc_u32 v9, v9, v6");
    out.line("v_lshlrev_b32 v9, 2, v9");
    out.line("global_load_dword v3, v8, s[6:7]");
    out.line("global_load_dword v10, v9, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    expf(&mut out, 10, 10, scratch, masks);
    out.comment("mean + (draw * scale) * noise_scale");
    out.line("v_mul_f32 v7, v7, v10");
    out.line("v_mul_f32 v7, s19, v7");
    out.line("v_add_f32 v3, v3, v7");

    out.label(".Lstore");
    out.line("global_store_dword v2, v3, s[4:5]");
    out.label(".Ldone");
    out.line("s_endpgm");
    const {
        assert!(POINTWISE_SCRATCH + TANHF_SCRATCH <= 128);
        assert!(POINTWISE_SCRATCH + GELU_SCRATCH <= 128);
        assert!(POINTWISE_SCRATCH + SIGMOID_SCRATCH <= 128);
        assert!(POINTWISE_SCRATCH + EXPF_SCRATCH <= 128);
    };
    out.finish()
}

// ---- the attention --------------------------------------------------------------------------------

/// **The windowed relative-position attention of one query and one head** (`vits-attention`), one
/// wave a workgroup, `head · T + i`.
///
/// Kernarg block (80 bytes; the backend's `piper::AttentionArgs`): `q`, `k`, `v`, `emb_k`,
/// `emb_v`, `dst` (8 each, `[heads·kc][T]` and `[2W+1][kc]`), then `T`, `kc` (a multiple of four,
/// at most [`ATTENTION_MAX_KEY_CHANNELS`]), the window `W`, the scale (f32 bits), `T`'s multiplier
/// and shift and two words of padding.
///
/// The CPU voice's order: `q' = q · scale`; for each key `j`, `s = Σ_c q'·k` from `+0`, then where
/// `|j − i| ≤ W` `s = s + Σ_c q'·emb_k[j − i + W]`; the maximum; `e = exp(s − max)`; `sum = Σ_j e`
/// from `+0` in ascending `j`; `p = e / sum`; then each channel's `Σ_j p · (v + rv)` from `+0` in
/// ascending `j`, `rv` the relative value row where `|j − i| ≤ W` and `+0` elsewhere.
pub fn attention() -> String {
    let mut out = Source::new(
        "vits_attention_gfx1201_v1.s",
        "Project-owned gfx1201 Piper VITS windowed relative-position attention, f32: one wave a query and head, the scaled query in local memory, each key's dot product and its relative term summed from +0 in channel order, the maximum, e = f32(tenta-exp(f64(s - max))), the e summed from +0 in key order one lane after another, the quotients correctly rounded, then each channel's sum over the keys in order of p * (v + rv); single- and double-precision denormals kept.",
    );
    out.comment("s[4:5] q, s[6:7] k, s[8:9] v, s[10:11] emb_k, s[12:13] emb_v, s[14:15] dst");
    out.comment("s16 T, s17 kc, s18 W, s19 scale, s20/s21 T's divisor");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[20:23], s[0:1], 0x40");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("s24 = head, s25 = i");
    divide_scalar(&mut out, "ttmp9", 20, 21, 24);
    out.line("s_mul_i32 s25, s24, s16");
    out.line("s_sub_u32 s25, ttmp9, s25");
    out.comment(
        "s26 = T in bytes; s27 = the head's first row (head * kc); q, k, v, dst move to it",
    );
    out.line("s_lshl_b32 s26, s16, 2");
    out.line("s_mul_i32 s27, s24, s17");
    out.line("s_mul_i32 s28, s27, s26");
    for base in [4, 6, 8, 14] {
        out.line(&format!("s_add_u32 s{base}, s{base}, s28"));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", base + 1, base + 1));
    }
    out.comment("s29 = kc * 4, a relative row in bytes");
    out.line("s_lshl_b32 s29, s17, 2");
    out.comment("the scaled query into local memory: q[c][i] * scale at 4c");
    out.line("s_lshl_b32 s30, s25, 2");
    out.line("v_mov_b32 v1, v0");
    out.label(".Lquery");
    out.line("v_cmp_gt_u32 vcc_lo, s17, v1");
    out.line("s_and_saveexec_b32 s31, vcc_lo");
    out.line("s_cbranch_execz .Lqueried");
    out.line("v_mul_lo_u32 v2, v1, s26");
    out.line("v_add_nc_u32 v2, s30, v2");
    out.line("global_load_dword v3, v2, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_f32 v3, s19, v3");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("ds_store_b32 v2, v3");
    out.line("v_add_nc_u32 v1, 32, v1");
    out.line("s_mov_b32 exec_lo, s31");
    out.line("s_branch .Lquery");
    out.label(".Lqueried");
    out.line("s_mov_b32 exec_lo, s31");
    out.line("s_waitcnt lgkmcnt(0)");

    out.comment("the scores: key j = lane + 32 n; v10 = the running maximum from -inf");
    out.line("v_mov_b32 v10, 0xff800000");
    out.line("v_mov_b32 v1, v0");
    out.line("s_sub_u32 s32, s25, s18");
    out.label(".Lscore");
    out.line("v_cmp_gt_u32 vcc_lo, s16, v1");
    out.line("s_and_saveexec_b32 s31, vcc_lo");
    out.line("s_cbranch_execz .Lscored");
    out.comment("s = sum over c of q'[c] * k[c][j]");
    out.line("v_mov_b32 v3, 0");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("v_mov_b32 v9, 0");
    out.line("s_mov_b32 s33, 0");
    out.label(".Lkey");
    for u in 0..4 {
        out.line(&format!("global_load_dword v{}, v2, s[6:7]", 11 + u));
        out.line("v_add_nc_u32 v2, s26, v2");
    }
    out.line("ds_load_b128 v[15:18], v9");
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    for u in 0..4 {
        out.line(&format!("v_mul_f32 v4, v{}, v{}", 15 + u, 11 + u));
        out.line("v_add_f32 v3, v3, v4");
    }
    out.line("v_add_nc_u32 v9, 16, v9");
    out.line("s_add_u32 s33, s33, 4");
    out.line("s_cmp_lt_u32 s33, s17");
    out.line("s_cbranch_scc1 .Lkey");
    out.comment("where |j - i| <= W: s = s + sum over c of q'[c] * emb_k[j - i + W][c]");
    out.line("v_subrev_nc_u32 v5, s32, v1");
    out.line("s_lshl_b32 s34, s18, 1");
    out.line("v_cmp_ge_u32 vcc_lo, s34, v5");
    out.line("s_and_saveexec_b32 s35, vcc_lo");
    out.line("s_cbranch_execz .Lunrelated");
    out.line("v_mul_lo_u32 v2, v5, s29");
    out.line("v_mov_b32 v6, 0");
    out.line("v_mov_b32 v9, 0");
    out.line("s_mov_b32 s33, 0");
    out.label(".Lrelative");
    for u in 0..4 {
        out.line(&format!(
            "global_load_dword v{}, v2, s[10:11] offset:{}",
            11 + u,
            4 * u
        ));
    }
    out.line("ds_load_b128 v[15:18], v9");
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    for u in 0..4 {
        out.line(&format!("v_mul_f32 v4, v{}, v{}", 15 + u, 11 + u));
        out.line("v_add_f32 v6, v6, v4");
    }
    out.line("v_add_nc_u32 v2, 16, v2");
    out.line("v_add_nc_u32 v9, 16, v9");
    out.line("s_add_u32 s33, s33, 4");
    out.line("s_cmp_lt_u32 s33, s17");
    out.line("s_cbranch_scc1 .Lrelative");
    out.line("v_add_f32 v3, v3, v6");
    out.label(".Lunrelated");
    out.line("s_mov_b32 exec_lo, s35");
    out.comment("the score into local memory; the lane's maximum");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line(&format!("ds_store_b32 v2, v3 offset:{SCORES_AT}"));
    out.line("v_max_num_f32 v10, v10, v3");
    out.line("v_add_nc_u32 v1, 32, v1");
    out.line("s_mov_b32 exec_lo, s31");
    out.line("s_branch .Lscore");
    out.label(".Lscored");
    out.line("s_mov_b32 exec_lo, s31");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment(
        "the lanes' maxima folded: s36 = max (order-free; a NaN is ignored as f32::max does)",
    );
    out.line("v_readlane_b32 s36, v10, 0");
    out.line("s_mov_b32 s33, 1");
    out.label(".Lfold");
    out.line("v_readlane_b32 s37, v10, s33");
    out.line("v_max_num_f32_e64 v11, s36, s37");
    out.line("v_readfirstlane_b32 s36, v11");
    out.line("s_add_u32 s33, s33, 1");
    out.line("s_cmp_lt_u32 s33, 32");
    out.line("s_cbranch_scc1 .Lfold");

    out.comment("e = exp(s - max) into local memory; sum from +0 one key after another (v20)");
    out.line("v_mov_b32 v20, 0");
    out.line("s_mov_b32 s38, 0");
    out.label(".Lexp");
    out.line("v_add_nc_u32 v1, s38, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s16, v1");
    out.line("s_and_saveexec_b32 s31, vcc_lo");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line(&format!("ds_load_b32 v3, v2 offset:{SCORES_AT}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_subrev_f32 v3, s36, v3");
    expf(&mut out, 3, 3, 40, 44);
    out.line(&format!("ds_store_b32 v2, v3 offset:{SCORES_AT}"));
    out.line("s_mov_b32 exec_lo, s31");
    out.comment("this chunk's e added in key order: s39 = its length");
    out.line("s_sub_u32 s39, s16, s38");
    out.line("s_min_u32 s39, s39, 32");
    out.line("s_mov_b32 s33, 0");
    out.label(".Lsum");
    out.line("v_readlane_b32 s37, v3, s33");
    out.line("v_add_f32 v20, s37, v20");
    out.line("s_add_u32 s33, s33, 1");
    out.line("s_cmp_lt_u32 s33, s39");
    out.line("s_cbranch_scc1 .Lsum");
    out.line("s_add_u32 s38, s38, 32");
    out.line("s_cmp_lt_u32 s38, s16");
    out.line("s_cbranch_scc1 .Lexp");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("p = e / sum, correctly rounded");
    out.line("v_mov_b32 v1, v0");
    out.label(".Lquotient");
    out.line("v_cmp_gt_u32 vcc_lo, s16, v1");
    out.line("s_and_saveexec_b32 s31, vcc_lo");
    out.line("s_cbranch_execz .Lquotients");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line(&format!("ds_load_b32 v4, v2 offset:{SCORES_AT}"));
    out.line("s_waitcnt lgkmcnt(0)");
    divide_f32(&mut out, 3, 4, 20, [11, 12, 13, 14, 15]);
    out.line(&format!("ds_store_b32 v2, v3 offset:{SCORES_AT}"));
    out.line("v_add_nc_u32 v1, 32, v1");
    out.line("s_mov_b32 exec_lo, s31");
    out.line("s_branch .Lquotient");
    out.label(".Lquotients");
    out.line("s_mov_b32 exec_lo, s31");
    out.line("s_waitcnt lgkmcnt(0)");

    out.comment("the output: channel c = lane + 32 u, sum over j of p[j] * (v[c][j] + rv[c])");
    out.line("v_mov_b32 v1, v0");
    out.label(".Lchannel");
    out.line("v_cmp_gt_u32 vcc_lo, s17, v1");
    out.line("s_and_saveexec_b32 s31, vcc_lo");
    out.line("s_cbranch_execz .Lchannels");
    out.line("v_mov_b32 v3, 0");
    out.line("v_mul_lo_u32 v2, v1, s26");
    out.line("v_lshlrev_b32 v7, 2, v1");
    out.line("v_mov_b32 v9, 0");
    out.line("s_mov_b32 s33, 0");
    out.label(".Lvalue");
    out.line("global_load_dword v4, v2, s[8:9]");
    out.line(&format!("ds_load_b32 v5, v9 offset:{SCORES_AT}"));
    out.line("v_mov_b32 v6, 0");
    out.comment("rv where |j - i| <= W: emb_v[j - i + W][c]");
    out.line("s_sub_u32 s34, s33, s32");
    out.line("s_lshl_b32 s35, s18, 1");
    out.line("s_cmp_gt_u32 s34, s35");
    out.line("s_cbranch_scc1 .Lnorelative");
    out.line("s_mul_i32 s34, s34, s29");
    out.line("v_add_nc_u32 v8, s34, v7");
    out.line("global_load_dword v6, v8, s[12:13]");
    out.label(".Lnorelative");
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    out.line("v_add_f32 v4, v4, v6");
    out.line("v_mul_f32 v4, v5, v4");
    out.line("v_add_f32 v3, v3, v4");
    out.line("v_add_nc_u32 v2, 4, v2");
    out.line("v_add_nc_u32 v9, 4, v9");
    out.line("s_add_u32 s33, s33, 1");
    out.line("s_cmp_lt_u32 s33, s16");
    out.line("s_cbranch_scc1 .Lvalue");
    out.line("v_mul_lo_u32 v2, v1, s26");
    out.line("v_add_nc_u32 v2, s30, v2");
    out.line("global_store_dword v2, v3, s[14:15]");
    out.line("v_add_nc_u32 v1, 32, v1");
    out.line("s_mov_b32 exec_lo, s31");
    out.line("s_branch .Lchannel");
    out.label(".Lchannels");
    out.line("s_mov_b32 exec_lo, s31");
    out.line("s_endpgm");
    out.finish()
}

// ---- the spline -----------------------------------------------------------------------------------

/// The spline's bins, bound and floors (`tenta-reference::vits::spline_inverse`).
const SPLINE_BINS: u32 = 10;
const SPLINE_BOUND: f32 = 5.0;
const SPLINE_MIN: f32 = 1.0e-3;

/// **The inverse rational-quadratic spline with linear tails** (`vits-spline`), one token a thread,
/// 256 threads a workgroup.
///
/// Kernarg block (48 bytes; the backend's `piper::SplineArgs`): `z` (`[1][T]`), `h` (`[29][T]`:
/// ten widths, ten heights, nine slopes), `dst` (8 each), `T`, the widths' and heights' scale (f32
/// bits), the boundary derivative's softplus argument (f32 bits, the CPU voice's
/// `ln(e^(1 − 10⁻³) − 1)` computed on the host) and a word of padding. Every step is the CPU
/// voice's `spline_inverse`, in its order, `exp` and `ln` the contract's.
#[allow(clippy::too_many_lines)]
pub fn spline() -> String {
    let mut out = Source::new(
        "vits_spline_gfx1201_v1.s",
        "Project-owned gfx1201 Piper VITS inverse rational-quadratic spline with linear tails, f32, one token a thread: the widths' and heights' softmax with the contract's exp, the knots summed in order, the derivatives' softplus with the contract's exp and ln, the bin search, then the quadratic root with correctly rounded square root and quotients, each step the CPU voice's; single- and double-precision denormals kept.",
    );
    out.comment("s[4:5] z, s[6:7] h, s[8:9] dst, s10 T, s11 scale, s12 the boundary's argument");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    flat_prologue(&mut out, 1, 10, 20, 21);
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("s_lshl_b32 s22, s10, 2");
    out.line("global_load_dword v3, v2, s[4:5]");
    // v[10..21) width knots, v[21..32) height knots, v[32..43) derivatives; v[44..56) temps;
    // transcendental scratch from v64; masks from s40.
    let (wk, hk, dk) = (10, 21, 32);
    let (scratch, masks) = (64, 40);
    let bins = SPLINE_BINS;
    // `v[base+1 ..= base+bins]` take the scaled rows (the bins), and the knots are written over them:
    // knot c + 1 into the register of bin c, just after bin c is summed, knot 0 into `v[base]`.
    let scale_rows = |out: &mut Source, first_row: u32, base: u32| {
        out.line(&format!("s_mul_i32 s23, s22, {first_row}"));
        out.line("v_add_nc_u32 v4, s23, v2");
        for c in 0..bins {
            out.line(&format!("global_load_dword v{}, v4, s[6:7]", base + 1 + c));
            out.line("v_add_nc_u32 v4, s22, v4");
        }
        out.line("s_waitcnt vmcnt(0)");
        for c in 0..bins {
            out.line(&format!(
                "v_mul_f32 v{}, s11, v{}",
                base + 1 + c,
                base + 1 + c
            ));
        }
    };
    let width_floor = SPLINE_MIN;
    let width_share = 1.0_f32 - SPLINE_MIN * bins as f32;
    let knots = |out: &mut Source, base: u32, tag: &str| {
        let bin = |c: u32| base + 1 + c;
        out.comment("the maximum from -inf (a NaN is ignored, as f32::max does)");
        out.line("v_mov_b32 v44, 0xff800000");
        for c in 0..bins {
            out.line(&format!("v_max_num_f32 v44, v44, v{}", bin(c)));
        }
        out.comment("e = exp(v - max), summed from +0 in order");
        out.line("v_mov_b32 v45, 0");
        for c in 0..bins {
            out.line(&format!("v_sub_f32 v{}, v{}, v44", bin(c), bin(c)));
            expf(out, bin(c), bin(c), scratch, masks);
            out.line(&format!("v_add_f32 v45, v45, v{}", bin(c)));
        }
        out.comment(&format!(
            "the {tag} bins: MIN + (1 - MIN * bins) * (e / sum), each step rounded"
        ));
        out.line(&format!("v_mov_b32 v46, 0x{:08x}", width_share.to_bits()));
        for c in 0..bins {
            divide_f32(out, 47, bin(c), 45, [48, 49, 50, 51, 52]);
            out.line("v_mul_f32 v47, v46, v47");
            out.line(&format!(
                "v_add_f32 v{}, 0x{:08x}, v47",
                bin(c),
                width_floor.to_bits()
            ));
        }
        out.comment("the knots: cumulative from +0, then 10 * c - 5; the ends exactly -5 and 5");
        out.line("v_mov_b32 v45, 0");
        for c in 0..bins {
            out.line(&format!("v_add_f32 v45, v45, v{}", bin(c)));
            out.line(&format!(
                "v_mul_f32 v47, 0x{:08x}, v45",
                (2.0 * SPLINE_BOUND).to_bits()
            ));
            out.line(&format!(
                "v_subrev_f32 v{}, 0x{:08x}, v47",
                bin(c),
                SPLINE_BOUND.to_bits()
            ));
        }
        out.line(&format!(
            "v_mov_b32 v{base}, 0x{:08x}",
            (-SPLINE_BOUND).to_bits()
        ));
        out.line(&format!(
            "v_mov_b32 v{}, 0x{:08x}",
            base + bins,
            SPLINE_BOUND.to_bits()
        ));
    };
    out.comment("the widths, scaled; their knots");
    scale_rows(&mut out, 0, wk);
    knots(&mut out, wk, "width");
    out.comment("the heights, scaled; their knots");
    scale_rows(&mut out, bins, hk);
    knots(&mut out, hk, "height");
    out.comment("the derivatives: MIN + ln(1 + exp(v)), the ends from the boundary's argument");
    out.line("s_mul_i32 s23, s22, 20");
    out.line("v_add_nc_u32 v4, s23, v2");
    for c in 0..bins - 1 {
        out.line(&format!("global_load_dword v{}, v4, s[6:7]", dk + 1 + c));
        out.line("v_add_nc_u32 v4, s22, v4");
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line(&format!("v_mov_b32 v{dk}, s12"));
    out.line(&format!("v_mov_b32 v{}, s12", dk + bins));
    for c in 0..=bins {
        let d = dk + c;
        expf(&mut out, d, d, scratch, masks);
        out.line(&format!("v_add_f32 v{d}, 1.0, v{d}"));
        lnf_at_least_one(&mut out, d, d, scratch, masks);
        out.line(&format!(
            "v_add_f32 v{d}, 0x{:08x}, v{d}",
            SPLINE_MIN.to_bits()
        ));
    }
    out.comment(
        "the bin: how many edges are <= x, less one, at most bins - 1; the last edge + 1e-6",
    );
    out.line("v_mov_b32 v44, 0");
    for c in 0..=bins {
        let edge = if c == bins {
            out.line(&format!(
                "v_add_f32 v45, 0x{:08x}, v{}",
                1.0e-6_f32.to_bits(),
                hk + c
            ));
            45
        } else {
            hk + c
        };
        out.line(&format!("v_cmp_le_f32 vcc_lo, v{edge}, v3"));
        out.line("v_cndmask_b32 v46, 0, 1, vcc_lo");
        out.line("v_add_nc_u32 v44, v44, v46");
    }
    out.line("v_max_u32 v44, 1, v44");
    out.line("v_add_nc_u32 v44, -1, v44");
    out.line(&format!("v_min_u32 v44, {}, v44", bins - 1));
    out.comment("cw, cw+1, ch, ch+1, d0, d1 of the bin, by selects");
    let (cw, cw1, ch, ch1, d0, d1) = (45, 46, 47, 48, 49, 50);
    for (dst, source) in [
        (cw, wk),
        (cw1, wk + 1),
        (ch, hk),
        (ch1, hk + 1),
        (d0, dk),
        (d1, dk + 1),
    ] {
        out.line(&format!("v_mov_b32 v{dst}, v{source}"));
    }
    for b in 1..bins {
        out.line(&format!("v_cmp_eq_u32 vcc_lo, {b}, v44"));
        for (dst, source) in [
            (cw, wk + b),
            (cw1, wk + b + 1),
            (ch, hk + b),
            (ch1, hk + b + 1),
            (d0, dk + b),
            (d1, dk + b + 1),
        ] {
            out.line(&format!("v_cndmask_b32 v{dst}, v{dst}, v{source}, vcc_lo"));
        }
    }
    out.comment("bw = cw1 - cw, bh = ch1 - ch, delta = bh / bw");
    let (bw, bh, delta, inside, x2, a, b, c, t1, t2) = (51, 52, 53, 54, 55, 56, 57, 58, 59, 60);
    out.line(&format!("v_sub_f32 v{bw}, v{cw1}, v{cw}"));
    out.line(&format!("v_sub_f32 v{bh}, v{ch1}, v{ch}"));
    divide_f32(&mut out, delta, bh, bw, [10, 11, 12, 13, 14]);
    out.comment("X = (d0 + d1) - 2 delta; inside = x - ch");
    out.line(&format!("v_add_f32 v{x2}, v{d0}, v{d1}"));
    out.line(&format!("v_add_f32 v{t1}, v{delta}, v{delta}"));
    out.line(&format!("v_sub_f32 v{x2}, v{x2}, v{t1}"));
    out.line(&format!("v_sub_f32 v{inside}, v3, v{ch}"));
    out.comment("a = inside * X + bh * (delta - d0)");
    out.line(&format!("v_mul_f32 v{a}, v{inside}, v{x2}"));
    out.line(&format!("v_sub_f32 v{t1}, v{delta}, v{d0}"));
    out.line(&format!("v_mul_f32 v{t1}, v{bh}, v{t1}"));
    out.line(&format!("v_add_f32 v{a}, v{a}, v{t1}"));
    out.comment("b = bh * d0 - inside * X");
    out.line(&format!("v_mul_f32 v{b}, v{bh}, v{d0}"));
    out.line(&format!("v_mul_f32 v{t1}, v{inside}, v{x2}"));
    out.line(&format!("v_sub_f32 v{b}, v{b}, v{t1}"));
    out.comment("c = -delta * inside");
    out.line(&format!("v_mul_f32 v{c}, -v{delta}, v{inside}"));
    out.comment("disc = max(b * b - (4 a) * c, 0)");
    out.line(&format!("v_mul_f32 v{t1}, v{b}, v{b}"));
    out.line(&format!("v_mul_f32 v{t2}, 4.0, v{a}"));
    out.line(&format!("v_mul_f32 v{t2}, v{t2}, v{c}"));
    out.line(&format!("v_sub_f32 v{t1}, v{t1}, v{t2}"));
    out.line(&format!("v_max_num_f32 v{t1}, 0, v{t1}"));
    sqrt(&mut out, t1, 10, 24);
    out.comment("root = (2 c) / ((-b) - sqrt(disc)); y = root * bw + cw");
    out.line(&format!("v_sub_f32 v{t2}, -v{b}, v{t1}"));
    out.line(&format!("v_add_f32 v{c}, v{c}, v{c}"));
    divide_f32(&mut out, t1, c, t2, [10, 11, 12, 13, 14]);
    out.line(&format!("v_mul_f32 v{t1}, v{t1}, v{bw}"));
    out.line(&format!("v_add_f32 v{t1}, v{t1}, v{cw}"));
    out.comment("outside [-5, 5] (or NaN) the input itself");
    out.line(&format!(
        "v_cmp_le_f32_e64 s25, 0x{:08x}, v3",
        (-SPLINE_BOUND).to_bits()
    ));
    out.line(&format!(
        "v_cmp_ge_f32_e64 s26, 0x{:08x}, v3",
        SPLINE_BOUND.to_bits()
    ));
    out.line("s_and_b32 vcc_lo, s25, s26");
    out.line(&format!("v_cndmask_b32 v3, v3, v{t1}, vcc_lo"));
    out.line("global_store_dword v2, v3, s[8:9]");
    out.label(".Ldone");
    out.line("s_endpgm");
    const { assert!(64 + EXPF_SCRATCH <= 128 && 64 + LNF_SCRATCH <= 128) };
    out.finish()
}

/// Threads of a flat program's workgroup (`graph_common`'s width, whose shift [`THREADS_SHIFT`] its
/// prologue multiplies the workgroup by), named so the backend's constant table can bind it.
pub const FLAT_THREADS: u32 = 1 << THREADS_SHIFT;
