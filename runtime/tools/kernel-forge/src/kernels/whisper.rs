// =============================================================================
// File: whisper.rs
// Description: The Whisper engine's gfx1201 programs (TF-P02-129, ADR-0060): a strided, batched half-precision matrix product on WMMA with a bias, GELU and residual epilogue, the LayerNorm, the encoder's score softmax, the decoder's attention over a seat's cache or cross region, the token gather and the key/value store; and the vision tower's (ADR-0065) flash attention over heads padded to 80, rotary by a host table and tanh GELU epilogue.
// Example: kernel-forge whisper-gemm-w4x4 backends/amd/asm/whisper_gemm_w4x4_gfx1201_v1.s
// =============================================================================

//! **One wave a workgroup, but for the decoder attention.** Every other program here is a single
//! wave of 32 lanes, so it needs no barrier: its cross-lane folds go through the wave's own local
//! memory, whose operations one wave issues in order. The decoder attention deals its keys over
//! eight waves and meets them at three barriers.
//!
//! **The product** `C = W · Xᵀ` (+ bias, GELU, + residual): `W` is `N` rows of `K` half-precision
//! values (a weight as the file stores it, row-major), `X` is `M` rows of `K` half-precision values
//! (the activations), and `C[m][n]` is `Σₖ W[n][k] · X[m][k]`. `W` is the WMMA's left operand, so a
//! lane's eight accumulator values are eight consecutive `n` of one `m`: a row-major store is two
//! sixteen-byte stores. Every `k` step of sixteen is one `v_wmma_f32_16x16x16_f16` into an `f32`
//! accumulator, in ascending `k`; an element's sum does not depend on the rows beside it, on `M`,
//! or on which tile it lies in.
//!
//! **Numerics of the rest.** LayerNorm: a lane sums its values (four consecutive a chunk, chunks
//! ascending) in order, the 32 partials fold by the xor butterfly (16, 8, 4, 2, 1), the mean is the
//! sum times `1 / width`; the variance the same over `(x − mean)²`; `y = (x − mean) · rsq(var + ε)
//! · gain + bias`, rounded to half once. GELU is `0.5 x (1 + erf(x / √2))` with Abramowitz and Stegun
//! 7.1.28 (`1 − erf a = 1 / (1 + a₁a + … + a₆a⁶)¹⁶`, absolute error at most `3e-7`), so nothing
//! cancels below zero. Softmax and attention: `p = 2^((s − max) · scale · log₂e)` with the hardware
//! `v_exp_f32`, summed by a lane in ascending key order and folded by the butterfly; an attention
//! output element is a lane's ascending sum over its own keys (key `j` belongs to lane `j mod 32`),
//! then the 32 lane sums added in ascending lane order, times `1 / Σp`.

use crate::asm::Source;

/// Bytes of the product's kernel arguments.
pub const GEMM_KERNARG_BYTES: u32 = 96;
/// The product's epilogue flags.
pub const GEMM_GELU: u32 = 1;
pub const GEMM_HALF: u32 = 2;
pub const GEMM_HALF_TRANSPOSED: u32 = 4;
/// Beside `GEMM_GELU`, the tanh form of GELU in place of the erf form (ADR-0065, the vision tower).
pub const GEMM_GELU_TANH: u32 = 8;

/// The widest row LayerNorm, the gather and the store hold: ten chunks of 128 values (large-v3's
/// 1,280).
pub const ROW_CHUNKS: u32 = 10;
/// The most keys the softmax and the attention hold (the encoder's 1,500 and the decoder's 448).
pub const KEYS_HELD: u32 = 2048;
/// The head width of every Whisper size.
pub const WHISPER_HEAD_WIDTH: u32 = 64;

/// `1 / √2` and the A&S 7.1.28 coefficients, as single-precision bits.
const FRAC_1_SQRT_2: u32 = 0x3f35_04f3;
const ERF_A: [u32; 6] = [
    0x3d90_6eba, // 0.0705230784
    0x3d2d_3083, // 0.0422820123
    0x3c17_e3ef, // 0.0092705272
    0x391f_6662, // 0.0001520143
    0x3991_00c1, // 0.0002765672
    0x3834_9f61, // 0.0000430638
];

/// `y = gelu(x)` in place on `v{x}`, with four scratch registers from `v{t}`.
fn gelu(out: &mut Source, x: u32, t: u32) {
    let (a, p, q, r) = (t, t + 1, t + 2, t + 3);
    out.line(&format!(
        "v_mul_f32_e64 v{a}, |v{x}|, {FRAC_1_SQRT_2:#010x}"
    ));
    out.line(&format!("v_mov_b32 v{p}, {:#010x}", ERF_A[5]));
    for coefficient in ERF_A[..5].iter().rev() {
        out.line(&format!("v_fma_f32 v{p}, v{p}, v{a}, {coefficient:#010x}"));
    }
    out.line(&format!("v_fma_f32 v{p}, v{p}, v{a}, 1.0"));
    for _ in 0..4 {
        out.line(&format!("v_mul_f32 v{p}, v{p}, v{p}"));
    }
    out.line(&format!("v_rcp_f32 v{q}, v{p}"));
    out.line(&format!("v_sub_f32 v{r}, 2.0, v{q}"));
    out.line(&format!("v_cmp_gt_f32 vcc_lo, 0, v{x}"));
    out.line(&format!("v_cndmask_b32 v{r}, v{r}, v{q}, vcc_lo"));
    out.line(&format!("v_mul_f32 v{x}, v{x}, v{r}"));
    out.line(&format!("v_mul_f32 v{x}, 0.5, v{x}"));
}

/// `0.044715`, the tanh GELU's cubic, as single-precision bits.
const GELU_TANH_CUBIC: u32 = 0x3d37_2713;
const _: () = assert!(GELU_TANH_CUBIC == 0.044_715_f32.to_bits());

/// `y = 0.5 x (1 + tanh u)`, `u = √(2/π) (x + 0.044715 x³)`, in place on `v{x}` with one scratch
/// register `v{t}`. With `tanh u = 1 − 2 / (e^{2u} + 1)` the bracket is `2 e^{2u} / (e^{2u} + 1)`, so
/// `y = x / (1 + e^{−2u})`, written that way so nothing cancels: `e^{−2u}` is the hardware
/// `v_exp_f32` of `−2u log₂ e`. It saturates by itself: a large positive `u` takes the exponential to
/// zero and `y` to `x`, a large negative one takes it to infinity, its reciprocal to zero and `y` to
/// `−0`. The form and its order are those of `activation::gelu_tanh_half`.
fn gelu_tanh(out: &mut Source, x: u32, t: u32) {
    // `−2 √(2/π) log₂ e`, the exponent's factor, rounded once from f64
    let factor = ((-2.0_f64 * std::f64::consts::FRAC_2_PI.sqrt() * std::f64::consts::LOG2_E)
        as f32)
        .to_bits();
    out.line(&format!("v_mul_f32 v{t}, v{x}, v{x}"));
    out.line(&format!("v_mul_f32 v{t}, v{t}, v{x}"));
    out.line(&format!(
        "v_fma_f32 v{t}, {GELU_TANH_CUBIC:#010x}, v{t}, v{x}"
    ));
    out.line(&format!("v_mul_f32 v{t}, {factor:#010x}, v{t}"));
    out.line(&format!("v_exp_f32 v{t}, v{t}"));
    out.line(&format!("v_add_f32 v{t}, 1.0, v{t}"));
    out.line(&format!("v_rcp_f32 v{t}, v{t}"));
    out.line(&format!("v_mul_f32 v{x}, v{x}, v{t}"));
}

/// The 32-lane xor butterfly of `v{value}` through local memory at `lds` bytes (128 used), by
/// `operation` (`v_add_f32` or `v_max_num_f32`); `v{lane4}` is the lane times four, `v{t}` scratch.
fn butterfly(out: &mut Source, operation: &str, value: u32, lane4: u32, t: u32, lds: u32) {
    for offset in [16_u32, 8, 4, 2, 1] {
        out.line(&format!("ds_store_b32 v{lane4}, v{value} offset:{lds}"));
        out.line(&format!("v_xor_b32 v{t}, {}, v{lane4}", offset * 4));
        out.line("s_wait_dscnt 0x0");
        out.line(&format!("ds_load_b32 v{}, v{t} offset:{lds}", t + 1));
        out.line("s_wait_dscnt 0x0");
        out.line(&format!("{operation} v{value}, v{value}, v{}", t + 1));
    }
}

/// The file a product of `tw` weight tiles by `tx` activation tiles a wave, `steps` sixteen-element
/// `k` steps a stage, is written to.
pub fn gemm_file(tw: u32, tx: u32, steps: u32) -> String {
    if steps == 1 {
        format!("whisper_gemm_w{tw}x{tx}_gfx1201_v1.s")
    } else {
        format!("whisper_gemm_w{tw}x{tx}s{steps}_gfx1201_v1.s")
    }
}

/// `k` steps of sixteen the staged decoder product loads a stage (`K` a multiple of `16 · 8`).
pub const GEMM_DECODE_STEPS: u32 = 8;

/// **The product.** Kernel arguments (`GEMM_KERNARG_BYTES`):
///
/// ```text
/// 0x00 W  0x08 X  0x10 C  0x18 bias (0: none)  0x20 R residual (0: none), 64-bit addresses
/// 0x28 N  0x2c M  0x30 K (a multiple of 16)  0x34 ldw  0x38 ldx  0x3c ldc (elements)
/// 0x40 flags (GEMM_GELU | GEMM_GELU_TANH | GEMM_HALF | GEMM_HALF_TRANSPOSED)  0x44 tiles along N
/// 0x48 tiles a batch  0x4c W, 0x50 X, 0x54 C batch strides (elements)
/// ```
///
/// Workgroup `g` is batch `g / tiles`, then tile row `rem / tiles_n` and tile column `rem %
/// tiles_n`; a wave covers `16·tw` columns `n` and `16·tx` rows `m`. Rows past `N` or `M` are read
/// clamped to the last and never stored. A lane stores a whole group of eight `n` whose first is
/// below `N`, so `C`, the bias and the residual are padded to a multiple of eight. A half store
/// rounds once to nearest even; a transposed half store writes `C[n][m]` at `n · ldc + m`.
/// `GEMM_GELU` alone is the erf GELU; with `GEMM_GELU_TANH` beside it, the tanh GELU.
pub fn write_gemm(tw: u32, tx: u32) -> String {
    write_gemm_staged(tw, tx, 1)
}

/// [`write_gemm`] with `steps` sixteen-element `k` steps loaded a stage, one stage always in
/// flight ahead of the products: the decoder's few rows read a weight row once, so what a wave
/// waits on is the memory's latency, which deeper stages hide. `K` is a multiple of `16 · steps`.
#[allow(clippy::too_many_lines)]
pub fn write_gemm_staged(tw: u32, tx: u32, steps: u32) -> String {
    assert!(steps.is_power_of_two() && steps * (tw + tx) < 64);
    let file = gemm_file(tw, tx, steps);
    let mut out = Source::new(
        &file,
        "gfx1201 Whisper half-precision product C = W x X^T on v_wmma_f32_16x16x16_f16, strided and batched, one wave a workgroup, with a bias, GELU, residual and half or transposed-half epilogue.",
    );
    let acc = 8_u32;
    let tiles = tw * tx;
    let a0 = acc + 8 * tiles;
    let b0 = a0 + 4 * tw * steps;
    let a1 = b0 + 4 * tx * steps;
    let b1 = a1 + 4 * tw * steps;
    let wo = b1 + 4 * tx * steps;
    let xo = wo + tw;
    let e = xo + tx;
    // e: n, m, offset, mask scratch; e+4 .. e+11 bias or residual; e+12 .. e+15 GELU scratch
    out.comment("s[4:5] W, s[6:7] X, s[8:9] C, s[10:11] bias, s[12:13] residual");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.comment("s16 N, s17 M, s18 K, s19 ldw, s20 ldx, s21 ldc, s22 flags, s23 tiles along N");
    out.line("s_load_dwordx8 s[16:23], s[0:1], 0x28");
    out.comment("s24 tiles a batch, s25 .. s27 the batch strides of W, X and C");
    out.line("s_load_dwordx4 s[24:27], s[0:1], 0x48");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s28, ttmp9");
    out.divide("s28", "s24", 3, 4, 5);
    out.line("v_readfirstlane_b32 s29, v3");
    out.divide("v4", "s23", 5, 6, 7);
    out.line("v_readfirstlane_b32 s30, v5");
    out.line("v_readfirstlane_b32 s31, v6");
    out.comment("s32 the first n, s33 the first m");
    out.line(&format!("s_mul_i32 s32, s31, {}", 16 * tw));
    out.line(&format!("s_mul_i32 s33, s30, {}", 16 * tx));
    out.comment("the batch's operands");
    out.line("s_mul_i32 s35, s29, s25");
    out.line("s_lshl_b32 s35, s35, 1");
    out.line("s_add_u32 s4, s4, s35");
    out.line("s_addc_u32 s5, s5, 0");
    out.line("s_mul_i32 s35, s29, s26");
    out.line("s_lshl_b32 s35, s35, 1");
    out.line("s_add_u32 s6, s6, s35");
    out.line("s_addc_u32 s7, s7, 0");
    out.line("s_mul_i32 s35, s29, s27");
    out.line(&format!(
        "s_and_b32 s36, s22, {}",
        GEMM_HALF | GEMM_HALF_TRANSPOSED
    ));
    out.line("s_cmp_eq_u32 s36, 0");
    out.line("s_cselect_b32 s36, 2, 1");
    out.line("s_lshl_b32 s37, s35, s36");
    out.line("s_add_u32 s8, s8, s37");
    out.line("s_addc_u32 s9, s9, 0");
    out.line("s_cmp_eq_u64 s[12:13], 0");
    out.line("s_cbranch_scc1 .Lno_residual_base");
    out.line("s_lshl_b32 s37, s35, 2");
    out.line("s_add_u32 s12, s12, s37");
    out.line("s_addc_u32 s13, s13, 0");
    out.label(".Lno_residual_base");
    out.comment("v1 the lane's row in a tile, v2 its half of a k step, v7 that half's bytes");
    out.line("v_and_b32 v1, 15, v0");
    out.line("v_lshrrev_b32 v2, 4, v0");
    out.line("v_lshlrev_b32 v7, 4, v2");
    out.line("s_add_i32 s35, s16, -1");
    out.line("s_add_i32 s36, s17, -1");
    for i in 0..tw {
        out.line("v_add_u32 v3, s32, v1");
        out.line(&format!("v_add_u32 v3, {}, v3", 16 * i));
        out.line("v_min_u32 v3, s35, v3");
        out.line("v_mul_lo_u32 v3, v3, s19");
        out.line("v_lshlrev_b32 v3, 1, v3");
        out.line(&format!("v_add_u32 v{}, v3, v7", wo + i));
    }
    for j in 0..tx {
        out.line("v_add_u32 v3, s33, v1");
        out.line(&format!("v_add_u32 v3, {}, v3", 16 * j));
        out.line("v_min_u32 v3, s36, v3");
        out.line("v_mul_lo_u32 v3, v3, s20");
        out.line("v_lshlrev_b32 v3, 1, v3");
        out.line(&format!("v_add_u32 v{}, v3, v7", xo + j));
    }
    for index in 0..8 * tiles {
        out.line(&format!("v_mov_b32 v{}, 0", acc + index));
    }
    let load = |out: &mut Source, a: u32, b: u32| {
        for step in 0..steps {
            for i in 0..tw {
                let at = a + 4 * (step * tw + i);
                out.line(&format!(
                    "global_load_dwordx4 v[{at}:{}], v{}, s[4:5] offset:{}",
                    at + 3,
                    wo + i,
                    32 * step
                ));
            }
            for j in 0..tx {
                let at = b + 4 * (step * tx + j);
                out.line(&format!(
                    "global_load_dwordx4 v[{at}:{}], v{}, s[6:7] offset:{}",
                    at + 3,
                    xo + j,
                    32 * step
                ));
            }
        }
        out.line(&format!("s_add_u32 s4, s4, {}", 32 * steps));
        out.line("s_addc_u32 s5, s5, 0");
        out.line(&format!("s_add_u32 s6, s6, {}", 32 * steps));
        out.line("s_addc_u32 s7, s7, 0");
    };
    let multiply = |out: &mut Source, a: u32, b: u32| {
        for step in 0..steps {
            for i in 0..tw {
                for j in 0..tx {
                    let c = acc + 8 * (i * tx + j);
                    let wa = a + 4 * (step * tw + i);
                    let xb = b + 4 * (step * tx + j);
                    out.line(&format!(
                        "v_wmma_f32_16x16x16_f16 v[{c}:{}], v[{wa}:{}], v[{xb}:{}], v[{c}:{}]",
                        c + 7,
                        wa + 3,
                        xb + 3,
                        c + 7
                    ));
                }
            }
        }
    };
    out.comment("s34 the stages of k; one stage is always in flight ahead of the products");
    out.line(&format!(
        "s_lshr_b32 s34, s18, {}",
        4 + steps.trailing_zeros()
    ));
    load(&mut out, a0, b0);
    out.label(".Lstep_a");
    out.line("s_sub_u32 s34, s34, 1");
    out.line("s_cmp_eq_u32 s34, 0");
    out.line("s_cbranch_scc1 .Llast_a");
    load(&mut out, a1, b1);
    out.line(&format!("s_wait_loadcnt {:#x}", steps * (tw + tx)));
    multiply(&mut out, a0, b0);
    out.line("s_sub_u32 s34, s34, 1");
    out.line("s_cmp_eq_u32 s34, 0");
    out.line("s_cbranch_scc1 .Llast_b");
    load(&mut out, a0, b0);
    out.line(&format!("s_wait_loadcnt {:#x}", steps * (tw + tx)));
    multiply(&mut out, a1, b1);
    out.line("s_branch .Lstep_a");
    out.label(".Llast_a");
    out.line("s_wait_loadcnt 0x0");
    multiply(&mut out, a0, b0);
    out.line("s_branch .Lepilogue");
    out.label(".Llast_b");
    out.line("s_wait_loadcnt 0x0");
    multiply(&mut out, a1, b1);
    out.label(".Lepilogue");
    out.comment("s38 the ldc in bytes of a half row, for the transposed store");
    out.line("s_lshl_b32 s38, s21, 1");
    for i in 0..tw {
        for j in 0..tx {
            let c = acc + 8 * (i * tx + j);
            let tag = format!("{i}_{j}");
            out.comment(&format!(
                "tile {i} {j}: n = first n + 16i + 8 half, m = first m + 16j + row"
            ));
            out.line(&format!("v_lshlrev_b32 v{e}, 3, v2"));
            out.line(&format!("v_add_u32 v{e}, s32, v{e}"));
            out.line(&format!("v_add_u32 v{e}, {}, v{e}", 16 * i));
            out.line(&format!("v_add_u32 v{}, s33, v1", e + 1));
            out.line(&format!("v_add_u32 v{0}, {1}, v{0}", e + 1, 16 * j));
            out.line(&format!("v_cmp_gt_u32 vcc_lo, s16, v{e}"));
            out.line(&format!("v_cmp_gt_u32 s40, s17, v{}", e + 1));
            out.line("s_and_b32 vcc_lo, vcc_lo, s40");
            out.line("s_and_saveexec_b32 s41, vcc_lo");
            out.line(&format!("s_cbranch_execz .Lskip_{tag}"));
            out.line("s_cmp_eq_u64 s[10:11], 0");
            out.line(&format!("s_cbranch_scc1 .Lno_bias_{tag}"));
            out.line(&format!("v_lshlrev_b32 v{}, 2, v{e}", e + 2));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{}, s[10:11]",
                e + 4,
                e + 7,
                e + 2
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{}, s[10:11] offset:16",
                e + 8,
                e + 11,
                e + 2
            ));
            out.line("s_wait_loadcnt 0x0");
            for k in 0..8 {
                out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", c + k, e + 4 + k));
            }
            out.label(&format!(".Lno_bias_{tag}"));
            out.line(&format!(
                "s_bitcmp1_b32 s22, {}",
                GEMM_GELU.trailing_zeros()
            ));
            out.line(&format!("s_cbranch_scc0 .Lno_gelu_{tag}"));
            out.line(&format!(
                "s_bitcmp1_b32 s22, {}",
                GEMM_GELU_TANH.trailing_zeros()
            ));
            out.line(&format!("s_cbranch_scc1 .Lgelu_tanh_{tag}"));
            for k in 0..8 {
                gelu(&mut out, c + k, e + 12);
            }
            out.line(&format!("s_branch .Lno_gelu_{tag}"));
            out.label(&format!(".Lgelu_tanh_{tag}"));
            for k in 0..8 {
                gelu_tanh(&mut out, c + k, e + 12);
            }
            out.label(&format!(".Lno_gelu_{tag}"));
            out.line(&format!(
                "s_bitcmp1_b32 s22, {}",
                GEMM_HALF_TRANSPOSED.trailing_zeros()
            ));
            out.line(&format!("s_cbranch_scc1 .Ltransposed_{tag}"));
            out.comment("the row-major offset (m ldc + n)");
            out.line(&format!("v_mul_lo_u32 v{}, v{}, s21", e + 2, e + 1));
            out.line(&format!("v_add_u32 v{0}, v{0}, v{e}", e + 2));
            out.line(&format!(
                "s_bitcmp1_b32 s22, {}",
                GEMM_HALF.trailing_zeros()
            ));
            out.line(&format!("s_cbranch_scc1 .Lhalf_{tag}"));
            out.line(&format!("v_lshlrev_b32 v{0}, 2, v{0}", e + 2));
            out.line("s_cmp_eq_u64 s[12:13], 0");
            out.line(&format!("s_cbranch_scc1 .Lno_residual_{tag}"));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{}, s[12:13]",
                e + 4,
                e + 7,
                e + 2
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{}, s[12:13] offset:16",
                e + 8,
                e + 11,
                e + 2
            ));
            out.line("s_wait_loadcnt 0x0");
            for k in 0..8 {
                out.line(&format!("v_add_f32 v{0}, v{1}, v{0}", c + k, e + 4 + k));
            }
            out.label(&format!(".Lno_residual_{tag}"));
            out.line(&format!(
                "global_store_dwordx4 v{}, v[{c}:{}], s[8:9]",
                e + 2,
                c + 3
            ));
            out.line(&format!(
                "global_store_dwordx4 v{}, v[{}:{}], s[8:9] offset:16",
                e + 2,
                c + 4,
                c + 7
            ));
            out.line(&format!("s_branch .Lstored_{tag}"));
            out.label(&format!(".Lhalf_{tag}"));
            out.line(&format!("v_lshlrev_b32 v{0}, 1, v{0}", e + 2));
            for k in 0..8 {
                out.line(&format!("v_cvt_f16_f32 v{0}, v{0}", c + k));
            }
            for k in 0..4 {
                out.line(&format!(
                    "v_pack_b32_f16 v{}, v{}, v{}",
                    e + 4 + k,
                    c + 2 * k,
                    c + 2 * k + 1
                ));
            }
            out.line(&format!(
                "global_store_dwordx4 v{}, v[{}:{}], s[8:9]",
                e + 2,
                e + 4,
                e + 7
            ));
            out.line(&format!("s_branch .Lstored_{tag}"));
            out.label(&format!(".Ltransposed_{tag}"));
            out.comment("C[n][m] at n ldc + m, the eight n a lane holds one ldc apart");
            out.line(&format!("v_mul_lo_u32 v{}, v{e}, s21", e + 2));
            out.line(&format!("v_add_u32 v{0}, v{0}, v{1}", e + 2, e + 1));
            out.line(&format!("v_lshlrev_b32 v{0}, 1, v{0}", e + 2));
            for k in 0..8 {
                out.line(&format!("v_cvt_f16_f32 v{0}, v{0}", c + k));
                out.line(&format!(
                    "global_store_short v{}, v{}, s[8:9]",
                    e + 2,
                    c + k
                ));
                out.line(&format!("v_add_u32 v{0}, s38, v{0}", e + 2));
            }
            out.label(&format!(".Lstored_{tag}"));
            out.label(&format!(".Lskip_{tag}"));
            out.line("s_mov_b32 exec_lo, s41");
        }
    }
    out.line("s_endpgm");
    out.finish()
}

/// **LayerNorm of one row a workgroup, into half precision.** Kernel arguments (48 bytes):
/// `x` (f32), `gain`, `bias` (f32), `y` (f16), `width` (a multiple of 128, at most
/// `128 · ROW_CHUNKS`), `1 / width` (f32), `epsilon` (f32). Row `r` is `x + r · width`.
pub fn write_layer_norm() -> String {
    let mut out = Source::new(
        "whisper_layer_norm_gfx1201_v1.s",
        "gfx1201 Whisper LayerNorm with gain and bias, one row a single-wave workgroup, f32 in and half precision out, the sums in a fixed order folded by the xor butterfly.",
    );
    // v1 lane bytes (16 a lane), v2 lane * 4, v3 sum, v4 mean, v5 scratch, v6.. v7 butterfly,
    // x at v8.. (4 a chunk), gain at v48.., bias at v88..
    let (x, g, b) = (8_u32, 8 + 4 * ROW_CHUNKS, 8 + 8 * ROW_CHUNKS);
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s12 width, s13 1 / width, s14 epsilon; s16 the chunks of 128");
    out.line("s_lshr_b32 s16, s12, 7");
    out.line("s_mul_i32 s17, ttmp9, s12");
    out.line("s_lshl_b32 s18, s17, 2");
    out.line("s_add_u32 s4, s4, s18");
    out.line("s_addc_u32 s5, s5, 0");
    out.line("s_lshl_b32 s18, s17, 1");
    out.line("s_add_u32 s10, s10, s18");
    out.line("s_addc_u32 s11, s11, 0");
    out.line("v_lshlrev_b32 v1, 4, v0");
    out.line("v_lshlrev_b32 v2, 2, v0");
    for k in 0..ROW_CHUNKS {
        out.line(&format!("s_cmp_le_u32 s16, {k}"));
        out.line(&format!("s_cbranch_scc1 .Lloaded_{k}"));
        let at = 512 * k;
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v1, s[4:5] offset:{at}",
            x + 4 * k,
            x + 4 * k + 3
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v1, s[6:7] offset:{at}",
            g + 4 * k,
            g + 4 * k + 3
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v1, s[8:9] offset:{at}",
            b + 4 * k,
            b + 4 * k + 3
        ));
    }
    for k in 0..ROW_CHUNKS {
        out.label(&format!(".Lloaded_{k}"));
    }
    out.line("s_wait_loadcnt 0x0");
    out.line("v_mov_b32 v3, 0");
    for k in 0..ROW_CHUNKS {
        out.line(&format!("s_cmp_le_u32 s16, {k}"));
        out.line(&format!("s_cbranch_scc1 .Lsummed_{k}"));
        for i in 0..4 {
            out.line(&format!("v_add_f32 v3, v3, v{}", x + 4 * k + i));
        }
    }
    for k in 0..ROW_CHUNKS {
        out.label(&format!(".Lsummed_{k}"));
    }
    butterfly(&mut out, "v_add_f32", 3, 2, 6, 0);
    out.line("v_mul_f32 v4, s13, v3");
    out.line("v_mov_b32 v3, 0");
    for k in 0..ROW_CHUNKS {
        out.line(&format!("s_cmp_le_u32 s16, {k}"));
        out.line(&format!("s_cbranch_scc1 .Lvaried_{k}"));
        for i in 0..4 {
            let at = x + 4 * k + i;
            out.line(&format!("v_sub_f32 v{at}, v{at}, v4"));
            out.line(&format!("v_fma_f32 v3, v{at}, v{at}, v3"));
        }
    }
    for k in 0..ROW_CHUNKS {
        out.label(&format!(".Lvaried_{k}"));
    }
    butterfly(&mut out, "v_add_f32", 3, 2, 6, 0);
    out.line("v_mul_f32 v3, s13, v3");
    out.line("v_add_f32 v3, s14, v3");
    out.line("v_rsq_f32 v4, v3");
    out.line("v_lshlrev_b32 v1, 3, v0");
    for k in 0..ROW_CHUNKS {
        out.line(&format!("s_cmp_le_u32 s16, {k}"));
        out.line(&format!("s_cbranch_scc1 .Lstored_{k}"));
        for i in 0..4 {
            let at = x + 4 * k + i;
            out.line(&format!("v_mul_f32 v{at}, v{at}, v4"));
            out.line(&format!(
                "v_fma_f32 v{at}, v{at}, v{}, v{}",
                g + 4 * k + i,
                b + 4 * k + i
            ));
            out.line(&format!("v_cvt_f16_f32 v{at}, v{at}"));
        }
        out.line(&format!(
            "v_pack_b32_f16 v{}, v{}, v{}",
            g + 4 * k,
            x + 4 * k,
            x + 4 * k + 1
        ));
        out.line(&format!(
            "v_pack_b32_f16 v{}, v{}, v{}",
            g + 4 * k + 1,
            x + 4 * k + 2,
            x + 4 * k + 3
        ));
        out.line(&format!(
            "global_store_dwordx2 v1, v[{}:{}], s[10:11] offset:{}",
            g + 4 * k,
            g + 4 * k + 1,
            256 * k
        ));
    }
    for k in 0..ROW_CHUNKS {
        out.label(&format!(".Lstored_{k}"));
    }
    out.line("s_endpgm");
    out.finish()
}

/// Waves one decoder-attention workgroup holds: its keys are dealt over all of them.
pub const ATTENTION_WAVES: u32 = 8;
/// Where the attention's per-wave scalar folds start in local memory: after the probabilities.
const ATTENTION_FOLDS: u32 = 4 * KEYS_HELD;
/// Where the waves' maxima, sums and output rows start.
const ATTENTION_WAVE_VALUES: u32 = ATTENTION_FOLDS + 128 * ATTENTION_WAVES;
/// Bytes of local memory the attention holds: the probabilities of `KEYS_HELD` keys, a fold of 128
/// bytes a wave, a maximum and a sum a wave, and a 64-wide row a wave.
pub const ATTENTION_LDS_BYTES: u32 =
    ATTENTION_WAVE_VALUES + 8 * ATTENTION_WAVES + 256 * ATTENTION_WAVES;

/// The xor butterfly of `v{value}` over a wave's 32 lanes in registers: four DPP folds inside each
/// row of sixteen, then the two rows exchanged; `v{t}` scratch. Every lane ends with the sum, the
/// partners of each fold adding the same two values.
fn butterfly_dpp(out: &mut Source, value: u32, t: u32) {
    for mask in [1, 2, 4, 8] {
        out.line(&format!(
            "v_add_f32_dpp v{value}, v{value}, v{value} row_xmask:{mask} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.line(&format!("v_permlanex16_b32 v{t}, v{value}, s26, s27"));
    out.line(&format!("v_add_f32 v{value}, v{value}, v{t}"));
}

/// **The decoder's attention of one row and one head a workgroup of `ATTENTION_WAVES` waves.**
/// Kernel arguments (64 bytes):
///
/// ```text
/// 0x00 q (f32, rows of d)  0x08 keys (f16)  0x10 values (f16)  0x18 seats (u32 a row)
/// 0x20 lengths (u32 a row: the keys the row attends)  0x28 out (f16, rows of d)
/// 0x30 heads  0x34 d (q, out and key row stride)  0x38 seat stride (elements)  0x3c scale log2 e
/// ```
///
/// Workgroup `g` is row `g / heads`, head `g % heads`. Key `j` of the row's head is at `keys +
/// seat · stride + j · d + 64 · head`, its value the same from `values`. Thread `t` (of `32 ·
/// ATTENTION_WAVES`) scores and weighs keys `t, t + 256, …`; the query is read into scalar
/// registers once. The maximum and the sum fold each wave's lanes by the xor butterfly, then the
/// waves in ascending order; a thread's output partials are its keys' ascending sum, folded over
/// its wave's lanes by the butterfly and then over the waves in ascending order, times `1 / Σp`.
/// A length of zero answers zeros and one past `KEYS_HELD` is held to it.
#[allow(clippy::too_many_lines)]
pub fn write_attention() -> String {
    let mut out = Source::new(
        "whisper_attention_gfx1201_v1.s",
        "gfx1201 Whisper decoder attention of one row and one 64-wide head a workgroup of eight waves over a seat's half-precision keys and values (self cache or cross region): scores, softmax and the weighted values, the keys dealt over the waves, every sum in a fixed order.",
    );
    let threads = 32 * ATTENTION_WAVES;
    // v1 thread * 4, v2 key, v3 key row offset, v4 max / sum, v5 scale, v6 .. v7 fold scratch,
    // v8 .. v39 one key's 64 halves, v40 .. v103 the output partials, v104 score, v105 p,
    // v106 .. v109 scratch, v110 wave, v111 lane * 4
    let (kv, part) = (8_u32, 40_u32);
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[16:19], s[0:1], 0x30");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s16 heads, s17 d, s18 seat stride, s19 scale log2 e; s20 row, s21 head");
    out.line("s_mov_b32 s28, ttmp9");
    out.divide("s28", "s16", 2, 3, 4);
    out.line("v_readfirstlane_b32 s20, v2");
    out.line("v_readfirstlane_b32 s21, v3");
    out.line("s_lshl_b32 s22, s20, 2");
    out.line("s_load_dword s23, s[10:11], s22");
    out.line("s_load_dword s24, s[12:13], s22");
    out.comment("s25 the row's head in elements: row d + 64 head");
    out.line("s_mul_i32 s25, s20, s17");
    out.line(&format!(
        "s_lshl_b32 s26, s21, {}",
        WHISPER_HEAD_WIDTH.trailing_zeros()
    ));
    out.line("s_add_u32 s25, s25, s26");
    out.line("s_lshl_b32 s27, s25, 2");
    out.line("s_add_u32 s4, s4, s27");
    out.line("s_addc_u32 s5, s5, 0");
    out.line("s_lshl_b32 s27, s25, 1");
    out.line("s_add_u32 s14, s14, s27");
    out.line("s_addc_u32 s15, s15, 0");
    out.comment("the query, 64 values, into s[32:95]");
    out.line("s_load_dwordx16 s[32:47], s[4:5], 0x0");
    out.line("s_load_dwordx16 s[48:63], s[4:5], 0x40");
    out.line("s_load_dwordx16 s[64:79], s[4:5], 0x80");
    out.line("s_load_dwordx16 s[80:95], s[4:5], 0xc0");
    out.line("s_wait_kmcnt 0x0");
    out.comment("a row of no keys answers zeros; past the keys held, the keys held");
    out.line(&format!("s_min_u32 s24, s24, {KEYS_HELD}"));
    out.comment("s23 seat, s24 keys; the head's keys and values: seat stride seat + 64 head");
    out.line("s_mul_i32 s27, s23, s18");
    out.line("s_add_u32 s27, s27, s26");
    out.line("s_lshl_b32 s27, s27, 1");
    out.line("s_add_u32 s6, s6, s27");
    out.line("s_addc_u32 s7, s7, 0");
    out.line("s_add_u32 s8, s8, s27");
    out.line("s_addc_u32 s9, s9, 0");
    out.line("s_lshl_b32 s29, s17, 1");
    out.comment("s30 the passes over the keys, a key a thread a pass; s31 the last key");
    out.line(&format!("s_add_u32 s30, s24, {}", threads - 1));
    out.line(&format!(
        "s_lshr_b32 s30, s30, {}",
        threads.trailing_zeros()
    ));
    out.line("s_add_i32 s31, s24, -1");
    out.line("s_mov_b32 s26, 0x76543210");
    out.line("s_mov_b32 s27, 0xfedcba98");
    out.line("v_lshlrev_b32 v1, 2, v0");
    out.line("v_lshrrev_b32 v110, 5, v0");
    out.line("v_and_b32 v111, 31, v0");
    out.line("v_lshlrev_b32 v111, 2, v111");
    out.line("v_mov_b32 v5, s19");
    out.line("v_mov_b32 v4, 0xff800000");
    out.comment("v109 this wave's fold region, v108 this wave's slot of the waves' values");
    out.line(&format!("v_lshl_add_u32 v109, v110, 7, {ATTENTION_FOLDS}"));
    out.line("v_add_u32 v109, v109, v111");
    out.line(&format!(
        "v_lshl_add_u32 v108, v110, 2, {ATTENTION_WAVE_VALUES}"
    ));
    let load_key = |out: &mut Source, base: &str| {
        out.comment("the thread's key, clamped to the last, and its row offset");
        out.line("v_min_u32 v3, s31, v2");
        out.line("v_mul_lo_u32 v3, v3, s29");
        for q in 0..8 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v3, {base} offset:{}",
                kv + 4 * q,
                kv + 4 * q + 3,
                16 * q
            ));
        }
        out.line("s_wait_loadcnt 0x0");
    };
    // the wave's fold of v4 by `operation`, through its own region
    let fold = |out: &mut Source, operation: &str| {
        for offset in [16_u32, 8, 4, 2, 1] {
            out.line("ds_store_b32 v109, v4");
            out.line(&format!("v_xor_b32 v6, {}, v109", offset * 4));
            out.line("s_wait_dscnt 0x0");
            out.line("ds_load_b32 v7, v6");
            out.line("s_wait_dscnt 0x0");
            out.line(&format!("{operation} v4, v4, v7"));
        }
    };
    // every wave's v4 into its slot, the barrier, and the waves folded in ascending order
    let across = |out: &mut Source, operation: &str, slot: u32| {
        out.line(&format!("ds_store_b32 v108, v4 offset:{slot}"));
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        out.line("v_mov_b32 v6, 0");
        out.line(&format!(
            "ds_load_b32 v4, v6 offset:{}",
            ATTENTION_WAVE_VALUES + slot
        ));
        for wave in 1..ATTENTION_WAVES {
            out.line(&format!(
                "ds_load_b32 v7, v6 offset:{}",
                ATTENTION_WAVE_VALUES + slot + 4 * wave
            ));
            out.line("s_wait_dscnt 0x0");
            out.line(&format!("{operation} v4, v4, v7"));
        }
        out.line("s_wait_dscnt 0x0");
    };
    out.line("s_cmp_eq_u32 s24, 0");
    out.line("s_cbranch_scc1 .Lempty");
    out.comment("the scores, times scale log2 e, into local memory");
    out.line("v_mov_b32 v2, v0");
    out.line("s_mov_b32 s100, s30");
    out.label(".Lscore");
    load_key(&mut out, "s[6:7]");
    out.line("v_mov_b32 v104, 0");
    for i in 0..WHISPER_HEAD_WIDTH {
        let reg = kv + i / 2;
        let select = if i % 2 == 0 { "[0,0,0]" } else { "[1,0,0]" };
        out.line(&format!(
            "v_fma_mix_f32 v104, v{reg}, s{}, v104 op_sel:{select} op_sel_hi:[1,0,0]",
            32 + i
        ));
    }
    out.line("v_mul_f32 v104, v104, v5");
    out.line("v_cmp_gt_u32 vcc_lo, s24, v2");
    out.line("v_cndmask_b32 v104, 0xff800000, v104, vcc_lo");
    out.line("v_max_num_f32 v4, v4, v104");
    out.line("v_lshlrev_b32 v106, 2, v2");
    out.line("s_and_saveexec_b32 s101, vcc_lo");
    out.line("ds_store_b32 v106, v104");
    out.line("s_mov_b32 exec_lo, s101");
    out.line(&format!("v_add_u32 v2, {threads}, v2"));
    out.line("s_sub_u32 s100, s100, 1");
    out.line("s_cmp_lg_u32 s100, 0");
    out.line("s_cbranch_scc1 .Lscore");
    out.line("s_wait_dscnt 0x0");
    fold(&mut out, "v_max_num_f32");
    across(&mut out, "v_max_num_f32", 0);
    out.comment("the exponentials, back into local memory, and their sum");
    out.line("v_mov_b32 v107, v4");
    out.line("v_mov_b32 v4, 0");
    out.line("v_mov_b32 v2, v0");
    out.line("s_mov_b32 s100, s30");
    out.label(".Lexponent");
    out.line("v_cmp_gt_u32 vcc_lo, s24, v2");
    out.line("s_and_saveexec_b32 s101, vcc_lo");
    out.line("v_lshlrev_b32 v106, 2, v2");
    out.line("ds_load_b32 v105, v106");
    out.line("s_wait_dscnt 0x0");
    out.line("v_sub_f32 v105, v105, v107");
    out.line("v_exp_f32 v105, v105");
    out.line("v_add_f32 v4, v4, v105");
    out.line("ds_store_b32 v106, v105");
    out.line("s_mov_b32 exec_lo, s101");
    out.line(&format!("v_add_u32 v2, {threads}, v2"));
    out.line("s_sub_u32 s100, s100, 1");
    out.line("s_cmp_lg_u32 s100, 0");
    out.line("s_cbranch_scc1 .Lexponent");
    out.line("s_wait_dscnt 0x0");
    fold(&mut out, "v_add_f32");
    across(&mut out, "v_add_f32", 4 * ATTENTION_WAVES);
    out.line("v_rcp_f32 v4, v4");
    out.comment("each thread's sum over its own keys of p times the value, in ascending key order");
    for i in 0..WHISPER_HEAD_WIDTH {
        out.line(&format!("v_mov_b32 v{}, 0", part + i));
    }
    out.line("v_mov_b32 v2, v0");
    out.line("s_mov_b32 s100, s30");
    out.label(".Lweigh");
    load_key(&mut out, "s[8:9]");
    out.line("v_cmp_gt_u32 vcc_lo, s24, v2");
    out.line("v_lshlrev_b32 v106, 2, v2");
    out.line("v_mov_b32 v105, 0");
    out.line("s_and_saveexec_b32 s101, vcc_lo");
    out.line("ds_load_b32 v105, v106");
    out.line("s_mov_b32 exec_lo, s101");
    out.line("s_wait_dscnt 0x0");
    for i in 0..WHISPER_HEAD_WIDTH {
        let reg = kv + i / 2;
        let select = if i % 2 == 0 { "[0,0,0]" } else { "[1,0,0]" };
        out.line(&format!(
            "v_fma_mix_f32 v{0}, v{reg}, v105, v{0} op_sel:{select} op_sel_hi:[1,0,0]",
            part + i
        ));
    }
    out.line(&format!("v_add_u32 v2, {threads}, v2"));
    out.line("s_sub_u32 s100, s100, 1");
    out.line("s_cmp_lg_u32 s100, 0");
    out.line("s_cbranch_scc1 .Lweigh");
    out.comment("the wave's lanes folded in registers; lane zero writes its wave's row");
    for i in 0..WHISPER_HEAD_WIDTH {
        butterfly_dpp(&mut out, part + i, 6);
    }
    out.line("v_cmp_eq_u32 vcc_lo, 0, v111");
    out.line("s_and_saveexec_b32 s101, vcc_lo");
    out.line(&format!(
        "v_lshl_add_u32 v106, v110, 8, {}",
        ATTENTION_WAVE_VALUES + 8 * ATTENTION_WAVES
    ));
    for q in 0..16 {
        out.line(&format!(
            "ds_store_b128 v106, v[{}:{}] offset:{}",
            part + 4 * q,
            part + 4 * q + 3,
            16 * q
        ));
    }
    out.line("s_mov_b32 exec_lo, s101");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment("wave zero: lane l adds elements 2l and 2l + 1 of every wave in ascending order");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v110");
    out.line("s_and_saveexec_b32 s101, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.line("v_lshlrev_b32 v106, 1, v111");
    out.line("v_mov_b32 v8, 0");
    out.line("v_mov_b32 v9, 0");
    for wave in 0..ATTENTION_WAVES {
        out.line(&format!(
            "ds_load_b64 v[{}:{}], v106 offset:{}",
            10 + 2 * wave,
            11 + 2 * wave,
            ATTENTION_WAVE_VALUES + 8 * ATTENTION_WAVES + 256 * wave
        ));
    }
    out.line("s_wait_dscnt 0x0");
    for wave in 0..ATTENTION_WAVES {
        out.line(&format!("v_add_f32 v8, v8, v{}", 10 + 2 * wave));
        out.line(&format!("v_add_f32 v9, v9, v{}", 11 + 2 * wave));
    }
    out.line("v_mul_f32 v8, v8, v4");
    out.line("v_mul_f32 v9, v9, v4");
    out.line("v_cvt_f16_f32 v8, v8");
    out.line("v_cvt_f16_f32 v9, v9");
    out.line("v_pack_b32_f16 v8, v8, v9");
    out.line("global_store_dword v111, v8, s[14:15]");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.label(".Lempty");
    out.line("v_cmp_gt_u32 vcc_lo, 32, v0");
    out.line("s_and_saveexec_b32 s101, vcc_lo");
    out.line("v_mov_b32 v8, 0");
    out.line("v_lshlrev_b32 v106, 2, v0");
    out.line("global_store_dword v106, v8, s[14:15]");
    out.line("s_endpgm");
    out.finish()
}

/// **The decoder's input rows**: `x[r] = embedding[token r] + positions[position r]`, the half
/// embedding widened exactly. Kernel arguments (48 bytes): `embedding` (f16, rows of d),
/// `positions` (f32, rows of d), `tokens` (u32 a row), `positions of the rows` (u32 a row), `x`
/// (f32), `d` (a multiple of 128, at most `128 · ROW_CHUNKS`). One row a workgroup.
pub fn write_embed() -> String {
    let mut out = Source::new(
        "whisper_embed_gfx1201_v1.s",
        "gfx1201 Whisper decoder input rows: the half-precision token embedding widened and the learned position row added, one row a single-wave workgroup.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dword s14, s[0:1], 0x28");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s15, ttmp9, 2");
    out.line("s_load_dword s16, s[8:9], s15");
    out.line("s_load_dword s17, s[10:11], s15");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s16 token, s17 position, s14 d; the three rows");
    out.line("s_mul_i32 s18, s16, s14");
    out.line("s_lshl_b32 s18, s18, 1");
    out.line("s_add_u32 s4, s4, s18");
    out.line("s_addc_u32 s5, s5, 0");
    out.line("s_mul_i32 s18, s17, s14");
    out.line("s_lshl_b32 s18, s18, 2");
    out.line("s_add_u32 s6, s6, s18");
    out.line("s_addc_u32 s7, s7, 0");
    out.line("s_mul_i32 s18, ttmp9, s14");
    out.line("s_lshl_b32 s18, s18, 2");
    out.line("s_add_u32 s12, s12, s18");
    out.line("s_addc_u32 s13, s13, 0");
    out.line("s_lshr_b32 s19, s14, 7");
    out.line("v_lshlrev_b32 v1, 3, v0");
    out.line("v_lshlrev_b32 v2, 4, v0");
    for k in 0..ROW_CHUNKS {
        out.line(&format!("s_cmp_le_u32 s19, {k}"));
        out.line(&format!("s_cbranch_scc1 .Ldone_{k}"));
        out.line(&format!(
            "global_load_dwordx2 v[4:5], v1, s[4:5] offset:{}",
            256 * k
        ));
        out.line(&format!(
            "global_load_dwordx4 v[8:11], v2, s[6:7] offset:{}",
            512 * k
        ));
        out.line("s_wait_loadcnt 0x0");
        out.line("v_cvt_f32_f16_e32 v12, v4");
        out.line("v_lshrrev_b32 v4, 16, v4");
        out.line("v_cvt_f32_f16_e32 v13, v4");
        out.line("v_cvt_f32_f16_e32 v14, v5");
        out.line("v_lshrrev_b32 v5, 16, v5");
        out.line("v_cvt_f32_f16_e32 v15, v5");
        for i in 0..4 {
            out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", 12 + i, 8 + i));
        }
        out.line(&format!(
            "global_store_dwordx4 v2, v[12:15], s[12:13] offset:{}",
            512 * k
        ));
    }
    for k in 0..ROW_CHUNKS {
        out.label(&format!(".Ldone_{k}"));
    }
    out.line("s_endpgm");
    out.finish()
}

/// **The key and value store of one row a workgroup**: `f32` rows rounded to half into a seat's
/// cache at the row's position. Kernel arguments (64 bytes): `keys`, `values` (f32, rows of d),
/// the cache's `keys`, `values` (f16), `seats`, `positions` (u32 a row), `d` (a multiple of 128,
/// at most `128 · ROW_CHUNKS`), the seat stride (elements). Row `r` lands at `seat · stride +
/// position · d`.
pub fn write_kv_store() -> String {
    let mut out = Source::new(
        "whisper_kv_store_gfx1201_v1.s",
        "gfx1201 Whisper key and value store: one f32 row of each rounded to half precision into a seat's cache at the row's position, one row a single-wave workgroup.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dwordx2 s[16:17], s[0:1], 0x30");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s18, ttmp9, 2");
    out.line("s_load_dword s19, s[12:13], s18");
    out.line("s_load_dword s20, s[14:15], s18");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s19 seat, s20 position, s16 d, s17 seat stride");
    out.line("s_mul_i32 s21, ttmp9, s16");
    out.line("s_lshl_b32 s21, s21, 2");
    out.line("s_add_u32 s4, s4, s21");
    out.line("s_addc_u32 s5, s5, 0");
    out.line("s_add_u32 s6, s6, s21");
    out.line("s_addc_u32 s7, s7, 0");
    out.line("s_mul_i32 s21, s19, s17");
    out.line("s_mul_i32 s22, s20, s16");
    out.line("s_add_u32 s21, s21, s22");
    out.line("s_lshl_b32 s21, s21, 1");
    out.line("s_add_u32 s8, s8, s21");
    out.line("s_addc_u32 s9, s9, 0");
    out.line("s_add_u32 s10, s10, s21");
    out.line("s_addc_u32 s11, s11, 0");
    out.line("s_lshr_b32 s23, s16, 7");
    out.line("v_lshlrev_b32 v1, 4, v0");
    out.line("v_lshlrev_b32 v2, 3, v0");
    for k in 0..ROW_CHUNKS {
        out.line(&format!("s_cmp_le_u32 s23, {k}"));
        out.line(&format!("s_cbranch_scc1 .Ldone_{k}"));
        out.line(&format!(
            "global_load_dwordx4 v[4:7], v1, s[4:5] offset:{}",
            512 * k
        ));
        out.line(&format!(
            "global_load_dwordx4 v[8:11], v1, s[6:7] offset:{}",
            512 * k
        ));
        out.line("s_wait_loadcnt 0x0");
        for i in 0..8 {
            out.line(&format!("v_cvt_f16_f32 v{0}, v{0}", 4 + i));
        }
        out.line("v_pack_b32_f16 v12, v4, v5");
        out.line("v_pack_b32_f16 v13, v6, v7");
        out.line("v_pack_b32_f16 v14, v8, v9");
        out.line("v_pack_b32_f16 v15, v10, v11");
        out.line(&format!(
            "global_store_dwordx2 v2, v[12:13], s[8:9] offset:{}",
            256 * k
        ));
        out.line(&format!(
            "global_store_dwordx2 v2, v[14:15], s[10:11] offset:{}",
            256 * k
        ));
    }
    for k in 0..ROW_CHUNKS {
        out.label(&format!(".Ldone_{k}"));
    }
    out.line("s_endpgm");
    out.finish()
}

/// Query tiles of sixteen one flash-attention wave holds: the key and value tiles it reads serve
/// both.
pub const FLASH_QUERY_TILES: u32 = 2;
/// Bytes of the flash attention's kernel arguments.
pub const FLASH_KERNARG_BYTES: u32 = 64;
/// The head width of the vision tower's flash attention (ADR-0065): Qwen3-VL's 72-wide heads, each
/// zero-padded to 80 by the loader so a head is five whole `k` steps of sixteen.
pub const FLASH_D80_HEAD_WIDTH: u32 = 80;

/// The file the flash attention over heads of `d` is written to.
pub fn flash_file(d: u32) -> &'static str {
    match d {
        WHISPER_HEAD_WIDTH => "whisper_flash_gfx1201_v1.s",
        FLASH_D80_HEAD_WIDTH => "whisper_flash_d80_gfx1201_v1.s",
        _ => panic!("no flash attention over heads of {d}"),
    }
}

/// **The encoder's bidirectional attention, flash style, on the matrix unit** (TF-P02-129 S4).
/// Kernel arguments (`FLASH_KERNARG_BYTES`):
///
/// ```text
/// 0x00 q (f16, rows of d)  0x08 k (f16, rows of d)  0x10 vt (f16, d rows of the padded keys)
/// 0x18 out (f16, rows of d)  0x20 positions  0x24 d  0x28 padded keys (vt's row stride, a
/// multiple of 16)  0x2c heads  0x30 scale log2 e (f32)  0x34 query groups (of 32 queries)
/// ```
///
/// Workgroup `g` is head `g / groups` and the 32 queries `32 (g % groups)`. `q` and `k` hold the
/// padded keys' rows (the padding finite), `vt` zeros past the positions. A wave walks the keys in
/// tiles of sixteen, ascending: `S = K · Qᵀ` on the matrix unit (four `k` steps over the head),
/// keys past the positions masked to minus infinity, the online softmax per query (the tile's
/// maximum and sum folded across the lane pair that holds a query's keys, the running output
/// rescaled by `2^(m − m')`), and `O += Vᵀ · P` with the probabilities rounded to half. The output
/// is `O / Σp`, rounded to half. Every sum's order is the tile order; a query's answer depends on
/// its own row and the keys alone.
pub fn write_flash() -> String {
    write_flash_width(WHISPER_HEAD_WIDTH)
}

/// [`write_flash`] over heads of [`FLASH_D80_HEAD_WIDTH`] (ADR-0065, the vision tower): five `k`
/// steps for the scores and five dimension tiles for the output, the same arguments, walk and order
/// of summation. No local memory and no bound on the keys but the 32-bit offsets the caller admits.
pub fn write_flash_d80() -> String {
    write_flash_width(FLASH_D80_HEAD_WIDTH)
}

/// The flash attention over heads of `d` (a multiple of sixteen): `d / 16` steps of sixteen over a
/// head for the scores and as many dimension tiles for the output. At 64 it is the Whisper program.
#[allow(clippy::too_many_lines)]
fn write_flash_width(d: u32) -> String {
    let file = flash_file(d);
    let description = if d == WHISPER_HEAD_WIDTH {
        "gfx1201 Whisper encoder bidirectional attention of 32 queries and one 64-wide head a single-wave workgroup on v_wmma_f32_16x16x16_f16: scores, online softmax and weighted values over sixteen-key tiles, in key order.".to_owned()
    } else {
        format!(
            "gfx1201 vision-tower bidirectional attention of 32 queries and one {d}-wide head a single-wave workgroup on v_wmma_f32_16x16x16_f16: scores, online softmax and weighted values over sixteen-key tiles, in key order."
        )
    };
    let mut out = Source::new(file, &description);
    // `d / 16` k steps over a head for the scores and as many dimension tiles of the output
    let steps = d / 16;
    let tiles_word = match steps {
        4 => "four",
        5 => "five",
        _ => unreachable!("a flash head of {d}"),
    };
    let qt = FLASH_QUERY_TILES;
    // v8.. the queries (B operands): tile t, k step j at 8 + 4 steps t + 4 j
    let qb = 8_u32;
    let k_set = [qb + 4 * steps * qt, qb + 4 * steps * qt + 4 * steps];
    let v_set = [k_set[1] + 4 * steps, k_set[1] + 8 * steps];
    let s = v_set[1] + 4 * steps;
    let o = s + 8 * qt;
    let p = o + 8 * steps * qt;
    let m = p + 4 * qt;
    let l = m + qt;
    let t = l + qt;
    // the head's columns in bytes, and a shift where the program has always used one
    let head_columns = |out: &mut Source, destination: &str, source: &str| {
        if d.is_power_of_two() {
            out.line(&format!(
                "s_lshl_b32 {destination}, {source}, {}",
                (2 * d).trailing_zeros()
            ));
        } else {
            out.line(&format!("s_mul_i32 {destination}, {source}, {}", 2 * d));
        }
    };
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dwordx2 s[16:17], s[0:1], 0x30");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s12 positions, s13 d, s14 padded keys, s15 heads, s16 scale log2 e, s17 groups");
    out.line("s_mov_b32 s28, ttmp9");
    out.divide("s28", "s17", 2, 3, 4);
    out.line("v_readfirstlane_b32 s18, v2");
    out.line("v_readfirstlane_b32 s19, v3");
    out.comment("s18 head, s19 group; s20 the first query");
    out.line(&format!("s_mul_i32 s20, s19, {}", 16 * qt));
    out.comment(&format!(
        "the head's columns of q, k and out: {d} head elements, {} bytes",
        2 * d
    ));
    head_columns(&mut out, "s21", "s18");
    for base in [4_u32, 6, 10] {
        out.line(&format!("s_add_u32 s{base}, s{base}, s21"));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", base + 1, base + 1));
    }
    out.comment(&format!(
        "the head's rows of vt: {d} head rows of the padded keys"
    ));
    out.line("s_mul_i32 s21, s18, s14");
    head_columns(&mut out, "s21", "s21");
    out.line("s_add_u32 s8, s8, s21");
    out.line("s_addc_u32 s9, s9, 0");
    out.line("s_lshl_b32 s22, s13, 1");
    out.comment("s22 a row of q, k or out in bytes; s23 sixteen rows; s24 a vt row in bytes");
    out.line("s_lshl_b32 s23, s13, 5");
    out.line("s_lshl_b32 s24, s14, 1");
    out.line("s_mov_b32 s26, 0x76543210");
    out.line("s_mov_b32 s27, 0xfedcba98");
    out.line("v_and_b32 v1, 15, v0");
    out.line("v_lshrrev_b32 v2, 4, v0");
    out.line("v_lshlrev_b32 v7, 4, v2");
    out.comment("v3 a lane's query row offset in the first tile, v4 its key row offset, v5 .. the");
    out.comment(&format!(
        "value offsets of its {tiles_word} dimension tiles"
    ));
    out.line("v_add_u32 v3, s20, v1");
    out.line("v_mul_lo_u32 v3, v3, s22");
    out.line("v_add_u32 v3, v3, v7");
    out.line("v_mul_lo_u32 v4, v1, s22");
    out.line("v_add_u32 v4, v4, v7");
    for tile in 0..qt {
        for j in 0..steps {
            let at = qb + 4 * steps * tile + 4 * j;
            out.line(&format!(
                "global_load_dwordx4 v[{at}:{}], v3, s[4:5] offset:{}",
                at + 3,
                32 * j
            ));
        }
        if tile + 1 < qt {
            out.line("v_add_u32 v3, s23, v3");
        }
    }
    // the value offsets: row 16c + r of vt, then this lane's half of the key tile
    let vo = t + 6;
    for c in 0..steps {
        out.line(&format!("v_add_u32 v{}, {}, v1", vo + c, 16 * c));
        out.line(&format!("v_mul_lo_u32 v{0}, v{0}, s24", vo + c));
        out.line(&format!("v_add_u32 v{0}, v{0}, v7", vo + c));
    }
    for tile in 0..qt {
        out.line(&format!("v_mov_b32 v{}, 0xff800000", m + tile));
        out.line(&format!("v_mov_b32 v{}, 0", l + tile));
        for index in 0..8 * steps {
            out.line(&format!("v_mov_b32 v{}, 0", o + 8 * steps * tile + index));
        }
    }
    out.comment("s25 the key tiles left, s29 the first key of the tile being computed");
    out.line("s_add_u32 s25, s12, 15");
    out.line("s_lshr_b32 s25, s25, 4");
    out.line("s_mov_b32 s29, 0");
    let load = |out: &mut Source, set: usize| {
        for j in 0..steps {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v4, s[6:7] offset:{}",
                k_set[set] + 4 * j,
                k_set[set] + 4 * j + 3,
                32 * j
            ));
        }
        for c in 0..steps {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{}, s[8:9]",
                v_set[set] + 4 * c,
                v_set[set] + 4 * c + 3,
                vo + c
            ));
        }
        out.comment("the next tile: sixteen key rows of k, sixteen keys of vt");
        out.line("s_add_u32 s6, s6, s23");
        out.line("s_addc_u32 s7, s7, 0");
        out.line("s_add_u32 s8, s8, 32");
        out.line("s_addc_u32 s9, s9, 0");
    };
    let process = |out: &mut Source, set: usize, label: &str| {
        for tile in 0..qt {
            let st = s + 8 * tile;
            for index in 0..8 {
                out.line(&format!("v_mov_b32 v{}, 0", st + index));
            }
            for j in 0..steps {
                let kb = k_set[set] + 4 * j;
                let q = qb + 4 * steps * tile + 4 * j;
                out.line(&format!(
                    "v_wmma_f32_16x16x16_f16 v[{st}:{}], v[{kb}:{}], v[{q}:{}], v[{st}:{}]",
                    st + 7,
                    kb + 3,
                    q + 3,
                    st + 7
                ));
            }
            for index in 0..8 {
                out.line(&format!("v_mul_f32 v{0}, s16, v{0}", st + index));
            }
        }
        out.comment(
            "keys at or past the positions are minus infinity (only the last tile has any)",
        );
        out.line("s_add_u32 s30, s29, 16");
        out.line("s_cmp_le_u32 s30, s12");
        out.line(&format!("s_cbranch_scc1 .Lunmasked_{label}"));
        out.line("v_lshl_add_u32 v5, v2, 3, s29");
        for index in 0..8 {
            out.line(&format!("v_add_u32 v6, {index}, v5"));
            out.line("v_cmp_gt_u32 vcc_lo, s12, v6");
            for tile in 0..qt {
                let at = s + 8 * tile + index;
                out.line(&format!("v_cndmask_b32 v{at}, 0xff800000, v{at}, vcc_lo"));
            }
        }
        out.label(&format!(".Lunmasked_{label}"));
        for tile in 0..qt {
            let st = s + 8 * tile;
            let (mt, lt) = (m + tile, l + tile);
            out.comment("the tile's maximum over this query's sixteen keys, the lane pair folded");
            out.line(&format!("v_max_num_f32 v{t}, v{st}, v{}", st + 1));
            for index in 2..8 {
                out.line(&format!("v_max_num_f32 v{t}, v{t}, v{}", st + index));
            }
            out.line(&format!("v_permlanex16_b32 v{}, v{t}, s26, s27", t + 1));
            out.line(&format!("v_max_num_f32 v{t}, v{t}, v{}", t + 1));
            out.comment("m' and the rescale 2^(m - m'); a first tile's m is minus infinity");
            out.line(&format!("v_max_num_f32 v{t}, v{mt}, v{t}"));
            out.line(&format!("v_sub_f32 v{}, v{mt}, v{t}", t + 1));
            out.line(&format!("v_exp_f32 v{0}, v{0}", t + 1));
            out.line(&format!("v_mov_b32 v{mt}, v{t}"));
            for index in 0..8 {
                out.line(&format!("v_sub_f32 v{0}, v{0}, v{mt}", st + index));
                out.line(&format!("v_exp_f32 v{0}, v{0}", st + index));
            }
            out.line(&format!("v_add_f32 v{}, v{st}, v{}", t + 2, st + 1));
            for index in 2..8 {
                out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", t + 2, st + index));
            }
            out.line(&format!(
                "v_permlanex16_b32 v{}, v{}, s26, s27",
                t + 3,
                t + 2
            ));
            out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", t + 2, t + 3));
            out.line(&format!("v_fma_f32 v{lt}, v{lt}, v{}, v{}", t + 1, t + 2));
            for index in 0..8 * steps {
                out.line(&format!(
                    "v_mul_f32 v{0}, v{0}, v{1}",
                    o + 8 * steps * tile + index,
                    t + 1
                ));
            }
            let pt = p + 4 * tile;
            for pair in 0..4 {
                out.line(&format!("v_cvt_f16_f32 v{0}, v{0}", st + 2 * pair));
                out.line(&format!("v_cvt_f16_f32 v{0}, v{0}", st + 2 * pair + 1));
                out.line(&format!(
                    "v_pack_b32_f16 v{}, v{}, v{}",
                    pt + pair,
                    st + 2 * pair,
                    st + 2 * pair + 1
                ));
            }
        }
        for tile in 0..qt {
            let pt = p + 4 * tile;
            for c in 0..steps {
                let oc = o + 8 * steps * tile + 8 * c;
                let vb = v_set[set] + 4 * c;
                out.line(&format!(
                    "v_wmma_f32_16x16x16_f16 v[{oc}:{}], v[{vb}:{}], v[{pt}:{}], v[{oc}:{}]",
                    oc + 7,
                    vb + 3,
                    pt + 3,
                    oc + 7
                ));
            }
        }
        out.line("s_add_u32 s29, s29, 16");
    };
    load(&mut out, 0);
    out.label(".Ltile_a");
    out.line("s_sub_u32 s25, s25, 1");
    out.line("s_cmp_eq_u32 s25, 0");
    out.line("s_cbranch_scc1 .Llast_a");
    load(&mut out, 1);
    out.line(&format!("s_wait_loadcnt {:#x}", 2 * steps));
    process(&mut out, 0, "a");
    out.line("s_sub_u32 s25, s25, 1");
    out.line("s_cmp_eq_u32 s25, 0");
    out.line("s_cbranch_scc1 .Llast_b");
    load(&mut out, 0);
    out.line(&format!("s_wait_loadcnt {:#x}", 2 * steps));
    process(&mut out, 1, "b");
    out.line("s_branch .Ltile_a");
    out.label(".Llast_a");
    out.line("s_wait_loadcnt 0x0");
    process(&mut out, 0, "c");
    out.line("s_branch .Lstore");
    out.label(".Llast_b");
    out.line("s_wait_loadcnt 0x0");
    process(&mut out, 1, "d");
    out.label(".Lstore");
    out.comment(
        "O / Σp into half precision: lane (r, h) holds query r's eight dimensions 8h .. 8h + 7",
    );
    out.comment("of every dimension tile");
    out.line("v_add_u32 v3, s20, v1");
    for tile in 0..qt {
        out.line(&format!("v_rcp_f32 v{t}, v{}", l + tile));
        out.line("v_cmp_gt_u32 vcc_lo, s12, v3");
        out.line("s_and_saveexec_b32 s31, vcc_lo");
        out.line(&format!("s_cbranch_execz .Lskip_{tile}"));
        out.line(&format!("v_mul_lo_u32 v{}, v3, s22", t + 1));
        out.line(&format!("v_add_u32 v{0}, v{0}, v7", t + 1));
        for c in 0..steps {
            let oc = o + 8 * steps * tile + 8 * c;
            for index in 0..8 {
                out.line(&format!("v_mul_f32 v{0}, v{0}, v{t}", oc + index));
                out.line(&format!("v_cvt_f16_f32 v{0}, v{0}", oc + index));
            }
            for pair in 0..4 {
                out.line(&format!(
                    "v_pack_b32_f16 v{}, v{}, v{}",
                    t + 2 + pair,
                    oc + 2 * pair,
                    oc + 2 * pair + 1
                ));
            }
            out.line(&format!(
                "global_store_dwordx4 v{}, v[{}:{}], s[10:11] offset:{}",
                t + 1,
                t + 2,
                t + 5,
                32 * c
            ));
        }
        out.label(&format!(".Lskip_{tile}"));
        out.line("s_mov_b32 exec_lo, s31");
        out.line("v_add_u32 v3, 16, v3");
    }
    out.line("s_endpgm");
    out.finish()
}

/// The vision tower's padded head (ADR-0065): 72 channels a head, the loader's zeros to 80.
pub const ROTARY_HEAD_WIDTH: u32 = 80;
/// The rotated pairs of a head: channel `i` with `i + 36`, `i` in `0..36`.
pub const ROTARY_PAIRS: u32 = 36;
/// Bytes of the rotary's kernel arguments.
pub const ROTARY_KERNARG_BYTES: u32 = 32;

/// **Rotary by table on a half tensor, in place** (ADR-0065, the vision tower). Kernel arguments
/// (`ROTARY_KERNARG_BYTES`):
///
/// ```text
/// 0x00 x (f16, rows of `stride` elements, heads of ROTARY_HEAD_WIDTH)  0x08 table (f32, a row of
/// ROTARY_PAIRS cosines then ROTARY_PAIRS sines)  0x10 rows  0x14 heads  0x18 stride (elements, even)
/// ```
///
/// Workgroup `g` is row `g / heads` and head `g % heads`; a row at or past `rows` is left alone.
/// Lane `l < 18` rotates the pairs `2l` and `2l + 1`: `x'ᵢ = xᵢ c − xᵢ₊₃₆ s` and `x'ᵢ₊₃₆ = xᵢ₊₃₆ c +
/// xᵢ s`, each one product and one fused multiply-add in `f32` (`c`, `s` the row's `cos[i]`,
/// `sin[i]`), rounded to half once. Channels `72..80` are neither read nor written. One table row
/// serves every head of its row; the host builds it, so the program takes no trigonometry.
pub fn write_rotary_table() -> String {
    let mut out = Source::new(
        "whisper_rotary_table_gfx1201_v1.s",
        "gfx1201 vision-tower rotary by a per-row f32 cosine and sine table, in place on a half-precision tensor of padded 80-wide heads: the 36 rotate-half pairs of one row and one head a single-wave workgroup, in f32 and rounded to half once.",
    );
    let half_bytes = 2 * ROTARY_PAIRS;
    let table_half = 4 * ROTARY_PAIRS;
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x10");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s8 rows, s9 heads, s10 stride; s12 row, s13 head");
    out.line("s_mov_b32 s28, ttmp9");
    out.divide("s28", "s9", 2, 3, 4);
    out.line("v_readfirstlane_b32 s12, v2");
    out.line("v_readfirstlane_b32 s13, v3");
    out.line("s_cmp_ge_u32 s12, s8");
    out.line("s_cbranch_scc1 .Ldone");
    out.comment(&format!(
        "the head: (row stride + {ROTARY_HEAD_WIDTH} head) halves; the table row: {} bytes a row",
        2 * table_half
    ));
    out.line("s_mul_i32 s14, s12, s10");
    out.line(&format!("s_mul_i32 s15, s13, {ROTARY_HEAD_WIDTH}"));
    out.line("s_add_u32 s14, s14, s15");
    out.line("s_lshl_b32 s14, s14, 1");
    out.line("s_add_u32 s4, s4, s14");
    out.line("s_addc_u32 s5, s5, 0");
    out.line(&format!("s_mul_i32 s14, s12, {}", 2 * table_half));
    out.line("s_add_u32 s6, s6, s14");
    out.line("s_addc_u32 s7, s7, 0");
    out.comment("lane l < 18 holds the pairs 2l and 2l + 1");
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {}, v0", ROTARY_PAIRS / 2));
    out.line("s_and_saveexec_b32 s16, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.line("v_lshlrev_b32 v1, 2, v0");
    out.line("v_lshlrev_b32 v5, 3, v0");
    out.line("global_load_dword v6, v1, s[4:5]");
    out.line(&format!(
        "global_load_dword v7, v1, s[4:5] offset:{half_bytes}"
    ));
    out.line("global_load_dwordx2 v[8:9], v5, s[6:7]");
    out.line(&format!(
        "global_load_dwordx2 v[10:11], v5, s[6:7] offset:{table_half}"
    ));
    out.line("s_wait_loadcnt 0x0");
    out.comment("v12, v13 the first half's pair, v14, v15 the second's");
    out.line("v_cvt_f32_f16_e32 v12, v6");
    out.line("v_lshrrev_b32 v6, 16, v6");
    out.line("v_cvt_f32_f16_e32 v13, v6");
    out.line("v_cvt_f32_f16_e32 v14, v7");
    out.line("v_lshrrev_b32 v7, 16, v7");
    out.line("v_cvt_f32_f16_e32 v15, v7");
    for pair in 0..2 {
        let (a, b) = (12 + pair, 14 + pair);
        let (c, s) = (8 + pair, 10 + pair);
        let (ra, rb) = (16 + pair, 18 + pair);
        out.line(&format!("v_mul_f32 v{ra}, v{b}, v{s}"));
        out.line(&format!("v_fma_f32 v{ra}, v{a}, v{c}, -v{ra}"));
        out.line(&format!("v_mul_f32 v{rb}, v{a}, v{s}"));
        out.line(&format!("v_fma_f32 v{rb}, v{b}, v{c}, v{rb}"));
        out.line(&format!("v_cvt_f16_f32 v{ra}, v{ra}"));
        out.line(&format!("v_cvt_f16_f32 v{rb}, v{rb}"));
    }
    out.line("v_pack_b32_f16 v6, v16, v17");
    out.line("v_pack_b32_f16 v7, v18, v19");
    out.line("global_store_dword v1, v6, s[4:5]");
    out.line(&format!(
        "global_store_dword v1, v7, s[4:5] offset:{half_bytes}"
    ));
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}
