// =============================================================================
// File: mx_quantize.rs
// Description: The dynamic MXFP4 activation quantize-dequantize of the Quark W4A4 profile, in place over the half-precision activations a matrix product reads: one thread a 32-element block, Quark's even scale and round-half-to-even E2M1 elements, every result exact in half precision.
// Example: kernel-forge mx-quantize-half backends/amd/asm/mx_quantize_half_gfx1201_v1.s
// =============================================================================

//! **What it computes** (`tenta_reference::mxfp4`, from Quark 0.13's `even_round` and
//! `fake_quantize_element`). For one block of 32 activations `x`, widened to single precision:
//!
//! 1. `amax = max |x|` (`v_maximum_f32`, IEEE 754-2019 maximum: a NaN element makes it NaN, as
//!    Quark's maximum does);
//! 2. the exponent `E` of `amax` rounded to one mantissa bit, ties away from zero — `(bits + 2^21)
//!    & 0xff800000` — and the scale `2^s`, `s = max(E − 127 − 2, −127)`;
//! 3. each `y = x · 2^-s` rounded to E2M1, ties to the even code, saturated at six: below two the
//!    step is a half, from two to four one, from four on two — `rndne(2|y|) / 2`, `rndne(|y|)` and
//!    `min(2 · rndne(|y| / 2), 6)` — each scaling by a power of two exact; a zero answers `+0`;
//! 4. the code times `2^s`, narrowed to half precision.
//!
//! **A NaN propagates** (owner decision of 2026-11-08, ADR-0063 amendment of that date: a NaN reaches
//! the head and ends as the no-token pick, on every road). The block maximum is `v_maximum_f32` and
//! the clamp at six `v_minimum_f32`, never the `_num_` forms (IEEE maximumNumber/minimumNumber), which
//! drop a NaN operand: with them a NaN element became the largest code `±6 · 2^s` and a NaN state of a
//! W4A4 model answered finite rows. Now a NaN element answers NaN (the compares of step 3 are false for
//! it, the sign test `v_cmp_neq_f32` is unordered and true, `v_cvt_pk_rtz_f16_f32` narrows it to a
//! half NaN), and a block holding one has a NaN maximum, whose scale answers its finite elements as
//! zeros or codes of the same block's NaN-carrying row; every product reading the block answers NaN.
//! For every input that holds no NaN the two forms are the same function (IEEE 754-2019 orders
//! `-0` below `+0` in both; they differ only on a NaN operand), so every finite or infinite block
//! answers the bits it answered before: an infinite element still saturates to `±6 · 2^s`.
//! The same rule, the same instructions, hold in every program that folds this quantization in
//! (`block_tail`, `activation::silu_half_flat_mx`, `small::sigmoid_gate_half_mx`, the delta rule's
//! tile, the normalization's half form, the gated products) and in the E4M3 quantizer of the
//! compressed exchange (`gemm_mxfp4::compressed_exchange`), where a `v_med3_num_f32` clamp to `±448`
//! is `v_maximum_f32` to `-448` then `v_minimum_f32` to `448` and the scale's floor is
//! `v_maximum_f32`: a NaN makes the token's scale and its codes NaN (`v_cvt_pk_fp8_f32` answers the
//! E4M3 NaN code). Each of these is a function of one token's row, so a NaN stays in the row that
//! holds it. **The FP8 prompt mode's W4A8 programs carry a NaN the same way** (`mxfp4_w4a8`:
//! `rms_fp8`, `half_fp8`, `mx_activation_fp8`, `mx_activation_fp8_maximum`, `mxfp4_w4a8_t256`; the
//! ADR-0063 amendment of 2026-11-08, point 7): their number forms had hidden that `rms_fp8`'s lanes
//! holding no group of a row (threads 128 to 255 of a 5,120-wide row) multiplied their zero values
//! by weight registers they never loaded, and a stale NaN or infinity there made the token's maximum
//! NaN; those registers are now cleared with the values. **The FP8 cache's writers keep their codes numbers**
//! (`small::head_norm_rotary_fp8`, `attention_fp8::write_append`): the cache is read across rows and
//! positions, under masks that weight a position zero, so a NaN code there would reach rows that
//! never held one (the served pair fenced on it, window a32-nan2); the row that holds the NaN still
//! answers no token through its own activations.
//!
//! The narrowing is exact for every block whose maximum is at least `2^-21`; a smaller block's
//! smallest codes fall below half precision's least step and round. Inputs are half-precision
//! values, so no block reaches the clamps of step 2 except the all-zero one, which answers zeros.
//!
//! **Where a block's 32 values are.** A row (the single-token layout) holds a token's columns in
//! order, so block `b` of a row is 64 contiguous bytes at `64b`. The tile (sixteen tokens a tile,
//! `kernels::gemm::reference_half_activation_tile`) holds column `c` of token `t` in the 512-byte
//! tile `((t / 16 · S + c / 256) · 8 + (c mod 256) / 32) · 2 + (c mod 32) / 16`, at lane
//! `16 · ((c mod 16) / 8) + t mod 16`: so a block is the four 16-byte chunks `A`, `A + 256`,
//! `A + 512`, `A + 768` with `A = tile · 512 + 16 · (t mod 16)`. The values inside a chunk are in
//! the lane order, which a block's quantization does not see: it is the same on every value.

use crate::asm::Source;

/// Threads of a workgroup: one block each.
pub const THREADS: usize = 256;

/// The program; its arguments are the activations (8), the blocks of the pass (4), the blocks a
/// token holds (4), whether the layout is the tile (4) and the 256-column steps a token holds (4).
pub fn write() -> String {
    let mut out = Source::new(
        "mx_quantize_half_gfx1201_v1.s",
        "Project-owned gfx1201 dynamic MXFP4 quantize-dequantize of half-precision activations in place, one thread a 32-element block: Quark's even E8M0 scale and round-half-to-even E2M1 elements saturated at six, each result exact in half precision.",
    );
    out.comment(
        "s[4:5] activations, s6 blocks, s7 blocks a token, s8 tile layout, s9 steps a token",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[8:9], s[0:1], 0x10");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 s10, ttmp9");
    out.line(&format!("s_mul_i32 s10, s10, {THREADS}"));
    out.line("v_add_u32 v1, s10, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s6, v1");
    out.line("s_and_saveexec_b32 s11, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.comment("the four 16-byte chunks of this block: v2, v3, v4, v5");
    out.line("s_cmp_eq_u32 s8, 0");
    out.line("s_cbranch_scc0 .Ltile");
    out.line("v_lshlrev_b32 v2, 6, v1");
    out.line("v_add_u32 v3, 16, v2");
    out.line("v_add_u32 v4, 32, v2");
    out.line("v_add_u32 v5, 48, v2");
    out.line("s_branch .Laddressed");
    out.label(".Ltile");
    out.comment("token t = v6 and block b = v7 of the pass's block v1");
    out.divide("v1", "s7", 6, 7, 8);
    out.comment("tile = ((t / 16 * S + b / 8) * 8 + b mod 8) * 2");
    out.line("v_lshrrev_b32 v9, 4, v6");
    out.line("v_mul_lo_u32 v9, s9, v9");
    out.line("v_lshrrev_b32 v10, 3, v7");
    out.line("v_add_u32 v9, v9, v10");
    out.line("v_lshlrev_b32 v9, 3, v9");
    out.line("v_and_b32 v10, 7, v7");
    out.line("v_add_u32 v9, v9, v10");
    out.line("v_lshlrev_b32 v9, 10, v9");
    out.comment("A = tile * 512 (the factor two folded into the shift) + 16 (t mod 16)");
    out.line("v_and_b32 v10, 15, v6");
    out.line("v_lshlrev_b32 v10, 4, v10");
    out.line("v_add_u32 v2, v9, v10");
    out.line("v_add_u32 v3, 0x100, v2");
    out.line("v_add_u32 v4, 0x200, v2");
    out.line("v_add_u32 v5, 0x300, v2");
    out.label(".Laddressed");
    // the 16 packed half pairs: v[12:27]
    for (chunk, address) in [2, 3, 4, 5].into_iter().enumerate() {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{address}, s[4:5]",
            12 + 4 * chunk,
            15 + 4 * chunk
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.comment(
        "the 32 values in single precision: v[28:59], value 2k low and 2k + 1 high of v(12 + k)",
    );
    for pair in 0..16 {
        let (low, high) = (28 + 2 * pair, 29 + 2 * pair);
        out.line(&format!("v_cvt_f32_f16 v{low}, v{}", 12 + pair));
        out.line(&format!("v_lshrrev_b32 v{high}, 16, v{}", 12 + pair));
        out.line(&format!("v_cvt_f32_f16 v{high}, v{high}"));
    }
    out.comment("amax, rounded to one mantissa bit, ties away from zero; its exponent E");
    out.line("v_mov_b32 v60, 0");
    for value in 0..32 {
        out.line(&format!("v_maximum_f32 v60, |v{}|, v60", 28 + value));
    }
    out.line("v_add_u32 v60, 0x200000, v60");
    out.line("v_bfe_u32 v60, v60, 23, 8");
    out.comment("s = max(E - 129, -127): v61 = 2^s and v62 = 2^-s, both as single-precision bits");
    out.line("v_subrev_nc_u32 v60, 129, v60");
    out.line("v_max_i32 v60, 0xffffff81, v60");
    out.line("v_add_u32 v61, 127, v60");
    out.line("v_lshlrev_b32 v61, 23, v61");
    out.line("v_sub_nc_u32 v62, 127, v60");
    out.line("v_lshlrev_b32 v62, 23, v62");
    out.line("s_mov_b32 s12, 0x80000000");
    for value in 0..32 {
        let x = 28 + value;
        out.comment(&format!(
            "value {value}: |y| v63, the three roundings v64 v65 v66"
        ));
        out.line(&format!("v_mul_f32 v63, v62, |v{x}|"));
        out.line("v_add_f32 v64, v63, v63");
        out.line("v_rndne_f32 v64, v64");
        out.line("v_mul_f32 v64, 0.5, v64");
        out.line("v_rndne_f32 v65, v63");
        out.line("v_mul_f32 v66, 0.5, v63");
        out.line("v_rndne_f32 v66, v66");
        out.line("v_add_f32 v66, v66, v66");
        out.line("v_minimum_f32 v66, 0x40c00000, v66");
        out.line("v_cmp_gt_f32 vcc_lo, 4.0, v63");
        out.line("v_cndmask_b32 v66, v66, v65, vcc_lo");
        out.line("v_cmp_gt_f32 vcc_lo, 2.0, v63");
        out.line("v_cndmask_b32 v66, v66, v64, vcc_lo");
        out.comment("times 2^s; the sign of x unless the code is zero");
        out.line("v_mul_f32 v66, v61, v66");
        out.line(&format!("v_and_b32 v67, s12, v{x}"));
        out.line("v_cmp_neq_f32 vcc_lo, 0, v66");
        out.line("v_cndmask_b32 v67, 0, v67, vcc_lo");
        out.line(&format!("v_or_b32 v{x}, v66, v67"));
    }
    out.comment("narrowed to half precision, exact, and packed back in place");
    for pair in 0..16 {
        out.line(&format!(
            "v_cvt_pk_rtz_f16_f32 v{}, v{}, v{}",
            12 + pair,
            28 + 2 * pair,
            29 + 2 * pair
        ));
    }
    for (chunk, address) in [2, 3, 4, 5].into_iter().enumerate() {
        out.line(&format!(
            "global_store_dwordx4 v{address}, v[{}:{}], s[4:5]",
            12 + 4 * chunk,
            15 + 4 * chunk
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// **The per-token E4M3 quantize-dequantize of half-precision activations in place** (TF-P02-104,
/// the `decode-activation` FP8 option of ADR-0050, step 1 of the W4A8 decode work: the numerics of a
/// W4A8 decode product emulated on the exact half-precision products). One workgroup a token of the
/// pass, over the same arguments, layouts and blocks as [`write`]:
///
/// 1. `amax = max |x|` over the token's whole row as this card holds it (every block, both layouts),
///    reduced through the group segment in a fixed tree (a maximum, so its order cannot move a bit);
/// 2. the prompt mode's scale (`mxfp4_w4a8::write_quantize`, the same three instructions):
///    `s = max(amax, 1e-30) · (1/448)` in single precision and `r = rcp(s)`;
/// 3. each value `x · r`, clamped to ±448, rounded to E4M3 (`v_cvt_pk_fp8_f32`, nearest even), widened
///    back exactly (`v_cvt_pk_f32_fp8`), times `s`, narrowed to half precision (nearest even).
///
/// **A NaN propagates** (owner decision of 2026-11-08: a NaN reaches the head and ends as the no-token
/// pick): the maximum and the clamp are `v_maximum_f32`/`v_minimum_f32` (IEEE 754-2019, a NaN operand
/// answers NaN), never the `_num_` forms that drop it, so one NaN element makes the token's scale NaN and
/// every half of its row NaN. Finite rows answer the bits the `_num_` forms would.
///
/// So a product that reads the half row computes `Σ w · half(q · s)`: the W4A8 product's
/// `s · Σ w · q` up to the half-precision rounding of each dequantized value (relative `2^-11`,
/// against E4M3's `2^-4`). A token's halves depend on its own row alone: the same in the row
/// layout and in any tile of any pass, whatever the other tokens.
pub fn write_fp8() -> String {
    let mut out = Source::new(
        "fp8_quantize_half_gfx1201_v1.s",
        "Project-owned gfx1201 per-token E4M3 quantize-dequantize of half-precision activations in place, one workgroup a token: the token's largest magnitude over its whole row, the scale max|x|/448 of the FP8 prompt mode, each value rounded to E4M3 under it and written back as the half of its dequantized value.",
    );
    out.comment(
        "s[4:5] activations, s6 blocks, s7 blocks a token, s8 tile layout, s9 steps a token",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[8:9], s[0:1], 0x10");
    out.comment("s[20:21] the E4M3 tile (zero: the halves in place), s[22:23] the token scales");
    out.line(&format!(
        "s_load_dwordx4 s[20:23], s[0:1], {FP8_CODES_ARGUMENT:#x}"
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment(
        "the token t: s10 = t * blocks a token (row), s11 = t / 16 * S, s12 = 16 (t mod 16)",
    );
    out.line("s_mov_b32 s13, ttmp9");
    out.line("s_mul_i32 s10, s13, s7");
    out.line("s_lshr_b32 s11, s13, 4");
    out.line("s_mul_i32 s11, s11, s9");
    out.line("s_and_b32 s12, s13, 15");
    out.line("s_lshl_b32 s12, s12, 4");
    out.line("s_mov_b32 s14, exec_lo");
    // pass 0 finds the maximum, pass 1 rounds and writes
    for pass in 0..2 {
        if pass == 1 {
            out.line("s_cmp_eq_u64 s[20:21], 0");
            out.line("s_cbranch_scc0 .Lcodes");
        }
        out.comment(if pass == 0 {
            "pass one: the largest magnitude of this thread's blocks, v60"
        } else {
            "pass two: each value rounded to E4M3 under the token's scale and written back"
        });
        if pass == 0 {
            out.line("v_mov_b32 v60, 0");
        }
        out.line("v_mov_b32 v1, v0");
        out.label(&format!(".Lblock{pass}"));
        out.line("v_cmp_gt_u32 vcc_lo, s7, v1");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
        out.line(&format!("s_cbranch_execz .Lblocks_done{pass}"));
        out.comment("the four 16-byte chunks of block v1: v2, v3, v4, v5");
        out.line("s_cmp_eq_u32 s8, 0");
        out.line(&format!("s_cbranch_scc0 .Ltile{pass}"));
        out.line("v_add_u32 v2, s10, v1");
        out.line("v_lshlrev_b32 v2, 6, v2");
        out.line("v_add_u32 v3, 16, v2");
        out.line("v_add_u32 v4, 32, v2");
        out.line("v_add_u32 v5, 48, v2");
        out.line(&format!("s_branch .Laddressed{pass}"));
        out.label(&format!(".Ltile{pass}"));
        out.comment(
            "tile = ((t / 16 * S + b / 8) * 8 + b mod 8) * 2, A = tile * 512 + 16 (t mod 16)",
        );
        out.line("v_lshrrev_b32 v9, 3, v1");
        out.line("v_add_u32 v9, s11, v9");
        out.line("v_lshlrev_b32 v9, 3, v9");
        out.line("v_and_b32 v10, 7, v1");
        out.line("v_add_u32 v9, v9, v10");
        out.line("v_lshlrev_b32 v9, 10, v9");
        out.line("v_add_u32 v2, s12, v9");
        out.line("v_add_u32 v3, 0x100, v2");
        out.line("v_add_u32 v4, 0x200, v2");
        out.line("v_add_u32 v5, 0x300, v2");
        out.label(&format!(".Laddressed{pass}"));
        for (chunk, address) in [2, 3, 4, 5].into_iter().enumerate() {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{address}, s[4:5]",
                12 + 4 * chunk,
                15 + 4 * chunk
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for pair in 0..16 {
            let (low, high) = (28 + 2 * pair, 29 + 2 * pair);
            out.line(&format!("v_cvt_f32_f16 v{low}, v{}", 12 + pair));
            out.line(&format!("v_lshrrev_b32 v{high}, 16, v{}", 12 + pair));
            out.line(&format!("v_cvt_f32_f16 v{high}, v{high}"));
        }
        if pass == 0 {
            for value in 0..32 {
                out.line(&format!("v_maximum_f32 v60, |v{}|, v60", 28 + value));
            }
        } else {
            out.comment("four values at a time: E4M3 codes in v66, widened back into v[64:65]");
            for quad in 0..8 {
                let first = 28 + 4 * quad;
                for value in first..first + 4 {
                    out.line(&format!("v_mul_f32 v{value}, v62, v{value}"));
                    out.line(&format!("v_maximum_f32 v{value}, s16, v{value}"));
                    out.line(&format!("v_minimum_f32 v{value}, s15, v{value}"));
                }
                out.line(&format!("v_cvt_pk_fp8_f32 v66, v{first}, v{}", first + 1));
                out.line(&format!(
                    "v_cvt_pk_fp8_f32 v66, v{}, v{} op_sel:[0,0,1]",
                    first + 2,
                    first + 3
                ));
                out.line("v_cvt_pk_f32_fp8 v[64:65], v66 op_sel:[0,0]");
                out.line(&format!("v_mul_f32 v{first}, v61, v64"));
                out.line(&format!("v_mul_f32 v{}, v61, v65", first + 1));
                out.line("v_cvt_pk_f32_fp8 v[64:65], v66 op_sel:[1,0]");
                out.line(&format!("v_mul_f32 v{}, v61, v64", first + 2));
                out.line(&format!("v_mul_f32 v{}, v61, v65", first + 3));
            }
            out.comment("narrowed to half precision, nearest even, and packed back in place");
            for value in 28..60 {
                out.line(&format!("v_cvt_f16_f32 v{value}, v{value}"));
            }
            for pair in 0..16 {
                out.line(&format!(
                    "v_pack_b32_f16 v{}, v{}, v{}",
                    12 + pair,
                    28 + 2 * pair,
                    29 + 2 * pair
                ));
            }
            for (chunk, address) in [2, 3, 4, 5].into_iter().enumerate() {
                out.line(&format!(
                    "global_store_dwordx4 v{address}, v[{}:{}], s[4:5]",
                    12 + 4 * chunk,
                    15 + 4 * chunk
                ));
            }
        }
        out.line("v_add_u32 v1, 0x100, v1");
        out.line(&format!("s_branch .Lblock{pass}"));
        out.label(&format!(".Lblocks_done{pass}"));
        out.line("s_mov_b32 exec_lo, s14");
        if pass == 0 {
            out.comment(
                "the token's maximum: every thread's through the group segment, a fixed tree",
            );
            out.line("v_lshlrev_b32 v6, 2, v0");
            out.line("ds_store_b32 v6, v60");
            out.line("s_wait_dscnt 0x0");
            out.line("s_barrier_signal -1");
            out.line("s_barrier_wait -1");
            out.line("v_lshrrev_b32 v7, 5, v0");
            out.line("v_readfirstlane_b32 s13, v7");
            out.line("s_cmp_eq_u32 s13, 0");
            out.line("s_cbranch_scc0 .Lreduced");
            out.comment("wave zero: lane l the maximum of threads l, l + 32, ..., l + 224, then of the 32 lanes");
            out.line("v_and_b32 v8, 31, v0");
            out.line("v_lshlrev_b32 v8, 2, v8");
            out.line("v_mov_b32 v61, 0");
            for wave in 0..8 {
                out.line(&format!("ds_load_b32 v63, v8 offset:{}", 128 * wave));
                out.line("s_wait_dscnt 0x0");
                out.line("v_maximum_f32 v61, v63, v61");
            }
            out.line("ds_store_b32 v8, v61 offset:1024");
            out.line("s_wait_dscnt 0x0");
            out.line("v_mov_b32 v8, 0");
            out.line("v_mov_b32 v61, 0");
            for lane in 0..32 {
                out.line(&format!("ds_load_b32 v63, v8 offset:{}", 1024 + 4 * lane));
                out.line("s_wait_dscnt 0x0");
                out.line("v_maximum_f32 v61, v63, v61");
            }
            out.line("ds_store_b32 v8, v61 offset:1152");
            out.line("s_wait_dscnt 0x0");
            out.label(".Lreduced");
            out.line("s_barrier_signal -1");
            out.line("s_barrier_wait -1");
            out.line("v_mov_b32 v8, 0");
            out.line("ds_load_b32 v61, v8 offset:1152");
            out.line("s_wait_dscnt 0x0");
            out.comment(
                "the scale, kept from zero, and its reciprocal: the FP8 prompt mode's rule",
            );
            out.line("v_maximum_f32 v61, 0x0da24260, v61");
            out.line(&format!(
                "v_mul_f32 v61, {:#010x}, v61",
                (1.0f32 / 448.0).to_bits()
            ));
            out.line("v_rcp_f32 v62, v61");
            out.line(&format!("s_mov_b32 s15, {:#010x}", 448.0f32.to_bits()));
            out.line(&format!("s_mov_b32 s16, {:#010x}", (-448.0f32).to_bits()));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    codes_pass(&mut out);
    out.finish()
}

/// **The codes form of [`write_fp8`]'s second pass** (TF-P02-104 S2-2b, the W4A8 decode products'
/// producer): with a nonzero E4M3 tile at [`FP8_CODES_ARGUMENT`], each value `x · r`, clamped to ±448
/// and rounded to E4M3 exactly as the halves form rounds it, is written as its code into the eight-bit
/// tile the narrow W4A8 products read (`mxfp4_w4a8::write_narrow`: 256 bytes a sixteen-token by
/// sixteen-value tile, a lane's eight codes in contraction order), at the tile place of the token
/// whatever layout its halves came in, and the token's scale `s` into the scales at
/// [`FP8_SCALES_ARGUMENT`]; the halves are left as they are. A token of a row (the single step's
/// layout) is token `t` of its tile, so one step's row is the first token of tile zero. A half tile's
/// chunk at byte `A` is the codes' eight bytes at `A / 2`. A NaN element makes the scale and every code
/// of its token NaN (the same `v_maximum_f32`/`v_minimum_f32`; `v_cvt_pk_fp8_f32` answers the E4M3 NaN
/// code), so every product of the token answers NaN.
fn codes_pass(out: &mut Source) {
    out.label(".Lcodes");
    out.comment("the token's scale, by thread zero");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("s_lshl_b32 s18, ttmp9, 2");
    out.line("v_mov_b32 v6, s18");
    out.line("global_store_dword v6, v61, s[22:23]");
    out.line("s_mov_b32 exec_lo, s17");
    out.line("v_mov_b32 v1, v0");
    out.label(".Lcblock");
    out.line("v_cmp_gt_u32 vcc_lo, s7, v1");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Lcblocks_done");
    out.comment("the block's place in the tile layout, A, and its codes' at A / 2: v6");
    out.line("v_lshrrev_b32 v9, 3, v1");
    out.line("v_add_u32 v9, s11, v9");
    out.line("v_lshlrev_b32 v9, 3, v9");
    out.line("v_and_b32 v10, 7, v1");
    out.line("v_add_u32 v9, v9, v10");
    out.line("v_lshlrev_b32 v9, 10, v9");
    out.line("v_add_u32 v9, s12, v9");
    out.line("v_lshrrev_b32 v6, 1, v9");
    out.comment("the four 16-byte chunks of the block's halves: v2, v3, v4, v5");
    out.line("s_cmp_eq_u32 s8, 0");
    out.line("s_cbranch_scc0 .Lctile");
    out.line("v_add_u32 v2, s10, v1");
    out.line("v_lshlrev_b32 v2, 6, v2");
    out.line("v_add_u32 v3, 16, v2");
    out.line("v_add_u32 v4, 32, v2");
    out.line("v_add_u32 v5, 48, v2");
    out.line("s_branch .Lcaddressed");
    out.label(".Lctile");
    out.line("v_mov_b32 v2, v9");
    out.line("v_add_u32 v3, 0x100, v2");
    out.line("v_add_u32 v4, 0x200, v2");
    out.line("v_add_u32 v5, 0x300, v2");
    out.label(".Lcaddressed");
    for (chunk, address) in [2, 3, 4, 5].into_iter().enumerate() {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{address}, s[4:5]",
            12 + 4 * chunk,
            15 + 4 * chunk
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for pair in 0..16 {
        let (low, high) = (28 + 2 * pair, 29 + 2 * pair);
        out.line(&format!("v_cvt_f32_f16 v{low}, v{}", 12 + pair));
        out.line(&format!("v_lshrrev_b32 v{high}, 16, v{}", 12 + pair));
        out.line(&format!("v_cvt_f32_f16 v{high}, v{high}"));
    }
    for value in 28..60 {
        out.line(&format!("v_mul_f32 v{value}, v62, v{value}"));
        out.line(&format!("v_maximum_f32 v{value}, s16, v{value}"));
        out.line(&format!("v_minimum_f32 v{value}, s15, v{value}"));
    }
    out.comment("the codes in contraction order: a chunk's eight halves stand 0 2 1 3 4 6 5 7 in");
    out.comment(
        "both layouts (gemm's HALF_LANE_ORDER), so element k of chunk c is v(28 + 8c + order[k])",
    );
    const ORDER: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];
    for chunk in 0..4 {
        let at = |element: usize| 28 + 8 * chunk + ORDER[element];
        for half in 0..2 {
            let register = 64 + 2 * chunk + half;
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{register}, v{}, v{}",
                at(4 * half),
                at(4 * half + 1)
            ));
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{register}, v{}, v{} op_sel:[0,0,1]",
                at(4 * half + 2),
                at(4 * half + 3)
            ));
        }
    }
    for chunk in 0..4 {
        out.line(&format!(
            "global_store_dwordx2 v6, v[{}:{}], s[20:21] offset:{}",
            64 + 2 * chunk,
            65 + 2 * chunk,
            128 * chunk
        ));
    }
    out.line("v_add_u32 v1, 0x100, v1");
    out.line("s_branch .Lcblock");
    out.label(".Lcblocks_done");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
}

/// Where [`write_fp8`] reads the E4M3 tile it writes the codes into, zero for the halves in place
/// (TF-P02-104 S2-2b), and the token scales beside it.
pub const FP8_CODES_ARGUMENT: usize = 0x18;
pub const FP8_SCALES_ARGUMENT: usize = 0x20;
// one sixteen-byte load reads both
const _: () = assert!(FP8_SCALES_ARGUMENT == FP8_CODES_ARGUMENT + 8);

/// The group segment [`write_fp8`] reads and writes: a word a thread, a word a lane of wave zero
/// at 1,024, and the token's maximum at 1,152.
pub const FP8_GROUP_SEGMENT_BYTES: usize = 1_280;

/// **The half-precision conversion of a prompt's tile with this quantization folded in**
/// (TF-P02-095 S16): `PrefillHalf`'s arguments and grid, one group of sixteen tokens over one slice
/// of the contraction a workgroup, but each wave converts whole 32-element blocks: lane `l` holds
/// sixteen columns of token `l mod 16`, the half `l / 16` of its block, and meets the other half
/// through `v_permlanex16_b32` for the block's largest magnitude. Each value is narrowed by the
/// conversion's own instruction, widened back exactly, and rounded by [`write`]'s formula, so every
/// half written is the one the two programs leave in turn.
pub fn write_prefill_half_mx() -> String {
    tile_mx(TileSource::Rows)
}

/// **The gated activation with this quantization folded in** (TF-P02-095 S16): `SiluHalf`'s
/// arguments and grid, the same per-element instructions in the same order, then the block
/// quantization as [`write_prefill_half_mx`] does it.
pub fn write_silu_half_mx() -> String {
    tile_mx(TileSource::GatedActivation)
}

/// **A block's activation, narrowing and quantization, from the values in registers**: lane `l`'s
/// sixteen values of its half of a 32-element block in `v10..v25` (and, `gated`, the up rows' in
/// `v36..v51`, with `s10` minus log2 e and `s11` one), `s21` the sign mask and `s[40:41]` the
/// identity lane pattern; packed into `v28..v35` in the order the products read. Shared by the
/// folded conversions and the sixteen-token gated product (TF-P02-095 S18), so every half they
/// write is made by the same instructions.
pub(super) fn block_tail(out: &mut Source, gated: bool) {
    if gated {
        out.comment("SiluHalf's activation, value by value in its own order: the gate's logistic");
        out.comment("as exp, add one, reciprocal, then gate times up times it");
        for value in 0..16 {
            let (x, up) = (10 + value, 36 + value);
            out.line(&format!("v_mul_f32 v26, v{x}, s10"));
            out.line("v_exp_f32 v26, v26");
            out.line("v_add_f32 v26, s11, v26");
            out.line("v_rcp_f32 v26, v26");
            out.line(&format!("v_mul_f32 v{x}, v{x}, v{up}"));
            out.line(&format!("v_mul_f32 v{x}, v{x}, v26"));
        }
    }
    out.comment("the conversion's narrowing, and the half widened back, exactly");
    for value in 0..16 {
        out.line(&format!("v_cvt_f16_f32 v26, v{}", 10 + value));
        out.line(&format!("v_cvt_f32_f16 v{}, v26", 10 + value));
    }
    out.comment("amax over the block: this lane's sixteen, then the other half's lane");
    out.line("v_mov_b32 v60, 0");
    for value in 0..16 {
        out.line(&format!("v_maximum_f32 v60, |v{}|, v60", 10 + value));
    }
    out.line("v_permlanex16_b32 v27, v60, s40, s41");
    out.line("v_maximum_f32 v60, v60, v27");
    out.line("v_add_u32 v60, 0x200000, v60");
    out.line("v_bfe_u32 v60, v60, 23, 8");
    out.line("v_subrev_nc_u32 v60, 129, v60");
    out.line("v_max_i32 v60, 0xffffff81, v60");
    out.line("v_add_u32 v61, 127, v60");
    out.line("v_lshlrev_b32 v61, 23, v61");
    out.line("v_sub_nc_u32 v62, 127, v60");
    out.line("v_lshlrev_b32 v62, 23, v62");
    for value in 0..16 {
        let x = 10 + value;
        out.line(&format!("v_mul_f32 v63, v62, |v{x}|"));
        out.line("v_add_f32 v64, v63, v63");
        out.line("v_rndne_f32 v64, v64");
        out.line("v_mul_f32 v64, 0.5, v64");
        out.line("v_rndne_f32 v65, v63");
        out.line("v_mul_f32 v66, 0.5, v63");
        out.line("v_rndne_f32 v66, v66");
        out.line("v_add_f32 v66, v66, v66");
        out.line("v_minimum_f32 v66, 0x40c00000, v66");
        out.line("v_cmp_gt_f32 vcc_lo, 4.0, v63");
        out.line("v_cndmask_b32 v66, v66, v65, vcc_lo");
        out.line("v_cmp_gt_f32 vcc_lo, 2.0, v63");
        out.line("v_cndmask_b32 v66, v66, v64, vcc_lo");
        out.line("v_mul_f32 v66, v61, v66");
        out.line(&format!("v_and_b32 v67, s21, v{x}"));
        out.line("v_cmp_neq_f32 vcc_lo, 0, v66");
        out.line("v_cndmask_b32 v67, 0, v67, vcc_lo");
        out.line(&format!("v_or_b32 v{x}, v66, v67"));
    }
    out.comment("narrowed and packed in the lane order the products read: 0 2, 1 3, 4 6, 5 7");
    for chunk in 0..2 {
        let base = 10 + 8 * chunk;
        for (index, (low, high)) in [(0, 2), (1, 3), (4, 6), (5, 7)].into_iter().enumerate() {
            out.line(&format!(
                "v_cvt_pk_rtz_f16_f32 v{}, v{}, v{}",
                28 + 4 * chunk + index,
                base + low,
                base + high
            ));
        }
    }
}

/// What a folded conversion narrows: rows of single-precision values, or the gate and the up
/// projection through `SiluHalf`'s activation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TileSource {
    Rows,
    GatedActivation,
}

fn tile_mx(source: TileSource) -> String {
    let gated = source == TileSource::GatedActivation;
    let mut out = if gated {
        Source::new(
            "silu_half_mx_gfx1201_v1.s",
            "Project-owned gfx1201 gated activation into the lane-major half-precision tile with the dynamic MXFP4 activation quantize-dequantize folded in: SiluHalf's per-element instructions, one wave a 32-element block of sixteen tokens, Quark's even E8M0 scale and round-half-to-even E2M1 elements, each result exact in half precision.",
        )
    } else {
        Source::new(
            "prefill_half_mx_gfx1201_v1.s",
            "Project-owned gfx1201 conversion of an activation matrix into the lane-major half-precision tile with the dynamic MXFP4 activation quantize-dequantize folded in: one wave a 32-element block of sixteen tokens, the conversion's own narrowing, Quark's even E8M0 scale and round-half-to-even E2M1 elements, each result exact in half precision.",
        )
    };
    // the scalars the two argument blocks put in different places: columns, steps a slice, group
    // bytes and the slice shift
    let (columns, steps, group_bytes, shift) = if gated {
        out.comment("s[4:5] tile, s[6:7] gate, s[8:9] up, s10 -log2(e), s11 one, s12 columns,");
        out.comment("s13 steps a slice, s14 group bytes, s17 slice shift");
        out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
        out.line("s_load_dword s12, s[0:1], 0x20");
        out.line("s_load_dword s13, s[0:1], 0x24");
        out.line("s_load_dword s14, s[0:1], 0x28");
        out.line("s_load_dword s17, s[0:1], 0x30");
        ("s12", "s13", "s14", "s17")
    } else {
        out.comment("s[4:5] tile, s[6:7] rows, s8 columns, s9 steps a slice, s10 group bytes,");
        out.comment("s12 slice shift");
        out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
        out.line("s_load_dword s8, s[0:1], 0x10");
        out.line("s_load_dword s9, s[0:1], 0x14");
        out.line("s_load_dword s10, s[0:1], 0x18");
        out.line("s_load_dword s12, s[0:1], 0x1c");
        ("s8", "s9", "s10", "s12")
    };
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("s23 the token group, s24 the slice, s25 the slice's first column");
    out.line(&format!("s_lshl_b32 s26, 1, {shift}"));
    out.line("s_sub_u32 s26, s26, 1");
    out.line("s_and_b32 s24, ttmp9, s26");
    out.line(&format!("s_lshr_b32 s23, ttmp9, {shift}"));
    out.line(&format!("s_mul_i32 s25, s24, {steps}"));
    out.line("s_lshl_b32 s25, s25, 7");
    out.comment(
        "s27 the wave, s28 the blocks of the slice; v3 the token, v4 the half of the block",
    );
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_readfirstlane_b32 s27, v2");
    out.line(&format!("s_lshl_b32 s28, {steps}, 2"));
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.comment("the token's row in floats, v5, and its lane's slot in the tile, v6");
    out.line("s_lshl_b32 s29, s23, 4");
    out.line("v_add_u32 v5, s29, v3");
    out.line(&format!("v_mul_lo_u32 v5, {columns}, v5"));
    out.line("v_lshlrev_b32 v6, 4, v3");
    out.line(&format!("s_mul_i32 s29, s23, {group_bytes}"));
    out.line("v_add_u32 v6, s29, v6");
    out.line("s_mov_b32 s21, 0x80000000");
    out.line("s_mov_b32 s40, 0x76543210");
    out.line("s_mov_b32 s41, 0xfedcba98");
    out.line("s_mov_b32 s30, s27");
    out.label(".Lblock");
    out.line("s_cmp_lt_u32 s30, s28");
    out.line("s_cbranch_scc0 .Ldone");
    out.comment("the block's first column, s22, and this lane's sixteen: v8 in bytes of the rows");
    out.line("s_lshl_b32 s22, s30, 5");
    out.line("s_add_u32 s22, s22, s25");
    out.line("v_lshlrev_b32 v7, 4, v4");
    out.line("v_add_u32 v7, s22, v7");
    out.line("v_add_u32 v8, v5, v7");
    out.line("v_lshlrev_b32 v8, 2, v8");
    out.comment("and its tile: (column / 16) * 512 past the group, the lane's slot within it");
    out.line("v_lshrrev_b32 v9, 4, v7");
    out.line("v_lshlrev_b32 v9, 9, v9");
    out.line("v_add_u32 v9, v6, v9");
    for quad in 0..4 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v8, s[6:7] offset:{}",
            10 + 4 * quad,
            13 + 4 * quad,
            16 * quad
        ));
    }
    if gated {
        for quad in 0..4 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v8, s[8:9] offset:{}",
                36 + 4 * quad,
                39 + 4 * quad,
                16 * quad
            ));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    block_tail(&mut out, gated);
    out.line("global_store_dwordx4 v9, v[28:31], s[4:5]");
    out.line("global_store_dwordx4 v9, v[32:35], s[4:5] offset:256");
    out.line("s_add_u32 s30, s30, 8");
    out.line("s_branch .Lblock");
    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod nan_rule_tests {
    //! **The NaN rule, proved on the CPU** (owner decision of 2026-11-08, ADR-0063 amendment): the
    //! programs as they now stand, against the same programs with each NaN-carrying instruction put
    //! back to the `_num_` form it replaced (the previous programs, text for text), run whole by the
    //! wave interpreter over every half-precision value. A block that holds no NaN answers the same
    //! bits in both; a NaN element answers NaN in the new program and a finite value in the old.
    use super::super::lane::f16_to_f32;
    use super::super::wave::{Grid, number_extreme, number_median, propagating_extreme};
    use crate::asm::Source;

    /// The previous program: every NaN-carrying instruction put back to the form it replaced.
    fn previous(text: &str) -> String {
        text.replace("v_maximum_f32", "v_max_num_f32")
            .replace("v_minimum_f32", "v_min_num_f32")
    }

    fn is_nan_half(bits: u16) -> bool {
        bits & 0x7c00 == 0x7c00 && bits & 0x3ff != 0
    }

    /// **The blocks every program is run over**: every half-precision value that is not a NaN as an
    /// element under a maximum next to it (all of them, in order of magnitude, 32 a block, signs
    /// alternating); every binade's clamp edge (its 32 largest values, and its 31 largest under its
    /// next binade's least); each value under five fixed maxima (the least subnormal, the least
    /// normal, one, six and the largest half); the zeros, the subnormals and the infinities alone
    /// and mixed. Then the NaN blocks: each NaN pattern at each of the 32 positions among ordinary
    /// values, beside an infinity, and a block of NaNs alone.
    fn blocks() -> (Vec<[u16; 32]>, Vec<[u16; 32]>) {
        let signed = |bits: u16, index: usize| if index % 3 == 1 { bits | 0x8000 } else { bits };
        let mut plain: Vec<[u16; 32]> = Vec::new();
        let ordered: Vec<u16> = (0..=0x7c00_u16).collect();
        for chunk in ordered.chunks(32) {
            let mut block = [0_u16; 32];
            for (index, bits) in chunk.iter().enumerate() {
                block[index] = signed(*bits, index);
            }
            plain.push(block);
        }
        for exponent in 0..31_u16 {
            let top: Vec<u16> = (0..32).map(|k| (exponent << 10) | (0x3ff - k)).collect();
            plain.push(std::array::from_fn(|index| signed(top[index], index)));
            plain.push(std::array::from_fn(|index| match index {
                0 => (exponent + 1) << 10,
                _ => signed((exponent << 10) | (0x3ff - index as u16 + 1), index),
            }));
        }
        for maximum in [0x0001_u16, 0x0400, 0x3c00, 0x4600, 0x7bff] {
            let below: Vec<u16> = (0..=maximum).collect();
            for chunk in below.chunks(31) {
                let mut block = [0_u16; 32];
                block[0] = maximum | 0x8000;
                for (index, bits) in chunk.iter().enumerate() {
                    block[index + 1] = signed(*bits, index);
                }
                plain.push(block);
            }
        }
        plain.push([0; 32]);
        plain.push([0x8000; 32]);
        plain.push(std::array::from_fn(
            |index| if index % 2 == 0 { 0 } else { 0x8000 },
        ));
        plain.push(std::array::from_fn(|index| signed(index as u16 + 1, index)));
        plain.push([0x7c00; 32]);
        plain.push(std::array::from_fn(|index| match index {
            0 => 0x7c00,
            1 => 0xfc00,
            other => signed(0x3c00 + other as u16, other),
        }));
        let mut poisoned: Vec<[u16; 32]> = Vec::new();
        for nan in [0x7c01_u16, 0x7e00, 0x7fff, 0xfc01, 0xfe00, 0xffff] {
            for position in 0..32 {
                let mut block: [u16; 32] =
                    std::array::from_fn(|index| signed(0x3800 + 37 * index as u16, index));
                block[position] = nan;
                poisoned.push(block);
            }
            let mut beside_infinity = [0x4000_u16; 32];
            beside_infinity[3] = 0x7c00;
            beside_infinity[9] = nan;
            poisoned.push(beside_infinity);
            poisoned.push([nan; 32]);
        }
        (plain, poisoned)
    }

    /// Runs `mx_quantize_half` (the row layout) over `blocks` and answers each block's halves.
    fn quantize_rows(program: &str, blocks: &[[u16; 32]]) -> Vec<[u16; 32]> {
        const DATA: usize = 4096;
        let mut memory = vec![0_u8; DATA + blocks.len() * 64];
        memory[0..8].copy_from_slice(&(DATA as u64).to_le_bytes());
        memory[8..12].copy_from_slice(&(blocks.len() as u32).to_le_bytes());
        memory[12..16].copy_from_slice(&(blocks.len() as u32).to_le_bytes());
        for (index, block) in blocks.iter().enumerate() {
            for (at, bits) in block.iter().enumerate() {
                let offset = DATA + index * 64 + 2 * at;
                memory[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let mut grid = Grid::new(memory);
        grid.dispatch(
            program,
            super::THREADS,
            blocks.len().div_ceil(super::THREADS) as u32,
            0,
        );
        (0..blocks.len())
            .map(|index| {
                std::array::from_fn(|at| {
                    let offset = DATA + index * 64 + 2 * at;
                    u16::from_le_bytes([grid.memory[offset], grid.memory[offset + 1]])
                })
            })
            .collect()
    }

    /// **`mx_quantize_half`: every block without a NaN answers the previous program's bits, and a
    /// NaN element answers NaN** where the previous program answered a finite code; the block's
    /// other elements stay numbers.
    ///
    /// **Mutation caught:** a `_num_` form left in the block maximum or the clamp (a NaN element
    /// answers `±6 · 2^s`), or a NaN-carrying form that moves a finite block's bits.
    #[test]
    fn mx_quantize_half_carries_a_nan_and_keeps_every_other_bit() {
        let program = super::write();
        assert!(
            !program.contains("_num_f32"),
            "no NaN-dropping form is left"
        );
        let before = previous(&program);
        let (plain, poisoned) = blocks();
        assert_eq!(
            quantize_rows(&program, &plain),
            quantize_rows(&before, &plain)
        );
        let now = quantize_rows(&program, &poisoned);
        let then = quantize_rows(&before, &poisoned);
        for ((input, now), then) in poisoned.iter().zip(&now).zip(&then) {
            for at in 0..32 {
                assert!(
                    !is_nan_half(then[at]),
                    "the previous program answered no NaN"
                );
                assert_eq!(
                    is_nan_half(now[at]),
                    is_nan_half(input[at]),
                    "element {at} of {input:04x?}: {now:04x?}"
                );
            }
        }
        println!(
            "mx_quantize_half nan rule: {} plain blocks equal, {} NaN blocks carry it",
            plain.len(),
            poisoned.len()
        );
    }

    /// The shared tail of the folded conversions and the gated products (`block_tail`), run on its
    /// own: a block's sixteen values a lane in `v10..v25` from single-precision rows, its 32 halves
    /// in `v28..v35`, stored a lane at a time.
    fn tail_program() -> String {
        let mut out = Source::new("block_tail_harness.s", "the block tail, run on its own");
        out.line("s_load_dwordx2 s[4:5], s[0:1], 0x0");
        out.line("s_load_dwordx2 s[6:7], s[0:1], 0x8");
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("s_mov_b32 s21, 0x80000000");
        out.line("s_mov_b32 s40, 0x76543210");
        out.line("s_mov_b32 s41, 0xfedcba98");
        out.line("s_mul_i32 s8, ttmp9, 2048");
        out.line("s_mul_i32 s9, ttmp9, 1024");
        out.line("v_lshlrev_b32 v8, 6, v0");
        out.line("v_add_u32 v8, s8, v8");
        out.line("v_lshlrev_b32 v9, 5, v0");
        out.line("v_add_u32 v9, s9, v9");
        for quad in 0..4 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v8, s[4:5] offset:{}",
                10 + 4 * quad,
                13 + 4 * quad,
                16 * quad
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        super::block_tail(&mut out, false);
        out.line("global_store_dwordx4 v9, v[28:31], s[6:7]");
        out.line("global_store_dwordx4 v9, v[32:35], s[6:7] offset:16");
        out.line("s_endpgm");
        out.finish()
    }

    /// Runs the tail over `blocks` of single-precision values; block `b` is lanes `b mod 16` (its
    /// first sixteen) and `b mod 16 + 16` (the rest) of workgroup `b / 16`. Answers each block's
    /// 32 halves, in the tail's packed order.
    fn tail(program: &str, blocks: &[[u32; 32]]) -> Vec<[u16; 32]> {
        const INPUT: usize = 4096;
        let groups = blocks.len().div_ceil(16);
        let output = INPUT + groups * 2048;
        let mut memory = vec![0_u8; output + groups * 1024];
        memory[0..8].copy_from_slice(&(INPUT as u64).to_le_bytes());
        memory[8..16].copy_from_slice(&(output as u64).to_le_bytes());
        for (index, block) in blocks.iter().enumerate() {
            let (group, lane) = (index / 16, index % 16);
            for (half, lane) in [lane, lane + 16].into_iter().enumerate() {
                for at in 0..16 {
                    let offset = INPUT + group * 2048 + lane * 64 + 4 * at;
                    memory[offset..offset + 4]
                        .copy_from_slice(&block[16 * half + at].to_le_bytes());
                }
            }
        }
        let mut grid = Grid::new(memory);
        grid.dispatch(program, 32, groups as u32, 0);
        (0..blocks.len())
            .map(|index| {
                let (group, lane) = (index / 16, index % 16);
                std::array::from_fn(|at| {
                    let lane = if at < 16 { lane } else { lane + 16 };
                    let offset = output + group * 1024 + lane * 32 + 2 * (at % 16);
                    u16::from_le_bytes([grid.memory[offset], grid.memory[offset + 1]])
                })
            })
            .collect()
    }

    /// **The shared tail of the folded conversions and the gated products** (`prefill_half_mx`,
    /// `silu_half_mx`, the streamed gated products): every block without a NaN answers the previous
    /// tail's bits — the half-precision values, and single-precision values the tail narrows first
    /// (between halves, past the largest half, below the least) — and each NaN of single precision
    /// answers a half NaN, as many as the block holds.
    ///
    /// **Mutation caught:** a `_num_` form left in the tail, or one that moves a finite bit.
    #[test]
    fn the_block_tail_carries_a_nan_and_keeps_every_other_bit() {
        let program = tail_program();
        assert!(
            !program.contains("_num_f32"),
            "no NaN-dropping form is left"
        );
        let before = previous(&program);
        let (plain, poisoned) = blocks();
        let widen = |block: &[u16; 32]| -> [u32; 32] {
            std::array::from_fn(|at| f16_to_f32(block[at]).to_bits())
        };
        let mut singles: Vec<[u32; 32]> = plain.iter().map(widen).collect();
        let mut state = 0x9e37_79b9_u32;
        for _ in 0..512 {
            singles.push(std::array::from_fn(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                // exponents around the half range: narrowed, rounded, overflowing, underflowing
                (state & 0x807f_ffff) | ((100 + (state >> 8) % 60) << 23)
            }));
        }
        assert_eq!(tail(&program, &singles), tail(&before, &singles));
        let mut nans: Vec<[u32; 32]> = poisoned.iter().map(widen).collect();
        nans.push(std::array::from_fn(|at| match at {
            5 => 0x7fc0_0000,
            6 => 0xffc0_0000,
            7 => 0x7f80_0001,
            other => (1.5_f32 * other as f32).to_bits(),
        }));
        let now = tail(&program, &nans);
        let then = tail(&before, &nans);
        for ((input, now), then) in nans.iter().zip(&now).zip(&then) {
            let carried = input
                .iter()
                .filter(|word| f32::from_bits(**word).is_nan())
                .count();
            assert_eq!(
                now.iter().filter(|bits| is_nan_half(**bits)).count(),
                carried
            );
            assert_eq!(then.iter().filter(|bits| is_nan_half(**bits)).count(), 0);
        }
    }

    /// **The instruction pairs the E4M3 quantizers changed are the same function on every number**
    /// (the interpreter's models of the ISA's IEEE 754-2019 forms): the block maximum
    /// (`v_maximum_f32` for `v_max_num_f32`), the scale's floor (`v_maximum_f32` with `0x0da24260`),
    /// the code clamp (`v_minimum_f32` with six) and the `±448` clamp (`v_maximum_f32` to `-448` then
    /// `v_minimum_f32` to `448` for `v_med3_num_f32`), over every 4,093rd single-precision value,
    /// every half-precision value widened, and the edges (both zeros, both infinities, the least subnormal, the bounds and their
    /// neighbours); and on a NaN each new form answers NaN where the old answered a number.
    #[test]
    fn the_nan_carrying_forms_equal_the_number_forms_on_every_number() {
        let (low, high) = ((-448.0_f32).to_bits(), 448.0_f32.to_bits());
        let edges = [
            0_u32,
            0x8000_0000,
            0x7f80_0000,
            0xff80_0000,
            1,
            0x8000_0001,
            0x0da2_4260,
            0x0da2_425f,
            0x0da2_4261,
            high,
            low,
            high + 1,
            low + 1,
            high - 1,
            low - 1,
            0x40c0_0000,
            0x40bf_ffff,
            0x40c0_0001,
            0x7f7f_ffff,
            0xff7f_ffff,
        ];
        let mut checked = 0_u64;
        let halves = (0..=u16::MAX).map(|bits| f16_to_f32(bits).to_bits());
        for word in (0..=u32::MAX).step_by(4_093).chain(halves).chain(edges) {
            if f32::from_bits(word).is_nan() {
                continue;
            }
            for other in [
                0_u32,
                0x8000_0000,
                0x0da2_4260,
                0x40c0_0000,
                high,
                low,
                0x7f80_0000,
            ] {
                assert_eq!(
                    propagating_extreme(word, other, true),
                    number_extreme(word, other, true),
                    "{word:#x} {other:#x}"
                );
                assert_eq!(
                    propagating_extreme(other, word, false),
                    number_extreme(other, word, false),
                    "{word:#x} {other:#x}"
                );
            }
            let clamped = propagating_extreme(propagating_extreme(word, low, true), high, false);
            assert_eq!(clamped, number_median(word, low, high), "{word:#x}");
            checked += 1;
        }
        assert!(checked > 1_000_000);
        for nan in [0x7fc0_0000_u32, 0xffc0_0000, 0x7f80_0001, 0x7fff_ffff] {
            let is_nan = |word: u32| f32::from_bits(word).is_nan();
            assert!(is_nan(propagating_extreme(nan & 0x7fff_ffff, 0, true)));
            assert!(!is_nan(number_extreme(nan & 0x7fff_ffff, 0, true)));
            assert!(is_nan(propagating_extreme(0x40c0_0000, nan, false)));
            assert!(!is_nan(number_extreme(0x40c0_0000, nan, false)));
            let clamped = propagating_extreme(propagating_extreme(nan, low, true), high, false);
            assert!(is_nan(clamped));
            assert!(!is_nan(number_median(nan, low, high)));
        }
    }

    /// **No program that quantizes an activation or an exchange keeps a NaN-dropping form**: every
    /// source the forge writes for them is free of `v_max_num_f32`, `v_min_num_f32` and
    /// `v_med3_num_f32`, the FP8 prompt mode's W4A8 programs among them (the ADR-0063 amendment's
    /// point 7); the FP8 cache's writers keep theirs, so a cached code is a number.
    #[test]
    fn no_quantizing_program_keeps_a_nan_dropping_form() {
        for kernel in [
            "mx-quantize-half",
            "prefill-half-mx",
            "silu-half-mx",
            "silu-half-flat-mx",
            "sigmoid-gate-half-mx",
            "delta-rule",
            "delta-rule-f16",
            "rms-row",
            "gemm-mxfp4-t16",
            "gemm-mxfp4-t16-glu",
            "gemm-mxfp4-t64-glu",
            "gemm-mxfp4-t256-glu",
            "mxfp4-w4a8-t256",
            "half-fp8",
            "rms-fp8",
            "mx-activation-fp8",
            "mx-activation-fp8-maximum",
        ] {
            let (text, _) = crate::source(kernel).expect("a kernel the forge writes");
            for form in ["v_max_num_f32", "v_min_num_f32", "v_med3_num_f32"] {
                assert!(!text.contains(form), "{kernel} keeps {form}");
            }
        }
        for kernel in ["head-norm-rotary-fp8", "kv-append-fp8-r512"] {
            let (text, _) = crate::source(kernel).expect("a kernel the forge writes");
            assert!(
                text.contains("v_med3_num_f32") && !text.contains("v_minimum_f32"),
                "{kernel}: a cached code is a number"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    /// **The three-range rounding is Quark's element rounding**, on every single-precision value of
    /// an E2M1 code's neighbourhood: the formula the program computes, here in `f32` exactly as the
    /// card's `v_rndne_f32` does, against `tenta_reference::mxfp4::quark_e2m1_round`.
    #[test]
    fn the_three_ranges_round_as_quark_does() {
        let program = |y: f32| -> f32 {
            let a = y.abs();
            let q1 = (a * 2.0).round_ties_even() * 0.5;
            let q2 = a.round_ties_even();
            let q3 = ((a * 0.5).round_ties_even() * 2.0).min(6.0);
            let q = if a < 2.0 {
                q1
            } else if a < 4.0 {
                q2
            } else {
                q3
            };
            if q != 0.0 { q.copysign(y) } else { 0.0 }
        };
        let mut checked = 0_u64;
        for bits in (0..0x4180_0000_u32).step_by(97) {
            for value in [f32::from_bits(bits), -f32::from_bits(bits)] {
                let reference = tenta_reference::mxfp4::quark_e2m1_round(value);
                assert_eq!(program(value).to_bits(), reference.to_bits(), "{value}");
                checked += 1;
            }
        }
        for tie in [0.25_f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, 6.5, 100.0] {
            for value in [tie, -tie] {
                let reference = tenta_reference::mxfp4::quark_e2m1_round(value);
                assert_eq!(program(value).to_bits(), reference.to_bits(), "{value}");
            }
        }
        assert!(checked > 20_000_000);
    }

    /// **The scale the program forms is Quark's even scale** on every half-precision block
    /// maximum: `2^max(E - 129, -127)` from the rounded exponent.
    #[test]
    fn the_scale_is_quarks_even_scale() {
        for bits in 0..0x7c00_u16 {
            let amax = tenta_quant::fp16_to_f32(bits);
            let rounded = (amax.to_bits() + 0x20_0000) >> 23 & 0xff;
            let s = (rounded as i32 - 129).max(-127);
            let scale = if s == -127 {
                f32::from_bits(1 << 22)
            } else {
                f32::from_bits(((127 + s) as u32) << 23)
            };
            assert_eq!(
                scale,
                tenta_reference::mxfp4::quark_even_scale(amax),
                "{amax}"
            );
        }
    }
}
