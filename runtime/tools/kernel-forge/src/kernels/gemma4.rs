// =============================================================================
// File: gemma4.rs
// Description: Gemma 4's own programs on gfx1201 (ADR-0016 amendment of 2026-12-02, slice 5): the root-mean-square norm, the GELU-tanh gate, the rotary, the gathers, the scaled sum and the key/value write; its products are the dense engine's (`gemm_q4`'s Q4_0 format, `gemm_q6`, `gemm_bf16`'s F16 encoding).
// Example: kernel-forge gemma4-norm backends/amd/asm/gemma4_norm_gfx1201_v1.s
// =============================================================================

//! Every program keeps single-precision denormals and fuses nothing its definition does not.

use super::sampling::divide_f32;
use crate::asm::Source;

/// The pattern of a binary32 NaN the gather answers for a non-finite row (the CPU's `f32::NAN`).
const QUIET_NAN: u32 = 0x7fc0_0000;

/// Threads of the norm's workgroup: one segment a workgroup.
pub const NORM_THREADS: u32 = 256;
/// The widest segment the norm takes: eight values a lane.
pub const NORM_WIDEST: u32 = 2048;
/// Threads of the GELU gate's workgroup: one value a lane.
pub const GELU_THREADS: u32 = 256;

fn barrier(out: &mut Source) {
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
}

/// **The root-mean-square norm of segments** (Gemma 4's four sandwich norms, its query, key and value head norms,
/// the per-layer input norm and the final norm), in the card's own reduction order: lane `l` of the workgroup squares
/// and adds its values `l, l + 256, …` in ascending order, each wave adds its lanes by the xor butterfly of
/// `ds_swizzle`, and every lane adds the eight waves' sums as `((0+1)+(2+3))+((4+5)+(6+7))`; then
/// `r = 1 / sqrt(sum / W + ε)` (the division IEEE's, the root `v_sqrt_f32`'s) and each value `(x · r) · w` (`x · r`
/// where no weight is given). Under the add flag the result is added into the output (`h += norm(x) · w`); where a
/// scale is given the output is then multiplied by it (`layer_output_scale`). Kernel arguments: the output (`0x00`),
/// the input (`0x08`), the weight of `W` values or 0 (`0x10`), the scale's address or 0 (`0x18`), the segments
/// (`0x20`), `W` (`0x24`, a multiple of 256 up to 2,048), ε's bits (`0x28`), the flags (`0x2c`, bit 0 add) and `W`
/// as binary32 (`0x30`).
pub fn norm() -> String {
    let mut out = Source::new(
        "gemma4_norm_gfx1201_v1.s",
        "Project-owned gfx1201 root-mean-square norm of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a segment of W values (a multiple of 256 up to 2048), each lane's squares in ascending order, the wave's by the ds_swizzle xor butterfly, the eight waves' by a fixed tree, r = 1 / sqrt(sum / W + eps) by the IEEE division over v_sqrt_f32, (x * r) * w or x * r, written or added into the output, then multiplied by a scale where one is given; denormals kept.",
    );
    out.comment("s[4:5] out, s[6:7] x, s[8:9] weight, s[10:11] scale, s12 segments, s13 W, s14 eps, s15 flags, s16 W as f32");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dword s16, s[0:1], 0x30");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_cmp_ge_u32 ttmp9, s12");
    out.line("s_cbranch_scc1 .Ln_end");
    out.comment("v1: the lane's first element; v2 its byte offset in the segment's rows");
    out.line("s_mul_i32 s17, ttmp9, s13");
    out.line("v_add_nc_u32 v1, s17, v0");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("s_lshr_b32 s18, s13, 8");
    // v[8:15] the lane's values, v[16:23] its weights; v24 the squares' sum, v25 scratch
    let (values, weights, sum, scratch) = (8, 16, 24, 25);
    out.line(&format!("v_mov_b32 v{sum}, 0"));
    for j in 0..(NORM_WIDEST / NORM_THREADS) {
        let value = values + j;
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_loaded{j}"));
        out.line(&format!(
            "global_load_dword v{value}, v2, s[6:7] offset:{}",
            1024 * j
        ));
        out.line("s_wait_loadcnt 0x0");
        out.line(&format!("v_mul_f32 v{scratch}, v{value}, v{value}"));
        out.line(&format!("v_add_f32 v{sum}, v{sum}, v{scratch}"));
        out.label(&format!(".Ln_loaded{j}"));
    }
    out.comment("the wave's sum by the xor butterfly, every lane the same value");
    for mask in [1, 2, 4, 8, 16] {
        out.line(&format!(
            "ds_swizzle_b32 v{scratch}, v{sum} offset:swizzle(SWAP,{mask})"
        ));
        out.line("s_wait_dscnt 0x0");
        out.line(&format!("v_add_f32 v{sum}, v{sum}, v{scratch}"));
    }
    out.comment("the eight waves' sums through the group segment, added by the fixed tree");
    out.line("v_lshrrev_b32 v3, 5, v0");
    out.line("v_and_b32 v4, 31, v0");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v4");
    out.line("s_and_saveexec_b32 s19, vcc_lo");
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line(&format!("ds_store_b32 v3, v{sum}"));
    out.line("s_mov_b32 exec_lo, s19");
    barrier(&mut out);
    out.line("v_mov_b32 v3, 0");
    for wave in 0..8 {
        out.line(&format!(
            "ds_load_b32 v{}, v3 offset:{}",
            26 + wave,
            4 * wave
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("v_add_f32 v26, v26, v27");
    out.line("v_add_f32 v28, v28, v29");
    out.line("v_add_f32 v30, v30, v31");
    out.line("v_add_f32 v32, v32, v33");
    out.line("v_add_f32 v26, v26, v28");
    out.line("v_add_f32 v30, v30, v32");
    out.line(&format!("v_add_f32 v{sum}, v26, v30"));
    out.comment("r = 1 / sqrt(sum / W + eps)");
    out.line("v_mov_b32 v26, s16");
    divide_f32(&mut out, 27, sum, 26, [40, 41, 42, 43, 44]);
    out.line("v_add_f32 v27, s14, v27");
    out.line("v_sqrt_f32 v27, v27");
    out.line("v_mov_b32 v26, 1.0");
    // v28: r
    divide_f32(&mut out, 28, 26, 27, [40, 41, 42, 43, 44]);
    out.line("s_cmp_eq_u64 s[10:11], 0");
    out.line("s_cselect_b32 s20, 0, 1");
    out.line("s_cmp_eq_u64 s[10:11], 0");
    out.line("s_cbranch_scc1 .Ln_no_scale");
    out.line("s_load_dword s21, s[10:11], 0x0");
    out.line("s_wait_kmcnt 0x0");
    out.label(".Ln_no_scale");
    out.comment("v29: the weight's byte offset (the lane's place in the segment)");
    out.line("v_lshlrev_b32 v29, 2, v0");
    for j in 0..(NORM_WIDEST / NORM_THREADS) {
        let (value, weight) = (values + j, weights + j);
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_done{j}"));
        out.line(&format!("v_mul_f32 v{value}, v{value}, v28"));
        out.line("s_cmp_eq_u64 s[8:9], 0");
        out.line(&format!("s_cbranch_scc1 .Ln_unweighted{j}"));
        out.line(&format!(
            "global_load_dword v{weight}, v29, s[8:9] offset:{}",
            1024 * j
        ));
        out.line("s_wait_loadcnt 0x0");
        out.line(&format!("v_mul_f32 v{value}, v{value}, v{weight}"));
        out.label(&format!(".Ln_unweighted{j}"));
        out.line("s_bitcmp1_b32 s15, 0");
        out.line(&format!("s_cbranch_scc0 .Ln_written{j}"));
        out.line(&format!(
            "global_load_dword v{weight}, v2, s[4:5] offset:{}",
            1024 * j
        ));
        out.line("s_wait_loadcnt 0x0");
        out.line(&format!("v_add_f32 v{value}, v{weight}, v{value}"));
        out.label(&format!(".Ln_written{j}"));
        out.line("s_cmp_eq_u32 s20, 0");
        out.line(&format!("s_cbranch_scc1 .Ln_store{j}"));
        out.line(&format!("v_mul_f32 v{value}, s21, v{value}"));
        out.label(&format!(".Ln_store{j}"));
        out.line(&format!(
            "global_store_dword v2, v{value}, s[4:5] offset:{}",
            1024 * j
        ));
        out.label(&format!(".Ln_done{j}"));
    }
    out.label(".Ln_end");
    out.line("s_endpgm");
    out.finish()
}

/// **The GELU-tanh gate**, one lane a value: `out = gelu(g) · u` with `gelu(x) = 0.5 · x · (1 + tanh(y))` computed as
/// its equal `x / (1 + e)`, `y = √(2/π) · (x + 0.044715 · x³)` in binary32 and `e = 2^(−2·log2(e)·y)` by
/// `v_exp_f32`, the quotient IEEE's: no cancellation on either side of zero. Value `i`'s other operand is element
/// `(i >> s) · stride + (i & (2^s − 1))`: the per-layer input of one layer, a row's 256 values `stride` apart (a shift
/// of 31 and a stride of 0 read the operand whole). Kernel arguments: the output (`0x00`), the gate (`0x08`), the
/// other operand (`0x10`), the count (`0x18`), the shift `s` (`0x1c`) and the stride (`0x20`).
pub fn gelu_gate() -> String {
    let mut out = Source::new(
        "gemma4_gelu_gate_gfx1201_v1.s",
        "Project-owned gfx1201 GELU-tanh gate of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane a value, out = (g / (1 + e)) * u in binary32 with u read at (i >> s) * stride + (i & (2^s - 1)), the tanh GELU's equal form, y = sqrt(2/pi) * (g + 0.044715 * g^3), e = v_exp_f32(-2 log2(e) y), the quotient by the IEEE division; denormals kept.",
    );
    out.comment(
        "s[4:5] out, s[6:7] gate, s[8:9] other, s10 count, s11 the other's shift, s14 its stride",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x10");
    out.line("s_load_dword s14, s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s12, ttmp9, 8");
    out.line("v_add_nc_u32 v1, s12, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s10, v1");
    out.line("s_and_saveexec_b32 s13, vcc_lo");
    out.line("s_cbranch_execz .Lg_end");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.comment("the other operand's element: (i >> s) * stride + (i & (2^s - 1))");
    out.line("s_lshl_b32 s15, 1, s11");
    out.line("s_sub_u32 s15, s15, 1");
    out.line("v_lshrrev_b32 v20, s11, v1");
    out.line("v_mul_lo_u32 v20, v20, s14");
    out.line("v_and_b32 v21, s15, v1");
    out.line("v_add_nc_u32 v20, v20, v21");
    out.line("v_lshlrev_b32 v20, 2, v20");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("global_load_dword v4, v20, s[8:9]");
    out.line("s_wait_loadcnt 0x0");
    out.comment("y = sqrt(2/pi) * (x + 0.044715 * x^3)");
    out.line("v_mul_f32 v5, v3, v3");
    out.line("v_mul_f32 v5, v5, v3");
    out.line("v_mul_f32 v5, 0x3d372713, v5");
    out.line("v_add_f32 v5, v3, v5");
    out.line("v_mul_f32 v5, 0x3f4c422a, v5");
    out.comment("x / (1 + 2^(-2 log2(e) y))");
    out.line("v_mul_f32 v7, 0xc038aa3b, v5");
    out.line("v_exp_f32 v7, v7");
    out.line("v_add_f32 v9, 1.0, v7");
    divide_f32(&mut out, 10, 3, 9, [11, 12, 13, 14, 15]);
    out.line("v_mul_f32 v3, v10, v4");
    out.line("global_store_dword v2, v3, s[4:5]");
    out.label(".Lg_end");
    out.line("s_endpgm");
    out.finish()
}

/// Threads of the rotary's, the gather's and the scaled sum's workgroups: the rotary and the sum one lane a value, the
/// gather one lane an element of a 256-value step.
pub const ELEMENT_THREADS: u32 = 256;

/// **The rotary from the host's angle tables** (`gemma4-rotary`), in place: one lane a pair `(i, i + half)` of a head,
/// `a' = a·c − b·s` and `b' = b·c + a·s` in binary32, each product and the sum rounded once (the CPU oracle's
/// `rotate_halves`). Kernel arguments: the rows (`0x00`, rows of `heads · 2 · half` values), the angle rows (`0x08`, a
/// row's `half` cosines then its `half` sines), the pairs (`0x10`, rows · heads · half), `log2(heads · half)` (`0x14`)
/// and `log2(half)` (`0x18`).
pub fn rotary() -> String {
    let mut out = Source::new(
        "gemma4_rotary_gfx1201_v1.s",
        "Project-owned gfx1201 rotary of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): in place, one lane a pair (i, i + half) of a head, a' = a*c - b*s and b' = b*c + a*s in binary32 with every product and sum rounded once, the cosines and sines read from the host's angle table of the row (tenta_schedule::rotary); the CPU oracle's rotate_halves bit for bit, denormals kept.",
    );
    out.comment("s[4:5] rows, s[6:7] angles, s8 pairs, s9 log2(heads * half), s10 log2(half)");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x10");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s12, ttmp9, 8");
    out.line("v_add_nc_u32 v1, s12, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s8, v1");
    out.line("s_and_saveexec_b32 s13, vcc_lo");
    out.line("s_cbranch_execz .Lr_end");
    out.comment("v2 row, v3 the pair's place in its row, v4 head, v5 pair");
    out.line("v_lshrrev_b32 v2, s9, v1");
    out.line("s_lshl_b32 s14, 1, s9");
    out.line("s_sub_u32 s14, s14, 1");
    out.line("v_and_b32 v3, s14, v1");
    out.line("v_lshrrev_b32 v4, s10, v3");
    out.line("s_lshl_b32 s15, 1, s10");
    out.line("s_sub_u32 s16, s15, 1");
    out.line("v_and_b32 v5, s16, v3");
    out.comment("v6: element a = (row << (log2(heads*half) + 1)) + (head << (log2(half) + 1)) + pair, in bytes");
    out.line("s_add_u32 s17, s9, 1");
    out.line("s_add_u32 s18, s10, 1");
    out.line("v_lshlrev_b32 v6, s17, v2");
    out.line("v_lshlrev_b32 v7, s18, v4");
    out.line("v_add3_u32 v6, v6, v7, v5");
    out.line("v_lshlrev_b32 v6, 2, v6");
    out.line("s_lshl_b32 s19, s15, 2");
    out.line("v_add_nc_u32 v7, s19, v6");
    out.comment(
        "v8: the cosine = (row << (log2(half) + 1)) + pair, in bytes; the sine half a row further",
    );
    out.line("v_lshlrev_b32 v8, s18, v2");
    out.line("v_add_nc_u32 v8, v8, v5");
    out.line("v_lshlrev_b32 v8, 2, v8");
    out.line("v_add_nc_u32 v9, s19, v8");
    out.line("global_load_dword v10, v6, s[4:5]");
    out.line("global_load_dword v11, v7, s[4:5]");
    out.line("global_load_dword v12, v8, s[6:7]");
    out.line("global_load_dword v13, v9, s[6:7]");
    out.line("s_wait_loadcnt 0x0");
    out.comment("a' = a*c - b*s; b' = b*c + a*s");
    out.line("v_mul_f32 v14, v10, v12");
    out.line("v_mul_f32 v15, v11, v13");
    out.line("v_sub_f32 v14, v14, v15");
    out.line("v_mul_f32 v16, v11, v12");
    out.line("v_mul_f32 v17, v10, v13");
    out.line("v_add_f32 v16, v16, v17");
    out.line("global_store_dword v6, v14, s[4:5]");
    out.line("global_store_dword v7, v16, s[4:5]");
    out.label(".Lr_end");
    out.line("s_endpgm");
    out.finish()
}

/// **A `Q6_K` table's rows gathered by token** (`gemma4-gather`): one workgroup a row, one lane an element of each
/// 256-value step, `((d · f32(sc)) · f32(q − 32)) · scale` in binary32 (the CPU's `dequantize_q6k` and the engine's scale
/// after it). Kernel arguments: the binary32 rows (`0x00`), the table (`0x08`, row-major 210-byte steps), the tokens
/// (`0x10`, `u32`), the scale (`0x18`), the steps a row (`0x1c`), the table's rows (`0x20`). A token at or past the
/// table's rows reads nothing and writes a row of NaN (the host refuses such a token before it dispatches).
pub fn gather() -> String {
    let mut out = Source::new(
        "gemma4_gather_gfx1201_v1.s",
        "Project-owned gfx1201 gather of Gemma 4's Q6_K tables (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a token's row, one lane an element of each 256-value step, value ((d * f32(sc)) * f32(q - 32)) * scale in binary32, every product rounded once; the CPU oracle's dequantize_q6k and the engine's scale bit for bit, denormals kept; a token past the table's rows reads nothing and writes a NaN row.",
    );
    out.comment(
        "s[4:5] out, s[6:7] table, s[8:9] tokens, s10 scale, s11 steps, s20 the table's rows",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s20, s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s12, ttmp9, 2");
    out.line("s_load_dword s13, s[8:9], s12");
    out.line("s_mul_i32 s14, s11, 210");
    out.line("s_wait_kmcnt 0x0");
    out.comment(
        "s15: the token's row in the table; s16: the row's first value in the output, in bytes",
    );
    out.line("s_mul_i32 s15, s13, s14");
    out.line("s_mul_i32 s16, ttmp9, s11");
    out.line("s_lshl_b32 s16, s16, 10");
    out.comment(
        "v2 half, v3 lane, v4 quarter: the element's ql byte, qh byte and scale byte, the shifts",
    );
    out.line("v_lshrrev_b32 v2, 7, v0");
    out.line("v_and_b32 v3, 31, v0");
    out.line("v_bfe_u32 v4, v0, 5, 2");
    out.comment("v5 = half*64 + lane + 32*(quarter & 1): the ql byte");
    out.line("v_and_b32 v5, 1, v4");
    out.line("v_lshlrev_b32 v5, 5, v5");
    out.line("v_lshl_add_u32 v5, v2, 6, v5");
    out.line("v_add_nc_u32 v5, v5, v3");
    out.comment("v6 = 128 + half*32 + lane: the qh byte");
    out.line("v_lshl_add_u32 v6, v2, 5, v3");
    out.line("v_add_nc_u32 v6, 0x80, v6");
    out.comment("v7 = 192 + half*8 + lane/16 + 2*quarter: the scale byte");
    out.line("v_lshrrev_b32 v7, 4, v3");
    out.line("v_lshl_add_u32 v7, v2, 3, v7");
    out.line("v_lshl_add_u32 v7, v4, 1, v7");
    out.line("v_add_nc_u32 v7, 0xc0, v7");
    out.comment("v8: the nibble shift 4*(quarter >> 1); v9: the pair shift 2*quarter");
    out.line("v_lshrrev_b32 v8, 1, v4");
    out.line("v_lshlrev_b32 v8, 2, v8");
    out.line("v_lshlrev_b32 v9, 1, v4");
    out.comment("v10: the lane's output byte offset of the first step");
    out.line("v_lshlrev_b32 v10, 2, v0");
    out.line("v_add_nc_u32 v10, s16, v10");
    out.line("s_mov_b32 s17, 0");
    out.comment("a token past the table's rows: a NaN row, nothing read");
    out.line("s_cmp_lt_u32 s13, s20");
    out.line("s_cbranch_scc1 .Lg_step");
    out.line(&format!("v_mov_b32 v19, {QUIET_NAN:#010x}"));
    out.label(".Lg_nan");
    out.line("global_store_dword v10, v19, s[4:5]");
    out.line("v_add_nc_u32 v10, 0x400, v10");
    out.line("s_add_u32 s17, s17, 1");
    out.line("s_cmp_lt_u32 s17, s11");
    out.line("s_cbranch_scc1 .Lg_nan");
    out.line("s_endpgm");
    out.label(".Lg_step");
    out.line("s_mul_i32 s18, s17, 210");
    out.line("s_add_u32 s18, s18, s15");
    out.line("v_add_nc_u32 v11, s18, v5");
    out.line("v_add_nc_u32 v12, s18, v6");
    out.line("v_add_nc_u32 v13, s18, v7");
    out.line("v_mov_b32 v14, s18");
    out.line("global_load_u8 v15, v11, s[6:7]");
    out.line("global_load_u8 v16, v12, s[6:7]");
    out.line("global_load_i8 v17, v13, s[6:7]");
    out.line("global_load_u16 v18, v14, s[6:7] offset:208");
    out.line("s_wait_loadcnt 0x0");
    out.comment("q = ((ql >> nibble) & 15) | (((qh >> pair) & 3) << 4), less 32");
    out.line("v_lshrrev_b32 v15, v8, v15");
    out.line("v_and_b32 v15, 15, v15");
    out.line("v_lshrrev_b32 v16, v9, v16");
    out.line("v_and_b32 v16, 3, v16");
    out.line("v_lshl_or_b32 v15, v16, 4, v15");
    out.line("v_subrev_nc_u32 v15, 32, v15");
    out.line("v_cvt_f32_i32 v15, v15");
    out.line("v_cvt_f32_i32 v17, v17");
    out.line("v_cvt_f32_f16 v18, v18");
    out.comment("((d * sc) * q) * scale");
    out.line("v_mul_f32 v19, v18, v17");
    out.line("v_mul_f32 v19, v19, v15");
    out.line("v_mul_f32 v19, s10, v19");
    out.line("global_store_dword v10, v19, s[4:5]");
    out.line("v_add_nc_u32 v10, 0x400, v10");
    out.line("s_add_u32 s17, s17, 1");
    out.line("s_cmp_lt_u32 s17, s11");
    out.line("s_cbranch_scc1 .Lg_step");
    out.line("s_endpgm");
    out.finish()
}

/// **A scaled sum** (`gemma4-scale-add`): `out[i] = (x[i] + y[i]) · s`, or `x[i] · s` where the add flag is clear, in
/// binary32 (the engine's per-layer input: the projection's `hidden^−½` before its norm, and `(normed + table) · 2^−½`).
/// Kernel arguments: out (`0x00`), x (`0x08`), y (`0x10`), the count (`0x18`), s (`0x1c`), the add flag (`0x20`).
pub fn scale_add() -> String {
    let mut out = Source::new(
        "gemma4_scale_add_gfx1201_v1.s",
        "Project-owned gfx1201 scaled sum of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane a value, out = (x + y) * s, or x * s without the add, in binary32 with each operation rounded once; the CPU oracle's bits, denormals kept.",
    );
    out.comment("s[4:5] out, s[6:7] x, s[8:9] y, s10 count, s11 s, s12 add");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s13, ttmp9, 8");
    out.line("v_add_nc_u32 v1, s13, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s10, v1");
    out.line("s_and_saveexec_b32 s14, vcc_lo");
    out.line("s_cbranch_execz .Ls_end");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_cmp_eq_u32 s12, 0");
    out.line("s_cbranch_scc1 .Ls_scale");
    out.line("global_load_dword v4, v2, s[8:9]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_add_f32 v3, v3, v4");
    out.label(".Ls_scale");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_mul_f32 v3, s11, v3");
    out.line("global_store_dword v2, v3, s[4:5]");
    out.label(".Ls_end");
    out.line("s_endpgm");
    out.finish()
}

/// Elements of a row the key/value write takes: four of the workgroup's lanes' worth (two key heads of 512).
pub const KV_WRITE_WIDEST: u32 = 4 * ELEMENT_THREADS;

/// **The key/value write** (`gemma4-kv-write`): one workgroup a row, the row's keys and values (`width` binary32 each,
/// an owning layer's after their norms and rotary) rounded to half precision by `v_cvt_f16_f32` (to nearest, ties to
/// even: `tenta_quant`'s `f32_to_fp16` for every finite value) and stored at the layer's place in the paged pool: the
/// row's seat's position `p` in block `table[p / 16]` of its seat's own table row, pool row `16 · block + p % 16`,
/// `row_bytes` apart, elements `offset ..` of it. **The program trusts the row table** as the attention does: the
/// engine promises every row's position within its seat's mapped blocks before the dispatch. Kernel arguments: the
/// keys (`0x00`), the values (`0x08`), the key pool (`0x10`), the value pool (`0x18`), `0x20` not read, the rows
/// (`0x28`, sixteen bytes a row: the address of its seat's table row of `u32` blocks, its position, and a word not
/// read), the pool row's bytes (`0x30`), the place's element offset (`0x34`) and the width (`0x38`, at most
/// [`KV_WRITE_WIDEST`]).
pub fn kv_write() -> String {
    let mut out = Source::new(
        "gemma4_kv_write_gfx1201_v1.s",
        "Project-owned gfx1201 key/value write of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a row, its binary32 keys and values rounded to half precision (v_cvt_f16_f32, to nearest even) and stored at the layer's place in the paged pool (blocks of 16 positions through the row's seat's own table row, its address and position from the row table); denormals kept.",
    );
    out.comment("s[4:5] keys, s[6:7] values, s[8:9] key pool, s[10:11] value pool, s[14:15] rows");
    out.comment("s16 row bytes, s17 place offset, s18 width");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[16:19], s[0:1], 0x30");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s[12:13] the row's seat's table row, s22 its first entry (0), s23 the position");
    out.line("s_lshl_b32 s21, ttmp9, 4");
    out.line("s_load_dwordx4 s[36:39], s[14:15], s21");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s12, s36");
    out.line("s_mov_b32 s13, s37");
    out.line("s_mov_b32 s22, 0");
    out.line("s_mov_b32 s23, s38");
    out.line("s_lshr_b32 s24, s23, 4");
    out.line("s_add_u32 s24, s24, s22");
    out.line("s_lshl_b32 s24, s24, 2");
    out.line("s_load_dword s25, s[12:13], s24");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s25 the pool row; s[26:27] its bytes plus the place's");
    out.line("s_and_b32 s24, s23, 15");
    out.line("s_lshl_b32 s25, s25, 4");
    out.line("s_or_b32 s25, s25, s24");
    out.line("s_mul_i32 s26, s25, s16");
    out.line("s_mul_hi_u32 s27, s25, s16");
    out.line("s_lshl_b32 s24, s17, 1");
    out.line("s_add_u32 s26, s26, s24");
    out.line("s_addc_u32 s27, s27, 0");
    out.line("s_add_u32 s28, s8, s26");
    out.line("s_addc_u32 s29, s9, s27");
    out.line("s_add_u32 s30, s10, s26");
    out.line("s_addc_u32 s31, s11, s27");
    out.comment("s32 the row's first input byte");
    out.line("s_mul_i32 s32, ttmp9, s18");
    out.line("s_lshl_b32 s32, s32, 2");
    for part in 0..4 {
        out.line(&format!("v_add_nc_u32 v1, {}, v0", part * ELEMENT_THREADS));
        out.line("v_cmp_gt_u32 vcc_lo, s18, v1");
        out.line("s_and_saveexec_b32 s33, vcc_lo");
        out.line(&format!("s_cbranch_execz .Lw_done{part}"));
        out.line("v_lshlrev_b32 v2, 2, v1");
        out.line("v_add_nc_u32 v2, s32, v2");
        out.line("global_load_dword v3, v2, s[4:5]");
        out.line("global_load_dword v4, v2, s[6:7]");
        out.line("s_wait_loadcnt 0x0");
        out.line("v_cvt_f16_f32 v3, v3");
        out.line("v_cvt_f16_f32 v4, v4");
        out.line("v_lshlrev_b32 v5, 1, v1");
        out.line("global_store_short v5, v3, s[28:29]");
        out.line("global_store_short v5, v4, s[30:31]");
        out.label(&format!(".Lw_done{part}"));
        out.line("s_mov_b32 exec_lo, s33");
    }
    out.line("s_endpgm");
    out.finish()
}
