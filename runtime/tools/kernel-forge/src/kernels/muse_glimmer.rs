// =============================================================================
// File: muse_glimmer.rs
// Description: Muse Glimmer 1.5 30B's own block programs on gfx1201 (ADR-0016 amendment of 2026-12-19, kind 18): the head norm of its heads of 128 (the q and k head norms, the rotary over adjacent pairs on a sliding layer, the plain value head, and the key/value pool write) and its gates (the attention output's sigmoid gate and the feed-forward's SiLU gate); its norm is Gemma 4's program at its own layout (`gemma4::norm_muse`) and its products the per-token INT8 or exact `Q4_K` products.
// Example: kernel-forge muse-glimmer-head-norm backends/amd/asm/muse_glimmer_head_norm_gfx1201_v1.s
// =============================================================================

//! Every program keeps single-precision denormals and fuses nothing its definition does not. The arithmetic is held to
//! the CPU oracle (`tenta_reference::muse_glimmer`) within the engine's bound; a row's bits are its own alone and in any
//! pass (every lane reads its own token's values only).

use super::gemma4::NORM_BLOCK_BYTES;
use super::sampling::divide_f32;
use crate::asm::Source;

/// **The head Muse Glimmer's head norm takes**: 128 values, four a lane of one wave.
pub const HEAD_NORM_WIDTH: u32 = 128;
/// Segments of a head norm's workgroup: one a wave.
pub const HEAD_NORM_SEGMENTS: u32 = 8;
/// **The flag of a plain head** (the value head): no norm and no weight, the head stored and pooled as it is.
pub const HEAD_NORM_PLAIN_FLAG: u32 = 11;
/// Threads of the gates' workgroup: one value a lane.
pub const GATE_THREADS: u32 = 256;
/// **The gates' mode word** (at `0x1c`) of the feed-forward's `(g · σ(g)) · y`; zero is the attention output's
/// `y · σ(g)`.
pub const GATE_SILU: u32 = 1;

/// **The head norm** of Muse Glimmer's heads of 128 (the q, k and v heads of one layer, a block each of one chained
/// dispatch, Gemma 4's head norm's argument blocks): one wave a head and eight a workgroup, lane `i` holding values
/// `4i .. 4i + 3`. A normed head: the lane's squares added in ascending order from its first, the wave's lanes by the
/// xor butterfly of `ds_swizzle`, `r = 1 / sqrt(sum / W + ε)` (the IEEE division over `v_sqrt_f32`), each value
/// `(x · r) · w` (`x · r` where the weight's address is 0). A plain head ([`HEAD_NORM_PLAIN_FLAG`]) is stored as it is
/// read. Under flag bit 2 the head is rotated over adjacent pairs (GGUF's interleaved rotary): pair `p` joins elements
/// `2p` and `2p + 1`, its cosine and sine at `p` and `W/2 + p` of the angle table's row of the row's position, the
/// lower `a·c − b·s` and the upper `b·c + a·s`, each product and the sum rounded once (the oracle's order). The output
/// is written where its address is nonzero.
///
/// Kernel arguments, a block of [`NORM_BLOCK_BYTES`] (Gemma 4's head norm's): the output (`0x00`), the input
/// (`0x08`), the weight or 0 (`0x10`), the segments (`0x20`), `W` (`0x24`, 128), ε's bits (`0x28`), the flags (`0x2c`:
/// bit 2 rotary, bit 3 pool, bit 4 another block follows, bit 11 plain), `W` as `f32` (`0x30`), the angle table
/// (`0x50`), `log2` of the segments a row (`0x58`), the row table (`0x60`, sixteen bytes a row: the seat's table row at
/// `+0`, the position at `+8`, the pool position at `+12`), the pool (`0x68`), its row's bytes (`0x70`), the place's
/// element offset (`0x74`) and the input's segments a row (`0x78`, 0 where the input's segments lie back to back).
/// Segment `t` is head `t & (2^s − 1)` of row `t >> s`; under bit 3 its halves (`v_cvt_f16_f32`, to nearest even) are
/// written at pool row `16 · table[p / 16] + p % 16`, element `offset + head · W`, and nothing where the row's entry
/// names no table row. A wave past the last block's segments ends.
#[allow(clippy::too_many_lines)]
pub fn head_norm() -> String {
    let mut out = Source::new(
        "muse_glimmer_head_norm_gfx1201_v1.s",
        "Project-owned gfx1201 head norm of Muse Glimmer 1.5 30B (ADR-0016 amendment of 2026-12-19): one wave a head of 128 values and eight a workgroup, lane i holding values 4i .. 4i + 3, its squares in ascending order, the wave's by the ds_swizzle xor butterfly, r = 1 / sqrt(sum / W + eps) by the IEEE division over v_sqrt_f32, (x * r) * w or x * r, or the head as it is (the value head), rotated over adjacent pairs where asked, written into the output and the paged pool as halves; denormals kept.",
    );
    out.comment("s61 the wave's segment of the chain: 8 * workgroup + wave, then of its block");
    out.line("v_lshrrev_b32 v3, 5, v0");
    out.line("v_readfirstlane_b32 s61, v3");
    out.line(&format!(
        "s_lshl_b32 s60, ttmp9, {}",
        HEAD_NORM_SEGMENTS.ilog2()
    ));
    out.line("s_add_u32 s61, s61, s60");
    out.line("v_and_b32 v1, 31, v0");
    out.label(".Lm_block");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_cmp_lt_u32 s61, s12");
    out.line("s_cbranch_scc1 .Lm_block_found");
    out.line("s_bitcmp1_b32 s15, 4");
    out.line("s_cbranch_scc0 .Lm_end");
    out.line("s_sub_u32 s61, s61, s12");
    out.line(&format!("s_add_u32 s0, s0, {NORM_BLOCK_BYTES}"));
    out.line("s_addc_u32 s1, s1, 0");
    out.line("s_branch .Lm_block");
    out.label(".Lm_block_found");
    out.comment("s[4:5] out, s[6:7] x, s[8:9] weight, s12 segments, s13 W, s14 eps, s15 flags, s16 W as f32");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s16, s[0:1], 0x30");
    out.comment("s[40:41] the angle table, s38 log2 of the segments a row, s[42:43] the row table");
    out.line("s_load_dwordx2 s[40:41], s[0:1], 0x50");
    out.line("s_load_dword s38, s[0:1], 0x58");
    out.line("s_load_dwordx2 s[42:43], s[0:1], 0x60");
    out.comment("s[44:45] the pool, s46 its row's bytes, s47 the place's element offset; s58 the input's segments a row");
    out.line("s_load_dwordx4 s[44:47], s[0:1], 0x68");
    out.line("s_load_dword s58, s[0:1], 0x78");
    out.line("s_wait_kmcnt 0x0");
    out.comment("v4 the lane's byte offset in a head, 16i; v2 its byte offset in the output, segment t's row then 16i");
    out.line("v_lshlrev_b32 v4, 4, v1");
    out.line("s_mul_i32 s17, s61, s13");
    out.line("s_lshl_b32 s17, s17, 2");
    out.line("v_add_nc_u32 v2, s17, v4");
    out.comment("v7 the lane's input byte offset: the segment's own, or segment (t >> s38) * s58 + (t & (2^s38 - 1))");
    out.line("v_mov_b32 v7, v2");
    out.line("s_cmp_eq_u32 s58, 0");
    out.line("s_cbranch_scc1 .Lm_input_placed");
    out.line("s_lshr_b32 s59, s61, s38");
    out.line("s_mul_i32 s59, s59, s58");
    out.line("s_lshl_b32 s60, 1, s38");
    out.line("s_sub_u32 s60, s60, 1");
    out.line("s_and_b32 s60, s61, s60");
    out.line("s_add_u32 s59, s59, s60");
    out.line("s_mul_i32 s59, s59, s13");
    out.line("s_lshl_b32 s59, s59, 2");
    out.line("v_add_nc_u32 v7, s59, v4");
    out.label(".Lm_input_placed");
    out.comment("the values v[8:11] and the weights v[12:15], one wait");
    out.line("global_load_dwordx4 v[8:11], v7, s[6:7]");
    out.line(&format!("s_bitcmp1_b32 s15, {HEAD_NORM_PLAIN_FLAG}"));
    out.line("s_cbranch_scc1 .Lm_normed");
    out.line("s_cmp_eq_u64 s[8:9], 0");
    out.line("s_cbranch_scc1 .Lm_fetched");
    out.line("global_load_dwordx4 v[12:15], v4, s[8:9]");
    out.label(".Lm_fetched");
    out.line("s_wait_loadcnt 0x0");
    out.comment("the lane's squares in ascending order, then the wave's by the xor butterfly");
    out.line("v_mul_f32 v16, v8, v8");
    for value in 9..12 {
        out.line(&format!("v_mul_f32 v17, v{value}, v{value}"));
        out.line("v_add_f32 v16, v16, v17");
    }
    for mask in [1, 2, 4, 8, 16] {
        out.line(&format!(
            "ds_swizzle_b32 v17, v16 offset:swizzle(SWAP,{mask})"
        ));
        out.line("s_wait_dscnt 0x0");
        out.line("v_add_f32 v16, v16, v17");
    }
    out.comment("r = 1 / sqrt(sum / W + eps) into v20");
    out.line("v_mov_b32 v18, s16");
    divide_f32(&mut out, 19, 16, 18, [21, 22, 23, 24, 25]);
    out.line("v_add_f32 v19, s14, v19");
    out.line("v_sqrt_f32 v19, v19");
    out.line("v_mov_b32 v18, 1.0");
    divide_f32(&mut out, 20, 18, 19, [21, 22, 23, 24, 25]);
    out.comment("(x * r) * w, or x * r");
    for value in 8..12 {
        out.line(&format!("v_mul_f32 v{value}, v{value}, v20"));
    }
    out.line("s_cmp_eq_u64 s[8:9], 0");
    out.line("s_cbranch_scc1 .Lm_normed");
    for value in 8..12 {
        out.line(&format!("v_mul_f32 v{value}, v{value}, v{}", value + 4));
    }
    out.label(".Lm_normed");
    out.line("s_wait_loadcnt 0x0");
    rotary(&mut out);
    out.comment("the stored head, where an output is named");
    out.line("s_cmp_eq_u64 s[4:5], 0");
    out.line("s_cbranch_scc1 .Lm_stored");
    out.line("global_store_dwordx4 v2, v[8:11], s[4:5]");
    out.label(".Lm_stored");
    pool(&mut out);
    out.label(".Lm_end");
    out.line("s_endpgm");
    out.finish()
}

/// **The rotary over adjacent pairs** (flag bit 2): the lane's pairs `2i` and `2i + 1`, their cosines at `2i` and
/// `2i + 1` of the angle row and their sines `W/2` values past.
fn rotary(out: &mut Source) {
    out.line("s_bitcmp1_b32 s15, 2");
    out.line("s_cbranch_scc0 .Lm_rotated");
    out.comment("s37 the angle row's bytes: the row's position (its entry at byte 8) * W * 4; v5 the lane's pairs, 8i");
    out.line("s_lshr_b32 s37, s61, s38");
    out.line("s_lshl_b32 s37, s37, 4");
    out.line("s_load_dword s37, s[42:43], s37 offset:0x8");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mul_i32 s37, s37, s13");
    out.line("s_lshl_b32 s37, s37, 2");
    out.line("v_lshlrev_b32 v5, 3, v1");
    out.line("v_add_nc_u32 v5, s37, v5");
    out.line(&format!("s_mov_b32 s39, {}", HEAD_NORM_WIDTH / 2 * 4));
    out.line("global_load_dwordx2 v[24:25], v5, s[40:41]");
    out.line("v_add_nc_u32 v5, s39, v5");
    out.line("global_load_dwordx2 v[26:27], v5, s[40:41]");
    out.line("s_wait_loadcnt 0x0");
    for (lower, cosine, sine) in [(8, 24, 26), (10, 25, 27)] {
        let upper = lower + 1;
        out.line(&format!("v_mul_f32 v28, v{lower}, v{cosine}"));
        out.line(&format!("v_mul_f32 v29, v{upper}, v{sine}"));
        out.line(&format!("v_mul_f32 v30, v{upper}, v{cosine}"));
        out.line(&format!("v_mul_f32 v31, v{lower}, v{sine}"));
        out.line(&format!("v_sub_f32 v{lower}, v28, v29"));
        out.line(&format!("v_add_f32 v{upper}, v30, v31"));
    }
    out.label(".Lm_rotated");
}

/// **The head's pool write** (flag bit 3): its halves at the row's pool position (the entry's fourth word), nothing
/// where the entry names no table row.
fn pool(out: &mut Source) {
    out.line("s_bitcmp1_b32 s15, 3");
    out.line("s_cbranch_scc0 .Lm_pooled");
    out.comment("s48 the row (t >> s38), s49 its head; the row's entry: its seat's table row s[52:53], its pool position s55");
    out.line("s_lshr_b32 s48, s61, s38");
    out.line("s_lshl_b32 s49, 1, s38");
    out.line("s_sub_u32 s49, s49, 1");
    out.line("s_and_b32 s49, s61, s49");
    out.line("s_lshl_b32 s48, s48, 4");
    out.line("s_load_dwordx4 s[52:55], s[42:43], s48");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_cmp_eq_u64 s[52:53], 0");
    out.line("s_cbranch_scc1 .Lm_pooled");
    out.line("s_lshr_b32 s50, s55, 4");
    out.line("s_lshl_b32 s50, s50, 2");
    out.line("s_load_dword s51, s[52:53], s50");
    out.line("s_wait_kmcnt 0x0");
    out.comment(
        "pool row 16 * block + p % 16, its bytes from the pool, then the head's first element's",
    );
    out.line("s_and_b32 s50, s55, 15");
    out.line("s_lshl_b32 s51, s51, 4");
    out.line("s_or_b32 s51, s51, s50");
    out.line("s_mul_i32 s56, s51, s46");
    out.line("s_mul_hi_u32 s57, s51, s46");
    out.line("s_add_u32 s56, s44, s56");
    out.line("s_addc_u32 s57, s45, s57");
    out.line("s_mul_i32 s50, s49, s13");
    out.line("s_add_u32 s50, s50, s47");
    out.line("s_lshl_b32 s50, s50, 1");
    out.line("s_add_u32 s56, s56, s50");
    out.line("s_addc_u32 s57, s57, 0");
    out.comment("the lane's four halves, 8i bytes into the head");
    for value in 0..4 {
        out.line(&format!("v_cvt_f16_f32 v{}, v{}", 28 + value, 8 + value));
    }
    out.line("v_pack_b32_f16 v32, v28, v29");
    out.line("v_pack_b32_f16 v33, v30, v31");
    out.line("v_lshlrev_b32 v6, 3, v1");
    out.line("global_store_dwordx2 v6, v[32:33], s[56:57]");
    out.label(".Lm_pooled");
}

/// **Muse Glimmer's gates**, one lane a value of a row: mode 0's `y · σ(g)` (the attention output times the
/// sigmoid of its gate) and [`GATE_SILU`]'s `(g · σ(g)) · y` (the feed-forward's SiLU gate times its up), with
/// `σ(g) = 1 / (1 + e)`, `e = 2^(−log2(e) · g)` by `v_exp_f32` and the quotient IEEE's, each product rounded once in
/// the oracle's order. Value `c` of row `r` reads `g` at `r · G + c` and `y` at `r · Y + c` and is stored at
/// `r · O + c`. Kernel arguments: the output (`0x00`), `g` (`0x08`), `y` (`0x10`), the columns `W` (`0x18`, a multiple
/// of 256), the mode (`0x1c`), the row strides `G`, `Y` and `O` in values (`0x20`, `0x24`, `0x28`), the workgroups a row
/// `n = W / 256` (`0x2c`) and `⌈2³² / n⌉` or 0 where `n` is one (`0x30`); a workgroup is 256 values of one row.
pub fn gate() -> String {
    let mut out = Source::new(
        "muse_glimmer_gate_gfx1201_v1.s",
        "Project-owned gfx1201 gates of Muse Glimmer 1.5 30B (ADR-0016 amendment of 2026-12-19): one lane a value, out = y * sigma(g) (the attention output's gate) or (g * sigma(g)) * y (the feed-forward's SiLU gate) in binary32, sigma(g) = 1 / (1 + v_exp_f32(-log2(e) g)) by the IEEE division; denormals kept.",
    );
    out.comment("s[4:5] out, s[6:7] g, s[8:9] y, s10 W, s11 the mode, s12 G, s13 Y, s14 O, s15 n, s16 its reciprocal");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dword s16, s[0:1], 0x30");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s17 the row wg / n, s18 its first column (wg - r n) * 256");
    out.line("s_mov_b32 s17, ttmp9");
    out.line("s_cmp_eq_u32 s16, 0");
    out.line("s_cbranch_scc1 .Lg_row");
    out.line("s_mul_hi_u32 s17, ttmp9, s16");
    out.label(".Lg_row");
    out.line("s_mul_i32 s18, s17, s15");
    out.line("s_sub_u32 s18, ttmp9, s18");
    out.line(&format!("s_lshl_b32 s18, s18, {}", GATE_THREADS.ilog2()));
    out.line("v_add_nc_u32 v1, s18, v0");
    out.comment("the three places' bytes: r * stride + c, four bytes a value");
    for (register, stride) in [(2, "s12"), (3, "s13"), (4, "s14")] {
        out.line(&format!("s_mul_i32 s19, s17, {stride}"));
        out.line(&format!("v_add_nc_u32 v{register}, s19, v1"));
        out.line(&format!("v_lshlrev_b32 v{register}, 2, v{register}"));
    }
    out.line("global_load_dword v5, v2, s[6:7]");
    out.line("global_load_dword v6, v3, s[8:9]");
    out.line("s_wait_loadcnt 0x0");
    out.comment("sigma(g) = 1 / (1 + 2^(-log2(e) g)) into v9");
    out.line(&format!(
        "v_mul_f32 v7, {:#010x}, v5",
        (-std::f32::consts::LOG2_E).to_bits()
    ));
    out.line("v_exp_f32 v7, v7");
    out.line("v_add_f32 v8, 1.0, v7");
    out.line("v_mov_b32 v7, 1.0");
    divide_f32(&mut out, 9, 7, 8, [10, 11, 12, 13, 14]);
    out.line(&format!("s_cmp_eq_u32 s11, {GATE_SILU}"));
    out.line("s_cbranch_scc1 .Lg_silu");
    out.comment("y * sigma(g)");
    out.line("v_mul_f32 v5, v6, v9");
    out.line("s_branch .Lg_store");
    out.label(".Lg_silu");
    out.comment("(g * sigma(g)) * y");
    out.line("v_mul_f32 v5, v5, v9");
    out.line("v_mul_f32 v5, v5, v6");
    out.label(".Lg_store");
    out.line("global_store_dword v4, v5, s[4:5]");
    out.line("s_endpgm");
    out.finish()
}
