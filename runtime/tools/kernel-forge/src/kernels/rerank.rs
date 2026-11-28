// =============================================================================
// File: rerank.rs
// Description: The exact rerank of an approximate head's candidates (TF-P02-095 S19, the lossy decode mode, after the reference design's int2 head with an exact BF16 rerank): one wave a candidate, the candidate's row of the resident BF16 head times the half-precision activation tile the head reads, summed in single precision.
// Example: kernel-forge bf16-rerank backends/amd/asm/bf16_rerank_gfx1201_v1.s
// =============================================================================

//! **What it answers.** An approximate head (the MXFP4 copy of the BF16 vocabulary head) chooses
//! each row's candidates — every slice's sixteen largest logits, `F32Top16`'s slice-local indices —
//! and this program gives each candidate the logit the BF16 head itself gives it: the dot product
//! of the candidate's BF16 row with the half-precision tile the head reads, summed in single
//! precision. It writes the
//! value where the candidate list keeps its values, and, when asked, over the approximate logit in
//! the row of logits, so a reader of that row sees exact values on every candidate.
//!
//! **The operands' order.** The head is resident as 512-byte steps of 256 values, thirty-two rows a
//! group and step-major inside a group (`tenta_execution_artifact::INTERLEAVE_ROWS`), each step in
//! the lane order `bf16_resident_offset` names: lane `l` of a wave reads the sixteen bytes at
//! `256 (l / 16) + 16 (l mod 16)`, the eight values of elements `16 (l mod 16) + 8 (l / 16)` on.
//! The activation is the half-precision tile the head itself reads (`reference_half_activation_tile`:
//! token `t`, step `s` and group `g` at the 512-byte matrix step `((t / 16) S + s) 16 + g`, half `h`
//! of the group in lane `16 h + t mod 16`), whose lanes hold the same eight elements in the same
//! order, so the two are paired position by position.

use crate::asm::Source;
// A `Q6_K` block's bytes and the rows an interleaved group of a resident head holds: the embedding
// gather's, which reads the same resident layout.
use super::embed_q6::{BLOCK_BYTES as Q6_BLOCK_BYTES, INTERLEAVE as Q6_INTERLEAVE};

/// Threads of a workgroup: four waves, four candidates.
pub const THREADS: usize = 128;
/// Steps of 256 values a batch of loads covers before the wave waits for them.
pub const BATCH_STEPS: usize = 4;
/// Bytes one BF16 step of 256 values occupies.
const STEP_BYTES: usize = 512;
/// Bytes a 256-column step of a sixteen-token activation tile occupies, as a shift: sixteen
/// 512-byte matrix steps.
const TILE_STEP_SHIFT: u32 = 13;

/// Where the arguments sit: values out, candidate indices, the half-precision activation tile, the
/// head's weights, the steps a row holds, the candidates a row has as a shift, a slice's length,
/// the scattered rows of logits (zero for none) and their stride.
pub const VALUES_ARGUMENT: usize = 0x00;
pub const INDICES_ARGUMENT: usize = 0x08;
pub const ACTIVATION_ARGUMENT: usize = 0x10;
pub const WEIGHTS_ARGUMENT: usize = 0x18;
pub const STEPS_ARGUMENT: usize = 0x20;
pub const CANDIDATE_SHIFT_ARGUMENT: usize = 0x24;
pub const SLICE_ARGUMENT: usize = 0x28;
pub const SCATTER_ARGUMENT: usize = 0x30;
pub const SCATTER_STRIDE_ARGUMENT: usize = 0x38;

pub fn write() -> String {
    let mut out = Source::new(
        "bf16_rerank_gfx1201_v1.s",
        "Project-owned gfx1201 exact rerank of an approximate head's candidates (TF-P02-095 S19, lossy decode mode): one wave a candidate, its resident BF16 head row times the half-precision activation tile the head reads, summed in single precision; the value written beside the candidate and, when asked, over its logit in the row.",
    );
    out.comment("s[4:5] values, s[6:7] indices, s[8:9] activation, s[10:11] weights,");
    out.comment("s12 steps, s13 candidate shift, s14 slice length,");
    out.comment("s[16:17] scattered logits, s18 their stride");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("this wave's candidate: g = workgroup * 4 + wave, its row r = g >> shift");
    out.line("v_lshrrev_b32 v1, 5, v0");
    out.line("v_readfirstlane_b32 s20, v1");
    out.line("s_mov_b32 s21, ttmp9");
    out.line("s_lshl_b32 s21, s21, 2");
    out.line("s_add_u32 s21, s21, s20");
    out.line("s_lshr_b32 s22, s21, s13");
    out.comment("its slice-local index, one scalar load");
    out.line("s_lshl_b32 s23, s21, 2");
    out.line("s_add_u32 s24, s6, s23");
    out.line("s_addc_u32 s25, s7, 0");
    out.line("s_load_dword s26, s[24:25], 0x0");
    out.comment("its slice: (g mod candidates) / 16");
    out.line("s_lshl_b32 s27, 1, s13");
    out.line("s_add_i32 s27, s27, -1");
    out.line("s_and_b32 s27, s21, s27");
    out.line("s_lshr_b32 s27, s27, 4");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("s28 the vocabulary index v = slice * length + local");
    out.line("s_mul_i32 s28, s27, s14");
    out.line("s_add_u32 s28, s28, s26");
    out.comment("the head row's step zero: (v >> 5) * steps * 32 * 512 + (v & 31) * 512");
    out.line("s_lshr_b32 s29, s28, 5");
    out.line("s_mul_i32 s29, s29, s12");
    out.line(&format!("s_mul_i32 s29, s29, {}", 32 * STEP_BYTES));
    out.line("s_and_b32 s30, s28, 31");
    out.line(&format!("s_mul_i32 s30, s30, {STEP_BYTES}"));
    out.line("s_add_u32 s29, s29, s30");
    out.line("s_add_u32 s10, s10, s29");
    out.line("s_addc_u32 s11, s11, 0");
    out.comment("the activation tile's token r: (r >> 4) * steps * 8192 + (r & 15) * 16");
    out.line("s_lshr_b32 s31, s22, 4");
    out.line("s_mul_i32 s31, s31, s12");
    out.line(&format!("s_lshl_b32 s31, s31, {}", TILE_STEP_SHIFT));
    out.line("s_and_b32 s30, s22, 15");
    out.line("s_lshl_b32 s30, s30, 4");
    out.line("s_add_u32 s31, s31, s30");
    out.line("s_add_u32 s8, s8, s31");
    out.line("s_addc_u32 s9, s9, 0");
    out.comment("v2 this lane's bytes in a weight step, v3 in a step of the tile:");
    out.comment("half h = l / 16 and group g = l mod 16 at 256 h + 16 g, and at 512 g + 256 h");
    out.line("v_and_b32 v4, 31, v0");
    out.line("v_lshrrev_b32 v5, 4, v4");
    out.line("v_and_b32 v6, 15, v4");
    out.line("v_lshlrev_b32 v2, 8, v5");
    out.line("v_lshlrev_b32 v7, 4, v6");
    out.line("v_add_u32 v2, v2, v7");
    out.line("v_lshlrev_b32 v3, 9, v6");
    out.line("v_lshlrev_b32 v7, 8, v5");
    out.line("v_add_u32 v3, v3, v7");
    out.line("v_mov_b32 v8, 0");
    out.comment("s32 the step a batch starts at");
    out.line("s_mov_b32 s32, 0");
    // registers: weights 16.. and activations 32.., four a step each
    let weights = |step: usize| 16 + 4 * step;
    let activations = |step: usize| 32 + 4 * step;
    out.label(".Lbatch");
    for step in 0..BATCH_STEPS {
        out.comment(&format!(
            "step s32 + {step}: its weights and its activations"
        ));
        out.line(&format!("s_add_u32 s33, s32, {step}"));
        out.line(&format!("s_mul_i32 s34, s33, {}", 32 * STEP_BYTES));
        out.line("v_add_u32 v9, s34, v2");
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v9, s[10:11]",
            weights(step),
            weights(step) + 3
        ));
        out.line(&format!("s_lshl_b32 s35, s33, {TILE_STEP_SHIFT}"));
        out.line("v_add_u32 v10, s35, v3");
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v10, s[8:9]",
            activations(step),
            activations(step) + 3
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.comment(
        "both operands hold a lane's eight values in the same lane order: pair them as they",
    );
    out.comment("stand, the weight widened from BF16 and the activation from half precision");
    for step in 0..BATCH_STEPS {
        for position in 0..8 {
            let word = weights(step) + position / 2;
            let value = activations(step) + position / 2;
            if position % 2 == 0 {
                out.line(&format!("v_lshlrev_b32 v11, 16, v{word}"));
                out.line(&format!("v_cvt_f32_f16 v12, v{value}"));
            } else {
                out.line(&format!("v_and_b32 v11, 0xffff0000, v{word}"));
                out.line(&format!("v_lshrrev_b32 v12, 16, v{value}"));
                out.line("v_cvt_f32_f16 v12, v12");
            }
            out.line("v_fmac_f32 v8, v12, v11");
        }
    }
    out.line(&format!("s_add_u32 s32, s32, {BATCH_STEPS}"));
    out.line("s_cmp_lt_u32 s32, s12");
    out.line("s_cbranch_scc1 .Lbatch");
    out.comment("the sum across the wave, over the whole permutation network");
    for step in [
        "quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
        "quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf",
        "row_half_mirror row_mask:0xf bank_mask:0xf",
        "row_mirror row_mask:0xf bank_mask:0xf",
    ] {
        out.line(&format!("v_mov_b32 v12, v8 {step}"));
        out.line("v_add_f32 v8, v8, v12");
    }
    out.line("v_permlanex16_b32 v12, v8, 0, 0");
    out.line("v_add_f32 v8, v8, v12");
    out.comment("lane zero writes the value beside the candidate, and over its logit when asked");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v4");
    out.line("s_and_saveexec_b32 s36, vcc_lo");
    out.line("v_mov_b32 v13, s23");
    out.line("global_store_dword v13, v8, s[4:5]");
    out.line("s_cmp_eq_u64 s[16:17], 0");
    out.line("s_cbranch_scc1 .Ldone");
    out.line("s_mul_i32 s37, s22, s18");
    out.line("s_lshl_b32 s38, s28, 2");
    out.line("s_add_u32 s37, s37, s38");
    out.line("v_mov_b32 v13, s37");
    out.line("global_store_dword v13, v8, s[16:17]");
    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mov_b32 exec_lo, s36");
    out.line("s_endpgm");
    out.finish()
}

/// Where a `Q6_K` block's high bits, scales and `d` begin.
const Q6_HIGH_BITS: usize = 128;
const Q6_SCALES: usize = 192;
const Q6_BLOCK_SCALE: usize = 208;
/// **The order a lane of the half-precision tile holds its eight elements in**, position by position
/// (the backend's `gemm::HALF_LANE_ORDER`, its own inverse): position `p` holds element
/// `tile_order(p)` of the eight.
const fn tile_order(position: usize) -> usize {
    [0, 2, 1, 3, 4, 6, 5, 7][position]
}

/// **The rerank over a resident `Q6_K` head** (TF-P02-104, DSpine over a quantized head): the same
/// arguments, workgroups and sum as [`write`], each candidate's row read as `Q6_K` blocks.
///
/// **What a value is.** Element `e` of a 256-value block (one step) decodes as `dequantize_row_q6_K`
/// and the registry do: `q = ((ql >> 4 (quarter / 2)) & 15) | (((qh >> 2 quarter) & 3) << 4)`, the
/// weight `(f32(d) * f32(scale)) * f32(q - 32)` in single precision, in that order, where
/// `n = e / 128`, `quarter = (e mod 128) / 32`, `l = e mod 32`, `ql` the byte `64 n + l + 32
/// (quarter mod 2)`, `qh` the byte `128 + 32 n + l` and `scale` the signed byte
/// `192 + 8 n + l / 16 + 2 quarter`. A lane holds the same eight elements of each step as in the BF16 rerank,
/// `16 (l mod 16) + 8 (l / 16)` on, which share `n`, `quarter` and the scale, so a lane loads its
/// eight low and eight high bytes as two pairs of words, its scale byte and `d`. Each weight times
/// the activation's half-precision value widened is added into the lane's single-precision sum by
/// one fused multiply-add, steps in ascending order and a step's eight in the order the tile holds
/// them ([`tile_order`]: elements 0, 2, 1, 3, 4, 6, 5, 7, the BF16 rerank's order), and the
/// lanes are summed by the same permutation network: the order of every operation is fixed, so a
/// candidate's value is a function of its row and its activation row alone.
pub fn write_q6() -> String {
    let mut out = Source::new(
        "q6_rerank_gfx1201_v1.s",
        "Project-owned gfx1201 rerank of a head's candidates over a resident Q6_K head (TF-P02-104, DSpine over a quantized head): one wave a candidate, its Q6_K row decoded as dequantize_row_q6_K does, (d * scale) * (q - 32) in single precision, times the half-precision activation tile the head reads, one fused multiply-add a value in a fixed order and the BF16 rerank's lane sum; the value written beside the candidate and, when asked, over its logit in the row.",
    );
    let group_step = Q6_INTERLEAVE * Q6_BLOCK_BYTES;
    out.comment("s[4:5] values, s[6:7] indices, s[8:9] activation, s[10:11] weights,");
    out.comment("s12 steps, s13 candidate shift, s14 slice length,");
    out.comment("s[16:17] scattered logits, s18 their stride");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("this wave's candidate: g = workgroup * 4 + wave, its row r = g >> shift");
    out.line("v_lshrrev_b32 v1, 5, v0");
    out.line("v_readfirstlane_b32 s20, v1");
    out.line("s_mov_b32 s21, ttmp9");
    out.line("s_lshl_b32 s21, s21, 2");
    out.line("s_add_u32 s21, s21, s20");
    out.line("s_lshr_b32 s22, s21, s13");
    out.comment("its slice-local index, one scalar load");
    out.line("s_lshl_b32 s23, s21, 2");
    out.line("s_add_u32 s24, s6, s23");
    out.line("s_addc_u32 s25, s7, 0");
    out.line("s_load_dword s26, s[24:25], 0x0");
    out.comment("its slice: (g mod candidates) / 16");
    out.line("s_lshl_b32 s27, 1, s13");
    out.line("s_add_i32 s27, s27, -1");
    out.line("s_and_b32 s27, s21, s27");
    out.line("s_lshr_b32 s27, s27, 4");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("s28 the vocabulary index v = slice * length + local");
    out.line("s_mul_i32 s28, s27, s14");
    out.line("s_add_u32 s28, s28, s26");
    out.comment(&format!(
        "the head row's step zero: (v >> 5) * steps * {group_step} + (v & 31) * {Q6_BLOCK_BYTES}"
    ));
    out.line("s_lshr_b32 s29, s28, 5");
    out.line("s_mul_i32 s29, s29, s12");
    out.line(&format!("s_mul_i32 s29, s29, {group_step}"));
    out.line("s_and_b32 s30, s28, 31");
    out.line(&format!("s_mul_i32 s30, s30, {Q6_BLOCK_BYTES}"));
    out.line("s_add_u32 s29, s29, s30");
    out.line("s_add_u32 s10, s10, s29");
    out.line("s_addc_u32 s11, s11, 0");
    out.comment("the activation tile's token r: (r >> 4) * steps * 8192 + (r & 15) * 16");
    out.line("s_lshr_b32 s31, s22, 4");
    out.line("s_mul_i32 s31, s31, s12");
    out.line(&format!("s_lshl_b32 s31, s31, {}", TILE_STEP_SHIFT));
    out.line("s_and_b32 s30, s22, 15");
    out.line("s_lshl_b32 s30, s30, 4");
    out.line("s_add_u32 s31, s31, s30");
    out.line("s_add_u32 s8, s8, s31");
    out.line("s_addc_u32 s9, s9, 0");
    out.comment(
        "lane l: half h = l / 16 and group g = l mod 16, its eight elements 16 g + 8 h on;",
    );
    out.comment("v3 its bytes in a step of the tile, 512 g + 256 h");
    out.line("v_and_b32 v4, 31, v0");
    out.line("v_lshrrev_b32 v5, 4, v4");
    out.line("v_and_b32 v6, 15, v4");
    out.line("v_lshlrev_b32 v3, 9, v6");
    out.line("v_lshlrev_b32 v7, 8, v5");
    out.line("v_add_u32 v3, v3, v7");
    out.comment("their half n = g / 8 (v7), quarter (g mod 8) / 2 (v1), l mod 32 = 16 (g mod 2) + 8 h (v11)");
    out.line("v_lshrrev_b32 v7, 3, v6");
    out.line("v_and_b32 v1, 7, v6");
    out.line("v_lshrrev_b32 v1, 1, v1");
    out.line("v_and_b32 v9, 1, v6");
    out.line("v_lshlrev_b32 v11, 4, v9");
    out.line("v_lshlrev_b32 v10, 3, v5");
    out.line("v_add_u32 v11, v11, v10");
    out.comment("v2 the low nibbles' first byte, 64 n + l + 32 (quarter mod 2)");
    out.line("v_lshlrev_b32 v2, 6, v7");
    out.line("v_add_u32 v2, v2, v11");
    out.line("v_and_b32 v10, 1, v1");
    out.line("v_lshlrev_b32 v10, 5, v10");
    out.line("v_add_u32 v2, v2, v10");
    out.comment(&format!(
        "v14 the high bits' first byte, {Q6_HIGH_BITS} + 32 n + l"
    ));
    out.line("v_lshlrev_b32 v14, 5, v7");
    out.line("v_add_u32 v14, v14, v11");
    out.line(&format!("v_add_u32 v14, {Q6_HIGH_BITS}, v14"));
    out.comment(&format!(
        "v15 the scale's byte, {Q6_SCALES} + 8 n + (g mod 2) + 2 quarter"
    ));
    out.line("v_lshlrev_b32 v15, 3, v7");
    out.line("v_add_u32 v15, v15, v9");
    out.line("v_lshlrev_b32 v10, 1, v1");
    out.line("v_add_u32 v15, v15, v10");
    out.line(&format!("v_add_u32 v15, {Q6_SCALES}, v15"));
    out.comment("v16..v19 the low nibble of byte k of a word at 8 k + 4 (quarter / 2),");
    out.comment("v20..v23 the high pair at 8 k + 2 quarter");
    out.line("v_lshrrev_b32 v9, 1, v1");
    out.line("v_lshlrev_b32 v9, 2, v9");
    out.line("v_lshlrev_b32 v10, 1, v1");
    for byte in 0..4 {
        out.line(&format!("v_add_u32 v{}, {}, v9", 16 + byte, 8 * byte));
        out.line(&format!("v_add_u32 v{}, {}, v10", 20 + byte, 8 * byte));
    }
    out.line("v_mov_b32 v8, 0");
    out.comment("s32 the step a batch starts at");
    out.line("s_mov_b32 s32, 0");
    // registers a step: activations 4, low bytes 2, high bytes 2, the scale, `d`
    let activations = |step: usize| 26 + 10 * step;
    let lows = |step: usize| 30 + 10 * step;
    let highs = |step: usize| 32 + 10 * step;
    let scale = |step: usize| 34 + 10 * step;
    let block_scale = |step: usize| 35 + 10 * step;
    out.label(".Lbatch");
    for step in 0..BATCH_STEPS {
        out.comment(&format!(
            "step s32 + {step}: its low and high bytes, its scale and d, and its activations"
        ));
        out.line(&format!("s_add_u32 s33, s32, {step}"));
        out.line(&format!("s_mul_i32 s34, s33, {group_step}"));
        out.line("v_add_u32 v9, s34, v2");
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v9, s[10:11]",
            lows(step),
            lows(step) + 1
        ));
        out.line("v_add_u32 v10, s34, v14");
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v10, s[10:11]",
            highs(step),
            highs(step) + 1
        ));
        out.line("v_add_u32 v12, s34, v15");
        out.line(&format!("global_load_u8 v{}, v12, s[10:11]", scale(step)));
        out.line("v_mov_b32 v13, s34");
        out.line(&format!(
            "global_load_u16 v{}, v13, s[10:11] offset:{Q6_BLOCK_SCALE}",
            block_scale(step)
        ));
        out.line(&format!("s_lshl_b32 s35, s33, {TILE_STEP_SHIFT}"));
        out.line("v_add_u32 v24, s35, v3");
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v24, s[8:9]",
            activations(step),
            activations(step) + 3
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for step in 0..BATCH_STEPS {
        out.comment(&format!(
            "step {step}: d * scale, the scale's byte read signed"
        ));
        let (d, sc) = (block_scale(step), scale(step));
        out.line(&format!("v_cvt_f32_f16 v{d}, v{d}"));
        out.line(&format!("v_lshlrev_b32 v{sc}, 24, v{sc}"));
        out.line(&format!("v_ashrrev_i32 v{sc}, 24, v{sc}"));
        out.line(&format!("v_cvt_f32_i32 v{sc}, v{sc}"));
        out.line(&format!("v_mul_f32 v{d}, v{d}, v{sc}"));
        out.comment("each of the eight: q from its nibble and its pair, (d * scale) * (q - 32),");
        out.comment("times the activation widened from half precision, added into the sum");
        for position in 0..8 {
            // the tile holds a lane's eight in the order 0, 2, 1, 3, 4, 6, 5, 7
            let element = tile_order(position);
            let word = element / 4;
            let byte = element % 4;
            out.line(&format!(
                "v_bfe_u32 v11, v{}, v{}, 4",
                lows(step) + word,
                16 + byte
            ));
            out.line(&format!(
                "v_bfe_u32 v25, v{}, v{}, 2",
                highs(step) + word,
                20 + byte
            ));
            out.line("v_lshl_or_b32 v11, v25, 4, v11");
            out.line("v_add_u32 v11, 0xffffffe0, v11");
            out.line("v_cvt_f32_i32 v11, v11");
            out.line(&format!("v_mul_f32 v11, v{d}, v11"));
            let value = activations(step) + position / 2;
            if position % 2 == 0 {
                out.line(&format!("v_cvt_f32_f16 v12, v{value}"));
            } else {
                out.line(&format!("v_lshrrev_b32 v12, 16, v{value}"));
                out.line("v_cvt_f32_f16 v12, v12");
            }
            out.line("v_fmac_f32 v8, v12, v11");
        }
    }
    out.line(&format!("s_add_u32 s32, s32, {BATCH_STEPS}"));
    out.line("s_cmp_lt_u32 s32, s12");
    out.line("s_cbranch_scc1 .Lbatch");
    out.comment("the sum across the wave, over the whole permutation network");
    for step in [
        "quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
        "quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf",
        "row_half_mirror row_mask:0xf bank_mask:0xf",
        "row_mirror row_mask:0xf bank_mask:0xf",
    ] {
        out.line(&format!("v_mov_b32 v12, v8 {step}"));
        out.line("v_add_f32 v8, v8, v12");
    }
    out.line("v_permlanex16_b32 v12, v8, 0, 0");
    out.line("v_add_f32 v8, v8, v12");
    out.comment("lane zero writes the value beside the candidate, and over its logit when asked");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v4");
    out.line("s_and_saveexec_b32 s36, vcc_lo");
    out.line("v_mov_b32 v13, s23");
    out.line("global_store_dword v13, v8, s[4:5]");
    out.line("s_cmp_eq_u64 s[16:17], 0");
    out.line("s_cbranch_scc1 .Ldone");
    out.line("s_mul_i32 s37, s22, s18");
    out.line("s_lshl_b32 s38, s28, 2");
    out.line("s_add_u32 s37, s37, s38");
    out.line("v_mov_b32 v13, s37");
    out.line("global_store_dword v13, v8, s[16:17]");
    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mov_b32 exec_lo, s36");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::{
        ACTIVATION_ARGUMENT, CANDIDATE_SHIFT_ARGUMENT, INDICES_ARGUMENT, Q6_BLOCK_BYTES,
        Q6_INTERLEAVE, SCATTER_ARGUMENT, SCATTER_STRIDE_ARGUMENT, SLICE_ARGUMENT, STEPS_ARGUMENT,
        THREADS, VALUES_ARGUMENT, WEIGHTS_ARGUMENT, tile_order,
    };
    use crate::kernels::lane::f16_to_f32;
    use crate::kernels::wave::Grid;
    use tenta_quant::{
        BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry, RegisteredSemanticRef,
        ScalarByteOrder, decode_block, standard_alias,
    };

    fn put(memory: &mut [u8], at: usize, bytes: &[u8]) {
        memory[at..at + bytes.len()].copy_from_slice(bytes);
    }

    fn word(memory: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(memory[at..at + 4].try_into().expect("four bytes"))
    }

    /// **The rerank's sum, restated**: lane `l` adds its eight elements `16 (l mod 16) + 8 (l / 16)`
    /// on of every step, in the tile's order (`tile_order`), by one fused multiply-add each
    /// (`act * weight + sum`), and the lanes are folded as the permutation network folds them for lane
    /// zero.
    fn lane_sum(weights: &[f32], activations: &[f32]) -> f32 {
        let mut lanes = [0.0_f32; 32];
        for (lane, sum) in lanes.iter_mut().enumerate() {
            let first = 16 * (lane % 16) + 8 * (lane / 16);
            for step in 0..weights.len() / 256 {
                for position in 0..8 {
                    let at = 256 * step + first + tile_order(position);
                    *sum = activations[at].mul_add(weights[at], *sum);
                }
            }
        }
        let fold = |lanes: [f32; 32], partner: fn(usize) -> usize| {
            std::array::from_fn::<f32, 32, _>(|lane| lanes[lane] + lanes[partner(lane)])
        };
        let lanes = fold(lanes, |lane| lane ^ 1);
        let lanes = fold(lanes, |lane| lane ^ 2);
        let lanes = fold(lanes, |lane| (lane & !7) | (7 - (lane & 7)));
        let lanes = fold(lanes, |lane| (lane & !15) | (15 - (lane & 15)));
        lanes[0] + lanes[16]
    }

    /// **The `Q6_K` rerank, run on the wave interpreter, answers every candidate the registry's
    /// decode of its row dotted with its activation row in the rerank's order, bit for bit**
    /// (TF-P02-104, DSpine over a quantized head): a head of 64 rows (two interleaved groups) of
    /// eight steps (two batches of loads), eighteen activation rows over two token tiles, two slices
    /// of sixteen candidates a row read slice-local, every value written beside its candidate and over
    /// its logit in a scattered row of logits.
    ///
    /// **Mutation caught:** the high pair shifted by `quarter` instead of `2 quarter`, the scale read
    /// unsigned or from the wrong quarter, the nibble of the wrong half, `d * (scale * q)` instead of
    /// `(d * scale) * q`, a step taken as a block rather than a group, the activation's lanes paired
    /// with other elements, or a lane fold out of order: a value differs and this fails.
    #[test]
    fn the_q6_rerank_is_the_registrys_row_dotted_in_the_reranks_order() {
        let (rows, steps, tokens, slices) = (64_usize, 8_usize, 18_usize, 2_usize);
        let columns = steps * 256;
        let slice = rows / slices;
        let per_row = slices * 16;
        let candidates = tokens * per_row;
        let (head, tile, ids, values, logits) =
            (0x1_0000_usize, 0x4_0000, 0x6_0000, 0x7_0000, 0x8_0000);
        let size = logits + tokens * rows * 4 + 4096;
        let mut memory = vec![0_u8; size];
        let mut seed = 0x2545_f491_u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let head_bytes = rows * steps * Q6_BLOCK_BYTES;
        for byte in &mut memory[head..head + head_bytes] {
            *byte = next() as u8;
        }
        // every block's `d` a finite normal half near 2^-6, its sign either way
        for block in 0..head_bytes / Q6_BLOCK_BYTES {
            let at = head + block * Q6_BLOCK_BYTES + 208;
            let d = 0x2400_u16 | (next() as u16 & 0x83ff);
            put(&mut memory, at, &d.to_le_bytes());
        }
        // the activation tile: halves of magnitude in [1/4, 8), token t of step s and element e at
        // ((t / 16) steps + s) 8192 + (e mod 256 / 16) 512 + (e mod 16 / 8) 256 + (t mod 16) 16
        // + 2 tile_order(e mod 8) (the backend's `reference_half_activation_tile`)
        let mut activations = vec![vec![0.0_f32; columns]; tokens];
        for (token, row) in activations.iter_mut().enumerate() {
            for (element, value) in row.iter_mut().enumerate() {
                let bits = (next() as u16 & 0x83ff) | ((13 + (next() % 5) as u16) << 10);
                *value = f16_to_f32(bits);
                let (step, inner) = (element / 256, element % 256);
                let at = tile
                    + ((token / 16) * steps + step) * 8192
                    + (inner / 16) * 512
                    + ((inner % 16) / 8) * 256
                    + (token % 16) * 16
                    + 2 * tile_order(inner % 8);
                put(&mut memory, at, &bits.to_le_bytes());
            }
        }
        let mut chosen = vec![0_u32; candidates];
        for (at, id) in chosen.iter_mut().enumerate() {
            *id = next() % slice as u32;
            put(&mut memory, ids + 4 * at, &id.to_le_bytes());
        }
        for (offset, value) in [
            (VALUES_ARGUMENT, values as u64),
            (INDICES_ARGUMENT, ids as u64),
            (ACTIVATION_ARGUMENT, tile as u64),
            (WEIGHTS_ARGUMENT, head as u64),
            (SLICE_ARGUMENT, slice as u64),
            (SCATTER_ARGUMENT, logits as u64),
            (SCATTER_STRIDE_ARGUMENT, (rows * 4) as u64),
        ] {
            put(&mut memory, offset, &value.to_le_bytes());
        }
        put(&mut memory, STEPS_ARGUMENT, &(steps as u32).to_le_bytes());
        put(
            &mut memory,
            CANDIDATE_SHIFT_ARGUMENT,
            &per_row.trailing_zeros().to_le_bytes(),
        );
        let mut grid = Grid::new(memory);
        grid.dispatch(
            &super::write_q6(),
            THREADS,
            (candidates / (THREADS / 32)) as u32,
            0,
        );

        let registry = NumericRegistry::with_standard_formats().expect("the registry");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-q6-k").expect("the Q6_K alias"))
                .expect("the Q6_K body"),
        )
        .expect("the Q6_K reference");
        let decoded = |row: usize| -> Vec<f32> {
            let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                blocks: steps as u64,
                input_bytes: (steps * Q6_BLOCK_BYTES) as u64,
                output_elements: columns as u64,
            });
            let mut out = Vec::with_capacity(columns);
            for step in 0..steps {
                let at = head
                    + (row / Q6_INTERLEAVE) * steps * Q6_INTERLEAVE * Q6_BLOCK_BYTES
                    + step * Q6_INTERLEAVE * Q6_BLOCK_BYTES
                    + (row % Q6_INTERLEAVE) * Q6_BLOCK_BYTES;
                let mut words = [0_u32; 256];
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: &grid.memory[at..at + Q6_BLOCK_BYTES],
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    },
                    &mut words,
                    &mut budget,
                )
                .expect("a Q6_K block");
                out.extend(words.iter().map(|bits| f32::from_bits(*bits)));
            }
            out
        };
        for (candidate, id) in chosen.iter().enumerate() {
            let token = candidate / per_row;
            let row = (candidate % per_row) / 16 * slice + *id as usize;
            let expected = lane_sum(&decoded(row), &activations[token]);
            assert!(
                expected.is_finite() && expected != 0.0,
                "a meaningful value"
            );
            let got = word(&grid.memory, values + 4 * candidate);
            assert_eq!(
                got,
                expected.to_bits(),
                "candidate {candidate} (token {token}, row {row}): {} against {expected}",
                f32::from_bits(got)
            );
            let scattered = word(&grid.memory, logits + 4 * (token * rows + row));
            assert_eq!(
                scattered,
                expected.to_bits(),
                "candidate {candidate} scattered"
            );
        }
    }
}
