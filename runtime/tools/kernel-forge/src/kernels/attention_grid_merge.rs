// =============================================================================
// File: attention_grid_merge.rs
// Description: The merge of a tensor-parallel grid's sequence slices (ADR-0049 slice S24-8): every slice of a key-head group attends the group's query heads over its own blocks of the cache and leaves, for each row and head, its unnormalized accumulator, its running maximum and its total; the card that projects a head folds that head's records of every slice in slice order — the largest maximum, then each slice's total and accumulator weighed against it and summed — and stores the attended row as one card would.
// Example: kernel-forge attention-grid-merge backends/amd/asm/attention_grid_merge_gfx1201_v1.s
// =============================================================================

//! **The arguments.** `0x00` the attended rows this card's heads are stored into (`[row][head][256]`
//! single precision, compact over the heads it projects); `0x08..0x48` up to eight sources, slice
//! order, each the first record of this card's heads in that slice's records (`[head][row][260]`:
//! 256 accumulator elements, the maximum, the total and two of padding — `attention_flash_wide::
//! GRID_RECORD`); `0x48` the slices, `0x4c` the rows, `0x50` this card's heads, `0x54` the factor
//! a difference of maxima is multiplied by before the base-two exponential (`log2 e` for the prompt
//! program's records, whose maxima are natural; one for the decode program's, whose scores already
//! carry `log2 e`). One workgroup of one wave a row and head, eight elements a lane.
//!
//! **The fold is the slice fold of the wide decode attention** (`recurrence::attention_wide_fold`),
//! the same instructions in the same order over slices instead of workgroups: the maximum clamped
//! to the largest finite negative (a slice holding no position starts from minus infinity), each
//! weight `2^((m − M)·factor)`, the total and the accumulator multiply-added, then one reciprocal
//! and a multiply. So one slice merged is the whole program's answer bit for bit — its maximum is
//! the largest, its weight exactly one — which is what `qwen38-ops` holds the slice programs to; past
//! one slice the order of the roundings is the grid's own, reproducible per topology.

use crate::asm::Source;

/// Sources one merge reads at most: the slices of a key-head group the backend runs (a span is at
/// most eight devices, so at most eight slices).
pub const MERGE_SOURCES: usize = 8;

/// Bytes of one record: 260 single-precision elements.
const RECORD_BYTES: usize = 260 * 4;

pub fn write() -> String {
    let mut out = Source::new(
        "attention_grid_merge_gfx1201_v1.s",
        "Project-owned gfx1201 merge of a tensor-parallel grid's sequence slices (ADR-0049 S24-8): one wave a row and head folds that head's partial softmax records of every slice in slice order - the largest maximum, each slice's total and accumulator weighed by two to the power of its maximum's distance from it, one reciprocal - and stores the attended row compact over the heads the card projects.",
    );
    out.comment("s[4:5] attended rows, s[8:23] the sources, s24 slices, s25 rows, s26 heads,");
    out.comment("s27 the factor of a difference of maxima");
    out.line("s_load_dwordx2 s[4:5], s[0:1], 0x0");
    out.line("s_load_dwordx16 s[8:23], s[0:1], 0x8");
    out.line("s_load_dwordx4 s[24:27], s[0:1], 0x48");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("the record this wave folds: head * rows + row, in every source alike");
    out.line("s_mov_b32 s28, ttmp9");
    out.divide("s28", "s25", 5, 6, 4);
    out.line("v_readfirstlane_b32 s29, v5");
    out.line("v_readfirstlane_b32 s30, v6");
    out.line(&format!("s_mul_i32 s31, s28, {RECORD_BYTES}"));
    out.comment("this lane's eight elements, and the record's maximum and total");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshlrev_b32 v2, 5, v1");
    out.line("v_add_u32 v3, s31, v2");
    out.line("v_mov_b32 v4, s31");
    out.line("v_add_u32 v4, 1024, v4");
    out.comment("the largest maximum of the slices");
    out.line("v_mov_b32 v10, 0xff800000");
    for source in 0..MERGE_SOURCES {
        let base = 8 + 2 * source;
        out.line(&format!("s_cmp_le_u32 s24, {source}"));
        out.line("s_cbranch_scc1 .Lmaximum");
        out.line(&format!(
            "global_load_dwordx2 v[12:13], v4, s[{base}:{}]",
            base + 1
        ));
        out.line("s_waitcnt vmcnt(0)");
        out.line("v_max_f32 v10, v10, v12");
    }
    out.label(".Lmaximum");
    out.comment(
        "**A slice can be empty**, and then it holds minus infinity or the largest finite negative;",
    );
    out.comment("clamped as the wide fold clamps, every real maximum is untouched.");
    out.line("v_max_f32 v10, v10, 0xff7fffff");
    out.line("v_mov_b32 v11, 0");
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{}, 0", 16 + index));
    }
    for source in 0..MERGE_SOURCES {
        let base = 8 + 2 * source;
        out.line(&format!("s_cmp_le_u32 s24, {source}"));
        out.line("s_cbranch_scc1 .Lfolded");
        out.line(&format!(
            "global_load_dwordx2 v[12:13], v4, s[{base}:{}]",
            base + 1
        ));
        out.line(&format!(
            "global_load_dwordx4 v[24:27], v3, s[{base}:{}]",
            base + 1
        ));
        out.line(&format!(
            "global_load_dwordx4 v[28:31], v3, s[{base}:{}] offset:16",
            base + 1
        ));
        out.line("s_waitcnt vmcnt(0)");
        out.line("v_sub_f32 v14, v12, v10");
        out.line("v_mul_f32 v14, s27, v14");
        out.line("v_exp_f32 v14, v14");
        out.line("s_nop 1");
        out.line("v_fmac_f32 v11, v14, v13");
        for index in 0..8 {
            out.line(&format!("v_fmac_f32 v{}, v14, v{}", 16 + index, 24 + index));
        }
    }
    out.label(".Lfolded");
    out.line("v_rcp_f32 v11, v11");
    out.line("s_nop 1");
    for index in 0..8 {
        out.line(&format!("v_mul_f32 v{0}, v11, v{0}", 16 + index));
    }
    out.comment("the attended row: (row * heads + head) * 256 elements");
    out.line("s_mul_i32 s32, s30, s26");
    out.line("s_add_u32 s32, s32, s29");
    out.line("s_lshl_b32 s32, s32, 10");
    out.line("v_add_u32 v5, s32, v2");
    out.line("global_store_dwordx4 v5, v[16:19], s[4:5]");
    out.line("global_store_dwordx4 v5, v[20:23], s[4:5] offset:16");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
