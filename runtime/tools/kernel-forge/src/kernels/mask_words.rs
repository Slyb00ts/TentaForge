// =============================================================================
// File: mask_words.rs
// Description: The words a draft never proposes written out of a drafter head's logits: row r of the grid, each listed word inside the row's vocabulary set to negative infinity unless it holds a NaN, so the row's greedy pick never takes it (ADR-0016 amendment of 2026-12-16; the NaN kept since ABI 85's review).
// Example: kernel-forge mask-words backends/amd/asm/f32_mask_words_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

/// Threads of a workgroup: one wave strides the list, a word a lane.
pub const THREADS: usize = 32;

/// **`F32MaskWords`**: workgroup `r` is row `r` of `[rows][vocabulary]` `f32` logits; for each of the `count` words of
/// the list, a word below `vocabulary` has the row's element at it set to negative infinity unless it holds a NaN (which
/// stays, so the row's pick names no token, as on every road), a word past it is left alone. NVIDIA's
/// `dflash_mask_words_f32` over a whole row (its window from zero), the same bits: an element is the head's or negative
/// infinity, and the pick after it is the row's ordinary greedy pick.
///
/// Arguments: `0x00` the logits, `0x08` the words (`u32`, ascending), `0x10` count, `0x14` the vocabulary (a row's
/// elements). A row's last byte stays below 4 GiB (the host's bound at the dispatch).
pub fn write() -> String {
    let mut out = Source::new(
        "f32_mask_words_gfx1201_v1.s",
        "Project-owned gfx1201 drafter head mask: one wave a row of f32 logits, each word of a list inside the row's vocabulary set to negative infinity unless it holds a NaN, so the row's greedy pick never takes a word a draft never proposes.",
    );
    out.comment("s[4:5] the logits, s[6:7] the words, s8 count, s9 the vocabulary");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[8:9], s[0:1], 0x10");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("this workgroup's row starts at row times the vocabulary's elements");
    out.line("s_mul_i32 s10, ttmp9, s9");
    out.line("v_mov_b32 v1, v0");
    out.line("v_mov_b32 v5, 0xff800000");
    out.label(".Lword");
    out.comment("a lane past the list leaves the walk for good");
    out.line("v_cmp_gt_u32_e32 vcc_lo, s8, v1");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("a word past the vocabulary is no element of the row");
    out.line("v_cmp_gt_u32_e32 vcc_lo, s9, v3");
    out.line("s_and_saveexec_b32 s13, vcc_lo");
    out.line("v_add_u32 v4, s10, v3");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.comment("a NaN stays a NaN: the row's pick then names no token, as on every road");
    out.line("global_load_dword v6, v4, s[4:5]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_cmp_o_f32_e32 vcc_lo, v6, v6");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("global_store_dword v4, v5, s[4:5]");
    out.line("s_mov_b32 exec_lo, s13");
    out.line(&format!("v_add_u32 v1, {THREADS}, v1"));
    out.line("s_branch .Lword");
    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
