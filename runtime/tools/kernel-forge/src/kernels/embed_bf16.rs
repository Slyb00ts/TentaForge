// =============================================================================
// File: embed_bf16.rs
// Description: The embedding lookup over a resident BF16 table (ADR-0016 amendment of 2026-10-16): one workgroup per token widens that token's row of the interleaved BF16 step layout into the single-precision hidden state, exactly.
// Example: kernel-forge embed-gather-bf16 backends/amd/asm/embed_gather_bf16_gfx1201_v1.s
// =============================================================================

//! **The resident BF16 step** (`tenta_execution_artifact::relay_bf16_step`) holds a row's 256 values
//! of a step with element `e` at byte `256h + 16g + 2·o(i)`, `g = e / 16`, `h = (e / 8) mod 2`,
//! `i = e mod 8` and `o` the half-precision lane order `0, 2, 1, 3, 4, 6, 5, 7`, which swaps the two
//! low bits of `i`. Rows are interleaved in groups of thirty-two, so a row's step `s` sits at
//! `(row / 32) · steps · 32 · 512 + s · 32 · 512 + (row mod 32) · 512`. **Exact**: a BF16 value is
//! the single whose high half it is.

use crate::asm::Source;

/// Bytes one resident BF16 step of one row occupies.
pub const STEP_BYTES: usize = 512;

pub fn write() -> String {
    let mut out = Source::new(
        "embed_gather_bf16_gfx1201_v1.s",
        "Project-owned gfx1201 embedding lookup over a resident BF16 table: one workgroup per token widens that token's row of the interleaved BF16 step layout into the single-precision hidden state, exactly. The hidden width is the step count the host passes.",
    );
    let group_step = super::embed_q8::INTERLEAVE * STEP_BYTES;
    out.comment("s[4:5] hidden state out, s[6:7] table, s[8:9] token ids, s12 steps a row");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[8:9], s[0:1], 0x10");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("this workgroup's token, and where its row of the hidden state begins");
    out.line("s_mov_b32 s13, ttmp9");
    out.line("s_lshl_b32 s14, s13, 2");
    out.line("v_mov_b32 v1, s14");
    out.line("global_load_dword v2, v1, s[8:9]");
    out.line(&format!("s_mul_i32 s15, s12, {group_step}"));
    out.line("s_lshl_b32 s16, s12, 10");
    out.line("s_mul_i32 s17, s13, s16");
    out.line("v_lshlrev_b32 v3, 2, v0");
    out.line("v_add_u32 v3, s17, v3");
    out.comment("where this thread's element e = v0 sits inside a step: 256h + 16g + 2 o(e mod 8)");
    out.line("v_lshrrev_b32 v4, 3, v0");
    out.line("v_and_b32 v4, 1, v4");
    out.line("v_lshlrev_b32 v4, 8, v4");
    out.line("v_lshrrev_b32 v5, 4, v0");
    out.line("v_lshlrev_b32 v5, 4, v5");
    out.line("v_add_u32 v4, v4, v5");
    out.comment("o(i): bit 2 kept, bits 0 and 1 swapped");
    out.line("v_and_b32 v5, 4, v0");
    out.line("v_and_b32 v6, 1, v0");
    out.line("v_lshlrev_b32 v6, 1, v6");
    out.line("v_or_b32 v5, v5, v6");
    out.line("v_bfe_u32 v6, v0, 1, 1");
    out.line("v_or_b32 v5, v5, v6");
    out.line("v_lshlrev_b32 v5, 1, v5");
    out.line("v_add_u32 v4, v4, v5");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the token's row: its group of thirty-two, then its place in the group");
    out.line("v_lshrrev_b32 v6, 5, v2");
    out.line("v_mul_lo_u32 v6, s15, v6");
    out.line("v_and_b32 v7, 31, v2");
    out.line(&format!("v_mul_u32_u24 v7, {STEP_BYTES}, v7"));
    out.line("v_add_u32 v6, v6, v7");
    out.line("v_add_u32 v8, v6, v4");
    out.line("s_mov_b32 s18, 0");
    out.label(".Lstep");
    out.line("global_load_u16 v10, v8, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_lshlrev_b32 v10, 16, v10");
    out.line("global_store_dword v3, v10, s[4:5]");
    out.line(&format!("v_add_u32 v8, {group_step}, v8"));
    out.line("v_add_u32 v3, 0x400, v3");
    out.line("s_add_u32 s18, s18, 1");
    out.line("s_cmp_lt_u32 s18, s12");
    out.line("s_cbranch_scc1 .Lstep");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
