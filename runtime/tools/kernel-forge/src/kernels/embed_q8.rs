// =============================================================================
// File: embed_q8.rs
// Description: The embedding lookup over a resident Q8_0 table: one workgroup per token expands that token's row of the interleaved Q8_0 step layout straight into the single-precision hidden state.
// Example: kernel-forge embed-gather-q8 backends/amd/asm/embed_gather_q8_gfx1201_v1.s
// =============================================================================

//! **Why a second gather.** `embed_gather` reads a row-major `Q4_K` table, which is what
//! `qwen38-27b` and both Bieliks store. `qwen36-27b-NVFP4` stores its embedding as `Q8_0`, and the
//! resident `Q8_0` layout (ADR-0016 code 6) is the one every `Q8_0` plane of the mixed engine uses:
//! rows interleaved in groups of thirty-two, each 256-element step eight half-precision scales then
//! the 256 values XOR-biased by `0x80`. A row's step `s` therefore sits at
//! `(row / 32) · steps · 32 · 272 + s · 32 · 272 + (row % 32) · 272`.
//!
//! **Exact.** A half-precision scale has eleven significant bits and a `Q8_0` value eight, so their
//! product is exact in single precision — the same number GGML's `get_rows` writes.

use crate::asm::Source;

/// Bytes one resident `Q8_0` step of one row occupies: eight scales, then 256 values.
pub const STEP_BYTES: usize = 16 + 256;

/// Rows an interleaved group holds: ADR-0016's thirty-two, bound to the backend's own
/// `INTERLEAVE` by `kernel-forge --check` through `host_constants()`.
pub const INTERLEAVE: usize = 32;

pub fn write() -> String {
    let mut out = Source::new(
        "embed_gather_q8_gfx1201_v1.s",
        "Project-owned gfx1201 embedding lookup over a resident Q8_0 table: one workgroup per token expands that token's row of the interleaved Q8_0 step layout into the single-precision hidden state. The hidden width is the step count the host passes.",
    );
    let group_step = INTERLEAVE * STEP_BYTES;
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
    out.comment("this thread's scale (one per thirty-two values) and value inside a step");
    out.line("v_lshrrev_b32 v4, 5, v0");
    out.line("v_lshlrev_b32 v4, 1, v4");
    out.line("v_add_u32 v5, 16, v0");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the token's row: its group of thirty-two, then its place in the group");
    out.line("v_lshrrev_b32 v6, 5, v2");
    out.line("v_mul_lo_u32 v6, s15, v6");
    out.line("v_and_b32 v7, 31, v2");
    out.line(&format!("v_mul_u32_u24 v7, {STEP_BYTES}, v7"));
    out.line("v_add_u32 v6, v6, v7");
    out.line("v_add_u32 v8, v6, v4");
    out.line("v_add_u32 v9, v6, v5");
    out.line("s_mov_b32 s18, 0");
    out.label(".Lstep");
    out.line("global_load_u16 v10, v8, s[6:7]");
    out.line("global_load_ubyte v11, v9, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_cvt_f32_f16 v10, v10");
    out.comment("the stored byte is the value XOR 0x80, so the value is the byte less 128");
    out.line("v_add_u32 v11, 0xffffff80, v11");
    out.line("v_cvt_f32_i32 v11, v11");
    out.line("v_mul_f32 v10, v10, v11");
    out.line("global_store_dword v3, v10, s[4:5]");
    out.line(&format!("v_add_u32 v8, {group_step}, v8"));
    out.line(&format!("v_add_u32 v9, {group_step}, v9"));
    out.line("v_add_u32 v3, 0x400, v3");
    out.line("s_add_u32 s18, s18, 1");
    out.line("s_cmp_lt_u32 s18, s12");
    out.line("s_cbranch_scc1 .Lstep");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
