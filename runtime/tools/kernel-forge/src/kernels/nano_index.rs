// =============================================================================
// File: nano_index.rs
// Description: One gfx1201 wave scores a visible row of the Nano sparse index.
// Example: kernel-forge nano-index backends/amd/asm/nano_index_gfx1201_v1.s
// =============================================================================
use crate::asm::Source;

pub fn write() -> String {
    let mut out = Source::new(
        "nano_index_gfx1201_v1.s",
        "Four signed query weights over one normalized Nano index row.",
    );
    out.comment("index keys, queries, weights, scores. One visible row per wave.");
    for line in [
        "s_load_dwordx8 s[4:11], s[0:1], 0x0",
        "s_mov_b32 s12, ttmp9",
        "s_lshl_b32 s13, s12, 7",
        "s_lshl_b32 s14, s12, 2",
        "s_mov_b32 s24, 0x76543210",
        "s_mov_b32 s25, 0xfedcba98",
        "v_lshlrev_b32 v1, 2, v0",
        "v_add_u32 v1, s13, v1",
        "v_lshlrev_b32 v2, 4, v0",
        "v_mov_b32 v3, s14",
        "v_mov_b32 v4, 0",
        "s_waitcnt lgkmcnt(0)",
        "global_load_dword v5, v1, s[4:5]",
        "s_load_dwordx4 s[16:19], s[8:9], 0x0",
        "s_waitcnt vmcnt(0)",
        "v_cvt_pk_f32_fp8 v[8:9], v5 op_sel:[0,0]",
        "v_cvt_pk_f32_fp8 v[10:11], v5 op_sel:[1,0]",
        "s_waitcnt lgkmcnt(0)",
    ] {
        out.line(line);
    }
    for h in 0..4 {
        out.line("global_load_dwordx4 v[12:15], v2, s[6:7]");
        out.line(&format!("v_mov_b32 v6, s{}", 16 + h));
        out.line("v_mul_f32 v6, 0x3d3504f3, v6");
        out.line("s_waitcnt vmcnt(0)");
        out.line("v_mul_f32 v18, v8, v12");
        for j in 9..12 {
            out.line(&format!("v_fma_f32 v18, v{j}, v{}, v18", j + 4));
        }
        out.line("v_permlanex16_b32 v19, v18, s24, s25");
        out.line("v_add_f32 v18, v19, v18");
        for mask in [8, 4, 2, 1] {
            out.line(&format!(
                "v_add_f32_dpp v18, v18, v18 row_xmask:{mask} row_mask:0xf bank_mask:0xf"
            ));
        }
        out.line("v_cmp_class_f32 vcc_lo, v18, 0x207");
        out.line("v_max_f32 v18, 0, v18");
        out.line("v_mov_b32 v7, 0x7fc00000");
        out.line("v_cndmask_b32 v18, v18, v7, vcc_lo");
        out.line("v_fma_f32 v4, v18, v6, v4");
        if h < 3 {
            out.line("v_add_u32 v2, 512, v2");
        }
    }
    out.line("s_mov_b32 exec_lo, 1");
    out.line("global_store_dword v3, v4, s[10:11]");
    out.line("s_wait_storecnt 0x0");
    out.line("s_endpgm");
    out.finish()
}
