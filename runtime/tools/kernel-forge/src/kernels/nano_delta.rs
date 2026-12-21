// =============================================================================
// File: nano_delta.rs
// Description: A wave updates one Nano GDP value row across consecutive tokens.
// Example: kernel-forge nano-delta backends/amd/asm/nano_delta_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

pub fn write() -> String {
    let mut out = Source::new(
        "nano_delta_gfx1201_v1.s",
        "Nano GDP. One wave per local head and value. The state row stays in registers across the entire pass.",
    );
    out.comment("mixed, rates, state, output, local heads, tokens");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_lshr_b32 s15, s14, 6");
    out.line("s_lshl_b32 s16, s14, 9");
    out.line("s_lshl_b32 s17, s15, 9");
    out.line("v_lshlrev_b32 v1, 4, v0");
    out.line("v_add_u32 v5, s16, v1");
    out.line("v_add_u32 v1, s17, v1");
    out.line("s_lshl_b32 s16, s14, 2");
    out.line("s_lshl_b32 s17, s15, 2");
    out.line("v_mov_b32 v6, s16");
    out.line("v_mov_b32 v7, s17");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_cmp_eq_u32 s13, 0");
    out.line("s_cbranch_scc1 .Ldone");
    out.line("s_cmp_ge_u32 s15, s12");
    out.line("s_cbranch_scc1 .Ldone");
    out.line("s_cmp_gt_u32 s12, 24");
    out.line("s_cbranch_scc1 .Ldone");
    out.line("global_load_dwordx4 v[8:11], v5, s[8:9]");
    out.line("s_lshl_b32 s18, s12, 9");
    out.line("s_lshl_b32 s19, s12, 8");
    out.line("s_lshl_b32 s20, s12, 2");
    out.line("s_lshl_b32 s21, s12, 11");
    out.line("s_mul_i32 s22, s12, 2816");
    out.line("s_lshl_b32 s23, s12, 4");
    out.line("s_mov_b32 s24, 0x76543210");
    out.line("s_mov_b32 s25, 0xfedcba98");
    out.label(".Ltoken");
    out.line("global_load_dword v17, v7, s[6:7]");
    out.line("v_mov_b32 v2, v1");
    out.line("v_add_u32 v3, s21, v6");
    out.line("v_mov_b32 v4, v7");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_f32 v17, 0x3fb8aa3b, v17");
    out.line("v_exp_f32 v17, v17");
    for i in 8..12 {
        out.line(&format!("v_mul_f32 v{i}, v17, v{i}"));
    }
    for i in 0..3 {
        out.line("v_add_u32 v2, s18, v2");
        out.line("v_add_u32 v4, s20, v4");
        if i != 0 {
            out.line("v_add_u32 v3, s19, v3");
        }
        out.line("global_load_dwordx4 v[12:15], v2, s[4:5]");
        out.line("global_load_dword v16, v3, s[4:5]");
        out.line("global_load_dword v17, v4, s[6:7]");
        inner(&mut out);
        out.line("v_sub_f32 v16, v16, v18");
        out.line("v_mul_f32 v16, v17, v16");
        for j in 8..12 {
            out.line(&format!("v_fma_f32 v{j}, v16, v{}, v{j}", j + 4));
        }
    }
    out.line("global_load_dwordx4 v[12:15], v1, s[4:5]");
    inner(&mut out);
    out.line("v_mul_f32 v18, 0x3db504f3, v18");
    out.line("s_mov_b32 exec_lo, 1");
    out.line("global_store_dword v6, v18, s[10:11]");
    out.line("s_mov_b32 exec_lo, -1");
    for (lo, step) in [(4, 22), (6, 23), (10, 19)] {
        out.line(&format!("s_add_u32 s{lo}, s{lo}, s{step}"));
        out.line(&format!("s_addc_u32 s{0}, s{0}, 0", lo + 1));
    }
    out.line("s_sub_u32 s13, s13, 1");
    out.line("s_cmp_lg_u32 s13, 0");
    out.line("s_cbranch_scc1 .Ltoken");
    out.line("global_store_dwordx4 v5, v[8:11], s[8:9]");
    out.line("s_wait_storecnt 0x0");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

fn inner(out: &mut Source) {
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_f32 v18, v8, v12");
    for j in 9..12 {
        out.line(&format!("v_fma_f32 v18, v{j}, v{}, v18", j + 4));
    }
    for mask in [8, 4, 2, 1] {
        out.line(&format!(
            "v_add_f32_dpp v18, v18, v18 row_xmask:{mask} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.line("v_permlanex16_b32 v19, v18, s24, s25");
    out.line("v_add_f32 v18, v19, v18");
}
