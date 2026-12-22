// =============================================================================
// File: nano_partial.rs
// Description: Local Nano attention summaries for target and prediction planes.
// Example: kernel-forge nano-partial backends/amd/asm/nano_partial_gfx1201_v1.s
// =============================================================================
use crate::asm::Source;

fn load(s: &mut Source, pair: usize, label: &str) {
    s.line("s_cmp_eq_u32 s16, 0");
    s.line(&format!("s_cbranch_scc1 .Lbyte{label}"));
    s.line(&format!(
        "global_load_dwordx4 v[32:35], v2, s[{pair}:{}]",
        pair + 1
    ));
    s.line("s_wait_loadcnt 0x0");
    for i in 0..4 {
        s.line(&format!("v_cvt_f32_f16_e32 v{}, v{}", 24 + 2 * i, 32 + i));
        s.line(&format!("v_lshrrev_b32 v{}, 16, v{}", 32 + i, 32 + i));
        s.line(&format!("v_cvt_f32_f16_e32 v{}, v{}", 25 + 2 * i, 32 + i));
    }
    s.line(&format!("s_branch .Ldone{label}"));
    s.label(&format!(".Lbyte{label}"));
    s.line(&format!(
        "global_load_dwordx2 v[32:33], v2, s[{pair}:{}]",
        pair + 1
    ));
    s.line("s_wait_loadcnt 0x0");
    for i in 0..4 {
        s.line(&format!(
            "v_cvt_pk_f32_fp8 v[{}:{}], v{} op_sel:[{},0]",
            24 + 2 * i,
            25 + 2 * i,
            32 + i / 2,
            i % 2
        ));
    }
    s.label(&format!(".Ldone{label}"));
}

pub fn write() -> String {
    let mut s = Source::new(
        "nano_partial_gfx1201_v1.s",
        "Nano signed KV, one wave per head and 32 selected rows.",
    );
    s.comment("Keys, values, queries, indices, output, count, capacity, half, reserved.");
    for l in [
        "s_load_dwordx8 s[4:11], s[0:1], 0x0",
        "s_load_dwordx4 s[12:15], s[0:1], 0x20",
        "s_load_dwordx2 s[16:17], s[0:1], 0x30",
        "s_mov_b32 s18, ttmp9",
        "s_and_b32 s19, s18, 15",
        "s_lshl_b32 s19, s19, 10",
        "s_lshr_b32 s20, s18, 4",
        "s_lshl_b32 s20, s20, 7",
        "s_mul_i32 s21, s18, 1032",
        "s_mov_b32 s24, 0x76543210",
        "s_mov_b32 s25, 0xfedcba98",
        "v_lshlrev_b32 v1, 5, v0",
        "v_add_u32 v3, s21, v1",
        "v_add_u32 v1, s19, v1",
        "s_wait_kmcnt 0x0",
        "global_load_dwordx4 v[4:7], v1, s[8:9]",
        "global_load_dwordx4 v[8:11], v1, s[8:9] offset:16",
        "s_lshl_b32 s14, s14, 2",
        "s_add_u32 s22, s20, 128",
        "s_min_u32 s22, s22, s14",
        "s_add_u32 s26, s16, 3",
        "v_mov_b32 v20, 0xff7fffff",
        "v_mov_b32 v21, 0",
    ] {
        s.line(l);
    }
    for i in 12..20 {
        s.line(&format!("v_mov_b32 v{i}, 0"));
    }
    s.line("s_wait_loadcnt 0x0");
    s.label(".Lnext");
    for l in [
        "s_load_dword s23, s[10:11], s20",
        "s_wait_kmcnt 0x0",
        "s_cmp_ge_u32 s23, s15",
        "s_cbranch_scc1 .Linvalid",
        "s_lshl_b32 s23, s23, 5",
        "v_add_u32 v2, s23, v0",
        "v_lshlrev_b32 v2, s26, v2",
    ] {
        s.line(l);
    }
    load(&mut s, 4, "k");
    s.line("v_mul_f32 v22, v4, v24");
    for i in 1..8 {
        s.line(&format!("v_fma_f32 v22, v{}, v{}, v22", 4 + i, 24 + i));
    }
    s.line("v_permlanex16_b32 v23, v22, s24, s25");
    s.line("v_add_f32 v22, v23, v22");
    for mask in [8, 4, 2, 1] {
        s.line(&format!(
            "v_add_f32_dpp v22, v22, v22 row_xmask:{mask} row_mask:0xf bank_mask:0xf"
        ));
    }
    for l in [
        "v_mul_f32 v22, 0x3d800000, v22",
        "v_cmp_class_f32 vcc_lo, v22, 0x207",
        "s_cbranch_vccnz .Linvalid",
        "v_max_f32 v23, v20, v22",
        "v_sub_f32 v1, v20, v23",
        "v_sub_f32 v22, v22, v23",
        "v_mov_b32 v20, v23",
        "v_mul_f32 v1, 0x3fb8aa3b, v1",
        "v_mul_f32 v22, 0x3fb8aa3b, v22",
        "v_exp_f32 v1, v1",
        "v_exp_f32 v22, v22",
        "v_fma_f32 v21, v21, v1, v22",
    ] {
        s.line(l);
    }
    load(&mut s, 6, "v");
    for i in 0..8 {
        s.line(&format!("v_mul_f32 v{}, v1, v{}", 12 + i, 12 + i));
        s.line(&format!(
            "v_fma_f32 v{}, v22, v{}, v{}",
            12 + i,
            24 + i,
            12 + i
        ));
    }
    for l in [
        "s_add_u32 s20, s20, 4",
        "s_cmp_lt_u32 s20, s22",
        "s_cbranch_scc1 .Lnext",
        "s_branch .Lstore",
    ] {
        s.line(l);
    }
    s.label(".Linvalid");
    s.line("v_mov_b32 v21, 0x7fc00000");
    s.label(".Lstore");
    for l in [
        "global_store_dwordx4 v3, v[12:15], s[12:13]",
        "global_store_dwordx4 v3, v[16:19], s[12:13] offset:16",
        "s_mov_b32 exec_lo, 1",
        "global_store_dwordx2 v3, v[20:21], s[12:13] offset:1024",
        "s_wait_storecnt 0x0",
        "s_endpgm",
    ] {
        s.line(l);
    }
    s.finish()
}
