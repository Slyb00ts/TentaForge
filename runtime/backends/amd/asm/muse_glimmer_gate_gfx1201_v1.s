// =============================================================================
// File: muse_glimmer_gate_gfx1201_v1.s
// Description: Project-owned gfx1201 gates of Muse Glimmer 1.5 30B (ADR-0016 amendment of 2026-12-19): one lane a value, out = y * sigma(g) (the attention output's gate) or (g * sigma(g)) * y (the feed-forward's SiLU gate) in binary32, sigma(g) = 1 / (1 + v_exp_f32(-log2(e) g)) by the IEEE division; denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj muse_glimmer_gate_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] g, s[8:9] y, s10 W, s11 the mode, s12 G, s13 Y, s14 O, s15 n, s16 its reciprocal
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dword s16, s[0:1], 0x30
        s_wait_kmcnt 0x0
        // s17 the row wg / n, s18 its first column (wg - r n) * 256
        s_mov_b32 s17, ttmp9
        s_cmp_eq_u32 s16, 0
        s_cbranch_scc1 .Lg_row
        s_mul_hi_u32 s17, ttmp9, s16
.Lg_row:
        s_mul_i32 s18, s17, s15
        s_sub_u32 s18, ttmp9, s18
        s_lshl_b32 s18, s18, 8
        v_add_nc_u32 v1, s18, v0
        // the three places' bytes: r * stride + c, four bytes a value
        s_mul_i32 s19, s17, s12
        s_wait_alu 0xfffe
        v_add_nc_u32 v2, s19, v1
        v_lshlrev_b32 v2, 2, v2
        s_mul_i32 s19, s17, s13
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s19, v1
        v_lshlrev_b32 v3, 2, v3
        s_mul_i32 s19, s17, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s19, v1
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v5, v2, s[6:7]
        global_load_dword v6, v3, s[8:9]
        s_wait_loadcnt 0x0
        // sigma(g) = 1 / (1 + 2^(-log2(e) g)) into v9
        v_mul_f32 v7, 0xbfb8aa3b, v5
        v_exp_f32 v7, v7
        v_add_f32 v8, 1.0, v7
        v_mov_b32 v7, 1.0
        v_div_scale_f32 v10, null, v8, v8, v7
        v_rcp_f32 v11, v10
        v_xor_b32 v10, 0x80000000, v10
        v_fma_f32 v12, v10, v11, 1.0
        v_fmac_f32 v11, v12, v11
        v_div_scale_f32 v12, vcc_lo, v7, v8, v7
        v_mul_f32 v13, v12, v11
        v_fma_f32 v14, v10, v13, v12
        v_fmac_f32 v13, v14, v11
        v_fmac_f32 v12, v10, v13
        v_div_fmas_f32 v10, v12, v11, v13
        v_div_fixup_f32 v9, v10, v8, v7
        s_cmp_eq_u32 s11, 1
        s_cbranch_scc1 .Lg_silu
        // y * sigma(g)
        v_mul_f32 v5, v6, v9
        s_branch .Lg_store
.Lg_silu:
        // (g * sigma(g)) * y
        v_mul_f32 v5, v5, v9
        v_mul_f32 v5, v5, v6
.Lg_store:
        global_store_dword v4, v5, s[4:5]
        s_endpgm
