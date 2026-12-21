// =============================================================================
// File: nano_delta_gfx1201_v1.s
// Description: Nano GDP. One wave per local head and value. The state row stays in registers across the entire pass.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_delta_gfx1201_v1.s
// =============================================================================

        .text
        // mixed, rates, state, output, local heads, tokens
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_mov_b32 s14, ttmp9
        s_lshr_b32 s15, s14, 6
        s_lshl_b32 s16, s14, 9
        s_lshl_b32 s17, s15, 9
        v_lshlrev_b32 v1, 4, v0
        v_add_u32 v5, s16, v1
        v_add_u32 v1, s17, v1
        s_lshl_b32 s16, s14, 2
        s_lshl_b32 s17, s15, 2
        v_mov_b32 v6, s16
        v_mov_b32 v7, s17
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Ldone
        s_cmp_ge_u32 s15, s12
        s_cbranch_scc1 .Ldone
        s_cmp_gt_u32 s12, 24
        s_cbranch_scc1 .Ldone
        global_load_dwordx4 v[8:11], v5, s[8:9]
        s_lshl_b32 s18, s12, 9
        s_lshl_b32 s19, s12, 8
        s_lshl_b32 s20, s12, 2
        s_lshl_b32 s21, s12, 11
        s_mul_i32 s22, s12, 2816
        s_lshl_b32 s23, s12, 4
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
.Ltoken:
        global_load_dword v17, v7, s[6:7]
        v_mov_b32 v2, v1
        v_add_u32 v3, s21, v6
        v_mov_b32 v4, v7
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v17, 0x3fb8aa3b, v17
        v_exp_f32 v17, v17
        v_mul_f32 v8, v17, v8
        v_mul_f32 v9, v17, v9
        v_mul_f32 v10, v17, v10
        v_mul_f32 v11, v17, v11
        v_add_u32 v2, s18, v2
        v_add_u32 v4, s20, v4
        global_load_dwordx4 v[12:15], v2, s[4:5]
        global_load_dword v16, v3, s[4:5]
        global_load_dword v17, v4, s[6:7]
        s_wait_loadcnt 0x0
        v_mul_f32 v18, v8, v12
        v_fma_f32 v18, v9, v13, v18
        v_fma_f32 v18, v10, v14, v18
        v_fma_f32 v18, v11, v15, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v16, v18
        v_mul_f32 v16, v17, v16
        v_fma_f32 v8, v16, v12, v8
        v_fma_f32 v9, v16, v13, v9
        v_fma_f32 v10, v16, v14, v10
        v_fma_f32 v11, v16, v15, v11
        v_add_u32 v2, s18, v2
        v_add_u32 v4, s20, v4
        v_add_u32 v3, s19, v3
        global_load_dwordx4 v[12:15], v2, s[4:5]
        global_load_dword v16, v3, s[4:5]
        global_load_dword v17, v4, s[6:7]
        s_wait_loadcnt 0x0
        v_mul_f32 v18, v8, v12
        v_fma_f32 v18, v9, v13, v18
        v_fma_f32 v18, v10, v14, v18
        v_fma_f32 v18, v11, v15, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v16, v18
        v_mul_f32 v16, v17, v16
        v_fma_f32 v8, v16, v12, v8
        v_fma_f32 v9, v16, v13, v9
        v_fma_f32 v10, v16, v14, v10
        v_fma_f32 v11, v16, v15, v11
        v_add_u32 v2, s18, v2
        v_add_u32 v4, s20, v4
        v_add_u32 v3, s19, v3
        global_load_dwordx4 v[12:15], v2, s[4:5]
        global_load_dword v16, v3, s[4:5]
        global_load_dword v17, v4, s[6:7]
        s_wait_loadcnt 0x0
        v_mul_f32 v18, v8, v12
        v_fma_f32 v18, v9, v13, v18
        v_fma_f32 v18, v10, v14, v18
        v_fma_f32 v18, v11, v15, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v16, v18
        v_mul_f32 v16, v17, v16
        v_fma_f32 v8, v16, v12, v8
        v_fma_f32 v9, v16, v13, v9
        v_fma_f32 v10, v16, v14, v10
        v_fma_f32 v11, v16, v15, v11
        global_load_dwordx4 v[12:15], v1, s[4:5]
        s_wait_loadcnt 0x0
        v_mul_f32 v18, v8, v12
        v_fma_f32 v18, v9, v13, v18
        v_fma_f32 v18, v10, v14, v18
        v_fma_f32 v18, v11, v15, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_mul_f32 v18, 0x3db504f3, v18
        s_mov_b32 exec_lo, 1
        global_store_dword v6, v18, s[10:11]
        s_mov_b32 exec_lo, -1
        s_add_u32 s4, s4, s22
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s23
        s_addc_u32 s7, s7, 0
        s_add_u32 s10, s10, s19
        s_addc_u32 s11, s11, 0
        s_sub_u32 s13, s13, 1
        s_cmp_lg_u32 s13, 0
        s_cbranch_scc1 .Ltoken
        global_store_dwordx4 v5, v[8:11], s[8:9]
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
