// =============================================================================
// File: nano_unsure_mix_gfx1201_v1.s
// Description: Nano's causal convolution of rows that may be taken back, over 128 channels a wave, or the history behind those that stay.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_unsure_mix_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dword s26, s[0:1], 0x30
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s16, ttmp9, s13
        s_cmp_eq_u32 s12, 1
        s_cselect_b32 s16, ttmp9, s16
        s_mul_i32 s17, s16, s12
        s_sub_u32 s17, ttmp9, s17
        s_mul_i32 s46, s16, 16
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, 0
        s_load_dwordx4 s[20:23], s[8:9], 0x0
        s_mul_i32 s19, s12, 512
        s_mul_i32 s18, s17, 512
        v_lshlrev_b32 v1, 4, v0
        v_add_nc_u32 v1, s18, v1
        v_lshlrev_b32 v2, 2, v1
        global_load_dwordx4 v[16:19], v2, s[10:11] offset:0
        global_load_dwordx4 v[20:23], v2, s[10:11] offset:16
        global_load_dwordx4 v[24:27], v2, s[10:11] offset:32
        global_load_dwordx4 v[28:31], v2, s[10:11] offset:48
        s_wait_kmcnt 0x0
        s_add_u32 s20, s20, s15
        s_addc_u32 s21, s21, 0
        s_mul_i32 s46, s22, s19
        s_add_u32 s4, s4, s46
        s_addc_u32 s5, s5, 0
        s_mul_i32 s46, s22, s19
        s_add_u32 s6, s6, s46
        s_addc_u32 s7, s7, 0
        global_load_dwordx4 v[44:47], v1, s[6:7]
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        // the three rows before it: of the pass, or of the history, which ends with the row before the run
        s_add_u32 s28, s23, 0
        s_mul_i32 s29, s28, s19
        s_add_u32 s32, s20, s29
        s_addc_u32 s33, s21, 0
        s_mul_i32 s29, s19, 3
        s_sub_u32 s30, s6, s29
        s_subb_u32 s31, s7, 0
        s_cmp_ge_u32 s28, 3
        s_cselect_b64 s[48:49], s[30:31], s[32:33]
        global_load_dwordx4 v[32:35], v1, s[48:49]
        s_add_u32 s28, s23, 1
        s_mul_i32 s29, s28, s19
        s_add_u32 s32, s20, s29
        s_addc_u32 s33, s21, 0
        s_mul_i32 s29, s19, 2
        s_sub_u32 s30, s6, s29
        s_subb_u32 s31, s7, 0
        s_cmp_ge_u32 s28, 3
        s_cselect_b64 s[50:51], s[30:31], s[32:33]
        global_load_dwordx4 v[36:39], v1, s[50:51]
        s_add_u32 s28, s23, 2
        s_mul_i32 s29, s28, s19
        s_add_u32 s32, s20, s29
        s_addc_u32 s33, s21, 0
        s_mul_i32 s29, s19, 1
        s_sub_u32 s30, s6, s29
        s_subb_u32 s31, s7, 0
        s_cmp_ge_u32 s28, 3
        s_cselect_b64 s[52:53], s[30:31], s[32:33]
        global_load_dwordx4 v[40:43], v1, s[52:53]
        s_wait_loadcnt 0x0
        s_cmp_lg_u32 s26, 0
        s_cbranch_scc1 .Lhistory
        v_mul_f32 v3, v32, v16
        v_fma_f32 v3, v36, v17, v3
        v_fma_f32 v3, v40, v18, v3
        v_fma_f32 v3, v44, v19, v3
        v_mul_f32 v4, v33, v20
        v_fma_f32 v4, v37, v21, v4
        v_fma_f32 v4, v41, v22, v4
        v_fma_f32 v4, v45, v23, v4
        v_mul_f32 v5, v34, v24
        v_fma_f32 v5, v38, v25, v5
        v_fma_f32 v5, v42, v26, v5
        v_fma_f32 v5, v46, v27, v5
        v_mul_f32 v6, v35, v28
        v_fma_f32 v6, v39, v29, v6
        v_fma_f32 v6, v43, v30, v6
        v_fma_f32 v6, v47, v31, v6
        v_mul_f32 v7, 0xbfb8aa3b, v3
        v_mul_f32 v8, 0xbfb8aa3b, v4
        v_mul_f32 v9, 0xbfb8aa3b, v5
        v_mul_f32 v10, 0xbfb8aa3b, v6
        v_exp_f32 v7, v7
        v_exp_f32 v8, v8
        v_exp_f32 v9, v9
        v_exp_f32 v10, v10
        v_add_f32 v7, 1.0, v7
        v_add_f32 v8, 1.0, v8
        v_add_f32 v9, 1.0, v9
        v_add_f32 v10, 1.0, v10
        v_rcp_f32 v7, v7
        v_rcp_f32 v8, v8
        v_rcp_f32 v9, v9
        v_rcp_f32 v10, v10
        v_mul_f32 v3, v3, v7
        v_mul_f32 v4, v4, v8
        v_mul_f32 v5, v5, v9
        v_mul_f32 v6, v6, v10
        s_cmp_ge_u32 s17, s14
        s_cbranch_scc1 .Lplain
        v_mul_f32 v11, v3, v3
        v_fma_f32 v11, v4, v4, v11
        v_fma_f32 v11, v5, v5, v11
        v_fma_f32 v11, v6, v6, v11
        v_add_f32_dpp v11, v11, v11 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v11, v11, v11 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v11, v11, v11 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v11, v11, v11 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v12, v11, s40, s41
        v_add_f32 v11, v12, v11
        v_add_f32 v11, 0x358637bd, v11
        v_sqrt_f32 v11, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v3, v11, v3
        v_mul_f32 v4, v11, v4
        v_mul_f32 v5, v11, v5
        v_mul_f32 v6, v11, v6
.Lplain:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_endpgm
.Lhistory:
        global_store_dwordx4 v1, v[36:39], s[20:21]
        s_add_u32 s20, s20, s19
        s_addc_u32 s21, s21, 0
        global_store_dwordx4 v1, v[40:43], s[20:21]
        s_add_u32 s20, s20, s19
        s_addc_u32 s21, s21, 0
        global_store_dwordx4 v1, v[44:47], s[20:21]
        s_endpgm
