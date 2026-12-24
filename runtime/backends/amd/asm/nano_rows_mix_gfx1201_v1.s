// =============================================================================
// File: nano_rows_mix_gfx1201_v1.s
// Description: Nano's causal convolution of four taps with its SiLU over 128 channels of up to 32 rows a wave, and the unit norm of a query or a key.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_rows_mix_gfx1201_v1.s
// =============================================================================

        .text
        // mixed, projected, the seat's entry, taps
        // channels, rows, vectors with a norm, log2 of the slices of a vector, where the history begins in the record
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dword s42, s[0:1], 0x30
        s_wait_kmcnt 0x0
        s_load_dwordx2 s[44:45], s[8:9], 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s8, s44, s42
        s_addc_u32 s9, s45, 0
        s_lshr_b32 s16, ttmp9, s15
        s_bfm_b32 s17, s15, 0
        s_and_b32 s17, ttmp9, s17
        s_lshl_b32 s18, s17, 5
        s_cmp_ge_u32 s18, s13
        s_cbranch_scc1 .Ldone
        s_lshl_b32 s19, s12, 2
        s_sub_u32 s20, s13, s18
        s_min_u32 s20, s20, 32
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        s_lshl_b32 s21, s16, 9
        v_lshlrev_b32 v1, 4, v0
        v_add_u32 v1, s21, v1
        v_lshlrev_b32 v2, 2, v1
        // taps of the lane's four channels: v[16:31]
        global_load_dwordx4 v[16:19], v2, s[10:11] offset:0
        global_load_dwordx4 v[20:23], v2, s[10:11] offset:16
        global_load_dwordx4 v[24:27], v2, s[10:11] offset:32
        global_load_dwordx4 v[28:31], v2, s[10:11] offset:48
        // the slice's first row
        s_mul_i32 s22, s18, s19
        s_add_u32 s6, s6, s22
        s_addc_u32 s7, s7, 0
        s_add_u32 s4, s4, s22
        s_addc_u32 s5, s5, 0
        s_mov_b32 s24, s6
        s_mov_b32 s25, s7
        // the three rows before it: v[32:43], from the history or from the block
        s_cmp_eq_u32 s17, 0
        s_cselect_b32 s26, s8, s6
        s_cselect_b32 s27, s9, s7
        s_cbranch_scc1 .Lbefore
        s_mul_i32 s22, s19, 3
        s_sub_u32 s26, s26, s22
        s_subb_u32 s27, s27, 0
.Lbefore:
        global_load_dwordx4 v[32:35], v1, s[26:27]
        s_add_u32 s26, s26, s19
        s_addc_u32 s27, s27, 0
        global_load_dwordx4 v[36:39], v1, s[26:27]
        s_add_u32 s26, s26, s19
        s_addc_u32 s27, s27, 0
        global_load_dwordx4 v[40:43], v1, s[26:27]
        s_add_u32 s26, s26, s19
        s_addc_u32 s27, s27, 0
        // every row of the slice: v[44:171]
        s_mov_b32 s23, s20
        global_load_dwordx4 v[44:47], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 1
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[48:51], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 2
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[52:55], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 3
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[56:59], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 4
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[60:63], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 5
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[64:67], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 6
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[68:71], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 7
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[72:75], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 8
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[76:79], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 9
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[80:83], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 10
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[84:87], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 11
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[88:91], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 12
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[92:95], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 13
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[96:99], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 14
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[100:103], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 15
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[104:107], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 16
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[108:111], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 17
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[112:115], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 18
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[116:119], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 19
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[120:123], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 20
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[124:127], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 21
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[128:131], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 22
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[132:135], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 23
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[136:139], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 24
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[140:143], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 25
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[144:147], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 26
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[148:151], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 27
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[152:155], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 28
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[156:159], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 29
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[160:163], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 30
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[164:167], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 31
        s_cbranch_scc1 .Lissued
        global_load_dwordx4 v[168:171], v1, s[24:25]
        s_add_u32 s24, s24, s19
        s_addc_u32 s25, s25, 0
        s_cmp_eq_u32 s23, 32
        s_cbranch_scc1 .Lissued
.Lissued:
        // the first of several slices leaves the block's last three rows as the history, once it has read it
        s_cmp_eq_u32 s17, 0
        s_cbranch_scc0 .Lkept
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc0 .Lkept
        s_sub_u32 s22, s13, 3
        s_mul_i32 s22, s22, s19
        s_add_u32 s26, s6, s22
        s_addc_u32 s27, s7, 0
        global_load_dwordx4 v[172:175], v1, s[26:27]
        s_add_u32 s26, s26, s19
        s_addc_u32 s27, s27, 0
        global_load_dwordx4 v[176:179], v1, s[26:27]
        s_add_u32 s26, s26, s19
        s_addc_u32 s27, s27, 0
        global_load_dwordx4 v[180:183], v1, s[26:27]
        s_add_u32 s26, s26, s19
        s_addc_u32 s27, s27, 0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 s26, s8
        s_mov_b32 s27, s9
        global_store_dwordx4 v1, v[172:175], s[26:27]
        s_add_u32 s26, s26, s19
        s_addc_u32 s27, s27, 0
        global_store_dwordx4 v1, v[176:179], s[26:27]
        s_add_u32 s26, s26, s19
        s_addc_u32 s27, s27, 0
        global_store_dwordx4 v1, v[180:183], s[26:27]
        s_add_u32 s26, s26, s19
        s_addc_u32 s27, s27, 0
.Lkept:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_ge_u32 s16, s14
        s_cselect_b32 s28, 1, 0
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain0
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
.Lplain0:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 1
        s_cbranch_scc1 .Lwalked0
        v_mul_f32 v3, v36, v16
        v_fma_f32 v3, v40, v17, v3
        v_fma_f32 v3, v44, v18, v3
        v_fma_f32 v3, v48, v19, v3
        v_mul_f32 v4, v37, v20
        v_fma_f32 v4, v41, v21, v4
        v_fma_f32 v4, v45, v22, v4
        v_fma_f32 v4, v49, v23, v4
        v_mul_f32 v5, v38, v24
        v_fma_f32 v5, v42, v25, v5
        v_fma_f32 v5, v46, v26, v5
        v_fma_f32 v5, v50, v27, v5
        v_mul_f32 v6, v39, v28
        v_fma_f32 v6, v43, v29, v6
        v_fma_f32 v6, v47, v30, v6
        v_fma_f32 v6, v51, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain1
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
.Lplain1:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 2
        s_cbranch_scc1 .Lwalked1
        v_mul_f32 v3, v40, v16
        v_fma_f32 v3, v44, v17, v3
        v_fma_f32 v3, v48, v18, v3
        v_fma_f32 v3, v52, v19, v3
        v_mul_f32 v4, v41, v20
        v_fma_f32 v4, v45, v21, v4
        v_fma_f32 v4, v49, v22, v4
        v_fma_f32 v4, v53, v23, v4
        v_mul_f32 v5, v42, v24
        v_fma_f32 v5, v46, v25, v5
        v_fma_f32 v5, v50, v26, v5
        v_fma_f32 v5, v54, v27, v5
        v_mul_f32 v6, v43, v28
        v_fma_f32 v6, v47, v29, v6
        v_fma_f32 v6, v51, v30, v6
        v_fma_f32 v6, v55, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain2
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
.Lplain2:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 3
        s_cbranch_scc1 .Lwalked2
        v_mul_f32 v3, v44, v16
        v_fma_f32 v3, v48, v17, v3
        v_fma_f32 v3, v52, v18, v3
        v_fma_f32 v3, v56, v19, v3
        v_mul_f32 v4, v45, v20
        v_fma_f32 v4, v49, v21, v4
        v_fma_f32 v4, v53, v22, v4
        v_fma_f32 v4, v57, v23, v4
        v_mul_f32 v5, v46, v24
        v_fma_f32 v5, v50, v25, v5
        v_fma_f32 v5, v54, v26, v5
        v_fma_f32 v5, v58, v27, v5
        v_mul_f32 v6, v47, v28
        v_fma_f32 v6, v51, v29, v6
        v_fma_f32 v6, v55, v30, v6
        v_fma_f32 v6, v59, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain3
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
.Lplain3:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 4
        s_cbranch_scc1 .Lwalked3
        v_mul_f32 v3, v48, v16
        v_fma_f32 v3, v52, v17, v3
        v_fma_f32 v3, v56, v18, v3
        v_fma_f32 v3, v60, v19, v3
        v_mul_f32 v4, v49, v20
        v_fma_f32 v4, v53, v21, v4
        v_fma_f32 v4, v57, v22, v4
        v_fma_f32 v4, v61, v23, v4
        v_mul_f32 v5, v50, v24
        v_fma_f32 v5, v54, v25, v5
        v_fma_f32 v5, v58, v26, v5
        v_fma_f32 v5, v62, v27, v5
        v_mul_f32 v6, v51, v28
        v_fma_f32 v6, v55, v29, v6
        v_fma_f32 v6, v59, v30, v6
        v_fma_f32 v6, v63, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain4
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
.Lplain4:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 5
        s_cbranch_scc1 .Lwalked4
        v_mul_f32 v3, v52, v16
        v_fma_f32 v3, v56, v17, v3
        v_fma_f32 v3, v60, v18, v3
        v_fma_f32 v3, v64, v19, v3
        v_mul_f32 v4, v53, v20
        v_fma_f32 v4, v57, v21, v4
        v_fma_f32 v4, v61, v22, v4
        v_fma_f32 v4, v65, v23, v4
        v_mul_f32 v5, v54, v24
        v_fma_f32 v5, v58, v25, v5
        v_fma_f32 v5, v62, v26, v5
        v_fma_f32 v5, v66, v27, v5
        v_mul_f32 v6, v55, v28
        v_fma_f32 v6, v59, v29, v6
        v_fma_f32 v6, v63, v30, v6
        v_fma_f32 v6, v67, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain5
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
.Lplain5:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 6
        s_cbranch_scc1 .Lwalked5
        v_mul_f32 v3, v56, v16
        v_fma_f32 v3, v60, v17, v3
        v_fma_f32 v3, v64, v18, v3
        v_fma_f32 v3, v68, v19, v3
        v_mul_f32 v4, v57, v20
        v_fma_f32 v4, v61, v21, v4
        v_fma_f32 v4, v65, v22, v4
        v_fma_f32 v4, v69, v23, v4
        v_mul_f32 v5, v58, v24
        v_fma_f32 v5, v62, v25, v5
        v_fma_f32 v5, v66, v26, v5
        v_fma_f32 v5, v70, v27, v5
        v_mul_f32 v6, v59, v28
        v_fma_f32 v6, v63, v29, v6
        v_fma_f32 v6, v67, v30, v6
        v_fma_f32 v6, v71, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain6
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
.Lplain6:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 7
        s_cbranch_scc1 .Lwalked6
        v_mul_f32 v3, v60, v16
        v_fma_f32 v3, v64, v17, v3
        v_fma_f32 v3, v68, v18, v3
        v_fma_f32 v3, v72, v19, v3
        v_mul_f32 v4, v61, v20
        v_fma_f32 v4, v65, v21, v4
        v_fma_f32 v4, v69, v22, v4
        v_fma_f32 v4, v73, v23, v4
        v_mul_f32 v5, v62, v24
        v_fma_f32 v5, v66, v25, v5
        v_fma_f32 v5, v70, v26, v5
        v_fma_f32 v5, v74, v27, v5
        v_mul_f32 v6, v63, v28
        v_fma_f32 v6, v67, v29, v6
        v_fma_f32 v6, v71, v30, v6
        v_fma_f32 v6, v75, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain7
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
.Lplain7:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 8
        s_cbranch_scc1 .Lwalked7
        v_mul_f32 v3, v64, v16
        v_fma_f32 v3, v68, v17, v3
        v_fma_f32 v3, v72, v18, v3
        v_fma_f32 v3, v76, v19, v3
        v_mul_f32 v4, v65, v20
        v_fma_f32 v4, v69, v21, v4
        v_fma_f32 v4, v73, v22, v4
        v_fma_f32 v4, v77, v23, v4
        v_mul_f32 v5, v66, v24
        v_fma_f32 v5, v70, v25, v5
        v_fma_f32 v5, v74, v26, v5
        v_fma_f32 v5, v78, v27, v5
        v_mul_f32 v6, v67, v28
        v_fma_f32 v6, v71, v29, v6
        v_fma_f32 v6, v75, v30, v6
        v_fma_f32 v6, v79, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain8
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
.Lplain8:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 9
        s_cbranch_scc1 .Lwalked8
        v_mul_f32 v3, v68, v16
        v_fma_f32 v3, v72, v17, v3
        v_fma_f32 v3, v76, v18, v3
        v_fma_f32 v3, v80, v19, v3
        v_mul_f32 v4, v69, v20
        v_fma_f32 v4, v73, v21, v4
        v_fma_f32 v4, v77, v22, v4
        v_fma_f32 v4, v81, v23, v4
        v_mul_f32 v5, v70, v24
        v_fma_f32 v5, v74, v25, v5
        v_fma_f32 v5, v78, v26, v5
        v_fma_f32 v5, v82, v27, v5
        v_mul_f32 v6, v71, v28
        v_fma_f32 v6, v75, v29, v6
        v_fma_f32 v6, v79, v30, v6
        v_fma_f32 v6, v83, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain9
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
.Lplain9:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 10
        s_cbranch_scc1 .Lwalked9
        v_mul_f32 v3, v72, v16
        v_fma_f32 v3, v76, v17, v3
        v_fma_f32 v3, v80, v18, v3
        v_fma_f32 v3, v84, v19, v3
        v_mul_f32 v4, v73, v20
        v_fma_f32 v4, v77, v21, v4
        v_fma_f32 v4, v81, v22, v4
        v_fma_f32 v4, v85, v23, v4
        v_mul_f32 v5, v74, v24
        v_fma_f32 v5, v78, v25, v5
        v_fma_f32 v5, v82, v26, v5
        v_fma_f32 v5, v86, v27, v5
        v_mul_f32 v6, v75, v28
        v_fma_f32 v6, v79, v29, v6
        v_fma_f32 v6, v83, v30, v6
        v_fma_f32 v6, v87, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain10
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
.Lplain10:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 11
        s_cbranch_scc1 .Lwalked10
        v_mul_f32 v3, v76, v16
        v_fma_f32 v3, v80, v17, v3
        v_fma_f32 v3, v84, v18, v3
        v_fma_f32 v3, v88, v19, v3
        v_mul_f32 v4, v77, v20
        v_fma_f32 v4, v81, v21, v4
        v_fma_f32 v4, v85, v22, v4
        v_fma_f32 v4, v89, v23, v4
        v_mul_f32 v5, v78, v24
        v_fma_f32 v5, v82, v25, v5
        v_fma_f32 v5, v86, v26, v5
        v_fma_f32 v5, v90, v27, v5
        v_mul_f32 v6, v79, v28
        v_fma_f32 v6, v83, v29, v6
        v_fma_f32 v6, v87, v30, v6
        v_fma_f32 v6, v91, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain11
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
.Lplain11:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 12
        s_cbranch_scc1 .Lwalked11
        v_mul_f32 v3, v80, v16
        v_fma_f32 v3, v84, v17, v3
        v_fma_f32 v3, v88, v18, v3
        v_fma_f32 v3, v92, v19, v3
        v_mul_f32 v4, v81, v20
        v_fma_f32 v4, v85, v21, v4
        v_fma_f32 v4, v89, v22, v4
        v_fma_f32 v4, v93, v23, v4
        v_mul_f32 v5, v82, v24
        v_fma_f32 v5, v86, v25, v5
        v_fma_f32 v5, v90, v26, v5
        v_fma_f32 v5, v94, v27, v5
        v_mul_f32 v6, v83, v28
        v_fma_f32 v6, v87, v29, v6
        v_fma_f32 v6, v91, v30, v6
        v_fma_f32 v6, v95, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain12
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
.Lplain12:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 13
        s_cbranch_scc1 .Lwalked12
        v_mul_f32 v3, v84, v16
        v_fma_f32 v3, v88, v17, v3
        v_fma_f32 v3, v92, v18, v3
        v_fma_f32 v3, v96, v19, v3
        v_mul_f32 v4, v85, v20
        v_fma_f32 v4, v89, v21, v4
        v_fma_f32 v4, v93, v22, v4
        v_fma_f32 v4, v97, v23, v4
        v_mul_f32 v5, v86, v24
        v_fma_f32 v5, v90, v25, v5
        v_fma_f32 v5, v94, v26, v5
        v_fma_f32 v5, v98, v27, v5
        v_mul_f32 v6, v87, v28
        v_fma_f32 v6, v91, v29, v6
        v_fma_f32 v6, v95, v30, v6
        v_fma_f32 v6, v99, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain13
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
.Lplain13:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 14
        s_cbranch_scc1 .Lwalked13
        v_mul_f32 v3, v88, v16
        v_fma_f32 v3, v92, v17, v3
        v_fma_f32 v3, v96, v18, v3
        v_fma_f32 v3, v100, v19, v3
        v_mul_f32 v4, v89, v20
        v_fma_f32 v4, v93, v21, v4
        v_fma_f32 v4, v97, v22, v4
        v_fma_f32 v4, v101, v23, v4
        v_mul_f32 v5, v90, v24
        v_fma_f32 v5, v94, v25, v5
        v_fma_f32 v5, v98, v26, v5
        v_fma_f32 v5, v102, v27, v5
        v_mul_f32 v6, v91, v28
        v_fma_f32 v6, v95, v29, v6
        v_fma_f32 v6, v99, v30, v6
        v_fma_f32 v6, v103, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain14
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
.Lplain14:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 15
        s_cbranch_scc1 .Lwalked14
        v_mul_f32 v3, v92, v16
        v_fma_f32 v3, v96, v17, v3
        v_fma_f32 v3, v100, v18, v3
        v_fma_f32 v3, v104, v19, v3
        v_mul_f32 v4, v93, v20
        v_fma_f32 v4, v97, v21, v4
        v_fma_f32 v4, v101, v22, v4
        v_fma_f32 v4, v105, v23, v4
        v_mul_f32 v5, v94, v24
        v_fma_f32 v5, v98, v25, v5
        v_fma_f32 v5, v102, v26, v5
        v_fma_f32 v5, v106, v27, v5
        v_mul_f32 v6, v95, v28
        v_fma_f32 v6, v99, v29, v6
        v_fma_f32 v6, v103, v30, v6
        v_fma_f32 v6, v107, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain15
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
.Lplain15:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 16
        s_cbranch_scc1 .Lwalked15
        v_mul_f32 v3, v96, v16
        v_fma_f32 v3, v100, v17, v3
        v_fma_f32 v3, v104, v18, v3
        v_fma_f32 v3, v108, v19, v3
        v_mul_f32 v4, v97, v20
        v_fma_f32 v4, v101, v21, v4
        v_fma_f32 v4, v105, v22, v4
        v_fma_f32 v4, v109, v23, v4
        v_mul_f32 v5, v98, v24
        v_fma_f32 v5, v102, v25, v5
        v_fma_f32 v5, v106, v26, v5
        v_fma_f32 v5, v110, v27, v5
        v_mul_f32 v6, v99, v28
        v_fma_f32 v6, v103, v29, v6
        v_fma_f32 v6, v107, v30, v6
        v_fma_f32 v6, v111, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain16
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
.Lplain16:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 17
        s_cbranch_scc1 .Lwalked16
        v_mul_f32 v3, v100, v16
        v_fma_f32 v3, v104, v17, v3
        v_fma_f32 v3, v108, v18, v3
        v_fma_f32 v3, v112, v19, v3
        v_mul_f32 v4, v101, v20
        v_fma_f32 v4, v105, v21, v4
        v_fma_f32 v4, v109, v22, v4
        v_fma_f32 v4, v113, v23, v4
        v_mul_f32 v5, v102, v24
        v_fma_f32 v5, v106, v25, v5
        v_fma_f32 v5, v110, v26, v5
        v_fma_f32 v5, v114, v27, v5
        v_mul_f32 v6, v103, v28
        v_fma_f32 v6, v107, v29, v6
        v_fma_f32 v6, v111, v30, v6
        v_fma_f32 v6, v115, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain17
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
.Lplain17:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 18
        s_cbranch_scc1 .Lwalked17
        v_mul_f32 v3, v104, v16
        v_fma_f32 v3, v108, v17, v3
        v_fma_f32 v3, v112, v18, v3
        v_fma_f32 v3, v116, v19, v3
        v_mul_f32 v4, v105, v20
        v_fma_f32 v4, v109, v21, v4
        v_fma_f32 v4, v113, v22, v4
        v_fma_f32 v4, v117, v23, v4
        v_mul_f32 v5, v106, v24
        v_fma_f32 v5, v110, v25, v5
        v_fma_f32 v5, v114, v26, v5
        v_fma_f32 v5, v118, v27, v5
        v_mul_f32 v6, v107, v28
        v_fma_f32 v6, v111, v29, v6
        v_fma_f32 v6, v115, v30, v6
        v_fma_f32 v6, v119, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain18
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
.Lplain18:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 19
        s_cbranch_scc1 .Lwalked18
        v_mul_f32 v3, v108, v16
        v_fma_f32 v3, v112, v17, v3
        v_fma_f32 v3, v116, v18, v3
        v_fma_f32 v3, v120, v19, v3
        v_mul_f32 v4, v109, v20
        v_fma_f32 v4, v113, v21, v4
        v_fma_f32 v4, v117, v22, v4
        v_fma_f32 v4, v121, v23, v4
        v_mul_f32 v5, v110, v24
        v_fma_f32 v5, v114, v25, v5
        v_fma_f32 v5, v118, v26, v5
        v_fma_f32 v5, v122, v27, v5
        v_mul_f32 v6, v111, v28
        v_fma_f32 v6, v115, v29, v6
        v_fma_f32 v6, v119, v30, v6
        v_fma_f32 v6, v123, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain19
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
.Lplain19:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 20
        s_cbranch_scc1 .Lwalked19
        v_mul_f32 v3, v112, v16
        v_fma_f32 v3, v116, v17, v3
        v_fma_f32 v3, v120, v18, v3
        v_fma_f32 v3, v124, v19, v3
        v_mul_f32 v4, v113, v20
        v_fma_f32 v4, v117, v21, v4
        v_fma_f32 v4, v121, v22, v4
        v_fma_f32 v4, v125, v23, v4
        v_mul_f32 v5, v114, v24
        v_fma_f32 v5, v118, v25, v5
        v_fma_f32 v5, v122, v26, v5
        v_fma_f32 v5, v126, v27, v5
        v_mul_f32 v6, v115, v28
        v_fma_f32 v6, v119, v29, v6
        v_fma_f32 v6, v123, v30, v6
        v_fma_f32 v6, v127, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain20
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
.Lplain20:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 21
        s_cbranch_scc1 .Lwalked20
        v_mul_f32 v3, v116, v16
        v_fma_f32 v3, v120, v17, v3
        v_fma_f32 v3, v124, v18, v3
        v_fma_f32 v3, v128, v19, v3
        v_mul_f32 v4, v117, v20
        v_fma_f32 v4, v121, v21, v4
        v_fma_f32 v4, v125, v22, v4
        v_fma_f32 v4, v129, v23, v4
        v_mul_f32 v5, v118, v24
        v_fma_f32 v5, v122, v25, v5
        v_fma_f32 v5, v126, v26, v5
        v_fma_f32 v5, v130, v27, v5
        v_mul_f32 v6, v119, v28
        v_fma_f32 v6, v123, v29, v6
        v_fma_f32 v6, v127, v30, v6
        v_fma_f32 v6, v131, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain21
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
.Lplain21:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 22
        s_cbranch_scc1 .Lwalked21
        v_mul_f32 v3, v120, v16
        v_fma_f32 v3, v124, v17, v3
        v_fma_f32 v3, v128, v18, v3
        v_fma_f32 v3, v132, v19, v3
        v_mul_f32 v4, v121, v20
        v_fma_f32 v4, v125, v21, v4
        v_fma_f32 v4, v129, v22, v4
        v_fma_f32 v4, v133, v23, v4
        v_mul_f32 v5, v122, v24
        v_fma_f32 v5, v126, v25, v5
        v_fma_f32 v5, v130, v26, v5
        v_fma_f32 v5, v134, v27, v5
        v_mul_f32 v6, v123, v28
        v_fma_f32 v6, v127, v29, v6
        v_fma_f32 v6, v131, v30, v6
        v_fma_f32 v6, v135, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain22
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
.Lplain22:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 23
        s_cbranch_scc1 .Lwalked22
        v_mul_f32 v3, v124, v16
        v_fma_f32 v3, v128, v17, v3
        v_fma_f32 v3, v132, v18, v3
        v_fma_f32 v3, v136, v19, v3
        v_mul_f32 v4, v125, v20
        v_fma_f32 v4, v129, v21, v4
        v_fma_f32 v4, v133, v22, v4
        v_fma_f32 v4, v137, v23, v4
        v_mul_f32 v5, v126, v24
        v_fma_f32 v5, v130, v25, v5
        v_fma_f32 v5, v134, v26, v5
        v_fma_f32 v5, v138, v27, v5
        v_mul_f32 v6, v127, v28
        v_fma_f32 v6, v131, v29, v6
        v_fma_f32 v6, v135, v30, v6
        v_fma_f32 v6, v139, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain23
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
.Lplain23:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 24
        s_cbranch_scc1 .Lwalked23
        v_mul_f32 v3, v128, v16
        v_fma_f32 v3, v132, v17, v3
        v_fma_f32 v3, v136, v18, v3
        v_fma_f32 v3, v140, v19, v3
        v_mul_f32 v4, v129, v20
        v_fma_f32 v4, v133, v21, v4
        v_fma_f32 v4, v137, v22, v4
        v_fma_f32 v4, v141, v23, v4
        v_mul_f32 v5, v130, v24
        v_fma_f32 v5, v134, v25, v5
        v_fma_f32 v5, v138, v26, v5
        v_fma_f32 v5, v142, v27, v5
        v_mul_f32 v6, v131, v28
        v_fma_f32 v6, v135, v29, v6
        v_fma_f32 v6, v139, v30, v6
        v_fma_f32 v6, v143, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain24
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
.Lplain24:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 25
        s_cbranch_scc1 .Lwalked24
        v_mul_f32 v3, v132, v16
        v_fma_f32 v3, v136, v17, v3
        v_fma_f32 v3, v140, v18, v3
        v_fma_f32 v3, v144, v19, v3
        v_mul_f32 v4, v133, v20
        v_fma_f32 v4, v137, v21, v4
        v_fma_f32 v4, v141, v22, v4
        v_fma_f32 v4, v145, v23, v4
        v_mul_f32 v5, v134, v24
        v_fma_f32 v5, v138, v25, v5
        v_fma_f32 v5, v142, v26, v5
        v_fma_f32 v5, v146, v27, v5
        v_mul_f32 v6, v135, v28
        v_fma_f32 v6, v139, v29, v6
        v_fma_f32 v6, v143, v30, v6
        v_fma_f32 v6, v147, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain25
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
.Lplain25:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 26
        s_cbranch_scc1 .Lwalked25
        v_mul_f32 v3, v136, v16
        v_fma_f32 v3, v140, v17, v3
        v_fma_f32 v3, v144, v18, v3
        v_fma_f32 v3, v148, v19, v3
        v_mul_f32 v4, v137, v20
        v_fma_f32 v4, v141, v21, v4
        v_fma_f32 v4, v145, v22, v4
        v_fma_f32 v4, v149, v23, v4
        v_mul_f32 v5, v138, v24
        v_fma_f32 v5, v142, v25, v5
        v_fma_f32 v5, v146, v26, v5
        v_fma_f32 v5, v150, v27, v5
        v_mul_f32 v6, v139, v28
        v_fma_f32 v6, v143, v29, v6
        v_fma_f32 v6, v147, v30, v6
        v_fma_f32 v6, v151, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain26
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
.Lplain26:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 27
        s_cbranch_scc1 .Lwalked26
        v_mul_f32 v3, v140, v16
        v_fma_f32 v3, v144, v17, v3
        v_fma_f32 v3, v148, v18, v3
        v_fma_f32 v3, v152, v19, v3
        v_mul_f32 v4, v141, v20
        v_fma_f32 v4, v145, v21, v4
        v_fma_f32 v4, v149, v22, v4
        v_fma_f32 v4, v153, v23, v4
        v_mul_f32 v5, v142, v24
        v_fma_f32 v5, v146, v25, v5
        v_fma_f32 v5, v150, v26, v5
        v_fma_f32 v5, v154, v27, v5
        v_mul_f32 v6, v143, v28
        v_fma_f32 v6, v147, v29, v6
        v_fma_f32 v6, v151, v30, v6
        v_fma_f32 v6, v155, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain27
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
.Lplain27:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 28
        s_cbranch_scc1 .Lwalked27
        v_mul_f32 v3, v144, v16
        v_fma_f32 v3, v148, v17, v3
        v_fma_f32 v3, v152, v18, v3
        v_fma_f32 v3, v156, v19, v3
        v_mul_f32 v4, v145, v20
        v_fma_f32 v4, v149, v21, v4
        v_fma_f32 v4, v153, v22, v4
        v_fma_f32 v4, v157, v23, v4
        v_mul_f32 v5, v146, v24
        v_fma_f32 v5, v150, v25, v5
        v_fma_f32 v5, v154, v26, v5
        v_fma_f32 v5, v158, v27, v5
        v_mul_f32 v6, v147, v28
        v_fma_f32 v6, v151, v29, v6
        v_fma_f32 v6, v155, v30, v6
        v_fma_f32 v6, v159, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain28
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
.Lplain28:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 29
        s_cbranch_scc1 .Lwalked28
        v_mul_f32 v3, v148, v16
        v_fma_f32 v3, v152, v17, v3
        v_fma_f32 v3, v156, v18, v3
        v_fma_f32 v3, v160, v19, v3
        v_mul_f32 v4, v149, v20
        v_fma_f32 v4, v153, v21, v4
        v_fma_f32 v4, v157, v22, v4
        v_fma_f32 v4, v161, v23, v4
        v_mul_f32 v5, v150, v24
        v_fma_f32 v5, v154, v25, v5
        v_fma_f32 v5, v158, v26, v5
        v_fma_f32 v5, v162, v27, v5
        v_mul_f32 v6, v151, v28
        v_fma_f32 v6, v155, v29, v6
        v_fma_f32 v6, v159, v30, v6
        v_fma_f32 v6, v163, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain29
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
.Lplain29:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 30
        s_cbranch_scc1 .Lwalked29
        v_mul_f32 v3, v152, v16
        v_fma_f32 v3, v156, v17, v3
        v_fma_f32 v3, v160, v18, v3
        v_fma_f32 v3, v164, v19, v3
        v_mul_f32 v4, v153, v20
        v_fma_f32 v4, v157, v21, v4
        v_fma_f32 v4, v161, v22, v4
        v_fma_f32 v4, v165, v23, v4
        v_mul_f32 v5, v154, v24
        v_fma_f32 v5, v158, v25, v5
        v_fma_f32 v5, v162, v26, v5
        v_fma_f32 v5, v166, v27, v5
        v_mul_f32 v6, v155, v28
        v_fma_f32 v6, v159, v29, v6
        v_fma_f32 v6, v163, v30, v6
        v_fma_f32 v6, v167, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain30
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
.Lplain30:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 31
        s_cbranch_scc1 .Lwalked30
        v_mul_f32 v3, v156, v16
        v_fma_f32 v3, v160, v17, v3
        v_fma_f32 v3, v164, v18, v3
        v_fma_f32 v3, v168, v19, v3
        v_mul_f32 v4, v157, v20
        v_fma_f32 v4, v161, v21, v4
        v_fma_f32 v4, v165, v22, v4
        v_fma_f32 v4, v169, v23, v4
        v_mul_f32 v5, v158, v24
        v_fma_f32 v5, v162, v25, v5
        v_fma_f32 v5, v166, v26, v5
        v_fma_f32 v5, v170, v27, v5
        v_mul_f32 v6, v159, v28
        v_fma_f32 v6, v163, v29, v6
        v_fma_f32 v6, v167, v30, v6
        v_fma_f32 v6, v171, v31, v6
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
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lplain31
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
.Lplain31:
        global_store_dwordx4 v1, v[3:6], s[4:5]
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_cmp_eq_u32 s20, 32
        s_cbranch_scc1 .Lwalked31
        // a lone slice leaves the last three rows of its window; behind row i they are inputs i-2 to i
.Lwalked0:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[36:39], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[40:43], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[44:47], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked1:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[40:43], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[44:47], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[48:51], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked2:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[44:47], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[48:51], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[52:55], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked3:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[48:51], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[52:55], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[56:59], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked4:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[52:55], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[56:59], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[60:63], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked5:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[56:59], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[60:63], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[64:67], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked6:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[60:63], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[64:67], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[68:71], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked7:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[64:67], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[68:71], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[72:75], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked8:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[68:71], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[72:75], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[76:79], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked9:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[72:75], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[76:79], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[80:83], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked10:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[76:79], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[80:83], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[84:87], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked11:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[80:83], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[84:87], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[88:91], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked12:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[84:87], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[88:91], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[92:95], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked13:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[88:91], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[92:95], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[96:99], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked14:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[92:95], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[96:99], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[100:103], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked15:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[96:99], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[100:103], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[104:107], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked16:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[100:103], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[104:107], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[108:111], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked17:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[104:107], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[108:111], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[112:115], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked18:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[108:111], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[112:115], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[116:119], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked19:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[112:115], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[116:119], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[120:123], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked20:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[116:119], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[120:123], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[124:127], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked21:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[120:123], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[124:127], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[128:131], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked22:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[124:127], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[128:131], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[132:135], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked23:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[128:131], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[132:135], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[136:139], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked24:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[132:135], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[136:139], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[140:143], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked25:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[136:139], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[140:143], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[144:147], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked26:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[140:143], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[144:147], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[148:151], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked27:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[144:147], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[148:151], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[152:155], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked28:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[148:151], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[152:155], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[156:159], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked29:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[152:155], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[156:159], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[160:163], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked30:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[156:159], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[160:163], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[164:167], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lwalked31:
        s_cmp_gt_u32 s13, 32
        s_cbranch_scc1 .Lstored
        global_store_dwordx4 v1, v[160:163], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[164:167], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        global_store_dwordx4 v1, v[168:171], s[8:9]
        s_add_u32 s8, s8, s19
        s_addc_u32 s9, s9, 0
        s_branch .Lstored
.Lstored:
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
