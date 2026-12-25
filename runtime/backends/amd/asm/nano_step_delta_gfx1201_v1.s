// =============================================================================
// File: nano_step_delta_gfx1201_v1.s
// Description: Nano GDP for one token a seat: four values of one head a wave.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_step_delta_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s16, ttmp9, s14
        s_cmp_eq_u32 s13, 1
        s_cselect_b32 s16, ttmp9, s16
        s_mul_i32 s17, s16, s13
        s_sub_u32 s17, ttmp9, s17
        s_mul_i32 s46, s16, 32
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, 0
        s_load_dwordx2 s[20:21], s[8:9], 0x0
        // bytes of a row of mixed words, of rates and of answers
        s_mul_i32 s22, s12, 2816
        s_mul_i32 s46, s16, s22
        s_add_u32 s4, s4, s46
        s_addc_u32 s5, s5, 0
        s_mul_i32 s22, s12, 16
        s_mul_i32 s46, s16, s22
        s_add_u32 s6, s6, s46
        s_addc_u32 s7, s7, 0
        s_mul_i32 s22, s12, 256
        s_mul_i32 s46, s16, s22
        s_add_u32 s10, s10, s46
        s_addc_u32 s11, s11, 0
        s_lshr_b32 s18, s17, 4
        s_lshl_b32 s23, s17, 4
        s_lshl_b32 s26, s18, 2
        s_lshl_b32 s27, s12, 2
        // the values behind four bands of keys, and the rates
        s_lshl_b32 s28, s12, 11
        s_add_u32 s28, s28, s23
        s_lshl_b32 s29, s12, 8
        s_load_dwordx4 s[48:51], s[4:5], s28
        s_add_u32 s28, s28, s29
        s_load_dwordx4 s[52:55], s[4:5], s28
        s_add_u32 s28, s28, s29
        s_load_dwordx4 s[56:59], s[4:5], s28
        s_add_u32 s28, s28, s29
        s_load_dword s60, s[6:7], s26
        s_add_u32 s26, s26, s27
        s_load_dword s61, s[6:7], s26
        s_add_u32 s26, s26, s27
        s_load_dword s62, s[6:7], s26
        s_add_u32 s26, s26, s27
        s_load_dword s63, s[6:7], s26
        s_add_u32 s26, s26, s27
        v_lshlrev_b32 v1, 4, v0
        s_lshl_b32 s22, s18, 9
        v_add_nc_u32 v2, s22, v1
        s_lshl_b32 s22, s12, 9
        global_load_dwordx4 v[60:63], v2, s[4:5]
        s_wait_alu 0xfffe
        v_add_nc_u32 v2, s22, v2
        global_load_dwordx4 v[48:51], v2, s[4:5]
        v_add_nc_u32 v2, s22, v2
        global_load_dwordx4 v[52:55], v2, s[4:5]
        v_add_nc_u32 v2, s22, v2
        global_load_dwordx4 v[56:59], v2, s[4:5]
        s_lshl_b32 s22, s17, 11
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s22, v1
        s_wait_kmcnt 0x0
        s_add_u32 s20, s20, s15
        s_addc_u32 s21, s21, 0
        global_load_dwordx4 v[32:35], v5, s[20:21] offset:0
        global_load_dwordx4 v[36:39], v5, s[20:21] offset:512
        global_load_dwordx4 v[40:43], v5, s[20:21] offset:1024
        global_load_dwordx4 v[44:47], v5, s[20:21] offset:1536
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
        v_mov_b32 v17, s60
        v_mul_f32 v17, 0x3fb8aa3b, v17
        v_exp_f32 v17, v17
        s_wait_loadcnt 0x0
        v_mul_f32 v32, v17, v32
        v_mul_f32 v33, v17, v33
        v_mul_f32 v34, v17, v34
        v_mul_f32 v35, v17, v35
        v_mul_f32 v36, v17, v36
        v_mul_f32 v37, v17, v37
        v_mul_f32 v38, v17, v38
        v_mul_f32 v39, v17, v39
        v_mul_f32 v40, v17, v40
        v_mul_f32 v41, v17, v41
        v_mul_f32 v42, v17, v42
        v_mul_f32 v43, v17, v43
        v_mul_f32 v44, v17, v44
        v_mul_f32 v45, v17, v45
        v_mul_f32 v46, v17, v46
        v_mul_f32 v47, v17, v47
        v_mul_f32 v20, v32, v48
        v_mul_f32 v21, v36, v48
        v_mul_f32 v22, v40, v48
        v_mul_f32 v23, v44, v48
        v_fma_f32 v20, v33, v49, v20
        v_fma_f32 v21, v37, v49, v21
        v_fma_f32 v22, v41, v49, v22
        v_fma_f32 v23, v45, v49, v23
        v_fma_f32 v20, v34, v50, v20
        v_fma_f32 v21, v38, v50, v21
        v_fma_f32 v22, v42, v50, v22
        v_fma_f32 v23, v46, v50, v23
        v_fma_f32 v20, v35, v51, v20
        v_fma_f32 v21, v39, v51, v21
        v_fma_f32 v22, v43, v51, v22
        v_fma_f32 v23, v47, v51, v23
        v_add_f32_dpp v20, v20, v20 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v24, v20, s24, s25
        v_permlanex16_b32 v25, v21, s24, s25
        v_permlanex16_b32 v26, v22, s24, s25
        v_permlanex16_b32 v27, v23, s24, s25
        v_add_f32 v20, v24, v20
        v_add_f32 v21, v25, v21
        v_add_f32 v22, v26, v22
        v_add_f32 v23, v27, v23
        v_sub_f32 v20, s48, v20
        v_sub_f32 v21, s49, v21
        v_sub_f32 v22, s50, v22
        v_sub_f32 v23, s51, v23
        v_mul_f32 v20, s61, v20
        v_mul_f32 v21, s61, v21
        v_mul_f32 v22, s61, v22
        v_mul_f32 v23, s61, v23
        v_fma_f32 v32, v20, v48, v32
        v_fma_f32 v33, v20, v49, v33
        v_fma_f32 v34, v20, v50, v34
        v_fma_f32 v35, v20, v51, v35
        v_fma_f32 v36, v21, v48, v36
        v_fma_f32 v37, v21, v49, v37
        v_fma_f32 v38, v21, v50, v38
        v_fma_f32 v39, v21, v51, v39
        v_fma_f32 v40, v22, v48, v40
        v_fma_f32 v41, v22, v49, v41
        v_fma_f32 v42, v22, v50, v42
        v_fma_f32 v43, v22, v51, v43
        v_fma_f32 v44, v23, v48, v44
        v_fma_f32 v45, v23, v49, v45
        v_fma_f32 v46, v23, v50, v46
        v_fma_f32 v47, v23, v51, v47
        v_mul_f32 v20, v32, v52
        v_mul_f32 v21, v36, v52
        v_mul_f32 v22, v40, v52
        v_mul_f32 v23, v44, v52
        v_fma_f32 v20, v33, v53, v20
        v_fma_f32 v21, v37, v53, v21
        v_fma_f32 v22, v41, v53, v22
        v_fma_f32 v23, v45, v53, v23
        v_fma_f32 v20, v34, v54, v20
        v_fma_f32 v21, v38, v54, v21
        v_fma_f32 v22, v42, v54, v22
        v_fma_f32 v23, v46, v54, v23
        v_fma_f32 v20, v35, v55, v20
        v_fma_f32 v21, v39, v55, v21
        v_fma_f32 v22, v43, v55, v22
        v_fma_f32 v23, v47, v55, v23
        v_add_f32_dpp v20, v20, v20 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v24, v20, s24, s25
        v_permlanex16_b32 v25, v21, s24, s25
        v_permlanex16_b32 v26, v22, s24, s25
        v_permlanex16_b32 v27, v23, s24, s25
        v_add_f32 v20, v24, v20
        v_add_f32 v21, v25, v21
        v_add_f32 v22, v26, v22
        v_add_f32 v23, v27, v23
        v_sub_f32 v20, s52, v20
        v_sub_f32 v21, s53, v21
        v_sub_f32 v22, s54, v22
        v_sub_f32 v23, s55, v23
        v_mul_f32 v20, s62, v20
        v_mul_f32 v21, s62, v21
        v_mul_f32 v22, s62, v22
        v_mul_f32 v23, s62, v23
        v_fma_f32 v32, v20, v52, v32
        v_fma_f32 v33, v20, v53, v33
        v_fma_f32 v34, v20, v54, v34
        v_fma_f32 v35, v20, v55, v35
        v_fma_f32 v36, v21, v52, v36
        v_fma_f32 v37, v21, v53, v37
        v_fma_f32 v38, v21, v54, v38
        v_fma_f32 v39, v21, v55, v39
        v_fma_f32 v40, v22, v52, v40
        v_fma_f32 v41, v22, v53, v41
        v_fma_f32 v42, v22, v54, v42
        v_fma_f32 v43, v22, v55, v43
        v_fma_f32 v44, v23, v52, v44
        v_fma_f32 v45, v23, v53, v45
        v_fma_f32 v46, v23, v54, v46
        v_fma_f32 v47, v23, v55, v47
        v_mul_f32 v20, v32, v56
        v_mul_f32 v21, v36, v56
        v_mul_f32 v22, v40, v56
        v_mul_f32 v23, v44, v56
        v_fma_f32 v20, v33, v57, v20
        v_fma_f32 v21, v37, v57, v21
        v_fma_f32 v22, v41, v57, v22
        v_fma_f32 v23, v45, v57, v23
        v_fma_f32 v20, v34, v58, v20
        v_fma_f32 v21, v38, v58, v21
        v_fma_f32 v22, v42, v58, v22
        v_fma_f32 v23, v46, v58, v23
        v_fma_f32 v20, v35, v59, v20
        v_fma_f32 v21, v39, v59, v21
        v_fma_f32 v22, v43, v59, v22
        v_fma_f32 v23, v47, v59, v23
        v_add_f32_dpp v20, v20, v20 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v24, v20, s24, s25
        v_permlanex16_b32 v25, v21, s24, s25
        v_permlanex16_b32 v26, v22, s24, s25
        v_permlanex16_b32 v27, v23, s24, s25
        v_add_f32 v20, v24, v20
        v_add_f32 v21, v25, v21
        v_add_f32 v22, v26, v22
        v_add_f32 v23, v27, v23
        v_sub_f32 v20, s56, v20
        v_sub_f32 v21, s57, v21
        v_sub_f32 v22, s58, v22
        v_sub_f32 v23, s59, v23
        v_mul_f32 v20, s63, v20
        v_mul_f32 v21, s63, v21
        v_mul_f32 v22, s63, v22
        v_mul_f32 v23, s63, v23
        v_fma_f32 v32, v20, v56, v32
        v_fma_f32 v33, v20, v57, v33
        v_fma_f32 v34, v20, v58, v34
        v_fma_f32 v35, v20, v59, v35
        v_fma_f32 v36, v21, v56, v36
        v_fma_f32 v37, v21, v57, v37
        v_fma_f32 v38, v21, v58, v38
        v_fma_f32 v39, v21, v59, v39
        v_fma_f32 v40, v22, v56, v40
        v_fma_f32 v41, v22, v57, v41
        v_fma_f32 v42, v22, v58, v42
        v_fma_f32 v43, v22, v59, v43
        v_fma_f32 v44, v23, v56, v44
        v_fma_f32 v45, v23, v57, v45
        v_fma_f32 v46, v23, v58, v46
        v_fma_f32 v47, v23, v59, v47
        v_mul_f32 v20, v32, v60
        v_mul_f32 v21, v36, v60
        v_mul_f32 v22, v40, v60
        v_mul_f32 v23, v44, v60
        v_fma_f32 v20, v33, v61, v20
        v_fma_f32 v21, v37, v61, v21
        v_fma_f32 v22, v41, v61, v22
        v_fma_f32 v23, v45, v61, v23
        v_fma_f32 v20, v34, v62, v20
        v_fma_f32 v21, v38, v62, v21
        v_fma_f32 v22, v42, v62, v22
        v_fma_f32 v23, v46, v62, v23
        v_fma_f32 v20, v35, v63, v20
        v_fma_f32 v21, v39, v63, v21
        v_fma_f32 v22, v43, v63, v22
        v_fma_f32 v23, v47, v63, v23
        v_add_f32_dpp v20, v20, v20 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v24, v20, s24, s25
        v_permlanex16_b32 v25, v21, s24, s25
        v_permlanex16_b32 v26, v22, s24, s25
        v_permlanex16_b32 v27, v23, s24, s25
        v_add_f32 v20, v24, v20
        v_add_f32 v21, v25, v21
        v_add_f32 v22, v26, v22
        v_add_f32 v23, v27, v23
        v_mul_f32 v20, 0x3db504f3, v20
        v_mul_f32 v21, 0x3db504f3, v21
        v_mul_f32 v22, 0x3db504f3, v22
        v_mul_f32 v23, 0x3db504f3, v23
        global_store_dwordx4 v5, v[32:35], s[20:21] offset:0
        global_store_dwordx4 v5, v[36:39], s[20:21] offset:512
        global_store_dwordx4 v5, v[40:43], s[20:21] offset:1024
        global_store_dwordx4 v5, v[44:47], s[20:21] offset:1536
        v_mov_b32 v6, s23
        s_mov_b32 exec_lo, 1
        global_store_dwordx4 v6, v[20:23], s[10:11]
        s_endpgm
