// =============================================================================
// File: nano_unsure_delta_gfx1201_v1.s
// Description: Nano GDP over the rows of a run that may be taken back, or the state behind those that stay: four values of one head a wave.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_unsure_delta_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dword s31, s[0:1], 0x30
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s16, ttmp9, s14
        s_cmp_eq_u32 s13, 1
        s_cselect_b32 s16, ttmp9, s16
        s_mul_i32 s17, s16, s13
        s_sub_u32 s17, ttmp9, s17
        s_mul_i32 s46, s16, 16
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, 0
        s_load_dwordx4 s[20:23], s[8:9], 0x0
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Ldone
        s_add_u32 s20, s20, s15
        s_addc_u32 s21, s21, 0
        // bytes of a row of mixed words s26, of rates s27 and of answers s28
        s_mul_i32 s26, s12, 2816
        s_mul_i32 s46, s22, s26
        s_add_u32 s4, s4, s46
        s_addc_u32 s5, s5, 0
        s_mul_i32 s27, s12, 16
        s_mul_i32 s46, s22, s27
        s_add_u32 s6, s6, s46
        s_addc_u32 s7, s7, 0
        s_mul_i32 s28, s12, 256
        s_mul_i32 s46, s22, s28
        s_add_u32 s10, s10, s46
        s_addc_u32 s11, s11, 0
        // offsets in a row: the query's v2, the keys' v[3:5], the values' v[6:8], the rates' v[9:12], the state's v13, the answers' v14
        s_lshr_b32 s18, s17, 4
        s_lshl_b32 s34, s17, 4
        v_lshlrev_b32 v1, 4, v0
        s_lshl_b32 s35, s18, 9
        s_lshl_b32 s36, s12, 9
        v_add_nc_u32 v2, s35, v1
        v_add_nc_u32 v3, s36, v2
        v_add_nc_u32 v4, s36, v3
        v_add_nc_u32 v5, s36, v4
        s_lshl_b32 s37, s12, 11
        s_wait_alu 0xfffe
        s_add_u32 s37, s37, s34
        s_lshl_b32 s38, s12, 8
        s_wait_alu 0xfffe
        v_mov_b32 v6, s37
        v_add_nc_u32 v7, s38, v6
        v_add_nc_u32 v8, s38, v7
        s_lshl_b32 s39, s18, 2
        s_lshl_b32 s42, s12, 2
        s_wait_alu 0xfffe
        v_mov_b32 v9, s39
        v_add_nc_u32 v10, s42, v9
        v_add_nc_u32 v11, s42, v10
        v_add_nc_u32 v12, s42, v11
        s_lshl_b32 s43, s17, 11
        s_wait_alu 0xfffe
        v_add_nc_u32 v13, s43, v1
        v_mov_b32 v14, s34
        s_sub_u32 s29, s23, 1
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
        global_load_dwordx4 v[32:35], v13, s[20:21] offset:0
        global_load_dwordx4 v[36:39], v13, s[20:21] offset:512
        global_load_dwordx4 v[40:43], v13, s[20:21] offset:1024
        global_load_dwordx4 v[44:47], v13, s[20:21] offset:1536
        global_load_dwordx4 v[48:51], v3, s[4:5]
        global_load_dwordx4 v[52:55], v4, s[4:5]
        global_load_dwordx4 v[56:59], v5, s[4:5]
        global_load_dwordx4 v[60:63], v2, s[4:5]
        global_load_dwordx4 v[64:67], v6, s[4:5]
        global_load_dwordx4 v[68:71], v7, s[4:5]
        global_load_dwordx4 v[72:75], v8, s[4:5]
        global_load_dword v76, v9, s[6:7]
        global_load_dword v77, v10, s[6:7]
        global_load_dword v78, v11, s[6:7]
        global_load_dword v79, v12, s[6:7]
        // the next row, or the last one again
        s_cmp_eq_u32 s29, 0
        s_cselect_b32 s44, 0, s26
        s_cselect_b32 s45, 0, s27
        s_cselect_b32 s47, 0, 1
        s_add_u32 s4, s4, s44
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s45
        s_addc_u32 s7, s7, 0
        s_sub_u32 s29, s29, s47
        global_load_dwordx4 v[80:83], v3, s[4:5]
        global_load_dwordx4 v[84:87], v4, s[4:5]
        global_load_dwordx4 v[88:91], v5, s[4:5]
        global_load_dwordx4 v[92:95], v2, s[4:5]
        global_load_dwordx4 v[96:99], v6, s[4:5]
        global_load_dwordx4 v[100:103], v7, s[4:5]
        global_load_dwordx4 v[104:107], v8, s[4:5]
        global_load_dword v108, v9, s[6:7]
        global_load_dword v109, v10, s[6:7]
        global_load_dword v110, v11, s[6:7]
        global_load_dword v111, v12, s[6:7]
        // the next row, or the last one again
        s_cmp_eq_u32 s29, 0
        s_cselect_b32 s44, 0, s26
        s_cselect_b32 s45, 0, s27
        s_cselect_b32 s47, 0, 1
        s_add_u32 s4, s4, s44
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s45
        s_addc_u32 s7, s7, 0
        s_sub_u32 s29, s29, s47
.Lrow:
        s_wait_loadcnt 0xb
        v_mul_f32 v17, 0x3fb8aa3b, v76
        v_exp_f32 v17, v17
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
        v_sub_f32 v20, v64, v20
        v_sub_f32 v21, v65, v21
        v_sub_f32 v22, v66, v22
        v_sub_f32 v23, v67, v23
        v_mul_f32 v20, v77, v20
        v_mul_f32 v21, v77, v21
        v_mul_f32 v22, v77, v22
        v_mul_f32 v23, v77, v23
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
        v_sub_f32 v20, v68, v20
        v_sub_f32 v21, v69, v21
        v_sub_f32 v22, v70, v22
        v_sub_f32 v23, v71, v23
        v_mul_f32 v20, v78, v20
        v_mul_f32 v21, v78, v21
        v_mul_f32 v22, v78, v22
        v_mul_f32 v23, v78, v23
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
        v_sub_f32 v20, v72, v20
        v_sub_f32 v21, v73, v21
        v_sub_f32 v22, v74, v22
        v_sub_f32 v23, v75, v23
        v_mul_f32 v20, v79, v20
        v_mul_f32 v21, v79, v21
        v_mul_f32 v22, v79, v22
        v_mul_f32 v23, v79, v23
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
        s_cmp_lg_u32 s31, 0
        s_cbranch_scc1 .Lquiet0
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
        s_mov_b32 exec_lo, 1
        global_store_dwordx4 v14, v[20:23], s[10:11]
        s_mov_b32 exec_lo, -1
        s_add_u32 s10, s10, s28
        s_addc_u32 s11, s11, 0
.Lquiet0:
        s_sub_u32 s23, s23, 1
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lstepped
        global_load_dwordx4 v[48:51], v3, s[4:5]
        global_load_dwordx4 v[52:55], v4, s[4:5]
        global_load_dwordx4 v[56:59], v5, s[4:5]
        global_load_dwordx4 v[60:63], v2, s[4:5]
        global_load_dwordx4 v[64:67], v6, s[4:5]
        global_load_dwordx4 v[68:71], v7, s[4:5]
        global_load_dwordx4 v[72:75], v8, s[4:5]
        global_load_dword v76, v9, s[6:7]
        global_load_dword v77, v10, s[6:7]
        global_load_dword v78, v11, s[6:7]
        global_load_dword v79, v12, s[6:7]
        // the next row, or the last one again
        s_cmp_eq_u32 s29, 0
        s_cselect_b32 s44, 0, s26
        s_cselect_b32 s45, 0, s27
        s_cselect_b32 s47, 0, 1
        s_add_u32 s4, s4, s44
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s45
        s_addc_u32 s7, s7, 0
        s_sub_u32 s29, s29, s47
        s_wait_loadcnt 0xb
        v_mul_f32 v17, 0x3fb8aa3b, v108
        v_exp_f32 v17, v17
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
        v_mul_f32 v20, v32, v80
        v_mul_f32 v21, v36, v80
        v_mul_f32 v22, v40, v80
        v_mul_f32 v23, v44, v80
        v_fma_f32 v20, v33, v81, v20
        v_fma_f32 v21, v37, v81, v21
        v_fma_f32 v22, v41, v81, v22
        v_fma_f32 v23, v45, v81, v23
        v_fma_f32 v20, v34, v82, v20
        v_fma_f32 v21, v38, v82, v21
        v_fma_f32 v22, v42, v82, v22
        v_fma_f32 v23, v46, v82, v23
        v_fma_f32 v20, v35, v83, v20
        v_fma_f32 v21, v39, v83, v21
        v_fma_f32 v22, v43, v83, v22
        v_fma_f32 v23, v47, v83, v23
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
        v_sub_f32 v20, v96, v20
        v_sub_f32 v21, v97, v21
        v_sub_f32 v22, v98, v22
        v_sub_f32 v23, v99, v23
        v_mul_f32 v20, v109, v20
        v_mul_f32 v21, v109, v21
        v_mul_f32 v22, v109, v22
        v_mul_f32 v23, v109, v23
        v_fma_f32 v32, v20, v80, v32
        v_fma_f32 v33, v20, v81, v33
        v_fma_f32 v34, v20, v82, v34
        v_fma_f32 v35, v20, v83, v35
        v_fma_f32 v36, v21, v80, v36
        v_fma_f32 v37, v21, v81, v37
        v_fma_f32 v38, v21, v82, v38
        v_fma_f32 v39, v21, v83, v39
        v_fma_f32 v40, v22, v80, v40
        v_fma_f32 v41, v22, v81, v41
        v_fma_f32 v42, v22, v82, v42
        v_fma_f32 v43, v22, v83, v43
        v_fma_f32 v44, v23, v80, v44
        v_fma_f32 v45, v23, v81, v45
        v_fma_f32 v46, v23, v82, v46
        v_fma_f32 v47, v23, v83, v47
        v_mul_f32 v20, v32, v84
        v_mul_f32 v21, v36, v84
        v_mul_f32 v22, v40, v84
        v_mul_f32 v23, v44, v84
        v_fma_f32 v20, v33, v85, v20
        v_fma_f32 v21, v37, v85, v21
        v_fma_f32 v22, v41, v85, v22
        v_fma_f32 v23, v45, v85, v23
        v_fma_f32 v20, v34, v86, v20
        v_fma_f32 v21, v38, v86, v21
        v_fma_f32 v22, v42, v86, v22
        v_fma_f32 v23, v46, v86, v23
        v_fma_f32 v20, v35, v87, v20
        v_fma_f32 v21, v39, v87, v21
        v_fma_f32 v22, v43, v87, v22
        v_fma_f32 v23, v47, v87, v23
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
        v_sub_f32 v20, v100, v20
        v_sub_f32 v21, v101, v21
        v_sub_f32 v22, v102, v22
        v_sub_f32 v23, v103, v23
        v_mul_f32 v20, v110, v20
        v_mul_f32 v21, v110, v21
        v_mul_f32 v22, v110, v22
        v_mul_f32 v23, v110, v23
        v_fma_f32 v32, v20, v84, v32
        v_fma_f32 v33, v20, v85, v33
        v_fma_f32 v34, v20, v86, v34
        v_fma_f32 v35, v20, v87, v35
        v_fma_f32 v36, v21, v84, v36
        v_fma_f32 v37, v21, v85, v37
        v_fma_f32 v38, v21, v86, v38
        v_fma_f32 v39, v21, v87, v39
        v_fma_f32 v40, v22, v84, v40
        v_fma_f32 v41, v22, v85, v41
        v_fma_f32 v42, v22, v86, v42
        v_fma_f32 v43, v22, v87, v43
        v_fma_f32 v44, v23, v84, v44
        v_fma_f32 v45, v23, v85, v45
        v_fma_f32 v46, v23, v86, v46
        v_fma_f32 v47, v23, v87, v47
        v_mul_f32 v20, v32, v88
        v_mul_f32 v21, v36, v88
        v_mul_f32 v22, v40, v88
        v_mul_f32 v23, v44, v88
        v_fma_f32 v20, v33, v89, v20
        v_fma_f32 v21, v37, v89, v21
        v_fma_f32 v22, v41, v89, v22
        v_fma_f32 v23, v45, v89, v23
        v_fma_f32 v20, v34, v90, v20
        v_fma_f32 v21, v38, v90, v21
        v_fma_f32 v22, v42, v90, v22
        v_fma_f32 v23, v46, v90, v23
        v_fma_f32 v20, v35, v91, v20
        v_fma_f32 v21, v39, v91, v21
        v_fma_f32 v22, v43, v91, v22
        v_fma_f32 v23, v47, v91, v23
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
        v_sub_f32 v20, v104, v20
        v_sub_f32 v21, v105, v21
        v_sub_f32 v22, v106, v22
        v_sub_f32 v23, v107, v23
        v_mul_f32 v20, v111, v20
        v_mul_f32 v21, v111, v21
        v_mul_f32 v22, v111, v22
        v_mul_f32 v23, v111, v23
        v_fma_f32 v32, v20, v88, v32
        v_fma_f32 v33, v20, v89, v33
        v_fma_f32 v34, v20, v90, v34
        v_fma_f32 v35, v20, v91, v35
        v_fma_f32 v36, v21, v88, v36
        v_fma_f32 v37, v21, v89, v37
        v_fma_f32 v38, v21, v90, v38
        v_fma_f32 v39, v21, v91, v39
        v_fma_f32 v40, v22, v88, v40
        v_fma_f32 v41, v22, v89, v41
        v_fma_f32 v42, v22, v90, v42
        v_fma_f32 v43, v22, v91, v43
        v_fma_f32 v44, v23, v88, v44
        v_fma_f32 v45, v23, v89, v45
        v_fma_f32 v46, v23, v90, v46
        v_fma_f32 v47, v23, v91, v47
        s_cmp_lg_u32 s31, 0
        s_cbranch_scc1 .Lquiet1
        v_mul_f32 v20, v32, v92
        v_mul_f32 v21, v36, v92
        v_mul_f32 v22, v40, v92
        v_mul_f32 v23, v44, v92
        v_fma_f32 v20, v33, v93, v20
        v_fma_f32 v21, v37, v93, v21
        v_fma_f32 v22, v41, v93, v22
        v_fma_f32 v23, v45, v93, v23
        v_fma_f32 v20, v34, v94, v20
        v_fma_f32 v21, v38, v94, v21
        v_fma_f32 v22, v42, v94, v22
        v_fma_f32 v23, v46, v94, v23
        v_fma_f32 v20, v35, v95, v20
        v_fma_f32 v21, v39, v95, v21
        v_fma_f32 v22, v43, v95, v22
        v_fma_f32 v23, v47, v95, v23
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
        s_mov_b32 exec_lo, 1
        global_store_dwordx4 v14, v[20:23], s[10:11]
        s_mov_b32 exec_lo, -1
        s_add_u32 s10, s10, s28
        s_addc_u32 s11, s11, 0
.Lquiet1:
        s_sub_u32 s23, s23, 1
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lstepped
        global_load_dwordx4 v[80:83], v3, s[4:5]
        global_load_dwordx4 v[84:87], v4, s[4:5]
        global_load_dwordx4 v[88:91], v5, s[4:5]
        global_load_dwordx4 v[92:95], v2, s[4:5]
        global_load_dwordx4 v[96:99], v6, s[4:5]
        global_load_dwordx4 v[100:103], v7, s[4:5]
        global_load_dwordx4 v[104:107], v8, s[4:5]
        global_load_dword v108, v9, s[6:7]
        global_load_dword v109, v10, s[6:7]
        global_load_dword v110, v11, s[6:7]
        global_load_dword v111, v12, s[6:7]
        // the next row, or the last one again
        s_cmp_eq_u32 s29, 0
        s_cselect_b32 s44, 0, s26
        s_cselect_b32 s45, 0, s27
        s_cselect_b32 s47, 0, 1
        s_add_u32 s4, s4, s44
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s45
        s_addc_u32 s7, s7, 0
        s_sub_u32 s29, s29, s47
        s_branch .Lrow
.Lstepped:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_eq_u32 s31, 0
        s_cbranch_scc1 .Ldone
        global_store_dwordx4 v13, v[32:35], s[20:21] offset:0
        global_store_dwordx4 v13, v[36:39], s[20:21] offset:512
        global_store_dwordx4 v13, v[40:43], s[20:21] offset:1024
        global_store_dwordx4 v13, v[44:47], s[20:21] offset:1536
.Ldone:
        s_endpgm
