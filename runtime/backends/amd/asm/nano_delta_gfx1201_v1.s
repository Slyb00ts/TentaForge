// =============================================================================
// File: nano_delta_gfx1201_v1.s
// Description: Nano GDP. One wave for four values of a local head, four neighbours a group. The state rows stay in registers across the entire pass, and the rows ahead load while one is stepped.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_delta_gfx1201_v1.s
// =============================================================================

        .text
        // mixed, rates, the seat's entry, output, local heads, tokens, where the state begins in the record
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        v_lshrrev_b32 v1, 5, v0
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_load_dwordx2 s[30:31], s[8:9], 0x0
        s_mov_b32 s32, s14
        v_readfirstlane_b32 s15, v1
        s_lshl_b32 s14, ttmp9, 2
        s_add_u32 s14, s14, s15
        s_lshl_b32 s14, s14, 2
        s_lshr_b32 s15, s14, 6
        s_wait_kmcnt 0x0
        s_add_u32 s8, s30, s32
        s_addc_u32 s9, s31, 0
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Ldone
        s_cmp_ge_u32 s15, s12
        s_cbranch_scc1 .Ldone
        s_cmp_gt_u32 s12, 24
        s_cbranch_scc1 .Ldone
        // the wave's first value s14, its head s15; each lane's value of the four v2
        // offsets in a row: the state's v5, the keys' v[26:28], the query's v29, the values' v[36:38], the rates' v[44:47], the answer's v6
        s_lshl_b32 s16, s14, 9
        v_lshlrev_b32 v1, 4, v0
        v_add_u32 v5, s16, v1
        v_bfe_u32 v2, v0, 3, 1
        v_bfe_u32 v3, v0, 2, 1
        v_lshl_add_u32 v2, v3, 1, v2
        v_lshlrev_b32 v2, 2, v2
        s_lshl_b32 s17, s15, 9
        s_wait_alu 0xfffe
        v_add_u32 v29, s17, v1
        s_lshl_b32 s18, s12, 9
        v_add_u32 v26, s18, v29
        v_add_u32 v27, s18, v26
        v_add_u32 v28, s18, v27
        s_lshl_b32 s16, s14, 2
        s_wait_alu 0xfffe
        v_add_u32 v6, s16, v2
        s_lshl_b32 s21, s12, 11
        v_add_u32 v36, s21, v6
        s_lshl_b32 s19, s12, 8
        s_wait_alu 0xfffe
        v_add_u32 v37, s19, v36
        v_add_u32 v38, s19, v37
        s_lshl_b32 s17, s15, 2
        s_wait_alu 0xfffe
        v_mov_b32 v44, s17
        s_lshl_b32 s20, s12, 2
        s_wait_alu 0xfffe
        v_add_u32 v45, s20, v44
        v_add_u32 v46, s20, v45
        v_add_u32 v47, s20, v46
        s_mul_i32 s22, s12, 2816
        s_lshl_b32 s23, s12, 4
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
        s_mov_b32 s34, 0xff00ff00
        s_mov_b32 s35, 0xf0f0f0f0
        s_sub_u32 s26, s13, 1
        global_load_dwordx4 v[8:11], v5, s[8:9] offset:0
        global_load_dwordx4 v[12:15], v5, s[8:9] offset:512
        global_load_dwordx4 v[16:19], v5, s[8:9] offset:1024
        global_load_dwordx4 v[20:23], v5, s[8:9] offset:1536
        global_load_dword v68, v44, s[6:7]
        global_load_dwordx4 v[49:52], v26, s[4:5]
        global_load_dword v65, v36, s[4:5]
        global_load_dword v69, v45, s[6:7]
        global_load_dwordx4 v[53:56], v27, s[4:5]
        global_load_dword v66, v37, s[4:5]
        global_load_dword v70, v46, s[6:7]
        global_load_dwordx4 v[57:60], v28, s[4:5]
        global_load_dword v67, v38, s[4:5]
        global_load_dword v71, v47, s[6:7]
        global_load_dwordx4 v[61:64], v29, s[4:5]
        // the next row, or the last one again
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s27, 0, s22
        s_cselect_b32 s28, 0, s23
        s_cselect_b32 s29, 0, 1
        s_add_u32 s4, s4, s27
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s28
        s_addc_u32 s7, s7, 0
        s_sub_u32 s26, s26, s29
        global_load_dword v92, v44, s[6:7]
        global_load_dwordx4 v[73:76], v26, s[4:5]
        global_load_dword v89, v36, s[4:5]
        global_load_dword v93, v45, s[6:7]
        global_load_dwordx4 v[77:80], v27, s[4:5]
        global_load_dword v90, v37, s[4:5]
        global_load_dword v94, v46, s[6:7]
        global_load_dwordx4 v[81:84], v28, s[4:5]
        global_load_dword v91, v38, s[4:5]
        global_load_dword v95, v47, s[6:7]
        global_load_dwordx4 v[85:88], v29, s[4:5]
        // the next row, or the last one again
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s27, 0, s22
        s_cselect_b32 s28, 0, s23
        s_cselect_b32 s29, 0, 1
        s_add_u32 s4, s4, s27
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s28
        s_addc_u32 s7, s7, 0
        s_sub_u32 s26, s26, s29
        global_load_dword v116, v44, s[6:7]
        global_load_dwordx4 v[97:100], v26, s[4:5]
        global_load_dword v113, v36, s[4:5]
        global_load_dword v117, v45, s[6:7]
        global_load_dwordx4 v[101:104], v27, s[4:5]
        global_load_dword v114, v37, s[4:5]
        global_load_dword v118, v46, s[6:7]
        global_load_dwordx4 v[105:108], v28, s[4:5]
        global_load_dword v115, v38, s[4:5]
        global_load_dword v119, v47, s[6:7]
        global_load_dwordx4 v[109:112], v29, s[4:5]
        // the next row, or the last one again
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s27, 0, s22
        s_cselect_b32 s28, 0, s23
        s_cselect_b32 s29, 0, 1
        s_add_u32 s4, s4, s27
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s28
        s_addc_u32 s7, s7, 0
        s_sub_u32 s26, s26, s29
        global_load_dword v140, v44, s[6:7]
        global_load_dwordx4 v[121:124], v26, s[4:5]
        global_load_dword v137, v36, s[4:5]
        global_load_dword v141, v45, s[6:7]
        global_load_dwordx4 v[125:128], v27, s[4:5]
        global_load_dword v138, v37, s[4:5]
        global_load_dword v142, v46, s[6:7]
        global_load_dwordx4 v[129:132], v28, s[4:5]
        global_load_dword v139, v38, s[4:5]
        global_load_dword v143, v47, s[6:7]
        global_load_dwordx4 v[133:136], v29, s[4:5]
        // the next row, or the last one again
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s27, 0, s22
        s_cselect_b32 s28, 0, s23
        s_cselect_b32 s29, 0, 1
        s_add_u32 s4, s4, s27
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s28
        s_addc_u32 s7, s7, 0
        s_sub_u32 s26, s26, s29
.Ltoken:
        s_wait_loadcnt 0x21
        v_mul_f32 v30, 0x3fb8aa3b, v68
        v_exp_f32 v30, v30
        v_mov_b32 v31, v30
        v_dual_mul_f32 v8, v8, v30 :: v_dual_mul_f32 v9, v9, v31
        v_dual_mul_f32 v10, v10, v30 :: v_dual_mul_f32 v11, v11, v31
        v_dual_mul_f32 v12, v12, v30 :: v_dual_mul_f32 v13, v13, v31
        v_dual_mul_f32 v14, v14, v30 :: v_dual_mul_f32 v15, v15, v31
        v_dual_mul_f32 v16, v16, v30 :: v_dual_mul_f32 v17, v17, v31
        v_dual_mul_f32 v18, v18, v30 :: v_dual_mul_f32 v19, v19, v31
        v_dual_mul_f32 v20, v20, v30 :: v_dual_mul_f32 v21, v21, v31
        v_dual_mul_f32 v22, v22, v30 :: v_dual_mul_f32 v23, v23, v31
        v_dual_mul_f32 v32, v8, v49 :: v_dual_mul_f32 v33, v49, v12
        v_dual_mul_f32 v34, v16, v49 :: v_dual_mul_f32 v35, v49, v20
        v_dual_fmac_f32 v32, v9, v50 :: v_dual_fmac_f32 v33, v50, v13
        v_dual_fmac_f32 v34, v17, v50 :: v_dual_fmac_f32 v35, v50, v21
        v_dual_fmac_f32 v32, v10, v51 :: v_dual_fmac_f32 v33, v51, v14
        v_dual_fmac_f32 v34, v18, v51 :: v_dual_fmac_f32 v35, v51, v22
        v_dual_fmac_f32 v32, v11, v52 :: v_dual_fmac_f32 v33, v52, v15
        v_dual_fmac_f32 v34, v19, v52 :: v_dual_fmac_f32 v35, v52, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_sub_f32 v32, v65, v32
        v_mul_f32 v32, v69, v32
        v_mov_b32_dpp v40, v32 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v41, v32 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v42, v32 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v43, v32 row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v8, v40, v49 :: v_dual_fmac_f32 v13, v41, v50
        v_dual_fmac_f32 v9, v40, v50 :: v_dual_fmac_f32 v12, v41, v49
        v_dual_fmac_f32 v10, v40, v51 :: v_dual_fmac_f32 v15, v41, v52
        v_dual_fmac_f32 v11, v40, v52 :: v_dual_fmac_f32 v14, v41, v51
        v_dual_fmac_f32 v16, v42, v49 :: v_dual_fmac_f32 v21, v43, v50
        v_dual_fmac_f32 v17, v42, v50 :: v_dual_fmac_f32 v20, v43, v49
        v_dual_fmac_f32 v18, v42, v51 :: v_dual_fmac_f32 v23, v43, v52
        v_dual_fmac_f32 v19, v42, v52 :: v_dual_fmac_f32 v22, v43, v51
        v_dual_mul_f32 v32, v8, v53 :: v_dual_mul_f32 v33, v53, v12
        v_dual_mul_f32 v34, v16, v53 :: v_dual_mul_f32 v35, v53, v20
        v_dual_fmac_f32 v32, v9, v54 :: v_dual_fmac_f32 v33, v54, v13
        v_dual_fmac_f32 v34, v17, v54 :: v_dual_fmac_f32 v35, v54, v21
        v_dual_fmac_f32 v32, v10, v55 :: v_dual_fmac_f32 v33, v55, v14
        v_dual_fmac_f32 v34, v18, v55 :: v_dual_fmac_f32 v35, v55, v22
        v_dual_fmac_f32 v32, v11, v56 :: v_dual_fmac_f32 v33, v56, v15
        v_dual_fmac_f32 v34, v19, v56 :: v_dual_fmac_f32 v35, v56, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_sub_f32 v32, v66, v32
        v_mul_f32 v32, v70, v32
        v_mov_b32_dpp v40, v32 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v41, v32 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v42, v32 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v43, v32 row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v8, v40, v53 :: v_dual_fmac_f32 v13, v41, v54
        v_dual_fmac_f32 v9, v40, v54 :: v_dual_fmac_f32 v12, v41, v53
        v_dual_fmac_f32 v10, v40, v55 :: v_dual_fmac_f32 v15, v41, v56
        v_dual_fmac_f32 v11, v40, v56 :: v_dual_fmac_f32 v14, v41, v55
        v_dual_fmac_f32 v16, v42, v53 :: v_dual_fmac_f32 v21, v43, v54
        v_dual_fmac_f32 v17, v42, v54 :: v_dual_fmac_f32 v20, v43, v53
        v_dual_fmac_f32 v18, v42, v55 :: v_dual_fmac_f32 v23, v43, v56
        v_dual_fmac_f32 v19, v42, v56 :: v_dual_fmac_f32 v22, v43, v55
        v_dual_mul_f32 v32, v8, v57 :: v_dual_mul_f32 v33, v57, v12
        v_dual_mul_f32 v34, v16, v57 :: v_dual_mul_f32 v35, v57, v20
        v_dual_fmac_f32 v32, v9, v58 :: v_dual_fmac_f32 v33, v58, v13
        v_dual_fmac_f32 v34, v17, v58 :: v_dual_fmac_f32 v35, v58, v21
        v_dual_fmac_f32 v32, v10, v59 :: v_dual_fmac_f32 v33, v59, v14
        v_dual_fmac_f32 v34, v18, v59 :: v_dual_fmac_f32 v35, v59, v22
        v_dual_fmac_f32 v32, v11, v60 :: v_dual_fmac_f32 v33, v60, v15
        v_dual_fmac_f32 v34, v19, v60 :: v_dual_fmac_f32 v35, v60, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_sub_f32 v32, v67, v32
        v_mul_f32 v32, v71, v32
        v_mov_b32_dpp v40, v32 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v41, v32 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v42, v32 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v43, v32 row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v8, v40, v57 :: v_dual_fmac_f32 v13, v41, v58
        v_dual_fmac_f32 v9, v40, v58 :: v_dual_fmac_f32 v12, v41, v57
        v_dual_fmac_f32 v10, v40, v59 :: v_dual_fmac_f32 v15, v41, v60
        v_dual_fmac_f32 v11, v40, v60 :: v_dual_fmac_f32 v14, v41, v59
        v_dual_fmac_f32 v16, v42, v57 :: v_dual_fmac_f32 v21, v43, v58
        v_dual_fmac_f32 v17, v42, v58 :: v_dual_fmac_f32 v20, v43, v57
        v_dual_fmac_f32 v18, v42, v59 :: v_dual_fmac_f32 v23, v43, v60
        v_dual_fmac_f32 v19, v42, v60 :: v_dual_fmac_f32 v22, v43, v59
        v_dual_mul_f32 v32, v8, v61 :: v_dual_mul_f32 v33, v61, v12
        v_dual_mul_f32 v34, v16, v61 :: v_dual_mul_f32 v35, v61, v20
        v_dual_fmac_f32 v32, v9, v62 :: v_dual_fmac_f32 v33, v62, v13
        v_dual_fmac_f32 v34, v17, v62 :: v_dual_fmac_f32 v35, v62, v21
        v_dual_fmac_f32 v32, v10, v63 :: v_dual_fmac_f32 v33, v63, v14
        v_dual_fmac_f32 v34, v18, v63 :: v_dual_fmac_f32 v35, v63, v22
        v_dual_fmac_f32 v32, v11, v64 :: v_dual_fmac_f32 v33, v64, v15
        v_dual_fmac_f32 v34, v19, v64 :: v_dual_fmac_f32 v35, v64, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_mul_f32 v32, 0x3db504f3, v32
        s_mov_b32 exec_lo, 0x1111
        global_store_dword v6, v32, s[10:11]
        s_mov_b32 exec_lo, -1
        s_add_u32 s10, s10, s19
        s_addc_u32 s11, s11, 0
        s_sub_u32 s13, s13, 1
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Lstepped
        global_load_dword v68, v44, s[6:7]
        global_load_dwordx4 v[49:52], v26, s[4:5]
        global_load_dword v65, v36, s[4:5]
        global_load_dword v69, v45, s[6:7]
        global_load_dwordx4 v[53:56], v27, s[4:5]
        global_load_dword v66, v37, s[4:5]
        global_load_dword v70, v46, s[6:7]
        global_load_dwordx4 v[57:60], v28, s[4:5]
        global_load_dword v67, v38, s[4:5]
        global_load_dword v71, v47, s[6:7]
        global_load_dwordx4 v[61:64], v29, s[4:5]
        // the next row, or the last one again
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s27, 0, s22
        s_cselect_b32 s28, 0, s23
        s_cselect_b32 s29, 0, 1
        s_add_u32 s4, s4, s27
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s28
        s_addc_u32 s7, s7, 0
        s_sub_u32 s26, s26, s29
        s_wait_loadcnt 0x21
        v_mul_f32 v30, 0x3fb8aa3b, v92
        v_exp_f32 v30, v30
        v_mov_b32 v31, v30
        v_dual_mul_f32 v8, v8, v30 :: v_dual_mul_f32 v9, v9, v31
        v_dual_mul_f32 v10, v10, v30 :: v_dual_mul_f32 v11, v11, v31
        v_dual_mul_f32 v12, v12, v30 :: v_dual_mul_f32 v13, v13, v31
        v_dual_mul_f32 v14, v14, v30 :: v_dual_mul_f32 v15, v15, v31
        v_dual_mul_f32 v16, v16, v30 :: v_dual_mul_f32 v17, v17, v31
        v_dual_mul_f32 v18, v18, v30 :: v_dual_mul_f32 v19, v19, v31
        v_dual_mul_f32 v20, v20, v30 :: v_dual_mul_f32 v21, v21, v31
        v_dual_mul_f32 v22, v22, v30 :: v_dual_mul_f32 v23, v23, v31
        v_dual_mul_f32 v32, v8, v73 :: v_dual_mul_f32 v33, v73, v12
        v_dual_mul_f32 v34, v16, v73 :: v_dual_mul_f32 v35, v73, v20
        v_dual_fmac_f32 v32, v9, v74 :: v_dual_fmac_f32 v33, v74, v13
        v_dual_fmac_f32 v34, v17, v74 :: v_dual_fmac_f32 v35, v74, v21
        v_dual_fmac_f32 v32, v10, v75 :: v_dual_fmac_f32 v33, v75, v14
        v_dual_fmac_f32 v34, v18, v75 :: v_dual_fmac_f32 v35, v75, v22
        v_dual_fmac_f32 v32, v11, v76 :: v_dual_fmac_f32 v33, v76, v15
        v_dual_fmac_f32 v34, v19, v76 :: v_dual_fmac_f32 v35, v76, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_sub_f32 v32, v89, v32
        v_mul_f32 v32, v93, v32
        v_mov_b32_dpp v40, v32 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v41, v32 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v42, v32 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v43, v32 row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v8, v40, v73 :: v_dual_fmac_f32 v13, v41, v74
        v_dual_fmac_f32 v9, v40, v74 :: v_dual_fmac_f32 v12, v41, v73
        v_dual_fmac_f32 v10, v40, v75 :: v_dual_fmac_f32 v15, v41, v76
        v_dual_fmac_f32 v11, v40, v76 :: v_dual_fmac_f32 v14, v41, v75
        v_dual_fmac_f32 v16, v42, v73 :: v_dual_fmac_f32 v21, v43, v74
        v_dual_fmac_f32 v17, v42, v74 :: v_dual_fmac_f32 v20, v43, v73
        v_dual_fmac_f32 v18, v42, v75 :: v_dual_fmac_f32 v23, v43, v76
        v_dual_fmac_f32 v19, v42, v76 :: v_dual_fmac_f32 v22, v43, v75
        v_dual_mul_f32 v32, v8, v77 :: v_dual_mul_f32 v33, v77, v12
        v_dual_mul_f32 v34, v16, v77 :: v_dual_mul_f32 v35, v77, v20
        v_dual_fmac_f32 v32, v9, v78 :: v_dual_fmac_f32 v33, v78, v13
        v_dual_fmac_f32 v34, v17, v78 :: v_dual_fmac_f32 v35, v78, v21
        v_dual_fmac_f32 v32, v10, v79 :: v_dual_fmac_f32 v33, v79, v14
        v_dual_fmac_f32 v34, v18, v79 :: v_dual_fmac_f32 v35, v79, v22
        v_dual_fmac_f32 v32, v11, v80 :: v_dual_fmac_f32 v33, v80, v15
        v_dual_fmac_f32 v34, v19, v80 :: v_dual_fmac_f32 v35, v80, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_sub_f32 v32, v90, v32
        v_mul_f32 v32, v94, v32
        v_mov_b32_dpp v40, v32 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v41, v32 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v42, v32 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v43, v32 row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v8, v40, v77 :: v_dual_fmac_f32 v13, v41, v78
        v_dual_fmac_f32 v9, v40, v78 :: v_dual_fmac_f32 v12, v41, v77
        v_dual_fmac_f32 v10, v40, v79 :: v_dual_fmac_f32 v15, v41, v80
        v_dual_fmac_f32 v11, v40, v80 :: v_dual_fmac_f32 v14, v41, v79
        v_dual_fmac_f32 v16, v42, v77 :: v_dual_fmac_f32 v21, v43, v78
        v_dual_fmac_f32 v17, v42, v78 :: v_dual_fmac_f32 v20, v43, v77
        v_dual_fmac_f32 v18, v42, v79 :: v_dual_fmac_f32 v23, v43, v80
        v_dual_fmac_f32 v19, v42, v80 :: v_dual_fmac_f32 v22, v43, v79
        v_dual_mul_f32 v32, v8, v81 :: v_dual_mul_f32 v33, v81, v12
        v_dual_mul_f32 v34, v16, v81 :: v_dual_mul_f32 v35, v81, v20
        v_dual_fmac_f32 v32, v9, v82 :: v_dual_fmac_f32 v33, v82, v13
        v_dual_fmac_f32 v34, v17, v82 :: v_dual_fmac_f32 v35, v82, v21
        v_dual_fmac_f32 v32, v10, v83 :: v_dual_fmac_f32 v33, v83, v14
        v_dual_fmac_f32 v34, v18, v83 :: v_dual_fmac_f32 v35, v83, v22
        v_dual_fmac_f32 v32, v11, v84 :: v_dual_fmac_f32 v33, v84, v15
        v_dual_fmac_f32 v34, v19, v84 :: v_dual_fmac_f32 v35, v84, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_sub_f32 v32, v91, v32
        v_mul_f32 v32, v95, v32
        v_mov_b32_dpp v40, v32 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v41, v32 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v42, v32 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v43, v32 row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v8, v40, v81 :: v_dual_fmac_f32 v13, v41, v82
        v_dual_fmac_f32 v9, v40, v82 :: v_dual_fmac_f32 v12, v41, v81
        v_dual_fmac_f32 v10, v40, v83 :: v_dual_fmac_f32 v15, v41, v84
        v_dual_fmac_f32 v11, v40, v84 :: v_dual_fmac_f32 v14, v41, v83
        v_dual_fmac_f32 v16, v42, v81 :: v_dual_fmac_f32 v21, v43, v82
        v_dual_fmac_f32 v17, v42, v82 :: v_dual_fmac_f32 v20, v43, v81
        v_dual_fmac_f32 v18, v42, v83 :: v_dual_fmac_f32 v23, v43, v84
        v_dual_fmac_f32 v19, v42, v84 :: v_dual_fmac_f32 v22, v43, v83
        v_dual_mul_f32 v32, v8, v85 :: v_dual_mul_f32 v33, v85, v12
        v_dual_mul_f32 v34, v16, v85 :: v_dual_mul_f32 v35, v85, v20
        v_dual_fmac_f32 v32, v9, v86 :: v_dual_fmac_f32 v33, v86, v13
        v_dual_fmac_f32 v34, v17, v86 :: v_dual_fmac_f32 v35, v86, v21
        v_dual_fmac_f32 v32, v10, v87 :: v_dual_fmac_f32 v33, v87, v14
        v_dual_fmac_f32 v34, v18, v87 :: v_dual_fmac_f32 v35, v87, v22
        v_dual_fmac_f32 v32, v11, v88 :: v_dual_fmac_f32 v33, v88, v15
        v_dual_fmac_f32 v34, v19, v88 :: v_dual_fmac_f32 v35, v88, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_mul_f32 v32, 0x3db504f3, v32
        s_mov_b32 exec_lo, 0x1111
        global_store_dword v6, v32, s[10:11]
        s_mov_b32 exec_lo, -1
        s_add_u32 s10, s10, s19
        s_addc_u32 s11, s11, 0
        s_sub_u32 s13, s13, 1
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Lstepped
        global_load_dword v92, v44, s[6:7]
        global_load_dwordx4 v[73:76], v26, s[4:5]
        global_load_dword v89, v36, s[4:5]
        global_load_dword v93, v45, s[6:7]
        global_load_dwordx4 v[77:80], v27, s[4:5]
        global_load_dword v90, v37, s[4:5]
        global_load_dword v94, v46, s[6:7]
        global_load_dwordx4 v[81:84], v28, s[4:5]
        global_load_dword v91, v38, s[4:5]
        global_load_dword v95, v47, s[6:7]
        global_load_dwordx4 v[85:88], v29, s[4:5]
        // the next row, or the last one again
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s27, 0, s22
        s_cselect_b32 s28, 0, s23
        s_cselect_b32 s29, 0, 1
        s_add_u32 s4, s4, s27
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s28
        s_addc_u32 s7, s7, 0
        s_sub_u32 s26, s26, s29
        s_wait_loadcnt 0x21
        v_mul_f32 v30, 0x3fb8aa3b, v116
        v_exp_f32 v30, v30
        v_mov_b32 v31, v30
        v_dual_mul_f32 v8, v8, v30 :: v_dual_mul_f32 v9, v9, v31
        v_dual_mul_f32 v10, v10, v30 :: v_dual_mul_f32 v11, v11, v31
        v_dual_mul_f32 v12, v12, v30 :: v_dual_mul_f32 v13, v13, v31
        v_dual_mul_f32 v14, v14, v30 :: v_dual_mul_f32 v15, v15, v31
        v_dual_mul_f32 v16, v16, v30 :: v_dual_mul_f32 v17, v17, v31
        v_dual_mul_f32 v18, v18, v30 :: v_dual_mul_f32 v19, v19, v31
        v_dual_mul_f32 v20, v20, v30 :: v_dual_mul_f32 v21, v21, v31
        v_dual_mul_f32 v22, v22, v30 :: v_dual_mul_f32 v23, v23, v31
        v_dual_mul_f32 v32, v8, v97 :: v_dual_mul_f32 v33, v97, v12
        v_dual_mul_f32 v34, v16, v97 :: v_dual_mul_f32 v35, v97, v20
        v_dual_fmac_f32 v32, v9, v98 :: v_dual_fmac_f32 v33, v98, v13
        v_dual_fmac_f32 v34, v17, v98 :: v_dual_fmac_f32 v35, v98, v21
        v_dual_fmac_f32 v32, v10, v99 :: v_dual_fmac_f32 v33, v99, v14
        v_dual_fmac_f32 v34, v18, v99 :: v_dual_fmac_f32 v35, v99, v22
        v_dual_fmac_f32 v32, v11, v100 :: v_dual_fmac_f32 v33, v100, v15
        v_dual_fmac_f32 v34, v19, v100 :: v_dual_fmac_f32 v35, v100, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_sub_f32 v32, v113, v32
        v_mul_f32 v32, v117, v32
        v_mov_b32_dpp v40, v32 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v41, v32 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v42, v32 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v43, v32 row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v8, v40, v97 :: v_dual_fmac_f32 v13, v41, v98
        v_dual_fmac_f32 v9, v40, v98 :: v_dual_fmac_f32 v12, v41, v97
        v_dual_fmac_f32 v10, v40, v99 :: v_dual_fmac_f32 v15, v41, v100
        v_dual_fmac_f32 v11, v40, v100 :: v_dual_fmac_f32 v14, v41, v99
        v_dual_fmac_f32 v16, v42, v97 :: v_dual_fmac_f32 v21, v43, v98
        v_dual_fmac_f32 v17, v42, v98 :: v_dual_fmac_f32 v20, v43, v97
        v_dual_fmac_f32 v18, v42, v99 :: v_dual_fmac_f32 v23, v43, v100
        v_dual_fmac_f32 v19, v42, v100 :: v_dual_fmac_f32 v22, v43, v99
        v_dual_mul_f32 v32, v8, v101 :: v_dual_mul_f32 v33, v101, v12
        v_dual_mul_f32 v34, v16, v101 :: v_dual_mul_f32 v35, v101, v20
        v_dual_fmac_f32 v32, v9, v102 :: v_dual_fmac_f32 v33, v102, v13
        v_dual_fmac_f32 v34, v17, v102 :: v_dual_fmac_f32 v35, v102, v21
        v_dual_fmac_f32 v32, v10, v103 :: v_dual_fmac_f32 v33, v103, v14
        v_dual_fmac_f32 v34, v18, v103 :: v_dual_fmac_f32 v35, v103, v22
        v_dual_fmac_f32 v32, v11, v104 :: v_dual_fmac_f32 v33, v104, v15
        v_dual_fmac_f32 v34, v19, v104 :: v_dual_fmac_f32 v35, v104, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_sub_f32 v32, v114, v32
        v_mul_f32 v32, v118, v32
        v_mov_b32_dpp v40, v32 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v41, v32 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v42, v32 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v43, v32 row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v8, v40, v101 :: v_dual_fmac_f32 v13, v41, v102
        v_dual_fmac_f32 v9, v40, v102 :: v_dual_fmac_f32 v12, v41, v101
        v_dual_fmac_f32 v10, v40, v103 :: v_dual_fmac_f32 v15, v41, v104
        v_dual_fmac_f32 v11, v40, v104 :: v_dual_fmac_f32 v14, v41, v103
        v_dual_fmac_f32 v16, v42, v101 :: v_dual_fmac_f32 v21, v43, v102
        v_dual_fmac_f32 v17, v42, v102 :: v_dual_fmac_f32 v20, v43, v101
        v_dual_fmac_f32 v18, v42, v103 :: v_dual_fmac_f32 v23, v43, v104
        v_dual_fmac_f32 v19, v42, v104 :: v_dual_fmac_f32 v22, v43, v103
        v_dual_mul_f32 v32, v8, v105 :: v_dual_mul_f32 v33, v105, v12
        v_dual_mul_f32 v34, v16, v105 :: v_dual_mul_f32 v35, v105, v20
        v_dual_fmac_f32 v32, v9, v106 :: v_dual_fmac_f32 v33, v106, v13
        v_dual_fmac_f32 v34, v17, v106 :: v_dual_fmac_f32 v35, v106, v21
        v_dual_fmac_f32 v32, v10, v107 :: v_dual_fmac_f32 v33, v107, v14
        v_dual_fmac_f32 v34, v18, v107 :: v_dual_fmac_f32 v35, v107, v22
        v_dual_fmac_f32 v32, v11, v108 :: v_dual_fmac_f32 v33, v108, v15
        v_dual_fmac_f32 v34, v19, v108 :: v_dual_fmac_f32 v35, v108, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_sub_f32 v32, v115, v32
        v_mul_f32 v32, v119, v32
        v_mov_b32_dpp v40, v32 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v41, v32 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v42, v32 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v43, v32 row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v8, v40, v105 :: v_dual_fmac_f32 v13, v41, v106
        v_dual_fmac_f32 v9, v40, v106 :: v_dual_fmac_f32 v12, v41, v105
        v_dual_fmac_f32 v10, v40, v107 :: v_dual_fmac_f32 v15, v41, v108
        v_dual_fmac_f32 v11, v40, v108 :: v_dual_fmac_f32 v14, v41, v107
        v_dual_fmac_f32 v16, v42, v105 :: v_dual_fmac_f32 v21, v43, v106
        v_dual_fmac_f32 v17, v42, v106 :: v_dual_fmac_f32 v20, v43, v105
        v_dual_fmac_f32 v18, v42, v107 :: v_dual_fmac_f32 v23, v43, v108
        v_dual_fmac_f32 v19, v42, v108 :: v_dual_fmac_f32 v22, v43, v107
        v_dual_mul_f32 v32, v8, v109 :: v_dual_mul_f32 v33, v109, v12
        v_dual_mul_f32 v34, v16, v109 :: v_dual_mul_f32 v35, v109, v20
        v_dual_fmac_f32 v32, v9, v110 :: v_dual_fmac_f32 v33, v110, v13
        v_dual_fmac_f32 v34, v17, v110 :: v_dual_fmac_f32 v35, v110, v21
        v_dual_fmac_f32 v32, v10, v111 :: v_dual_fmac_f32 v33, v111, v14
        v_dual_fmac_f32 v34, v18, v111 :: v_dual_fmac_f32 v35, v111, v22
        v_dual_fmac_f32 v32, v11, v112 :: v_dual_fmac_f32 v33, v112, v15
        v_dual_fmac_f32 v34, v19, v112 :: v_dual_fmac_f32 v35, v112, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_mul_f32 v32, 0x3db504f3, v32
        s_mov_b32 exec_lo, 0x1111
        global_store_dword v6, v32, s[10:11]
        s_mov_b32 exec_lo, -1
        s_add_u32 s10, s10, s19
        s_addc_u32 s11, s11, 0
        s_sub_u32 s13, s13, 1
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Lstepped
        global_load_dword v116, v44, s[6:7]
        global_load_dwordx4 v[97:100], v26, s[4:5]
        global_load_dword v113, v36, s[4:5]
        global_load_dword v117, v45, s[6:7]
        global_load_dwordx4 v[101:104], v27, s[4:5]
        global_load_dword v114, v37, s[4:5]
        global_load_dword v118, v46, s[6:7]
        global_load_dwordx4 v[105:108], v28, s[4:5]
        global_load_dword v115, v38, s[4:5]
        global_load_dword v119, v47, s[6:7]
        global_load_dwordx4 v[109:112], v29, s[4:5]
        // the next row, or the last one again
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s27, 0, s22
        s_cselect_b32 s28, 0, s23
        s_cselect_b32 s29, 0, 1
        s_add_u32 s4, s4, s27
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s28
        s_addc_u32 s7, s7, 0
        s_sub_u32 s26, s26, s29
        s_wait_loadcnt 0x21
        v_mul_f32 v30, 0x3fb8aa3b, v140
        v_exp_f32 v30, v30
        v_mov_b32 v31, v30
        v_dual_mul_f32 v8, v8, v30 :: v_dual_mul_f32 v9, v9, v31
        v_dual_mul_f32 v10, v10, v30 :: v_dual_mul_f32 v11, v11, v31
        v_dual_mul_f32 v12, v12, v30 :: v_dual_mul_f32 v13, v13, v31
        v_dual_mul_f32 v14, v14, v30 :: v_dual_mul_f32 v15, v15, v31
        v_dual_mul_f32 v16, v16, v30 :: v_dual_mul_f32 v17, v17, v31
        v_dual_mul_f32 v18, v18, v30 :: v_dual_mul_f32 v19, v19, v31
        v_dual_mul_f32 v20, v20, v30 :: v_dual_mul_f32 v21, v21, v31
        v_dual_mul_f32 v22, v22, v30 :: v_dual_mul_f32 v23, v23, v31
        v_dual_mul_f32 v32, v8, v121 :: v_dual_mul_f32 v33, v121, v12
        v_dual_mul_f32 v34, v16, v121 :: v_dual_mul_f32 v35, v121, v20
        v_dual_fmac_f32 v32, v9, v122 :: v_dual_fmac_f32 v33, v122, v13
        v_dual_fmac_f32 v34, v17, v122 :: v_dual_fmac_f32 v35, v122, v21
        v_dual_fmac_f32 v32, v10, v123 :: v_dual_fmac_f32 v33, v123, v14
        v_dual_fmac_f32 v34, v18, v123 :: v_dual_fmac_f32 v35, v123, v22
        v_dual_fmac_f32 v32, v11, v124 :: v_dual_fmac_f32 v33, v124, v15
        v_dual_fmac_f32 v34, v19, v124 :: v_dual_fmac_f32 v35, v124, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_sub_f32 v32, v137, v32
        v_mul_f32 v32, v141, v32
        v_mov_b32_dpp v40, v32 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v41, v32 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v42, v32 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v43, v32 row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v8, v40, v121 :: v_dual_fmac_f32 v13, v41, v122
        v_dual_fmac_f32 v9, v40, v122 :: v_dual_fmac_f32 v12, v41, v121
        v_dual_fmac_f32 v10, v40, v123 :: v_dual_fmac_f32 v15, v41, v124
        v_dual_fmac_f32 v11, v40, v124 :: v_dual_fmac_f32 v14, v41, v123
        v_dual_fmac_f32 v16, v42, v121 :: v_dual_fmac_f32 v21, v43, v122
        v_dual_fmac_f32 v17, v42, v122 :: v_dual_fmac_f32 v20, v43, v121
        v_dual_fmac_f32 v18, v42, v123 :: v_dual_fmac_f32 v23, v43, v124
        v_dual_fmac_f32 v19, v42, v124 :: v_dual_fmac_f32 v22, v43, v123
        v_dual_mul_f32 v32, v8, v125 :: v_dual_mul_f32 v33, v125, v12
        v_dual_mul_f32 v34, v16, v125 :: v_dual_mul_f32 v35, v125, v20
        v_dual_fmac_f32 v32, v9, v126 :: v_dual_fmac_f32 v33, v126, v13
        v_dual_fmac_f32 v34, v17, v126 :: v_dual_fmac_f32 v35, v126, v21
        v_dual_fmac_f32 v32, v10, v127 :: v_dual_fmac_f32 v33, v127, v14
        v_dual_fmac_f32 v34, v18, v127 :: v_dual_fmac_f32 v35, v127, v22
        v_dual_fmac_f32 v32, v11, v128 :: v_dual_fmac_f32 v33, v128, v15
        v_dual_fmac_f32 v34, v19, v128 :: v_dual_fmac_f32 v35, v128, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_sub_f32 v32, v138, v32
        v_mul_f32 v32, v142, v32
        v_mov_b32_dpp v40, v32 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v41, v32 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v42, v32 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v43, v32 row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v8, v40, v125 :: v_dual_fmac_f32 v13, v41, v126
        v_dual_fmac_f32 v9, v40, v126 :: v_dual_fmac_f32 v12, v41, v125
        v_dual_fmac_f32 v10, v40, v127 :: v_dual_fmac_f32 v15, v41, v128
        v_dual_fmac_f32 v11, v40, v128 :: v_dual_fmac_f32 v14, v41, v127
        v_dual_fmac_f32 v16, v42, v125 :: v_dual_fmac_f32 v21, v43, v126
        v_dual_fmac_f32 v17, v42, v126 :: v_dual_fmac_f32 v20, v43, v125
        v_dual_fmac_f32 v18, v42, v127 :: v_dual_fmac_f32 v23, v43, v128
        v_dual_fmac_f32 v19, v42, v128 :: v_dual_fmac_f32 v22, v43, v127
        v_dual_mul_f32 v32, v8, v129 :: v_dual_mul_f32 v33, v129, v12
        v_dual_mul_f32 v34, v16, v129 :: v_dual_mul_f32 v35, v129, v20
        v_dual_fmac_f32 v32, v9, v130 :: v_dual_fmac_f32 v33, v130, v13
        v_dual_fmac_f32 v34, v17, v130 :: v_dual_fmac_f32 v35, v130, v21
        v_dual_fmac_f32 v32, v10, v131 :: v_dual_fmac_f32 v33, v131, v14
        v_dual_fmac_f32 v34, v18, v131 :: v_dual_fmac_f32 v35, v131, v22
        v_dual_fmac_f32 v32, v11, v132 :: v_dual_fmac_f32 v33, v132, v15
        v_dual_fmac_f32 v34, v19, v132 :: v_dual_fmac_f32 v35, v132, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_sub_f32 v32, v139, v32
        v_mul_f32 v32, v143, v32
        v_mov_b32_dpp v40, v32 row_share:0 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v41, v32 row_share:8 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v42, v32 row_share:4 row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp v43, v32 row_share:12 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v8, v40, v129 :: v_dual_fmac_f32 v13, v41, v130
        v_dual_fmac_f32 v9, v40, v130 :: v_dual_fmac_f32 v12, v41, v129
        v_dual_fmac_f32 v10, v40, v131 :: v_dual_fmac_f32 v15, v41, v132
        v_dual_fmac_f32 v11, v40, v132 :: v_dual_fmac_f32 v14, v41, v131
        v_dual_fmac_f32 v16, v42, v129 :: v_dual_fmac_f32 v21, v43, v130
        v_dual_fmac_f32 v17, v42, v130 :: v_dual_fmac_f32 v20, v43, v129
        v_dual_fmac_f32 v18, v42, v131 :: v_dual_fmac_f32 v23, v43, v132
        v_dual_fmac_f32 v19, v42, v132 :: v_dual_fmac_f32 v22, v43, v131
        v_dual_mul_f32 v32, v8, v133 :: v_dual_mul_f32 v33, v133, v12
        v_dual_mul_f32 v34, v16, v133 :: v_dual_mul_f32 v35, v133, v20
        v_dual_fmac_f32 v32, v9, v134 :: v_dual_fmac_f32 v33, v134, v13
        v_dual_fmac_f32 v34, v17, v134 :: v_dual_fmac_f32 v35, v134, v21
        v_dual_fmac_f32 v32, v10, v135 :: v_dual_fmac_f32 v33, v135, v14
        v_dual_fmac_f32 v34, v18, v135 :: v_dual_fmac_f32 v35, v135, v22
        v_dual_fmac_f32 v32, v11, v136 :: v_dual_fmac_f32 v33, v136, v15
        v_dual_fmac_f32 v34, v19, v136 :: v_dual_fmac_f32 v35, v136, v23
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v33, s34
        v_cndmask_b32 v34, v34, v35, s34
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v32, v32, v34, s35
        v_add_f32_dpp v32, v32, v32 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v33, v32, s24, s25
        v_add_f32 v32, v33, v32
        v_mul_f32 v32, 0x3db504f3, v32
        s_mov_b32 exec_lo, 0x1111
        global_store_dword v6, v32, s[10:11]
        s_mov_b32 exec_lo, -1
        s_add_u32 s10, s10, s19
        s_addc_u32 s11, s11, 0
        s_sub_u32 s13, s13, 1
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Lstepped
        global_load_dword v140, v44, s[6:7]
        global_load_dwordx4 v[121:124], v26, s[4:5]
        global_load_dword v137, v36, s[4:5]
        global_load_dword v141, v45, s[6:7]
        global_load_dwordx4 v[125:128], v27, s[4:5]
        global_load_dword v138, v37, s[4:5]
        global_load_dword v142, v46, s[6:7]
        global_load_dwordx4 v[129:132], v28, s[4:5]
        global_load_dword v139, v38, s[4:5]
        global_load_dword v143, v47, s[6:7]
        global_load_dwordx4 v[133:136], v29, s[4:5]
        // the next row, or the last one again
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s27, 0, s22
        s_cselect_b32 s28, 0, s23
        s_cselect_b32 s29, 0, 1
        s_add_u32 s4, s4, s27
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s28
        s_addc_u32 s7, s7, 0
        s_sub_u32 s26, s26, s29
        s_branch .Ltoken
.Lstepped:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        global_store_dwordx4 v5, v[8:11], s[8:9] offset:0
        global_store_dwordx4 v5, v[12:15], s[8:9] offset:512
        global_store_dwordx4 v5, v[16:19], s[8:9] offset:1024
        global_store_dwordx4 v5, v[20:23], s[8:9] offset:1536
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
