// =============================================================================
// File: nano_delta_gfx1201_v1.s
// Description: Nano GDP. One wave per local head and value, eight neighbours a group. The state row stays in registers across the entire pass, and the rows ahead load while one is stepped.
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
        s_lshl_b32 s14, ttmp9, 3
        s_add_u32 s14, s14, s15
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
        // offsets in a row: the state's v5, the keys' v[20:22], the query's v23, the values' v[24:26], the rates' v[27:30], the answer's v6
        s_lshl_b32 s16, s14, 9
        v_lshlrev_b32 v1, 4, v0
        v_add_u32 v5, s16, v1
        s_lshl_b32 s17, s15, 9
        v_add_u32 v23, s17, v1
        s_lshl_b32 s18, s12, 9
        v_add_u32 v20, s18, v23
        v_add_u32 v21, s18, v20
        v_add_u32 v22, s18, v21
        s_lshl_b32 s16, s14, 2
        v_mov_b32 v6, s16
        s_lshl_b32 s21, s12, 11
        v_add_u32 v24, s21, v6
        s_lshl_b32 s19, s12, 8
        v_add_u32 v25, s19, v24
        v_add_u32 v26, s19, v25
        s_lshl_b32 s17, s15, 2
        v_mov_b32 v27, s17
        s_lshl_b32 s20, s12, 2
        v_add_u32 v28, s20, v27
        v_add_u32 v29, s20, v28
        v_add_u32 v30, s20, v29
        s_mul_i32 s22, s12, 2816
        s_lshl_b32 s23, s12, 4
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
        s_sub_u32 s26, s13, 1
        global_load_dwordx4 v[8:11], v5, s[8:9]
        global_load_dword v51, v27, s[6:7]
        global_load_dwordx4 v[32:35], v20, s[4:5]
        global_load_dword v48, v24, s[4:5]
        global_load_dword v52, v28, s[6:7]
        global_load_dwordx4 v[36:39], v21, s[4:5]
        global_load_dword v49, v25, s[4:5]
        global_load_dword v53, v29, s[6:7]
        global_load_dwordx4 v[40:43], v22, s[4:5]
        global_load_dword v50, v26, s[4:5]
        global_load_dword v54, v30, s[6:7]
        global_load_dwordx4 v[44:47], v23, s[4:5]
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
        global_load_dword v74, v27, s[6:7]
        global_load_dwordx4 v[55:58], v20, s[4:5]
        global_load_dword v71, v24, s[4:5]
        global_load_dword v75, v28, s[6:7]
        global_load_dwordx4 v[59:62], v21, s[4:5]
        global_load_dword v72, v25, s[4:5]
        global_load_dword v76, v29, s[6:7]
        global_load_dwordx4 v[63:66], v22, s[4:5]
        global_load_dword v73, v26, s[4:5]
        global_load_dword v77, v30, s[6:7]
        global_load_dwordx4 v[67:70], v23, s[4:5]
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
        global_load_dword v97, v27, s[6:7]
        global_load_dwordx4 v[78:81], v20, s[4:5]
        global_load_dword v94, v24, s[4:5]
        global_load_dword v98, v28, s[6:7]
        global_load_dwordx4 v[82:85], v21, s[4:5]
        global_load_dword v95, v25, s[4:5]
        global_load_dword v99, v29, s[6:7]
        global_load_dwordx4 v[86:89], v22, s[4:5]
        global_load_dword v96, v26, s[4:5]
        global_load_dword v100, v30, s[6:7]
        global_load_dwordx4 v[90:93], v23, s[4:5]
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
        global_load_dword v120, v27, s[6:7]
        global_load_dwordx4 v[101:104], v20, s[4:5]
        global_load_dword v117, v24, s[4:5]
        global_load_dword v121, v28, s[6:7]
        global_load_dwordx4 v[105:108], v21, s[4:5]
        global_load_dword v118, v25, s[4:5]
        global_load_dword v122, v29, s[6:7]
        global_load_dwordx4 v[109:112], v22, s[4:5]
        global_load_dword v119, v26, s[4:5]
        global_load_dword v123, v30, s[6:7]
        global_load_dwordx4 v[113:116], v23, s[4:5]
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
        v_mul_f32 v17, 0x3fb8aa3b, v51
        v_exp_f32 v17, v17
        v_mul_f32 v8, v17, v8
        v_mul_f32 v9, v17, v9
        v_mul_f32 v10, v17, v10
        v_mul_f32 v11, v17, v11
        v_mul_f32 v18, v8, v32
        v_fma_f32 v18, v9, v33, v18
        v_fma_f32 v18, v10, v34, v18
        v_fma_f32 v18, v11, v35, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v48, v18
        v_mul_f32 v16, v52, v16
        v_fma_f32 v8, v16, v32, v8
        v_fma_f32 v9, v16, v33, v9
        v_fma_f32 v10, v16, v34, v10
        v_fma_f32 v11, v16, v35, v11
        v_mul_f32 v18, v8, v36
        v_fma_f32 v18, v9, v37, v18
        v_fma_f32 v18, v10, v38, v18
        v_fma_f32 v18, v11, v39, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v49, v18
        v_mul_f32 v16, v53, v16
        v_fma_f32 v8, v16, v36, v8
        v_fma_f32 v9, v16, v37, v9
        v_fma_f32 v10, v16, v38, v10
        v_fma_f32 v11, v16, v39, v11
        v_mul_f32 v18, v8, v40
        v_fma_f32 v18, v9, v41, v18
        v_fma_f32 v18, v10, v42, v18
        v_fma_f32 v18, v11, v43, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v50, v18
        v_mul_f32 v16, v54, v16
        v_fma_f32 v8, v16, v40, v8
        v_fma_f32 v9, v16, v41, v9
        v_fma_f32 v10, v16, v42, v10
        v_fma_f32 v11, v16, v43, v11
        v_mul_f32 v18, v8, v44
        v_fma_f32 v18, v9, v45, v18
        v_fma_f32 v18, v10, v46, v18
        v_fma_f32 v18, v11, v47, v18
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
        s_add_u32 s10, s10, s19
        s_addc_u32 s11, s11, 0
        s_sub_u32 s13, s13, 1
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Lstepped
        global_load_dword v51, v27, s[6:7]
        global_load_dwordx4 v[32:35], v20, s[4:5]
        global_load_dword v48, v24, s[4:5]
        global_load_dword v52, v28, s[6:7]
        global_load_dwordx4 v[36:39], v21, s[4:5]
        global_load_dword v49, v25, s[4:5]
        global_load_dword v53, v29, s[6:7]
        global_load_dwordx4 v[40:43], v22, s[4:5]
        global_load_dword v50, v26, s[4:5]
        global_load_dword v54, v30, s[6:7]
        global_load_dwordx4 v[44:47], v23, s[4:5]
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
        v_mul_f32 v17, 0x3fb8aa3b, v74
        v_exp_f32 v17, v17
        v_mul_f32 v8, v17, v8
        v_mul_f32 v9, v17, v9
        v_mul_f32 v10, v17, v10
        v_mul_f32 v11, v17, v11
        v_mul_f32 v18, v8, v55
        v_fma_f32 v18, v9, v56, v18
        v_fma_f32 v18, v10, v57, v18
        v_fma_f32 v18, v11, v58, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v71, v18
        v_mul_f32 v16, v75, v16
        v_fma_f32 v8, v16, v55, v8
        v_fma_f32 v9, v16, v56, v9
        v_fma_f32 v10, v16, v57, v10
        v_fma_f32 v11, v16, v58, v11
        v_mul_f32 v18, v8, v59
        v_fma_f32 v18, v9, v60, v18
        v_fma_f32 v18, v10, v61, v18
        v_fma_f32 v18, v11, v62, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v72, v18
        v_mul_f32 v16, v76, v16
        v_fma_f32 v8, v16, v59, v8
        v_fma_f32 v9, v16, v60, v9
        v_fma_f32 v10, v16, v61, v10
        v_fma_f32 v11, v16, v62, v11
        v_mul_f32 v18, v8, v63
        v_fma_f32 v18, v9, v64, v18
        v_fma_f32 v18, v10, v65, v18
        v_fma_f32 v18, v11, v66, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v73, v18
        v_mul_f32 v16, v77, v16
        v_fma_f32 v8, v16, v63, v8
        v_fma_f32 v9, v16, v64, v9
        v_fma_f32 v10, v16, v65, v10
        v_fma_f32 v11, v16, v66, v11
        v_mul_f32 v18, v8, v67
        v_fma_f32 v18, v9, v68, v18
        v_fma_f32 v18, v10, v69, v18
        v_fma_f32 v18, v11, v70, v18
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
        s_add_u32 s10, s10, s19
        s_addc_u32 s11, s11, 0
        s_sub_u32 s13, s13, 1
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Lstepped
        global_load_dword v74, v27, s[6:7]
        global_load_dwordx4 v[55:58], v20, s[4:5]
        global_load_dword v71, v24, s[4:5]
        global_load_dword v75, v28, s[6:7]
        global_load_dwordx4 v[59:62], v21, s[4:5]
        global_load_dword v72, v25, s[4:5]
        global_load_dword v76, v29, s[6:7]
        global_load_dwordx4 v[63:66], v22, s[4:5]
        global_load_dword v73, v26, s[4:5]
        global_load_dword v77, v30, s[6:7]
        global_load_dwordx4 v[67:70], v23, s[4:5]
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
        v_mul_f32 v17, 0x3fb8aa3b, v97
        v_exp_f32 v17, v17
        v_mul_f32 v8, v17, v8
        v_mul_f32 v9, v17, v9
        v_mul_f32 v10, v17, v10
        v_mul_f32 v11, v17, v11
        v_mul_f32 v18, v8, v78
        v_fma_f32 v18, v9, v79, v18
        v_fma_f32 v18, v10, v80, v18
        v_fma_f32 v18, v11, v81, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v94, v18
        v_mul_f32 v16, v98, v16
        v_fma_f32 v8, v16, v78, v8
        v_fma_f32 v9, v16, v79, v9
        v_fma_f32 v10, v16, v80, v10
        v_fma_f32 v11, v16, v81, v11
        v_mul_f32 v18, v8, v82
        v_fma_f32 v18, v9, v83, v18
        v_fma_f32 v18, v10, v84, v18
        v_fma_f32 v18, v11, v85, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v95, v18
        v_mul_f32 v16, v99, v16
        v_fma_f32 v8, v16, v82, v8
        v_fma_f32 v9, v16, v83, v9
        v_fma_f32 v10, v16, v84, v10
        v_fma_f32 v11, v16, v85, v11
        v_mul_f32 v18, v8, v86
        v_fma_f32 v18, v9, v87, v18
        v_fma_f32 v18, v10, v88, v18
        v_fma_f32 v18, v11, v89, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v96, v18
        v_mul_f32 v16, v100, v16
        v_fma_f32 v8, v16, v86, v8
        v_fma_f32 v9, v16, v87, v9
        v_fma_f32 v10, v16, v88, v10
        v_fma_f32 v11, v16, v89, v11
        v_mul_f32 v18, v8, v90
        v_fma_f32 v18, v9, v91, v18
        v_fma_f32 v18, v10, v92, v18
        v_fma_f32 v18, v11, v93, v18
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
        s_add_u32 s10, s10, s19
        s_addc_u32 s11, s11, 0
        s_sub_u32 s13, s13, 1
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Lstepped
        global_load_dword v97, v27, s[6:7]
        global_load_dwordx4 v[78:81], v20, s[4:5]
        global_load_dword v94, v24, s[4:5]
        global_load_dword v98, v28, s[6:7]
        global_load_dwordx4 v[82:85], v21, s[4:5]
        global_load_dword v95, v25, s[4:5]
        global_load_dword v99, v29, s[6:7]
        global_load_dwordx4 v[86:89], v22, s[4:5]
        global_load_dword v96, v26, s[4:5]
        global_load_dword v100, v30, s[6:7]
        global_load_dwordx4 v[90:93], v23, s[4:5]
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
        v_mul_f32 v17, 0x3fb8aa3b, v120
        v_exp_f32 v17, v17
        v_mul_f32 v8, v17, v8
        v_mul_f32 v9, v17, v9
        v_mul_f32 v10, v17, v10
        v_mul_f32 v11, v17, v11
        v_mul_f32 v18, v8, v101
        v_fma_f32 v18, v9, v102, v18
        v_fma_f32 v18, v10, v103, v18
        v_fma_f32 v18, v11, v104, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v117, v18
        v_mul_f32 v16, v121, v16
        v_fma_f32 v8, v16, v101, v8
        v_fma_f32 v9, v16, v102, v9
        v_fma_f32 v10, v16, v103, v10
        v_fma_f32 v11, v16, v104, v11
        v_mul_f32 v18, v8, v105
        v_fma_f32 v18, v9, v106, v18
        v_fma_f32 v18, v10, v107, v18
        v_fma_f32 v18, v11, v108, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v118, v18
        v_mul_f32 v16, v122, v16
        v_fma_f32 v8, v16, v105, v8
        v_fma_f32 v9, v16, v106, v9
        v_fma_f32 v10, v16, v107, v10
        v_fma_f32 v11, v16, v108, v11
        v_mul_f32 v18, v8, v109
        v_fma_f32 v18, v9, v110, v18
        v_fma_f32 v18, v10, v111, v18
        v_fma_f32 v18, v11, v112, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_sub_f32 v16, v119, v18
        v_mul_f32 v16, v123, v16
        v_fma_f32 v8, v16, v109, v8
        v_fma_f32 v9, v16, v110, v9
        v_fma_f32 v10, v16, v111, v10
        v_fma_f32 v11, v16, v112, v11
        v_mul_f32 v18, v8, v113
        v_fma_f32 v18, v9, v114, v18
        v_fma_f32 v18, v10, v115, v18
        v_fma_f32 v18, v11, v116, v18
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
        s_add_u32 s10, s10, s19
        s_addc_u32 s11, s11, 0
        s_sub_u32 s13, s13, 1
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Lstepped
        global_load_dword v120, v27, s[6:7]
        global_load_dwordx4 v[101:104], v20, s[4:5]
        global_load_dword v117, v24, s[4:5]
        global_load_dword v121, v28, s[6:7]
        global_load_dwordx4 v[105:108], v21, s[4:5]
        global_load_dword v118, v25, s[4:5]
        global_load_dword v122, v29, s[6:7]
        global_load_dwordx4 v[109:112], v22, s[4:5]
        global_load_dword v119, v26, s[4:5]
        global_load_dword v123, v30, s[6:7]
        global_load_dwordx4 v[113:116], v23, s[4:5]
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
        global_store_dwordx4 v5, v[8:11], s[8:9]
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
