// =============================================================================
// File: nano_product_tiles_gfx1201_v1.s
// Description: Nano matrix products of four matrix rows and eight token rows a wave over F32 and BF16 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_product_tiles_gfx1201_v1.s
// =============================================================================

        .text
        // weights, inputs, output, turns of 256 columns, GGUF type, a table no type here reads
        // tile records, tiles, 2^32 / tiles rounded up, bytes between output rows
        // a record: weight bytes, output bytes, live token rows, 0, eight input offsets
        // type bit 31 stores (16 * tanh(max(sum, 0) / 16))^2 instead of the row sum
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_mov_b32 s60, ttmp9
        v_lshlrev_b32 v1, 2, v0
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Ldone
        s_mul_hi_u32 s61, s60, s17
        s_cmp_eq_u32 s16, 1
        s_cselect_b32 s61, s60, s61
        s_mul_i32 s62, s61, s16
        s_sub_u32 s60, s60, s62
        s_lshl_b32 s60, s60, 6
        s_add_u32 s14, s14, s60
        s_addc_u32 s15, s15, 0
        s_load_dwordx16 s[20:35], s[14:15], 0x0
        s_lshr_b32 s63, s11, 31
        s_and_b32 s11, s11, 0x7fffffff
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        s_wait_kmcnt 0x0
        s_add_u32 s4, s4, s20
        s_addc_u32 s5, s5, 0
        s_add_u32 s8, s8, s21
        s_addc_u32 s9, s9, 0
        s_lshl_b32 s60, s61, 4
        s_add_u32 s8, s8, s60
        s_addc_u32 s9, s9, 0
        s_add_u32 s44, s6, s24
        s_addc_u32 s45, s7, 0
        s_add_u32 s46, s6, s25
        s_addc_u32 s47, s7, 0
        s_add_u32 s48, s6, s26
        s_addc_u32 s49, s7, 0
        s_add_u32 s50, s6, s27
        s_addc_u32 s51, s7, 0
        s_add_u32 s52, s6, s28
        s_addc_u32 s53, s7, 0
        s_add_u32 s54, s6, s29
        s_addc_u32 s55, s7, 0
        s_add_u32 s56, s6, s30
        s_addc_u32 s57, s7, 0
        s_add_u32 s58, s6, s31
        s_addc_u32 s59, s7, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Ltype0
        s_cmp_eq_u32 s11, 30
        s_cbranch_scc1 .Ltype30
        s_branch .Ldone
.Ltype0:
        s_mul_i32 s62, s10, 1024
        s_lshl_b32 s60, s62, 2
        s_mul_i32 s60, s60, s61
        s_add_u32 s36, s4, s60
        s_addc_u32 s37, s5, 0
        s_add_u32 s38, s36, s62
        s_addc_u32 s39, s37, 0
        s_add_u32 s40, s38, s62
        s_addc_u32 s41, s39, 0
        s_add_u32 s42, s40, s62
        s_addc_u32 s43, s41, 0
        v_lshlrev_b32 v2, 2, v0
.Lturn0:
        global_load_dword v64, v2, s[36:37]
        global_load_dword v65, v2, s[38:39]
        global_load_dword v66, v2, s[40:41]
        global_load_dword v67, v2, s[42:43]
        global_load_dword v48, v1, s[44:45]
        global_load_dword v49, v1, s[46:47]
        global_load_dword v50, v1, s[48:49]
        global_load_dword v51, v1, s[50:51]
        global_load_dword v52, v1, s[52:53]
        global_load_dword v53, v1, s[54:55]
        global_load_dword v54, v1, s[56:57]
        global_load_dword v55, v1, s[58:59]
        global_load_dword v68, v2, s[36:37] offset:128
        global_load_dword v69, v2, s[38:39] offset:128
        global_load_dword v70, v2, s[40:41] offset:128
        global_load_dword v71, v2, s[42:43] offset:128
        global_load_dword v56, v1, s[44:45] offset:128
        global_load_dword v57, v1, s[46:47] offset:128
        global_load_dword v58, v1, s[48:49] offset:128
        global_load_dword v59, v1, s[50:51] offset:128
        global_load_dword v60, v1, s[52:53] offset:128
        global_load_dword v61, v1, s[54:55] offset:128
        global_load_dword v62, v1, s[56:57] offset:128
        global_load_dword v63, v1, s[58:59] offset:128
        global_load_dword v72, v2, s[36:37] offset:256
        global_load_dword v73, v2, s[38:39] offset:256
        global_load_dword v74, v2, s[40:41] offset:256
        global_load_dword v75, v2, s[42:43] offset:256
        global_load_dword v76, v2, s[36:37] offset:384
        global_load_dword v77, v2, s[38:39] offset:384
        global_load_dword v78, v2, s[40:41] offset:384
        global_load_dword v79, v2, s[42:43] offset:384
        global_load_dword v80, v2, s[36:37] offset:512
        global_load_dword v81, v2, s[38:39] offset:512
        global_load_dword v82, v2, s[40:41] offset:512
        global_load_dword v83, v2, s[42:43] offset:512
        global_load_dword v84, v2, s[36:37] offset:640
        global_load_dword v85, v2, s[38:39] offset:640
        global_load_dword v86, v2, s[40:41] offset:640
        global_load_dword v87, v2, s[42:43] offset:640
        global_load_dword v88, v2, s[36:37] offset:768
        global_load_dword v89, v2, s[38:39] offset:768
        global_load_dword v90, v2, s[40:41] offset:768
        global_load_dword v91, v2, s[42:43] offset:768
        global_load_dword v92, v2, s[36:37] offset:896
        global_load_dword v93, v2, s[38:39] offset:896
        global_load_dword v94, v2, s[40:41] offset:896
        global_load_dword v95, v2, s[42:43] offset:896
        s_wait_loadcnt 0x2c
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v64, v48 :: v_dual_fmac_f32 v21, v65, v49
        v_dual_fmac_f32 v20, v64, v49 :: v_dual_fmac_f32 v17, v65, v48
        v_dual_fmac_f32 v18, v66, v48 :: v_dual_fmac_f32 v23, v67, v49
        v_dual_fmac_f32 v22, v66, v49 :: v_dual_fmac_f32 v19, v67, v48
        v_dual_fmac_f32 v24, v64, v50 :: v_dual_fmac_f32 v29, v65, v51
        v_dual_fmac_f32 v28, v64, v51 :: v_dual_fmac_f32 v25, v65, v50
        v_dual_fmac_f32 v26, v66, v50 :: v_dual_fmac_f32 v31, v67, v51
        v_dual_fmac_f32 v30, v66, v51 :: v_dual_fmac_f32 v27, v67, v50
        v_dual_fmac_f32 v32, v64, v52 :: v_dual_fmac_f32 v37, v65, v53
        v_dual_fmac_f32 v36, v64, v53 :: v_dual_fmac_f32 v33, v65, v52
        v_dual_fmac_f32 v34, v66, v52 :: v_dual_fmac_f32 v39, v67, v53
        v_dual_fmac_f32 v38, v66, v53 :: v_dual_fmac_f32 v35, v67, v52
        v_dual_fmac_f32 v40, v64, v54 :: v_dual_fmac_f32 v45, v65, v55
        v_dual_fmac_f32 v44, v64, v55 :: v_dual_fmac_f32 v41, v65, v54
        v_dual_fmac_f32 v42, v66, v54 :: v_dual_fmac_f32 v47, v67, v55
        v_dual_fmac_f32 v46, v66, v55 :: v_dual_fmac_f32 v43, v67, v54
        global_load_dword v48, v1, s[44:45] offset:256
        global_load_dword v49, v1, s[46:47] offset:256
        global_load_dword v50, v1, s[48:49] offset:256
        global_load_dword v51, v1, s[50:51] offset:256
        global_load_dword v52, v1, s[52:53] offset:256
        global_load_dword v53, v1, s[54:55] offset:256
        global_load_dword v54, v1, s[56:57] offset:256
        global_load_dword v55, v1, s[58:59] offset:256
        s_wait_loadcnt 0x28
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v68, v56 :: v_dual_fmac_f32 v21, v69, v57
        v_dual_fmac_f32 v20, v68, v57 :: v_dual_fmac_f32 v17, v69, v56
        v_dual_fmac_f32 v18, v70, v56 :: v_dual_fmac_f32 v23, v71, v57
        v_dual_fmac_f32 v22, v70, v57 :: v_dual_fmac_f32 v19, v71, v56
        v_dual_fmac_f32 v24, v68, v58 :: v_dual_fmac_f32 v29, v69, v59
        v_dual_fmac_f32 v28, v68, v59 :: v_dual_fmac_f32 v25, v69, v58
        v_dual_fmac_f32 v26, v70, v58 :: v_dual_fmac_f32 v31, v71, v59
        v_dual_fmac_f32 v30, v70, v59 :: v_dual_fmac_f32 v27, v71, v58
        v_dual_fmac_f32 v32, v68, v60 :: v_dual_fmac_f32 v37, v69, v61
        v_dual_fmac_f32 v36, v68, v61 :: v_dual_fmac_f32 v33, v69, v60
        v_dual_fmac_f32 v34, v70, v60 :: v_dual_fmac_f32 v39, v71, v61
        v_dual_fmac_f32 v38, v70, v61 :: v_dual_fmac_f32 v35, v71, v60
        v_dual_fmac_f32 v40, v68, v62 :: v_dual_fmac_f32 v45, v69, v63
        v_dual_fmac_f32 v44, v68, v63 :: v_dual_fmac_f32 v41, v69, v62
        v_dual_fmac_f32 v42, v70, v62 :: v_dual_fmac_f32 v47, v71, v63
        v_dual_fmac_f32 v46, v70, v63 :: v_dual_fmac_f32 v43, v71, v62
        global_load_dword v56, v1, s[44:45] offset:384
        global_load_dword v57, v1, s[46:47] offset:384
        global_load_dword v58, v1, s[48:49] offset:384
        global_load_dword v59, v1, s[50:51] offset:384
        global_load_dword v60, v1, s[52:53] offset:384
        global_load_dword v61, v1, s[54:55] offset:384
        global_load_dword v62, v1, s[56:57] offset:384
        global_load_dword v63, v1, s[58:59] offset:384
        s_wait_loadcnt 0x24
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v72, v48 :: v_dual_fmac_f32 v21, v73, v49
        v_dual_fmac_f32 v20, v72, v49 :: v_dual_fmac_f32 v17, v73, v48
        v_dual_fmac_f32 v18, v74, v48 :: v_dual_fmac_f32 v23, v75, v49
        v_dual_fmac_f32 v22, v74, v49 :: v_dual_fmac_f32 v19, v75, v48
        v_dual_fmac_f32 v24, v72, v50 :: v_dual_fmac_f32 v29, v73, v51
        v_dual_fmac_f32 v28, v72, v51 :: v_dual_fmac_f32 v25, v73, v50
        v_dual_fmac_f32 v26, v74, v50 :: v_dual_fmac_f32 v31, v75, v51
        v_dual_fmac_f32 v30, v74, v51 :: v_dual_fmac_f32 v27, v75, v50
        v_dual_fmac_f32 v32, v72, v52 :: v_dual_fmac_f32 v37, v73, v53
        v_dual_fmac_f32 v36, v72, v53 :: v_dual_fmac_f32 v33, v73, v52
        v_dual_fmac_f32 v34, v74, v52 :: v_dual_fmac_f32 v39, v75, v53
        v_dual_fmac_f32 v38, v74, v53 :: v_dual_fmac_f32 v35, v75, v52
        v_dual_fmac_f32 v40, v72, v54 :: v_dual_fmac_f32 v45, v73, v55
        v_dual_fmac_f32 v44, v72, v55 :: v_dual_fmac_f32 v41, v73, v54
        v_dual_fmac_f32 v42, v74, v54 :: v_dual_fmac_f32 v47, v75, v55
        v_dual_fmac_f32 v46, v74, v55 :: v_dual_fmac_f32 v43, v75, v54
        global_load_dword v48, v1, s[44:45] offset:512
        global_load_dword v49, v1, s[46:47] offset:512
        global_load_dword v50, v1, s[48:49] offset:512
        global_load_dword v51, v1, s[50:51] offset:512
        global_load_dword v52, v1, s[52:53] offset:512
        global_load_dword v53, v1, s[54:55] offset:512
        global_load_dword v54, v1, s[56:57] offset:512
        global_load_dword v55, v1, s[58:59] offset:512
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v76, v56 :: v_dual_fmac_f32 v21, v77, v57
        v_dual_fmac_f32 v20, v76, v57 :: v_dual_fmac_f32 v17, v77, v56
        v_dual_fmac_f32 v18, v78, v56 :: v_dual_fmac_f32 v23, v79, v57
        v_dual_fmac_f32 v22, v78, v57 :: v_dual_fmac_f32 v19, v79, v56
        v_dual_fmac_f32 v24, v76, v58 :: v_dual_fmac_f32 v29, v77, v59
        v_dual_fmac_f32 v28, v76, v59 :: v_dual_fmac_f32 v25, v77, v58
        v_dual_fmac_f32 v26, v78, v58 :: v_dual_fmac_f32 v31, v79, v59
        v_dual_fmac_f32 v30, v78, v59 :: v_dual_fmac_f32 v27, v79, v58
        v_dual_fmac_f32 v32, v76, v60 :: v_dual_fmac_f32 v37, v77, v61
        v_dual_fmac_f32 v36, v76, v61 :: v_dual_fmac_f32 v33, v77, v60
        v_dual_fmac_f32 v34, v78, v60 :: v_dual_fmac_f32 v39, v79, v61
        v_dual_fmac_f32 v38, v78, v61 :: v_dual_fmac_f32 v35, v79, v60
        v_dual_fmac_f32 v40, v76, v62 :: v_dual_fmac_f32 v45, v77, v63
        v_dual_fmac_f32 v44, v76, v63 :: v_dual_fmac_f32 v41, v77, v62
        v_dual_fmac_f32 v42, v78, v62 :: v_dual_fmac_f32 v47, v79, v63
        v_dual_fmac_f32 v46, v78, v63 :: v_dual_fmac_f32 v43, v79, v62
        global_load_dword v56, v1, s[44:45] offset:640
        global_load_dword v57, v1, s[46:47] offset:640
        global_load_dword v58, v1, s[48:49] offset:640
        global_load_dword v59, v1, s[50:51] offset:640
        global_load_dword v60, v1, s[52:53] offset:640
        global_load_dword v61, v1, s[54:55] offset:640
        global_load_dword v62, v1, s[56:57] offset:640
        global_load_dword v63, v1, s[58:59] offset:640
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v80, v48 :: v_dual_fmac_f32 v21, v81, v49
        v_dual_fmac_f32 v20, v80, v49 :: v_dual_fmac_f32 v17, v81, v48
        v_dual_fmac_f32 v18, v82, v48 :: v_dual_fmac_f32 v23, v83, v49
        v_dual_fmac_f32 v22, v82, v49 :: v_dual_fmac_f32 v19, v83, v48
        v_dual_fmac_f32 v24, v80, v50 :: v_dual_fmac_f32 v29, v81, v51
        v_dual_fmac_f32 v28, v80, v51 :: v_dual_fmac_f32 v25, v81, v50
        v_dual_fmac_f32 v26, v82, v50 :: v_dual_fmac_f32 v31, v83, v51
        v_dual_fmac_f32 v30, v82, v51 :: v_dual_fmac_f32 v27, v83, v50
        v_dual_fmac_f32 v32, v80, v52 :: v_dual_fmac_f32 v37, v81, v53
        v_dual_fmac_f32 v36, v80, v53 :: v_dual_fmac_f32 v33, v81, v52
        v_dual_fmac_f32 v34, v82, v52 :: v_dual_fmac_f32 v39, v83, v53
        v_dual_fmac_f32 v38, v82, v53 :: v_dual_fmac_f32 v35, v83, v52
        v_dual_fmac_f32 v40, v80, v54 :: v_dual_fmac_f32 v45, v81, v55
        v_dual_fmac_f32 v44, v80, v55 :: v_dual_fmac_f32 v41, v81, v54
        v_dual_fmac_f32 v42, v82, v54 :: v_dual_fmac_f32 v47, v83, v55
        v_dual_fmac_f32 v46, v82, v55 :: v_dual_fmac_f32 v43, v83, v54
        global_load_dword v48, v1, s[44:45] offset:768
        global_load_dword v49, v1, s[46:47] offset:768
        global_load_dword v50, v1, s[48:49] offset:768
        global_load_dword v51, v1, s[50:51] offset:768
        global_load_dword v52, v1, s[52:53] offset:768
        global_load_dword v53, v1, s[54:55] offset:768
        global_load_dword v54, v1, s[56:57] offset:768
        global_load_dword v55, v1, s[58:59] offset:768
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v84, v56 :: v_dual_fmac_f32 v21, v85, v57
        v_dual_fmac_f32 v20, v84, v57 :: v_dual_fmac_f32 v17, v85, v56
        v_dual_fmac_f32 v18, v86, v56 :: v_dual_fmac_f32 v23, v87, v57
        v_dual_fmac_f32 v22, v86, v57 :: v_dual_fmac_f32 v19, v87, v56
        v_dual_fmac_f32 v24, v84, v58 :: v_dual_fmac_f32 v29, v85, v59
        v_dual_fmac_f32 v28, v84, v59 :: v_dual_fmac_f32 v25, v85, v58
        v_dual_fmac_f32 v26, v86, v58 :: v_dual_fmac_f32 v31, v87, v59
        v_dual_fmac_f32 v30, v86, v59 :: v_dual_fmac_f32 v27, v87, v58
        v_dual_fmac_f32 v32, v84, v60 :: v_dual_fmac_f32 v37, v85, v61
        v_dual_fmac_f32 v36, v84, v61 :: v_dual_fmac_f32 v33, v85, v60
        v_dual_fmac_f32 v34, v86, v60 :: v_dual_fmac_f32 v39, v87, v61
        v_dual_fmac_f32 v38, v86, v61 :: v_dual_fmac_f32 v35, v87, v60
        v_dual_fmac_f32 v40, v84, v62 :: v_dual_fmac_f32 v45, v85, v63
        v_dual_fmac_f32 v44, v84, v63 :: v_dual_fmac_f32 v41, v85, v62
        v_dual_fmac_f32 v42, v86, v62 :: v_dual_fmac_f32 v47, v87, v63
        v_dual_fmac_f32 v46, v86, v63 :: v_dual_fmac_f32 v43, v87, v62
        global_load_dword v56, v1, s[44:45] offset:896
        global_load_dword v57, v1, s[46:47] offset:896
        global_load_dword v58, v1, s[48:49] offset:896
        global_load_dword v59, v1, s[50:51] offset:896
        global_load_dword v60, v1, s[52:53] offset:896
        global_load_dword v61, v1, s[54:55] offset:896
        global_load_dword v62, v1, s[56:57] offset:896
        global_load_dword v63, v1, s[58:59] offset:896
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v88, v48 :: v_dual_fmac_f32 v21, v89, v49
        v_dual_fmac_f32 v20, v88, v49 :: v_dual_fmac_f32 v17, v89, v48
        v_dual_fmac_f32 v18, v90, v48 :: v_dual_fmac_f32 v23, v91, v49
        v_dual_fmac_f32 v22, v90, v49 :: v_dual_fmac_f32 v19, v91, v48
        v_dual_fmac_f32 v24, v88, v50 :: v_dual_fmac_f32 v29, v89, v51
        v_dual_fmac_f32 v28, v88, v51 :: v_dual_fmac_f32 v25, v89, v50
        v_dual_fmac_f32 v26, v90, v50 :: v_dual_fmac_f32 v31, v91, v51
        v_dual_fmac_f32 v30, v90, v51 :: v_dual_fmac_f32 v27, v91, v50
        v_dual_fmac_f32 v32, v88, v52 :: v_dual_fmac_f32 v37, v89, v53
        v_dual_fmac_f32 v36, v88, v53 :: v_dual_fmac_f32 v33, v89, v52
        v_dual_fmac_f32 v34, v90, v52 :: v_dual_fmac_f32 v39, v91, v53
        v_dual_fmac_f32 v38, v90, v53 :: v_dual_fmac_f32 v35, v91, v52
        v_dual_fmac_f32 v40, v88, v54 :: v_dual_fmac_f32 v45, v89, v55
        v_dual_fmac_f32 v44, v88, v55 :: v_dual_fmac_f32 v41, v89, v54
        v_dual_fmac_f32 v42, v90, v54 :: v_dual_fmac_f32 v47, v91, v55
        v_dual_fmac_f32 v46, v90, v55 :: v_dual_fmac_f32 v43, v91, v54
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v92, v56 :: v_dual_fmac_f32 v21, v93, v57
        v_dual_fmac_f32 v20, v92, v57 :: v_dual_fmac_f32 v17, v93, v56
        v_dual_fmac_f32 v18, v94, v56 :: v_dual_fmac_f32 v23, v95, v57
        v_dual_fmac_f32 v22, v94, v57 :: v_dual_fmac_f32 v19, v95, v56
        v_dual_fmac_f32 v24, v92, v58 :: v_dual_fmac_f32 v29, v93, v59
        v_dual_fmac_f32 v28, v92, v59 :: v_dual_fmac_f32 v25, v93, v58
        v_dual_fmac_f32 v26, v94, v58 :: v_dual_fmac_f32 v31, v95, v59
        v_dual_fmac_f32 v30, v94, v59 :: v_dual_fmac_f32 v27, v95, v58
        v_dual_fmac_f32 v32, v92, v60 :: v_dual_fmac_f32 v37, v93, v61
        v_dual_fmac_f32 v36, v92, v61 :: v_dual_fmac_f32 v33, v93, v60
        v_dual_fmac_f32 v34, v94, v60 :: v_dual_fmac_f32 v39, v95, v61
        v_dual_fmac_f32 v38, v94, v61 :: v_dual_fmac_f32 v35, v95, v60
        v_dual_fmac_f32 v40, v92, v62 :: v_dual_fmac_f32 v45, v93, v63
        v_dual_fmac_f32 v44, v92, v63 :: v_dual_fmac_f32 v41, v93, v62
        v_dual_fmac_f32 v42, v94, v62 :: v_dual_fmac_f32 v47, v95, v63
        v_dual_fmac_f32 v46, v94, v63 :: v_dual_fmac_f32 v43, v95, v62
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 1024, v2
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn0
        s_branch .Lreduce
.Ltype30:
        s_mul_i32 s62, s10, 512
        s_lshl_b32 s60, s62, 2
        s_mul_i32 s60, s60, s61
        s_add_u32 s36, s4, s60
        s_addc_u32 s37, s5, 0
        s_add_u32 s38, s36, s62
        s_addc_u32 s39, s37, 0
        s_add_u32 s40, s38, s62
        s_addc_u32 s41, s39, 0
        s_add_u32 s42, s40, s62
        s_addc_u32 s43, s41, 0
        v_lshlrev_b32 v2, 1, v0
.Lturn30:
        global_load_ushort v64, v2, s[36:37]
        global_load_ushort v65, v2, s[38:39]
        global_load_ushort v66, v2, s[40:41]
        global_load_ushort v67, v2, s[42:43]
        global_load_dword v48, v1, s[44:45]
        global_load_dword v49, v1, s[46:47]
        global_load_dword v50, v1, s[48:49]
        global_load_dword v51, v1, s[50:51]
        global_load_dword v52, v1, s[52:53]
        global_load_dword v53, v1, s[54:55]
        global_load_dword v54, v1, s[56:57]
        global_load_dword v55, v1, s[58:59]
        global_load_ushort v68, v2, s[36:37] offset:64
        global_load_ushort v69, v2, s[38:39] offset:64
        global_load_ushort v70, v2, s[40:41] offset:64
        global_load_ushort v71, v2, s[42:43] offset:64
        global_load_dword v56, v1, s[44:45] offset:128
        global_load_dword v57, v1, s[46:47] offset:128
        global_load_dword v58, v1, s[48:49] offset:128
        global_load_dword v59, v1, s[50:51] offset:128
        global_load_dword v60, v1, s[52:53] offset:128
        global_load_dword v61, v1, s[54:55] offset:128
        global_load_dword v62, v1, s[56:57] offset:128
        global_load_dword v63, v1, s[58:59] offset:128
        global_load_ushort v72, v2, s[36:37] offset:128
        global_load_ushort v73, v2, s[38:39] offset:128
        global_load_ushort v74, v2, s[40:41] offset:128
        global_load_ushort v75, v2, s[42:43] offset:128
        global_load_ushort v76, v2, s[36:37] offset:192
        global_load_ushort v77, v2, s[38:39] offset:192
        global_load_ushort v78, v2, s[40:41] offset:192
        global_load_ushort v79, v2, s[42:43] offset:192
        global_load_ushort v80, v2, s[36:37] offset:256
        global_load_ushort v81, v2, s[38:39] offset:256
        global_load_ushort v82, v2, s[40:41] offset:256
        global_load_ushort v83, v2, s[42:43] offset:256
        global_load_ushort v84, v2, s[36:37] offset:320
        global_load_ushort v85, v2, s[38:39] offset:320
        global_load_ushort v86, v2, s[40:41] offset:320
        global_load_ushort v87, v2, s[42:43] offset:320
        global_load_ushort v88, v2, s[36:37] offset:384
        global_load_ushort v89, v2, s[38:39] offset:384
        global_load_ushort v90, v2, s[40:41] offset:384
        global_load_ushort v91, v2, s[42:43] offset:384
        global_load_ushort v92, v2, s[36:37] offset:448
        global_load_ushort v93, v2, s[38:39] offset:448
        global_load_ushort v94, v2, s[40:41] offset:448
        global_load_ushort v95, v2, s[42:43] offset:448
        s_wait_loadcnt 0x2c
        v_lshlrev_b32 v64, 16, v64
        v_lshlrev_b32 v65, 16, v65
        v_lshlrev_b32 v66, 16, v66
        v_lshlrev_b32 v67, 16, v67
        s_wait_loadcnt 0x24
        v_dual_fmac_f32 v16, v64, v48 :: v_dual_fmac_f32 v21, v65, v49
        v_dual_fmac_f32 v20, v64, v49 :: v_dual_fmac_f32 v17, v65, v48
        v_dual_fmac_f32 v18, v66, v48 :: v_dual_fmac_f32 v23, v67, v49
        v_dual_fmac_f32 v22, v66, v49 :: v_dual_fmac_f32 v19, v67, v48
        v_dual_fmac_f32 v24, v64, v50 :: v_dual_fmac_f32 v29, v65, v51
        v_dual_fmac_f32 v28, v64, v51 :: v_dual_fmac_f32 v25, v65, v50
        v_dual_fmac_f32 v26, v66, v50 :: v_dual_fmac_f32 v31, v67, v51
        v_dual_fmac_f32 v30, v66, v51 :: v_dual_fmac_f32 v27, v67, v50
        v_dual_fmac_f32 v32, v64, v52 :: v_dual_fmac_f32 v37, v65, v53
        v_dual_fmac_f32 v36, v64, v53 :: v_dual_fmac_f32 v33, v65, v52
        v_dual_fmac_f32 v34, v66, v52 :: v_dual_fmac_f32 v39, v67, v53
        v_dual_fmac_f32 v38, v66, v53 :: v_dual_fmac_f32 v35, v67, v52
        v_dual_fmac_f32 v40, v64, v54 :: v_dual_fmac_f32 v45, v65, v55
        v_dual_fmac_f32 v44, v64, v55 :: v_dual_fmac_f32 v41, v65, v54
        v_dual_fmac_f32 v42, v66, v54 :: v_dual_fmac_f32 v47, v67, v55
        v_dual_fmac_f32 v46, v66, v55 :: v_dual_fmac_f32 v43, v67, v54
        global_load_dword v48, v1, s[44:45] offset:256
        global_load_dword v49, v1, s[46:47] offset:256
        global_load_dword v50, v1, s[48:49] offset:256
        global_load_dword v51, v1, s[50:51] offset:256
        global_load_dword v52, v1, s[52:53] offset:256
        global_load_dword v53, v1, s[54:55] offset:256
        global_load_dword v54, v1, s[56:57] offset:256
        global_load_dword v55, v1, s[58:59] offset:256
        s_wait_loadcnt 0x28
        v_lshlrev_b32 v68, 16, v68
        v_lshlrev_b32 v69, 16, v69
        v_lshlrev_b32 v70, 16, v70
        v_lshlrev_b32 v71, 16, v71
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v68, v56 :: v_dual_fmac_f32 v21, v69, v57
        v_dual_fmac_f32 v20, v68, v57 :: v_dual_fmac_f32 v17, v69, v56
        v_dual_fmac_f32 v18, v70, v56 :: v_dual_fmac_f32 v23, v71, v57
        v_dual_fmac_f32 v22, v70, v57 :: v_dual_fmac_f32 v19, v71, v56
        v_dual_fmac_f32 v24, v68, v58 :: v_dual_fmac_f32 v29, v69, v59
        v_dual_fmac_f32 v28, v68, v59 :: v_dual_fmac_f32 v25, v69, v58
        v_dual_fmac_f32 v26, v70, v58 :: v_dual_fmac_f32 v31, v71, v59
        v_dual_fmac_f32 v30, v70, v59 :: v_dual_fmac_f32 v27, v71, v58
        v_dual_fmac_f32 v32, v68, v60 :: v_dual_fmac_f32 v37, v69, v61
        v_dual_fmac_f32 v36, v68, v61 :: v_dual_fmac_f32 v33, v69, v60
        v_dual_fmac_f32 v34, v70, v60 :: v_dual_fmac_f32 v39, v71, v61
        v_dual_fmac_f32 v38, v70, v61 :: v_dual_fmac_f32 v35, v71, v60
        v_dual_fmac_f32 v40, v68, v62 :: v_dual_fmac_f32 v45, v69, v63
        v_dual_fmac_f32 v44, v68, v63 :: v_dual_fmac_f32 v41, v69, v62
        v_dual_fmac_f32 v42, v70, v62 :: v_dual_fmac_f32 v47, v71, v63
        v_dual_fmac_f32 v46, v70, v63 :: v_dual_fmac_f32 v43, v71, v62
        global_load_dword v56, v1, s[44:45] offset:384
        global_load_dword v57, v1, s[46:47] offset:384
        global_load_dword v58, v1, s[48:49] offset:384
        global_load_dword v59, v1, s[50:51] offset:384
        global_load_dword v60, v1, s[52:53] offset:384
        global_load_dword v61, v1, s[54:55] offset:384
        global_load_dword v62, v1, s[56:57] offset:384
        global_load_dword v63, v1, s[58:59] offset:384
        s_wait_loadcnt 0x24
        v_lshlrev_b32 v72, 16, v72
        v_lshlrev_b32 v73, 16, v73
        v_lshlrev_b32 v74, 16, v74
        v_lshlrev_b32 v75, 16, v75
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v72, v48 :: v_dual_fmac_f32 v21, v73, v49
        v_dual_fmac_f32 v20, v72, v49 :: v_dual_fmac_f32 v17, v73, v48
        v_dual_fmac_f32 v18, v74, v48 :: v_dual_fmac_f32 v23, v75, v49
        v_dual_fmac_f32 v22, v74, v49 :: v_dual_fmac_f32 v19, v75, v48
        v_dual_fmac_f32 v24, v72, v50 :: v_dual_fmac_f32 v29, v73, v51
        v_dual_fmac_f32 v28, v72, v51 :: v_dual_fmac_f32 v25, v73, v50
        v_dual_fmac_f32 v26, v74, v50 :: v_dual_fmac_f32 v31, v75, v51
        v_dual_fmac_f32 v30, v74, v51 :: v_dual_fmac_f32 v27, v75, v50
        v_dual_fmac_f32 v32, v72, v52 :: v_dual_fmac_f32 v37, v73, v53
        v_dual_fmac_f32 v36, v72, v53 :: v_dual_fmac_f32 v33, v73, v52
        v_dual_fmac_f32 v34, v74, v52 :: v_dual_fmac_f32 v39, v75, v53
        v_dual_fmac_f32 v38, v74, v53 :: v_dual_fmac_f32 v35, v75, v52
        v_dual_fmac_f32 v40, v72, v54 :: v_dual_fmac_f32 v45, v73, v55
        v_dual_fmac_f32 v44, v72, v55 :: v_dual_fmac_f32 v41, v73, v54
        v_dual_fmac_f32 v42, v74, v54 :: v_dual_fmac_f32 v47, v75, v55
        v_dual_fmac_f32 v46, v74, v55 :: v_dual_fmac_f32 v43, v75, v54
        global_load_dword v48, v1, s[44:45] offset:512
        global_load_dword v49, v1, s[46:47] offset:512
        global_load_dword v50, v1, s[48:49] offset:512
        global_load_dword v51, v1, s[50:51] offset:512
        global_load_dword v52, v1, s[52:53] offset:512
        global_load_dword v53, v1, s[54:55] offset:512
        global_load_dword v54, v1, s[56:57] offset:512
        global_load_dword v55, v1, s[58:59] offset:512
        v_lshlrev_b32 v76, 16, v76
        v_lshlrev_b32 v77, 16, v77
        v_lshlrev_b32 v78, 16, v78
        v_lshlrev_b32 v79, 16, v79
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v76, v56 :: v_dual_fmac_f32 v21, v77, v57
        v_dual_fmac_f32 v20, v76, v57 :: v_dual_fmac_f32 v17, v77, v56
        v_dual_fmac_f32 v18, v78, v56 :: v_dual_fmac_f32 v23, v79, v57
        v_dual_fmac_f32 v22, v78, v57 :: v_dual_fmac_f32 v19, v79, v56
        v_dual_fmac_f32 v24, v76, v58 :: v_dual_fmac_f32 v29, v77, v59
        v_dual_fmac_f32 v28, v76, v59 :: v_dual_fmac_f32 v25, v77, v58
        v_dual_fmac_f32 v26, v78, v58 :: v_dual_fmac_f32 v31, v79, v59
        v_dual_fmac_f32 v30, v78, v59 :: v_dual_fmac_f32 v27, v79, v58
        v_dual_fmac_f32 v32, v76, v60 :: v_dual_fmac_f32 v37, v77, v61
        v_dual_fmac_f32 v36, v76, v61 :: v_dual_fmac_f32 v33, v77, v60
        v_dual_fmac_f32 v34, v78, v60 :: v_dual_fmac_f32 v39, v79, v61
        v_dual_fmac_f32 v38, v78, v61 :: v_dual_fmac_f32 v35, v79, v60
        v_dual_fmac_f32 v40, v76, v62 :: v_dual_fmac_f32 v45, v77, v63
        v_dual_fmac_f32 v44, v76, v63 :: v_dual_fmac_f32 v41, v77, v62
        v_dual_fmac_f32 v42, v78, v62 :: v_dual_fmac_f32 v47, v79, v63
        v_dual_fmac_f32 v46, v78, v63 :: v_dual_fmac_f32 v43, v79, v62
        global_load_dword v56, v1, s[44:45] offset:640
        global_load_dword v57, v1, s[46:47] offset:640
        global_load_dword v58, v1, s[48:49] offset:640
        global_load_dword v59, v1, s[50:51] offset:640
        global_load_dword v60, v1, s[52:53] offset:640
        global_load_dword v61, v1, s[54:55] offset:640
        global_load_dword v62, v1, s[56:57] offset:640
        global_load_dword v63, v1, s[58:59] offset:640
        v_lshlrev_b32 v80, 16, v80
        v_lshlrev_b32 v81, 16, v81
        v_lshlrev_b32 v82, 16, v82
        v_lshlrev_b32 v83, 16, v83
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v80, v48 :: v_dual_fmac_f32 v21, v81, v49
        v_dual_fmac_f32 v20, v80, v49 :: v_dual_fmac_f32 v17, v81, v48
        v_dual_fmac_f32 v18, v82, v48 :: v_dual_fmac_f32 v23, v83, v49
        v_dual_fmac_f32 v22, v82, v49 :: v_dual_fmac_f32 v19, v83, v48
        v_dual_fmac_f32 v24, v80, v50 :: v_dual_fmac_f32 v29, v81, v51
        v_dual_fmac_f32 v28, v80, v51 :: v_dual_fmac_f32 v25, v81, v50
        v_dual_fmac_f32 v26, v82, v50 :: v_dual_fmac_f32 v31, v83, v51
        v_dual_fmac_f32 v30, v82, v51 :: v_dual_fmac_f32 v27, v83, v50
        v_dual_fmac_f32 v32, v80, v52 :: v_dual_fmac_f32 v37, v81, v53
        v_dual_fmac_f32 v36, v80, v53 :: v_dual_fmac_f32 v33, v81, v52
        v_dual_fmac_f32 v34, v82, v52 :: v_dual_fmac_f32 v39, v83, v53
        v_dual_fmac_f32 v38, v82, v53 :: v_dual_fmac_f32 v35, v83, v52
        v_dual_fmac_f32 v40, v80, v54 :: v_dual_fmac_f32 v45, v81, v55
        v_dual_fmac_f32 v44, v80, v55 :: v_dual_fmac_f32 v41, v81, v54
        v_dual_fmac_f32 v42, v82, v54 :: v_dual_fmac_f32 v47, v83, v55
        v_dual_fmac_f32 v46, v82, v55 :: v_dual_fmac_f32 v43, v83, v54
        global_load_dword v48, v1, s[44:45] offset:768
        global_load_dword v49, v1, s[46:47] offset:768
        global_load_dword v50, v1, s[48:49] offset:768
        global_load_dword v51, v1, s[50:51] offset:768
        global_load_dword v52, v1, s[52:53] offset:768
        global_load_dword v53, v1, s[54:55] offset:768
        global_load_dword v54, v1, s[56:57] offset:768
        global_load_dword v55, v1, s[58:59] offset:768
        v_lshlrev_b32 v84, 16, v84
        v_lshlrev_b32 v85, 16, v85
        v_lshlrev_b32 v86, 16, v86
        v_lshlrev_b32 v87, 16, v87
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v84, v56 :: v_dual_fmac_f32 v21, v85, v57
        v_dual_fmac_f32 v20, v84, v57 :: v_dual_fmac_f32 v17, v85, v56
        v_dual_fmac_f32 v18, v86, v56 :: v_dual_fmac_f32 v23, v87, v57
        v_dual_fmac_f32 v22, v86, v57 :: v_dual_fmac_f32 v19, v87, v56
        v_dual_fmac_f32 v24, v84, v58 :: v_dual_fmac_f32 v29, v85, v59
        v_dual_fmac_f32 v28, v84, v59 :: v_dual_fmac_f32 v25, v85, v58
        v_dual_fmac_f32 v26, v86, v58 :: v_dual_fmac_f32 v31, v87, v59
        v_dual_fmac_f32 v30, v86, v59 :: v_dual_fmac_f32 v27, v87, v58
        v_dual_fmac_f32 v32, v84, v60 :: v_dual_fmac_f32 v37, v85, v61
        v_dual_fmac_f32 v36, v84, v61 :: v_dual_fmac_f32 v33, v85, v60
        v_dual_fmac_f32 v34, v86, v60 :: v_dual_fmac_f32 v39, v87, v61
        v_dual_fmac_f32 v38, v86, v61 :: v_dual_fmac_f32 v35, v87, v60
        v_dual_fmac_f32 v40, v84, v62 :: v_dual_fmac_f32 v45, v85, v63
        v_dual_fmac_f32 v44, v84, v63 :: v_dual_fmac_f32 v41, v85, v62
        v_dual_fmac_f32 v42, v86, v62 :: v_dual_fmac_f32 v47, v87, v63
        v_dual_fmac_f32 v46, v86, v63 :: v_dual_fmac_f32 v43, v87, v62
        global_load_dword v56, v1, s[44:45] offset:896
        global_load_dword v57, v1, s[46:47] offset:896
        global_load_dword v58, v1, s[48:49] offset:896
        global_load_dword v59, v1, s[50:51] offset:896
        global_load_dword v60, v1, s[52:53] offset:896
        global_load_dword v61, v1, s[54:55] offset:896
        global_load_dword v62, v1, s[56:57] offset:896
        global_load_dword v63, v1, s[58:59] offset:896
        v_lshlrev_b32 v88, 16, v88
        v_lshlrev_b32 v89, 16, v89
        v_lshlrev_b32 v90, 16, v90
        v_lshlrev_b32 v91, 16, v91
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v88, v48 :: v_dual_fmac_f32 v21, v89, v49
        v_dual_fmac_f32 v20, v88, v49 :: v_dual_fmac_f32 v17, v89, v48
        v_dual_fmac_f32 v18, v90, v48 :: v_dual_fmac_f32 v23, v91, v49
        v_dual_fmac_f32 v22, v90, v49 :: v_dual_fmac_f32 v19, v91, v48
        v_dual_fmac_f32 v24, v88, v50 :: v_dual_fmac_f32 v29, v89, v51
        v_dual_fmac_f32 v28, v88, v51 :: v_dual_fmac_f32 v25, v89, v50
        v_dual_fmac_f32 v26, v90, v50 :: v_dual_fmac_f32 v31, v91, v51
        v_dual_fmac_f32 v30, v90, v51 :: v_dual_fmac_f32 v27, v91, v50
        v_dual_fmac_f32 v32, v88, v52 :: v_dual_fmac_f32 v37, v89, v53
        v_dual_fmac_f32 v36, v88, v53 :: v_dual_fmac_f32 v33, v89, v52
        v_dual_fmac_f32 v34, v90, v52 :: v_dual_fmac_f32 v39, v91, v53
        v_dual_fmac_f32 v38, v90, v53 :: v_dual_fmac_f32 v35, v91, v52
        v_dual_fmac_f32 v40, v88, v54 :: v_dual_fmac_f32 v45, v89, v55
        v_dual_fmac_f32 v44, v88, v55 :: v_dual_fmac_f32 v41, v89, v54
        v_dual_fmac_f32 v42, v90, v54 :: v_dual_fmac_f32 v47, v91, v55
        v_dual_fmac_f32 v46, v90, v55 :: v_dual_fmac_f32 v43, v91, v54
        v_lshlrev_b32 v92, 16, v92
        v_lshlrev_b32 v93, 16, v93
        v_lshlrev_b32 v94, 16, v94
        v_lshlrev_b32 v95, 16, v95
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v92, v56 :: v_dual_fmac_f32 v21, v93, v57
        v_dual_fmac_f32 v20, v92, v57 :: v_dual_fmac_f32 v17, v93, v56
        v_dual_fmac_f32 v18, v94, v56 :: v_dual_fmac_f32 v23, v95, v57
        v_dual_fmac_f32 v22, v94, v57 :: v_dual_fmac_f32 v19, v95, v56
        v_dual_fmac_f32 v24, v92, v58 :: v_dual_fmac_f32 v29, v93, v59
        v_dual_fmac_f32 v28, v92, v59 :: v_dual_fmac_f32 v25, v93, v58
        v_dual_fmac_f32 v26, v94, v58 :: v_dual_fmac_f32 v31, v95, v59
        v_dual_fmac_f32 v30, v94, v59 :: v_dual_fmac_f32 v27, v95, v58
        v_dual_fmac_f32 v32, v92, v60 :: v_dual_fmac_f32 v37, v93, v61
        v_dual_fmac_f32 v36, v92, v61 :: v_dual_fmac_f32 v33, v93, v60
        v_dual_fmac_f32 v34, v94, v60 :: v_dual_fmac_f32 v39, v95, v61
        v_dual_fmac_f32 v38, v94, v61 :: v_dual_fmac_f32 v35, v95, v60
        v_dual_fmac_f32 v40, v92, v62 :: v_dual_fmac_f32 v45, v93, v63
        v_dual_fmac_f32 v44, v92, v63 :: v_dual_fmac_f32 v41, v93, v62
        v_dual_fmac_f32 v42, v94, v62 :: v_dual_fmac_f32 v47, v95, v63
        v_dual_fmac_f32 v46, v94, v63 :: v_dual_fmac_f32 v43, v95, v62
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 512, v2
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn30
        s_branch .Lreduce
.Lreduce:
        s_mov_b32 s72, 0x76543210
        s_mov_b32 s73, 0xfedcba98
        s_mov_b32 s74, 0xffff0000
        s_mov_b32 s75, 0xff00ff00
        s_mov_b32 s76, 0xf0f0f0f0
        s_mov_b32 s77, 0xcccccccc
        s_mov_b32 s78, 0xaaaaaaaa
        v_permlanex16_b32 v12, v16, s72, s73
        v_add_f32 v16, v16, v12
        v_permlanex16_b32 v12, v17, s72, s73
        v_add_f32 v17, v17, v12
        v_permlanex16_b32 v12, v18, s72, s73
        v_add_f32 v18, v18, v12
        v_permlanex16_b32 v12, v19, s72, s73
        v_add_f32 v19, v19, v12
        v_permlanex16_b32 v12, v20, s72, s73
        v_add_f32 v20, v20, v12
        v_permlanex16_b32 v12, v21, s72, s73
        v_add_f32 v21, v21, v12
        v_permlanex16_b32 v12, v22, s72, s73
        v_add_f32 v22, v22, v12
        v_permlanex16_b32 v12, v23, s72, s73
        v_add_f32 v23, v23, v12
        v_permlanex16_b32 v12, v24, s72, s73
        v_add_f32 v24, v24, v12
        v_permlanex16_b32 v12, v25, s72, s73
        v_add_f32 v25, v25, v12
        v_permlanex16_b32 v12, v26, s72, s73
        v_add_f32 v26, v26, v12
        v_permlanex16_b32 v12, v27, s72, s73
        v_add_f32 v27, v27, v12
        v_permlanex16_b32 v12, v28, s72, s73
        v_add_f32 v28, v28, v12
        v_permlanex16_b32 v12, v29, s72, s73
        v_add_f32 v29, v29, v12
        v_permlanex16_b32 v12, v30, s72, s73
        v_add_f32 v30, v30, v12
        v_permlanex16_b32 v12, v31, s72, s73
        v_add_f32 v31, v31, v12
        v_permlanex16_b32 v12, v32, s72, s73
        v_add_f32 v32, v32, v12
        v_permlanex16_b32 v12, v33, s72, s73
        v_add_f32 v33, v33, v12
        v_permlanex16_b32 v12, v34, s72, s73
        v_add_f32 v34, v34, v12
        v_permlanex16_b32 v12, v35, s72, s73
        v_add_f32 v35, v35, v12
        v_permlanex16_b32 v12, v36, s72, s73
        v_add_f32 v36, v36, v12
        v_permlanex16_b32 v12, v37, s72, s73
        v_add_f32 v37, v37, v12
        v_permlanex16_b32 v12, v38, s72, s73
        v_add_f32 v38, v38, v12
        v_permlanex16_b32 v12, v39, s72, s73
        v_add_f32 v39, v39, v12
        v_permlanex16_b32 v12, v40, s72, s73
        v_add_f32 v40, v40, v12
        v_permlanex16_b32 v12, v41, s72, s73
        v_add_f32 v41, v41, v12
        v_permlanex16_b32 v12, v42, s72, s73
        v_add_f32 v42, v42, v12
        v_permlanex16_b32 v12, v43, s72, s73
        v_add_f32 v43, v43, v12
        v_permlanex16_b32 v12, v44, s72, s73
        v_add_f32 v44, v44, v12
        v_permlanex16_b32 v12, v45, s72, s73
        v_add_f32 v45, v45, v12
        v_permlanex16_b32 v12, v46, s72, s73
        v_add_f32 v46, v46, v12
        v_permlanex16_b32 v12, v47, s72, s73
        v_add_f32 v47, v47, v12
        v_cndmask_b32 v16, v16, v32, s74
        v_cndmask_b32 v17, v17, v33, s74
        v_cndmask_b32 v18, v18, v34, s74
        v_cndmask_b32 v19, v19, v35, s74
        v_cndmask_b32 v20, v20, v36, s74
        v_cndmask_b32 v21, v21, v37, s74
        v_cndmask_b32 v22, v22, v38, s74
        v_cndmask_b32 v23, v23, v39, s74
        v_cndmask_b32 v24, v24, v40, s74
        v_cndmask_b32 v25, v25, v41, s74
        v_cndmask_b32 v26, v26, v42, s74
        v_cndmask_b32 v27, v27, v43, s74
        v_cndmask_b32 v28, v28, v44, s74
        v_cndmask_b32 v29, v29, v45, s74
        v_cndmask_b32 v30, v30, v46, s74
        v_cndmask_b32 v31, v31, v47, s74
        v_add_f32_dpp v16, v16, v16 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v24, v24, v24 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v25, v25, v25 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v26, v26, v26 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v27, v27, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v28, v28, v28 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v29, v29, v29 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v30, v30, v30 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v31, v31, v31 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v24, s75
        v_cndmask_b32 v17, v17, v25, s75
        v_cndmask_b32 v18, v18, v26, s75
        v_cndmask_b32 v19, v19, v27, s75
        v_cndmask_b32 v20, v20, v28, s75
        v_cndmask_b32 v21, v21, v29, s75
        v_cndmask_b32 v22, v22, v30, s75
        v_cndmask_b32 v23, v23, v31, s75
        v_add_f32_dpp v16, v16, v16 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v20, s76
        v_cndmask_b32 v17, v17, v21, s76
        v_cndmask_b32 v18, v18, v22, s76
        v_cndmask_b32 v19, v19, v23, s76
        v_add_f32_dpp v16, v16, v16 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v18, s77
        v_cndmask_b32 v17, v17, v19, s77
        v_add_f32_dpp v16, v16, v16 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v17, s78
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lstore
        v_mov_b32 v4, 0
        v_maximum_f32 v16, v16, v4
        v_mul_f32 v5, 0x3d800000, v16
        v_mul_f32 v8, 0xc038aa3b, v5
        v_exp_f32 v8, v8
        v_mul_f32 v6, v5, v5
        v_mov_b32 v7, 0x3cb327a4
        v_fma_f32 v7, v7, v6, 0xbd5d0dd1
        v_sub_f32 v9, 1.0, v8
        v_add_f32 v10, 1.0, v8
        v_rcp_f32 v10, v10
        v_fma_f32 v7, v7, v6, 0x3e088889
        v_fma_f32 v7, v7, v6, 0xbeaaaaab
        v_fma_f32 v7, v7, v6, 1.0
        v_mul_f32 v7, v7, v5
        v_mul_f32 v11, v9, v10
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v5
        v_cndmask_b32 v16, v11, v7, vcc_lo
        v_mul_f32 v16, 0x41800000, v16
        v_mul_f32 v16, v16, v16
.Lstore:
        v_and_b32 v4, 3, v0
        v_lshlrev_b32 v4, 2, v4
        v_lshrrev_b32 v5, 2, v0
        v_mul_u32_u24 v6, s18, v5
        v_add_u32 v4, v4, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_and_saveexec_b32 s60, vcc_lo
        global_store_dword v4, v16, s[8:9]
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
