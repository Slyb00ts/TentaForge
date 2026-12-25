// =============================================================================
// File: nano_product_tiles_gfx1201_v1.s
// Description: Nano matrix products of eight matrix rows and up to sixteen token rows a wave over F32 and BF16 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_product_tiles_gfx1201_v1.s
// =============================================================================

        .text
        // weights, inputs, output, turns of 256 columns, GGUF type, matrix rows
        // tile records, tiles, 2^32 / tiles rounded up, bytes between output rows
        // a record: weight bytes, output bytes, live token rows, 0, sixteen 16-bit input offsets in KiB
        // type bit 31 stores (16 * tanh(max(sum, 0) / 16))^2 instead of the row sum
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_mov_b32 s98, ttmp9
        v_lshrrev_b32 v1, 5, v0
        v_and_b32 v0, 31, v0
        v_readfirstlane_b32 s96, v1
        v_lshlrev_b32 v1, 2, v0
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Ldone
        s_mul_hi_u32 s99, s98, s17
        s_cmp_eq_u32 s16, 1
        s_cselect_b32 s99, s98, s99
        s_mul_i32 s100, s99, s16
        s_sub_u32 s98, s98, s100
        s_lshl_b32 s98, s98, 6
        s_add_u32 s14, s14, s98
        s_addc_u32 s15, s15, 0
        s_mul_i32 s99, s99, 32
        s_mul_i32 s96, s96, 8
        s_add_u32 s99, s99, s96
        s_cmp_ge_u32 s99, s12
        s_cbranch_scc1 .Ldone
        s_load_dwordx16 s[20:35], s[14:15], 0x0
        s_sub_u32 s97, s12, s99
        s_lshr_b32 s101, s11, 31
        s_and_b32 s11, s11, 0x7fffffff
        s_mov_b32 s84, 0x76543210
        s_mov_b32 s85, 0xfedcba98
        s_mov_b32 s86, 0xffff0000
        s_mov_b32 s87, 0xff00ff00
        s_mov_b32 s88, 0xf0f0f0f0
        s_mov_b32 s89, 0xcccccccc
        s_mov_b32 s90, 0xaaaaaaaa
        s_wait_kmcnt 0x0
        s_add_u32 s4, s4, s20
        s_addc_u32 s5, s5, 0
        s_add_u32 s8, s8, s21
        s_addc_u32 s9, s9, 0
        s_lshl_b32 s98, s99, 2
        s_add_u32 s8, s8, s98
        s_addc_u32 s9, s9, 0
        s_cmp_gt_u32 s22, 8
        s_cbranch_scc1 .Lwide
        s_and_b32 s98, s24, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s36, s6, s98
        s_addc_u32 s37, s7, 0
        s_lshr_b32 s98, s24, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s38, s6, s98
        s_addc_u32 s39, s7, 0
        s_and_b32 s98, s25, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s40, s6, s98
        s_addc_u32 s41, s7, 0
        s_lshr_b32 s98, s25, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s42, s6, s98
        s_addc_u32 s43, s7, 0
        s_and_b32 s98, s26, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s44, s6, s98
        s_addc_u32 s45, s7, 0
        s_lshr_b32 s98, s26, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s46, s6, s98
        s_addc_u32 s47, s7, 0
        s_and_b32 s98, s27, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s48, s6, s98
        s_addc_u32 s49, s7, 0
        s_lshr_b32 s98, s27, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s50, s6, s98
        s_addc_u32 s51, s7, 0
        v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0
        v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v19, 0
        v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v21, 0
        v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v23, 0
        v_dual_mov_b32 v24, 0 :: v_dual_mov_b32 v25, 0
        v_dual_mov_b32 v26, 0 :: v_dual_mov_b32 v27, 0
        v_dual_mov_b32 v28, 0 :: v_dual_mov_b32 v29, 0
        v_dual_mov_b32 v30, 0 :: v_dual_mov_b32 v31, 0
        v_dual_mov_b32 v32, 0 :: v_dual_mov_b32 v33, 0
        v_dual_mov_b32 v34, 0 :: v_dual_mov_b32 v35, 0
        v_dual_mov_b32 v36, 0 :: v_dual_mov_b32 v37, 0
        v_dual_mov_b32 v38, 0 :: v_dual_mov_b32 v39, 0
        v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
        v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
        v_dual_mov_b32 v44, 0 :: v_dual_mov_b32 v45, 0
        v_dual_mov_b32 v46, 0 :: v_dual_mov_b32 v47, 0
        v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
        v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v51, 0
        v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v53, 0
        v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v55, 0
        v_dual_mov_b32 v56, 0 :: v_dual_mov_b32 v57, 0
        v_dual_mov_b32 v58, 0 :: v_dual_mov_b32 v59, 0
        v_dual_mov_b32 v60, 0 :: v_dual_mov_b32 v61, 0
        v_dual_mov_b32 v62, 0 :: v_dual_mov_b32 v63, 0
        v_dual_mov_b32 v64, 0 :: v_dual_mov_b32 v65, 0
        v_dual_mov_b32 v66, 0 :: v_dual_mov_b32 v67, 0
        v_dual_mov_b32 v68, 0 :: v_dual_mov_b32 v69, 0
        v_dual_mov_b32 v70, 0 :: v_dual_mov_b32 v71, 0
        v_dual_mov_b32 v72, 0 :: v_dual_mov_b32 v73, 0
        v_dual_mov_b32 v74, 0 :: v_dual_mov_b32 v75, 0
        v_dual_mov_b32 v76, 0 :: v_dual_mov_b32 v77, 0
        v_dual_mov_b32 v78, 0 :: v_dual_mov_b32 v79, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Ltype0x8
        s_cmp_eq_u32 s11, 30
        s_cbranch_scc1 .Ltype30x8
        s_branch .Ldone
.Ltype0x8:
        s_mul_i32 s96, s10, 1024
        s_mul_i32 s98, s96, s99
        s_add_u32 s68, s4, s98
        s_addc_u32 s69, s5, 0
        s_add_u32 s70, s68, s96
        s_addc_u32 s71, s69, 0
        s_add_u32 s72, s70, s96
        s_addc_u32 s73, s71, 0
        s_add_u32 s74, s72, s96
        s_addc_u32 s75, s73, 0
        s_lshl_b32 s98, s96, 2
        s_cmp_gt_u32 s97, 4
        s_cselect_b32 s98, s98, 0
        s_add_u32 s76, s68, s98
        s_addc_u32 s77, s69, 0
        s_add_u32 s78, s76, s96
        s_addc_u32 s79, s77, 0
        s_add_u32 s80, s78, s96
        s_addc_u32 s81, s79, 0
        s_add_u32 s82, s80, s96
        s_addc_u32 s83, s81, 0
        v_lshlrev_b32 v2, 2, v0
.Lturn0x8:
        global_load_dword v96, v2, s[68:69]
        global_load_dword v97, v2, s[70:71]
        global_load_dword v98, v2, s[72:73]
        global_load_dword v99, v2, s[74:75]
        global_load_dword v100, v2, s[76:77]
        global_load_dword v101, v2, s[78:79]
        global_load_dword v102, v2, s[80:81]
        global_load_dword v103, v2, s[82:83]
        global_load_dword v80, v1, s[36:37]
        global_load_dword v81, v1, s[38:39]
        global_load_dword v82, v1, s[40:41]
        global_load_dword v83, v1, s[42:43]
        global_load_dword v84, v1, s[44:45]
        global_load_dword v85, v1, s[46:47]
        global_load_dword v86, v1, s[48:49]
        global_load_dword v87, v1, s[50:51]
        global_load_dword v104, v2, s[68:69] offset:128
        global_load_dword v105, v2, s[70:71] offset:128
        global_load_dword v106, v2, s[72:73] offset:128
        global_load_dword v107, v2, s[74:75] offset:128
        global_load_dword v108, v2, s[76:77] offset:128
        global_load_dword v109, v2, s[78:79] offset:128
        global_load_dword v110, v2, s[80:81] offset:128
        global_load_dword v111, v2, s[82:83] offset:128
        global_load_dword v88, v1, s[36:37] offset:128
        global_load_dword v89, v1, s[38:39] offset:128
        global_load_dword v90, v1, s[40:41] offset:128
        global_load_dword v91, v1, s[42:43] offset:128
        global_load_dword v92, v1, s[44:45] offset:128
        global_load_dword v93, v1, s[46:47] offset:128
        global_load_dword v94, v1, s[48:49] offset:128
        global_load_dword v95, v1, s[50:51] offset:128
        global_load_dword v112, v2, s[68:69] offset:256
        global_load_dword v113, v2, s[70:71] offset:256
        global_load_dword v114, v2, s[72:73] offset:256
        global_load_dword v115, v2, s[74:75] offset:256
        global_load_dword v116, v2, s[76:77] offset:256
        global_load_dword v117, v2, s[78:79] offset:256
        global_load_dword v118, v2, s[80:81] offset:256
        global_load_dword v119, v2, s[82:83] offset:256
        global_load_dword v120, v2, s[68:69] offset:384
        global_load_dword v121, v2, s[70:71] offset:384
        global_load_dword v122, v2, s[72:73] offset:384
        global_load_dword v123, v2, s[74:75] offset:384
        global_load_dword v124, v2, s[76:77] offset:384
        global_load_dword v125, v2, s[78:79] offset:384
        global_load_dword v126, v2, s[80:81] offset:384
        global_load_dword v127, v2, s[82:83] offset:384
        s_wait_loadcnt 0x28
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v96, v80 :: v_dual_fmac_f32 v25, v97, v81
        v_dual_fmac_f32 v24, v96, v81 :: v_dual_fmac_f32 v17, v97, v80
        v_dual_fmac_f32 v18, v98, v80 :: v_dual_fmac_f32 v27, v99, v81
        v_dual_fmac_f32 v26, v98, v81 :: v_dual_fmac_f32 v19, v99, v80
        v_dual_fmac_f32 v20, v100, v80 :: v_dual_fmac_f32 v29, v101, v81
        v_dual_fmac_f32 v28, v100, v81 :: v_dual_fmac_f32 v21, v101, v80
        v_dual_fmac_f32 v22, v102, v80 :: v_dual_fmac_f32 v31, v103, v81
        v_dual_fmac_f32 v30, v102, v81 :: v_dual_fmac_f32 v23, v103, v80
        v_dual_fmac_f32 v32, v96, v82 :: v_dual_fmac_f32 v41, v97, v83
        v_dual_fmac_f32 v40, v96, v83 :: v_dual_fmac_f32 v33, v97, v82
        v_dual_fmac_f32 v34, v98, v82 :: v_dual_fmac_f32 v43, v99, v83
        v_dual_fmac_f32 v42, v98, v83 :: v_dual_fmac_f32 v35, v99, v82
        v_dual_fmac_f32 v36, v100, v82 :: v_dual_fmac_f32 v45, v101, v83
        v_dual_fmac_f32 v44, v100, v83 :: v_dual_fmac_f32 v37, v101, v82
        v_dual_fmac_f32 v38, v102, v82 :: v_dual_fmac_f32 v47, v103, v83
        v_dual_fmac_f32 v46, v102, v83 :: v_dual_fmac_f32 v39, v103, v82
        v_dual_fmac_f32 v48, v96, v84 :: v_dual_fmac_f32 v57, v97, v85
        v_dual_fmac_f32 v56, v96, v85 :: v_dual_fmac_f32 v49, v97, v84
        v_dual_fmac_f32 v50, v98, v84 :: v_dual_fmac_f32 v59, v99, v85
        v_dual_fmac_f32 v58, v98, v85 :: v_dual_fmac_f32 v51, v99, v84
        v_dual_fmac_f32 v52, v100, v84 :: v_dual_fmac_f32 v61, v101, v85
        v_dual_fmac_f32 v60, v100, v85 :: v_dual_fmac_f32 v53, v101, v84
        v_dual_fmac_f32 v54, v102, v84 :: v_dual_fmac_f32 v63, v103, v85
        v_dual_fmac_f32 v62, v102, v85 :: v_dual_fmac_f32 v55, v103, v84
        v_dual_fmac_f32 v64, v96, v86 :: v_dual_fmac_f32 v73, v97, v87
        v_dual_fmac_f32 v72, v96, v87 :: v_dual_fmac_f32 v65, v97, v86
        v_dual_fmac_f32 v66, v98, v86 :: v_dual_fmac_f32 v75, v99, v87
        v_dual_fmac_f32 v74, v98, v87 :: v_dual_fmac_f32 v67, v99, v86
        v_dual_fmac_f32 v68, v100, v86 :: v_dual_fmac_f32 v77, v101, v87
        v_dual_fmac_f32 v76, v100, v87 :: v_dual_fmac_f32 v69, v101, v86
        v_dual_fmac_f32 v70, v102, v86 :: v_dual_fmac_f32 v79, v103, v87
        v_dual_fmac_f32 v78, v102, v87 :: v_dual_fmac_f32 v71, v103, v86
        global_load_dword v80, v1, s[36:37] offset:256
        global_load_dword v81, v1, s[38:39] offset:256
        global_load_dword v82, v1, s[40:41] offset:256
        global_load_dword v83, v1, s[42:43] offset:256
        global_load_dword v84, v1, s[44:45] offset:256
        global_load_dword v85, v1, s[46:47] offset:256
        global_load_dword v86, v1, s[48:49] offset:256
        global_load_dword v87, v1, s[50:51] offset:256
        global_load_dword v96, v2, s[68:69] offset:512
        global_load_dword v97, v2, s[70:71] offset:512
        global_load_dword v98, v2, s[72:73] offset:512
        global_load_dword v99, v2, s[74:75] offset:512
        global_load_dword v100, v2, s[76:77] offset:512
        global_load_dword v101, v2, s[78:79] offset:512
        global_load_dword v102, v2, s[80:81] offset:512
        global_load_dword v103, v2, s[82:83] offset:512
        s_wait_loadcnt 0x28
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v104, v88 :: v_dual_fmac_f32 v25, v105, v89
        v_dual_fmac_f32 v24, v104, v89 :: v_dual_fmac_f32 v17, v105, v88
        v_dual_fmac_f32 v18, v106, v88 :: v_dual_fmac_f32 v27, v107, v89
        v_dual_fmac_f32 v26, v106, v89 :: v_dual_fmac_f32 v19, v107, v88
        v_dual_fmac_f32 v20, v108, v88 :: v_dual_fmac_f32 v29, v109, v89
        v_dual_fmac_f32 v28, v108, v89 :: v_dual_fmac_f32 v21, v109, v88
        v_dual_fmac_f32 v22, v110, v88 :: v_dual_fmac_f32 v31, v111, v89
        v_dual_fmac_f32 v30, v110, v89 :: v_dual_fmac_f32 v23, v111, v88
        v_dual_fmac_f32 v32, v104, v90 :: v_dual_fmac_f32 v41, v105, v91
        v_dual_fmac_f32 v40, v104, v91 :: v_dual_fmac_f32 v33, v105, v90
        v_dual_fmac_f32 v34, v106, v90 :: v_dual_fmac_f32 v43, v107, v91
        v_dual_fmac_f32 v42, v106, v91 :: v_dual_fmac_f32 v35, v107, v90
        v_dual_fmac_f32 v36, v108, v90 :: v_dual_fmac_f32 v45, v109, v91
        v_dual_fmac_f32 v44, v108, v91 :: v_dual_fmac_f32 v37, v109, v90
        v_dual_fmac_f32 v38, v110, v90 :: v_dual_fmac_f32 v47, v111, v91
        v_dual_fmac_f32 v46, v110, v91 :: v_dual_fmac_f32 v39, v111, v90
        v_dual_fmac_f32 v48, v104, v92 :: v_dual_fmac_f32 v57, v105, v93
        v_dual_fmac_f32 v56, v104, v93 :: v_dual_fmac_f32 v49, v105, v92
        v_dual_fmac_f32 v50, v106, v92 :: v_dual_fmac_f32 v59, v107, v93
        v_dual_fmac_f32 v58, v106, v93 :: v_dual_fmac_f32 v51, v107, v92
        v_dual_fmac_f32 v52, v108, v92 :: v_dual_fmac_f32 v61, v109, v93
        v_dual_fmac_f32 v60, v108, v93 :: v_dual_fmac_f32 v53, v109, v92
        v_dual_fmac_f32 v54, v110, v92 :: v_dual_fmac_f32 v63, v111, v93
        v_dual_fmac_f32 v62, v110, v93 :: v_dual_fmac_f32 v55, v111, v92
        v_dual_fmac_f32 v64, v104, v94 :: v_dual_fmac_f32 v73, v105, v95
        v_dual_fmac_f32 v72, v104, v95 :: v_dual_fmac_f32 v65, v105, v94
        v_dual_fmac_f32 v66, v106, v94 :: v_dual_fmac_f32 v75, v107, v95
        v_dual_fmac_f32 v74, v106, v95 :: v_dual_fmac_f32 v67, v107, v94
        v_dual_fmac_f32 v68, v108, v94 :: v_dual_fmac_f32 v77, v109, v95
        v_dual_fmac_f32 v76, v108, v95 :: v_dual_fmac_f32 v69, v109, v94
        v_dual_fmac_f32 v70, v110, v94 :: v_dual_fmac_f32 v79, v111, v95
        v_dual_fmac_f32 v78, v110, v95 :: v_dual_fmac_f32 v71, v111, v94
        global_load_dword v88, v1, s[36:37] offset:384
        global_load_dword v89, v1, s[38:39] offset:384
        global_load_dword v90, v1, s[40:41] offset:384
        global_load_dword v91, v1, s[42:43] offset:384
        global_load_dword v92, v1, s[44:45] offset:384
        global_load_dword v93, v1, s[46:47] offset:384
        global_load_dword v94, v1, s[48:49] offset:384
        global_load_dword v95, v1, s[50:51] offset:384
        global_load_dword v104, v2, s[68:69] offset:640
        global_load_dword v105, v2, s[70:71] offset:640
        global_load_dword v106, v2, s[72:73] offset:640
        global_load_dword v107, v2, s[74:75] offset:640
        global_load_dword v108, v2, s[76:77] offset:640
        global_load_dword v109, v2, s[78:79] offset:640
        global_load_dword v110, v2, s[80:81] offset:640
        global_load_dword v111, v2, s[82:83] offset:640
        s_wait_loadcnt 0x28
        s_wait_loadcnt 0x18
        v_dual_fmac_f32 v16, v112, v80 :: v_dual_fmac_f32 v25, v113, v81
        v_dual_fmac_f32 v24, v112, v81 :: v_dual_fmac_f32 v17, v113, v80
        v_dual_fmac_f32 v18, v114, v80 :: v_dual_fmac_f32 v27, v115, v81
        v_dual_fmac_f32 v26, v114, v81 :: v_dual_fmac_f32 v19, v115, v80
        v_dual_fmac_f32 v20, v116, v80 :: v_dual_fmac_f32 v29, v117, v81
        v_dual_fmac_f32 v28, v116, v81 :: v_dual_fmac_f32 v21, v117, v80
        v_dual_fmac_f32 v22, v118, v80 :: v_dual_fmac_f32 v31, v119, v81
        v_dual_fmac_f32 v30, v118, v81 :: v_dual_fmac_f32 v23, v119, v80
        v_dual_fmac_f32 v32, v112, v82 :: v_dual_fmac_f32 v41, v113, v83
        v_dual_fmac_f32 v40, v112, v83 :: v_dual_fmac_f32 v33, v113, v82
        v_dual_fmac_f32 v34, v114, v82 :: v_dual_fmac_f32 v43, v115, v83
        v_dual_fmac_f32 v42, v114, v83 :: v_dual_fmac_f32 v35, v115, v82
        v_dual_fmac_f32 v36, v116, v82 :: v_dual_fmac_f32 v45, v117, v83
        v_dual_fmac_f32 v44, v116, v83 :: v_dual_fmac_f32 v37, v117, v82
        v_dual_fmac_f32 v38, v118, v82 :: v_dual_fmac_f32 v47, v119, v83
        v_dual_fmac_f32 v46, v118, v83 :: v_dual_fmac_f32 v39, v119, v82
        v_dual_fmac_f32 v48, v112, v84 :: v_dual_fmac_f32 v57, v113, v85
        v_dual_fmac_f32 v56, v112, v85 :: v_dual_fmac_f32 v49, v113, v84
        v_dual_fmac_f32 v50, v114, v84 :: v_dual_fmac_f32 v59, v115, v85
        v_dual_fmac_f32 v58, v114, v85 :: v_dual_fmac_f32 v51, v115, v84
        v_dual_fmac_f32 v52, v116, v84 :: v_dual_fmac_f32 v61, v117, v85
        v_dual_fmac_f32 v60, v116, v85 :: v_dual_fmac_f32 v53, v117, v84
        v_dual_fmac_f32 v54, v118, v84 :: v_dual_fmac_f32 v63, v119, v85
        v_dual_fmac_f32 v62, v118, v85 :: v_dual_fmac_f32 v55, v119, v84
        v_dual_fmac_f32 v64, v112, v86 :: v_dual_fmac_f32 v73, v113, v87
        v_dual_fmac_f32 v72, v112, v87 :: v_dual_fmac_f32 v65, v113, v86
        v_dual_fmac_f32 v66, v114, v86 :: v_dual_fmac_f32 v75, v115, v87
        v_dual_fmac_f32 v74, v114, v87 :: v_dual_fmac_f32 v67, v115, v86
        v_dual_fmac_f32 v68, v116, v86 :: v_dual_fmac_f32 v77, v117, v87
        v_dual_fmac_f32 v76, v116, v87 :: v_dual_fmac_f32 v69, v117, v86
        v_dual_fmac_f32 v70, v118, v86 :: v_dual_fmac_f32 v79, v119, v87
        v_dual_fmac_f32 v78, v118, v87 :: v_dual_fmac_f32 v71, v119, v86
        global_load_dword v80, v1, s[36:37] offset:512
        global_load_dword v81, v1, s[38:39] offset:512
        global_load_dword v82, v1, s[40:41] offset:512
        global_load_dword v83, v1, s[42:43] offset:512
        global_load_dword v84, v1, s[44:45] offset:512
        global_load_dword v85, v1, s[46:47] offset:512
        global_load_dword v86, v1, s[48:49] offset:512
        global_load_dword v87, v1, s[50:51] offset:512
        global_load_dword v112, v2, s[68:69] offset:768
        global_load_dword v113, v2, s[70:71] offset:768
        global_load_dword v114, v2, s[72:73] offset:768
        global_load_dword v115, v2, s[74:75] offset:768
        global_load_dword v116, v2, s[76:77] offset:768
        global_load_dword v117, v2, s[78:79] offset:768
        global_load_dword v118, v2, s[80:81] offset:768
        global_load_dword v119, v2, s[82:83] offset:768
        s_wait_loadcnt 0x18
        v_dual_fmac_f32 v16, v120, v88 :: v_dual_fmac_f32 v25, v121, v89
        v_dual_fmac_f32 v24, v120, v89 :: v_dual_fmac_f32 v17, v121, v88
        v_dual_fmac_f32 v18, v122, v88 :: v_dual_fmac_f32 v27, v123, v89
        v_dual_fmac_f32 v26, v122, v89 :: v_dual_fmac_f32 v19, v123, v88
        v_dual_fmac_f32 v20, v124, v88 :: v_dual_fmac_f32 v29, v125, v89
        v_dual_fmac_f32 v28, v124, v89 :: v_dual_fmac_f32 v21, v125, v88
        v_dual_fmac_f32 v22, v126, v88 :: v_dual_fmac_f32 v31, v127, v89
        v_dual_fmac_f32 v30, v126, v89 :: v_dual_fmac_f32 v23, v127, v88
        v_dual_fmac_f32 v32, v120, v90 :: v_dual_fmac_f32 v41, v121, v91
        v_dual_fmac_f32 v40, v120, v91 :: v_dual_fmac_f32 v33, v121, v90
        v_dual_fmac_f32 v34, v122, v90 :: v_dual_fmac_f32 v43, v123, v91
        v_dual_fmac_f32 v42, v122, v91 :: v_dual_fmac_f32 v35, v123, v90
        v_dual_fmac_f32 v36, v124, v90 :: v_dual_fmac_f32 v45, v125, v91
        v_dual_fmac_f32 v44, v124, v91 :: v_dual_fmac_f32 v37, v125, v90
        v_dual_fmac_f32 v38, v126, v90 :: v_dual_fmac_f32 v47, v127, v91
        v_dual_fmac_f32 v46, v126, v91 :: v_dual_fmac_f32 v39, v127, v90
        v_dual_fmac_f32 v48, v120, v92 :: v_dual_fmac_f32 v57, v121, v93
        v_dual_fmac_f32 v56, v120, v93 :: v_dual_fmac_f32 v49, v121, v92
        v_dual_fmac_f32 v50, v122, v92 :: v_dual_fmac_f32 v59, v123, v93
        v_dual_fmac_f32 v58, v122, v93 :: v_dual_fmac_f32 v51, v123, v92
        v_dual_fmac_f32 v52, v124, v92 :: v_dual_fmac_f32 v61, v125, v93
        v_dual_fmac_f32 v60, v124, v93 :: v_dual_fmac_f32 v53, v125, v92
        v_dual_fmac_f32 v54, v126, v92 :: v_dual_fmac_f32 v63, v127, v93
        v_dual_fmac_f32 v62, v126, v93 :: v_dual_fmac_f32 v55, v127, v92
        v_dual_fmac_f32 v64, v120, v94 :: v_dual_fmac_f32 v73, v121, v95
        v_dual_fmac_f32 v72, v120, v95 :: v_dual_fmac_f32 v65, v121, v94
        v_dual_fmac_f32 v66, v122, v94 :: v_dual_fmac_f32 v75, v123, v95
        v_dual_fmac_f32 v74, v122, v95 :: v_dual_fmac_f32 v67, v123, v94
        v_dual_fmac_f32 v68, v124, v94 :: v_dual_fmac_f32 v77, v125, v95
        v_dual_fmac_f32 v76, v124, v95 :: v_dual_fmac_f32 v69, v125, v94
        v_dual_fmac_f32 v70, v126, v94 :: v_dual_fmac_f32 v79, v127, v95
        v_dual_fmac_f32 v78, v126, v95 :: v_dual_fmac_f32 v71, v127, v94
        global_load_dword v88, v1, s[36:37] offset:640
        global_load_dword v89, v1, s[38:39] offset:640
        global_load_dword v90, v1, s[40:41] offset:640
        global_load_dword v91, v1, s[42:43] offset:640
        global_load_dword v92, v1, s[44:45] offset:640
        global_load_dword v93, v1, s[46:47] offset:640
        global_load_dword v94, v1, s[48:49] offset:640
        global_load_dword v95, v1, s[50:51] offset:640
        global_load_dword v120, v2, s[68:69] offset:896
        global_load_dword v121, v2, s[70:71] offset:896
        global_load_dword v122, v2, s[72:73] offset:896
        global_load_dword v123, v2, s[74:75] offset:896
        global_load_dword v124, v2, s[76:77] offset:896
        global_load_dword v125, v2, s[78:79] offset:896
        global_load_dword v126, v2, s[80:81] offset:896
        global_load_dword v127, v2, s[82:83] offset:896
        s_wait_loadcnt 0x18
        v_dual_fmac_f32 v16, v96, v80 :: v_dual_fmac_f32 v25, v97, v81
        v_dual_fmac_f32 v24, v96, v81 :: v_dual_fmac_f32 v17, v97, v80
        v_dual_fmac_f32 v18, v98, v80 :: v_dual_fmac_f32 v27, v99, v81
        v_dual_fmac_f32 v26, v98, v81 :: v_dual_fmac_f32 v19, v99, v80
        v_dual_fmac_f32 v20, v100, v80 :: v_dual_fmac_f32 v29, v101, v81
        v_dual_fmac_f32 v28, v100, v81 :: v_dual_fmac_f32 v21, v101, v80
        v_dual_fmac_f32 v22, v102, v80 :: v_dual_fmac_f32 v31, v103, v81
        v_dual_fmac_f32 v30, v102, v81 :: v_dual_fmac_f32 v23, v103, v80
        v_dual_fmac_f32 v32, v96, v82 :: v_dual_fmac_f32 v41, v97, v83
        v_dual_fmac_f32 v40, v96, v83 :: v_dual_fmac_f32 v33, v97, v82
        v_dual_fmac_f32 v34, v98, v82 :: v_dual_fmac_f32 v43, v99, v83
        v_dual_fmac_f32 v42, v98, v83 :: v_dual_fmac_f32 v35, v99, v82
        v_dual_fmac_f32 v36, v100, v82 :: v_dual_fmac_f32 v45, v101, v83
        v_dual_fmac_f32 v44, v100, v83 :: v_dual_fmac_f32 v37, v101, v82
        v_dual_fmac_f32 v38, v102, v82 :: v_dual_fmac_f32 v47, v103, v83
        v_dual_fmac_f32 v46, v102, v83 :: v_dual_fmac_f32 v39, v103, v82
        v_dual_fmac_f32 v48, v96, v84 :: v_dual_fmac_f32 v57, v97, v85
        v_dual_fmac_f32 v56, v96, v85 :: v_dual_fmac_f32 v49, v97, v84
        v_dual_fmac_f32 v50, v98, v84 :: v_dual_fmac_f32 v59, v99, v85
        v_dual_fmac_f32 v58, v98, v85 :: v_dual_fmac_f32 v51, v99, v84
        v_dual_fmac_f32 v52, v100, v84 :: v_dual_fmac_f32 v61, v101, v85
        v_dual_fmac_f32 v60, v100, v85 :: v_dual_fmac_f32 v53, v101, v84
        v_dual_fmac_f32 v54, v102, v84 :: v_dual_fmac_f32 v63, v103, v85
        v_dual_fmac_f32 v62, v102, v85 :: v_dual_fmac_f32 v55, v103, v84
        v_dual_fmac_f32 v64, v96, v86 :: v_dual_fmac_f32 v73, v97, v87
        v_dual_fmac_f32 v72, v96, v87 :: v_dual_fmac_f32 v65, v97, v86
        v_dual_fmac_f32 v66, v98, v86 :: v_dual_fmac_f32 v75, v99, v87
        v_dual_fmac_f32 v74, v98, v87 :: v_dual_fmac_f32 v67, v99, v86
        v_dual_fmac_f32 v68, v100, v86 :: v_dual_fmac_f32 v77, v101, v87
        v_dual_fmac_f32 v76, v100, v87 :: v_dual_fmac_f32 v69, v101, v86
        v_dual_fmac_f32 v70, v102, v86 :: v_dual_fmac_f32 v79, v103, v87
        v_dual_fmac_f32 v78, v102, v87 :: v_dual_fmac_f32 v71, v103, v86
        global_load_dword v80, v1, s[36:37] offset:768
        global_load_dword v81, v1, s[38:39] offset:768
        global_load_dword v82, v1, s[40:41] offset:768
        global_load_dword v83, v1, s[42:43] offset:768
        global_load_dword v84, v1, s[44:45] offset:768
        global_load_dword v85, v1, s[46:47] offset:768
        global_load_dword v86, v1, s[48:49] offset:768
        global_load_dword v87, v1, s[50:51] offset:768
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v104, v88 :: v_dual_fmac_f32 v25, v105, v89
        v_dual_fmac_f32 v24, v104, v89 :: v_dual_fmac_f32 v17, v105, v88
        v_dual_fmac_f32 v18, v106, v88 :: v_dual_fmac_f32 v27, v107, v89
        v_dual_fmac_f32 v26, v106, v89 :: v_dual_fmac_f32 v19, v107, v88
        v_dual_fmac_f32 v20, v108, v88 :: v_dual_fmac_f32 v29, v109, v89
        v_dual_fmac_f32 v28, v108, v89 :: v_dual_fmac_f32 v21, v109, v88
        v_dual_fmac_f32 v22, v110, v88 :: v_dual_fmac_f32 v31, v111, v89
        v_dual_fmac_f32 v30, v110, v89 :: v_dual_fmac_f32 v23, v111, v88
        v_dual_fmac_f32 v32, v104, v90 :: v_dual_fmac_f32 v41, v105, v91
        v_dual_fmac_f32 v40, v104, v91 :: v_dual_fmac_f32 v33, v105, v90
        v_dual_fmac_f32 v34, v106, v90 :: v_dual_fmac_f32 v43, v107, v91
        v_dual_fmac_f32 v42, v106, v91 :: v_dual_fmac_f32 v35, v107, v90
        v_dual_fmac_f32 v36, v108, v90 :: v_dual_fmac_f32 v45, v109, v91
        v_dual_fmac_f32 v44, v108, v91 :: v_dual_fmac_f32 v37, v109, v90
        v_dual_fmac_f32 v38, v110, v90 :: v_dual_fmac_f32 v47, v111, v91
        v_dual_fmac_f32 v46, v110, v91 :: v_dual_fmac_f32 v39, v111, v90
        v_dual_fmac_f32 v48, v104, v92 :: v_dual_fmac_f32 v57, v105, v93
        v_dual_fmac_f32 v56, v104, v93 :: v_dual_fmac_f32 v49, v105, v92
        v_dual_fmac_f32 v50, v106, v92 :: v_dual_fmac_f32 v59, v107, v93
        v_dual_fmac_f32 v58, v106, v93 :: v_dual_fmac_f32 v51, v107, v92
        v_dual_fmac_f32 v52, v108, v92 :: v_dual_fmac_f32 v61, v109, v93
        v_dual_fmac_f32 v60, v108, v93 :: v_dual_fmac_f32 v53, v109, v92
        v_dual_fmac_f32 v54, v110, v92 :: v_dual_fmac_f32 v63, v111, v93
        v_dual_fmac_f32 v62, v110, v93 :: v_dual_fmac_f32 v55, v111, v92
        v_dual_fmac_f32 v64, v104, v94 :: v_dual_fmac_f32 v73, v105, v95
        v_dual_fmac_f32 v72, v104, v95 :: v_dual_fmac_f32 v65, v105, v94
        v_dual_fmac_f32 v66, v106, v94 :: v_dual_fmac_f32 v75, v107, v95
        v_dual_fmac_f32 v74, v106, v95 :: v_dual_fmac_f32 v67, v107, v94
        v_dual_fmac_f32 v68, v108, v94 :: v_dual_fmac_f32 v77, v109, v95
        v_dual_fmac_f32 v76, v108, v95 :: v_dual_fmac_f32 v69, v109, v94
        v_dual_fmac_f32 v70, v110, v94 :: v_dual_fmac_f32 v79, v111, v95
        v_dual_fmac_f32 v78, v110, v95 :: v_dual_fmac_f32 v71, v111, v94
        global_load_dword v88, v1, s[36:37] offset:896
        global_load_dword v89, v1, s[38:39] offset:896
        global_load_dword v90, v1, s[40:41] offset:896
        global_load_dword v91, v1, s[42:43] offset:896
        global_load_dword v92, v1, s[44:45] offset:896
        global_load_dword v93, v1, s[46:47] offset:896
        global_load_dword v94, v1, s[48:49] offset:896
        global_load_dword v95, v1, s[50:51] offset:896
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v112, v80 :: v_dual_fmac_f32 v25, v113, v81
        v_dual_fmac_f32 v24, v112, v81 :: v_dual_fmac_f32 v17, v113, v80
        v_dual_fmac_f32 v18, v114, v80 :: v_dual_fmac_f32 v27, v115, v81
        v_dual_fmac_f32 v26, v114, v81 :: v_dual_fmac_f32 v19, v115, v80
        v_dual_fmac_f32 v20, v116, v80 :: v_dual_fmac_f32 v29, v117, v81
        v_dual_fmac_f32 v28, v116, v81 :: v_dual_fmac_f32 v21, v117, v80
        v_dual_fmac_f32 v22, v118, v80 :: v_dual_fmac_f32 v31, v119, v81
        v_dual_fmac_f32 v30, v118, v81 :: v_dual_fmac_f32 v23, v119, v80
        v_dual_fmac_f32 v32, v112, v82 :: v_dual_fmac_f32 v41, v113, v83
        v_dual_fmac_f32 v40, v112, v83 :: v_dual_fmac_f32 v33, v113, v82
        v_dual_fmac_f32 v34, v114, v82 :: v_dual_fmac_f32 v43, v115, v83
        v_dual_fmac_f32 v42, v114, v83 :: v_dual_fmac_f32 v35, v115, v82
        v_dual_fmac_f32 v36, v116, v82 :: v_dual_fmac_f32 v45, v117, v83
        v_dual_fmac_f32 v44, v116, v83 :: v_dual_fmac_f32 v37, v117, v82
        v_dual_fmac_f32 v38, v118, v82 :: v_dual_fmac_f32 v47, v119, v83
        v_dual_fmac_f32 v46, v118, v83 :: v_dual_fmac_f32 v39, v119, v82
        v_dual_fmac_f32 v48, v112, v84 :: v_dual_fmac_f32 v57, v113, v85
        v_dual_fmac_f32 v56, v112, v85 :: v_dual_fmac_f32 v49, v113, v84
        v_dual_fmac_f32 v50, v114, v84 :: v_dual_fmac_f32 v59, v115, v85
        v_dual_fmac_f32 v58, v114, v85 :: v_dual_fmac_f32 v51, v115, v84
        v_dual_fmac_f32 v52, v116, v84 :: v_dual_fmac_f32 v61, v117, v85
        v_dual_fmac_f32 v60, v116, v85 :: v_dual_fmac_f32 v53, v117, v84
        v_dual_fmac_f32 v54, v118, v84 :: v_dual_fmac_f32 v63, v119, v85
        v_dual_fmac_f32 v62, v118, v85 :: v_dual_fmac_f32 v55, v119, v84
        v_dual_fmac_f32 v64, v112, v86 :: v_dual_fmac_f32 v73, v113, v87
        v_dual_fmac_f32 v72, v112, v87 :: v_dual_fmac_f32 v65, v113, v86
        v_dual_fmac_f32 v66, v114, v86 :: v_dual_fmac_f32 v75, v115, v87
        v_dual_fmac_f32 v74, v114, v87 :: v_dual_fmac_f32 v67, v115, v86
        v_dual_fmac_f32 v68, v116, v86 :: v_dual_fmac_f32 v77, v117, v87
        v_dual_fmac_f32 v76, v116, v87 :: v_dual_fmac_f32 v69, v117, v86
        v_dual_fmac_f32 v70, v118, v86 :: v_dual_fmac_f32 v79, v119, v87
        v_dual_fmac_f32 v78, v118, v87 :: v_dual_fmac_f32 v71, v119, v86
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v120, v88 :: v_dual_fmac_f32 v25, v121, v89
        v_dual_fmac_f32 v24, v120, v89 :: v_dual_fmac_f32 v17, v121, v88
        v_dual_fmac_f32 v18, v122, v88 :: v_dual_fmac_f32 v27, v123, v89
        v_dual_fmac_f32 v26, v122, v89 :: v_dual_fmac_f32 v19, v123, v88
        v_dual_fmac_f32 v20, v124, v88 :: v_dual_fmac_f32 v29, v125, v89
        v_dual_fmac_f32 v28, v124, v89 :: v_dual_fmac_f32 v21, v125, v88
        v_dual_fmac_f32 v22, v126, v88 :: v_dual_fmac_f32 v31, v127, v89
        v_dual_fmac_f32 v30, v126, v89 :: v_dual_fmac_f32 v23, v127, v88
        v_dual_fmac_f32 v32, v120, v90 :: v_dual_fmac_f32 v41, v121, v91
        v_dual_fmac_f32 v40, v120, v91 :: v_dual_fmac_f32 v33, v121, v90
        v_dual_fmac_f32 v34, v122, v90 :: v_dual_fmac_f32 v43, v123, v91
        v_dual_fmac_f32 v42, v122, v91 :: v_dual_fmac_f32 v35, v123, v90
        v_dual_fmac_f32 v36, v124, v90 :: v_dual_fmac_f32 v45, v125, v91
        v_dual_fmac_f32 v44, v124, v91 :: v_dual_fmac_f32 v37, v125, v90
        v_dual_fmac_f32 v38, v126, v90 :: v_dual_fmac_f32 v47, v127, v91
        v_dual_fmac_f32 v46, v126, v91 :: v_dual_fmac_f32 v39, v127, v90
        v_dual_fmac_f32 v48, v120, v92 :: v_dual_fmac_f32 v57, v121, v93
        v_dual_fmac_f32 v56, v120, v93 :: v_dual_fmac_f32 v49, v121, v92
        v_dual_fmac_f32 v50, v122, v92 :: v_dual_fmac_f32 v59, v123, v93
        v_dual_fmac_f32 v58, v122, v93 :: v_dual_fmac_f32 v51, v123, v92
        v_dual_fmac_f32 v52, v124, v92 :: v_dual_fmac_f32 v61, v125, v93
        v_dual_fmac_f32 v60, v124, v93 :: v_dual_fmac_f32 v53, v125, v92
        v_dual_fmac_f32 v54, v126, v92 :: v_dual_fmac_f32 v63, v127, v93
        v_dual_fmac_f32 v62, v126, v93 :: v_dual_fmac_f32 v55, v127, v92
        v_dual_fmac_f32 v64, v120, v94 :: v_dual_fmac_f32 v73, v121, v95
        v_dual_fmac_f32 v72, v120, v95 :: v_dual_fmac_f32 v65, v121, v94
        v_dual_fmac_f32 v66, v122, v94 :: v_dual_fmac_f32 v75, v123, v95
        v_dual_fmac_f32 v74, v122, v95 :: v_dual_fmac_f32 v67, v123, v94
        v_dual_fmac_f32 v68, v124, v94 :: v_dual_fmac_f32 v77, v125, v95
        v_dual_fmac_f32 v76, v124, v95 :: v_dual_fmac_f32 v69, v125, v94
        v_dual_fmac_f32 v70, v126, v94 :: v_dual_fmac_f32 v79, v127, v95
        v_dual_fmac_f32 v78, v126, v95 :: v_dual_fmac_f32 v71, v127, v94
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 1024, v2
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn0x8
        s_branch .Lreduce8
.Ltype30x8:
        s_mul_i32 s96, s10, 512
        s_mul_i32 s98, s96, s99
        s_add_u32 s68, s4, s98
        s_addc_u32 s69, s5, 0
        s_add_u32 s70, s68, s96
        s_addc_u32 s71, s69, 0
        s_add_u32 s72, s70, s96
        s_addc_u32 s73, s71, 0
        s_add_u32 s74, s72, s96
        s_addc_u32 s75, s73, 0
        s_lshl_b32 s98, s96, 2
        s_cmp_gt_u32 s97, 4
        s_cselect_b32 s98, s98, 0
        s_add_u32 s76, s68, s98
        s_addc_u32 s77, s69, 0
        s_add_u32 s78, s76, s96
        s_addc_u32 s79, s77, 0
        s_add_u32 s80, s78, s96
        s_addc_u32 s81, s79, 0
        s_add_u32 s82, s80, s96
        s_addc_u32 s83, s81, 0
        v_lshlrev_b32 v2, 1, v0
.Lturn30x8:
        global_load_ushort v96, v2, s[68:69]
        global_load_ushort v97, v2, s[70:71]
        global_load_ushort v98, v2, s[72:73]
        global_load_ushort v99, v2, s[74:75]
        global_load_ushort v100, v2, s[76:77]
        global_load_ushort v101, v2, s[78:79]
        global_load_ushort v102, v2, s[80:81]
        global_load_ushort v103, v2, s[82:83]
        global_load_dword v80, v1, s[36:37]
        global_load_dword v81, v1, s[38:39]
        global_load_dword v82, v1, s[40:41]
        global_load_dword v83, v1, s[42:43]
        global_load_dword v84, v1, s[44:45]
        global_load_dword v85, v1, s[46:47]
        global_load_dword v86, v1, s[48:49]
        global_load_dword v87, v1, s[50:51]
        global_load_ushort v104, v2, s[68:69] offset:64
        global_load_ushort v105, v2, s[70:71] offset:64
        global_load_ushort v106, v2, s[72:73] offset:64
        global_load_ushort v107, v2, s[74:75] offset:64
        global_load_ushort v108, v2, s[76:77] offset:64
        global_load_ushort v109, v2, s[78:79] offset:64
        global_load_ushort v110, v2, s[80:81] offset:64
        global_load_ushort v111, v2, s[82:83] offset:64
        global_load_dword v88, v1, s[36:37] offset:128
        global_load_dword v89, v1, s[38:39] offset:128
        global_load_dword v90, v1, s[40:41] offset:128
        global_load_dword v91, v1, s[42:43] offset:128
        global_load_dword v92, v1, s[44:45] offset:128
        global_load_dword v93, v1, s[46:47] offset:128
        global_load_dword v94, v1, s[48:49] offset:128
        global_load_dword v95, v1, s[50:51] offset:128
        global_load_ushort v112, v2, s[68:69] offset:128
        global_load_ushort v113, v2, s[70:71] offset:128
        global_load_ushort v114, v2, s[72:73] offset:128
        global_load_ushort v115, v2, s[74:75] offset:128
        global_load_ushort v116, v2, s[76:77] offset:128
        global_load_ushort v117, v2, s[78:79] offset:128
        global_load_ushort v118, v2, s[80:81] offset:128
        global_load_ushort v119, v2, s[82:83] offset:128
        global_load_ushort v120, v2, s[68:69] offset:192
        global_load_ushort v121, v2, s[70:71] offset:192
        global_load_ushort v122, v2, s[72:73] offset:192
        global_load_ushort v123, v2, s[74:75] offset:192
        global_load_ushort v124, v2, s[76:77] offset:192
        global_load_ushort v125, v2, s[78:79] offset:192
        global_load_ushort v126, v2, s[80:81] offset:192
        global_load_ushort v127, v2, s[82:83] offset:192
        s_wait_loadcnt 0x28
        v_lshlrev_b32 v96, 16, v96
        v_lshlrev_b32 v97, 16, v97
        v_lshlrev_b32 v98, 16, v98
        v_lshlrev_b32 v99, 16, v99
        v_lshlrev_b32 v100, 16, v100
        v_lshlrev_b32 v101, 16, v101
        v_lshlrev_b32 v102, 16, v102
        v_lshlrev_b32 v103, 16, v103
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v96, v80 :: v_dual_fmac_f32 v25, v97, v81
        v_dual_fmac_f32 v24, v96, v81 :: v_dual_fmac_f32 v17, v97, v80
        v_dual_fmac_f32 v18, v98, v80 :: v_dual_fmac_f32 v27, v99, v81
        v_dual_fmac_f32 v26, v98, v81 :: v_dual_fmac_f32 v19, v99, v80
        v_dual_fmac_f32 v20, v100, v80 :: v_dual_fmac_f32 v29, v101, v81
        v_dual_fmac_f32 v28, v100, v81 :: v_dual_fmac_f32 v21, v101, v80
        v_dual_fmac_f32 v22, v102, v80 :: v_dual_fmac_f32 v31, v103, v81
        v_dual_fmac_f32 v30, v102, v81 :: v_dual_fmac_f32 v23, v103, v80
        v_dual_fmac_f32 v32, v96, v82 :: v_dual_fmac_f32 v41, v97, v83
        v_dual_fmac_f32 v40, v96, v83 :: v_dual_fmac_f32 v33, v97, v82
        v_dual_fmac_f32 v34, v98, v82 :: v_dual_fmac_f32 v43, v99, v83
        v_dual_fmac_f32 v42, v98, v83 :: v_dual_fmac_f32 v35, v99, v82
        v_dual_fmac_f32 v36, v100, v82 :: v_dual_fmac_f32 v45, v101, v83
        v_dual_fmac_f32 v44, v100, v83 :: v_dual_fmac_f32 v37, v101, v82
        v_dual_fmac_f32 v38, v102, v82 :: v_dual_fmac_f32 v47, v103, v83
        v_dual_fmac_f32 v46, v102, v83 :: v_dual_fmac_f32 v39, v103, v82
        v_dual_fmac_f32 v48, v96, v84 :: v_dual_fmac_f32 v57, v97, v85
        v_dual_fmac_f32 v56, v96, v85 :: v_dual_fmac_f32 v49, v97, v84
        v_dual_fmac_f32 v50, v98, v84 :: v_dual_fmac_f32 v59, v99, v85
        v_dual_fmac_f32 v58, v98, v85 :: v_dual_fmac_f32 v51, v99, v84
        v_dual_fmac_f32 v52, v100, v84 :: v_dual_fmac_f32 v61, v101, v85
        v_dual_fmac_f32 v60, v100, v85 :: v_dual_fmac_f32 v53, v101, v84
        v_dual_fmac_f32 v54, v102, v84 :: v_dual_fmac_f32 v63, v103, v85
        v_dual_fmac_f32 v62, v102, v85 :: v_dual_fmac_f32 v55, v103, v84
        v_dual_fmac_f32 v64, v96, v86 :: v_dual_fmac_f32 v73, v97, v87
        v_dual_fmac_f32 v72, v96, v87 :: v_dual_fmac_f32 v65, v97, v86
        v_dual_fmac_f32 v66, v98, v86 :: v_dual_fmac_f32 v75, v99, v87
        v_dual_fmac_f32 v74, v98, v87 :: v_dual_fmac_f32 v67, v99, v86
        v_dual_fmac_f32 v68, v100, v86 :: v_dual_fmac_f32 v77, v101, v87
        v_dual_fmac_f32 v76, v100, v87 :: v_dual_fmac_f32 v69, v101, v86
        v_dual_fmac_f32 v70, v102, v86 :: v_dual_fmac_f32 v79, v103, v87
        v_dual_fmac_f32 v78, v102, v87 :: v_dual_fmac_f32 v71, v103, v86
        global_load_dword v80, v1, s[36:37] offset:256
        global_load_dword v81, v1, s[38:39] offset:256
        global_load_dword v82, v1, s[40:41] offset:256
        global_load_dword v83, v1, s[42:43] offset:256
        global_load_dword v84, v1, s[44:45] offset:256
        global_load_dword v85, v1, s[46:47] offset:256
        global_load_dword v86, v1, s[48:49] offset:256
        global_load_dword v87, v1, s[50:51] offset:256
        global_load_ushort v96, v2, s[68:69] offset:256
        global_load_ushort v97, v2, s[70:71] offset:256
        global_load_ushort v98, v2, s[72:73] offset:256
        global_load_ushort v99, v2, s[74:75] offset:256
        global_load_ushort v100, v2, s[76:77] offset:256
        global_load_ushort v101, v2, s[78:79] offset:256
        global_load_ushort v102, v2, s[80:81] offset:256
        global_load_ushort v103, v2, s[82:83] offset:256
        s_wait_loadcnt 0x28
        v_lshlrev_b32 v104, 16, v104
        v_lshlrev_b32 v105, 16, v105
        v_lshlrev_b32 v106, 16, v106
        v_lshlrev_b32 v107, 16, v107
        v_lshlrev_b32 v108, 16, v108
        v_lshlrev_b32 v109, 16, v109
        v_lshlrev_b32 v110, 16, v110
        v_lshlrev_b32 v111, 16, v111
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v104, v88 :: v_dual_fmac_f32 v25, v105, v89
        v_dual_fmac_f32 v24, v104, v89 :: v_dual_fmac_f32 v17, v105, v88
        v_dual_fmac_f32 v18, v106, v88 :: v_dual_fmac_f32 v27, v107, v89
        v_dual_fmac_f32 v26, v106, v89 :: v_dual_fmac_f32 v19, v107, v88
        v_dual_fmac_f32 v20, v108, v88 :: v_dual_fmac_f32 v29, v109, v89
        v_dual_fmac_f32 v28, v108, v89 :: v_dual_fmac_f32 v21, v109, v88
        v_dual_fmac_f32 v22, v110, v88 :: v_dual_fmac_f32 v31, v111, v89
        v_dual_fmac_f32 v30, v110, v89 :: v_dual_fmac_f32 v23, v111, v88
        v_dual_fmac_f32 v32, v104, v90 :: v_dual_fmac_f32 v41, v105, v91
        v_dual_fmac_f32 v40, v104, v91 :: v_dual_fmac_f32 v33, v105, v90
        v_dual_fmac_f32 v34, v106, v90 :: v_dual_fmac_f32 v43, v107, v91
        v_dual_fmac_f32 v42, v106, v91 :: v_dual_fmac_f32 v35, v107, v90
        v_dual_fmac_f32 v36, v108, v90 :: v_dual_fmac_f32 v45, v109, v91
        v_dual_fmac_f32 v44, v108, v91 :: v_dual_fmac_f32 v37, v109, v90
        v_dual_fmac_f32 v38, v110, v90 :: v_dual_fmac_f32 v47, v111, v91
        v_dual_fmac_f32 v46, v110, v91 :: v_dual_fmac_f32 v39, v111, v90
        v_dual_fmac_f32 v48, v104, v92 :: v_dual_fmac_f32 v57, v105, v93
        v_dual_fmac_f32 v56, v104, v93 :: v_dual_fmac_f32 v49, v105, v92
        v_dual_fmac_f32 v50, v106, v92 :: v_dual_fmac_f32 v59, v107, v93
        v_dual_fmac_f32 v58, v106, v93 :: v_dual_fmac_f32 v51, v107, v92
        v_dual_fmac_f32 v52, v108, v92 :: v_dual_fmac_f32 v61, v109, v93
        v_dual_fmac_f32 v60, v108, v93 :: v_dual_fmac_f32 v53, v109, v92
        v_dual_fmac_f32 v54, v110, v92 :: v_dual_fmac_f32 v63, v111, v93
        v_dual_fmac_f32 v62, v110, v93 :: v_dual_fmac_f32 v55, v111, v92
        v_dual_fmac_f32 v64, v104, v94 :: v_dual_fmac_f32 v73, v105, v95
        v_dual_fmac_f32 v72, v104, v95 :: v_dual_fmac_f32 v65, v105, v94
        v_dual_fmac_f32 v66, v106, v94 :: v_dual_fmac_f32 v75, v107, v95
        v_dual_fmac_f32 v74, v106, v95 :: v_dual_fmac_f32 v67, v107, v94
        v_dual_fmac_f32 v68, v108, v94 :: v_dual_fmac_f32 v77, v109, v95
        v_dual_fmac_f32 v76, v108, v95 :: v_dual_fmac_f32 v69, v109, v94
        v_dual_fmac_f32 v70, v110, v94 :: v_dual_fmac_f32 v79, v111, v95
        v_dual_fmac_f32 v78, v110, v95 :: v_dual_fmac_f32 v71, v111, v94
        global_load_dword v88, v1, s[36:37] offset:384
        global_load_dword v89, v1, s[38:39] offset:384
        global_load_dword v90, v1, s[40:41] offset:384
        global_load_dword v91, v1, s[42:43] offset:384
        global_load_dword v92, v1, s[44:45] offset:384
        global_load_dword v93, v1, s[46:47] offset:384
        global_load_dword v94, v1, s[48:49] offset:384
        global_load_dword v95, v1, s[50:51] offset:384
        global_load_ushort v104, v2, s[68:69] offset:320
        global_load_ushort v105, v2, s[70:71] offset:320
        global_load_ushort v106, v2, s[72:73] offset:320
        global_load_ushort v107, v2, s[74:75] offset:320
        global_load_ushort v108, v2, s[76:77] offset:320
        global_load_ushort v109, v2, s[78:79] offset:320
        global_load_ushort v110, v2, s[80:81] offset:320
        global_load_ushort v111, v2, s[82:83] offset:320
        s_wait_loadcnt 0x28
        v_lshlrev_b32 v112, 16, v112
        v_lshlrev_b32 v113, 16, v113
        v_lshlrev_b32 v114, 16, v114
        v_lshlrev_b32 v115, 16, v115
        v_lshlrev_b32 v116, 16, v116
        v_lshlrev_b32 v117, 16, v117
        v_lshlrev_b32 v118, 16, v118
        v_lshlrev_b32 v119, 16, v119
        s_wait_loadcnt 0x18
        v_dual_fmac_f32 v16, v112, v80 :: v_dual_fmac_f32 v25, v113, v81
        v_dual_fmac_f32 v24, v112, v81 :: v_dual_fmac_f32 v17, v113, v80
        v_dual_fmac_f32 v18, v114, v80 :: v_dual_fmac_f32 v27, v115, v81
        v_dual_fmac_f32 v26, v114, v81 :: v_dual_fmac_f32 v19, v115, v80
        v_dual_fmac_f32 v20, v116, v80 :: v_dual_fmac_f32 v29, v117, v81
        v_dual_fmac_f32 v28, v116, v81 :: v_dual_fmac_f32 v21, v117, v80
        v_dual_fmac_f32 v22, v118, v80 :: v_dual_fmac_f32 v31, v119, v81
        v_dual_fmac_f32 v30, v118, v81 :: v_dual_fmac_f32 v23, v119, v80
        v_dual_fmac_f32 v32, v112, v82 :: v_dual_fmac_f32 v41, v113, v83
        v_dual_fmac_f32 v40, v112, v83 :: v_dual_fmac_f32 v33, v113, v82
        v_dual_fmac_f32 v34, v114, v82 :: v_dual_fmac_f32 v43, v115, v83
        v_dual_fmac_f32 v42, v114, v83 :: v_dual_fmac_f32 v35, v115, v82
        v_dual_fmac_f32 v36, v116, v82 :: v_dual_fmac_f32 v45, v117, v83
        v_dual_fmac_f32 v44, v116, v83 :: v_dual_fmac_f32 v37, v117, v82
        v_dual_fmac_f32 v38, v118, v82 :: v_dual_fmac_f32 v47, v119, v83
        v_dual_fmac_f32 v46, v118, v83 :: v_dual_fmac_f32 v39, v119, v82
        v_dual_fmac_f32 v48, v112, v84 :: v_dual_fmac_f32 v57, v113, v85
        v_dual_fmac_f32 v56, v112, v85 :: v_dual_fmac_f32 v49, v113, v84
        v_dual_fmac_f32 v50, v114, v84 :: v_dual_fmac_f32 v59, v115, v85
        v_dual_fmac_f32 v58, v114, v85 :: v_dual_fmac_f32 v51, v115, v84
        v_dual_fmac_f32 v52, v116, v84 :: v_dual_fmac_f32 v61, v117, v85
        v_dual_fmac_f32 v60, v116, v85 :: v_dual_fmac_f32 v53, v117, v84
        v_dual_fmac_f32 v54, v118, v84 :: v_dual_fmac_f32 v63, v119, v85
        v_dual_fmac_f32 v62, v118, v85 :: v_dual_fmac_f32 v55, v119, v84
        v_dual_fmac_f32 v64, v112, v86 :: v_dual_fmac_f32 v73, v113, v87
        v_dual_fmac_f32 v72, v112, v87 :: v_dual_fmac_f32 v65, v113, v86
        v_dual_fmac_f32 v66, v114, v86 :: v_dual_fmac_f32 v75, v115, v87
        v_dual_fmac_f32 v74, v114, v87 :: v_dual_fmac_f32 v67, v115, v86
        v_dual_fmac_f32 v68, v116, v86 :: v_dual_fmac_f32 v77, v117, v87
        v_dual_fmac_f32 v76, v116, v87 :: v_dual_fmac_f32 v69, v117, v86
        v_dual_fmac_f32 v70, v118, v86 :: v_dual_fmac_f32 v79, v119, v87
        v_dual_fmac_f32 v78, v118, v87 :: v_dual_fmac_f32 v71, v119, v86
        global_load_dword v80, v1, s[36:37] offset:512
        global_load_dword v81, v1, s[38:39] offset:512
        global_load_dword v82, v1, s[40:41] offset:512
        global_load_dword v83, v1, s[42:43] offset:512
        global_load_dword v84, v1, s[44:45] offset:512
        global_load_dword v85, v1, s[46:47] offset:512
        global_load_dword v86, v1, s[48:49] offset:512
        global_load_dword v87, v1, s[50:51] offset:512
        global_load_ushort v112, v2, s[68:69] offset:384
        global_load_ushort v113, v2, s[70:71] offset:384
        global_load_ushort v114, v2, s[72:73] offset:384
        global_load_ushort v115, v2, s[74:75] offset:384
        global_load_ushort v116, v2, s[76:77] offset:384
        global_load_ushort v117, v2, s[78:79] offset:384
        global_load_ushort v118, v2, s[80:81] offset:384
        global_load_ushort v119, v2, s[82:83] offset:384
        v_lshlrev_b32 v120, 16, v120
        v_lshlrev_b32 v121, 16, v121
        v_lshlrev_b32 v122, 16, v122
        v_lshlrev_b32 v123, 16, v123
        v_lshlrev_b32 v124, 16, v124
        v_lshlrev_b32 v125, 16, v125
        v_lshlrev_b32 v126, 16, v126
        v_lshlrev_b32 v127, 16, v127
        s_wait_loadcnt 0x18
        v_dual_fmac_f32 v16, v120, v88 :: v_dual_fmac_f32 v25, v121, v89
        v_dual_fmac_f32 v24, v120, v89 :: v_dual_fmac_f32 v17, v121, v88
        v_dual_fmac_f32 v18, v122, v88 :: v_dual_fmac_f32 v27, v123, v89
        v_dual_fmac_f32 v26, v122, v89 :: v_dual_fmac_f32 v19, v123, v88
        v_dual_fmac_f32 v20, v124, v88 :: v_dual_fmac_f32 v29, v125, v89
        v_dual_fmac_f32 v28, v124, v89 :: v_dual_fmac_f32 v21, v125, v88
        v_dual_fmac_f32 v22, v126, v88 :: v_dual_fmac_f32 v31, v127, v89
        v_dual_fmac_f32 v30, v126, v89 :: v_dual_fmac_f32 v23, v127, v88
        v_dual_fmac_f32 v32, v120, v90 :: v_dual_fmac_f32 v41, v121, v91
        v_dual_fmac_f32 v40, v120, v91 :: v_dual_fmac_f32 v33, v121, v90
        v_dual_fmac_f32 v34, v122, v90 :: v_dual_fmac_f32 v43, v123, v91
        v_dual_fmac_f32 v42, v122, v91 :: v_dual_fmac_f32 v35, v123, v90
        v_dual_fmac_f32 v36, v124, v90 :: v_dual_fmac_f32 v45, v125, v91
        v_dual_fmac_f32 v44, v124, v91 :: v_dual_fmac_f32 v37, v125, v90
        v_dual_fmac_f32 v38, v126, v90 :: v_dual_fmac_f32 v47, v127, v91
        v_dual_fmac_f32 v46, v126, v91 :: v_dual_fmac_f32 v39, v127, v90
        v_dual_fmac_f32 v48, v120, v92 :: v_dual_fmac_f32 v57, v121, v93
        v_dual_fmac_f32 v56, v120, v93 :: v_dual_fmac_f32 v49, v121, v92
        v_dual_fmac_f32 v50, v122, v92 :: v_dual_fmac_f32 v59, v123, v93
        v_dual_fmac_f32 v58, v122, v93 :: v_dual_fmac_f32 v51, v123, v92
        v_dual_fmac_f32 v52, v124, v92 :: v_dual_fmac_f32 v61, v125, v93
        v_dual_fmac_f32 v60, v124, v93 :: v_dual_fmac_f32 v53, v125, v92
        v_dual_fmac_f32 v54, v126, v92 :: v_dual_fmac_f32 v63, v127, v93
        v_dual_fmac_f32 v62, v126, v93 :: v_dual_fmac_f32 v55, v127, v92
        v_dual_fmac_f32 v64, v120, v94 :: v_dual_fmac_f32 v73, v121, v95
        v_dual_fmac_f32 v72, v120, v95 :: v_dual_fmac_f32 v65, v121, v94
        v_dual_fmac_f32 v66, v122, v94 :: v_dual_fmac_f32 v75, v123, v95
        v_dual_fmac_f32 v74, v122, v95 :: v_dual_fmac_f32 v67, v123, v94
        v_dual_fmac_f32 v68, v124, v94 :: v_dual_fmac_f32 v77, v125, v95
        v_dual_fmac_f32 v76, v124, v95 :: v_dual_fmac_f32 v69, v125, v94
        v_dual_fmac_f32 v70, v126, v94 :: v_dual_fmac_f32 v79, v127, v95
        v_dual_fmac_f32 v78, v126, v95 :: v_dual_fmac_f32 v71, v127, v94
        global_load_dword v88, v1, s[36:37] offset:640
        global_load_dword v89, v1, s[38:39] offset:640
        global_load_dword v90, v1, s[40:41] offset:640
        global_load_dword v91, v1, s[42:43] offset:640
        global_load_dword v92, v1, s[44:45] offset:640
        global_load_dword v93, v1, s[46:47] offset:640
        global_load_dword v94, v1, s[48:49] offset:640
        global_load_dword v95, v1, s[50:51] offset:640
        global_load_ushort v120, v2, s[68:69] offset:448
        global_load_ushort v121, v2, s[70:71] offset:448
        global_load_ushort v122, v2, s[72:73] offset:448
        global_load_ushort v123, v2, s[74:75] offset:448
        global_load_ushort v124, v2, s[76:77] offset:448
        global_load_ushort v125, v2, s[78:79] offset:448
        global_load_ushort v126, v2, s[80:81] offset:448
        global_load_ushort v127, v2, s[82:83] offset:448
        v_lshlrev_b32 v96, 16, v96
        v_lshlrev_b32 v97, 16, v97
        v_lshlrev_b32 v98, 16, v98
        v_lshlrev_b32 v99, 16, v99
        v_lshlrev_b32 v100, 16, v100
        v_lshlrev_b32 v101, 16, v101
        v_lshlrev_b32 v102, 16, v102
        v_lshlrev_b32 v103, 16, v103
        s_wait_loadcnt 0x18
        v_dual_fmac_f32 v16, v96, v80 :: v_dual_fmac_f32 v25, v97, v81
        v_dual_fmac_f32 v24, v96, v81 :: v_dual_fmac_f32 v17, v97, v80
        v_dual_fmac_f32 v18, v98, v80 :: v_dual_fmac_f32 v27, v99, v81
        v_dual_fmac_f32 v26, v98, v81 :: v_dual_fmac_f32 v19, v99, v80
        v_dual_fmac_f32 v20, v100, v80 :: v_dual_fmac_f32 v29, v101, v81
        v_dual_fmac_f32 v28, v100, v81 :: v_dual_fmac_f32 v21, v101, v80
        v_dual_fmac_f32 v22, v102, v80 :: v_dual_fmac_f32 v31, v103, v81
        v_dual_fmac_f32 v30, v102, v81 :: v_dual_fmac_f32 v23, v103, v80
        v_dual_fmac_f32 v32, v96, v82 :: v_dual_fmac_f32 v41, v97, v83
        v_dual_fmac_f32 v40, v96, v83 :: v_dual_fmac_f32 v33, v97, v82
        v_dual_fmac_f32 v34, v98, v82 :: v_dual_fmac_f32 v43, v99, v83
        v_dual_fmac_f32 v42, v98, v83 :: v_dual_fmac_f32 v35, v99, v82
        v_dual_fmac_f32 v36, v100, v82 :: v_dual_fmac_f32 v45, v101, v83
        v_dual_fmac_f32 v44, v100, v83 :: v_dual_fmac_f32 v37, v101, v82
        v_dual_fmac_f32 v38, v102, v82 :: v_dual_fmac_f32 v47, v103, v83
        v_dual_fmac_f32 v46, v102, v83 :: v_dual_fmac_f32 v39, v103, v82
        v_dual_fmac_f32 v48, v96, v84 :: v_dual_fmac_f32 v57, v97, v85
        v_dual_fmac_f32 v56, v96, v85 :: v_dual_fmac_f32 v49, v97, v84
        v_dual_fmac_f32 v50, v98, v84 :: v_dual_fmac_f32 v59, v99, v85
        v_dual_fmac_f32 v58, v98, v85 :: v_dual_fmac_f32 v51, v99, v84
        v_dual_fmac_f32 v52, v100, v84 :: v_dual_fmac_f32 v61, v101, v85
        v_dual_fmac_f32 v60, v100, v85 :: v_dual_fmac_f32 v53, v101, v84
        v_dual_fmac_f32 v54, v102, v84 :: v_dual_fmac_f32 v63, v103, v85
        v_dual_fmac_f32 v62, v102, v85 :: v_dual_fmac_f32 v55, v103, v84
        v_dual_fmac_f32 v64, v96, v86 :: v_dual_fmac_f32 v73, v97, v87
        v_dual_fmac_f32 v72, v96, v87 :: v_dual_fmac_f32 v65, v97, v86
        v_dual_fmac_f32 v66, v98, v86 :: v_dual_fmac_f32 v75, v99, v87
        v_dual_fmac_f32 v74, v98, v87 :: v_dual_fmac_f32 v67, v99, v86
        v_dual_fmac_f32 v68, v100, v86 :: v_dual_fmac_f32 v77, v101, v87
        v_dual_fmac_f32 v76, v100, v87 :: v_dual_fmac_f32 v69, v101, v86
        v_dual_fmac_f32 v70, v102, v86 :: v_dual_fmac_f32 v79, v103, v87
        v_dual_fmac_f32 v78, v102, v87 :: v_dual_fmac_f32 v71, v103, v86
        global_load_dword v80, v1, s[36:37] offset:768
        global_load_dword v81, v1, s[38:39] offset:768
        global_load_dword v82, v1, s[40:41] offset:768
        global_load_dword v83, v1, s[42:43] offset:768
        global_load_dword v84, v1, s[44:45] offset:768
        global_load_dword v85, v1, s[46:47] offset:768
        global_load_dword v86, v1, s[48:49] offset:768
        global_load_dword v87, v1, s[50:51] offset:768
        v_lshlrev_b32 v104, 16, v104
        v_lshlrev_b32 v105, 16, v105
        v_lshlrev_b32 v106, 16, v106
        v_lshlrev_b32 v107, 16, v107
        v_lshlrev_b32 v108, 16, v108
        v_lshlrev_b32 v109, 16, v109
        v_lshlrev_b32 v110, 16, v110
        v_lshlrev_b32 v111, 16, v111
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v104, v88 :: v_dual_fmac_f32 v25, v105, v89
        v_dual_fmac_f32 v24, v104, v89 :: v_dual_fmac_f32 v17, v105, v88
        v_dual_fmac_f32 v18, v106, v88 :: v_dual_fmac_f32 v27, v107, v89
        v_dual_fmac_f32 v26, v106, v89 :: v_dual_fmac_f32 v19, v107, v88
        v_dual_fmac_f32 v20, v108, v88 :: v_dual_fmac_f32 v29, v109, v89
        v_dual_fmac_f32 v28, v108, v89 :: v_dual_fmac_f32 v21, v109, v88
        v_dual_fmac_f32 v22, v110, v88 :: v_dual_fmac_f32 v31, v111, v89
        v_dual_fmac_f32 v30, v110, v89 :: v_dual_fmac_f32 v23, v111, v88
        v_dual_fmac_f32 v32, v104, v90 :: v_dual_fmac_f32 v41, v105, v91
        v_dual_fmac_f32 v40, v104, v91 :: v_dual_fmac_f32 v33, v105, v90
        v_dual_fmac_f32 v34, v106, v90 :: v_dual_fmac_f32 v43, v107, v91
        v_dual_fmac_f32 v42, v106, v91 :: v_dual_fmac_f32 v35, v107, v90
        v_dual_fmac_f32 v36, v108, v90 :: v_dual_fmac_f32 v45, v109, v91
        v_dual_fmac_f32 v44, v108, v91 :: v_dual_fmac_f32 v37, v109, v90
        v_dual_fmac_f32 v38, v110, v90 :: v_dual_fmac_f32 v47, v111, v91
        v_dual_fmac_f32 v46, v110, v91 :: v_dual_fmac_f32 v39, v111, v90
        v_dual_fmac_f32 v48, v104, v92 :: v_dual_fmac_f32 v57, v105, v93
        v_dual_fmac_f32 v56, v104, v93 :: v_dual_fmac_f32 v49, v105, v92
        v_dual_fmac_f32 v50, v106, v92 :: v_dual_fmac_f32 v59, v107, v93
        v_dual_fmac_f32 v58, v106, v93 :: v_dual_fmac_f32 v51, v107, v92
        v_dual_fmac_f32 v52, v108, v92 :: v_dual_fmac_f32 v61, v109, v93
        v_dual_fmac_f32 v60, v108, v93 :: v_dual_fmac_f32 v53, v109, v92
        v_dual_fmac_f32 v54, v110, v92 :: v_dual_fmac_f32 v63, v111, v93
        v_dual_fmac_f32 v62, v110, v93 :: v_dual_fmac_f32 v55, v111, v92
        v_dual_fmac_f32 v64, v104, v94 :: v_dual_fmac_f32 v73, v105, v95
        v_dual_fmac_f32 v72, v104, v95 :: v_dual_fmac_f32 v65, v105, v94
        v_dual_fmac_f32 v66, v106, v94 :: v_dual_fmac_f32 v75, v107, v95
        v_dual_fmac_f32 v74, v106, v95 :: v_dual_fmac_f32 v67, v107, v94
        v_dual_fmac_f32 v68, v108, v94 :: v_dual_fmac_f32 v77, v109, v95
        v_dual_fmac_f32 v76, v108, v95 :: v_dual_fmac_f32 v69, v109, v94
        v_dual_fmac_f32 v70, v110, v94 :: v_dual_fmac_f32 v79, v111, v95
        v_dual_fmac_f32 v78, v110, v95 :: v_dual_fmac_f32 v71, v111, v94
        global_load_dword v88, v1, s[36:37] offset:896
        global_load_dword v89, v1, s[38:39] offset:896
        global_load_dword v90, v1, s[40:41] offset:896
        global_load_dword v91, v1, s[42:43] offset:896
        global_load_dword v92, v1, s[44:45] offset:896
        global_load_dword v93, v1, s[46:47] offset:896
        global_load_dword v94, v1, s[48:49] offset:896
        global_load_dword v95, v1, s[50:51] offset:896
        v_lshlrev_b32 v112, 16, v112
        v_lshlrev_b32 v113, 16, v113
        v_lshlrev_b32 v114, 16, v114
        v_lshlrev_b32 v115, 16, v115
        v_lshlrev_b32 v116, 16, v116
        v_lshlrev_b32 v117, 16, v117
        v_lshlrev_b32 v118, 16, v118
        v_lshlrev_b32 v119, 16, v119
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v112, v80 :: v_dual_fmac_f32 v25, v113, v81
        v_dual_fmac_f32 v24, v112, v81 :: v_dual_fmac_f32 v17, v113, v80
        v_dual_fmac_f32 v18, v114, v80 :: v_dual_fmac_f32 v27, v115, v81
        v_dual_fmac_f32 v26, v114, v81 :: v_dual_fmac_f32 v19, v115, v80
        v_dual_fmac_f32 v20, v116, v80 :: v_dual_fmac_f32 v29, v117, v81
        v_dual_fmac_f32 v28, v116, v81 :: v_dual_fmac_f32 v21, v117, v80
        v_dual_fmac_f32 v22, v118, v80 :: v_dual_fmac_f32 v31, v119, v81
        v_dual_fmac_f32 v30, v118, v81 :: v_dual_fmac_f32 v23, v119, v80
        v_dual_fmac_f32 v32, v112, v82 :: v_dual_fmac_f32 v41, v113, v83
        v_dual_fmac_f32 v40, v112, v83 :: v_dual_fmac_f32 v33, v113, v82
        v_dual_fmac_f32 v34, v114, v82 :: v_dual_fmac_f32 v43, v115, v83
        v_dual_fmac_f32 v42, v114, v83 :: v_dual_fmac_f32 v35, v115, v82
        v_dual_fmac_f32 v36, v116, v82 :: v_dual_fmac_f32 v45, v117, v83
        v_dual_fmac_f32 v44, v116, v83 :: v_dual_fmac_f32 v37, v117, v82
        v_dual_fmac_f32 v38, v118, v82 :: v_dual_fmac_f32 v47, v119, v83
        v_dual_fmac_f32 v46, v118, v83 :: v_dual_fmac_f32 v39, v119, v82
        v_dual_fmac_f32 v48, v112, v84 :: v_dual_fmac_f32 v57, v113, v85
        v_dual_fmac_f32 v56, v112, v85 :: v_dual_fmac_f32 v49, v113, v84
        v_dual_fmac_f32 v50, v114, v84 :: v_dual_fmac_f32 v59, v115, v85
        v_dual_fmac_f32 v58, v114, v85 :: v_dual_fmac_f32 v51, v115, v84
        v_dual_fmac_f32 v52, v116, v84 :: v_dual_fmac_f32 v61, v117, v85
        v_dual_fmac_f32 v60, v116, v85 :: v_dual_fmac_f32 v53, v117, v84
        v_dual_fmac_f32 v54, v118, v84 :: v_dual_fmac_f32 v63, v119, v85
        v_dual_fmac_f32 v62, v118, v85 :: v_dual_fmac_f32 v55, v119, v84
        v_dual_fmac_f32 v64, v112, v86 :: v_dual_fmac_f32 v73, v113, v87
        v_dual_fmac_f32 v72, v112, v87 :: v_dual_fmac_f32 v65, v113, v86
        v_dual_fmac_f32 v66, v114, v86 :: v_dual_fmac_f32 v75, v115, v87
        v_dual_fmac_f32 v74, v114, v87 :: v_dual_fmac_f32 v67, v115, v86
        v_dual_fmac_f32 v68, v116, v86 :: v_dual_fmac_f32 v77, v117, v87
        v_dual_fmac_f32 v76, v116, v87 :: v_dual_fmac_f32 v69, v117, v86
        v_dual_fmac_f32 v70, v118, v86 :: v_dual_fmac_f32 v79, v119, v87
        v_dual_fmac_f32 v78, v118, v87 :: v_dual_fmac_f32 v71, v119, v86
        v_lshlrev_b32 v120, 16, v120
        v_lshlrev_b32 v121, 16, v121
        v_lshlrev_b32 v122, 16, v122
        v_lshlrev_b32 v123, 16, v123
        v_lshlrev_b32 v124, 16, v124
        v_lshlrev_b32 v125, 16, v125
        v_lshlrev_b32 v126, 16, v126
        v_lshlrev_b32 v127, 16, v127
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v120, v88 :: v_dual_fmac_f32 v25, v121, v89
        v_dual_fmac_f32 v24, v120, v89 :: v_dual_fmac_f32 v17, v121, v88
        v_dual_fmac_f32 v18, v122, v88 :: v_dual_fmac_f32 v27, v123, v89
        v_dual_fmac_f32 v26, v122, v89 :: v_dual_fmac_f32 v19, v123, v88
        v_dual_fmac_f32 v20, v124, v88 :: v_dual_fmac_f32 v29, v125, v89
        v_dual_fmac_f32 v28, v124, v89 :: v_dual_fmac_f32 v21, v125, v88
        v_dual_fmac_f32 v22, v126, v88 :: v_dual_fmac_f32 v31, v127, v89
        v_dual_fmac_f32 v30, v126, v89 :: v_dual_fmac_f32 v23, v127, v88
        v_dual_fmac_f32 v32, v120, v90 :: v_dual_fmac_f32 v41, v121, v91
        v_dual_fmac_f32 v40, v120, v91 :: v_dual_fmac_f32 v33, v121, v90
        v_dual_fmac_f32 v34, v122, v90 :: v_dual_fmac_f32 v43, v123, v91
        v_dual_fmac_f32 v42, v122, v91 :: v_dual_fmac_f32 v35, v123, v90
        v_dual_fmac_f32 v36, v124, v90 :: v_dual_fmac_f32 v45, v125, v91
        v_dual_fmac_f32 v44, v124, v91 :: v_dual_fmac_f32 v37, v125, v90
        v_dual_fmac_f32 v38, v126, v90 :: v_dual_fmac_f32 v47, v127, v91
        v_dual_fmac_f32 v46, v126, v91 :: v_dual_fmac_f32 v39, v127, v90
        v_dual_fmac_f32 v48, v120, v92 :: v_dual_fmac_f32 v57, v121, v93
        v_dual_fmac_f32 v56, v120, v93 :: v_dual_fmac_f32 v49, v121, v92
        v_dual_fmac_f32 v50, v122, v92 :: v_dual_fmac_f32 v59, v123, v93
        v_dual_fmac_f32 v58, v122, v93 :: v_dual_fmac_f32 v51, v123, v92
        v_dual_fmac_f32 v52, v124, v92 :: v_dual_fmac_f32 v61, v125, v93
        v_dual_fmac_f32 v60, v124, v93 :: v_dual_fmac_f32 v53, v125, v92
        v_dual_fmac_f32 v54, v126, v92 :: v_dual_fmac_f32 v63, v127, v93
        v_dual_fmac_f32 v62, v126, v93 :: v_dual_fmac_f32 v55, v127, v92
        v_dual_fmac_f32 v64, v120, v94 :: v_dual_fmac_f32 v73, v121, v95
        v_dual_fmac_f32 v72, v120, v95 :: v_dual_fmac_f32 v65, v121, v94
        v_dual_fmac_f32 v66, v122, v94 :: v_dual_fmac_f32 v75, v123, v95
        v_dual_fmac_f32 v74, v122, v95 :: v_dual_fmac_f32 v67, v123, v94
        v_dual_fmac_f32 v68, v124, v94 :: v_dual_fmac_f32 v77, v125, v95
        v_dual_fmac_f32 v76, v124, v95 :: v_dual_fmac_f32 v69, v125, v94
        v_dual_fmac_f32 v70, v126, v94 :: v_dual_fmac_f32 v79, v127, v95
        v_dual_fmac_f32 v78, v126, v95 :: v_dual_fmac_f32 v71, v127, v94
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 512, v2
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn30x8
        s_branch .Lreduce8
.Lreduce8:
        v_cndmask_b32 v12, v48, v16, s86
        v_cndmask_b32 v16, v16, v48, s86
        v_cndmask_b32 v13, v49, v17, s86
        v_cndmask_b32 v17, v17, v49, s86
        v_cndmask_b32 v14, v50, v18, s86
        v_cndmask_b32 v18, v18, v50, s86
        v_cndmask_b32 v15, v51, v19, s86
        v_cndmask_b32 v19, v19, v51, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v16, v16, v12 :: v_dual_add_f32 v17, v17, v13
        v_dual_add_f32 v18, v18, v14 :: v_dual_add_f32 v19, v19, v15
        v_cndmask_b32 v12, v52, v20, s86
        v_cndmask_b32 v20, v20, v52, s86
        v_cndmask_b32 v13, v53, v21, s86
        v_cndmask_b32 v21, v21, v53, s86
        v_cndmask_b32 v14, v54, v22, s86
        v_cndmask_b32 v22, v22, v54, s86
        v_cndmask_b32 v15, v55, v23, s86
        v_cndmask_b32 v23, v23, v55, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v20, v20, v12 :: v_dual_add_f32 v21, v21, v13
        v_dual_add_f32 v22, v22, v14 :: v_dual_add_f32 v23, v23, v15
        v_cndmask_b32 v12, v56, v24, s86
        v_cndmask_b32 v24, v24, v56, s86
        v_cndmask_b32 v13, v57, v25, s86
        v_cndmask_b32 v25, v25, v57, s86
        v_cndmask_b32 v14, v58, v26, s86
        v_cndmask_b32 v26, v26, v58, s86
        v_cndmask_b32 v15, v59, v27, s86
        v_cndmask_b32 v27, v27, v59, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v24, v24, v12 :: v_dual_add_f32 v25, v25, v13
        v_dual_add_f32 v26, v26, v14 :: v_dual_add_f32 v27, v27, v15
        v_cndmask_b32 v12, v60, v28, s86
        v_cndmask_b32 v28, v28, v60, s86
        v_cndmask_b32 v13, v61, v29, s86
        v_cndmask_b32 v29, v29, v61, s86
        v_cndmask_b32 v14, v62, v30, s86
        v_cndmask_b32 v30, v30, v62, s86
        v_cndmask_b32 v15, v63, v31, s86
        v_cndmask_b32 v31, v31, v63, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v28, v28, v12 :: v_dual_add_f32 v29, v29, v13
        v_dual_add_f32 v30, v30, v14 :: v_dual_add_f32 v31, v31, v15
        v_cndmask_b32 v12, v64, v32, s86
        v_cndmask_b32 v32, v32, v64, s86
        v_cndmask_b32 v13, v65, v33, s86
        v_cndmask_b32 v33, v33, v65, s86
        v_cndmask_b32 v14, v66, v34, s86
        v_cndmask_b32 v34, v34, v66, s86
        v_cndmask_b32 v15, v67, v35, s86
        v_cndmask_b32 v35, v35, v67, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v32, v32, v12 :: v_dual_add_f32 v33, v33, v13
        v_dual_add_f32 v34, v34, v14 :: v_dual_add_f32 v35, v35, v15
        v_cndmask_b32 v12, v68, v36, s86
        v_cndmask_b32 v36, v36, v68, s86
        v_cndmask_b32 v13, v69, v37, s86
        v_cndmask_b32 v37, v37, v69, s86
        v_cndmask_b32 v14, v70, v38, s86
        v_cndmask_b32 v38, v38, v70, s86
        v_cndmask_b32 v15, v71, v39, s86
        v_cndmask_b32 v39, v39, v71, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v36, v36, v12 :: v_dual_add_f32 v37, v37, v13
        v_dual_add_f32 v38, v38, v14 :: v_dual_add_f32 v39, v39, v15
        v_cndmask_b32 v12, v72, v40, s86
        v_cndmask_b32 v40, v40, v72, s86
        v_cndmask_b32 v13, v73, v41, s86
        v_cndmask_b32 v41, v41, v73, s86
        v_cndmask_b32 v14, v74, v42, s86
        v_cndmask_b32 v42, v42, v74, s86
        v_cndmask_b32 v15, v75, v43, s86
        v_cndmask_b32 v43, v43, v75, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v40, v40, v12 :: v_dual_add_f32 v41, v41, v13
        v_dual_add_f32 v42, v42, v14 :: v_dual_add_f32 v43, v43, v15
        v_cndmask_b32 v12, v76, v44, s86
        v_cndmask_b32 v44, v44, v76, s86
        v_cndmask_b32 v13, v77, v45, s86
        v_cndmask_b32 v45, v45, v77, s86
        v_cndmask_b32 v14, v78, v46, s86
        v_cndmask_b32 v46, v46, v78, s86
        v_cndmask_b32 v15, v79, v47, s86
        v_cndmask_b32 v47, v47, v79, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v44, v44, v12 :: v_dual_add_f32 v45, v45, v13
        v_dual_add_f32 v46, v46, v14 :: v_dual_add_f32 v47, v47, v15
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
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v36, v36, v36 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v37, v37, v37 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v38, v38, v38 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v39, v39, v39 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v40, v40, v40 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v41, v41, v41 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v42, v42, v42 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v43, v43, v43 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v44, v44, v44 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v45, v45, v45 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v46, v46, v46 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v47, v47, v47 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v32, s87
        v_cndmask_b32 v17, v17, v33, s87
        v_cndmask_b32 v18, v18, v34, s87
        v_cndmask_b32 v19, v19, v35, s87
        v_cndmask_b32 v20, v20, v36, s87
        v_cndmask_b32 v21, v21, v37, s87
        v_cndmask_b32 v22, v22, v38, s87
        v_cndmask_b32 v23, v23, v39, s87
        v_cndmask_b32 v24, v24, v40, s87
        v_cndmask_b32 v25, v25, v41, s87
        v_cndmask_b32 v26, v26, v42, s87
        v_cndmask_b32 v27, v27, v43, s87
        v_cndmask_b32 v28, v28, v44, s87
        v_cndmask_b32 v29, v29, v45, s87
        v_cndmask_b32 v30, v30, v46, s87
        v_cndmask_b32 v31, v31, v47, s87
        v_add_f32_dpp v16, v16, v16 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v24, v24, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v25, v25, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v26, v26, v26 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v27, v27, v27 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v28, v28, v28 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v29, v29, v29 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v30, v30, v30 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v31, v31, v31 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v24, s88
        v_cndmask_b32 v17, v17, v25, s88
        v_cndmask_b32 v18, v18, v26, s88
        v_cndmask_b32 v19, v19, v27, s88
        v_cndmask_b32 v20, v20, v28, s88
        v_cndmask_b32 v21, v21, v29, s88
        v_cndmask_b32 v22, v22, v30, s88
        v_cndmask_b32 v23, v23, v31, s88
        v_add_f32_dpp v16, v16, v16 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v20, s89
        v_cndmask_b32 v17, v17, v21, s89
        v_cndmask_b32 v18, v18, v22, s89
        v_cndmask_b32 v19, v19, v23, s89
        v_add_f32_dpp v16, v16, v16 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v18, s90
        v_cndmask_b32 v17, v17, v19, s90
        s_cmp_eq_u32 s101, 0
        s_cbranch_scc1 .Lstore8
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
        v_mov_b32 v4, 0
        v_maximum_f32 v17, v17, v4
        v_mul_f32 v5, 0x3d800000, v17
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
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v11, v7, vcc_lo
        v_mul_f32 v17, 0x41800000, v17
        v_mul_f32 v17, v17, v17
.Lstore8:
        v_and_b32 v4, 3, v0
        v_lshlrev_b32 v4, 1, v4
        v_lshrrev_b32 v5, 2, v0
        v_mul_u32_u24 v6, s18, v5
        v_lshl_add_u32 v6, v4, 2, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_and_saveexec_b32 s98, vcc_lo
        v_cmp_gt_u32 vcc_lo, s97, v4
        s_and_saveexec_b32 s98, vcc_lo
        global_store_dwordx2 v6, v[16:17], s[8:9]
        s_wait_storecnt 0x0
        s_branch .Ldone
.Lwide:
        s_and_b32 s98, s24, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s36, s6, s98
        s_addc_u32 s37, s7, 0
        s_lshr_b32 s98, s24, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s38, s6, s98
        s_addc_u32 s39, s7, 0
        s_and_b32 s98, s25, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s40, s6, s98
        s_addc_u32 s41, s7, 0
        s_lshr_b32 s98, s25, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s42, s6, s98
        s_addc_u32 s43, s7, 0
        s_and_b32 s98, s26, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s44, s6, s98
        s_addc_u32 s45, s7, 0
        s_lshr_b32 s98, s26, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s46, s6, s98
        s_addc_u32 s47, s7, 0
        s_and_b32 s98, s27, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s48, s6, s98
        s_addc_u32 s49, s7, 0
        s_lshr_b32 s98, s27, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s50, s6, s98
        s_addc_u32 s51, s7, 0
        s_and_b32 s98, s28, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s52, s6, s98
        s_addc_u32 s53, s7, 0
        s_lshr_b32 s98, s28, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s54, s6, s98
        s_addc_u32 s55, s7, 0
        s_and_b32 s98, s29, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s56, s6, s98
        s_addc_u32 s57, s7, 0
        s_lshr_b32 s98, s29, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s58, s6, s98
        s_addc_u32 s59, s7, 0
        s_and_b32 s98, s30, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s60, s6, s98
        s_addc_u32 s61, s7, 0
        s_lshr_b32 s98, s30, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s62, s6, s98
        s_addc_u32 s63, s7, 0
        s_and_b32 s98, s31, 0xffff
        s_lshl_b32 s98, s98, 10
        s_add_u32 s64, s6, s98
        s_addc_u32 s65, s7, 0
        s_lshr_b32 s98, s31, 16
        s_lshl_b32 s98, s98, 10
        s_add_u32 s66, s6, s98
        s_addc_u32 s67, s7, 0
        v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0
        v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v19, 0
        v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v21, 0
        v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v23, 0
        v_dual_mov_b32 v24, 0 :: v_dual_mov_b32 v25, 0
        v_dual_mov_b32 v26, 0 :: v_dual_mov_b32 v27, 0
        v_dual_mov_b32 v28, 0 :: v_dual_mov_b32 v29, 0
        v_dual_mov_b32 v30, 0 :: v_dual_mov_b32 v31, 0
        v_dual_mov_b32 v32, 0 :: v_dual_mov_b32 v33, 0
        v_dual_mov_b32 v34, 0 :: v_dual_mov_b32 v35, 0
        v_dual_mov_b32 v36, 0 :: v_dual_mov_b32 v37, 0
        v_dual_mov_b32 v38, 0 :: v_dual_mov_b32 v39, 0
        v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
        v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
        v_dual_mov_b32 v44, 0 :: v_dual_mov_b32 v45, 0
        v_dual_mov_b32 v46, 0 :: v_dual_mov_b32 v47, 0
        v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
        v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v51, 0
        v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v53, 0
        v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v55, 0
        v_dual_mov_b32 v56, 0 :: v_dual_mov_b32 v57, 0
        v_dual_mov_b32 v58, 0 :: v_dual_mov_b32 v59, 0
        v_dual_mov_b32 v60, 0 :: v_dual_mov_b32 v61, 0
        v_dual_mov_b32 v62, 0 :: v_dual_mov_b32 v63, 0
        v_dual_mov_b32 v64, 0 :: v_dual_mov_b32 v65, 0
        v_dual_mov_b32 v66, 0 :: v_dual_mov_b32 v67, 0
        v_dual_mov_b32 v68, 0 :: v_dual_mov_b32 v69, 0
        v_dual_mov_b32 v70, 0 :: v_dual_mov_b32 v71, 0
        v_dual_mov_b32 v72, 0 :: v_dual_mov_b32 v73, 0
        v_dual_mov_b32 v74, 0 :: v_dual_mov_b32 v75, 0
        v_dual_mov_b32 v76, 0 :: v_dual_mov_b32 v77, 0
        v_dual_mov_b32 v78, 0 :: v_dual_mov_b32 v79, 0
        v_dual_mov_b32 v80, 0 :: v_dual_mov_b32 v81, 0
        v_dual_mov_b32 v82, 0 :: v_dual_mov_b32 v83, 0
        v_dual_mov_b32 v84, 0 :: v_dual_mov_b32 v85, 0
        v_dual_mov_b32 v86, 0 :: v_dual_mov_b32 v87, 0
        v_dual_mov_b32 v88, 0 :: v_dual_mov_b32 v89, 0
        v_dual_mov_b32 v90, 0 :: v_dual_mov_b32 v91, 0
        v_dual_mov_b32 v92, 0 :: v_dual_mov_b32 v93, 0
        v_dual_mov_b32 v94, 0 :: v_dual_mov_b32 v95, 0
        v_dual_mov_b32 v96, 0 :: v_dual_mov_b32 v97, 0
        v_dual_mov_b32 v98, 0 :: v_dual_mov_b32 v99, 0
        v_dual_mov_b32 v100, 0 :: v_dual_mov_b32 v101, 0
        v_dual_mov_b32 v102, 0 :: v_dual_mov_b32 v103, 0
        v_dual_mov_b32 v104, 0 :: v_dual_mov_b32 v105, 0
        v_dual_mov_b32 v106, 0 :: v_dual_mov_b32 v107, 0
        v_dual_mov_b32 v108, 0 :: v_dual_mov_b32 v109, 0
        v_dual_mov_b32 v110, 0 :: v_dual_mov_b32 v111, 0
        v_dual_mov_b32 v112, 0 :: v_dual_mov_b32 v113, 0
        v_dual_mov_b32 v114, 0 :: v_dual_mov_b32 v115, 0
        v_dual_mov_b32 v116, 0 :: v_dual_mov_b32 v117, 0
        v_dual_mov_b32 v118, 0 :: v_dual_mov_b32 v119, 0
        v_dual_mov_b32 v120, 0 :: v_dual_mov_b32 v121, 0
        v_dual_mov_b32 v122, 0 :: v_dual_mov_b32 v123, 0
        v_dual_mov_b32 v124, 0 :: v_dual_mov_b32 v125, 0
        v_dual_mov_b32 v126, 0 :: v_dual_mov_b32 v127, 0
        v_dual_mov_b32 v128, 0 :: v_dual_mov_b32 v129, 0
        v_dual_mov_b32 v130, 0 :: v_dual_mov_b32 v131, 0
        v_dual_mov_b32 v132, 0 :: v_dual_mov_b32 v133, 0
        v_dual_mov_b32 v134, 0 :: v_dual_mov_b32 v135, 0
        v_dual_mov_b32 v136, 0 :: v_dual_mov_b32 v137, 0
        v_dual_mov_b32 v138, 0 :: v_dual_mov_b32 v139, 0
        v_dual_mov_b32 v140, 0 :: v_dual_mov_b32 v141, 0
        v_dual_mov_b32 v142, 0 :: v_dual_mov_b32 v143, 0
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Ltype0x16
        s_cmp_eq_u32 s11, 30
        s_cbranch_scc1 .Ltype30x16
        s_branch .Ldone
.Ltype0x16:
        s_mul_i32 s96, s10, 1024
        s_mul_i32 s98, s96, s99
        s_add_u32 s68, s4, s98
        s_addc_u32 s69, s5, 0
        s_add_u32 s70, s68, s96
        s_addc_u32 s71, s69, 0
        s_add_u32 s72, s70, s96
        s_addc_u32 s73, s71, 0
        s_add_u32 s74, s72, s96
        s_addc_u32 s75, s73, 0
        s_lshl_b32 s98, s96, 2
        s_cmp_gt_u32 s97, 4
        s_cselect_b32 s98, s98, 0
        s_add_u32 s76, s68, s98
        s_addc_u32 s77, s69, 0
        s_add_u32 s78, s76, s96
        s_addc_u32 s79, s77, 0
        s_add_u32 s80, s78, s96
        s_addc_u32 s81, s79, 0
        s_add_u32 s82, s80, s96
        s_addc_u32 s83, s81, 0
        v_lshlrev_b32 v2, 2, v0
.Lturn0x16:
        global_load_dword v176, v2, s[68:69]
        global_load_dword v177, v2, s[70:71]
        global_load_dword v178, v2, s[72:73]
        global_load_dword v179, v2, s[74:75]
        global_load_dword v180, v2, s[76:77]
        global_load_dword v181, v2, s[78:79]
        global_load_dword v182, v2, s[80:81]
        global_load_dword v183, v2, s[82:83]
        global_load_dword v144, v1, s[36:37]
        global_load_dword v145, v1, s[38:39]
        global_load_dword v146, v1, s[40:41]
        global_load_dword v147, v1, s[42:43]
        global_load_dword v148, v1, s[44:45]
        global_load_dword v149, v1, s[46:47]
        global_load_dword v150, v1, s[48:49]
        global_load_dword v151, v1, s[50:51]
        global_load_dword v152, v1, s[52:53]
        global_load_dword v153, v1, s[54:55]
        global_load_dword v154, v1, s[56:57]
        global_load_dword v155, v1, s[58:59]
        global_load_dword v156, v1, s[60:61]
        global_load_dword v157, v1, s[62:63]
        global_load_dword v158, v1, s[64:65]
        global_load_dword v159, v1, s[66:67]
        global_load_dword v184, v2, s[68:69] offset:128
        global_load_dword v185, v2, s[70:71] offset:128
        global_load_dword v186, v2, s[72:73] offset:128
        global_load_dword v187, v2, s[74:75] offset:128
        global_load_dword v188, v2, s[76:77] offset:128
        global_load_dword v189, v2, s[78:79] offset:128
        global_load_dword v190, v2, s[80:81] offset:128
        global_load_dword v191, v2, s[82:83] offset:128
        global_load_dword v160, v1, s[36:37] offset:128
        global_load_dword v161, v1, s[38:39] offset:128
        global_load_dword v162, v1, s[40:41] offset:128
        global_load_dword v163, v1, s[42:43] offset:128
        global_load_dword v164, v1, s[44:45] offset:128
        global_load_dword v165, v1, s[46:47] offset:128
        global_load_dword v166, v1, s[48:49] offset:128
        global_load_dword v167, v1, s[50:51] offset:128
        global_load_dword v168, v1, s[52:53] offset:128
        global_load_dword v169, v1, s[54:55] offset:128
        global_load_dword v170, v1, s[56:57] offset:128
        global_load_dword v171, v1, s[58:59] offset:128
        global_load_dword v172, v1, s[60:61] offset:128
        global_load_dword v173, v1, s[62:63] offset:128
        global_load_dword v174, v1, s[64:65] offset:128
        global_load_dword v175, v1, s[66:67] offset:128
        global_load_dword v192, v2, s[68:69] offset:256
        global_load_dword v193, v2, s[70:71] offset:256
        global_load_dword v194, v2, s[72:73] offset:256
        global_load_dword v195, v2, s[74:75] offset:256
        global_load_dword v196, v2, s[76:77] offset:256
        global_load_dword v197, v2, s[78:79] offset:256
        global_load_dword v198, v2, s[80:81] offset:256
        global_load_dword v199, v2, s[82:83] offset:256
        global_load_dword v200, v2, s[68:69] offset:384
        global_load_dword v201, v2, s[70:71] offset:384
        global_load_dword v202, v2, s[72:73] offset:384
        global_load_dword v203, v2, s[74:75] offset:384
        global_load_dword v204, v2, s[76:77] offset:384
        global_load_dword v205, v2, s[78:79] offset:384
        global_load_dword v206, v2, s[80:81] offset:384
        global_load_dword v207, v2, s[82:83] offset:384
        s_wait_loadcnt 0x38
        s_wait_loadcnt 0x28
        v_dual_fmac_f32 v16, v176, v144 :: v_dual_fmac_f32 v25, v177, v145
        v_dual_fmac_f32 v24, v176, v145 :: v_dual_fmac_f32 v17, v177, v144
        v_dual_fmac_f32 v18, v178, v144 :: v_dual_fmac_f32 v27, v179, v145
        v_dual_fmac_f32 v26, v178, v145 :: v_dual_fmac_f32 v19, v179, v144
        v_dual_fmac_f32 v20, v180, v144 :: v_dual_fmac_f32 v29, v181, v145
        v_dual_fmac_f32 v28, v180, v145 :: v_dual_fmac_f32 v21, v181, v144
        v_dual_fmac_f32 v22, v182, v144 :: v_dual_fmac_f32 v31, v183, v145
        v_dual_fmac_f32 v30, v182, v145 :: v_dual_fmac_f32 v23, v183, v144
        v_dual_fmac_f32 v32, v176, v146 :: v_dual_fmac_f32 v41, v177, v147
        v_dual_fmac_f32 v40, v176, v147 :: v_dual_fmac_f32 v33, v177, v146
        v_dual_fmac_f32 v34, v178, v146 :: v_dual_fmac_f32 v43, v179, v147
        v_dual_fmac_f32 v42, v178, v147 :: v_dual_fmac_f32 v35, v179, v146
        v_dual_fmac_f32 v36, v180, v146 :: v_dual_fmac_f32 v45, v181, v147
        v_dual_fmac_f32 v44, v180, v147 :: v_dual_fmac_f32 v37, v181, v146
        v_dual_fmac_f32 v38, v182, v146 :: v_dual_fmac_f32 v47, v183, v147
        v_dual_fmac_f32 v46, v182, v147 :: v_dual_fmac_f32 v39, v183, v146
        v_dual_fmac_f32 v48, v176, v148 :: v_dual_fmac_f32 v57, v177, v149
        v_dual_fmac_f32 v56, v176, v149 :: v_dual_fmac_f32 v49, v177, v148
        v_dual_fmac_f32 v50, v178, v148 :: v_dual_fmac_f32 v59, v179, v149
        v_dual_fmac_f32 v58, v178, v149 :: v_dual_fmac_f32 v51, v179, v148
        v_dual_fmac_f32 v52, v180, v148 :: v_dual_fmac_f32 v61, v181, v149
        v_dual_fmac_f32 v60, v180, v149 :: v_dual_fmac_f32 v53, v181, v148
        v_dual_fmac_f32 v54, v182, v148 :: v_dual_fmac_f32 v63, v183, v149
        v_dual_fmac_f32 v62, v182, v149 :: v_dual_fmac_f32 v55, v183, v148
        v_dual_fmac_f32 v64, v176, v150 :: v_dual_fmac_f32 v73, v177, v151
        v_dual_fmac_f32 v72, v176, v151 :: v_dual_fmac_f32 v65, v177, v150
        v_dual_fmac_f32 v66, v178, v150 :: v_dual_fmac_f32 v75, v179, v151
        v_dual_fmac_f32 v74, v178, v151 :: v_dual_fmac_f32 v67, v179, v150
        v_dual_fmac_f32 v68, v180, v150 :: v_dual_fmac_f32 v77, v181, v151
        v_dual_fmac_f32 v76, v180, v151 :: v_dual_fmac_f32 v69, v181, v150
        v_dual_fmac_f32 v70, v182, v150 :: v_dual_fmac_f32 v79, v183, v151
        v_dual_fmac_f32 v78, v182, v151 :: v_dual_fmac_f32 v71, v183, v150
        v_dual_fmac_f32 v80, v176, v152 :: v_dual_fmac_f32 v89, v177, v153
        v_dual_fmac_f32 v88, v176, v153 :: v_dual_fmac_f32 v81, v177, v152
        v_dual_fmac_f32 v82, v178, v152 :: v_dual_fmac_f32 v91, v179, v153
        v_dual_fmac_f32 v90, v178, v153 :: v_dual_fmac_f32 v83, v179, v152
        v_dual_fmac_f32 v84, v180, v152 :: v_dual_fmac_f32 v93, v181, v153
        v_dual_fmac_f32 v92, v180, v153 :: v_dual_fmac_f32 v85, v181, v152
        v_dual_fmac_f32 v86, v182, v152 :: v_dual_fmac_f32 v95, v183, v153
        v_dual_fmac_f32 v94, v182, v153 :: v_dual_fmac_f32 v87, v183, v152
        v_dual_fmac_f32 v96, v176, v154 :: v_dual_fmac_f32 v105, v177, v155
        v_dual_fmac_f32 v104, v176, v155 :: v_dual_fmac_f32 v97, v177, v154
        v_dual_fmac_f32 v98, v178, v154 :: v_dual_fmac_f32 v107, v179, v155
        v_dual_fmac_f32 v106, v178, v155 :: v_dual_fmac_f32 v99, v179, v154
        v_dual_fmac_f32 v100, v180, v154 :: v_dual_fmac_f32 v109, v181, v155
        v_dual_fmac_f32 v108, v180, v155 :: v_dual_fmac_f32 v101, v181, v154
        v_dual_fmac_f32 v102, v182, v154 :: v_dual_fmac_f32 v111, v183, v155
        v_dual_fmac_f32 v110, v182, v155 :: v_dual_fmac_f32 v103, v183, v154
        v_dual_fmac_f32 v112, v176, v156 :: v_dual_fmac_f32 v121, v177, v157
        v_dual_fmac_f32 v120, v176, v157 :: v_dual_fmac_f32 v113, v177, v156
        v_dual_fmac_f32 v114, v178, v156 :: v_dual_fmac_f32 v123, v179, v157
        v_dual_fmac_f32 v122, v178, v157 :: v_dual_fmac_f32 v115, v179, v156
        v_dual_fmac_f32 v116, v180, v156 :: v_dual_fmac_f32 v125, v181, v157
        v_dual_fmac_f32 v124, v180, v157 :: v_dual_fmac_f32 v117, v181, v156
        v_dual_fmac_f32 v118, v182, v156 :: v_dual_fmac_f32 v127, v183, v157
        v_dual_fmac_f32 v126, v182, v157 :: v_dual_fmac_f32 v119, v183, v156
        v_dual_fmac_f32 v128, v176, v158 :: v_dual_fmac_f32 v137, v177, v159
        v_dual_fmac_f32 v136, v176, v159 :: v_dual_fmac_f32 v129, v177, v158
        v_dual_fmac_f32 v130, v178, v158 :: v_dual_fmac_f32 v139, v179, v159
        v_dual_fmac_f32 v138, v178, v159 :: v_dual_fmac_f32 v131, v179, v158
        v_dual_fmac_f32 v132, v180, v158 :: v_dual_fmac_f32 v141, v181, v159
        v_dual_fmac_f32 v140, v180, v159 :: v_dual_fmac_f32 v133, v181, v158
        v_dual_fmac_f32 v134, v182, v158 :: v_dual_fmac_f32 v143, v183, v159
        v_dual_fmac_f32 v142, v182, v159 :: v_dual_fmac_f32 v135, v183, v158
        global_load_dword v144, v1, s[36:37] offset:256
        global_load_dword v145, v1, s[38:39] offset:256
        global_load_dword v146, v1, s[40:41] offset:256
        global_load_dword v147, v1, s[42:43] offset:256
        global_load_dword v148, v1, s[44:45] offset:256
        global_load_dword v149, v1, s[46:47] offset:256
        global_load_dword v150, v1, s[48:49] offset:256
        global_load_dword v151, v1, s[50:51] offset:256
        global_load_dword v152, v1, s[52:53] offset:256
        global_load_dword v153, v1, s[54:55] offset:256
        global_load_dword v154, v1, s[56:57] offset:256
        global_load_dword v155, v1, s[58:59] offset:256
        global_load_dword v156, v1, s[60:61] offset:256
        global_load_dword v157, v1, s[62:63] offset:256
        global_load_dword v158, v1, s[64:65] offset:256
        global_load_dword v159, v1, s[66:67] offset:256
        global_load_dword v176, v2, s[68:69] offset:512
        global_load_dword v177, v2, s[70:71] offset:512
        global_load_dword v178, v2, s[72:73] offset:512
        global_load_dword v179, v2, s[74:75] offset:512
        global_load_dword v180, v2, s[76:77] offset:512
        global_load_dword v181, v2, s[78:79] offset:512
        global_load_dword v182, v2, s[80:81] offset:512
        global_load_dword v183, v2, s[82:83] offset:512
        s_wait_loadcnt 0x38
        s_wait_loadcnt 0x28
        v_dual_fmac_f32 v16, v184, v160 :: v_dual_fmac_f32 v25, v185, v161
        v_dual_fmac_f32 v24, v184, v161 :: v_dual_fmac_f32 v17, v185, v160
        v_dual_fmac_f32 v18, v186, v160 :: v_dual_fmac_f32 v27, v187, v161
        v_dual_fmac_f32 v26, v186, v161 :: v_dual_fmac_f32 v19, v187, v160
        v_dual_fmac_f32 v20, v188, v160 :: v_dual_fmac_f32 v29, v189, v161
        v_dual_fmac_f32 v28, v188, v161 :: v_dual_fmac_f32 v21, v189, v160
        v_dual_fmac_f32 v22, v190, v160 :: v_dual_fmac_f32 v31, v191, v161
        v_dual_fmac_f32 v30, v190, v161 :: v_dual_fmac_f32 v23, v191, v160
        v_dual_fmac_f32 v32, v184, v162 :: v_dual_fmac_f32 v41, v185, v163
        v_dual_fmac_f32 v40, v184, v163 :: v_dual_fmac_f32 v33, v185, v162
        v_dual_fmac_f32 v34, v186, v162 :: v_dual_fmac_f32 v43, v187, v163
        v_dual_fmac_f32 v42, v186, v163 :: v_dual_fmac_f32 v35, v187, v162
        v_dual_fmac_f32 v36, v188, v162 :: v_dual_fmac_f32 v45, v189, v163
        v_dual_fmac_f32 v44, v188, v163 :: v_dual_fmac_f32 v37, v189, v162
        v_dual_fmac_f32 v38, v190, v162 :: v_dual_fmac_f32 v47, v191, v163
        v_dual_fmac_f32 v46, v190, v163 :: v_dual_fmac_f32 v39, v191, v162
        v_dual_fmac_f32 v48, v184, v164 :: v_dual_fmac_f32 v57, v185, v165
        v_dual_fmac_f32 v56, v184, v165 :: v_dual_fmac_f32 v49, v185, v164
        v_dual_fmac_f32 v50, v186, v164 :: v_dual_fmac_f32 v59, v187, v165
        v_dual_fmac_f32 v58, v186, v165 :: v_dual_fmac_f32 v51, v187, v164
        v_dual_fmac_f32 v52, v188, v164 :: v_dual_fmac_f32 v61, v189, v165
        v_dual_fmac_f32 v60, v188, v165 :: v_dual_fmac_f32 v53, v189, v164
        v_dual_fmac_f32 v54, v190, v164 :: v_dual_fmac_f32 v63, v191, v165
        v_dual_fmac_f32 v62, v190, v165 :: v_dual_fmac_f32 v55, v191, v164
        v_dual_fmac_f32 v64, v184, v166 :: v_dual_fmac_f32 v73, v185, v167
        v_dual_fmac_f32 v72, v184, v167 :: v_dual_fmac_f32 v65, v185, v166
        v_dual_fmac_f32 v66, v186, v166 :: v_dual_fmac_f32 v75, v187, v167
        v_dual_fmac_f32 v74, v186, v167 :: v_dual_fmac_f32 v67, v187, v166
        v_dual_fmac_f32 v68, v188, v166 :: v_dual_fmac_f32 v77, v189, v167
        v_dual_fmac_f32 v76, v188, v167 :: v_dual_fmac_f32 v69, v189, v166
        v_dual_fmac_f32 v70, v190, v166 :: v_dual_fmac_f32 v79, v191, v167
        v_dual_fmac_f32 v78, v190, v167 :: v_dual_fmac_f32 v71, v191, v166
        v_dual_fmac_f32 v80, v184, v168 :: v_dual_fmac_f32 v89, v185, v169
        v_dual_fmac_f32 v88, v184, v169 :: v_dual_fmac_f32 v81, v185, v168
        v_dual_fmac_f32 v82, v186, v168 :: v_dual_fmac_f32 v91, v187, v169
        v_dual_fmac_f32 v90, v186, v169 :: v_dual_fmac_f32 v83, v187, v168
        v_dual_fmac_f32 v84, v188, v168 :: v_dual_fmac_f32 v93, v189, v169
        v_dual_fmac_f32 v92, v188, v169 :: v_dual_fmac_f32 v85, v189, v168
        v_dual_fmac_f32 v86, v190, v168 :: v_dual_fmac_f32 v95, v191, v169
        v_dual_fmac_f32 v94, v190, v169 :: v_dual_fmac_f32 v87, v191, v168
        v_dual_fmac_f32 v96, v184, v170 :: v_dual_fmac_f32 v105, v185, v171
        v_dual_fmac_f32 v104, v184, v171 :: v_dual_fmac_f32 v97, v185, v170
        v_dual_fmac_f32 v98, v186, v170 :: v_dual_fmac_f32 v107, v187, v171
        v_dual_fmac_f32 v106, v186, v171 :: v_dual_fmac_f32 v99, v187, v170
        v_dual_fmac_f32 v100, v188, v170 :: v_dual_fmac_f32 v109, v189, v171
        v_dual_fmac_f32 v108, v188, v171 :: v_dual_fmac_f32 v101, v189, v170
        v_dual_fmac_f32 v102, v190, v170 :: v_dual_fmac_f32 v111, v191, v171
        v_dual_fmac_f32 v110, v190, v171 :: v_dual_fmac_f32 v103, v191, v170
        v_dual_fmac_f32 v112, v184, v172 :: v_dual_fmac_f32 v121, v185, v173
        v_dual_fmac_f32 v120, v184, v173 :: v_dual_fmac_f32 v113, v185, v172
        v_dual_fmac_f32 v114, v186, v172 :: v_dual_fmac_f32 v123, v187, v173
        v_dual_fmac_f32 v122, v186, v173 :: v_dual_fmac_f32 v115, v187, v172
        v_dual_fmac_f32 v116, v188, v172 :: v_dual_fmac_f32 v125, v189, v173
        v_dual_fmac_f32 v124, v188, v173 :: v_dual_fmac_f32 v117, v189, v172
        v_dual_fmac_f32 v118, v190, v172 :: v_dual_fmac_f32 v127, v191, v173
        v_dual_fmac_f32 v126, v190, v173 :: v_dual_fmac_f32 v119, v191, v172
        v_dual_fmac_f32 v128, v184, v174 :: v_dual_fmac_f32 v137, v185, v175
        v_dual_fmac_f32 v136, v184, v175 :: v_dual_fmac_f32 v129, v185, v174
        v_dual_fmac_f32 v130, v186, v174 :: v_dual_fmac_f32 v139, v187, v175
        v_dual_fmac_f32 v138, v186, v175 :: v_dual_fmac_f32 v131, v187, v174
        v_dual_fmac_f32 v132, v188, v174 :: v_dual_fmac_f32 v141, v189, v175
        v_dual_fmac_f32 v140, v188, v175 :: v_dual_fmac_f32 v133, v189, v174
        v_dual_fmac_f32 v134, v190, v174 :: v_dual_fmac_f32 v143, v191, v175
        v_dual_fmac_f32 v142, v190, v175 :: v_dual_fmac_f32 v135, v191, v174
        global_load_dword v160, v1, s[36:37] offset:384
        global_load_dword v161, v1, s[38:39] offset:384
        global_load_dword v162, v1, s[40:41] offset:384
        global_load_dword v163, v1, s[42:43] offset:384
        global_load_dword v164, v1, s[44:45] offset:384
        global_load_dword v165, v1, s[46:47] offset:384
        global_load_dword v166, v1, s[48:49] offset:384
        global_load_dword v167, v1, s[50:51] offset:384
        global_load_dword v168, v1, s[52:53] offset:384
        global_load_dword v169, v1, s[54:55] offset:384
        global_load_dword v170, v1, s[56:57] offset:384
        global_load_dword v171, v1, s[58:59] offset:384
        global_load_dword v172, v1, s[60:61] offset:384
        global_load_dword v173, v1, s[62:63] offset:384
        global_load_dword v174, v1, s[64:65] offset:384
        global_load_dword v175, v1, s[66:67] offset:384
        global_load_dword v184, v2, s[68:69] offset:640
        global_load_dword v185, v2, s[70:71] offset:640
        global_load_dword v186, v2, s[72:73] offset:640
        global_load_dword v187, v2, s[74:75] offset:640
        global_load_dword v188, v2, s[76:77] offset:640
        global_load_dword v189, v2, s[78:79] offset:640
        global_load_dword v190, v2, s[80:81] offset:640
        global_load_dword v191, v2, s[82:83] offset:640
        s_wait_loadcnt 0x38
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v192, v144 :: v_dual_fmac_f32 v25, v193, v145
        v_dual_fmac_f32 v24, v192, v145 :: v_dual_fmac_f32 v17, v193, v144
        v_dual_fmac_f32 v18, v194, v144 :: v_dual_fmac_f32 v27, v195, v145
        v_dual_fmac_f32 v26, v194, v145 :: v_dual_fmac_f32 v19, v195, v144
        v_dual_fmac_f32 v20, v196, v144 :: v_dual_fmac_f32 v29, v197, v145
        v_dual_fmac_f32 v28, v196, v145 :: v_dual_fmac_f32 v21, v197, v144
        v_dual_fmac_f32 v22, v198, v144 :: v_dual_fmac_f32 v31, v199, v145
        v_dual_fmac_f32 v30, v198, v145 :: v_dual_fmac_f32 v23, v199, v144
        v_dual_fmac_f32 v32, v192, v146 :: v_dual_fmac_f32 v41, v193, v147
        v_dual_fmac_f32 v40, v192, v147 :: v_dual_fmac_f32 v33, v193, v146
        v_dual_fmac_f32 v34, v194, v146 :: v_dual_fmac_f32 v43, v195, v147
        v_dual_fmac_f32 v42, v194, v147 :: v_dual_fmac_f32 v35, v195, v146
        v_dual_fmac_f32 v36, v196, v146 :: v_dual_fmac_f32 v45, v197, v147
        v_dual_fmac_f32 v44, v196, v147 :: v_dual_fmac_f32 v37, v197, v146
        v_dual_fmac_f32 v38, v198, v146 :: v_dual_fmac_f32 v47, v199, v147
        v_dual_fmac_f32 v46, v198, v147 :: v_dual_fmac_f32 v39, v199, v146
        v_dual_fmac_f32 v48, v192, v148 :: v_dual_fmac_f32 v57, v193, v149
        v_dual_fmac_f32 v56, v192, v149 :: v_dual_fmac_f32 v49, v193, v148
        v_dual_fmac_f32 v50, v194, v148 :: v_dual_fmac_f32 v59, v195, v149
        v_dual_fmac_f32 v58, v194, v149 :: v_dual_fmac_f32 v51, v195, v148
        v_dual_fmac_f32 v52, v196, v148 :: v_dual_fmac_f32 v61, v197, v149
        v_dual_fmac_f32 v60, v196, v149 :: v_dual_fmac_f32 v53, v197, v148
        v_dual_fmac_f32 v54, v198, v148 :: v_dual_fmac_f32 v63, v199, v149
        v_dual_fmac_f32 v62, v198, v149 :: v_dual_fmac_f32 v55, v199, v148
        v_dual_fmac_f32 v64, v192, v150 :: v_dual_fmac_f32 v73, v193, v151
        v_dual_fmac_f32 v72, v192, v151 :: v_dual_fmac_f32 v65, v193, v150
        v_dual_fmac_f32 v66, v194, v150 :: v_dual_fmac_f32 v75, v195, v151
        v_dual_fmac_f32 v74, v194, v151 :: v_dual_fmac_f32 v67, v195, v150
        v_dual_fmac_f32 v68, v196, v150 :: v_dual_fmac_f32 v77, v197, v151
        v_dual_fmac_f32 v76, v196, v151 :: v_dual_fmac_f32 v69, v197, v150
        v_dual_fmac_f32 v70, v198, v150 :: v_dual_fmac_f32 v79, v199, v151
        v_dual_fmac_f32 v78, v198, v151 :: v_dual_fmac_f32 v71, v199, v150
        v_dual_fmac_f32 v80, v192, v152 :: v_dual_fmac_f32 v89, v193, v153
        v_dual_fmac_f32 v88, v192, v153 :: v_dual_fmac_f32 v81, v193, v152
        v_dual_fmac_f32 v82, v194, v152 :: v_dual_fmac_f32 v91, v195, v153
        v_dual_fmac_f32 v90, v194, v153 :: v_dual_fmac_f32 v83, v195, v152
        v_dual_fmac_f32 v84, v196, v152 :: v_dual_fmac_f32 v93, v197, v153
        v_dual_fmac_f32 v92, v196, v153 :: v_dual_fmac_f32 v85, v197, v152
        v_dual_fmac_f32 v86, v198, v152 :: v_dual_fmac_f32 v95, v199, v153
        v_dual_fmac_f32 v94, v198, v153 :: v_dual_fmac_f32 v87, v199, v152
        v_dual_fmac_f32 v96, v192, v154 :: v_dual_fmac_f32 v105, v193, v155
        v_dual_fmac_f32 v104, v192, v155 :: v_dual_fmac_f32 v97, v193, v154
        v_dual_fmac_f32 v98, v194, v154 :: v_dual_fmac_f32 v107, v195, v155
        v_dual_fmac_f32 v106, v194, v155 :: v_dual_fmac_f32 v99, v195, v154
        v_dual_fmac_f32 v100, v196, v154 :: v_dual_fmac_f32 v109, v197, v155
        v_dual_fmac_f32 v108, v196, v155 :: v_dual_fmac_f32 v101, v197, v154
        v_dual_fmac_f32 v102, v198, v154 :: v_dual_fmac_f32 v111, v199, v155
        v_dual_fmac_f32 v110, v198, v155 :: v_dual_fmac_f32 v103, v199, v154
        v_dual_fmac_f32 v112, v192, v156 :: v_dual_fmac_f32 v121, v193, v157
        v_dual_fmac_f32 v120, v192, v157 :: v_dual_fmac_f32 v113, v193, v156
        v_dual_fmac_f32 v114, v194, v156 :: v_dual_fmac_f32 v123, v195, v157
        v_dual_fmac_f32 v122, v194, v157 :: v_dual_fmac_f32 v115, v195, v156
        v_dual_fmac_f32 v116, v196, v156 :: v_dual_fmac_f32 v125, v197, v157
        v_dual_fmac_f32 v124, v196, v157 :: v_dual_fmac_f32 v117, v197, v156
        v_dual_fmac_f32 v118, v198, v156 :: v_dual_fmac_f32 v127, v199, v157
        v_dual_fmac_f32 v126, v198, v157 :: v_dual_fmac_f32 v119, v199, v156
        v_dual_fmac_f32 v128, v192, v158 :: v_dual_fmac_f32 v137, v193, v159
        v_dual_fmac_f32 v136, v192, v159 :: v_dual_fmac_f32 v129, v193, v158
        v_dual_fmac_f32 v130, v194, v158 :: v_dual_fmac_f32 v139, v195, v159
        v_dual_fmac_f32 v138, v194, v159 :: v_dual_fmac_f32 v131, v195, v158
        v_dual_fmac_f32 v132, v196, v158 :: v_dual_fmac_f32 v141, v197, v159
        v_dual_fmac_f32 v140, v196, v159 :: v_dual_fmac_f32 v133, v197, v158
        v_dual_fmac_f32 v134, v198, v158 :: v_dual_fmac_f32 v143, v199, v159
        v_dual_fmac_f32 v142, v198, v159 :: v_dual_fmac_f32 v135, v199, v158
        global_load_dword v144, v1, s[36:37] offset:512
        global_load_dword v145, v1, s[38:39] offset:512
        global_load_dword v146, v1, s[40:41] offset:512
        global_load_dword v147, v1, s[42:43] offset:512
        global_load_dword v148, v1, s[44:45] offset:512
        global_load_dword v149, v1, s[46:47] offset:512
        global_load_dword v150, v1, s[48:49] offset:512
        global_load_dword v151, v1, s[50:51] offset:512
        global_load_dword v152, v1, s[52:53] offset:512
        global_load_dword v153, v1, s[54:55] offset:512
        global_load_dword v154, v1, s[56:57] offset:512
        global_load_dword v155, v1, s[58:59] offset:512
        global_load_dword v156, v1, s[60:61] offset:512
        global_load_dword v157, v1, s[62:63] offset:512
        global_load_dword v158, v1, s[64:65] offset:512
        global_load_dword v159, v1, s[66:67] offset:512
        global_load_dword v192, v2, s[68:69] offset:768
        global_load_dword v193, v2, s[70:71] offset:768
        global_load_dword v194, v2, s[72:73] offset:768
        global_load_dword v195, v2, s[74:75] offset:768
        global_load_dword v196, v2, s[76:77] offset:768
        global_load_dword v197, v2, s[78:79] offset:768
        global_load_dword v198, v2, s[80:81] offset:768
        global_load_dword v199, v2, s[82:83] offset:768
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v200, v160 :: v_dual_fmac_f32 v25, v201, v161
        v_dual_fmac_f32 v24, v200, v161 :: v_dual_fmac_f32 v17, v201, v160
        v_dual_fmac_f32 v18, v202, v160 :: v_dual_fmac_f32 v27, v203, v161
        v_dual_fmac_f32 v26, v202, v161 :: v_dual_fmac_f32 v19, v203, v160
        v_dual_fmac_f32 v20, v204, v160 :: v_dual_fmac_f32 v29, v205, v161
        v_dual_fmac_f32 v28, v204, v161 :: v_dual_fmac_f32 v21, v205, v160
        v_dual_fmac_f32 v22, v206, v160 :: v_dual_fmac_f32 v31, v207, v161
        v_dual_fmac_f32 v30, v206, v161 :: v_dual_fmac_f32 v23, v207, v160
        v_dual_fmac_f32 v32, v200, v162 :: v_dual_fmac_f32 v41, v201, v163
        v_dual_fmac_f32 v40, v200, v163 :: v_dual_fmac_f32 v33, v201, v162
        v_dual_fmac_f32 v34, v202, v162 :: v_dual_fmac_f32 v43, v203, v163
        v_dual_fmac_f32 v42, v202, v163 :: v_dual_fmac_f32 v35, v203, v162
        v_dual_fmac_f32 v36, v204, v162 :: v_dual_fmac_f32 v45, v205, v163
        v_dual_fmac_f32 v44, v204, v163 :: v_dual_fmac_f32 v37, v205, v162
        v_dual_fmac_f32 v38, v206, v162 :: v_dual_fmac_f32 v47, v207, v163
        v_dual_fmac_f32 v46, v206, v163 :: v_dual_fmac_f32 v39, v207, v162
        v_dual_fmac_f32 v48, v200, v164 :: v_dual_fmac_f32 v57, v201, v165
        v_dual_fmac_f32 v56, v200, v165 :: v_dual_fmac_f32 v49, v201, v164
        v_dual_fmac_f32 v50, v202, v164 :: v_dual_fmac_f32 v59, v203, v165
        v_dual_fmac_f32 v58, v202, v165 :: v_dual_fmac_f32 v51, v203, v164
        v_dual_fmac_f32 v52, v204, v164 :: v_dual_fmac_f32 v61, v205, v165
        v_dual_fmac_f32 v60, v204, v165 :: v_dual_fmac_f32 v53, v205, v164
        v_dual_fmac_f32 v54, v206, v164 :: v_dual_fmac_f32 v63, v207, v165
        v_dual_fmac_f32 v62, v206, v165 :: v_dual_fmac_f32 v55, v207, v164
        v_dual_fmac_f32 v64, v200, v166 :: v_dual_fmac_f32 v73, v201, v167
        v_dual_fmac_f32 v72, v200, v167 :: v_dual_fmac_f32 v65, v201, v166
        v_dual_fmac_f32 v66, v202, v166 :: v_dual_fmac_f32 v75, v203, v167
        v_dual_fmac_f32 v74, v202, v167 :: v_dual_fmac_f32 v67, v203, v166
        v_dual_fmac_f32 v68, v204, v166 :: v_dual_fmac_f32 v77, v205, v167
        v_dual_fmac_f32 v76, v204, v167 :: v_dual_fmac_f32 v69, v205, v166
        v_dual_fmac_f32 v70, v206, v166 :: v_dual_fmac_f32 v79, v207, v167
        v_dual_fmac_f32 v78, v206, v167 :: v_dual_fmac_f32 v71, v207, v166
        v_dual_fmac_f32 v80, v200, v168 :: v_dual_fmac_f32 v89, v201, v169
        v_dual_fmac_f32 v88, v200, v169 :: v_dual_fmac_f32 v81, v201, v168
        v_dual_fmac_f32 v82, v202, v168 :: v_dual_fmac_f32 v91, v203, v169
        v_dual_fmac_f32 v90, v202, v169 :: v_dual_fmac_f32 v83, v203, v168
        v_dual_fmac_f32 v84, v204, v168 :: v_dual_fmac_f32 v93, v205, v169
        v_dual_fmac_f32 v92, v204, v169 :: v_dual_fmac_f32 v85, v205, v168
        v_dual_fmac_f32 v86, v206, v168 :: v_dual_fmac_f32 v95, v207, v169
        v_dual_fmac_f32 v94, v206, v169 :: v_dual_fmac_f32 v87, v207, v168
        v_dual_fmac_f32 v96, v200, v170 :: v_dual_fmac_f32 v105, v201, v171
        v_dual_fmac_f32 v104, v200, v171 :: v_dual_fmac_f32 v97, v201, v170
        v_dual_fmac_f32 v98, v202, v170 :: v_dual_fmac_f32 v107, v203, v171
        v_dual_fmac_f32 v106, v202, v171 :: v_dual_fmac_f32 v99, v203, v170
        v_dual_fmac_f32 v100, v204, v170 :: v_dual_fmac_f32 v109, v205, v171
        v_dual_fmac_f32 v108, v204, v171 :: v_dual_fmac_f32 v101, v205, v170
        v_dual_fmac_f32 v102, v206, v170 :: v_dual_fmac_f32 v111, v207, v171
        v_dual_fmac_f32 v110, v206, v171 :: v_dual_fmac_f32 v103, v207, v170
        v_dual_fmac_f32 v112, v200, v172 :: v_dual_fmac_f32 v121, v201, v173
        v_dual_fmac_f32 v120, v200, v173 :: v_dual_fmac_f32 v113, v201, v172
        v_dual_fmac_f32 v114, v202, v172 :: v_dual_fmac_f32 v123, v203, v173
        v_dual_fmac_f32 v122, v202, v173 :: v_dual_fmac_f32 v115, v203, v172
        v_dual_fmac_f32 v116, v204, v172 :: v_dual_fmac_f32 v125, v205, v173
        v_dual_fmac_f32 v124, v204, v173 :: v_dual_fmac_f32 v117, v205, v172
        v_dual_fmac_f32 v118, v206, v172 :: v_dual_fmac_f32 v127, v207, v173
        v_dual_fmac_f32 v126, v206, v173 :: v_dual_fmac_f32 v119, v207, v172
        v_dual_fmac_f32 v128, v200, v174 :: v_dual_fmac_f32 v137, v201, v175
        v_dual_fmac_f32 v136, v200, v175 :: v_dual_fmac_f32 v129, v201, v174
        v_dual_fmac_f32 v130, v202, v174 :: v_dual_fmac_f32 v139, v203, v175
        v_dual_fmac_f32 v138, v202, v175 :: v_dual_fmac_f32 v131, v203, v174
        v_dual_fmac_f32 v132, v204, v174 :: v_dual_fmac_f32 v141, v205, v175
        v_dual_fmac_f32 v140, v204, v175 :: v_dual_fmac_f32 v133, v205, v174
        v_dual_fmac_f32 v134, v206, v174 :: v_dual_fmac_f32 v143, v207, v175
        v_dual_fmac_f32 v142, v206, v175 :: v_dual_fmac_f32 v135, v207, v174
        global_load_dword v160, v1, s[36:37] offset:640
        global_load_dword v161, v1, s[38:39] offset:640
        global_load_dword v162, v1, s[40:41] offset:640
        global_load_dword v163, v1, s[42:43] offset:640
        global_load_dword v164, v1, s[44:45] offset:640
        global_load_dword v165, v1, s[46:47] offset:640
        global_load_dword v166, v1, s[48:49] offset:640
        global_load_dword v167, v1, s[50:51] offset:640
        global_load_dword v168, v1, s[52:53] offset:640
        global_load_dword v169, v1, s[54:55] offset:640
        global_load_dword v170, v1, s[56:57] offset:640
        global_load_dword v171, v1, s[58:59] offset:640
        global_load_dword v172, v1, s[60:61] offset:640
        global_load_dword v173, v1, s[62:63] offset:640
        global_load_dword v174, v1, s[64:65] offset:640
        global_load_dword v175, v1, s[66:67] offset:640
        global_load_dword v200, v2, s[68:69] offset:896
        global_load_dword v201, v2, s[70:71] offset:896
        global_load_dword v202, v2, s[72:73] offset:896
        global_load_dword v203, v2, s[74:75] offset:896
        global_load_dword v204, v2, s[76:77] offset:896
        global_load_dword v205, v2, s[78:79] offset:896
        global_load_dword v206, v2, s[80:81] offset:896
        global_load_dword v207, v2, s[82:83] offset:896
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v176, v144 :: v_dual_fmac_f32 v25, v177, v145
        v_dual_fmac_f32 v24, v176, v145 :: v_dual_fmac_f32 v17, v177, v144
        v_dual_fmac_f32 v18, v178, v144 :: v_dual_fmac_f32 v27, v179, v145
        v_dual_fmac_f32 v26, v178, v145 :: v_dual_fmac_f32 v19, v179, v144
        v_dual_fmac_f32 v20, v180, v144 :: v_dual_fmac_f32 v29, v181, v145
        v_dual_fmac_f32 v28, v180, v145 :: v_dual_fmac_f32 v21, v181, v144
        v_dual_fmac_f32 v22, v182, v144 :: v_dual_fmac_f32 v31, v183, v145
        v_dual_fmac_f32 v30, v182, v145 :: v_dual_fmac_f32 v23, v183, v144
        v_dual_fmac_f32 v32, v176, v146 :: v_dual_fmac_f32 v41, v177, v147
        v_dual_fmac_f32 v40, v176, v147 :: v_dual_fmac_f32 v33, v177, v146
        v_dual_fmac_f32 v34, v178, v146 :: v_dual_fmac_f32 v43, v179, v147
        v_dual_fmac_f32 v42, v178, v147 :: v_dual_fmac_f32 v35, v179, v146
        v_dual_fmac_f32 v36, v180, v146 :: v_dual_fmac_f32 v45, v181, v147
        v_dual_fmac_f32 v44, v180, v147 :: v_dual_fmac_f32 v37, v181, v146
        v_dual_fmac_f32 v38, v182, v146 :: v_dual_fmac_f32 v47, v183, v147
        v_dual_fmac_f32 v46, v182, v147 :: v_dual_fmac_f32 v39, v183, v146
        v_dual_fmac_f32 v48, v176, v148 :: v_dual_fmac_f32 v57, v177, v149
        v_dual_fmac_f32 v56, v176, v149 :: v_dual_fmac_f32 v49, v177, v148
        v_dual_fmac_f32 v50, v178, v148 :: v_dual_fmac_f32 v59, v179, v149
        v_dual_fmac_f32 v58, v178, v149 :: v_dual_fmac_f32 v51, v179, v148
        v_dual_fmac_f32 v52, v180, v148 :: v_dual_fmac_f32 v61, v181, v149
        v_dual_fmac_f32 v60, v180, v149 :: v_dual_fmac_f32 v53, v181, v148
        v_dual_fmac_f32 v54, v182, v148 :: v_dual_fmac_f32 v63, v183, v149
        v_dual_fmac_f32 v62, v182, v149 :: v_dual_fmac_f32 v55, v183, v148
        v_dual_fmac_f32 v64, v176, v150 :: v_dual_fmac_f32 v73, v177, v151
        v_dual_fmac_f32 v72, v176, v151 :: v_dual_fmac_f32 v65, v177, v150
        v_dual_fmac_f32 v66, v178, v150 :: v_dual_fmac_f32 v75, v179, v151
        v_dual_fmac_f32 v74, v178, v151 :: v_dual_fmac_f32 v67, v179, v150
        v_dual_fmac_f32 v68, v180, v150 :: v_dual_fmac_f32 v77, v181, v151
        v_dual_fmac_f32 v76, v180, v151 :: v_dual_fmac_f32 v69, v181, v150
        v_dual_fmac_f32 v70, v182, v150 :: v_dual_fmac_f32 v79, v183, v151
        v_dual_fmac_f32 v78, v182, v151 :: v_dual_fmac_f32 v71, v183, v150
        v_dual_fmac_f32 v80, v176, v152 :: v_dual_fmac_f32 v89, v177, v153
        v_dual_fmac_f32 v88, v176, v153 :: v_dual_fmac_f32 v81, v177, v152
        v_dual_fmac_f32 v82, v178, v152 :: v_dual_fmac_f32 v91, v179, v153
        v_dual_fmac_f32 v90, v178, v153 :: v_dual_fmac_f32 v83, v179, v152
        v_dual_fmac_f32 v84, v180, v152 :: v_dual_fmac_f32 v93, v181, v153
        v_dual_fmac_f32 v92, v180, v153 :: v_dual_fmac_f32 v85, v181, v152
        v_dual_fmac_f32 v86, v182, v152 :: v_dual_fmac_f32 v95, v183, v153
        v_dual_fmac_f32 v94, v182, v153 :: v_dual_fmac_f32 v87, v183, v152
        v_dual_fmac_f32 v96, v176, v154 :: v_dual_fmac_f32 v105, v177, v155
        v_dual_fmac_f32 v104, v176, v155 :: v_dual_fmac_f32 v97, v177, v154
        v_dual_fmac_f32 v98, v178, v154 :: v_dual_fmac_f32 v107, v179, v155
        v_dual_fmac_f32 v106, v178, v155 :: v_dual_fmac_f32 v99, v179, v154
        v_dual_fmac_f32 v100, v180, v154 :: v_dual_fmac_f32 v109, v181, v155
        v_dual_fmac_f32 v108, v180, v155 :: v_dual_fmac_f32 v101, v181, v154
        v_dual_fmac_f32 v102, v182, v154 :: v_dual_fmac_f32 v111, v183, v155
        v_dual_fmac_f32 v110, v182, v155 :: v_dual_fmac_f32 v103, v183, v154
        v_dual_fmac_f32 v112, v176, v156 :: v_dual_fmac_f32 v121, v177, v157
        v_dual_fmac_f32 v120, v176, v157 :: v_dual_fmac_f32 v113, v177, v156
        v_dual_fmac_f32 v114, v178, v156 :: v_dual_fmac_f32 v123, v179, v157
        v_dual_fmac_f32 v122, v178, v157 :: v_dual_fmac_f32 v115, v179, v156
        v_dual_fmac_f32 v116, v180, v156 :: v_dual_fmac_f32 v125, v181, v157
        v_dual_fmac_f32 v124, v180, v157 :: v_dual_fmac_f32 v117, v181, v156
        v_dual_fmac_f32 v118, v182, v156 :: v_dual_fmac_f32 v127, v183, v157
        v_dual_fmac_f32 v126, v182, v157 :: v_dual_fmac_f32 v119, v183, v156
        v_dual_fmac_f32 v128, v176, v158 :: v_dual_fmac_f32 v137, v177, v159
        v_dual_fmac_f32 v136, v176, v159 :: v_dual_fmac_f32 v129, v177, v158
        v_dual_fmac_f32 v130, v178, v158 :: v_dual_fmac_f32 v139, v179, v159
        v_dual_fmac_f32 v138, v178, v159 :: v_dual_fmac_f32 v131, v179, v158
        v_dual_fmac_f32 v132, v180, v158 :: v_dual_fmac_f32 v141, v181, v159
        v_dual_fmac_f32 v140, v180, v159 :: v_dual_fmac_f32 v133, v181, v158
        v_dual_fmac_f32 v134, v182, v158 :: v_dual_fmac_f32 v143, v183, v159
        v_dual_fmac_f32 v142, v182, v159 :: v_dual_fmac_f32 v135, v183, v158
        global_load_dword v144, v1, s[36:37] offset:768
        global_load_dword v145, v1, s[38:39] offset:768
        global_load_dword v146, v1, s[40:41] offset:768
        global_load_dword v147, v1, s[42:43] offset:768
        global_load_dword v148, v1, s[44:45] offset:768
        global_load_dword v149, v1, s[46:47] offset:768
        global_load_dword v150, v1, s[48:49] offset:768
        global_load_dword v151, v1, s[50:51] offset:768
        global_load_dword v152, v1, s[52:53] offset:768
        global_load_dword v153, v1, s[54:55] offset:768
        global_load_dword v154, v1, s[56:57] offset:768
        global_load_dword v155, v1, s[58:59] offset:768
        global_load_dword v156, v1, s[60:61] offset:768
        global_load_dword v157, v1, s[62:63] offset:768
        global_load_dword v158, v1, s[64:65] offset:768
        global_load_dword v159, v1, s[66:67] offset:768
        s_wait_loadcnt 0x18
        v_dual_fmac_f32 v16, v184, v160 :: v_dual_fmac_f32 v25, v185, v161
        v_dual_fmac_f32 v24, v184, v161 :: v_dual_fmac_f32 v17, v185, v160
        v_dual_fmac_f32 v18, v186, v160 :: v_dual_fmac_f32 v27, v187, v161
        v_dual_fmac_f32 v26, v186, v161 :: v_dual_fmac_f32 v19, v187, v160
        v_dual_fmac_f32 v20, v188, v160 :: v_dual_fmac_f32 v29, v189, v161
        v_dual_fmac_f32 v28, v188, v161 :: v_dual_fmac_f32 v21, v189, v160
        v_dual_fmac_f32 v22, v190, v160 :: v_dual_fmac_f32 v31, v191, v161
        v_dual_fmac_f32 v30, v190, v161 :: v_dual_fmac_f32 v23, v191, v160
        v_dual_fmac_f32 v32, v184, v162 :: v_dual_fmac_f32 v41, v185, v163
        v_dual_fmac_f32 v40, v184, v163 :: v_dual_fmac_f32 v33, v185, v162
        v_dual_fmac_f32 v34, v186, v162 :: v_dual_fmac_f32 v43, v187, v163
        v_dual_fmac_f32 v42, v186, v163 :: v_dual_fmac_f32 v35, v187, v162
        v_dual_fmac_f32 v36, v188, v162 :: v_dual_fmac_f32 v45, v189, v163
        v_dual_fmac_f32 v44, v188, v163 :: v_dual_fmac_f32 v37, v189, v162
        v_dual_fmac_f32 v38, v190, v162 :: v_dual_fmac_f32 v47, v191, v163
        v_dual_fmac_f32 v46, v190, v163 :: v_dual_fmac_f32 v39, v191, v162
        v_dual_fmac_f32 v48, v184, v164 :: v_dual_fmac_f32 v57, v185, v165
        v_dual_fmac_f32 v56, v184, v165 :: v_dual_fmac_f32 v49, v185, v164
        v_dual_fmac_f32 v50, v186, v164 :: v_dual_fmac_f32 v59, v187, v165
        v_dual_fmac_f32 v58, v186, v165 :: v_dual_fmac_f32 v51, v187, v164
        v_dual_fmac_f32 v52, v188, v164 :: v_dual_fmac_f32 v61, v189, v165
        v_dual_fmac_f32 v60, v188, v165 :: v_dual_fmac_f32 v53, v189, v164
        v_dual_fmac_f32 v54, v190, v164 :: v_dual_fmac_f32 v63, v191, v165
        v_dual_fmac_f32 v62, v190, v165 :: v_dual_fmac_f32 v55, v191, v164
        v_dual_fmac_f32 v64, v184, v166 :: v_dual_fmac_f32 v73, v185, v167
        v_dual_fmac_f32 v72, v184, v167 :: v_dual_fmac_f32 v65, v185, v166
        v_dual_fmac_f32 v66, v186, v166 :: v_dual_fmac_f32 v75, v187, v167
        v_dual_fmac_f32 v74, v186, v167 :: v_dual_fmac_f32 v67, v187, v166
        v_dual_fmac_f32 v68, v188, v166 :: v_dual_fmac_f32 v77, v189, v167
        v_dual_fmac_f32 v76, v188, v167 :: v_dual_fmac_f32 v69, v189, v166
        v_dual_fmac_f32 v70, v190, v166 :: v_dual_fmac_f32 v79, v191, v167
        v_dual_fmac_f32 v78, v190, v167 :: v_dual_fmac_f32 v71, v191, v166
        v_dual_fmac_f32 v80, v184, v168 :: v_dual_fmac_f32 v89, v185, v169
        v_dual_fmac_f32 v88, v184, v169 :: v_dual_fmac_f32 v81, v185, v168
        v_dual_fmac_f32 v82, v186, v168 :: v_dual_fmac_f32 v91, v187, v169
        v_dual_fmac_f32 v90, v186, v169 :: v_dual_fmac_f32 v83, v187, v168
        v_dual_fmac_f32 v84, v188, v168 :: v_dual_fmac_f32 v93, v189, v169
        v_dual_fmac_f32 v92, v188, v169 :: v_dual_fmac_f32 v85, v189, v168
        v_dual_fmac_f32 v86, v190, v168 :: v_dual_fmac_f32 v95, v191, v169
        v_dual_fmac_f32 v94, v190, v169 :: v_dual_fmac_f32 v87, v191, v168
        v_dual_fmac_f32 v96, v184, v170 :: v_dual_fmac_f32 v105, v185, v171
        v_dual_fmac_f32 v104, v184, v171 :: v_dual_fmac_f32 v97, v185, v170
        v_dual_fmac_f32 v98, v186, v170 :: v_dual_fmac_f32 v107, v187, v171
        v_dual_fmac_f32 v106, v186, v171 :: v_dual_fmac_f32 v99, v187, v170
        v_dual_fmac_f32 v100, v188, v170 :: v_dual_fmac_f32 v109, v189, v171
        v_dual_fmac_f32 v108, v188, v171 :: v_dual_fmac_f32 v101, v189, v170
        v_dual_fmac_f32 v102, v190, v170 :: v_dual_fmac_f32 v111, v191, v171
        v_dual_fmac_f32 v110, v190, v171 :: v_dual_fmac_f32 v103, v191, v170
        v_dual_fmac_f32 v112, v184, v172 :: v_dual_fmac_f32 v121, v185, v173
        v_dual_fmac_f32 v120, v184, v173 :: v_dual_fmac_f32 v113, v185, v172
        v_dual_fmac_f32 v114, v186, v172 :: v_dual_fmac_f32 v123, v187, v173
        v_dual_fmac_f32 v122, v186, v173 :: v_dual_fmac_f32 v115, v187, v172
        v_dual_fmac_f32 v116, v188, v172 :: v_dual_fmac_f32 v125, v189, v173
        v_dual_fmac_f32 v124, v188, v173 :: v_dual_fmac_f32 v117, v189, v172
        v_dual_fmac_f32 v118, v190, v172 :: v_dual_fmac_f32 v127, v191, v173
        v_dual_fmac_f32 v126, v190, v173 :: v_dual_fmac_f32 v119, v191, v172
        v_dual_fmac_f32 v128, v184, v174 :: v_dual_fmac_f32 v137, v185, v175
        v_dual_fmac_f32 v136, v184, v175 :: v_dual_fmac_f32 v129, v185, v174
        v_dual_fmac_f32 v130, v186, v174 :: v_dual_fmac_f32 v139, v187, v175
        v_dual_fmac_f32 v138, v186, v175 :: v_dual_fmac_f32 v131, v187, v174
        v_dual_fmac_f32 v132, v188, v174 :: v_dual_fmac_f32 v141, v189, v175
        v_dual_fmac_f32 v140, v188, v175 :: v_dual_fmac_f32 v133, v189, v174
        v_dual_fmac_f32 v134, v190, v174 :: v_dual_fmac_f32 v143, v191, v175
        v_dual_fmac_f32 v142, v190, v175 :: v_dual_fmac_f32 v135, v191, v174
        global_load_dword v160, v1, s[36:37] offset:896
        global_load_dword v161, v1, s[38:39] offset:896
        global_load_dword v162, v1, s[40:41] offset:896
        global_load_dword v163, v1, s[42:43] offset:896
        global_load_dword v164, v1, s[44:45] offset:896
        global_load_dword v165, v1, s[46:47] offset:896
        global_load_dword v166, v1, s[48:49] offset:896
        global_load_dword v167, v1, s[50:51] offset:896
        global_load_dword v168, v1, s[52:53] offset:896
        global_load_dword v169, v1, s[54:55] offset:896
        global_load_dword v170, v1, s[56:57] offset:896
        global_load_dword v171, v1, s[58:59] offset:896
        global_load_dword v172, v1, s[60:61] offset:896
        global_load_dword v173, v1, s[62:63] offset:896
        global_load_dword v174, v1, s[64:65] offset:896
        global_load_dword v175, v1, s[66:67] offset:896
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v192, v144 :: v_dual_fmac_f32 v25, v193, v145
        v_dual_fmac_f32 v24, v192, v145 :: v_dual_fmac_f32 v17, v193, v144
        v_dual_fmac_f32 v18, v194, v144 :: v_dual_fmac_f32 v27, v195, v145
        v_dual_fmac_f32 v26, v194, v145 :: v_dual_fmac_f32 v19, v195, v144
        v_dual_fmac_f32 v20, v196, v144 :: v_dual_fmac_f32 v29, v197, v145
        v_dual_fmac_f32 v28, v196, v145 :: v_dual_fmac_f32 v21, v197, v144
        v_dual_fmac_f32 v22, v198, v144 :: v_dual_fmac_f32 v31, v199, v145
        v_dual_fmac_f32 v30, v198, v145 :: v_dual_fmac_f32 v23, v199, v144
        v_dual_fmac_f32 v32, v192, v146 :: v_dual_fmac_f32 v41, v193, v147
        v_dual_fmac_f32 v40, v192, v147 :: v_dual_fmac_f32 v33, v193, v146
        v_dual_fmac_f32 v34, v194, v146 :: v_dual_fmac_f32 v43, v195, v147
        v_dual_fmac_f32 v42, v194, v147 :: v_dual_fmac_f32 v35, v195, v146
        v_dual_fmac_f32 v36, v196, v146 :: v_dual_fmac_f32 v45, v197, v147
        v_dual_fmac_f32 v44, v196, v147 :: v_dual_fmac_f32 v37, v197, v146
        v_dual_fmac_f32 v38, v198, v146 :: v_dual_fmac_f32 v47, v199, v147
        v_dual_fmac_f32 v46, v198, v147 :: v_dual_fmac_f32 v39, v199, v146
        v_dual_fmac_f32 v48, v192, v148 :: v_dual_fmac_f32 v57, v193, v149
        v_dual_fmac_f32 v56, v192, v149 :: v_dual_fmac_f32 v49, v193, v148
        v_dual_fmac_f32 v50, v194, v148 :: v_dual_fmac_f32 v59, v195, v149
        v_dual_fmac_f32 v58, v194, v149 :: v_dual_fmac_f32 v51, v195, v148
        v_dual_fmac_f32 v52, v196, v148 :: v_dual_fmac_f32 v61, v197, v149
        v_dual_fmac_f32 v60, v196, v149 :: v_dual_fmac_f32 v53, v197, v148
        v_dual_fmac_f32 v54, v198, v148 :: v_dual_fmac_f32 v63, v199, v149
        v_dual_fmac_f32 v62, v198, v149 :: v_dual_fmac_f32 v55, v199, v148
        v_dual_fmac_f32 v64, v192, v150 :: v_dual_fmac_f32 v73, v193, v151
        v_dual_fmac_f32 v72, v192, v151 :: v_dual_fmac_f32 v65, v193, v150
        v_dual_fmac_f32 v66, v194, v150 :: v_dual_fmac_f32 v75, v195, v151
        v_dual_fmac_f32 v74, v194, v151 :: v_dual_fmac_f32 v67, v195, v150
        v_dual_fmac_f32 v68, v196, v150 :: v_dual_fmac_f32 v77, v197, v151
        v_dual_fmac_f32 v76, v196, v151 :: v_dual_fmac_f32 v69, v197, v150
        v_dual_fmac_f32 v70, v198, v150 :: v_dual_fmac_f32 v79, v199, v151
        v_dual_fmac_f32 v78, v198, v151 :: v_dual_fmac_f32 v71, v199, v150
        v_dual_fmac_f32 v80, v192, v152 :: v_dual_fmac_f32 v89, v193, v153
        v_dual_fmac_f32 v88, v192, v153 :: v_dual_fmac_f32 v81, v193, v152
        v_dual_fmac_f32 v82, v194, v152 :: v_dual_fmac_f32 v91, v195, v153
        v_dual_fmac_f32 v90, v194, v153 :: v_dual_fmac_f32 v83, v195, v152
        v_dual_fmac_f32 v84, v196, v152 :: v_dual_fmac_f32 v93, v197, v153
        v_dual_fmac_f32 v92, v196, v153 :: v_dual_fmac_f32 v85, v197, v152
        v_dual_fmac_f32 v86, v198, v152 :: v_dual_fmac_f32 v95, v199, v153
        v_dual_fmac_f32 v94, v198, v153 :: v_dual_fmac_f32 v87, v199, v152
        v_dual_fmac_f32 v96, v192, v154 :: v_dual_fmac_f32 v105, v193, v155
        v_dual_fmac_f32 v104, v192, v155 :: v_dual_fmac_f32 v97, v193, v154
        v_dual_fmac_f32 v98, v194, v154 :: v_dual_fmac_f32 v107, v195, v155
        v_dual_fmac_f32 v106, v194, v155 :: v_dual_fmac_f32 v99, v195, v154
        v_dual_fmac_f32 v100, v196, v154 :: v_dual_fmac_f32 v109, v197, v155
        v_dual_fmac_f32 v108, v196, v155 :: v_dual_fmac_f32 v101, v197, v154
        v_dual_fmac_f32 v102, v198, v154 :: v_dual_fmac_f32 v111, v199, v155
        v_dual_fmac_f32 v110, v198, v155 :: v_dual_fmac_f32 v103, v199, v154
        v_dual_fmac_f32 v112, v192, v156 :: v_dual_fmac_f32 v121, v193, v157
        v_dual_fmac_f32 v120, v192, v157 :: v_dual_fmac_f32 v113, v193, v156
        v_dual_fmac_f32 v114, v194, v156 :: v_dual_fmac_f32 v123, v195, v157
        v_dual_fmac_f32 v122, v194, v157 :: v_dual_fmac_f32 v115, v195, v156
        v_dual_fmac_f32 v116, v196, v156 :: v_dual_fmac_f32 v125, v197, v157
        v_dual_fmac_f32 v124, v196, v157 :: v_dual_fmac_f32 v117, v197, v156
        v_dual_fmac_f32 v118, v198, v156 :: v_dual_fmac_f32 v127, v199, v157
        v_dual_fmac_f32 v126, v198, v157 :: v_dual_fmac_f32 v119, v199, v156
        v_dual_fmac_f32 v128, v192, v158 :: v_dual_fmac_f32 v137, v193, v159
        v_dual_fmac_f32 v136, v192, v159 :: v_dual_fmac_f32 v129, v193, v158
        v_dual_fmac_f32 v130, v194, v158 :: v_dual_fmac_f32 v139, v195, v159
        v_dual_fmac_f32 v138, v194, v159 :: v_dual_fmac_f32 v131, v195, v158
        v_dual_fmac_f32 v132, v196, v158 :: v_dual_fmac_f32 v141, v197, v159
        v_dual_fmac_f32 v140, v196, v159 :: v_dual_fmac_f32 v133, v197, v158
        v_dual_fmac_f32 v134, v198, v158 :: v_dual_fmac_f32 v143, v199, v159
        v_dual_fmac_f32 v142, v198, v159 :: v_dual_fmac_f32 v135, v199, v158
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v200, v160 :: v_dual_fmac_f32 v25, v201, v161
        v_dual_fmac_f32 v24, v200, v161 :: v_dual_fmac_f32 v17, v201, v160
        v_dual_fmac_f32 v18, v202, v160 :: v_dual_fmac_f32 v27, v203, v161
        v_dual_fmac_f32 v26, v202, v161 :: v_dual_fmac_f32 v19, v203, v160
        v_dual_fmac_f32 v20, v204, v160 :: v_dual_fmac_f32 v29, v205, v161
        v_dual_fmac_f32 v28, v204, v161 :: v_dual_fmac_f32 v21, v205, v160
        v_dual_fmac_f32 v22, v206, v160 :: v_dual_fmac_f32 v31, v207, v161
        v_dual_fmac_f32 v30, v206, v161 :: v_dual_fmac_f32 v23, v207, v160
        v_dual_fmac_f32 v32, v200, v162 :: v_dual_fmac_f32 v41, v201, v163
        v_dual_fmac_f32 v40, v200, v163 :: v_dual_fmac_f32 v33, v201, v162
        v_dual_fmac_f32 v34, v202, v162 :: v_dual_fmac_f32 v43, v203, v163
        v_dual_fmac_f32 v42, v202, v163 :: v_dual_fmac_f32 v35, v203, v162
        v_dual_fmac_f32 v36, v204, v162 :: v_dual_fmac_f32 v45, v205, v163
        v_dual_fmac_f32 v44, v204, v163 :: v_dual_fmac_f32 v37, v205, v162
        v_dual_fmac_f32 v38, v206, v162 :: v_dual_fmac_f32 v47, v207, v163
        v_dual_fmac_f32 v46, v206, v163 :: v_dual_fmac_f32 v39, v207, v162
        v_dual_fmac_f32 v48, v200, v164 :: v_dual_fmac_f32 v57, v201, v165
        v_dual_fmac_f32 v56, v200, v165 :: v_dual_fmac_f32 v49, v201, v164
        v_dual_fmac_f32 v50, v202, v164 :: v_dual_fmac_f32 v59, v203, v165
        v_dual_fmac_f32 v58, v202, v165 :: v_dual_fmac_f32 v51, v203, v164
        v_dual_fmac_f32 v52, v204, v164 :: v_dual_fmac_f32 v61, v205, v165
        v_dual_fmac_f32 v60, v204, v165 :: v_dual_fmac_f32 v53, v205, v164
        v_dual_fmac_f32 v54, v206, v164 :: v_dual_fmac_f32 v63, v207, v165
        v_dual_fmac_f32 v62, v206, v165 :: v_dual_fmac_f32 v55, v207, v164
        v_dual_fmac_f32 v64, v200, v166 :: v_dual_fmac_f32 v73, v201, v167
        v_dual_fmac_f32 v72, v200, v167 :: v_dual_fmac_f32 v65, v201, v166
        v_dual_fmac_f32 v66, v202, v166 :: v_dual_fmac_f32 v75, v203, v167
        v_dual_fmac_f32 v74, v202, v167 :: v_dual_fmac_f32 v67, v203, v166
        v_dual_fmac_f32 v68, v204, v166 :: v_dual_fmac_f32 v77, v205, v167
        v_dual_fmac_f32 v76, v204, v167 :: v_dual_fmac_f32 v69, v205, v166
        v_dual_fmac_f32 v70, v206, v166 :: v_dual_fmac_f32 v79, v207, v167
        v_dual_fmac_f32 v78, v206, v167 :: v_dual_fmac_f32 v71, v207, v166
        v_dual_fmac_f32 v80, v200, v168 :: v_dual_fmac_f32 v89, v201, v169
        v_dual_fmac_f32 v88, v200, v169 :: v_dual_fmac_f32 v81, v201, v168
        v_dual_fmac_f32 v82, v202, v168 :: v_dual_fmac_f32 v91, v203, v169
        v_dual_fmac_f32 v90, v202, v169 :: v_dual_fmac_f32 v83, v203, v168
        v_dual_fmac_f32 v84, v204, v168 :: v_dual_fmac_f32 v93, v205, v169
        v_dual_fmac_f32 v92, v204, v169 :: v_dual_fmac_f32 v85, v205, v168
        v_dual_fmac_f32 v86, v206, v168 :: v_dual_fmac_f32 v95, v207, v169
        v_dual_fmac_f32 v94, v206, v169 :: v_dual_fmac_f32 v87, v207, v168
        v_dual_fmac_f32 v96, v200, v170 :: v_dual_fmac_f32 v105, v201, v171
        v_dual_fmac_f32 v104, v200, v171 :: v_dual_fmac_f32 v97, v201, v170
        v_dual_fmac_f32 v98, v202, v170 :: v_dual_fmac_f32 v107, v203, v171
        v_dual_fmac_f32 v106, v202, v171 :: v_dual_fmac_f32 v99, v203, v170
        v_dual_fmac_f32 v100, v204, v170 :: v_dual_fmac_f32 v109, v205, v171
        v_dual_fmac_f32 v108, v204, v171 :: v_dual_fmac_f32 v101, v205, v170
        v_dual_fmac_f32 v102, v206, v170 :: v_dual_fmac_f32 v111, v207, v171
        v_dual_fmac_f32 v110, v206, v171 :: v_dual_fmac_f32 v103, v207, v170
        v_dual_fmac_f32 v112, v200, v172 :: v_dual_fmac_f32 v121, v201, v173
        v_dual_fmac_f32 v120, v200, v173 :: v_dual_fmac_f32 v113, v201, v172
        v_dual_fmac_f32 v114, v202, v172 :: v_dual_fmac_f32 v123, v203, v173
        v_dual_fmac_f32 v122, v202, v173 :: v_dual_fmac_f32 v115, v203, v172
        v_dual_fmac_f32 v116, v204, v172 :: v_dual_fmac_f32 v125, v205, v173
        v_dual_fmac_f32 v124, v204, v173 :: v_dual_fmac_f32 v117, v205, v172
        v_dual_fmac_f32 v118, v206, v172 :: v_dual_fmac_f32 v127, v207, v173
        v_dual_fmac_f32 v126, v206, v173 :: v_dual_fmac_f32 v119, v207, v172
        v_dual_fmac_f32 v128, v200, v174 :: v_dual_fmac_f32 v137, v201, v175
        v_dual_fmac_f32 v136, v200, v175 :: v_dual_fmac_f32 v129, v201, v174
        v_dual_fmac_f32 v130, v202, v174 :: v_dual_fmac_f32 v139, v203, v175
        v_dual_fmac_f32 v138, v202, v175 :: v_dual_fmac_f32 v131, v203, v174
        v_dual_fmac_f32 v132, v204, v174 :: v_dual_fmac_f32 v141, v205, v175
        v_dual_fmac_f32 v140, v204, v175 :: v_dual_fmac_f32 v133, v205, v174
        v_dual_fmac_f32 v134, v206, v174 :: v_dual_fmac_f32 v143, v207, v175
        v_dual_fmac_f32 v142, v206, v175 :: v_dual_fmac_f32 v135, v207, v174
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 1024, v2
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn0x16
        s_branch .Lreduce16
.Ltype30x16:
        s_mul_i32 s96, s10, 512
        s_mul_i32 s98, s96, s99
        s_add_u32 s68, s4, s98
        s_addc_u32 s69, s5, 0
        s_add_u32 s70, s68, s96
        s_addc_u32 s71, s69, 0
        s_add_u32 s72, s70, s96
        s_addc_u32 s73, s71, 0
        s_add_u32 s74, s72, s96
        s_addc_u32 s75, s73, 0
        s_lshl_b32 s98, s96, 2
        s_cmp_gt_u32 s97, 4
        s_cselect_b32 s98, s98, 0
        s_add_u32 s76, s68, s98
        s_addc_u32 s77, s69, 0
        s_add_u32 s78, s76, s96
        s_addc_u32 s79, s77, 0
        s_add_u32 s80, s78, s96
        s_addc_u32 s81, s79, 0
        s_add_u32 s82, s80, s96
        s_addc_u32 s83, s81, 0
        v_lshlrev_b32 v2, 1, v0
.Lturn30x16:
        global_load_ushort v176, v2, s[68:69]
        global_load_ushort v177, v2, s[70:71]
        global_load_ushort v178, v2, s[72:73]
        global_load_ushort v179, v2, s[74:75]
        global_load_ushort v180, v2, s[76:77]
        global_load_ushort v181, v2, s[78:79]
        global_load_ushort v182, v2, s[80:81]
        global_load_ushort v183, v2, s[82:83]
        global_load_dword v144, v1, s[36:37]
        global_load_dword v145, v1, s[38:39]
        global_load_dword v146, v1, s[40:41]
        global_load_dword v147, v1, s[42:43]
        global_load_dword v148, v1, s[44:45]
        global_load_dword v149, v1, s[46:47]
        global_load_dword v150, v1, s[48:49]
        global_load_dword v151, v1, s[50:51]
        global_load_dword v152, v1, s[52:53]
        global_load_dword v153, v1, s[54:55]
        global_load_dword v154, v1, s[56:57]
        global_load_dword v155, v1, s[58:59]
        global_load_dword v156, v1, s[60:61]
        global_load_dword v157, v1, s[62:63]
        global_load_dword v158, v1, s[64:65]
        global_load_dword v159, v1, s[66:67]
        global_load_ushort v184, v2, s[68:69] offset:64
        global_load_ushort v185, v2, s[70:71] offset:64
        global_load_ushort v186, v2, s[72:73] offset:64
        global_load_ushort v187, v2, s[74:75] offset:64
        global_load_ushort v188, v2, s[76:77] offset:64
        global_load_ushort v189, v2, s[78:79] offset:64
        global_load_ushort v190, v2, s[80:81] offset:64
        global_load_ushort v191, v2, s[82:83] offset:64
        global_load_dword v160, v1, s[36:37] offset:128
        global_load_dword v161, v1, s[38:39] offset:128
        global_load_dword v162, v1, s[40:41] offset:128
        global_load_dword v163, v1, s[42:43] offset:128
        global_load_dword v164, v1, s[44:45] offset:128
        global_load_dword v165, v1, s[46:47] offset:128
        global_load_dword v166, v1, s[48:49] offset:128
        global_load_dword v167, v1, s[50:51] offset:128
        global_load_dword v168, v1, s[52:53] offset:128
        global_load_dword v169, v1, s[54:55] offset:128
        global_load_dword v170, v1, s[56:57] offset:128
        global_load_dword v171, v1, s[58:59] offset:128
        global_load_dword v172, v1, s[60:61] offset:128
        global_load_dword v173, v1, s[62:63] offset:128
        global_load_dword v174, v1, s[64:65] offset:128
        global_load_dword v175, v1, s[66:67] offset:128
        global_load_ushort v192, v2, s[68:69] offset:128
        global_load_ushort v193, v2, s[70:71] offset:128
        global_load_ushort v194, v2, s[72:73] offset:128
        global_load_ushort v195, v2, s[74:75] offset:128
        global_load_ushort v196, v2, s[76:77] offset:128
        global_load_ushort v197, v2, s[78:79] offset:128
        global_load_ushort v198, v2, s[80:81] offset:128
        global_load_ushort v199, v2, s[82:83] offset:128
        global_load_ushort v200, v2, s[68:69] offset:192
        global_load_ushort v201, v2, s[70:71] offset:192
        global_load_ushort v202, v2, s[72:73] offset:192
        global_load_ushort v203, v2, s[74:75] offset:192
        global_load_ushort v204, v2, s[76:77] offset:192
        global_load_ushort v205, v2, s[78:79] offset:192
        global_load_ushort v206, v2, s[80:81] offset:192
        global_load_ushort v207, v2, s[82:83] offset:192
        s_wait_loadcnt 0x38
        v_lshlrev_b32 v176, 16, v176
        v_lshlrev_b32 v177, 16, v177
        v_lshlrev_b32 v178, 16, v178
        v_lshlrev_b32 v179, 16, v179
        v_lshlrev_b32 v180, 16, v180
        v_lshlrev_b32 v181, 16, v181
        v_lshlrev_b32 v182, 16, v182
        v_lshlrev_b32 v183, 16, v183
        s_wait_loadcnt 0x28
        v_dual_fmac_f32 v16, v176, v144 :: v_dual_fmac_f32 v25, v177, v145
        v_dual_fmac_f32 v24, v176, v145 :: v_dual_fmac_f32 v17, v177, v144
        v_dual_fmac_f32 v18, v178, v144 :: v_dual_fmac_f32 v27, v179, v145
        v_dual_fmac_f32 v26, v178, v145 :: v_dual_fmac_f32 v19, v179, v144
        v_dual_fmac_f32 v20, v180, v144 :: v_dual_fmac_f32 v29, v181, v145
        v_dual_fmac_f32 v28, v180, v145 :: v_dual_fmac_f32 v21, v181, v144
        v_dual_fmac_f32 v22, v182, v144 :: v_dual_fmac_f32 v31, v183, v145
        v_dual_fmac_f32 v30, v182, v145 :: v_dual_fmac_f32 v23, v183, v144
        v_dual_fmac_f32 v32, v176, v146 :: v_dual_fmac_f32 v41, v177, v147
        v_dual_fmac_f32 v40, v176, v147 :: v_dual_fmac_f32 v33, v177, v146
        v_dual_fmac_f32 v34, v178, v146 :: v_dual_fmac_f32 v43, v179, v147
        v_dual_fmac_f32 v42, v178, v147 :: v_dual_fmac_f32 v35, v179, v146
        v_dual_fmac_f32 v36, v180, v146 :: v_dual_fmac_f32 v45, v181, v147
        v_dual_fmac_f32 v44, v180, v147 :: v_dual_fmac_f32 v37, v181, v146
        v_dual_fmac_f32 v38, v182, v146 :: v_dual_fmac_f32 v47, v183, v147
        v_dual_fmac_f32 v46, v182, v147 :: v_dual_fmac_f32 v39, v183, v146
        v_dual_fmac_f32 v48, v176, v148 :: v_dual_fmac_f32 v57, v177, v149
        v_dual_fmac_f32 v56, v176, v149 :: v_dual_fmac_f32 v49, v177, v148
        v_dual_fmac_f32 v50, v178, v148 :: v_dual_fmac_f32 v59, v179, v149
        v_dual_fmac_f32 v58, v178, v149 :: v_dual_fmac_f32 v51, v179, v148
        v_dual_fmac_f32 v52, v180, v148 :: v_dual_fmac_f32 v61, v181, v149
        v_dual_fmac_f32 v60, v180, v149 :: v_dual_fmac_f32 v53, v181, v148
        v_dual_fmac_f32 v54, v182, v148 :: v_dual_fmac_f32 v63, v183, v149
        v_dual_fmac_f32 v62, v182, v149 :: v_dual_fmac_f32 v55, v183, v148
        v_dual_fmac_f32 v64, v176, v150 :: v_dual_fmac_f32 v73, v177, v151
        v_dual_fmac_f32 v72, v176, v151 :: v_dual_fmac_f32 v65, v177, v150
        v_dual_fmac_f32 v66, v178, v150 :: v_dual_fmac_f32 v75, v179, v151
        v_dual_fmac_f32 v74, v178, v151 :: v_dual_fmac_f32 v67, v179, v150
        v_dual_fmac_f32 v68, v180, v150 :: v_dual_fmac_f32 v77, v181, v151
        v_dual_fmac_f32 v76, v180, v151 :: v_dual_fmac_f32 v69, v181, v150
        v_dual_fmac_f32 v70, v182, v150 :: v_dual_fmac_f32 v79, v183, v151
        v_dual_fmac_f32 v78, v182, v151 :: v_dual_fmac_f32 v71, v183, v150
        v_dual_fmac_f32 v80, v176, v152 :: v_dual_fmac_f32 v89, v177, v153
        v_dual_fmac_f32 v88, v176, v153 :: v_dual_fmac_f32 v81, v177, v152
        v_dual_fmac_f32 v82, v178, v152 :: v_dual_fmac_f32 v91, v179, v153
        v_dual_fmac_f32 v90, v178, v153 :: v_dual_fmac_f32 v83, v179, v152
        v_dual_fmac_f32 v84, v180, v152 :: v_dual_fmac_f32 v93, v181, v153
        v_dual_fmac_f32 v92, v180, v153 :: v_dual_fmac_f32 v85, v181, v152
        v_dual_fmac_f32 v86, v182, v152 :: v_dual_fmac_f32 v95, v183, v153
        v_dual_fmac_f32 v94, v182, v153 :: v_dual_fmac_f32 v87, v183, v152
        v_dual_fmac_f32 v96, v176, v154 :: v_dual_fmac_f32 v105, v177, v155
        v_dual_fmac_f32 v104, v176, v155 :: v_dual_fmac_f32 v97, v177, v154
        v_dual_fmac_f32 v98, v178, v154 :: v_dual_fmac_f32 v107, v179, v155
        v_dual_fmac_f32 v106, v178, v155 :: v_dual_fmac_f32 v99, v179, v154
        v_dual_fmac_f32 v100, v180, v154 :: v_dual_fmac_f32 v109, v181, v155
        v_dual_fmac_f32 v108, v180, v155 :: v_dual_fmac_f32 v101, v181, v154
        v_dual_fmac_f32 v102, v182, v154 :: v_dual_fmac_f32 v111, v183, v155
        v_dual_fmac_f32 v110, v182, v155 :: v_dual_fmac_f32 v103, v183, v154
        v_dual_fmac_f32 v112, v176, v156 :: v_dual_fmac_f32 v121, v177, v157
        v_dual_fmac_f32 v120, v176, v157 :: v_dual_fmac_f32 v113, v177, v156
        v_dual_fmac_f32 v114, v178, v156 :: v_dual_fmac_f32 v123, v179, v157
        v_dual_fmac_f32 v122, v178, v157 :: v_dual_fmac_f32 v115, v179, v156
        v_dual_fmac_f32 v116, v180, v156 :: v_dual_fmac_f32 v125, v181, v157
        v_dual_fmac_f32 v124, v180, v157 :: v_dual_fmac_f32 v117, v181, v156
        v_dual_fmac_f32 v118, v182, v156 :: v_dual_fmac_f32 v127, v183, v157
        v_dual_fmac_f32 v126, v182, v157 :: v_dual_fmac_f32 v119, v183, v156
        v_dual_fmac_f32 v128, v176, v158 :: v_dual_fmac_f32 v137, v177, v159
        v_dual_fmac_f32 v136, v176, v159 :: v_dual_fmac_f32 v129, v177, v158
        v_dual_fmac_f32 v130, v178, v158 :: v_dual_fmac_f32 v139, v179, v159
        v_dual_fmac_f32 v138, v178, v159 :: v_dual_fmac_f32 v131, v179, v158
        v_dual_fmac_f32 v132, v180, v158 :: v_dual_fmac_f32 v141, v181, v159
        v_dual_fmac_f32 v140, v180, v159 :: v_dual_fmac_f32 v133, v181, v158
        v_dual_fmac_f32 v134, v182, v158 :: v_dual_fmac_f32 v143, v183, v159
        v_dual_fmac_f32 v142, v182, v159 :: v_dual_fmac_f32 v135, v183, v158
        global_load_dword v144, v1, s[36:37] offset:256
        global_load_dword v145, v1, s[38:39] offset:256
        global_load_dword v146, v1, s[40:41] offset:256
        global_load_dword v147, v1, s[42:43] offset:256
        global_load_dword v148, v1, s[44:45] offset:256
        global_load_dword v149, v1, s[46:47] offset:256
        global_load_dword v150, v1, s[48:49] offset:256
        global_load_dword v151, v1, s[50:51] offset:256
        global_load_dword v152, v1, s[52:53] offset:256
        global_load_dword v153, v1, s[54:55] offset:256
        global_load_dword v154, v1, s[56:57] offset:256
        global_load_dword v155, v1, s[58:59] offset:256
        global_load_dword v156, v1, s[60:61] offset:256
        global_load_dword v157, v1, s[62:63] offset:256
        global_load_dword v158, v1, s[64:65] offset:256
        global_load_dword v159, v1, s[66:67] offset:256
        global_load_ushort v176, v2, s[68:69] offset:256
        global_load_ushort v177, v2, s[70:71] offset:256
        global_load_ushort v178, v2, s[72:73] offset:256
        global_load_ushort v179, v2, s[74:75] offset:256
        global_load_ushort v180, v2, s[76:77] offset:256
        global_load_ushort v181, v2, s[78:79] offset:256
        global_load_ushort v182, v2, s[80:81] offset:256
        global_load_ushort v183, v2, s[82:83] offset:256
        s_wait_loadcnt 0x38
        v_lshlrev_b32 v184, 16, v184
        v_lshlrev_b32 v185, 16, v185
        v_lshlrev_b32 v186, 16, v186
        v_lshlrev_b32 v187, 16, v187
        v_lshlrev_b32 v188, 16, v188
        v_lshlrev_b32 v189, 16, v189
        v_lshlrev_b32 v190, 16, v190
        v_lshlrev_b32 v191, 16, v191
        s_wait_loadcnt 0x28
        v_dual_fmac_f32 v16, v184, v160 :: v_dual_fmac_f32 v25, v185, v161
        v_dual_fmac_f32 v24, v184, v161 :: v_dual_fmac_f32 v17, v185, v160
        v_dual_fmac_f32 v18, v186, v160 :: v_dual_fmac_f32 v27, v187, v161
        v_dual_fmac_f32 v26, v186, v161 :: v_dual_fmac_f32 v19, v187, v160
        v_dual_fmac_f32 v20, v188, v160 :: v_dual_fmac_f32 v29, v189, v161
        v_dual_fmac_f32 v28, v188, v161 :: v_dual_fmac_f32 v21, v189, v160
        v_dual_fmac_f32 v22, v190, v160 :: v_dual_fmac_f32 v31, v191, v161
        v_dual_fmac_f32 v30, v190, v161 :: v_dual_fmac_f32 v23, v191, v160
        v_dual_fmac_f32 v32, v184, v162 :: v_dual_fmac_f32 v41, v185, v163
        v_dual_fmac_f32 v40, v184, v163 :: v_dual_fmac_f32 v33, v185, v162
        v_dual_fmac_f32 v34, v186, v162 :: v_dual_fmac_f32 v43, v187, v163
        v_dual_fmac_f32 v42, v186, v163 :: v_dual_fmac_f32 v35, v187, v162
        v_dual_fmac_f32 v36, v188, v162 :: v_dual_fmac_f32 v45, v189, v163
        v_dual_fmac_f32 v44, v188, v163 :: v_dual_fmac_f32 v37, v189, v162
        v_dual_fmac_f32 v38, v190, v162 :: v_dual_fmac_f32 v47, v191, v163
        v_dual_fmac_f32 v46, v190, v163 :: v_dual_fmac_f32 v39, v191, v162
        v_dual_fmac_f32 v48, v184, v164 :: v_dual_fmac_f32 v57, v185, v165
        v_dual_fmac_f32 v56, v184, v165 :: v_dual_fmac_f32 v49, v185, v164
        v_dual_fmac_f32 v50, v186, v164 :: v_dual_fmac_f32 v59, v187, v165
        v_dual_fmac_f32 v58, v186, v165 :: v_dual_fmac_f32 v51, v187, v164
        v_dual_fmac_f32 v52, v188, v164 :: v_dual_fmac_f32 v61, v189, v165
        v_dual_fmac_f32 v60, v188, v165 :: v_dual_fmac_f32 v53, v189, v164
        v_dual_fmac_f32 v54, v190, v164 :: v_dual_fmac_f32 v63, v191, v165
        v_dual_fmac_f32 v62, v190, v165 :: v_dual_fmac_f32 v55, v191, v164
        v_dual_fmac_f32 v64, v184, v166 :: v_dual_fmac_f32 v73, v185, v167
        v_dual_fmac_f32 v72, v184, v167 :: v_dual_fmac_f32 v65, v185, v166
        v_dual_fmac_f32 v66, v186, v166 :: v_dual_fmac_f32 v75, v187, v167
        v_dual_fmac_f32 v74, v186, v167 :: v_dual_fmac_f32 v67, v187, v166
        v_dual_fmac_f32 v68, v188, v166 :: v_dual_fmac_f32 v77, v189, v167
        v_dual_fmac_f32 v76, v188, v167 :: v_dual_fmac_f32 v69, v189, v166
        v_dual_fmac_f32 v70, v190, v166 :: v_dual_fmac_f32 v79, v191, v167
        v_dual_fmac_f32 v78, v190, v167 :: v_dual_fmac_f32 v71, v191, v166
        v_dual_fmac_f32 v80, v184, v168 :: v_dual_fmac_f32 v89, v185, v169
        v_dual_fmac_f32 v88, v184, v169 :: v_dual_fmac_f32 v81, v185, v168
        v_dual_fmac_f32 v82, v186, v168 :: v_dual_fmac_f32 v91, v187, v169
        v_dual_fmac_f32 v90, v186, v169 :: v_dual_fmac_f32 v83, v187, v168
        v_dual_fmac_f32 v84, v188, v168 :: v_dual_fmac_f32 v93, v189, v169
        v_dual_fmac_f32 v92, v188, v169 :: v_dual_fmac_f32 v85, v189, v168
        v_dual_fmac_f32 v86, v190, v168 :: v_dual_fmac_f32 v95, v191, v169
        v_dual_fmac_f32 v94, v190, v169 :: v_dual_fmac_f32 v87, v191, v168
        v_dual_fmac_f32 v96, v184, v170 :: v_dual_fmac_f32 v105, v185, v171
        v_dual_fmac_f32 v104, v184, v171 :: v_dual_fmac_f32 v97, v185, v170
        v_dual_fmac_f32 v98, v186, v170 :: v_dual_fmac_f32 v107, v187, v171
        v_dual_fmac_f32 v106, v186, v171 :: v_dual_fmac_f32 v99, v187, v170
        v_dual_fmac_f32 v100, v188, v170 :: v_dual_fmac_f32 v109, v189, v171
        v_dual_fmac_f32 v108, v188, v171 :: v_dual_fmac_f32 v101, v189, v170
        v_dual_fmac_f32 v102, v190, v170 :: v_dual_fmac_f32 v111, v191, v171
        v_dual_fmac_f32 v110, v190, v171 :: v_dual_fmac_f32 v103, v191, v170
        v_dual_fmac_f32 v112, v184, v172 :: v_dual_fmac_f32 v121, v185, v173
        v_dual_fmac_f32 v120, v184, v173 :: v_dual_fmac_f32 v113, v185, v172
        v_dual_fmac_f32 v114, v186, v172 :: v_dual_fmac_f32 v123, v187, v173
        v_dual_fmac_f32 v122, v186, v173 :: v_dual_fmac_f32 v115, v187, v172
        v_dual_fmac_f32 v116, v188, v172 :: v_dual_fmac_f32 v125, v189, v173
        v_dual_fmac_f32 v124, v188, v173 :: v_dual_fmac_f32 v117, v189, v172
        v_dual_fmac_f32 v118, v190, v172 :: v_dual_fmac_f32 v127, v191, v173
        v_dual_fmac_f32 v126, v190, v173 :: v_dual_fmac_f32 v119, v191, v172
        v_dual_fmac_f32 v128, v184, v174 :: v_dual_fmac_f32 v137, v185, v175
        v_dual_fmac_f32 v136, v184, v175 :: v_dual_fmac_f32 v129, v185, v174
        v_dual_fmac_f32 v130, v186, v174 :: v_dual_fmac_f32 v139, v187, v175
        v_dual_fmac_f32 v138, v186, v175 :: v_dual_fmac_f32 v131, v187, v174
        v_dual_fmac_f32 v132, v188, v174 :: v_dual_fmac_f32 v141, v189, v175
        v_dual_fmac_f32 v140, v188, v175 :: v_dual_fmac_f32 v133, v189, v174
        v_dual_fmac_f32 v134, v190, v174 :: v_dual_fmac_f32 v143, v191, v175
        v_dual_fmac_f32 v142, v190, v175 :: v_dual_fmac_f32 v135, v191, v174
        global_load_dword v160, v1, s[36:37] offset:384
        global_load_dword v161, v1, s[38:39] offset:384
        global_load_dword v162, v1, s[40:41] offset:384
        global_load_dword v163, v1, s[42:43] offset:384
        global_load_dword v164, v1, s[44:45] offset:384
        global_load_dword v165, v1, s[46:47] offset:384
        global_load_dword v166, v1, s[48:49] offset:384
        global_load_dword v167, v1, s[50:51] offset:384
        global_load_dword v168, v1, s[52:53] offset:384
        global_load_dword v169, v1, s[54:55] offset:384
        global_load_dword v170, v1, s[56:57] offset:384
        global_load_dword v171, v1, s[58:59] offset:384
        global_load_dword v172, v1, s[60:61] offset:384
        global_load_dword v173, v1, s[62:63] offset:384
        global_load_dword v174, v1, s[64:65] offset:384
        global_load_dword v175, v1, s[66:67] offset:384
        global_load_ushort v184, v2, s[68:69] offset:320
        global_load_ushort v185, v2, s[70:71] offset:320
        global_load_ushort v186, v2, s[72:73] offset:320
        global_load_ushort v187, v2, s[74:75] offset:320
        global_load_ushort v188, v2, s[76:77] offset:320
        global_load_ushort v189, v2, s[78:79] offset:320
        global_load_ushort v190, v2, s[80:81] offset:320
        global_load_ushort v191, v2, s[82:83] offset:320
        s_wait_loadcnt 0x38
        v_lshlrev_b32 v192, 16, v192
        v_lshlrev_b32 v193, 16, v193
        v_lshlrev_b32 v194, 16, v194
        v_lshlrev_b32 v195, 16, v195
        v_lshlrev_b32 v196, 16, v196
        v_lshlrev_b32 v197, 16, v197
        v_lshlrev_b32 v198, 16, v198
        v_lshlrev_b32 v199, 16, v199
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v192, v144 :: v_dual_fmac_f32 v25, v193, v145
        v_dual_fmac_f32 v24, v192, v145 :: v_dual_fmac_f32 v17, v193, v144
        v_dual_fmac_f32 v18, v194, v144 :: v_dual_fmac_f32 v27, v195, v145
        v_dual_fmac_f32 v26, v194, v145 :: v_dual_fmac_f32 v19, v195, v144
        v_dual_fmac_f32 v20, v196, v144 :: v_dual_fmac_f32 v29, v197, v145
        v_dual_fmac_f32 v28, v196, v145 :: v_dual_fmac_f32 v21, v197, v144
        v_dual_fmac_f32 v22, v198, v144 :: v_dual_fmac_f32 v31, v199, v145
        v_dual_fmac_f32 v30, v198, v145 :: v_dual_fmac_f32 v23, v199, v144
        v_dual_fmac_f32 v32, v192, v146 :: v_dual_fmac_f32 v41, v193, v147
        v_dual_fmac_f32 v40, v192, v147 :: v_dual_fmac_f32 v33, v193, v146
        v_dual_fmac_f32 v34, v194, v146 :: v_dual_fmac_f32 v43, v195, v147
        v_dual_fmac_f32 v42, v194, v147 :: v_dual_fmac_f32 v35, v195, v146
        v_dual_fmac_f32 v36, v196, v146 :: v_dual_fmac_f32 v45, v197, v147
        v_dual_fmac_f32 v44, v196, v147 :: v_dual_fmac_f32 v37, v197, v146
        v_dual_fmac_f32 v38, v198, v146 :: v_dual_fmac_f32 v47, v199, v147
        v_dual_fmac_f32 v46, v198, v147 :: v_dual_fmac_f32 v39, v199, v146
        v_dual_fmac_f32 v48, v192, v148 :: v_dual_fmac_f32 v57, v193, v149
        v_dual_fmac_f32 v56, v192, v149 :: v_dual_fmac_f32 v49, v193, v148
        v_dual_fmac_f32 v50, v194, v148 :: v_dual_fmac_f32 v59, v195, v149
        v_dual_fmac_f32 v58, v194, v149 :: v_dual_fmac_f32 v51, v195, v148
        v_dual_fmac_f32 v52, v196, v148 :: v_dual_fmac_f32 v61, v197, v149
        v_dual_fmac_f32 v60, v196, v149 :: v_dual_fmac_f32 v53, v197, v148
        v_dual_fmac_f32 v54, v198, v148 :: v_dual_fmac_f32 v63, v199, v149
        v_dual_fmac_f32 v62, v198, v149 :: v_dual_fmac_f32 v55, v199, v148
        v_dual_fmac_f32 v64, v192, v150 :: v_dual_fmac_f32 v73, v193, v151
        v_dual_fmac_f32 v72, v192, v151 :: v_dual_fmac_f32 v65, v193, v150
        v_dual_fmac_f32 v66, v194, v150 :: v_dual_fmac_f32 v75, v195, v151
        v_dual_fmac_f32 v74, v194, v151 :: v_dual_fmac_f32 v67, v195, v150
        v_dual_fmac_f32 v68, v196, v150 :: v_dual_fmac_f32 v77, v197, v151
        v_dual_fmac_f32 v76, v196, v151 :: v_dual_fmac_f32 v69, v197, v150
        v_dual_fmac_f32 v70, v198, v150 :: v_dual_fmac_f32 v79, v199, v151
        v_dual_fmac_f32 v78, v198, v151 :: v_dual_fmac_f32 v71, v199, v150
        v_dual_fmac_f32 v80, v192, v152 :: v_dual_fmac_f32 v89, v193, v153
        v_dual_fmac_f32 v88, v192, v153 :: v_dual_fmac_f32 v81, v193, v152
        v_dual_fmac_f32 v82, v194, v152 :: v_dual_fmac_f32 v91, v195, v153
        v_dual_fmac_f32 v90, v194, v153 :: v_dual_fmac_f32 v83, v195, v152
        v_dual_fmac_f32 v84, v196, v152 :: v_dual_fmac_f32 v93, v197, v153
        v_dual_fmac_f32 v92, v196, v153 :: v_dual_fmac_f32 v85, v197, v152
        v_dual_fmac_f32 v86, v198, v152 :: v_dual_fmac_f32 v95, v199, v153
        v_dual_fmac_f32 v94, v198, v153 :: v_dual_fmac_f32 v87, v199, v152
        v_dual_fmac_f32 v96, v192, v154 :: v_dual_fmac_f32 v105, v193, v155
        v_dual_fmac_f32 v104, v192, v155 :: v_dual_fmac_f32 v97, v193, v154
        v_dual_fmac_f32 v98, v194, v154 :: v_dual_fmac_f32 v107, v195, v155
        v_dual_fmac_f32 v106, v194, v155 :: v_dual_fmac_f32 v99, v195, v154
        v_dual_fmac_f32 v100, v196, v154 :: v_dual_fmac_f32 v109, v197, v155
        v_dual_fmac_f32 v108, v196, v155 :: v_dual_fmac_f32 v101, v197, v154
        v_dual_fmac_f32 v102, v198, v154 :: v_dual_fmac_f32 v111, v199, v155
        v_dual_fmac_f32 v110, v198, v155 :: v_dual_fmac_f32 v103, v199, v154
        v_dual_fmac_f32 v112, v192, v156 :: v_dual_fmac_f32 v121, v193, v157
        v_dual_fmac_f32 v120, v192, v157 :: v_dual_fmac_f32 v113, v193, v156
        v_dual_fmac_f32 v114, v194, v156 :: v_dual_fmac_f32 v123, v195, v157
        v_dual_fmac_f32 v122, v194, v157 :: v_dual_fmac_f32 v115, v195, v156
        v_dual_fmac_f32 v116, v196, v156 :: v_dual_fmac_f32 v125, v197, v157
        v_dual_fmac_f32 v124, v196, v157 :: v_dual_fmac_f32 v117, v197, v156
        v_dual_fmac_f32 v118, v198, v156 :: v_dual_fmac_f32 v127, v199, v157
        v_dual_fmac_f32 v126, v198, v157 :: v_dual_fmac_f32 v119, v199, v156
        v_dual_fmac_f32 v128, v192, v158 :: v_dual_fmac_f32 v137, v193, v159
        v_dual_fmac_f32 v136, v192, v159 :: v_dual_fmac_f32 v129, v193, v158
        v_dual_fmac_f32 v130, v194, v158 :: v_dual_fmac_f32 v139, v195, v159
        v_dual_fmac_f32 v138, v194, v159 :: v_dual_fmac_f32 v131, v195, v158
        v_dual_fmac_f32 v132, v196, v158 :: v_dual_fmac_f32 v141, v197, v159
        v_dual_fmac_f32 v140, v196, v159 :: v_dual_fmac_f32 v133, v197, v158
        v_dual_fmac_f32 v134, v198, v158 :: v_dual_fmac_f32 v143, v199, v159
        v_dual_fmac_f32 v142, v198, v159 :: v_dual_fmac_f32 v135, v199, v158
        global_load_dword v144, v1, s[36:37] offset:512
        global_load_dword v145, v1, s[38:39] offset:512
        global_load_dword v146, v1, s[40:41] offset:512
        global_load_dword v147, v1, s[42:43] offset:512
        global_load_dword v148, v1, s[44:45] offset:512
        global_load_dword v149, v1, s[46:47] offset:512
        global_load_dword v150, v1, s[48:49] offset:512
        global_load_dword v151, v1, s[50:51] offset:512
        global_load_dword v152, v1, s[52:53] offset:512
        global_load_dword v153, v1, s[54:55] offset:512
        global_load_dword v154, v1, s[56:57] offset:512
        global_load_dword v155, v1, s[58:59] offset:512
        global_load_dword v156, v1, s[60:61] offset:512
        global_load_dword v157, v1, s[62:63] offset:512
        global_load_dword v158, v1, s[64:65] offset:512
        global_load_dword v159, v1, s[66:67] offset:512
        global_load_ushort v192, v2, s[68:69] offset:384
        global_load_ushort v193, v2, s[70:71] offset:384
        global_load_ushort v194, v2, s[72:73] offset:384
        global_load_ushort v195, v2, s[74:75] offset:384
        global_load_ushort v196, v2, s[76:77] offset:384
        global_load_ushort v197, v2, s[78:79] offset:384
        global_load_ushort v198, v2, s[80:81] offset:384
        global_load_ushort v199, v2, s[82:83] offset:384
        v_lshlrev_b32 v200, 16, v200
        v_lshlrev_b32 v201, 16, v201
        v_lshlrev_b32 v202, 16, v202
        v_lshlrev_b32 v203, 16, v203
        v_lshlrev_b32 v204, 16, v204
        v_lshlrev_b32 v205, 16, v205
        v_lshlrev_b32 v206, 16, v206
        v_lshlrev_b32 v207, 16, v207
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v200, v160 :: v_dual_fmac_f32 v25, v201, v161
        v_dual_fmac_f32 v24, v200, v161 :: v_dual_fmac_f32 v17, v201, v160
        v_dual_fmac_f32 v18, v202, v160 :: v_dual_fmac_f32 v27, v203, v161
        v_dual_fmac_f32 v26, v202, v161 :: v_dual_fmac_f32 v19, v203, v160
        v_dual_fmac_f32 v20, v204, v160 :: v_dual_fmac_f32 v29, v205, v161
        v_dual_fmac_f32 v28, v204, v161 :: v_dual_fmac_f32 v21, v205, v160
        v_dual_fmac_f32 v22, v206, v160 :: v_dual_fmac_f32 v31, v207, v161
        v_dual_fmac_f32 v30, v206, v161 :: v_dual_fmac_f32 v23, v207, v160
        v_dual_fmac_f32 v32, v200, v162 :: v_dual_fmac_f32 v41, v201, v163
        v_dual_fmac_f32 v40, v200, v163 :: v_dual_fmac_f32 v33, v201, v162
        v_dual_fmac_f32 v34, v202, v162 :: v_dual_fmac_f32 v43, v203, v163
        v_dual_fmac_f32 v42, v202, v163 :: v_dual_fmac_f32 v35, v203, v162
        v_dual_fmac_f32 v36, v204, v162 :: v_dual_fmac_f32 v45, v205, v163
        v_dual_fmac_f32 v44, v204, v163 :: v_dual_fmac_f32 v37, v205, v162
        v_dual_fmac_f32 v38, v206, v162 :: v_dual_fmac_f32 v47, v207, v163
        v_dual_fmac_f32 v46, v206, v163 :: v_dual_fmac_f32 v39, v207, v162
        v_dual_fmac_f32 v48, v200, v164 :: v_dual_fmac_f32 v57, v201, v165
        v_dual_fmac_f32 v56, v200, v165 :: v_dual_fmac_f32 v49, v201, v164
        v_dual_fmac_f32 v50, v202, v164 :: v_dual_fmac_f32 v59, v203, v165
        v_dual_fmac_f32 v58, v202, v165 :: v_dual_fmac_f32 v51, v203, v164
        v_dual_fmac_f32 v52, v204, v164 :: v_dual_fmac_f32 v61, v205, v165
        v_dual_fmac_f32 v60, v204, v165 :: v_dual_fmac_f32 v53, v205, v164
        v_dual_fmac_f32 v54, v206, v164 :: v_dual_fmac_f32 v63, v207, v165
        v_dual_fmac_f32 v62, v206, v165 :: v_dual_fmac_f32 v55, v207, v164
        v_dual_fmac_f32 v64, v200, v166 :: v_dual_fmac_f32 v73, v201, v167
        v_dual_fmac_f32 v72, v200, v167 :: v_dual_fmac_f32 v65, v201, v166
        v_dual_fmac_f32 v66, v202, v166 :: v_dual_fmac_f32 v75, v203, v167
        v_dual_fmac_f32 v74, v202, v167 :: v_dual_fmac_f32 v67, v203, v166
        v_dual_fmac_f32 v68, v204, v166 :: v_dual_fmac_f32 v77, v205, v167
        v_dual_fmac_f32 v76, v204, v167 :: v_dual_fmac_f32 v69, v205, v166
        v_dual_fmac_f32 v70, v206, v166 :: v_dual_fmac_f32 v79, v207, v167
        v_dual_fmac_f32 v78, v206, v167 :: v_dual_fmac_f32 v71, v207, v166
        v_dual_fmac_f32 v80, v200, v168 :: v_dual_fmac_f32 v89, v201, v169
        v_dual_fmac_f32 v88, v200, v169 :: v_dual_fmac_f32 v81, v201, v168
        v_dual_fmac_f32 v82, v202, v168 :: v_dual_fmac_f32 v91, v203, v169
        v_dual_fmac_f32 v90, v202, v169 :: v_dual_fmac_f32 v83, v203, v168
        v_dual_fmac_f32 v84, v204, v168 :: v_dual_fmac_f32 v93, v205, v169
        v_dual_fmac_f32 v92, v204, v169 :: v_dual_fmac_f32 v85, v205, v168
        v_dual_fmac_f32 v86, v206, v168 :: v_dual_fmac_f32 v95, v207, v169
        v_dual_fmac_f32 v94, v206, v169 :: v_dual_fmac_f32 v87, v207, v168
        v_dual_fmac_f32 v96, v200, v170 :: v_dual_fmac_f32 v105, v201, v171
        v_dual_fmac_f32 v104, v200, v171 :: v_dual_fmac_f32 v97, v201, v170
        v_dual_fmac_f32 v98, v202, v170 :: v_dual_fmac_f32 v107, v203, v171
        v_dual_fmac_f32 v106, v202, v171 :: v_dual_fmac_f32 v99, v203, v170
        v_dual_fmac_f32 v100, v204, v170 :: v_dual_fmac_f32 v109, v205, v171
        v_dual_fmac_f32 v108, v204, v171 :: v_dual_fmac_f32 v101, v205, v170
        v_dual_fmac_f32 v102, v206, v170 :: v_dual_fmac_f32 v111, v207, v171
        v_dual_fmac_f32 v110, v206, v171 :: v_dual_fmac_f32 v103, v207, v170
        v_dual_fmac_f32 v112, v200, v172 :: v_dual_fmac_f32 v121, v201, v173
        v_dual_fmac_f32 v120, v200, v173 :: v_dual_fmac_f32 v113, v201, v172
        v_dual_fmac_f32 v114, v202, v172 :: v_dual_fmac_f32 v123, v203, v173
        v_dual_fmac_f32 v122, v202, v173 :: v_dual_fmac_f32 v115, v203, v172
        v_dual_fmac_f32 v116, v204, v172 :: v_dual_fmac_f32 v125, v205, v173
        v_dual_fmac_f32 v124, v204, v173 :: v_dual_fmac_f32 v117, v205, v172
        v_dual_fmac_f32 v118, v206, v172 :: v_dual_fmac_f32 v127, v207, v173
        v_dual_fmac_f32 v126, v206, v173 :: v_dual_fmac_f32 v119, v207, v172
        v_dual_fmac_f32 v128, v200, v174 :: v_dual_fmac_f32 v137, v201, v175
        v_dual_fmac_f32 v136, v200, v175 :: v_dual_fmac_f32 v129, v201, v174
        v_dual_fmac_f32 v130, v202, v174 :: v_dual_fmac_f32 v139, v203, v175
        v_dual_fmac_f32 v138, v202, v175 :: v_dual_fmac_f32 v131, v203, v174
        v_dual_fmac_f32 v132, v204, v174 :: v_dual_fmac_f32 v141, v205, v175
        v_dual_fmac_f32 v140, v204, v175 :: v_dual_fmac_f32 v133, v205, v174
        v_dual_fmac_f32 v134, v206, v174 :: v_dual_fmac_f32 v143, v207, v175
        v_dual_fmac_f32 v142, v206, v175 :: v_dual_fmac_f32 v135, v207, v174
        global_load_dword v160, v1, s[36:37] offset:640
        global_load_dword v161, v1, s[38:39] offset:640
        global_load_dword v162, v1, s[40:41] offset:640
        global_load_dword v163, v1, s[42:43] offset:640
        global_load_dword v164, v1, s[44:45] offset:640
        global_load_dword v165, v1, s[46:47] offset:640
        global_load_dword v166, v1, s[48:49] offset:640
        global_load_dword v167, v1, s[50:51] offset:640
        global_load_dword v168, v1, s[52:53] offset:640
        global_load_dword v169, v1, s[54:55] offset:640
        global_load_dword v170, v1, s[56:57] offset:640
        global_load_dword v171, v1, s[58:59] offset:640
        global_load_dword v172, v1, s[60:61] offset:640
        global_load_dword v173, v1, s[62:63] offset:640
        global_load_dword v174, v1, s[64:65] offset:640
        global_load_dword v175, v1, s[66:67] offset:640
        global_load_ushort v200, v2, s[68:69] offset:448
        global_load_ushort v201, v2, s[70:71] offset:448
        global_load_ushort v202, v2, s[72:73] offset:448
        global_load_ushort v203, v2, s[74:75] offset:448
        global_load_ushort v204, v2, s[76:77] offset:448
        global_load_ushort v205, v2, s[78:79] offset:448
        global_load_ushort v206, v2, s[80:81] offset:448
        global_load_ushort v207, v2, s[82:83] offset:448
        v_lshlrev_b32 v176, 16, v176
        v_lshlrev_b32 v177, 16, v177
        v_lshlrev_b32 v178, 16, v178
        v_lshlrev_b32 v179, 16, v179
        v_lshlrev_b32 v180, 16, v180
        v_lshlrev_b32 v181, 16, v181
        v_lshlrev_b32 v182, 16, v182
        v_lshlrev_b32 v183, 16, v183
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v176, v144 :: v_dual_fmac_f32 v25, v177, v145
        v_dual_fmac_f32 v24, v176, v145 :: v_dual_fmac_f32 v17, v177, v144
        v_dual_fmac_f32 v18, v178, v144 :: v_dual_fmac_f32 v27, v179, v145
        v_dual_fmac_f32 v26, v178, v145 :: v_dual_fmac_f32 v19, v179, v144
        v_dual_fmac_f32 v20, v180, v144 :: v_dual_fmac_f32 v29, v181, v145
        v_dual_fmac_f32 v28, v180, v145 :: v_dual_fmac_f32 v21, v181, v144
        v_dual_fmac_f32 v22, v182, v144 :: v_dual_fmac_f32 v31, v183, v145
        v_dual_fmac_f32 v30, v182, v145 :: v_dual_fmac_f32 v23, v183, v144
        v_dual_fmac_f32 v32, v176, v146 :: v_dual_fmac_f32 v41, v177, v147
        v_dual_fmac_f32 v40, v176, v147 :: v_dual_fmac_f32 v33, v177, v146
        v_dual_fmac_f32 v34, v178, v146 :: v_dual_fmac_f32 v43, v179, v147
        v_dual_fmac_f32 v42, v178, v147 :: v_dual_fmac_f32 v35, v179, v146
        v_dual_fmac_f32 v36, v180, v146 :: v_dual_fmac_f32 v45, v181, v147
        v_dual_fmac_f32 v44, v180, v147 :: v_dual_fmac_f32 v37, v181, v146
        v_dual_fmac_f32 v38, v182, v146 :: v_dual_fmac_f32 v47, v183, v147
        v_dual_fmac_f32 v46, v182, v147 :: v_dual_fmac_f32 v39, v183, v146
        v_dual_fmac_f32 v48, v176, v148 :: v_dual_fmac_f32 v57, v177, v149
        v_dual_fmac_f32 v56, v176, v149 :: v_dual_fmac_f32 v49, v177, v148
        v_dual_fmac_f32 v50, v178, v148 :: v_dual_fmac_f32 v59, v179, v149
        v_dual_fmac_f32 v58, v178, v149 :: v_dual_fmac_f32 v51, v179, v148
        v_dual_fmac_f32 v52, v180, v148 :: v_dual_fmac_f32 v61, v181, v149
        v_dual_fmac_f32 v60, v180, v149 :: v_dual_fmac_f32 v53, v181, v148
        v_dual_fmac_f32 v54, v182, v148 :: v_dual_fmac_f32 v63, v183, v149
        v_dual_fmac_f32 v62, v182, v149 :: v_dual_fmac_f32 v55, v183, v148
        v_dual_fmac_f32 v64, v176, v150 :: v_dual_fmac_f32 v73, v177, v151
        v_dual_fmac_f32 v72, v176, v151 :: v_dual_fmac_f32 v65, v177, v150
        v_dual_fmac_f32 v66, v178, v150 :: v_dual_fmac_f32 v75, v179, v151
        v_dual_fmac_f32 v74, v178, v151 :: v_dual_fmac_f32 v67, v179, v150
        v_dual_fmac_f32 v68, v180, v150 :: v_dual_fmac_f32 v77, v181, v151
        v_dual_fmac_f32 v76, v180, v151 :: v_dual_fmac_f32 v69, v181, v150
        v_dual_fmac_f32 v70, v182, v150 :: v_dual_fmac_f32 v79, v183, v151
        v_dual_fmac_f32 v78, v182, v151 :: v_dual_fmac_f32 v71, v183, v150
        v_dual_fmac_f32 v80, v176, v152 :: v_dual_fmac_f32 v89, v177, v153
        v_dual_fmac_f32 v88, v176, v153 :: v_dual_fmac_f32 v81, v177, v152
        v_dual_fmac_f32 v82, v178, v152 :: v_dual_fmac_f32 v91, v179, v153
        v_dual_fmac_f32 v90, v178, v153 :: v_dual_fmac_f32 v83, v179, v152
        v_dual_fmac_f32 v84, v180, v152 :: v_dual_fmac_f32 v93, v181, v153
        v_dual_fmac_f32 v92, v180, v153 :: v_dual_fmac_f32 v85, v181, v152
        v_dual_fmac_f32 v86, v182, v152 :: v_dual_fmac_f32 v95, v183, v153
        v_dual_fmac_f32 v94, v182, v153 :: v_dual_fmac_f32 v87, v183, v152
        v_dual_fmac_f32 v96, v176, v154 :: v_dual_fmac_f32 v105, v177, v155
        v_dual_fmac_f32 v104, v176, v155 :: v_dual_fmac_f32 v97, v177, v154
        v_dual_fmac_f32 v98, v178, v154 :: v_dual_fmac_f32 v107, v179, v155
        v_dual_fmac_f32 v106, v178, v155 :: v_dual_fmac_f32 v99, v179, v154
        v_dual_fmac_f32 v100, v180, v154 :: v_dual_fmac_f32 v109, v181, v155
        v_dual_fmac_f32 v108, v180, v155 :: v_dual_fmac_f32 v101, v181, v154
        v_dual_fmac_f32 v102, v182, v154 :: v_dual_fmac_f32 v111, v183, v155
        v_dual_fmac_f32 v110, v182, v155 :: v_dual_fmac_f32 v103, v183, v154
        v_dual_fmac_f32 v112, v176, v156 :: v_dual_fmac_f32 v121, v177, v157
        v_dual_fmac_f32 v120, v176, v157 :: v_dual_fmac_f32 v113, v177, v156
        v_dual_fmac_f32 v114, v178, v156 :: v_dual_fmac_f32 v123, v179, v157
        v_dual_fmac_f32 v122, v178, v157 :: v_dual_fmac_f32 v115, v179, v156
        v_dual_fmac_f32 v116, v180, v156 :: v_dual_fmac_f32 v125, v181, v157
        v_dual_fmac_f32 v124, v180, v157 :: v_dual_fmac_f32 v117, v181, v156
        v_dual_fmac_f32 v118, v182, v156 :: v_dual_fmac_f32 v127, v183, v157
        v_dual_fmac_f32 v126, v182, v157 :: v_dual_fmac_f32 v119, v183, v156
        v_dual_fmac_f32 v128, v176, v158 :: v_dual_fmac_f32 v137, v177, v159
        v_dual_fmac_f32 v136, v176, v159 :: v_dual_fmac_f32 v129, v177, v158
        v_dual_fmac_f32 v130, v178, v158 :: v_dual_fmac_f32 v139, v179, v159
        v_dual_fmac_f32 v138, v178, v159 :: v_dual_fmac_f32 v131, v179, v158
        v_dual_fmac_f32 v132, v180, v158 :: v_dual_fmac_f32 v141, v181, v159
        v_dual_fmac_f32 v140, v180, v159 :: v_dual_fmac_f32 v133, v181, v158
        v_dual_fmac_f32 v134, v182, v158 :: v_dual_fmac_f32 v143, v183, v159
        v_dual_fmac_f32 v142, v182, v159 :: v_dual_fmac_f32 v135, v183, v158
        global_load_dword v144, v1, s[36:37] offset:768
        global_load_dword v145, v1, s[38:39] offset:768
        global_load_dword v146, v1, s[40:41] offset:768
        global_load_dword v147, v1, s[42:43] offset:768
        global_load_dword v148, v1, s[44:45] offset:768
        global_load_dword v149, v1, s[46:47] offset:768
        global_load_dword v150, v1, s[48:49] offset:768
        global_load_dword v151, v1, s[50:51] offset:768
        global_load_dword v152, v1, s[52:53] offset:768
        global_load_dword v153, v1, s[54:55] offset:768
        global_load_dword v154, v1, s[56:57] offset:768
        global_load_dword v155, v1, s[58:59] offset:768
        global_load_dword v156, v1, s[60:61] offset:768
        global_load_dword v157, v1, s[62:63] offset:768
        global_load_dword v158, v1, s[64:65] offset:768
        global_load_dword v159, v1, s[66:67] offset:768
        v_lshlrev_b32 v184, 16, v184
        v_lshlrev_b32 v185, 16, v185
        v_lshlrev_b32 v186, 16, v186
        v_lshlrev_b32 v187, 16, v187
        v_lshlrev_b32 v188, 16, v188
        v_lshlrev_b32 v189, 16, v189
        v_lshlrev_b32 v190, 16, v190
        v_lshlrev_b32 v191, 16, v191
        s_wait_loadcnt 0x18
        v_dual_fmac_f32 v16, v184, v160 :: v_dual_fmac_f32 v25, v185, v161
        v_dual_fmac_f32 v24, v184, v161 :: v_dual_fmac_f32 v17, v185, v160
        v_dual_fmac_f32 v18, v186, v160 :: v_dual_fmac_f32 v27, v187, v161
        v_dual_fmac_f32 v26, v186, v161 :: v_dual_fmac_f32 v19, v187, v160
        v_dual_fmac_f32 v20, v188, v160 :: v_dual_fmac_f32 v29, v189, v161
        v_dual_fmac_f32 v28, v188, v161 :: v_dual_fmac_f32 v21, v189, v160
        v_dual_fmac_f32 v22, v190, v160 :: v_dual_fmac_f32 v31, v191, v161
        v_dual_fmac_f32 v30, v190, v161 :: v_dual_fmac_f32 v23, v191, v160
        v_dual_fmac_f32 v32, v184, v162 :: v_dual_fmac_f32 v41, v185, v163
        v_dual_fmac_f32 v40, v184, v163 :: v_dual_fmac_f32 v33, v185, v162
        v_dual_fmac_f32 v34, v186, v162 :: v_dual_fmac_f32 v43, v187, v163
        v_dual_fmac_f32 v42, v186, v163 :: v_dual_fmac_f32 v35, v187, v162
        v_dual_fmac_f32 v36, v188, v162 :: v_dual_fmac_f32 v45, v189, v163
        v_dual_fmac_f32 v44, v188, v163 :: v_dual_fmac_f32 v37, v189, v162
        v_dual_fmac_f32 v38, v190, v162 :: v_dual_fmac_f32 v47, v191, v163
        v_dual_fmac_f32 v46, v190, v163 :: v_dual_fmac_f32 v39, v191, v162
        v_dual_fmac_f32 v48, v184, v164 :: v_dual_fmac_f32 v57, v185, v165
        v_dual_fmac_f32 v56, v184, v165 :: v_dual_fmac_f32 v49, v185, v164
        v_dual_fmac_f32 v50, v186, v164 :: v_dual_fmac_f32 v59, v187, v165
        v_dual_fmac_f32 v58, v186, v165 :: v_dual_fmac_f32 v51, v187, v164
        v_dual_fmac_f32 v52, v188, v164 :: v_dual_fmac_f32 v61, v189, v165
        v_dual_fmac_f32 v60, v188, v165 :: v_dual_fmac_f32 v53, v189, v164
        v_dual_fmac_f32 v54, v190, v164 :: v_dual_fmac_f32 v63, v191, v165
        v_dual_fmac_f32 v62, v190, v165 :: v_dual_fmac_f32 v55, v191, v164
        v_dual_fmac_f32 v64, v184, v166 :: v_dual_fmac_f32 v73, v185, v167
        v_dual_fmac_f32 v72, v184, v167 :: v_dual_fmac_f32 v65, v185, v166
        v_dual_fmac_f32 v66, v186, v166 :: v_dual_fmac_f32 v75, v187, v167
        v_dual_fmac_f32 v74, v186, v167 :: v_dual_fmac_f32 v67, v187, v166
        v_dual_fmac_f32 v68, v188, v166 :: v_dual_fmac_f32 v77, v189, v167
        v_dual_fmac_f32 v76, v188, v167 :: v_dual_fmac_f32 v69, v189, v166
        v_dual_fmac_f32 v70, v190, v166 :: v_dual_fmac_f32 v79, v191, v167
        v_dual_fmac_f32 v78, v190, v167 :: v_dual_fmac_f32 v71, v191, v166
        v_dual_fmac_f32 v80, v184, v168 :: v_dual_fmac_f32 v89, v185, v169
        v_dual_fmac_f32 v88, v184, v169 :: v_dual_fmac_f32 v81, v185, v168
        v_dual_fmac_f32 v82, v186, v168 :: v_dual_fmac_f32 v91, v187, v169
        v_dual_fmac_f32 v90, v186, v169 :: v_dual_fmac_f32 v83, v187, v168
        v_dual_fmac_f32 v84, v188, v168 :: v_dual_fmac_f32 v93, v189, v169
        v_dual_fmac_f32 v92, v188, v169 :: v_dual_fmac_f32 v85, v189, v168
        v_dual_fmac_f32 v86, v190, v168 :: v_dual_fmac_f32 v95, v191, v169
        v_dual_fmac_f32 v94, v190, v169 :: v_dual_fmac_f32 v87, v191, v168
        v_dual_fmac_f32 v96, v184, v170 :: v_dual_fmac_f32 v105, v185, v171
        v_dual_fmac_f32 v104, v184, v171 :: v_dual_fmac_f32 v97, v185, v170
        v_dual_fmac_f32 v98, v186, v170 :: v_dual_fmac_f32 v107, v187, v171
        v_dual_fmac_f32 v106, v186, v171 :: v_dual_fmac_f32 v99, v187, v170
        v_dual_fmac_f32 v100, v188, v170 :: v_dual_fmac_f32 v109, v189, v171
        v_dual_fmac_f32 v108, v188, v171 :: v_dual_fmac_f32 v101, v189, v170
        v_dual_fmac_f32 v102, v190, v170 :: v_dual_fmac_f32 v111, v191, v171
        v_dual_fmac_f32 v110, v190, v171 :: v_dual_fmac_f32 v103, v191, v170
        v_dual_fmac_f32 v112, v184, v172 :: v_dual_fmac_f32 v121, v185, v173
        v_dual_fmac_f32 v120, v184, v173 :: v_dual_fmac_f32 v113, v185, v172
        v_dual_fmac_f32 v114, v186, v172 :: v_dual_fmac_f32 v123, v187, v173
        v_dual_fmac_f32 v122, v186, v173 :: v_dual_fmac_f32 v115, v187, v172
        v_dual_fmac_f32 v116, v188, v172 :: v_dual_fmac_f32 v125, v189, v173
        v_dual_fmac_f32 v124, v188, v173 :: v_dual_fmac_f32 v117, v189, v172
        v_dual_fmac_f32 v118, v190, v172 :: v_dual_fmac_f32 v127, v191, v173
        v_dual_fmac_f32 v126, v190, v173 :: v_dual_fmac_f32 v119, v191, v172
        v_dual_fmac_f32 v128, v184, v174 :: v_dual_fmac_f32 v137, v185, v175
        v_dual_fmac_f32 v136, v184, v175 :: v_dual_fmac_f32 v129, v185, v174
        v_dual_fmac_f32 v130, v186, v174 :: v_dual_fmac_f32 v139, v187, v175
        v_dual_fmac_f32 v138, v186, v175 :: v_dual_fmac_f32 v131, v187, v174
        v_dual_fmac_f32 v132, v188, v174 :: v_dual_fmac_f32 v141, v189, v175
        v_dual_fmac_f32 v140, v188, v175 :: v_dual_fmac_f32 v133, v189, v174
        v_dual_fmac_f32 v134, v190, v174 :: v_dual_fmac_f32 v143, v191, v175
        v_dual_fmac_f32 v142, v190, v175 :: v_dual_fmac_f32 v135, v191, v174
        global_load_dword v160, v1, s[36:37] offset:896
        global_load_dword v161, v1, s[38:39] offset:896
        global_load_dword v162, v1, s[40:41] offset:896
        global_load_dword v163, v1, s[42:43] offset:896
        global_load_dword v164, v1, s[44:45] offset:896
        global_load_dword v165, v1, s[46:47] offset:896
        global_load_dword v166, v1, s[48:49] offset:896
        global_load_dword v167, v1, s[50:51] offset:896
        global_load_dword v168, v1, s[52:53] offset:896
        global_load_dword v169, v1, s[54:55] offset:896
        global_load_dword v170, v1, s[56:57] offset:896
        global_load_dword v171, v1, s[58:59] offset:896
        global_load_dword v172, v1, s[60:61] offset:896
        global_load_dword v173, v1, s[62:63] offset:896
        global_load_dword v174, v1, s[64:65] offset:896
        global_load_dword v175, v1, s[66:67] offset:896
        v_lshlrev_b32 v192, 16, v192
        v_lshlrev_b32 v193, 16, v193
        v_lshlrev_b32 v194, 16, v194
        v_lshlrev_b32 v195, 16, v195
        v_lshlrev_b32 v196, 16, v196
        v_lshlrev_b32 v197, 16, v197
        v_lshlrev_b32 v198, 16, v198
        v_lshlrev_b32 v199, 16, v199
        s_wait_loadcnt 0x10
        v_dual_fmac_f32 v16, v192, v144 :: v_dual_fmac_f32 v25, v193, v145
        v_dual_fmac_f32 v24, v192, v145 :: v_dual_fmac_f32 v17, v193, v144
        v_dual_fmac_f32 v18, v194, v144 :: v_dual_fmac_f32 v27, v195, v145
        v_dual_fmac_f32 v26, v194, v145 :: v_dual_fmac_f32 v19, v195, v144
        v_dual_fmac_f32 v20, v196, v144 :: v_dual_fmac_f32 v29, v197, v145
        v_dual_fmac_f32 v28, v196, v145 :: v_dual_fmac_f32 v21, v197, v144
        v_dual_fmac_f32 v22, v198, v144 :: v_dual_fmac_f32 v31, v199, v145
        v_dual_fmac_f32 v30, v198, v145 :: v_dual_fmac_f32 v23, v199, v144
        v_dual_fmac_f32 v32, v192, v146 :: v_dual_fmac_f32 v41, v193, v147
        v_dual_fmac_f32 v40, v192, v147 :: v_dual_fmac_f32 v33, v193, v146
        v_dual_fmac_f32 v34, v194, v146 :: v_dual_fmac_f32 v43, v195, v147
        v_dual_fmac_f32 v42, v194, v147 :: v_dual_fmac_f32 v35, v195, v146
        v_dual_fmac_f32 v36, v196, v146 :: v_dual_fmac_f32 v45, v197, v147
        v_dual_fmac_f32 v44, v196, v147 :: v_dual_fmac_f32 v37, v197, v146
        v_dual_fmac_f32 v38, v198, v146 :: v_dual_fmac_f32 v47, v199, v147
        v_dual_fmac_f32 v46, v198, v147 :: v_dual_fmac_f32 v39, v199, v146
        v_dual_fmac_f32 v48, v192, v148 :: v_dual_fmac_f32 v57, v193, v149
        v_dual_fmac_f32 v56, v192, v149 :: v_dual_fmac_f32 v49, v193, v148
        v_dual_fmac_f32 v50, v194, v148 :: v_dual_fmac_f32 v59, v195, v149
        v_dual_fmac_f32 v58, v194, v149 :: v_dual_fmac_f32 v51, v195, v148
        v_dual_fmac_f32 v52, v196, v148 :: v_dual_fmac_f32 v61, v197, v149
        v_dual_fmac_f32 v60, v196, v149 :: v_dual_fmac_f32 v53, v197, v148
        v_dual_fmac_f32 v54, v198, v148 :: v_dual_fmac_f32 v63, v199, v149
        v_dual_fmac_f32 v62, v198, v149 :: v_dual_fmac_f32 v55, v199, v148
        v_dual_fmac_f32 v64, v192, v150 :: v_dual_fmac_f32 v73, v193, v151
        v_dual_fmac_f32 v72, v192, v151 :: v_dual_fmac_f32 v65, v193, v150
        v_dual_fmac_f32 v66, v194, v150 :: v_dual_fmac_f32 v75, v195, v151
        v_dual_fmac_f32 v74, v194, v151 :: v_dual_fmac_f32 v67, v195, v150
        v_dual_fmac_f32 v68, v196, v150 :: v_dual_fmac_f32 v77, v197, v151
        v_dual_fmac_f32 v76, v196, v151 :: v_dual_fmac_f32 v69, v197, v150
        v_dual_fmac_f32 v70, v198, v150 :: v_dual_fmac_f32 v79, v199, v151
        v_dual_fmac_f32 v78, v198, v151 :: v_dual_fmac_f32 v71, v199, v150
        v_dual_fmac_f32 v80, v192, v152 :: v_dual_fmac_f32 v89, v193, v153
        v_dual_fmac_f32 v88, v192, v153 :: v_dual_fmac_f32 v81, v193, v152
        v_dual_fmac_f32 v82, v194, v152 :: v_dual_fmac_f32 v91, v195, v153
        v_dual_fmac_f32 v90, v194, v153 :: v_dual_fmac_f32 v83, v195, v152
        v_dual_fmac_f32 v84, v196, v152 :: v_dual_fmac_f32 v93, v197, v153
        v_dual_fmac_f32 v92, v196, v153 :: v_dual_fmac_f32 v85, v197, v152
        v_dual_fmac_f32 v86, v198, v152 :: v_dual_fmac_f32 v95, v199, v153
        v_dual_fmac_f32 v94, v198, v153 :: v_dual_fmac_f32 v87, v199, v152
        v_dual_fmac_f32 v96, v192, v154 :: v_dual_fmac_f32 v105, v193, v155
        v_dual_fmac_f32 v104, v192, v155 :: v_dual_fmac_f32 v97, v193, v154
        v_dual_fmac_f32 v98, v194, v154 :: v_dual_fmac_f32 v107, v195, v155
        v_dual_fmac_f32 v106, v194, v155 :: v_dual_fmac_f32 v99, v195, v154
        v_dual_fmac_f32 v100, v196, v154 :: v_dual_fmac_f32 v109, v197, v155
        v_dual_fmac_f32 v108, v196, v155 :: v_dual_fmac_f32 v101, v197, v154
        v_dual_fmac_f32 v102, v198, v154 :: v_dual_fmac_f32 v111, v199, v155
        v_dual_fmac_f32 v110, v198, v155 :: v_dual_fmac_f32 v103, v199, v154
        v_dual_fmac_f32 v112, v192, v156 :: v_dual_fmac_f32 v121, v193, v157
        v_dual_fmac_f32 v120, v192, v157 :: v_dual_fmac_f32 v113, v193, v156
        v_dual_fmac_f32 v114, v194, v156 :: v_dual_fmac_f32 v123, v195, v157
        v_dual_fmac_f32 v122, v194, v157 :: v_dual_fmac_f32 v115, v195, v156
        v_dual_fmac_f32 v116, v196, v156 :: v_dual_fmac_f32 v125, v197, v157
        v_dual_fmac_f32 v124, v196, v157 :: v_dual_fmac_f32 v117, v197, v156
        v_dual_fmac_f32 v118, v198, v156 :: v_dual_fmac_f32 v127, v199, v157
        v_dual_fmac_f32 v126, v198, v157 :: v_dual_fmac_f32 v119, v199, v156
        v_dual_fmac_f32 v128, v192, v158 :: v_dual_fmac_f32 v137, v193, v159
        v_dual_fmac_f32 v136, v192, v159 :: v_dual_fmac_f32 v129, v193, v158
        v_dual_fmac_f32 v130, v194, v158 :: v_dual_fmac_f32 v139, v195, v159
        v_dual_fmac_f32 v138, v194, v159 :: v_dual_fmac_f32 v131, v195, v158
        v_dual_fmac_f32 v132, v196, v158 :: v_dual_fmac_f32 v141, v197, v159
        v_dual_fmac_f32 v140, v196, v159 :: v_dual_fmac_f32 v133, v197, v158
        v_dual_fmac_f32 v134, v198, v158 :: v_dual_fmac_f32 v143, v199, v159
        v_dual_fmac_f32 v142, v198, v159 :: v_dual_fmac_f32 v135, v199, v158
        v_lshlrev_b32 v200, 16, v200
        v_lshlrev_b32 v201, 16, v201
        v_lshlrev_b32 v202, 16, v202
        v_lshlrev_b32 v203, 16, v203
        v_lshlrev_b32 v204, 16, v204
        v_lshlrev_b32 v205, 16, v205
        v_lshlrev_b32 v206, 16, v206
        v_lshlrev_b32 v207, 16, v207
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v200, v160 :: v_dual_fmac_f32 v25, v201, v161
        v_dual_fmac_f32 v24, v200, v161 :: v_dual_fmac_f32 v17, v201, v160
        v_dual_fmac_f32 v18, v202, v160 :: v_dual_fmac_f32 v27, v203, v161
        v_dual_fmac_f32 v26, v202, v161 :: v_dual_fmac_f32 v19, v203, v160
        v_dual_fmac_f32 v20, v204, v160 :: v_dual_fmac_f32 v29, v205, v161
        v_dual_fmac_f32 v28, v204, v161 :: v_dual_fmac_f32 v21, v205, v160
        v_dual_fmac_f32 v22, v206, v160 :: v_dual_fmac_f32 v31, v207, v161
        v_dual_fmac_f32 v30, v206, v161 :: v_dual_fmac_f32 v23, v207, v160
        v_dual_fmac_f32 v32, v200, v162 :: v_dual_fmac_f32 v41, v201, v163
        v_dual_fmac_f32 v40, v200, v163 :: v_dual_fmac_f32 v33, v201, v162
        v_dual_fmac_f32 v34, v202, v162 :: v_dual_fmac_f32 v43, v203, v163
        v_dual_fmac_f32 v42, v202, v163 :: v_dual_fmac_f32 v35, v203, v162
        v_dual_fmac_f32 v36, v204, v162 :: v_dual_fmac_f32 v45, v205, v163
        v_dual_fmac_f32 v44, v204, v163 :: v_dual_fmac_f32 v37, v205, v162
        v_dual_fmac_f32 v38, v206, v162 :: v_dual_fmac_f32 v47, v207, v163
        v_dual_fmac_f32 v46, v206, v163 :: v_dual_fmac_f32 v39, v207, v162
        v_dual_fmac_f32 v48, v200, v164 :: v_dual_fmac_f32 v57, v201, v165
        v_dual_fmac_f32 v56, v200, v165 :: v_dual_fmac_f32 v49, v201, v164
        v_dual_fmac_f32 v50, v202, v164 :: v_dual_fmac_f32 v59, v203, v165
        v_dual_fmac_f32 v58, v202, v165 :: v_dual_fmac_f32 v51, v203, v164
        v_dual_fmac_f32 v52, v204, v164 :: v_dual_fmac_f32 v61, v205, v165
        v_dual_fmac_f32 v60, v204, v165 :: v_dual_fmac_f32 v53, v205, v164
        v_dual_fmac_f32 v54, v206, v164 :: v_dual_fmac_f32 v63, v207, v165
        v_dual_fmac_f32 v62, v206, v165 :: v_dual_fmac_f32 v55, v207, v164
        v_dual_fmac_f32 v64, v200, v166 :: v_dual_fmac_f32 v73, v201, v167
        v_dual_fmac_f32 v72, v200, v167 :: v_dual_fmac_f32 v65, v201, v166
        v_dual_fmac_f32 v66, v202, v166 :: v_dual_fmac_f32 v75, v203, v167
        v_dual_fmac_f32 v74, v202, v167 :: v_dual_fmac_f32 v67, v203, v166
        v_dual_fmac_f32 v68, v204, v166 :: v_dual_fmac_f32 v77, v205, v167
        v_dual_fmac_f32 v76, v204, v167 :: v_dual_fmac_f32 v69, v205, v166
        v_dual_fmac_f32 v70, v206, v166 :: v_dual_fmac_f32 v79, v207, v167
        v_dual_fmac_f32 v78, v206, v167 :: v_dual_fmac_f32 v71, v207, v166
        v_dual_fmac_f32 v80, v200, v168 :: v_dual_fmac_f32 v89, v201, v169
        v_dual_fmac_f32 v88, v200, v169 :: v_dual_fmac_f32 v81, v201, v168
        v_dual_fmac_f32 v82, v202, v168 :: v_dual_fmac_f32 v91, v203, v169
        v_dual_fmac_f32 v90, v202, v169 :: v_dual_fmac_f32 v83, v203, v168
        v_dual_fmac_f32 v84, v204, v168 :: v_dual_fmac_f32 v93, v205, v169
        v_dual_fmac_f32 v92, v204, v169 :: v_dual_fmac_f32 v85, v205, v168
        v_dual_fmac_f32 v86, v206, v168 :: v_dual_fmac_f32 v95, v207, v169
        v_dual_fmac_f32 v94, v206, v169 :: v_dual_fmac_f32 v87, v207, v168
        v_dual_fmac_f32 v96, v200, v170 :: v_dual_fmac_f32 v105, v201, v171
        v_dual_fmac_f32 v104, v200, v171 :: v_dual_fmac_f32 v97, v201, v170
        v_dual_fmac_f32 v98, v202, v170 :: v_dual_fmac_f32 v107, v203, v171
        v_dual_fmac_f32 v106, v202, v171 :: v_dual_fmac_f32 v99, v203, v170
        v_dual_fmac_f32 v100, v204, v170 :: v_dual_fmac_f32 v109, v205, v171
        v_dual_fmac_f32 v108, v204, v171 :: v_dual_fmac_f32 v101, v205, v170
        v_dual_fmac_f32 v102, v206, v170 :: v_dual_fmac_f32 v111, v207, v171
        v_dual_fmac_f32 v110, v206, v171 :: v_dual_fmac_f32 v103, v207, v170
        v_dual_fmac_f32 v112, v200, v172 :: v_dual_fmac_f32 v121, v201, v173
        v_dual_fmac_f32 v120, v200, v173 :: v_dual_fmac_f32 v113, v201, v172
        v_dual_fmac_f32 v114, v202, v172 :: v_dual_fmac_f32 v123, v203, v173
        v_dual_fmac_f32 v122, v202, v173 :: v_dual_fmac_f32 v115, v203, v172
        v_dual_fmac_f32 v116, v204, v172 :: v_dual_fmac_f32 v125, v205, v173
        v_dual_fmac_f32 v124, v204, v173 :: v_dual_fmac_f32 v117, v205, v172
        v_dual_fmac_f32 v118, v206, v172 :: v_dual_fmac_f32 v127, v207, v173
        v_dual_fmac_f32 v126, v206, v173 :: v_dual_fmac_f32 v119, v207, v172
        v_dual_fmac_f32 v128, v200, v174 :: v_dual_fmac_f32 v137, v201, v175
        v_dual_fmac_f32 v136, v200, v175 :: v_dual_fmac_f32 v129, v201, v174
        v_dual_fmac_f32 v130, v202, v174 :: v_dual_fmac_f32 v139, v203, v175
        v_dual_fmac_f32 v138, v202, v175 :: v_dual_fmac_f32 v131, v203, v174
        v_dual_fmac_f32 v132, v204, v174 :: v_dual_fmac_f32 v141, v205, v175
        v_dual_fmac_f32 v140, v204, v175 :: v_dual_fmac_f32 v133, v205, v174
        v_dual_fmac_f32 v134, v206, v174 :: v_dual_fmac_f32 v143, v207, v175
        v_dual_fmac_f32 v142, v206, v175 :: v_dual_fmac_f32 v135, v207, v174
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 512, v2
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn30x16
        s_branch .Lreduce16
.Lreduce16:
        v_cndmask_b32 v12, v80, v16, s86
        v_cndmask_b32 v16, v16, v80, s86
        v_cndmask_b32 v13, v81, v17, s86
        v_cndmask_b32 v17, v17, v81, s86
        v_cndmask_b32 v14, v82, v18, s86
        v_cndmask_b32 v18, v18, v82, s86
        v_cndmask_b32 v15, v83, v19, s86
        v_cndmask_b32 v19, v19, v83, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v16, v16, v12 :: v_dual_add_f32 v17, v17, v13
        v_dual_add_f32 v18, v18, v14 :: v_dual_add_f32 v19, v19, v15
        v_cndmask_b32 v12, v84, v20, s86
        v_cndmask_b32 v20, v20, v84, s86
        v_cndmask_b32 v13, v85, v21, s86
        v_cndmask_b32 v21, v21, v85, s86
        v_cndmask_b32 v14, v86, v22, s86
        v_cndmask_b32 v22, v22, v86, s86
        v_cndmask_b32 v15, v87, v23, s86
        v_cndmask_b32 v23, v23, v87, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v20, v20, v12 :: v_dual_add_f32 v21, v21, v13
        v_dual_add_f32 v22, v22, v14 :: v_dual_add_f32 v23, v23, v15
        v_cndmask_b32 v12, v88, v24, s86
        v_cndmask_b32 v24, v24, v88, s86
        v_cndmask_b32 v13, v89, v25, s86
        v_cndmask_b32 v25, v25, v89, s86
        v_cndmask_b32 v14, v90, v26, s86
        v_cndmask_b32 v26, v26, v90, s86
        v_cndmask_b32 v15, v91, v27, s86
        v_cndmask_b32 v27, v27, v91, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v24, v24, v12 :: v_dual_add_f32 v25, v25, v13
        v_dual_add_f32 v26, v26, v14 :: v_dual_add_f32 v27, v27, v15
        v_cndmask_b32 v12, v92, v28, s86
        v_cndmask_b32 v28, v28, v92, s86
        v_cndmask_b32 v13, v93, v29, s86
        v_cndmask_b32 v29, v29, v93, s86
        v_cndmask_b32 v14, v94, v30, s86
        v_cndmask_b32 v30, v30, v94, s86
        v_cndmask_b32 v15, v95, v31, s86
        v_cndmask_b32 v31, v31, v95, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v28, v28, v12 :: v_dual_add_f32 v29, v29, v13
        v_dual_add_f32 v30, v30, v14 :: v_dual_add_f32 v31, v31, v15
        v_cndmask_b32 v12, v96, v32, s86
        v_cndmask_b32 v32, v32, v96, s86
        v_cndmask_b32 v13, v97, v33, s86
        v_cndmask_b32 v33, v33, v97, s86
        v_cndmask_b32 v14, v98, v34, s86
        v_cndmask_b32 v34, v34, v98, s86
        v_cndmask_b32 v15, v99, v35, s86
        v_cndmask_b32 v35, v35, v99, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v32, v32, v12 :: v_dual_add_f32 v33, v33, v13
        v_dual_add_f32 v34, v34, v14 :: v_dual_add_f32 v35, v35, v15
        v_cndmask_b32 v12, v100, v36, s86
        v_cndmask_b32 v36, v36, v100, s86
        v_cndmask_b32 v13, v101, v37, s86
        v_cndmask_b32 v37, v37, v101, s86
        v_cndmask_b32 v14, v102, v38, s86
        v_cndmask_b32 v38, v38, v102, s86
        v_cndmask_b32 v15, v103, v39, s86
        v_cndmask_b32 v39, v39, v103, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v36, v36, v12 :: v_dual_add_f32 v37, v37, v13
        v_dual_add_f32 v38, v38, v14 :: v_dual_add_f32 v39, v39, v15
        v_cndmask_b32 v12, v104, v40, s86
        v_cndmask_b32 v40, v40, v104, s86
        v_cndmask_b32 v13, v105, v41, s86
        v_cndmask_b32 v41, v41, v105, s86
        v_cndmask_b32 v14, v106, v42, s86
        v_cndmask_b32 v42, v42, v106, s86
        v_cndmask_b32 v15, v107, v43, s86
        v_cndmask_b32 v43, v43, v107, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v40, v40, v12 :: v_dual_add_f32 v41, v41, v13
        v_dual_add_f32 v42, v42, v14 :: v_dual_add_f32 v43, v43, v15
        v_cndmask_b32 v12, v108, v44, s86
        v_cndmask_b32 v44, v44, v108, s86
        v_cndmask_b32 v13, v109, v45, s86
        v_cndmask_b32 v45, v45, v109, s86
        v_cndmask_b32 v14, v110, v46, s86
        v_cndmask_b32 v46, v46, v110, s86
        v_cndmask_b32 v15, v111, v47, s86
        v_cndmask_b32 v47, v47, v111, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v44, v44, v12 :: v_dual_add_f32 v45, v45, v13
        v_dual_add_f32 v46, v46, v14 :: v_dual_add_f32 v47, v47, v15
        v_cndmask_b32 v12, v112, v48, s86
        v_cndmask_b32 v48, v48, v112, s86
        v_cndmask_b32 v13, v113, v49, s86
        v_cndmask_b32 v49, v49, v113, s86
        v_cndmask_b32 v14, v114, v50, s86
        v_cndmask_b32 v50, v50, v114, s86
        v_cndmask_b32 v15, v115, v51, s86
        v_cndmask_b32 v51, v51, v115, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v48, v48, v12 :: v_dual_add_f32 v49, v49, v13
        v_dual_add_f32 v50, v50, v14 :: v_dual_add_f32 v51, v51, v15
        v_cndmask_b32 v12, v116, v52, s86
        v_cndmask_b32 v52, v52, v116, s86
        v_cndmask_b32 v13, v117, v53, s86
        v_cndmask_b32 v53, v53, v117, s86
        v_cndmask_b32 v14, v118, v54, s86
        v_cndmask_b32 v54, v54, v118, s86
        v_cndmask_b32 v15, v119, v55, s86
        v_cndmask_b32 v55, v55, v119, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v52, v52, v12 :: v_dual_add_f32 v53, v53, v13
        v_dual_add_f32 v54, v54, v14 :: v_dual_add_f32 v55, v55, v15
        v_cndmask_b32 v12, v120, v56, s86
        v_cndmask_b32 v56, v56, v120, s86
        v_cndmask_b32 v13, v121, v57, s86
        v_cndmask_b32 v57, v57, v121, s86
        v_cndmask_b32 v14, v122, v58, s86
        v_cndmask_b32 v58, v58, v122, s86
        v_cndmask_b32 v15, v123, v59, s86
        v_cndmask_b32 v59, v59, v123, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v56, v56, v12 :: v_dual_add_f32 v57, v57, v13
        v_dual_add_f32 v58, v58, v14 :: v_dual_add_f32 v59, v59, v15
        v_cndmask_b32 v12, v124, v60, s86
        v_cndmask_b32 v60, v60, v124, s86
        v_cndmask_b32 v13, v125, v61, s86
        v_cndmask_b32 v61, v61, v125, s86
        v_cndmask_b32 v14, v126, v62, s86
        v_cndmask_b32 v62, v62, v126, s86
        v_cndmask_b32 v15, v127, v63, s86
        v_cndmask_b32 v63, v63, v127, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v60, v60, v12 :: v_dual_add_f32 v61, v61, v13
        v_dual_add_f32 v62, v62, v14 :: v_dual_add_f32 v63, v63, v15
        v_cndmask_b32 v12, v128, v64, s86
        v_cndmask_b32 v64, v64, v128, s86
        v_cndmask_b32 v13, v129, v65, s86
        v_cndmask_b32 v65, v65, v129, s86
        v_cndmask_b32 v14, v130, v66, s86
        v_cndmask_b32 v66, v66, v130, s86
        v_cndmask_b32 v15, v131, v67, s86
        v_cndmask_b32 v67, v67, v131, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v64, v64, v12 :: v_dual_add_f32 v65, v65, v13
        v_dual_add_f32 v66, v66, v14 :: v_dual_add_f32 v67, v67, v15
        v_cndmask_b32 v12, v132, v68, s86
        v_cndmask_b32 v68, v68, v132, s86
        v_cndmask_b32 v13, v133, v69, s86
        v_cndmask_b32 v69, v69, v133, s86
        v_cndmask_b32 v14, v134, v70, s86
        v_cndmask_b32 v70, v70, v134, s86
        v_cndmask_b32 v15, v135, v71, s86
        v_cndmask_b32 v71, v71, v135, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v68, v68, v12 :: v_dual_add_f32 v69, v69, v13
        v_dual_add_f32 v70, v70, v14 :: v_dual_add_f32 v71, v71, v15
        v_cndmask_b32 v12, v136, v72, s86
        v_cndmask_b32 v72, v72, v136, s86
        v_cndmask_b32 v13, v137, v73, s86
        v_cndmask_b32 v73, v73, v137, s86
        v_cndmask_b32 v14, v138, v74, s86
        v_cndmask_b32 v74, v74, v138, s86
        v_cndmask_b32 v15, v139, v75, s86
        v_cndmask_b32 v75, v75, v139, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v72, v72, v12 :: v_dual_add_f32 v73, v73, v13
        v_dual_add_f32 v74, v74, v14 :: v_dual_add_f32 v75, v75, v15
        v_cndmask_b32 v12, v140, v76, s86
        v_cndmask_b32 v76, v76, v140, s86
        v_cndmask_b32 v13, v141, v77, s86
        v_cndmask_b32 v77, v77, v141, s86
        v_cndmask_b32 v14, v142, v78, s86
        v_cndmask_b32 v78, v78, v142, s86
        v_cndmask_b32 v15, v143, v79, s86
        v_cndmask_b32 v79, v79, v143, s86
        v_permlanex16_b32 v12, v12, s84, s85
        v_permlanex16_b32 v13, v13, s84, s85
        v_permlanex16_b32 v14, v14, s84, s85
        v_permlanex16_b32 v15, v15, s84, s85
        v_dual_add_f32 v76, v76, v12 :: v_dual_add_f32 v77, v77, v13
        v_dual_add_f32 v78, v78, v14 :: v_dual_add_f32 v79, v79, v15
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
        v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v36, v36, v36 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v37, v37, v37 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v38, v38, v38 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v39, v39, v39 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v40, v40, v40 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v41, v41, v41 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v42, v42, v42 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v43, v43, v43 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v44, v44, v44 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v45, v45, v45 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v46, v46, v46 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v47, v47, v47 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v48, v48, v48 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v49, v49, v49 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v50, v50, v50 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v51, v51, v51 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v52, v52, v52 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v53, v53, v53 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v54, v54, v54 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v55, v55, v55 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v56, v56, v56 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v57, v57, v57 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v58, v58, v58 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v59, v59, v59 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v61, v61, v61 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v62, v62, v62 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v63, v63, v63 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v64, v64, v64 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v65, v65, v65 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v66, v66, v66 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v67, v67, v67 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v68, v68, v68 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v69, v69, v69 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v70, v70, v70 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v71, v71, v71 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v72, v72, v72 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v73, v73, v73 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v74, v74, v74 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v75, v75, v75 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v76, v76, v76 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v77, v77, v77 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v78, v78, v78 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v79, v79, v79 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v48, s87
        v_cndmask_b32 v17, v17, v49, s87
        v_cndmask_b32 v18, v18, v50, s87
        v_cndmask_b32 v19, v19, v51, s87
        v_cndmask_b32 v20, v20, v52, s87
        v_cndmask_b32 v21, v21, v53, s87
        v_cndmask_b32 v22, v22, v54, s87
        v_cndmask_b32 v23, v23, v55, s87
        v_cndmask_b32 v24, v24, v56, s87
        v_cndmask_b32 v25, v25, v57, s87
        v_cndmask_b32 v26, v26, v58, s87
        v_cndmask_b32 v27, v27, v59, s87
        v_cndmask_b32 v28, v28, v60, s87
        v_cndmask_b32 v29, v29, v61, s87
        v_cndmask_b32 v30, v30, v62, s87
        v_cndmask_b32 v31, v31, v63, s87
        v_cndmask_b32 v32, v32, v64, s87
        v_cndmask_b32 v33, v33, v65, s87
        v_cndmask_b32 v34, v34, v66, s87
        v_cndmask_b32 v35, v35, v67, s87
        v_cndmask_b32 v36, v36, v68, s87
        v_cndmask_b32 v37, v37, v69, s87
        v_cndmask_b32 v38, v38, v70, s87
        v_cndmask_b32 v39, v39, v71, s87
        v_cndmask_b32 v40, v40, v72, s87
        v_cndmask_b32 v41, v41, v73, s87
        v_cndmask_b32 v42, v42, v74, s87
        v_cndmask_b32 v43, v43, v75, s87
        v_cndmask_b32 v44, v44, v76, s87
        v_cndmask_b32 v45, v45, v77, s87
        v_cndmask_b32 v46, v46, v78, s87
        v_cndmask_b32 v47, v47, v79, s87
        v_add_f32_dpp v16, v16, v16 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v24, v24, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v25, v25, v25 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v26, v26, v26 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v27, v27, v27 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v28, v28, v28 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v29, v29, v29 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v30, v30, v30 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v31, v31, v31 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v33, v33, v33 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v35, v35, v35 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v36, v36, v36 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v37, v37, v37 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v38, v38, v38 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v39, v39, v39 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v40, v40, v40 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v41, v41, v41 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v42, v42, v42 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v43, v43, v43 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v44, v44, v44 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v45, v45, v45 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v46, v46, v46 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v47, v47, v47 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v32, s88
        v_cndmask_b32 v17, v17, v33, s88
        v_cndmask_b32 v18, v18, v34, s88
        v_cndmask_b32 v19, v19, v35, s88
        v_cndmask_b32 v20, v20, v36, s88
        v_cndmask_b32 v21, v21, v37, s88
        v_cndmask_b32 v22, v22, v38, s88
        v_cndmask_b32 v23, v23, v39, s88
        v_cndmask_b32 v24, v24, v40, s88
        v_cndmask_b32 v25, v25, v41, s88
        v_cndmask_b32 v26, v26, v42, s88
        v_cndmask_b32 v27, v27, v43, s88
        v_cndmask_b32 v28, v28, v44, s88
        v_cndmask_b32 v29, v29, v45, s88
        v_cndmask_b32 v30, v30, v46, s88
        v_cndmask_b32 v31, v31, v47, s88
        v_add_f32_dpp v16, v16, v16 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v24, v24, v24 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v25, v25, v25 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v26, v26, v26 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v27, v27, v27 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v28, v28, v28 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v29, v29, v29 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v30, v30, v30 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v31, v31, v31 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v24, s89
        v_cndmask_b32 v17, v17, v25, s89
        v_cndmask_b32 v18, v18, v26, s89
        v_cndmask_b32 v19, v19, v27, s89
        v_cndmask_b32 v20, v20, v28, s89
        v_cndmask_b32 v21, v21, v29, s89
        v_cndmask_b32 v22, v22, v30, s89
        v_cndmask_b32 v23, v23, v31, s89
        v_add_f32_dpp v16, v16, v16 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v17, v17, v17 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v20, v20, v20 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v21, v21, v21 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v23, v23, v23 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_cndmask_b32 v16, v16, v20, s90
        v_cndmask_b32 v17, v17, v21, s90
        v_cndmask_b32 v18, v18, v22, s90
        v_cndmask_b32 v19, v19, v23, s90
        s_cmp_eq_u32 s101, 0
        s_cbranch_scc1 .Lstore16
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
        v_mov_b32 v4, 0
        v_maximum_f32 v17, v17, v4
        v_mul_f32 v5, 0x3d800000, v17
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
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v11, v7, vcc_lo
        v_mul_f32 v17, 0x41800000, v17
        v_mul_f32 v17, v17, v17
        v_mov_b32 v4, 0
        v_maximum_f32 v18, v18, v4
        v_mul_f32 v5, 0x3d800000, v18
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
        s_wait_alu 0xfffd
        v_cndmask_b32 v18, v11, v7, vcc_lo
        v_mul_f32 v18, 0x41800000, v18
        v_mul_f32 v18, v18, v18
        v_mov_b32 v4, 0
        v_maximum_f32 v19, v19, v4
        v_mul_f32 v5, 0x3d800000, v19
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
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v11, v7, vcc_lo
        v_mul_f32 v19, 0x41800000, v19
        v_mul_f32 v19, v19, v19
.Lstore16:
        v_and_b32 v4, 1, v0
        v_lshlrev_b32 v4, 2, v4
        v_lshrrev_b32 v5, 1, v0
        v_mul_u32_u24 v6, s18, v5
        v_lshl_add_u32 v6, v4, 2, v6
        v_cmp_gt_u32 vcc_lo, s22, v5
        s_and_saveexec_b32 s98, vcc_lo
        v_cmp_gt_u32 vcc_lo, s97, v4
        s_and_saveexec_b32 s98, vcc_lo
        global_store_dwordx4 v6, v[16:19], s[8:9]
        s_wait_storecnt 0x0
        s_branch .Ldone
.Ldone:
        s_endpgm
