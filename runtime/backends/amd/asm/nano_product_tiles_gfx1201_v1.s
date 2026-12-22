// =============================================================================
// File: nano_product_tiles_gfx1201_v1.s
// Description: Nano matrix products of four matrix rows and eight token rows a wave over unmodified blocks.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_product_tiles_gfx1201_v1.s
// =============================================================================

        .text
        // weights, inputs, output, turns of 256 columns, GGUF type, indexed lane table
        // tile records, tiles, 2^32 / tiles rounded up, bytes between output rows
        // a record: weight bytes, output bytes, live token rows, 0, eight input offsets
        // type bit 31 stores (16 * tanh(max(sum, 0) / 16))^2 instead of the row sum
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_mov_b32 s60, ttmp9
        v_lshlrev_b32 v1, 2, v0
        v_mov_b32 v3, 0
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
        s_cmp_eq_u32 s11, 14
        s_cbranch_scc1 .Ltype14
        s_cmp_eq_u32 s11, 39
        s_cbranch_scc1 .Ltype39
        s_cmp_eq_u32 s11, 8
        s_cbranch_scc1 .Ltype8
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc1 .Ltype0
        s_cmp_eq_u32 s11, 30
        s_cbranch_scc1 .Ltype30
        s_cmp_eq_u32 s11, 21
        s_cbranch_scc1 .Ltype21
        s_cmp_eq_u32 s11, 18
        s_cbranch_scc1 .Ltype18
        s_branch .Ldone
.Ltype14:
        s_mul_i32 s62, s10, 210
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
        v_mov_b32 v2, v0
        s_mov_b32 s64, 0x000f000f
        s_mov_b32 s65, 0x00f000f0
        s_mov_b32 s66, 0xe420e420
        s_mov_b32 s67, 0xd600d600
        s_mov_b32 s68, 0x00300030
        s_mov_b32 s69, 0x03000300
        s_mov_b32 s70, 0xe480e480
        v_mov_b32 v4, 0x80000000
        v_lshrrev_b32 v7, 4, v0
        v_mul_u32_u24 v7, 0x00010001, v7
        v_add_u32 v5, 0x0c020c00, v7
        v_add_u32 v6, 0x0c060c04, v7
.Lturn14:
        global_load_ubyte v64, v2, s[36:37]
        global_load_ubyte v65, v2, s[36:37] offset:32
        global_load_ubyte v66, v2, s[36:37] offset:64
        global_load_ubyte v67, v2, s[36:37] offset:96
        global_load_ubyte v68, v2, s[36:37] offset:128
        global_load_ubyte v69, v2, s[36:37] offset:160
        global_load_dwordx4 v[70:73], v3, s[36:37] offset:192
        global_load_ushort v74, v3, s[36:37] offset:208
        global_load_ubyte v75, v2, s[38:39]
        global_load_ubyte v76, v2, s[38:39] offset:32
        global_load_ubyte v77, v2, s[38:39] offset:64
        global_load_ubyte v78, v2, s[38:39] offset:96
        global_load_ubyte v79, v2, s[38:39] offset:128
        global_load_ubyte v80, v2, s[38:39] offset:160
        global_load_dwordx4 v[81:84], v3, s[38:39] offset:192
        global_load_ushort v85, v3, s[38:39] offset:208
        global_load_ubyte v86, v2, s[40:41]
        global_load_ubyte v87, v2, s[40:41] offset:32
        global_load_ubyte v88, v2, s[40:41] offset:64
        global_load_ubyte v89, v2, s[40:41] offset:96
        global_load_ubyte v90, v2, s[40:41] offset:128
        global_load_ubyte v91, v2, s[40:41] offset:160
        global_load_dwordx4 v[92:95], v3, s[40:41] offset:192
        global_load_ushort v96, v3, s[40:41] offset:208
        global_load_ubyte v97, v2, s[42:43]
        global_load_ubyte v98, v2, s[42:43] offset:32
        global_load_ubyte v99, v2, s[42:43] offset:64
        global_load_ubyte v100, v2, s[42:43] offset:96
        global_load_ubyte v101, v2, s[42:43] offset:128
        global_load_ubyte v102, v2, s[42:43] offset:160
        global_load_dwordx4 v[103:106], v3, s[42:43] offset:192
        global_load_ushort v107, v3, s[42:43] offset:208
        global_load_dword v48, v1, s[44:45]
        global_load_dword v49, v1, s[46:47]
        global_load_dword v50, v1, s[48:49]
        global_load_dword v51, v1, s[50:51]
        global_load_dword v52, v1, s[52:53]
        global_load_dword v53, v1, s[54:55]
        global_load_dword v54, v1, s[56:57]
        global_load_dword v55, v1, s[58:59]
        global_load_dword v56, v1, s[44:45] offset:128
        global_load_dword v57, v1, s[46:47] offset:128
        global_load_dword v58, v1, s[48:49] offset:128
        global_load_dword v59, v1, s[50:51] offset:128
        global_load_dword v60, v1, s[52:53] offset:128
        global_load_dword v61, v1, s[54:55] offset:128
        global_load_dword v62, v1, s[56:57] offset:128
        global_load_dword v63, v1, s[58:59] offset:128
        s_wait_loadcnt 0x10
        v_lshl_or_b32 v12, v65, 16, v64
        v_mul_u32_u24 v13, 0x00040010, v68
        v_and_or_b32 v14, v13, s68, 0x64006400
        v_and_or_b32 v108, v12, s64, v14
        v_pk_add_f16 v108, v108, s66
        v_and_or_b32 v14, v13, s69, 0x54005400
        v_and_or_b32 v109, v12, s65, v14
        v_pk_add_f16 v109, v109, s67
        v_perm_b32 v112, v71, v70, v5
        v_xor_b32 v112, 0x64806480, v112
        v_pk_add_f16 v112, v112, s70
        v_perm_b32 v113, v71, v70, v6
        v_xor_b32 v113, 0x64806480, v113
        v_pk_add_f16 v113, v113, s70
        v_lshl_or_b32 v12, v67, 16, v66
        v_mul_u32_u24 v13, 0x00040010, v69
        v_and_or_b32 v14, v13, s68, 0x64006400
        v_and_or_b32 v110, v12, s64, v14
        v_pk_add_f16 v110, v110, s66
        v_and_or_b32 v14, v13, s69, 0x54005400
        v_and_or_b32 v111, v12, s65, v14
        v_pk_add_f16 v111, v111, s67
        v_perm_b32 v114, v73, v72, v5
        v_xor_b32 v114, 0x64806480, v114
        v_pk_add_f16 v114, v114, s70
        v_perm_b32 v115, v73, v72, v6
        v_xor_b32 v115, 0x64806480, v115
        v_pk_add_f16 v115, v115, s70
        v_cvt_f32_f16 v116, v74
        v_lshl_or_b32 v12, v76, 16, v75
        v_mul_u32_u24 v13, 0x00040010, v79
        v_and_or_b32 v14, v13, s68, 0x64006400
        v_and_or_b32 v117, v12, s64, v14
        v_pk_add_f16 v117, v117, s66
        v_and_or_b32 v14, v13, s69, 0x54005400
        v_and_or_b32 v118, v12, s65, v14
        v_pk_add_f16 v118, v118, s67
        v_perm_b32 v121, v82, v81, v5
        v_xor_b32 v121, 0x64806480, v121
        v_pk_add_f16 v121, v121, s70
        v_perm_b32 v122, v82, v81, v6
        v_xor_b32 v122, 0x64806480, v122
        v_pk_add_f16 v122, v122, s70
        v_lshl_or_b32 v12, v78, 16, v77
        v_mul_u32_u24 v13, 0x00040010, v80
        v_and_or_b32 v14, v13, s68, 0x64006400
        v_and_or_b32 v119, v12, s64, v14
        v_pk_add_f16 v119, v119, s66
        v_and_or_b32 v14, v13, s69, 0x54005400
        v_and_or_b32 v120, v12, s65, v14
        v_pk_add_f16 v120, v120, s67
        v_perm_b32 v123, v84, v83, v5
        v_xor_b32 v123, 0x64806480, v123
        v_pk_add_f16 v123, v123, s70
        v_perm_b32 v124, v84, v83, v6
        v_xor_b32 v124, 0x64806480, v124
        v_pk_add_f16 v124, v124, s70
        v_cvt_f32_f16 v125, v85
        v_lshl_or_b32 v12, v87, 16, v86
        v_mul_u32_u24 v13, 0x00040010, v90
        v_and_or_b32 v14, v13, s68, 0x64006400
        v_and_or_b32 v126, v12, s64, v14
        v_pk_add_f16 v126, v126, s66
        v_and_or_b32 v14, v13, s69, 0x54005400
        v_and_or_b32 v127, v12, s65, v14
        v_pk_add_f16 v127, v127, s67
        v_perm_b32 v130, v93, v92, v5
        v_xor_b32 v130, 0x64806480, v130
        v_pk_add_f16 v130, v130, s70
        v_perm_b32 v131, v93, v92, v6
        v_xor_b32 v131, 0x64806480, v131
        v_pk_add_f16 v131, v131, s70
        v_lshl_or_b32 v12, v89, 16, v88
        v_mul_u32_u24 v13, 0x00040010, v91
        v_and_or_b32 v14, v13, s68, 0x64006400
        v_and_or_b32 v128, v12, s64, v14
        v_pk_add_f16 v128, v128, s66
        v_and_or_b32 v14, v13, s69, 0x54005400
        v_and_or_b32 v129, v12, s65, v14
        v_pk_add_f16 v129, v129, s67
        v_perm_b32 v132, v95, v94, v5
        v_xor_b32 v132, 0x64806480, v132
        v_pk_add_f16 v132, v132, s70
        v_perm_b32 v133, v95, v94, v6
        v_xor_b32 v133, 0x64806480, v133
        v_pk_add_f16 v133, v133, s70
        v_cvt_f32_f16 v134, v96
        v_lshl_or_b32 v12, v98, 16, v97
        v_mul_u32_u24 v13, 0x00040010, v101
        v_and_or_b32 v14, v13, s68, 0x64006400
        v_and_or_b32 v135, v12, s64, v14
        v_pk_add_f16 v135, v135, s66
        v_and_or_b32 v14, v13, s69, 0x54005400
        v_and_or_b32 v136, v12, s65, v14
        v_pk_add_f16 v136, v136, s67
        v_perm_b32 v139, v104, v103, v5
        v_xor_b32 v139, 0x64806480, v139
        v_pk_add_f16 v139, v139, s70
        v_perm_b32 v140, v104, v103, v6
        v_xor_b32 v140, 0x64806480, v140
        v_pk_add_f16 v140, v140, s70
        v_lshl_or_b32 v12, v100, 16, v99
        v_mul_u32_u24 v13, 0x00040010, v102
        v_and_or_b32 v14, v13, s68, 0x64006400
        v_and_or_b32 v137, v12, s64, v14
        v_pk_add_f16 v137, v137, s66
        v_and_or_b32 v14, v13, s69, 0x54005400
        v_and_or_b32 v138, v12, s65, v14
        v_pk_add_f16 v138, v138, s67
        v_perm_b32 v141, v106, v105, v5
        v_xor_b32 v141, 0x64806480, v141
        v_pk_add_f16 v141, v141, s70
        v_perm_b32 v142, v106, v105, v6
        v_xor_b32 v142, 0x64806480, v142
        v_pk_add_f16 v142, v142, s70
        v_cvt_f32_f16 v143, v107
        v_fma_mix_f32 v12, v112, v116, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v8, v108, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v13, v121, v125, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v9, v117, v13, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v14, v130, v134, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v126, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v15, v139, v143, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v11, v135, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[44:45] offset:256
        global_load_dword v49, v1, s[46:47] offset:256
        global_load_dword v50, v1, s[48:49] offset:256
        global_load_dword v51, v1, s[50:51] offset:256
        global_load_dword v52, v1, s[52:53] offset:256
        global_load_dword v53, v1, s[54:55] offset:256
        global_load_dword v54, v1, s[56:57] offset:256
        global_load_dword v55, v1, s[58:59] offset:256
        v_fma_mix_f32 v12, v112, v116, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v8, v108, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v13, v121, v125, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v9, v117, v13, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v14, v130, v134, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v126, v14, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v15, v139, v143, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v11, v135, v15, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[44:45] offset:384
        global_load_dword v57, v1, s[46:47] offset:384
        global_load_dword v58, v1, s[48:49] offset:384
        global_load_dword v59, v1, s[50:51] offset:384
        global_load_dword v60, v1, s[52:53] offset:384
        global_load_dword v61, v1, s[54:55] offset:384
        global_load_dword v62, v1, s[56:57] offset:384
        global_load_dword v63, v1, s[58:59] offset:384
        v_fma_mix_f32 v12, v113, v116, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v8, v109, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v13, v122, v125, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v9, v118, v13, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v14, v131, v134, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v127, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v15, v140, v143, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v11, v136, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[44:45] offset:512
        global_load_dword v49, v1, s[46:47] offset:512
        global_load_dword v50, v1, s[48:49] offset:512
        global_load_dword v51, v1, s[50:51] offset:512
        global_load_dword v52, v1, s[52:53] offset:512
        global_load_dword v53, v1, s[54:55] offset:512
        global_load_dword v54, v1, s[56:57] offset:512
        global_load_dword v55, v1, s[58:59] offset:512
        v_fma_mix_f32 v12, v113, v116, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v8, v109, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v13, v122, v125, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v9, v118, v13, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v14, v131, v134, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v127, v14, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v15, v140, v143, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v11, v136, v15, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[44:45] offset:640
        global_load_dword v57, v1, s[46:47] offset:640
        global_load_dword v58, v1, s[48:49] offset:640
        global_load_dword v59, v1, s[50:51] offset:640
        global_load_dword v60, v1, s[52:53] offset:640
        global_load_dword v61, v1, s[54:55] offset:640
        global_load_dword v62, v1, s[56:57] offset:640
        global_load_dword v63, v1, s[58:59] offset:640
        v_fma_mix_f32 v12, v114, v116, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v8, v110, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v13, v123, v125, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v9, v119, v13, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v14, v132, v134, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v128, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v15, v141, v143, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v11, v137, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[44:45] offset:768
        global_load_dword v49, v1, s[46:47] offset:768
        global_load_dword v50, v1, s[48:49] offset:768
        global_load_dword v51, v1, s[50:51] offset:768
        global_load_dword v52, v1, s[52:53] offset:768
        global_load_dword v53, v1, s[54:55] offset:768
        global_load_dword v54, v1, s[56:57] offset:768
        global_load_dword v55, v1, s[58:59] offset:768
        v_fma_mix_f32 v12, v114, v116, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v8, v110, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v13, v123, v125, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v9, v119, v13, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v14, v132, v134, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v128, v14, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v15, v141, v143, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v11, v137, v15, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[44:45] offset:896
        global_load_dword v57, v1, s[46:47] offset:896
        global_load_dword v58, v1, s[48:49] offset:896
        global_load_dword v59, v1, s[50:51] offset:896
        global_load_dword v60, v1, s[52:53] offset:896
        global_load_dword v61, v1, s[54:55] offset:896
        global_load_dword v62, v1, s[56:57] offset:896
        global_load_dword v63, v1, s[58:59] offset:896
        v_fma_mix_f32 v12, v115, v116, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v8, v111, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v13, v124, v125, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v9, v120, v13, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v14, v133, v134, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v129, v14, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v15, v142, v143, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v11, v138, v15, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        v_fma_mix_f32 v12, v115, v116, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v8, v111, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v13, v124, v125, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v9, v120, v13, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v14, v133, v134, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v10, v129, v14, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v15, v142, v143, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v11, v138, v15, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 210, v2
        v_add_u32 v3, 210, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn14
        s_branch .Lreduce
.Ltype39:
        s_mul_i32 s62, s10, 136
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
        v_and_b32 v2, 15, v0
        v_mov_b32 v4, 0x80000000
        v_lshrrev_b32 v5, 4, v0
        v_lshlrev_b32 v5, 2, v5
        v_sub_u32 v5, 8, v5
        v_mov_b32 v6, 0x00400000
        s_mov_b32 s64, 0x07000700
        s_mov_b32 s65, 0x46444240
        s_mov_b32 s66, 0x3e3c3800
        s_mov_b32 s67, 0x80008000
.Lturn39:
        global_load_ubyte v64, v3, s[36:37]
        global_load_ubyte v65, v2, s[36:37] offset:1
        global_load_ubyte v66, v3, s[38:39]
        global_load_ubyte v67, v2, s[38:39] offset:1
        global_load_ubyte v68, v3, s[40:41]
        global_load_ubyte v69, v2, s[40:41] offset:1
        global_load_ubyte v70, v3, s[42:43]
        global_load_ubyte v71, v2, s[42:43] offset:1
        global_load_dword v48, v1, s[44:45]
        global_load_dword v49, v1, s[46:47]
        global_load_dword v50, v1, s[48:49]
        global_load_dword v51, v1, s[50:51]
        global_load_dword v52, v1, s[52:53]
        global_load_dword v53, v1, s[54:55]
        global_load_dword v54, v1, s[56:57]
        global_load_dword v55, v1, s[58:59]
        global_load_ubyte v72, v3, s[36:37] offset:17
        global_load_ubyte v73, v2, s[36:37] offset:18
        global_load_ubyte v74, v3, s[38:39] offset:17
        global_load_ubyte v75, v2, s[38:39] offset:18
        global_load_ubyte v76, v3, s[40:41] offset:17
        global_load_ubyte v77, v2, s[40:41] offset:18
        global_load_ubyte v78, v3, s[42:43] offset:17
        global_load_ubyte v79, v2, s[42:43] offset:18
        global_load_dword v56, v1, s[44:45] offset:128
        global_load_dword v57, v1, s[46:47] offset:128
        global_load_dword v58, v1, s[48:49] offset:128
        global_load_dword v59, v1, s[50:51] offset:128
        global_load_dword v60, v1, s[52:53] offset:128
        global_load_dword v61, v1, s[54:55] offset:128
        global_load_dword v62, v1, s[56:57] offset:128
        global_load_dword v63, v1, s[58:59] offset:128
        global_load_ubyte v80, v3, s[36:37] offset:34
        global_load_ubyte v81, v2, s[36:37] offset:35
        global_load_ubyte v82, v3, s[38:39] offset:34
        global_load_ubyte v83, v2, s[38:39] offset:35
        global_load_ubyte v84, v3, s[40:41] offset:34
        global_load_ubyte v85, v2, s[40:41] offset:35
        global_load_ubyte v86, v3, s[42:43] offset:34
        global_load_ubyte v87, v2, s[42:43] offset:35
        global_load_ubyte v88, v3, s[36:37] offset:51
        global_load_ubyte v89, v2, s[36:37] offset:52
        global_load_ubyte v90, v3, s[38:39] offset:51
        global_load_ubyte v91, v2, s[38:39] offset:52
        global_load_ubyte v92, v3, s[40:41] offset:51
        global_load_ubyte v93, v2, s[40:41] offset:52
        global_load_ubyte v94, v3, s[42:43] offset:51
        global_load_ubyte v95, v2, s[42:43] offset:52
        s_wait_loadcnt 0x28
        v_lshl_or_b32 v12, v67, 16, v65
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v64
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v8, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v66
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v9, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_lshl_or_b32 v12, v71, 16, v69
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v68
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v10, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v70
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v11, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[44:45] offset:256
        global_load_dword v49, v1, s[46:47] offset:256
        global_load_dword v50, v1, s[48:49] offset:256
        global_load_dword v51, v1, s[50:51] offset:256
        global_load_dword v52, v1, s[52:53] offset:256
        global_load_dword v53, v1, s[54:55] offset:256
        global_load_dword v54, v1, s[56:57] offset:256
        global_load_dword v55, v1, s[58:59] offset:256
        s_wait_loadcnt 0x20
        v_lshl_or_b32 v12, v75, 16, v73
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v72
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v8, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v74
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v9, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_lshl_or_b32 v12, v79, 16, v77
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v76
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v10, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v78
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v11, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x18
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[44:45] offset:384
        global_load_dword v57, v1, s[46:47] offset:384
        global_load_dword v58, v1, s[48:49] offset:384
        global_load_dword v59, v1, s[50:51] offset:384
        global_load_dword v60, v1, s[52:53] offset:384
        global_load_dword v61, v1, s[54:55] offset:384
        global_load_dword v62, v1, s[56:57] offset:384
        global_load_dword v63, v1, s[58:59] offset:384
        s_wait_loadcnt 0x18
        v_lshl_or_b32 v12, v83, 16, v81
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v80
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v8, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v82
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v9, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_lshl_or_b32 v12, v87, 16, v85
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v84
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v10, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v86
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v11, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        v_lshl_or_b32 v12, v91, 16, v89
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v88
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v8, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v90
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v9, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_lshl_or_b32 v12, v95, 16, v93
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v92
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v10, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v94
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v11, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_ubyte v64, v3, s[36:37] offset:68
        global_load_ubyte v65, v2, s[36:37] offset:69
        global_load_ubyte v66, v3, s[38:39] offset:68
        global_load_ubyte v67, v2, s[38:39] offset:69
        global_load_ubyte v68, v3, s[40:41] offset:68
        global_load_ubyte v69, v2, s[40:41] offset:69
        global_load_ubyte v70, v3, s[42:43] offset:68
        global_load_ubyte v71, v2, s[42:43] offset:69
        global_load_dword v48, v1, s[44:45] offset:512
        global_load_dword v49, v1, s[46:47] offset:512
        global_load_dword v50, v1, s[48:49] offset:512
        global_load_dword v51, v1, s[50:51] offset:512
        global_load_dword v52, v1, s[52:53] offset:512
        global_load_dword v53, v1, s[54:55] offset:512
        global_load_dword v54, v1, s[56:57] offset:512
        global_load_dword v55, v1, s[58:59] offset:512
        global_load_ubyte v72, v3, s[36:37] offset:85
        global_load_ubyte v73, v2, s[36:37] offset:86
        global_load_ubyte v74, v3, s[38:39] offset:85
        global_load_ubyte v75, v2, s[38:39] offset:86
        global_load_ubyte v76, v3, s[40:41] offset:85
        global_load_ubyte v77, v2, s[40:41] offset:86
        global_load_ubyte v78, v3, s[42:43] offset:85
        global_load_ubyte v79, v2, s[42:43] offset:86
        global_load_dword v56, v1, s[44:45] offset:640
        global_load_dword v57, v1, s[46:47] offset:640
        global_load_dword v58, v1, s[48:49] offset:640
        global_load_dword v59, v1, s[50:51] offset:640
        global_load_dword v60, v1, s[52:53] offset:640
        global_load_dword v61, v1, s[54:55] offset:640
        global_load_dword v62, v1, s[56:57] offset:640
        global_load_dword v63, v1, s[58:59] offset:640
        global_load_ubyte v80, v3, s[36:37] offset:102
        global_load_ubyte v81, v2, s[36:37] offset:103
        global_load_ubyte v82, v3, s[38:39] offset:102
        global_load_ubyte v83, v2, s[38:39] offset:103
        global_load_ubyte v84, v3, s[40:41] offset:102
        global_load_ubyte v85, v2, s[40:41] offset:103
        global_load_ubyte v86, v3, s[42:43] offset:102
        global_load_ubyte v87, v2, s[42:43] offset:103
        global_load_ubyte v88, v3, s[36:37] offset:119
        global_load_ubyte v89, v2, s[36:37] offset:120
        global_load_ubyte v90, v3, s[38:39] offset:119
        global_load_ubyte v91, v2, s[38:39] offset:120
        global_load_ubyte v92, v3, s[40:41] offset:119
        global_load_ubyte v93, v2, s[40:41] offset:120
        global_load_ubyte v94, v3, s[42:43] offset:119
        global_load_ubyte v95, v2, s[42:43] offset:120
        s_wait_loadcnt 0x28
        v_lshl_or_b32 v12, v67, 16, v65
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v64
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v8, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v66
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v9, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_lshl_or_b32 v12, v71, 16, v69
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v68
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v10, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v70
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v11, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[44:45] offset:768
        global_load_dword v49, v1, s[46:47] offset:768
        global_load_dword v50, v1, s[48:49] offset:768
        global_load_dword v51, v1, s[50:51] offset:768
        global_load_dword v52, v1, s[52:53] offset:768
        global_load_dword v53, v1, s[54:55] offset:768
        global_load_dword v54, v1, s[56:57] offset:768
        global_load_dword v55, v1, s[58:59] offset:768
        s_wait_loadcnt 0x20
        v_lshl_or_b32 v12, v75, 16, v73
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v72
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v8, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v74
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v9, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_lshl_or_b32 v12, v79, 16, v77
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v76
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v10, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v78
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v11, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x18
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[44:45] offset:896
        global_load_dword v57, v1, s[46:47] offset:896
        global_load_dword v58, v1, s[48:49] offset:896
        global_load_dword v59, v1, s[50:51] offset:896
        global_load_dword v60, v1, s[52:53] offset:896
        global_load_dword v61, v1, s[54:55] offset:896
        global_load_dword v62, v1, s[56:57] offset:896
        global_load_dword v63, v1, s[58:59] offset:896
        s_wait_loadcnt 0x18
        v_lshl_or_b32 v12, v83, 16, v81
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v80
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v8, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v82
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v9, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_lshl_or_b32 v12, v87, 16, v85
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v84
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v10, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v86
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v11, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        v_lshl_or_b32 v12, v91, 16, v89
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v88
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v8, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v90
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v9, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_lshl_or_b32 v12, v95, 16, v93
        v_lshlrev_b32 v12, v5, v12
        v_and_or_b32 v13, v12, s64, 0x000c000c
        v_perm_b32 v13, s65, s66, v13
        v_lshlrev_b32 v12, 4, v12
        v_and_or_b32 v13, v12, s67, v13
        v_lshlrev_b32 v12, 23, v92
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v10, v13, v12, v4 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_lshlrev_b32 v12, 23, v94
        v_cmp_class_f32 vcc_lo, v12, 0x240
        v_cndmask_b32 v14, 0, v6, vcc_lo
        v_or_b32 v12, v12, v14
        v_fma_mix_f32 v11, v13, v12, v4 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x0
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 136, v2
        v_add_u32 v3, 136, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn39
        s_branch .Lreduce
.Ltype8:
        s_mul_i32 s62, s10, 272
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
        v_mov_b32 v2, v0
.Lturn8:
        global_load_ushort v64, v3, s[36:37]
        global_load_sbyte v65, v2, s[36:37] offset:2
        global_load_ushort v66, v3, s[38:39]
        global_load_sbyte v67, v2, s[38:39] offset:2
        global_load_ushort v68, v3, s[40:41]
        global_load_sbyte v69, v2, s[40:41] offset:2
        global_load_ushort v70, v3, s[42:43]
        global_load_sbyte v71, v2, s[42:43] offset:2
        global_load_dword v48, v1, s[44:45]
        global_load_dword v49, v1, s[46:47]
        global_load_dword v50, v1, s[48:49]
        global_load_dword v51, v1, s[50:51]
        global_load_dword v52, v1, s[52:53]
        global_load_dword v53, v1, s[54:55]
        global_load_dword v54, v1, s[56:57]
        global_load_dword v55, v1, s[58:59]
        global_load_ushort v72, v3, s[36:37] offset:34
        global_load_sbyte v73, v2, s[36:37] offset:36
        global_load_ushort v74, v3, s[38:39] offset:34
        global_load_sbyte v75, v2, s[38:39] offset:36
        global_load_ushort v76, v3, s[40:41] offset:34
        global_load_sbyte v77, v2, s[40:41] offset:36
        global_load_ushort v78, v3, s[42:43] offset:34
        global_load_sbyte v79, v2, s[42:43] offset:36
        global_load_dword v56, v1, s[44:45] offset:128
        global_load_dword v57, v1, s[46:47] offset:128
        global_load_dword v58, v1, s[48:49] offset:128
        global_load_dword v59, v1, s[50:51] offset:128
        global_load_dword v60, v1, s[52:53] offset:128
        global_load_dword v61, v1, s[54:55] offset:128
        global_load_dword v62, v1, s[56:57] offset:128
        global_load_dword v63, v1, s[58:59] offset:128
        global_load_ushort v80, v3, s[36:37] offset:68
        global_load_sbyte v81, v2, s[36:37] offset:70
        global_load_ushort v82, v3, s[38:39] offset:68
        global_load_sbyte v83, v2, s[38:39] offset:70
        global_load_ushort v84, v3, s[40:41] offset:68
        global_load_sbyte v85, v2, s[40:41] offset:70
        global_load_ushort v86, v3, s[42:43] offset:68
        global_load_sbyte v87, v2, s[42:43] offset:70
        global_load_ushort v88, v3, s[36:37] offset:102
        global_load_sbyte v89, v2, s[36:37] offset:104
        global_load_ushort v90, v3, s[38:39] offset:102
        global_load_sbyte v91, v2, s[38:39] offset:104
        global_load_ushort v92, v3, s[40:41] offset:102
        global_load_sbyte v93, v2, s[40:41] offset:104
        global_load_ushort v94, v3, s[42:43] offset:102
        global_load_sbyte v95, v2, s[42:43] offset:104
        s_wait_loadcnt 0x28
        v_cvt_f32_f16 v12, v64
        v_cvt_f32_i32 v13, v65
        v_cvt_f32_f16 v14, v66
        v_cvt_f32_i32 v15, v67
        v_dual_mul_f32 v8, v12, v13 :: v_dual_mul_f32 v9, v14, v15
        v_cvt_f32_f16 v12, v68
        v_cvt_f32_i32 v13, v69
        v_cvt_f32_f16 v14, v70
        v_cvt_f32_i32 v15, v71
        v_dual_mul_f32 v10, v12, v13 :: v_dual_mul_f32 v11, v14, v15
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[44:45] offset:256
        global_load_dword v49, v1, s[46:47] offset:256
        global_load_dword v50, v1, s[48:49] offset:256
        global_load_dword v51, v1, s[50:51] offset:256
        global_load_dword v52, v1, s[52:53] offset:256
        global_load_dword v53, v1, s[54:55] offset:256
        global_load_dword v54, v1, s[56:57] offset:256
        global_load_dword v55, v1, s[58:59] offset:256
        s_wait_loadcnt 0x20
        v_cvt_f32_f16 v12, v72
        v_cvt_f32_i32 v13, v73
        v_cvt_f32_f16 v14, v74
        v_cvt_f32_i32 v15, v75
        v_dual_mul_f32 v8, v12, v13 :: v_dual_mul_f32 v9, v14, v15
        v_cvt_f32_f16 v12, v76
        v_cvt_f32_i32 v13, v77
        v_cvt_f32_f16 v14, v78
        v_cvt_f32_i32 v15, v79
        v_dual_mul_f32 v10, v12, v13 :: v_dual_mul_f32 v11, v14, v15
        s_wait_loadcnt 0x18
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[44:45] offset:384
        global_load_dword v57, v1, s[46:47] offset:384
        global_load_dword v58, v1, s[48:49] offset:384
        global_load_dword v59, v1, s[50:51] offset:384
        global_load_dword v60, v1, s[52:53] offset:384
        global_load_dword v61, v1, s[54:55] offset:384
        global_load_dword v62, v1, s[56:57] offset:384
        global_load_dword v63, v1, s[58:59] offset:384
        s_wait_loadcnt 0x18
        v_cvt_f32_f16 v12, v80
        v_cvt_f32_i32 v13, v81
        v_cvt_f32_f16 v14, v82
        v_cvt_f32_i32 v15, v83
        v_dual_mul_f32 v8, v12, v13 :: v_dual_mul_f32 v9, v14, v15
        v_cvt_f32_f16 v12, v84
        v_cvt_f32_i32 v13, v85
        v_cvt_f32_f16 v14, v86
        v_cvt_f32_i32 v15, v87
        v_dual_mul_f32 v10, v12, v13 :: v_dual_mul_f32 v11, v14, v15
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        v_cvt_f32_f16 v12, v88
        v_cvt_f32_i32 v13, v89
        v_cvt_f32_f16 v14, v90
        v_cvt_f32_i32 v15, v91
        v_dual_mul_f32 v8, v12, v13 :: v_dual_mul_f32 v9, v14, v15
        v_cvt_f32_f16 v12, v92
        v_cvt_f32_i32 v13, v93
        v_cvt_f32_f16 v14, v94
        v_cvt_f32_i32 v15, v95
        v_dual_mul_f32 v10, v12, v13 :: v_dual_mul_f32 v11, v14, v15
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_ushort v64, v3, s[36:37] offset:136
        global_load_sbyte v65, v2, s[36:37] offset:138
        global_load_ushort v66, v3, s[38:39] offset:136
        global_load_sbyte v67, v2, s[38:39] offset:138
        global_load_ushort v68, v3, s[40:41] offset:136
        global_load_sbyte v69, v2, s[40:41] offset:138
        global_load_ushort v70, v3, s[42:43] offset:136
        global_load_sbyte v71, v2, s[42:43] offset:138
        global_load_dword v48, v1, s[44:45] offset:512
        global_load_dword v49, v1, s[46:47] offset:512
        global_load_dword v50, v1, s[48:49] offset:512
        global_load_dword v51, v1, s[50:51] offset:512
        global_load_dword v52, v1, s[52:53] offset:512
        global_load_dword v53, v1, s[54:55] offset:512
        global_load_dword v54, v1, s[56:57] offset:512
        global_load_dword v55, v1, s[58:59] offset:512
        global_load_ushort v72, v3, s[36:37] offset:170
        global_load_sbyte v73, v2, s[36:37] offset:172
        global_load_ushort v74, v3, s[38:39] offset:170
        global_load_sbyte v75, v2, s[38:39] offset:172
        global_load_ushort v76, v3, s[40:41] offset:170
        global_load_sbyte v77, v2, s[40:41] offset:172
        global_load_ushort v78, v3, s[42:43] offset:170
        global_load_sbyte v79, v2, s[42:43] offset:172
        global_load_dword v56, v1, s[44:45] offset:640
        global_load_dword v57, v1, s[46:47] offset:640
        global_load_dword v58, v1, s[48:49] offset:640
        global_load_dword v59, v1, s[50:51] offset:640
        global_load_dword v60, v1, s[52:53] offset:640
        global_load_dword v61, v1, s[54:55] offset:640
        global_load_dword v62, v1, s[56:57] offset:640
        global_load_dword v63, v1, s[58:59] offset:640
        global_load_ushort v80, v3, s[36:37] offset:204
        global_load_sbyte v81, v2, s[36:37] offset:206
        global_load_ushort v82, v3, s[38:39] offset:204
        global_load_sbyte v83, v2, s[38:39] offset:206
        global_load_ushort v84, v3, s[40:41] offset:204
        global_load_sbyte v85, v2, s[40:41] offset:206
        global_load_ushort v86, v3, s[42:43] offset:204
        global_load_sbyte v87, v2, s[42:43] offset:206
        global_load_ushort v88, v3, s[36:37] offset:238
        global_load_sbyte v89, v2, s[36:37] offset:240
        global_load_ushort v90, v3, s[38:39] offset:238
        global_load_sbyte v91, v2, s[38:39] offset:240
        global_load_ushort v92, v3, s[40:41] offset:238
        global_load_sbyte v93, v2, s[40:41] offset:240
        global_load_ushort v94, v3, s[42:43] offset:238
        global_load_sbyte v95, v2, s[42:43] offset:240
        s_wait_loadcnt 0x28
        v_cvt_f32_f16 v12, v64
        v_cvt_f32_i32 v13, v65
        v_cvt_f32_f16 v14, v66
        v_cvt_f32_i32 v15, v67
        v_dual_mul_f32 v8, v12, v13 :: v_dual_mul_f32 v9, v14, v15
        v_cvt_f32_f16 v12, v68
        v_cvt_f32_i32 v13, v69
        v_cvt_f32_f16 v14, v70
        v_cvt_f32_i32 v15, v71
        v_dual_mul_f32 v10, v12, v13 :: v_dual_mul_f32 v11, v14, v15
        s_wait_loadcnt 0x20
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[44:45] offset:768
        global_load_dword v49, v1, s[46:47] offset:768
        global_load_dword v50, v1, s[48:49] offset:768
        global_load_dword v51, v1, s[50:51] offset:768
        global_load_dword v52, v1, s[52:53] offset:768
        global_load_dword v53, v1, s[54:55] offset:768
        global_load_dword v54, v1, s[56:57] offset:768
        global_load_dword v55, v1, s[58:59] offset:768
        s_wait_loadcnt 0x20
        v_cvt_f32_f16 v12, v72
        v_cvt_f32_i32 v13, v73
        v_cvt_f32_f16 v14, v74
        v_cvt_f32_i32 v15, v75
        v_dual_mul_f32 v8, v12, v13 :: v_dual_mul_f32 v9, v14, v15
        v_cvt_f32_f16 v12, v76
        v_cvt_f32_i32 v13, v77
        v_cvt_f32_f16 v14, v78
        v_cvt_f32_i32 v15, v79
        v_dual_mul_f32 v10, v12, v13 :: v_dual_mul_f32 v11, v14, v15
        s_wait_loadcnt 0x18
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[44:45] offset:896
        global_load_dword v57, v1, s[46:47] offset:896
        global_load_dword v58, v1, s[48:49] offset:896
        global_load_dword v59, v1, s[50:51] offset:896
        global_load_dword v60, v1, s[52:53] offset:896
        global_load_dword v61, v1, s[54:55] offset:896
        global_load_dword v62, v1, s[56:57] offset:896
        global_load_dword v63, v1, s[58:59] offset:896
        s_wait_loadcnt 0x18
        v_cvt_f32_f16 v12, v80
        v_cvt_f32_i32 v13, v81
        v_cvt_f32_f16 v14, v82
        v_cvt_f32_i32 v15, v83
        v_dual_mul_f32 v8, v12, v13 :: v_dual_mul_f32 v9, v14, v15
        v_cvt_f32_f16 v12, v84
        v_cvt_f32_i32 v13, v85
        v_cvt_f32_f16 v14, v86
        v_cvt_f32_i32 v15, v87
        v_dual_mul_f32 v10, v12, v13 :: v_dual_mul_f32 v11, v14, v15
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        v_cvt_f32_f16 v12, v88
        v_cvt_f32_i32 v13, v89
        v_cvt_f32_f16 v14, v90
        v_cvt_f32_i32 v15, v91
        v_dual_mul_f32 v8, v12, v13 :: v_dual_mul_f32 v9, v14, v15
        v_cvt_f32_f16 v12, v92
        v_cvt_f32_i32 v13, v93
        v_cvt_f32_f16 v14, v94
        v_cvt_f32_i32 v15, v95
        v_dual_mul_f32 v10, v12, v13 :: v_dual_mul_f32 v11, v14, v15
        s_wait_loadcnt 0x0
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 272, v2
        v_add_u32 v3, 272, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn8
        s_branch .Lreduce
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
        v_add_u32 v3, 1024, v3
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
        v_add_u32 v3, 512, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn30
        s_branch .Lreduce
.Ltype21:
        s_mul_i32 s62, s10, 110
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
        v_lshrrev_b32 v2, 2, v0
        v_and_b32 v4, 3, v0
        v_lshrrev_b32 v5, 2, v0
        v_sub_u32 v6, 31, v0
        s_mov_b32 s64, 0x7fffffff
.Lturn21:
        global_load_ushort v64, v3, s[36:37]
        global_load_dwordx2 v[65:66], v3, s[36:37] offset:66
        global_load_dwordx4 v[67:70], v3, s[36:37] offset:74
        global_load_dwordx4 v[71:74], v3, s[36:37] offset:90
        global_load_dword v75, v3, s[36:37] offset:106
        global_load_ubyte v76, v2, s[36:37] offset:2
        global_load_ubyte v77, v2, s[36:37] offset:10
        global_load_ubyte v78, v2, s[36:37] offset:18
        global_load_ubyte v79, v2, s[36:37] offset:26
        global_load_ubyte v80, v2, s[36:37] offset:34
        global_load_ubyte v81, v2, s[36:37] offset:42
        global_load_ubyte v82, v2, s[36:37] offset:50
        global_load_ubyte v83, v2, s[36:37] offset:58
        global_load_ushort v84, v3, s[38:39]
        global_load_dwordx2 v[85:86], v3, s[38:39] offset:66
        global_load_dwordx4 v[87:90], v3, s[38:39] offset:74
        global_load_dwordx4 v[91:94], v3, s[38:39] offset:90
        global_load_dword v95, v3, s[38:39] offset:106
        global_load_ubyte v96, v2, s[38:39] offset:2
        global_load_ubyte v97, v2, s[38:39] offset:10
        global_load_ubyte v98, v2, s[38:39] offset:18
        global_load_ubyte v99, v2, s[38:39] offset:26
        global_load_ubyte v100, v2, s[38:39] offset:34
        global_load_ubyte v101, v2, s[38:39] offset:42
        global_load_ubyte v102, v2, s[38:39] offset:50
        global_load_ubyte v103, v2, s[38:39] offset:58
        global_load_ushort v104, v3, s[40:41]
        global_load_dwordx2 v[105:106], v3, s[40:41] offset:66
        global_load_dwordx4 v[107:110], v3, s[40:41] offset:74
        global_load_dwordx4 v[111:114], v3, s[40:41] offset:90
        global_load_dword v115, v3, s[40:41] offset:106
        global_load_ubyte v116, v2, s[40:41] offset:2
        global_load_ubyte v117, v2, s[40:41] offset:10
        global_load_ubyte v118, v2, s[40:41] offset:18
        global_load_ubyte v119, v2, s[40:41] offset:26
        global_load_ubyte v120, v2, s[40:41] offset:34
        global_load_ubyte v121, v2, s[40:41] offset:42
        global_load_ubyte v122, v2, s[40:41] offset:50
        global_load_ubyte v123, v2, s[40:41] offset:58
        global_load_ushort v124, v3, s[42:43]
        global_load_dwordx2 v[125:126], v3, s[42:43] offset:66
        global_load_dwordx4 v[127:130], v3, s[42:43] offset:74
        global_load_dwordx4 v[131:134], v3, s[42:43] offset:90
        global_load_dword v135, v3, s[42:43] offset:106
        global_load_ubyte v136, v2, s[42:43] offset:2
        global_load_ubyte v137, v2, s[42:43] offset:10
        global_load_ubyte v138, v2, s[42:43] offset:18
        global_load_ubyte v139, v2, s[42:43] offset:26
        global_load_ubyte v140, v2, s[42:43] offset:34
        global_load_ubyte v141, v2, s[42:43] offset:42
        global_load_ubyte v142, v2, s[42:43] offset:50
        global_load_ubyte v143, v2, s[42:43] offset:58
        global_load_dword v48, v1, s[44:45]
        global_load_dword v49, v1, s[46:47]
        global_load_dword v50, v1, s[48:49]
        global_load_dword v51, v1, s[50:51]
        global_load_dword v52, v1, s[52:53]
        global_load_dword v53, v1, s[54:55]
        global_load_dword v54, v1, s[56:57]
        global_load_dword v55, v1, s[58:59]
        s_wait_loadcnt 0x8
        v_cvt_f32_f16 v64, v64
        v_lshrrev_b32 v65, v5, v65
        v_lshrrev_b32 v66, v5, v66
        v_cvt_f32_f16 v84, v84
        v_lshrrev_b32 v85, v5, v85
        v_lshrrev_b32 v86, v5, v86
        v_cvt_f32_f16 v104, v104
        v_lshrrev_b32 v105, v5, v105
        v_lshrrev_b32 v106, v5, v106
        v_cvt_f32_f16 v124, v124
        v_lshrrev_b32 v125, v5, v125
        v_lshrrev_b32 v126, v5, v126
        v_bfe_u32 v12, v65, 0, 1
        v_lshl_or_b32 v76, v12, 8, v76
        v_lshl_add_u32 v76, v76, 2, v4
        global_load_ubyte v76, v76, s[12:13] offset:4224
        v_bfe_u32 v12, v85, 0, 1
        v_lshl_or_b32 v96, v12, 8, v96
        v_lshl_add_u32 v96, v96, 2, v4
        global_load_ubyte v96, v96, s[12:13] offset:4224
        v_bfe_u32 v12, v105, 0, 1
        v_lshl_or_b32 v116, v12, 8, v116
        v_lshl_add_u32 v116, v116, 2, v4
        global_load_ubyte v116, v116, s[12:13] offset:4224
        v_bfe_u32 v12, v125, 0, 1
        v_lshl_or_b32 v136, v12, 8, v136
        v_lshl_add_u32 v136, v136, 2, v4
        global_load_ubyte v136, v136, s[12:13] offset:4224
        v_bfe_u32 v12, v65, 8, 1
        v_lshl_or_b32 v77, v12, 8, v77
        v_lshl_add_u32 v77, v77, 2, v4
        global_load_ubyte v77, v77, s[12:13] offset:4224
        v_bfe_u32 v12, v85, 8, 1
        v_lshl_or_b32 v97, v12, 8, v97
        v_lshl_add_u32 v97, v97, 2, v4
        global_load_ubyte v97, v97, s[12:13] offset:4224
        v_bfe_u32 v12, v105, 8, 1
        v_lshl_or_b32 v117, v12, 8, v117
        v_lshl_add_u32 v117, v117, 2, v4
        global_load_ubyte v117, v117, s[12:13] offset:4224
        v_bfe_u32 v12, v125, 8, 1
        v_lshl_or_b32 v137, v12, 8, v137
        v_lshl_add_u32 v137, v137, 2, v4
        global_load_ubyte v137, v137, s[12:13] offset:4224
        v_bfe_u32 v12, v65, 16, 1
        v_lshl_or_b32 v78, v12, 8, v78
        v_lshl_add_u32 v78, v78, 2, v4
        global_load_ubyte v78, v78, s[12:13] offset:4224
        v_bfe_u32 v12, v85, 16, 1
        v_lshl_or_b32 v98, v12, 8, v98
        v_lshl_add_u32 v98, v98, 2, v4
        global_load_ubyte v98, v98, s[12:13] offset:4224
        v_bfe_u32 v12, v105, 16, 1
        v_lshl_or_b32 v118, v12, 8, v118
        v_lshl_add_u32 v118, v118, 2, v4
        global_load_ubyte v118, v118, s[12:13] offset:4224
        v_bfe_u32 v12, v125, 16, 1
        v_lshl_or_b32 v138, v12, 8, v138
        v_lshl_add_u32 v138, v138, 2, v4
        global_load_ubyte v138, v138, s[12:13] offset:4224
        v_bfe_u32 v12, v65, 24, 1
        v_lshl_or_b32 v79, v12, 8, v79
        v_lshl_add_u32 v79, v79, 2, v4
        global_load_ubyte v79, v79, s[12:13] offset:4224
        v_bfe_u32 v12, v85, 24, 1
        v_lshl_or_b32 v99, v12, 8, v99
        v_lshl_add_u32 v99, v99, 2, v4
        global_load_ubyte v99, v99, s[12:13] offset:4224
        v_bfe_u32 v12, v105, 24, 1
        v_lshl_or_b32 v119, v12, 8, v119
        v_lshl_add_u32 v119, v119, 2, v4
        global_load_ubyte v119, v119, s[12:13] offset:4224
        v_bfe_u32 v12, v125, 24, 1
        v_lshl_or_b32 v139, v12, 8, v139
        v_lshl_add_u32 v139, v139, 2, v4
        global_load_ubyte v139, v139, s[12:13] offset:4224
        v_bfe_u32 v12, v66, 0, 1
        v_lshl_or_b32 v80, v12, 8, v80
        v_lshl_add_u32 v80, v80, 2, v4
        global_load_ubyte v80, v80, s[12:13] offset:4224
        v_bfe_u32 v12, v86, 0, 1
        v_lshl_or_b32 v100, v12, 8, v100
        v_lshl_add_u32 v100, v100, 2, v4
        global_load_ubyte v100, v100, s[12:13] offset:4224
        v_bfe_u32 v12, v106, 0, 1
        v_lshl_or_b32 v120, v12, 8, v120
        v_lshl_add_u32 v120, v120, 2, v4
        global_load_ubyte v120, v120, s[12:13] offset:4224
        v_bfe_u32 v12, v126, 0, 1
        v_lshl_or_b32 v140, v12, 8, v140
        v_lshl_add_u32 v140, v140, 2, v4
        global_load_ubyte v140, v140, s[12:13] offset:4224
        v_bfe_u32 v12, v66, 8, 1
        v_lshl_or_b32 v81, v12, 8, v81
        v_lshl_add_u32 v81, v81, 2, v4
        global_load_ubyte v81, v81, s[12:13] offset:4224
        v_bfe_u32 v12, v86, 8, 1
        v_lshl_or_b32 v101, v12, 8, v101
        v_lshl_add_u32 v101, v101, 2, v4
        global_load_ubyte v101, v101, s[12:13] offset:4224
        v_bfe_u32 v12, v106, 8, 1
        v_lshl_or_b32 v121, v12, 8, v121
        v_lshl_add_u32 v121, v121, 2, v4
        global_load_ubyte v121, v121, s[12:13] offset:4224
        v_bfe_u32 v12, v126, 8, 1
        v_lshl_or_b32 v141, v12, 8, v141
        v_lshl_add_u32 v141, v141, 2, v4
        global_load_ubyte v141, v141, s[12:13] offset:4224
        v_bfe_u32 v12, v66, 16, 1
        v_lshl_or_b32 v82, v12, 8, v82
        v_lshl_add_u32 v82, v82, 2, v4
        global_load_ubyte v82, v82, s[12:13] offset:4224
        v_bfe_u32 v12, v86, 16, 1
        v_lshl_or_b32 v102, v12, 8, v102
        v_lshl_add_u32 v102, v102, 2, v4
        global_load_ubyte v102, v102, s[12:13] offset:4224
        v_bfe_u32 v12, v106, 16, 1
        v_lshl_or_b32 v122, v12, 8, v122
        v_lshl_add_u32 v122, v122, 2, v4
        global_load_ubyte v122, v122, s[12:13] offset:4224
        v_bfe_u32 v12, v126, 16, 1
        v_lshl_or_b32 v142, v12, 8, v142
        v_lshl_add_u32 v142, v142, 2, v4
        global_load_ubyte v142, v142, s[12:13] offset:4224
        v_bfe_u32 v12, v66, 24, 1
        v_lshl_or_b32 v83, v12, 8, v83
        v_lshl_add_u32 v83, v83, 2, v4
        global_load_ubyte v83, v83, s[12:13] offset:4224
        v_bfe_u32 v12, v86, 24, 1
        v_lshl_or_b32 v103, v12, 8, v103
        v_lshl_add_u32 v103, v103, 2, v4
        global_load_ubyte v103, v103, s[12:13] offset:4224
        v_bfe_u32 v12, v106, 24, 1
        v_lshl_or_b32 v123, v12, 8, v123
        v_lshl_add_u32 v123, v123, 2, v4
        global_load_ubyte v123, v123, s[12:13] offset:4224
        v_bfe_u32 v12, v126, 24, 1
        v_lshl_or_b32 v143, v12, 8, v143
        v_lshl_add_u32 v143, v143, 2, v4
        global_load_ubyte v143, v143, s[12:13] offset:4224
        global_load_dword v56, v1, s[44:45] offset:128
        global_load_dword v57, v1, s[46:47] offset:128
        global_load_dword v58, v1, s[48:49] offset:128
        global_load_dword v59, v1, s[50:51] offset:128
        global_load_dword v60, v1, s[52:53] offset:128
        global_load_dword v61, v1, s[54:55] offset:128
        global_load_dword v62, v1, s[56:57] offset:128
        global_load_dword v63, v1, s[58:59] offset:128
        s_wait_loadcnt 0x24
        v_lshlrev_b32 v12, v6, v67
        v_bfe_u32 v13, v75, 0, 4
        v_cvt_f32_ubyte0 v8, v76
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_lshlrev_b32 v12, v6, v87
        v_bfe_u32 v13, v95, 0, 4
        v_cvt_f32_ubyte0 v9, v96
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_lshlrev_b32 v12, v6, v107
        v_bfe_u32 v13, v115, 0, 4
        v_cvt_f32_ubyte0 v10, v116
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_lshlrev_b32 v12, v6, v127
        v_bfe_u32 v13, v135, 0, 4
        v_cvt_f32_ubyte0 v11, v136
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[44:45] offset:256
        global_load_dword v49, v1, s[46:47] offset:256
        global_load_dword v50, v1, s[48:49] offset:256
        global_load_dword v51, v1, s[50:51] offset:256
        global_load_dword v52, v1, s[52:53] offset:256
        global_load_dword v53, v1, s[54:55] offset:256
        global_load_dword v54, v1, s[56:57] offset:256
        global_load_dword v55, v1, s[58:59] offset:256
        s_wait_loadcnt 0x28
        v_lshlrev_b32 v12, v6, v68
        v_bfe_u32 v13, v75, 4, 4
        v_cvt_f32_ubyte0 v8, v77
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_lshlrev_b32 v12, v6, v88
        v_bfe_u32 v13, v95, 4, 4
        v_cvt_f32_ubyte0 v9, v97
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_lshlrev_b32 v12, v6, v108
        v_bfe_u32 v13, v115, 4, 4
        v_cvt_f32_ubyte0 v10, v117
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_lshlrev_b32 v12, v6, v128
        v_bfe_u32 v13, v135, 4, 4
        v_cvt_f32_ubyte0 v11, v137
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[44:45] offset:384
        global_load_dword v57, v1, s[46:47] offset:384
        global_load_dword v58, v1, s[48:49] offset:384
        global_load_dword v59, v1, s[50:51] offset:384
        global_load_dword v60, v1, s[52:53] offset:384
        global_load_dword v61, v1, s[54:55] offset:384
        global_load_dword v62, v1, s[56:57] offset:384
        global_load_dword v63, v1, s[58:59] offset:384
        v_lshlrev_b32 v12, v6, v69
        v_bfe_u32 v13, v75, 8, 4
        v_cvt_f32_ubyte0 v8, v78
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_lshlrev_b32 v12, v6, v89
        v_bfe_u32 v13, v95, 8, 4
        v_cvt_f32_ubyte0 v9, v98
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_lshlrev_b32 v12, v6, v109
        v_bfe_u32 v13, v115, 8, 4
        v_cvt_f32_ubyte0 v10, v118
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_lshlrev_b32 v12, v6, v129
        v_bfe_u32 v13, v135, 8, 4
        v_cvt_f32_ubyte0 v11, v138
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[44:45] offset:512
        global_load_dword v49, v1, s[46:47] offset:512
        global_load_dword v50, v1, s[48:49] offset:512
        global_load_dword v51, v1, s[50:51] offset:512
        global_load_dword v52, v1, s[52:53] offset:512
        global_load_dword v53, v1, s[54:55] offset:512
        global_load_dword v54, v1, s[56:57] offset:512
        global_load_dword v55, v1, s[58:59] offset:512
        v_lshlrev_b32 v12, v6, v70
        v_bfe_u32 v13, v75, 12, 4
        v_cvt_f32_ubyte0 v8, v79
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_lshlrev_b32 v12, v6, v90
        v_bfe_u32 v13, v95, 12, 4
        v_cvt_f32_ubyte0 v9, v99
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_lshlrev_b32 v12, v6, v110
        v_bfe_u32 v13, v115, 12, 4
        v_cvt_f32_ubyte0 v10, v119
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_lshlrev_b32 v12, v6, v130
        v_bfe_u32 v13, v135, 12, 4
        v_cvt_f32_ubyte0 v11, v139
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[44:45] offset:640
        global_load_dword v57, v1, s[46:47] offset:640
        global_load_dword v58, v1, s[48:49] offset:640
        global_load_dword v59, v1, s[50:51] offset:640
        global_load_dword v60, v1, s[52:53] offset:640
        global_load_dword v61, v1, s[54:55] offset:640
        global_load_dword v62, v1, s[56:57] offset:640
        global_load_dword v63, v1, s[58:59] offset:640
        v_lshlrev_b32 v12, v6, v71
        v_bfe_u32 v13, v75, 16, 4
        v_cvt_f32_ubyte0 v8, v80
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_lshlrev_b32 v12, v6, v91
        v_bfe_u32 v13, v95, 16, 4
        v_cvt_f32_ubyte0 v9, v100
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_lshlrev_b32 v12, v6, v111
        v_bfe_u32 v13, v115, 16, 4
        v_cvt_f32_ubyte0 v10, v120
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_lshlrev_b32 v12, v6, v131
        v_bfe_u32 v13, v135, 16, 4
        v_cvt_f32_ubyte0 v11, v140
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[44:45] offset:768
        global_load_dword v49, v1, s[46:47] offset:768
        global_load_dword v50, v1, s[48:49] offset:768
        global_load_dword v51, v1, s[50:51] offset:768
        global_load_dword v52, v1, s[52:53] offset:768
        global_load_dword v53, v1, s[54:55] offset:768
        global_load_dword v54, v1, s[56:57] offset:768
        global_load_dword v55, v1, s[58:59] offset:768
        v_lshlrev_b32 v12, v6, v72
        v_bfe_u32 v13, v75, 20, 4
        v_cvt_f32_ubyte0 v8, v81
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_lshlrev_b32 v12, v6, v92
        v_bfe_u32 v13, v95, 20, 4
        v_cvt_f32_ubyte0 v9, v101
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_lshlrev_b32 v12, v6, v112
        v_bfe_u32 v13, v115, 20, 4
        v_cvt_f32_ubyte0 v10, v121
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_lshlrev_b32 v12, v6, v132
        v_bfe_u32 v13, v135, 20, 4
        v_cvt_f32_ubyte0 v11, v141
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[44:45] offset:896
        global_load_dword v57, v1, s[46:47] offset:896
        global_load_dword v58, v1, s[48:49] offset:896
        global_load_dword v59, v1, s[50:51] offset:896
        global_load_dword v60, v1, s[52:53] offset:896
        global_load_dword v61, v1, s[54:55] offset:896
        global_load_dword v62, v1, s[56:57] offset:896
        global_load_dword v63, v1, s[58:59] offset:896
        v_lshlrev_b32 v12, v6, v73
        v_bfe_u32 v13, v75, 24, 4
        v_cvt_f32_ubyte0 v8, v82
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_lshlrev_b32 v12, v6, v93
        v_bfe_u32 v13, v95, 24, 4
        v_cvt_f32_ubyte0 v9, v102
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_lshlrev_b32 v12, v6, v113
        v_bfe_u32 v13, v115, 24, 4
        v_cvt_f32_ubyte0 v10, v122
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_lshlrev_b32 v12, v6, v133
        v_bfe_u32 v13, v135, 24, 4
        v_cvt_f32_ubyte0 v11, v142
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        v_lshlrev_b32 v12, v6, v74
        v_bfe_u32 v13, v75, 28, 4
        v_cvt_f32_ubyte0 v8, v83
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_lshlrev_b32 v12, v6, v94
        v_bfe_u32 v13, v95, 28, 4
        v_cvt_f32_ubyte0 v9, v103
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_lshlrev_b32 v12, v6, v114
        v_bfe_u32 v13, v115, 28, 4
        v_cvt_f32_ubyte0 v10, v123
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_lshlrev_b32 v12, v6, v134
        v_bfe_u32 v13, v135, 28, 4
        v_cvt_f32_ubyte0 v11, v143
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 110, v2
        v_add_u32 v3, 110, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn21
        s_branch .Lreduce
.Ltype18:
        s_mul_i32 s62, s10, 98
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
        v_lshrrev_b32 v2, 2, v0
        v_and_b32 v4, 3, v0
        v_lshrrev_b32 v5, 3, v0
        v_mul_u32_u24 v5, 7, v5
        v_and_b32 v6, 7, v0
        v_sub_u32 v6, 31, v6
        s_mov_b32 s64, 0x7fffffff
.Lturn18:
        global_load_ushort v64, v3, s[36:37]
        global_load_dwordx4 v[65:68], v3, s[36:37] offset:66
        global_load_dwordx4 v[69:72], v3, s[36:37] offset:82
        global_load_ubyte v76, v2, s[36:37] offset:2
        global_load_ubyte v77, v2, s[36:37] offset:10
        global_load_ubyte v78, v2, s[36:37] offset:18
        global_load_ubyte v79, v2, s[36:37] offset:26
        global_load_ubyte v80, v2, s[36:37] offset:34
        global_load_ubyte v81, v2, s[36:37] offset:42
        global_load_ubyte v82, v2, s[36:37] offset:50
        global_load_ubyte v83, v2, s[36:37] offset:58
        global_load_ushort v84, v3, s[38:39]
        global_load_dwordx4 v[85:88], v3, s[38:39] offset:66
        global_load_dwordx4 v[89:92], v3, s[38:39] offset:82
        global_load_ubyte v96, v2, s[38:39] offset:2
        global_load_ubyte v97, v2, s[38:39] offset:10
        global_load_ubyte v98, v2, s[38:39] offset:18
        global_load_ubyte v99, v2, s[38:39] offset:26
        global_load_ubyte v100, v2, s[38:39] offset:34
        global_load_ubyte v101, v2, s[38:39] offset:42
        global_load_ubyte v102, v2, s[38:39] offset:50
        global_load_ubyte v103, v2, s[38:39] offset:58
        global_load_ushort v104, v3, s[40:41]
        global_load_dwordx4 v[105:108], v3, s[40:41] offset:66
        global_load_dwordx4 v[109:112], v3, s[40:41] offset:82
        global_load_ubyte v116, v2, s[40:41] offset:2
        global_load_ubyte v117, v2, s[40:41] offset:10
        global_load_ubyte v118, v2, s[40:41] offset:18
        global_load_ubyte v119, v2, s[40:41] offset:26
        global_load_ubyte v120, v2, s[40:41] offset:34
        global_load_ubyte v121, v2, s[40:41] offset:42
        global_load_ubyte v122, v2, s[40:41] offset:50
        global_load_ubyte v123, v2, s[40:41] offset:58
        global_load_ushort v124, v3, s[42:43]
        global_load_dwordx4 v[125:128], v3, s[42:43] offset:66
        global_load_dwordx4 v[129:132], v3, s[42:43] offset:82
        global_load_ubyte v136, v2, s[42:43] offset:2
        global_load_ubyte v137, v2, s[42:43] offset:10
        global_load_ubyte v138, v2, s[42:43] offset:18
        global_load_ubyte v139, v2, s[42:43] offset:26
        global_load_ubyte v140, v2, s[42:43] offset:34
        global_load_ubyte v141, v2, s[42:43] offset:42
        global_load_ubyte v142, v2, s[42:43] offset:50
        global_load_ubyte v143, v2, s[42:43] offset:58
        global_load_dword v48, v1, s[44:45]
        global_load_dword v49, v1, s[46:47]
        global_load_dword v50, v1, s[48:49]
        global_load_dword v51, v1, s[50:51]
        global_load_dword v52, v1, s[52:53]
        global_load_dword v53, v1, s[54:55]
        global_load_dword v54, v1, s[56:57]
        global_load_dword v55, v1, s[58:59]
        s_wait_loadcnt 0x8
        v_cvt_f32_f16 v64, v64
        v_mul_f32 v64, 0x3e800000, v64
        v_cvt_f32_f16 v84, v84
        v_mul_f32 v84, 0x3e800000, v84
        v_cvt_f32_f16 v104, v104
        v_mul_f32 v104, 0x3e800000, v104
        v_cvt_f32_f16 v124, v124
        v_mul_f32 v124, 0x3e800000, v124
        v_lshl_add_u32 v76, v76, 2, v4
        global_load_ubyte v76, v76, s[12:13] offset:4224
        v_lshl_add_u32 v96, v96, 2, v4
        global_load_ubyte v96, v96, s[12:13] offset:4224
        v_lshl_add_u32 v116, v116, 2, v4
        global_load_ubyte v116, v116, s[12:13] offset:4224
        v_lshl_add_u32 v136, v136, 2, v4
        global_load_ubyte v136, v136, s[12:13] offset:4224
        v_lshl_add_u32 v77, v77, 2, v4
        global_load_ubyte v77, v77, s[12:13] offset:4224
        v_lshl_add_u32 v97, v97, 2, v4
        global_load_ubyte v97, v97, s[12:13] offset:4224
        v_lshl_add_u32 v117, v117, 2, v4
        global_load_ubyte v117, v117, s[12:13] offset:4224
        v_lshl_add_u32 v137, v137, 2, v4
        global_load_ubyte v137, v137, s[12:13] offset:4224
        v_lshl_add_u32 v78, v78, 2, v4
        global_load_ubyte v78, v78, s[12:13] offset:4224
        v_lshl_add_u32 v98, v98, 2, v4
        global_load_ubyte v98, v98, s[12:13] offset:4224
        v_lshl_add_u32 v118, v118, 2, v4
        global_load_ubyte v118, v118, s[12:13] offset:4224
        v_lshl_add_u32 v138, v138, 2, v4
        global_load_ubyte v138, v138, s[12:13] offset:4224
        v_lshl_add_u32 v79, v79, 2, v4
        global_load_ubyte v79, v79, s[12:13] offset:4224
        v_lshl_add_u32 v99, v99, 2, v4
        global_load_ubyte v99, v99, s[12:13] offset:4224
        v_lshl_add_u32 v119, v119, 2, v4
        global_load_ubyte v119, v119, s[12:13] offset:4224
        v_lshl_add_u32 v139, v139, 2, v4
        global_load_ubyte v139, v139, s[12:13] offset:4224
        v_lshl_add_u32 v80, v80, 2, v4
        global_load_ubyte v80, v80, s[12:13] offset:4224
        v_lshl_add_u32 v100, v100, 2, v4
        global_load_ubyte v100, v100, s[12:13] offset:4224
        v_lshl_add_u32 v120, v120, 2, v4
        global_load_ubyte v120, v120, s[12:13] offset:4224
        v_lshl_add_u32 v140, v140, 2, v4
        global_load_ubyte v140, v140, s[12:13] offset:4224
        v_lshl_add_u32 v81, v81, 2, v4
        global_load_ubyte v81, v81, s[12:13] offset:4224
        v_lshl_add_u32 v101, v101, 2, v4
        global_load_ubyte v101, v101, s[12:13] offset:4224
        v_lshl_add_u32 v121, v121, 2, v4
        global_load_ubyte v121, v121, s[12:13] offset:4224
        v_lshl_add_u32 v141, v141, 2, v4
        global_load_ubyte v141, v141, s[12:13] offset:4224
        v_lshl_add_u32 v82, v82, 2, v4
        global_load_ubyte v82, v82, s[12:13] offset:4224
        v_lshl_add_u32 v102, v102, 2, v4
        global_load_ubyte v102, v102, s[12:13] offset:4224
        v_lshl_add_u32 v122, v122, 2, v4
        global_load_ubyte v122, v122, s[12:13] offset:4224
        v_lshl_add_u32 v142, v142, 2, v4
        global_load_ubyte v142, v142, s[12:13] offset:4224
        v_lshl_add_u32 v83, v83, 2, v4
        global_load_ubyte v83, v83, s[12:13] offset:4224
        v_lshl_add_u32 v103, v103, 2, v4
        global_load_ubyte v103, v103, s[12:13] offset:4224
        v_lshl_add_u32 v123, v123, 2, v4
        global_load_ubyte v123, v123, s[12:13] offset:4224
        v_lshl_add_u32 v143, v143, 2, v4
        global_load_ubyte v143, v143, s[12:13] offset:4224
        global_load_dword v56, v1, s[44:45] offset:128
        global_load_dword v57, v1, s[46:47] offset:128
        global_load_dword v58, v1, s[48:49] offset:128
        global_load_dword v59, v1, s[50:51] offset:128
        global_load_dword v60, v1, s[52:53] offset:128
        global_load_dword v61, v1, s[54:55] offset:128
        global_load_dword v62, v1, s[56:57] offset:128
        global_load_dword v63, v1, s[58:59] offset:128
        s_wait_loadcnt 0x24
        v_bfe_u32 v12, v65, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v65
        v_cvt_f32_ubyte0 v8, v76
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_bfe_u32 v12, v85, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v85
        v_cvt_f32_ubyte0 v9, v96
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_bfe_u32 v12, v105, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v105
        v_cvt_f32_ubyte0 v10, v116
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_bfe_u32 v12, v125, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v125
        v_cvt_f32_ubyte0 v11, v136
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[44:45] offset:256
        global_load_dword v49, v1, s[46:47] offset:256
        global_load_dword v50, v1, s[48:49] offset:256
        global_load_dword v51, v1, s[50:51] offset:256
        global_load_dword v52, v1, s[52:53] offset:256
        global_load_dword v53, v1, s[54:55] offset:256
        global_load_dword v54, v1, s[56:57] offset:256
        global_load_dword v55, v1, s[58:59] offset:256
        s_wait_loadcnt 0x28
        v_bfe_u32 v12, v66, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v66
        v_cvt_f32_ubyte0 v8, v77
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_bfe_u32 v12, v86, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v86
        v_cvt_f32_ubyte0 v9, v97
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_bfe_u32 v12, v106, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v106
        v_cvt_f32_ubyte0 v10, v117
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_bfe_u32 v12, v126, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v126
        v_cvt_f32_ubyte0 v11, v137
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[44:45] offset:384
        global_load_dword v57, v1, s[46:47] offset:384
        global_load_dword v58, v1, s[48:49] offset:384
        global_load_dword v59, v1, s[50:51] offset:384
        global_load_dword v60, v1, s[52:53] offset:384
        global_load_dword v61, v1, s[54:55] offset:384
        global_load_dword v62, v1, s[56:57] offset:384
        global_load_dword v63, v1, s[58:59] offset:384
        v_bfe_u32 v12, v67, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v67
        v_cvt_f32_ubyte0 v8, v78
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_bfe_u32 v12, v87, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v87
        v_cvt_f32_ubyte0 v9, v98
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_bfe_u32 v12, v107, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v107
        v_cvt_f32_ubyte0 v10, v118
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_bfe_u32 v12, v127, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v127
        v_cvt_f32_ubyte0 v11, v138
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[44:45] offset:512
        global_load_dword v49, v1, s[46:47] offset:512
        global_load_dword v50, v1, s[48:49] offset:512
        global_load_dword v51, v1, s[50:51] offset:512
        global_load_dword v52, v1, s[52:53] offset:512
        global_load_dword v53, v1, s[54:55] offset:512
        global_load_dword v54, v1, s[56:57] offset:512
        global_load_dword v55, v1, s[58:59] offset:512
        v_bfe_u32 v12, v68, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v68
        v_cvt_f32_ubyte0 v8, v79
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_bfe_u32 v12, v88, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v88
        v_cvt_f32_ubyte0 v9, v99
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_bfe_u32 v12, v108, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v108
        v_cvt_f32_ubyte0 v10, v119
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_bfe_u32 v12, v128, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v128
        v_cvt_f32_ubyte0 v11, v139
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[44:45] offset:640
        global_load_dword v57, v1, s[46:47] offset:640
        global_load_dword v58, v1, s[48:49] offset:640
        global_load_dword v59, v1, s[50:51] offset:640
        global_load_dword v60, v1, s[52:53] offset:640
        global_load_dword v61, v1, s[54:55] offset:640
        global_load_dword v62, v1, s[56:57] offset:640
        global_load_dword v63, v1, s[58:59] offset:640
        v_bfe_u32 v12, v69, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v69
        v_cvt_f32_ubyte0 v8, v80
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_bfe_u32 v12, v89, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v89
        v_cvt_f32_ubyte0 v9, v100
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_bfe_u32 v12, v109, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v109
        v_cvt_f32_ubyte0 v10, v120
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_bfe_u32 v12, v129, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v129
        v_cvt_f32_ubyte0 v11, v140
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        global_load_dword v48, v1, s[44:45] offset:768
        global_load_dword v49, v1, s[46:47] offset:768
        global_load_dword v50, v1, s[48:49] offset:768
        global_load_dword v51, v1, s[50:51] offset:768
        global_load_dword v52, v1, s[52:53] offset:768
        global_load_dword v53, v1, s[54:55] offset:768
        global_load_dword v54, v1, s[56:57] offset:768
        global_load_dword v55, v1, s[58:59] offset:768
        v_bfe_u32 v12, v70, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v70
        v_cvt_f32_ubyte0 v8, v81
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_bfe_u32 v12, v90, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v90
        v_cvt_f32_ubyte0 v9, v101
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_bfe_u32 v12, v110, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v110
        v_cvt_f32_ubyte0 v10, v121
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_bfe_u32 v12, v130, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v130
        v_cvt_f32_ubyte0 v11, v141
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        global_load_dword v56, v1, s[44:45] offset:896
        global_load_dword v57, v1, s[46:47] offset:896
        global_load_dword v58, v1, s[48:49] offset:896
        global_load_dword v59, v1, s[50:51] offset:896
        global_load_dword v60, v1, s[52:53] offset:896
        global_load_dword v61, v1, s[54:55] offset:896
        global_load_dword v62, v1, s[56:57] offset:896
        global_load_dword v63, v1, s[58:59] offset:896
        v_bfe_u32 v12, v71, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v71
        v_cvt_f32_ubyte0 v8, v82
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_bfe_u32 v12, v91, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v91
        v_cvt_f32_ubyte0 v9, v102
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_bfe_u32 v12, v111, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v111
        v_cvt_f32_ubyte0 v10, v122
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_bfe_u32 v12, v131, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v131
        v_cvt_f32_ubyte0 v11, v142
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        s_wait_loadcnt 0x8
        v_dual_fmac_f32 v16, v8, v48 :: v_dual_fmac_f32 v21, v9, v49
        v_dual_fmac_f32 v20, v8, v49 :: v_dual_fmac_f32 v17, v9, v48
        v_dual_fmac_f32 v18, v10, v48 :: v_dual_fmac_f32 v23, v11, v49
        v_dual_fmac_f32 v22, v10, v49 :: v_dual_fmac_f32 v19, v11, v48
        v_dual_fmac_f32 v24, v8, v50 :: v_dual_fmac_f32 v29, v9, v51
        v_dual_fmac_f32 v28, v8, v51 :: v_dual_fmac_f32 v25, v9, v50
        v_dual_fmac_f32 v26, v10, v50 :: v_dual_fmac_f32 v31, v11, v51
        v_dual_fmac_f32 v30, v10, v51 :: v_dual_fmac_f32 v27, v11, v50
        v_dual_fmac_f32 v32, v8, v52 :: v_dual_fmac_f32 v37, v9, v53
        v_dual_fmac_f32 v36, v8, v53 :: v_dual_fmac_f32 v33, v9, v52
        v_dual_fmac_f32 v34, v10, v52 :: v_dual_fmac_f32 v39, v11, v53
        v_dual_fmac_f32 v38, v10, v53 :: v_dual_fmac_f32 v35, v11, v52
        v_dual_fmac_f32 v40, v8, v54 :: v_dual_fmac_f32 v45, v9, v55
        v_dual_fmac_f32 v44, v8, v55 :: v_dual_fmac_f32 v41, v9, v54
        v_dual_fmac_f32 v42, v10, v54 :: v_dual_fmac_f32 v47, v11, v55
        v_dual_fmac_f32 v46, v10, v55 :: v_dual_fmac_f32 v43, v11, v54
        v_bfe_u32 v12, v72, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v72
        v_cvt_f32_ubyte0 v8, v83
        v_bfi_b32 v8, s64, v8, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v64, v13
        v_mul_f32 v8, v13, v8
        v_bfe_u32 v12, v92, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v92
        v_cvt_f32_ubyte0 v9, v103
        v_bfi_b32 v9, s64, v9, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v84, v13
        v_mul_f32 v9, v13, v9
        v_bfe_u32 v12, v112, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v112
        v_cvt_f32_ubyte0 v10, v123
        v_bfi_b32 v10, s64, v10, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v104, v13
        v_mul_f32 v10, v13, v10
        v_bfe_u32 v12, v132, v5, 7
        v_bcnt_u32_b32 v13, v12, 0
        v_lshl_or_b32 v12, v13, 7, v12
        v_lshlrev_b32 v12, v6, v12
        v_lshrrev_b32 v13, 28, v132
        v_cvt_f32_ubyte0 v11, v143
        v_bfi_b32 v11, s64, v11, v12
        v_lshl_or_b32 v13, v13, 1, 1
        v_cvt_f32_u32 v13, v13
        v_mul_f32 v13, v124, v13
        v_mul_f32 v11, v13, v11
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_dual_fmac_f32 v16, v8, v56 :: v_dual_fmac_f32 v21, v9, v57
        v_dual_fmac_f32 v20, v8, v57 :: v_dual_fmac_f32 v17, v9, v56
        v_dual_fmac_f32 v18, v10, v56 :: v_dual_fmac_f32 v23, v11, v57
        v_dual_fmac_f32 v22, v10, v57 :: v_dual_fmac_f32 v19, v11, v56
        v_dual_fmac_f32 v24, v8, v58 :: v_dual_fmac_f32 v29, v9, v59
        v_dual_fmac_f32 v28, v8, v59 :: v_dual_fmac_f32 v25, v9, v58
        v_dual_fmac_f32 v26, v10, v58 :: v_dual_fmac_f32 v31, v11, v59
        v_dual_fmac_f32 v30, v10, v59 :: v_dual_fmac_f32 v27, v11, v58
        v_dual_fmac_f32 v32, v8, v60 :: v_dual_fmac_f32 v37, v9, v61
        v_dual_fmac_f32 v36, v8, v61 :: v_dual_fmac_f32 v33, v9, v60
        v_dual_fmac_f32 v34, v10, v60 :: v_dual_fmac_f32 v39, v11, v61
        v_dual_fmac_f32 v38, v10, v61 :: v_dual_fmac_f32 v35, v11, v60
        v_dual_fmac_f32 v40, v8, v62 :: v_dual_fmac_f32 v45, v9, v63
        v_dual_fmac_f32 v44, v8, v63 :: v_dual_fmac_f32 v41, v9, v62
        v_dual_fmac_f32 v42, v10, v62 :: v_dual_fmac_f32 v47, v11, v63
        v_dual_fmac_f32 v46, v10, v63 :: v_dual_fmac_f32 v43, v11, v62
        v_add_u32 v1, 1024, v1
        v_add_u32 v2, 98, v2
        v_add_u32 v3, 98, v3
        s_sub_u32 s10, s10, 1
        s_cmp_lg_u32 s10, 0
        s_cbranch_scc1 .Lturn18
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
