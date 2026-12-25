// =============================================================================
// File: nano_int16_mxfp4_gfx1201_v1.s
// Description: MXFP4 rows by Q16B32 token tiles on the integer matrix unit, stored as FP32 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_int16_mxfp4_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_mov_b32 s60, 0x4b400000
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s24, ttmp9, s13
        s_cmp_eq_u32 s12, 1
        s_cselect_b32 s24, ttmp9, s24
        s_mul_i32 s25, s24, s12
        s_sub_u32 s25, ttmp9, s25
        // s26 the record, s27 the group of rows
        s_cmp_eq_u32 s14, 0
        s_cselect_b32 s26, s24, s25
        s_cselect_b32 s27, s25, s24
        s_lshl_b32 s28, s26, 5
        s_add_u32 s10, s10, s28
        s_addc_u32 s11, s11, 0
        s_load_dwordx8 s[44:51], s[10:11], 0x0
        s_mul_i32 s28, s27, s16
        s_lshl_b32 s28, s28, 5
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s49, 0
        s_cbranch_scc1 .Ldone
        s_add_u32 s4, s4, s44
        s_addc_u32 s5, s5, s45
        s_add_u32 s4, s4, s28
        s_addc_u32 s5, s5, 0
        s_lshl_b32 s29, s16, 4
        s_add_u32 s28, s4, s29
        s_addc_u32 s29, s5, 0
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, s47
        s_mul_i32 s30, s15, 1088
        s_mul_hi_u32 s31, s48, s30
        s_mul_i32 s41, s48, s30
        s_add_u32 s32, s6, s41
        s_addc_u32 s33, s7, s31
        s_mov_b32 s58, 0x43800000
        s_mov_b32 s59, 0x4b400080
        s_add_u32 s34, s32, s30
        s_addc_u32 s35, s33, 0
        s_mov_b32 s61, 0x0f0f0f0f
        s_mov_b32 s62, 0x08080808
        s_mov_b32 s64, 0x030201ff
        s_mov_b32 s63, 0xf3f7f904
        s_mov_b32 s66, 0x0201ff00
        s_mov_b32 s65, 0x0b0705fc
        // the lane's row of a row tile, its half's codes, its token and its half's scales
        v_and_b32 v5, 15, v0
        v_lshrrev_b32 v6, 4, v0
        v_mul_u32_u24 v2, s16, v5
        v_mul_u32_u24 v7, 8, v6
        v_add_nc_u32 v1, v2, v7
        v_lshlrev_b32 v3, 4, v0
        v_lshlrev_b32 v4, 5, v6
        v_mov_b32 v8, s60
        v_mov_b32 v9, s60
        v_mov_b32 v10, s60
        v_mov_b32 v11, s60
        v_mov_b32 v12, s60
        v_mov_b32 v13, s60
        v_mov_b32 v14, s60
        v_mov_b32 v15, s60
        s_cmp_le_u32 s49, 16
        s_cbranch_scc1 .Ltiles1
.Ltiles2:
        v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0
        v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v19, 0
        v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v21, 0
        v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v23, 0
        v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
        v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v51, 0
        v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v53, 0
        v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v55, 0
        v_dual_mov_b32 v24, 0 :: v_dual_mov_b32 v25, 0
        v_dual_mov_b32 v26, 0 :: v_dual_mov_b32 v27, 0
        v_dual_mov_b32 v28, 0 :: v_dual_mov_b32 v29, 0
        v_dual_mov_b32 v30, 0 :: v_dual_mov_b32 v31, 0
        v_dual_mov_b32 v56, 0 :: v_dual_mov_b32 v57, 0
        v_dual_mov_b32 v58, 0 :: v_dual_mov_b32 v59, 0
        v_dual_mov_b32 v60, 0 :: v_dual_mov_b32 v61, 0
        v_dual_mov_b32 v62, 0 :: v_dual_mov_b32 v63, 0
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:1
        global_load_u8 v98, v2, s[4:5] offset:0
        global_load_dwordx2 v[99:100], v1, s[28:29] offset:1
        global_load_u8 v101, v2, s[28:29] offset:0
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:18
        global_load_u8 v104, v2, s[4:5] offset:17
        global_load_dwordx2 v[105:106], v1, s[28:29] offset:18
        global_load_u8 v107, v2, s[28:29] offset:17
        global_load_dwordx2 v[108:109], v1, s[4:5] offset:35
        global_load_u8 v110, v2, s[4:5] offset:34
        global_load_dwordx2 v[111:112], v1, s[28:29] offset:35
        global_load_u8 v113, v2, s[28:29] offset:34
        global_load_dwordx4 v[136:139], v4, s[32:33] offset:0
        global_load_dwordx4 v[140:143], v4, s[32:33] offset:16
        global_load_dwordx4 v[144:147], v3, s[32:33] offset:64
        global_load_dwordx4 v[148:151], v3, s[32:33] offset:576
        global_load_dwordx4 v[152:155], v4, s[34:35] offset:0
        global_load_dwordx4 v[156:159], v4, s[34:35] offset:16
        global_load_dwordx4 v[160:163], v3, s[34:35] offset:64
        global_load_dwordx4 v[164:167], v3, s[34:35] offset:576
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:52
        global_load_u8 v116, v2, s[4:5] offset:51
        global_load_dwordx2 v[117:118], v1, s[28:29] offset:52
        global_load_u8 v119, v2, s[28:29] offset:51
        s_lshr_b32 s40, s15, 2
        // what is ahead of the last turn is the row's start again, read and not used
        // s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them
        s_lshr_b32 s44, s15, 0
        s_mul_i32 s44, s44, 17
        s_mul_i32 s43, s15, 1088
        s_sub_u32 s42, 68, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 68
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
.Lturn2:
        global_load_dwordx4 v[168:171], v4, s[32:33] offset:1088
        global_load_dwordx4 v[172:175], v4, s[32:33] offset:1104
        global_load_dwordx4 v[176:179], v3, s[32:33] offset:1152
        global_load_dwordx4 v[180:183], v3, s[32:33] offset:1664
        global_load_dwordx4 v[184:187], v4, s[34:35] offset:1088
        global_load_dwordx4 v[188:191], v4, s[34:35] offset:1104
        global_load_dwordx4 v[192:195], v3, s[34:35] offset:1152
        global_load_dwordx4 v[196:199], v3, s[34:35] offset:1664
        s_wait_loadcnt 0x1c
        s_wait_loadcnt 0xc
        v_subrev_nc_u32 v98, 128, v98
        v_and_b32 v120, s61, v96
        v_lshrrev_b32 v96, 4, v96
        v_and_b32 v122, s61, v96
        v_and_b32 v121, s61, v97
        v_lshrrev_b32 v97, 4, v97
        v_and_b32 v123, s61, v97
        v_ldexp_f32 v98, 1.0, v98
        v_perm_b32 v124, s63, s64, v120
        v_xor_b32 v120, s62, v120
        v_perm_b32 v120, s65, s66, v120
        v_xor_b32 v120, v120, v124
        v_perm_b32 v124, s63, s64, v121
        v_xor_b32 v121, s62, v121
        v_perm_b32 v121, s65, s66, v121
        v_xor_b32 v121, v121, v124
        v_perm_b32 v124, s63, s64, v122
        v_xor_b32 v122, s62, v122
        v_perm_b32 v122, s65, s66, v122
        v_xor_b32 v122, v122, v124
        v_perm_b32 v124, s63, s64, v123
        v_xor_b32 v123, s62, v123
        v_perm_b32 v123, s65, s66, v123
        v_xor_b32 v123, v123, v124
        v_wmma_i32_16x16x16_iu8 v[80:87], v[144:145], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[146:147], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[148:149], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[150:151], v[122:123], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v136, v32 :: v_dual_mul_f32 v33, v137, v33
        v_dual_mul_f32 v34, v138, v34 :: v_dual_mul_f32 v35, v139, v35
        v_dual_mul_f32 v36, v140, v36 :: v_dual_mul_f32 v37, v141, v37
        v_dual_mul_f32 v38, v142, v38 :: v_dual_mul_f32 v39, v143, v39
        v_dual_fmac_f32 v16, v32, v98 :: v_dual_fmac_f32 v17, v33, v98
        v_dual_fmac_f32 v18, v34, v98 :: v_dual_fmac_f32 v19, v35, v98
        v_dual_fmac_f32 v20, v36, v98 :: v_dual_fmac_f32 v21, v37, v98
        v_dual_fmac_f32 v22, v38, v98 :: v_dual_fmac_f32 v23, v39, v98
        v_wmma_i32_16x16x16_iu8 v[88:95], v[160:161], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[162:163], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[164:165], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[166:167], v[122:123], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v88 :: v_dual_fmac_f32 v41, s58, v89
        v_dual_fmac_f32 v42, s58, v90 :: v_dual_fmac_f32 v43, s58, v91
        v_dual_fmac_f32 v44, s58, v92 :: v_dual_fmac_f32 v45, s58, v93
        v_dual_fmac_f32 v46, s58, v94 :: v_dual_fmac_f32 v47, s58, v95
        v_dual_mul_f32 v40, v152, v40 :: v_dual_mul_f32 v41, v153, v41
        v_dual_mul_f32 v42, v154, v42 :: v_dual_mul_f32 v43, v155, v43
        v_dual_mul_f32 v44, v156, v44 :: v_dual_mul_f32 v45, v157, v45
        v_dual_mul_f32 v46, v158, v46 :: v_dual_mul_f32 v47, v159, v47
        v_dual_fmac_f32 v24, v40, v98 :: v_dual_fmac_f32 v25, v41, v98
        v_dual_fmac_f32 v26, v42, v98 :: v_dual_fmac_f32 v27, v43, v98
        v_dual_fmac_f32 v28, v44, v98 :: v_dual_fmac_f32 v29, v45, v98
        v_dual_fmac_f32 v30, v46, v98 :: v_dual_fmac_f32 v31, v47, v98
        v_subrev_nc_u32 v101, 128, v101
        v_and_b32 v126, s61, v99
        v_lshrrev_b32 v99, 4, v99
        v_and_b32 v128, s61, v99
        v_and_b32 v127, s61, v100
        v_lshrrev_b32 v100, 4, v100
        v_and_b32 v129, s61, v100
        v_ldexp_f32 v101, 1.0, v101
        v_perm_b32 v130, s63, s64, v126
        v_xor_b32 v126, s62, v126
        v_perm_b32 v126, s65, s66, v126
        v_xor_b32 v126, v126, v130
        v_perm_b32 v130, s63, s64, v127
        v_xor_b32 v127, s62, v127
        v_perm_b32 v127, s65, s66, v127
        v_xor_b32 v127, v127, v130
        v_perm_b32 v130, s63, s64, v128
        v_xor_b32 v128, s62, v128
        v_perm_b32 v128, s65, s66, v128
        v_xor_b32 v128, v128, v130
        v_perm_b32 v130, s63, s64, v129
        v_xor_b32 v129, s62, v129
        v_perm_b32 v129, s65, s66, v129
        v_xor_b32 v129, v129, v130
        v_wmma_i32_16x16x16_iu8 v[80:87], v[144:145], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[146:147], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[148:149], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[150:151], v[128:129], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v136, v32 :: v_dual_mul_f32 v33, v137, v33
        v_dual_mul_f32 v34, v138, v34 :: v_dual_mul_f32 v35, v139, v35
        v_dual_mul_f32 v36, v140, v36 :: v_dual_mul_f32 v37, v141, v37
        v_dual_mul_f32 v38, v142, v38 :: v_dual_mul_f32 v39, v143, v39
        v_dual_fmac_f32 v48, v32, v101 :: v_dual_fmac_f32 v49, v33, v101
        v_dual_fmac_f32 v50, v34, v101 :: v_dual_fmac_f32 v51, v35, v101
        v_dual_fmac_f32 v52, v36, v101 :: v_dual_fmac_f32 v53, v37, v101
        v_dual_fmac_f32 v54, v38, v101 :: v_dual_fmac_f32 v55, v39, v101
        v_wmma_i32_16x16x16_iu8 v[88:95], v[160:161], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[162:163], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[164:165], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[166:167], v[128:129], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v88 :: v_dual_fmac_f32 v41, s58, v89
        v_dual_fmac_f32 v42, s58, v90 :: v_dual_fmac_f32 v43, s58, v91
        v_dual_fmac_f32 v44, s58, v92 :: v_dual_fmac_f32 v45, s58, v93
        v_dual_fmac_f32 v46, s58, v94 :: v_dual_fmac_f32 v47, s58, v95
        v_dual_mul_f32 v40, v152, v40 :: v_dual_mul_f32 v41, v153, v41
        v_dual_mul_f32 v42, v154, v42 :: v_dual_mul_f32 v43, v155, v43
        v_dual_mul_f32 v44, v156, v44 :: v_dual_mul_f32 v45, v157, v45
        v_dual_mul_f32 v46, v158, v46 :: v_dual_mul_f32 v47, v159, v47
        v_dual_fmac_f32 v56, v40, v101 :: v_dual_fmac_f32 v57, v41, v101
        v_dual_fmac_f32 v58, v42, v101 :: v_dual_fmac_f32 v59, v43, v101
        v_dual_fmac_f32 v60, v44, v101 :: v_dual_fmac_f32 v61, v45, v101
        v_dual_fmac_f32 v62, v46, v101 :: v_dual_fmac_f32 v63, v47, v101
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:1
        global_load_u8 v98, v2, s[4:5] offset:0
        global_load_dwordx2 v[99:100], v1, s[28:29] offset:1
        global_load_u8 v101, v2, s[28:29] offset:0
        global_load_dwordx4 v[136:139], v4, s[32:33] offset:2176
        global_load_dwordx4 v[140:143], v4, s[32:33] offset:2192
        global_load_dwordx4 v[144:147], v3, s[32:33] offset:2240
        global_load_dwordx4 v[148:151], v3, s[32:33] offset:2752
        global_load_dwordx4 v[152:155], v4, s[34:35] offset:2176
        global_load_dwordx4 v[156:159], v4, s[34:35] offset:2192
        global_load_dwordx4 v[160:163], v3, s[34:35] offset:2240
        global_load_dwordx4 v[164:167], v3, s[34:35] offset:2752
        s_wait_loadcnt 0xc
        v_subrev_nc_u32 v104, 128, v104
        v_and_b32 v120, s61, v102
        v_lshrrev_b32 v102, 4, v102
        v_and_b32 v122, s61, v102
        v_and_b32 v121, s61, v103
        v_lshrrev_b32 v103, 4, v103
        v_and_b32 v123, s61, v103
        v_ldexp_f32 v104, 1.0, v104
        v_perm_b32 v124, s63, s64, v120
        v_xor_b32 v120, s62, v120
        v_perm_b32 v120, s65, s66, v120
        v_xor_b32 v120, v120, v124
        v_perm_b32 v124, s63, s64, v121
        v_xor_b32 v121, s62, v121
        v_perm_b32 v121, s65, s66, v121
        v_xor_b32 v121, v121, v124
        v_perm_b32 v124, s63, s64, v122
        v_xor_b32 v122, s62, v122
        v_perm_b32 v122, s65, s66, v122
        v_xor_b32 v122, v122, v124
        v_perm_b32 v124, s63, s64, v123
        v_xor_b32 v123, s62, v123
        v_perm_b32 v123, s65, s66, v123
        v_xor_b32 v123, v123, v124
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[178:179], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[182:183], v[122:123], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v168, v32 :: v_dual_mul_f32 v33, v169, v33
        v_dual_mul_f32 v34, v170, v34 :: v_dual_mul_f32 v35, v171, v35
        v_dual_mul_f32 v36, v172, v36 :: v_dual_mul_f32 v37, v173, v37
        v_dual_mul_f32 v38, v174, v38 :: v_dual_mul_f32 v39, v175, v39
        v_dual_fmac_f32 v16, v32, v104 :: v_dual_fmac_f32 v17, v33, v104
        v_dual_fmac_f32 v18, v34, v104 :: v_dual_fmac_f32 v19, v35, v104
        v_dual_fmac_f32 v20, v36, v104 :: v_dual_fmac_f32 v21, v37, v104
        v_dual_fmac_f32 v22, v38, v104 :: v_dual_fmac_f32 v23, v39, v104
        v_wmma_i32_16x16x16_iu8 v[88:95], v[192:193], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[196:197], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[198:199], v[122:123], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v88 :: v_dual_fmac_f32 v41, s58, v89
        v_dual_fmac_f32 v42, s58, v90 :: v_dual_fmac_f32 v43, s58, v91
        v_dual_fmac_f32 v44, s58, v92 :: v_dual_fmac_f32 v45, s58, v93
        v_dual_fmac_f32 v46, s58, v94 :: v_dual_fmac_f32 v47, s58, v95
        v_dual_mul_f32 v40, v184, v40 :: v_dual_mul_f32 v41, v185, v41
        v_dual_mul_f32 v42, v186, v42 :: v_dual_mul_f32 v43, v187, v43
        v_dual_mul_f32 v44, v188, v44 :: v_dual_mul_f32 v45, v189, v45
        v_dual_mul_f32 v46, v190, v46 :: v_dual_mul_f32 v47, v191, v47
        v_dual_fmac_f32 v24, v40, v104 :: v_dual_fmac_f32 v25, v41, v104
        v_dual_fmac_f32 v26, v42, v104 :: v_dual_fmac_f32 v27, v43, v104
        v_dual_fmac_f32 v28, v44, v104 :: v_dual_fmac_f32 v29, v45, v104
        v_dual_fmac_f32 v30, v46, v104 :: v_dual_fmac_f32 v31, v47, v104
        v_subrev_nc_u32 v107, 128, v107
        v_and_b32 v126, s61, v105
        v_lshrrev_b32 v105, 4, v105
        v_and_b32 v128, s61, v105
        v_and_b32 v127, s61, v106
        v_lshrrev_b32 v106, 4, v106
        v_and_b32 v129, s61, v106
        v_ldexp_f32 v107, 1.0, v107
        v_perm_b32 v130, s63, s64, v126
        v_xor_b32 v126, s62, v126
        v_perm_b32 v126, s65, s66, v126
        v_xor_b32 v126, v126, v130
        v_perm_b32 v130, s63, s64, v127
        v_xor_b32 v127, s62, v127
        v_perm_b32 v127, s65, s66, v127
        v_xor_b32 v127, v127, v130
        v_perm_b32 v130, s63, s64, v128
        v_xor_b32 v128, s62, v128
        v_perm_b32 v128, s65, s66, v128
        v_xor_b32 v128, v128, v130
        v_perm_b32 v130, s63, s64, v129
        v_xor_b32 v129, s62, v129
        v_perm_b32 v129, s65, s66, v129
        v_xor_b32 v129, v129, v130
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[178:179], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[182:183], v[128:129], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v168, v32 :: v_dual_mul_f32 v33, v169, v33
        v_dual_mul_f32 v34, v170, v34 :: v_dual_mul_f32 v35, v171, v35
        v_dual_mul_f32 v36, v172, v36 :: v_dual_mul_f32 v37, v173, v37
        v_dual_mul_f32 v38, v174, v38 :: v_dual_mul_f32 v39, v175, v39
        v_dual_fmac_f32 v48, v32, v107 :: v_dual_fmac_f32 v49, v33, v107
        v_dual_fmac_f32 v50, v34, v107 :: v_dual_fmac_f32 v51, v35, v107
        v_dual_fmac_f32 v52, v36, v107 :: v_dual_fmac_f32 v53, v37, v107
        v_dual_fmac_f32 v54, v38, v107 :: v_dual_fmac_f32 v55, v39, v107
        v_wmma_i32_16x16x16_iu8 v[88:95], v[192:193], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[196:197], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[198:199], v[128:129], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v88 :: v_dual_fmac_f32 v41, s58, v89
        v_dual_fmac_f32 v42, s58, v90 :: v_dual_fmac_f32 v43, s58, v91
        v_dual_fmac_f32 v44, s58, v92 :: v_dual_fmac_f32 v45, s58, v93
        v_dual_fmac_f32 v46, s58, v94 :: v_dual_fmac_f32 v47, s58, v95
        v_dual_mul_f32 v40, v184, v40 :: v_dual_mul_f32 v41, v185, v41
        v_dual_mul_f32 v42, v186, v42 :: v_dual_mul_f32 v43, v187, v43
        v_dual_mul_f32 v44, v188, v44 :: v_dual_mul_f32 v45, v189, v45
        v_dual_mul_f32 v46, v190, v46 :: v_dual_mul_f32 v47, v191, v47
        v_dual_fmac_f32 v56, v40, v107 :: v_dual_fmac_f32 v57, v41, v107
        v_dual_fmac_f32 v58, v42, v107 :: v_dual_fmac_f32 v59, v43, v107
        v_dual_fmac_f32 v60, v44, v107 :: v_dual_fmac_f32 v61, v45, v107
        v_dual_fmac_f32 v62, v46, v107 :: v_dual_fmac_f32 v63, v47, v107
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:18
        global_load_u8 v104, v2, s[4:5] offset:17
        global_load_dwordx2 v[105:106], v1, s[28:29] offset:18
        global_load_u8 v107, v2, s[28:29] offset:17
        global_load_dwordx4 v[168:171], v4, s[32:33] offset:3264
        global_load_dwordx4 v[172:175], v4, s[32:33] offset:3280
        global_load_dwordx4 v[176:179], v3, s[32:33] offset:3328
        global_load_dwordx4 v[180:183], v3, s[32:33] offset:3840
        global_load_dwordx4 v[184:187], v4, s[34:35] offset:3264
        global_load_dwordx4 v[188:191], v4, s[34:35] offset:3280
        global_load_dwordx4 v[192:195], v3, s[34:35] offset:3328
        global_load_dwordx4 v[196:199], v3, s[34:35] offset:3840
        s_wait_loadcnt 0xc
        v_subrev_nc_u32 v110, 128, v110
        v_and_b32 v120, s61, v108
        v_lshrrev_b32 v108, 4, v108
        v_and_b32 v122, s61, v108
        v_and_b32 v121, s61, v109
        v_lshrrev_b32 v109, 4, v109
        v_and_b32 v123, s61, v109
        v_ldexp_f32 v110, 1.0, v110
        v_perm_b32 v124, s63, s64, v120
        v_xor_b32 v120, s62, v120
        v_perm_b32 v120, s65, s66, v120
        v_xor_b32 v120, v120, v124
        v_perm_b32 v124, s63, s64, v121
        v_xor_b32 v121, s62, v121
        v_perm_b32 v121, s65, s66, v121
        v_xor_b32 v121, v121, v124
        v_perm_b32 v124, s63, s64, v122
        v_xor_b32 v122, s62, v122
        v_perm_b32 v122, s65, s66, v122
        v_xor_b32 v122, v122, v124
        v_perm_b32 v124, s63, s64, v123
        v_xor_b32 v123, s62, v123
        v_perm_b32 v123, s65, s66, v123
        v_xor_b32 v123, v123, v124
        v_wmma_i32_16x16x16_iu8 v[80:87], v[144:145], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[146:147], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[148:149], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[150:151], v[122:123], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v136, v32 :: v_dual_mul_f32 v33, v137, v33
        v_dual_mul_f32 v34, v138, v34 :: v_dual_mul_f32 v35, v139, v35
        v_dual_mul_f32 v36, v140, v36 :: v_dual_mul_f32 v37, v141, v37
        v_dual_mul_f32 v38, v142, v38 :: v_dual_mul_f32 v39, v143, v39
        v_dual_fmac_f32 v16, v32, v110 :: v_dual_fmac_f32 v17, v33, v110
        v_dual_fmac_f32 v18, v34, v110 :: v_dual_fmac_f32 v19, v35, v110
        v_dual_fmac_f32 v20, v36, v110 :: v_dual_fmac_f32 v21, v37, v110
        v_dual_fmac_f32 v22, v38, v110 :: v_dual_fmac_f32 v23, v39, v110
        v_wmma_i32_16x16x16_iu8 v[88:95], v[160:161], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[162:163], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[164:165], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[166:167], v[122:123], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v88 :: v_dual_fmac_f32 v41, s58, v89
        v_dual_fmac_f32 v42, s58, v90 :: v_dual_fmac_f32 v43, s58, v91
        v_dual_fmac_f32 v44, s58, v92 :: v_dual_fmac_f32 v45, s58, v93
        v_dual_fmac_f32 v46, s58, v94 :: v_dual_fmac_f32 v47, s58, v95
        v_dual_mul_f32 v40, v152, v40 :: v_dual_mul_f32 v41, v153, v41
        v_dual_mul_f32 v42, v154, v42 :: v_dual_mul_f32 v43, v155, v43
        v_dual_mul_f32 v44, v156, v44 :: v_dual_mul_f32 v45, v157, v45
        v_dual_mul_f32 v46, v158, v46 :: v_dual_mul_f32 v47, v159, v47
        v_dual_fmac_f32 v24, v40, v110 :: v_dual_fmac_f32 v25, v41, v110
        v_dual_fmac_f32 v26, v42, v110 :: v_dual_fmac_f32 v27, v43, v110
        v_dual_fmac_f32 v28, v44, v110 :: v_dual_fmac_f32 v29, v45, v110
        v_dual_fmac_f32 v30, v46, v110 :: v_dual_fmac_f32 v31, v47, v110
        v_subrev_nc_u32 v113, 128, v113
        v_and_b32 v126, s61, v111
        v_lshrrev_b32 v111, 4, v111
        v_and_b32 v128, s61, v111
        v_and_b32 v127, s61, v112
        v_lshrrev_b32 v112, 4, v112
        v_and_b32 v129, s61, v112
        v_ldexp_f32 v113, 1.0, v113
        v_perm_b32 v130, s63, s64, v126
        v_xor_b32 v126, s62, v126
        v_perm_b32 v126, s65, s66, v126
        v_xor_b32 v126, v126, v130
        v_perm_b32 v130, s63, s64, v127
        v_xor_b32 v127, s62, v127
        v_perm_b32 v127, s65, s66, v127
        v_xor_b32 v127, v127, v130
        v_perm_b32 v130, s63, s64, v128
        v_xor_b32 v128, s62, v128
        v_perm_b32 v128, s65, s66, v128
        v_xor_b32 v128, v128, v130
        v_perm_b32 v130, s63, s64, v129
        v_xor_b32 v129, s62, v129
        v_perm_b32 v129, s65, s66, v129
        v_xor_b32 v129, v129, v130
        v_wmma_i32_16x16x16_iu8 v[80:87], v[144:145], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[146:147], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[148:149], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[150:151], v[128:129], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v136, v32 :: v_dual_mul_f32 v33, v137, v33
        v_dual_mul_f32 v34, v138, v34 :: v_dual_mul_f32 v35, v139, v35
        v_dual_mul_f32 v36, v140, v36 :: v_dual_mul_f32 v37, v141, v37
        v_dual_mul_f32 v38, v142, v38 :: v_dual_mul_f32 v39, v143, v39
        v_dual_fmac_f32 v48, v32, v113 :: v_dual_fmac_f32 v49, v33, v113
        v_dual_fmac_f32 v50, v34, v113 :: v_dual_fmac_f32 v51, v35, v113
        v_dual_fmac_f32 v52, v36, v113 :: v_dual_fmac_f32 v53, v37, v113
        v_dual_fmac_f32 v54, v38, v113 :: v_dual_fmac_f32 v55, v39, v113
        v_wmma_i32_16x16x16_iu8 v[88:95], v[160:161], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[162:163], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[164:165], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[166:167], v[128:129], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v88 :: v_dual_fmac_f32 v41, s58, v89
        v_dual_fmac_f32 v42, s58, v90 :: v_dual_fmac_f32 v43, s58, v91
        v_dual_fmac_f32 v44, s58, v92 :: v_dual_fmac_f32 v45, s58, v93
        v_dual_fmac_f32 v46, s58, v94 :: v_dual_fmac_f32 v47, s58, v95
        v_dual_mul_f32 v40, v152, v40 :: v_dual_mul_f32 v41, v153, v41
        v_dual_mul_f32 v42, v154, v42 :: v_dual_mul_f32 v43, v155, v43
        v_dual_mul_f32 v44, v156, v44 :: v_dual_mul_f32 v45, v157, v45
        v_dual_mul_f32 v46, v158, v46 :: v_dual_mul_f32 v47, v159, v47
        v_dual_fmac_f32 v56, v40, v113 :: v_dual_fmac_f32 v57, v41, v113
        v_dual_fmac_f32 v58, v42, v113 :: v_dual_fmac_f32 v59, v43, v113
        v_dual_fmac_f32 v60, v44, v113 :: v_dual_fmac_f32 v61, v45, v113
        v_dual_fmac_f32 v62, v46, v113 :: v_dual_fmac_f32 v63, v47, v113
        global_load_dwordx2 v[108:109], v1, s[4:5] offset:35
        global_load_u8 v110, v2, s[4:5] offset:34
        global_load_dwordx2 v[111:112], v1, s[28:29] offset:35
        global_load_u8 v113, v2, s[28:29] offset:34
        s_sub_u32 s42, 4352, s43
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 4352
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s42, v3
        v_add_nc_u32 v4, s42, v4
        global_load_dwordx4 v[136:139], v4, s[32:33] offset:0
        global_load_dwordx4 v[140:143], v4, s[32:33] offset:16
        global_load_dwordx4 v[144:147], v3, s[32:33] offset:64
        global_load_dwordx4 v[148:151], v3, s[32:33] offset:576
        global_load_dwordx4 v[152:155], v4, s[34:35] offset:0
        global_load_dwordx4 v[156:159], v4, s[34:35] offset:16
        global_load_dwordx4 v[160:163], v3, s[34:35] offset:64
        global_load_dwordx4 v[164:167], v3, s[34:35] offset:576
        s_wait_loadcnt 0xc
        v_subrev_nc_u32 v116, 128, v116
        v_and_b32 v120, s61, v114
        v_lshrrev_b32 v114, 4, v114
        v_and_b32 v122, s61, v114
        v_and_b32 v121, s61, v115
        v_lshrrev_b32 v115, 4, v115
        v_and_b32 v123, s61, v115
        v_ldexp_f32 v116, 1.0, v116
        v_perm_b32 v124, s63, s64, v120
        v_xor_b32 v120, s62, v120
        v_perm_b32 v120, s65, s66, v120
        v_xor_b32 v120, v120, v124
        v_perm_b32 v124, s63, s64, v121
        v_xor_b32 v121, s62, v121
        v_perm_b32 v121, s65, s66, v121
        v_xor_b32 v121, v121, v124
        v_perm_b32 v124, s63, s64, v122
        v_xor_b32 v122, s62, v122
        v_perm_b32 v122, s65, s66, v122
        v_xor_b32 v122, v122, v124
        v_perm_b32 v124, s63, s64, v123
        v_xor_b32 v123, s62, v123
        v_perm_b32 v123, s65, s66, v123
        v_xor_b32 v123, v123, v124
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[178:179], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[182:183], v[122:123], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v168, v32 :: v_dual_mul_f32 v33, v169, v33
        v_dual_mul_f32 v34, v170, v34 :: v_dual_mul_f32 v35, v171, v35
        v_dual_mul_f32 v36, v172, v36 :: v_dual_mul_f32 v37, v173, v37
        v_dual_mul_f32 v38, v174, v38 :: v_dual_mul_f32 v39, v175, v39
        v_dual_fmac_f32 v16, v32, v116 :: v_dual_fmac_f32 v17, v33, v116
        v_dual_fmac_f32 v18, v34, v116 :: v_dual_fmac_f32 v19, v35, v116
        v_dual_fmac_f32 v20, v36, v116 :: v_dual_fmac_f32 v21, v37, v116
        v_dual_fmac_f32 v22, v38, v116 :: v_dual_fmac_f32 v23, v39, v116
        v_wmma_i32_16x16x16_iu8 v[88:95], v[192:193], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[196:197], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[198:199], v[122:123], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v88 :: v_dual_fmac_f32 v41, s58, v89
        v_dual_fmac_f32 v42, s58, v90 :: v_dual_fmac_f32 v43, s58, v91
        v_dual_fmac_f32 v44, s58, v92 :: v_dual_fmac_f32 v45, s58, v93
        v_dual_fmac_f32 v46, s58, v94 :: v_dual_fmac_f32 v47, s58, v95
        v_dual_mul_f32 v40, v184, v40 :: v_dual_mul_f32 v41, v185, v41
        v_dual_mul_f32 v42, v186, v42 :: v_dual_mul_f32 v43, v187, v43
        v_dual_mul_f32 v44, v188, v44 :: v_dual_mul_f32 v45, v189, v45
        v_dual_mul_f32 v46, v190, v46 :: v_dual_mul_f32 v47, v191, v47
        v_dual_fmac_f32 v24, v40, v116 :: v_dual_fmac_f32 v25, v41, v116
        v_dual_fmac_f32 v26, v42, v116 :: v_dual_fmac_f32 v27, v43, v116
        v_dual_fmac_f32 v28, v44, v116 :: v_dual_fmac_f32 v29, v45, v116
        v_dual_fmac_f32 v30, v46, v116 :: v_dual_fmac_f32 v31, v47, v116
        v_subrev_nc_u32 v119, 128, v119
        v_and_b32 v126, s61, v117
        v_lshrrev_b32 v117, 4, v117
        v_and_b32 v128, s61, v117
        v_and_b32 v127, s61, v118
        v_lshrrev_b32 v118, 4, v118
        v_and_b32 v129, s61, v118
        v_ldexp_f32 v119, 1.0, v119
        v_perm_b32 v130, s63, s64, v126
        v_xor_b32 v126, s62, v126
        v_perm_b32 v126, s65, s66, v126
        v_xor_b32 v126, v126, v130
        v_perm_b32 v130, s63, s64, v127
        v_xor_b32 v127, s62, v127
        v_perm_b32 v127, s65, s66, v127
        v_xor_b32 v127, v127, v130
        v_perm_b32 v130, s63, s64, v128
        v_xor_b32 v128, s62, v128
        v_perm_b32 v128, s65, s66, v128
        v_xor_b32 v128, v128, v130
        v_perm_b32 v130, s63, s64, v129
        v_xor_b32 v129, s62, v129
        v_perm_b32 v129, s65, s66, v129
        v_xor_b32 v129, v129, v130
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[178:179], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[182:183], v[128:129], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v168, v32 :: v_dual_mul_f32 v33, v169, v33
        v_dual_mul_f32 v34, v170, v34 :: v_dual_mul_f32 v35, v171, v35
        v_dual_mul_f32 v36, v172, v36 :: v_dual_mul_f32 v37, v173, v37
        v_dual_mul_f32 v38, v174, v38 :: v_dual_mul_f32 v39, v175, v39
        v_dual_fmac_f32 v48, v32, v119 :: v_dual_fmac_f32 v49, v33, v119
        v_dual_fmac_f32 v50, v34, v119 :: v_dual_fmac_f32 v51, v35, v119
        v_dual_fmac_f32 v52, v36, v119 :: v_dual_fmac_f32 v53, v37, v119
        v_dual_fmac_f32 v54, v38, v119 :: v_dual_fmac_f32 v55, v39, v119
        v_wmma_i32_16x16x16_iu8 v[88:95], v[192:193], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[196:197], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[198:199], v[128:129], v[40:47] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_fmac_f32 v40, s58, v88 :: v_dual_fmac_f32 v41, s58, v89
        v_dual_fmac_f32 v42, s58, v90 :: v_dual_fmac_f32 v43, s58, v91
        v_dual_fmac_f32 v44, s58, v92 :: v_dual_fmac_f32 v45, s58, v93
        v_dual_fmac_f32 v46, s58, v94 :: v_dual_fmac_f32 v47, s58, v95
        v_dual_mul_f32 v40, v184, v40 :: v_dual_mul_f32 v41, v185, v41
        v_dual_mul_f32 v42, v186, v42 :: v_dual_mul_f32 v43, v187, v43
        v_dual_mul_f32 v44, v188, v44 :: v_dual_mul_f32 v45, v189, v45
        v_dual_mul_f32 v46, v190, v46 :: v_dual_mul_f32 v47, v191, v47
        v_dual_fmac_f32 v56, v40, v119 :: v_dual_fmac_f32 v57, v41, v119
        v_dual_fmac_f32 v58, v42, v119 :: v_dual_fmac_f32 v59, v43, v119
        v_dual_fmac_f32 v60, v44, v119 :: v_dual_fmac_f32 v61, v45, v119
        v_dual_fmac_f32 v62, v46, v119 :: v_dual_fmac_f32 v63, v47, v119
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:52
        global_load_u8 v116, v2, s[4:5] offset:51
        global_load_dwordx2 v[117:118], v1, s[28:29] offset:52
        global_load_u8 v119, v2, s[28:29] offset:51
        s_sub_u32 s40, s40, 1
        s_sub_u32 s42, 68, s44
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 68
        s_wait_alu 0xfffe
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
        s_cmp_eq_u32 s40, 0
        s_cbranch_scc0 .Lturn2
        s_branch .Lstore
.Ltiles1:
        v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0
        v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v19, 0
        v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v21, 0
        v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v23, 0
        v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
        v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v51, 0
        v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v53, 0
        v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v55, 0
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:1
        global_load_u8 v98, v2, s[4:5] offset:0
        global_load_dwordx2 v[99:100], v1, s[28:29] offset:1
        global_load_u8 v101, v2, s[28:29] offset:0
        global_load_dwordx4 v[136:139], v4, s[32:33] offset:0
        global_load_dwordx4 v[140:143], v4, s[32:33] offset:16
        global_load_dwordx4 v[144:147], v3, s[32:33] offset:64
        global_load_dwordx4 v[148:151], v3, s[32:33] offset:576
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:18
        global_load_u8 v104, v2, s[4:5] offset:17
        global_load_dwordx2 v[105:106], v1, s[28:29] offset:18
        global_load_u8 v107, v2, s[28:29] offset:17
        global_load_dwordx4 v[152:155], v4, s[32:33] offset:1088
        global_load_dwordx4 v[156:159], v4, s[32:33] offset:1104
        global_load_dwordx4 v[160:163], v3, s[32:33] offset:1152
        global_load_dwordx4 v[164:167], v3, s[32:33] offset:1664
        global_load_dwordx2 v[108:109], v1, s[4:5] offset:35
        global_load_u8 v110, v2, s[4:5] offset:34
        global_load_dwordx2 v[111:112], v1, s[28:29] offset:35
        global_load_u8 v113, v2, s[28:29] offset:34
        global_load_dwordx4 v[168:171], v4, s[32:33] offset:2176
        global_load_dwordx4 v[172:175], v4, s[32:33] offset:2192
        global_load_dwordx4 v[176:179], v3, s[32:33] offset:2240
        global_load_dwordx4 v[180:183], v3, s[32:33] offset:2752
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:52
        global_load_u8 v116, v2, s[4:5] offset:51
        global_load_dwordx2 v[117:118], v1, s[28:29] offset:52
        global_load_u8 v119, v2, s[28:29] offset:51
        s_lshr_b32 s40, s15, 2
        // what is ahead of the last turn is the row's start again, read and not used
        // s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them
        s_lshr_b32 s44, s15, 0
        s_mul_i32 s44, s44, 17
        s_mul_i32 s43, s15, 1088
        s_sub_u32 s42, 68, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 68
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
.Lturn1:
        global_load_dwordx4 v[184:187], v4, s[32:33] offset:3264
        global_load_dwordx4 v[188:191], v4, s[32:33] offset:3280
        global_load_dwordx4 v[192:195], v3, s[32:33] offset:3328
        global_load_dwordx4 v[196:199], v3, s[32:33] offset:3840
        s_wait_loadcnt 0x1c
        s_wait_loadcnt 0x18
        v_subrev_nc_u32 v98, 128, v98
        v_and_b32 v120, s61, v96
        v_lshrrev_b32 v96, 4, v96
        v_and_b32 v122, s61, v96
        v_and_b32 v121, s61, v97
        v_lshrrev_b32 v97, 4, v97
        v_and_b32 v123, s61, v97
        v_ldexp_f32 v98, 1.0, v98
        v_perm_b32 v124, s63, s64, v120
        v_xor_b32 v120, s62, v120
        v_perm_b32 v120, s65, s66, v120
        v_xor_b32 v120, v120, v124
        v_perm_b32 v124, s63, s64, v121
        v_xor_b32 v121, s62, v121
        v_perm_b32 v121, s65, s66, v121
        v_xor_b32 v121, v121, v124
        v_perm_b32 v124, s63, s64, v122
        v_xor_b32 v122, s62, v122
        v_perm_b32 v122, s65, s66, v122
        v_xor_b32 v122, v122, v124
        v_perm_b32 v124, s63, s64, v123
        v_xor_b32 v123, s62, v123
        v_perm_b32 v123, s65, s66, v123
        v_xor_b32 v123, v123, v124
        v_wmma_i32_16x16x16_iu8 v[80:87], v[144:145], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[146:147], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[148:149], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[150:151], v[122:123], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v136, v32 :: v_dual_mul_f32 v33, v137, v33
        v_dual_mul_f32 v34, v138, v34 :: v_dual_mul_f32 v35, v139, v35
        v_dual_mul_f32 v36, v140, v36 :: v_dual_mul_f32 v37, v141, v37
        v_dual_mul_f32 v38, v142, v38 :: v_dual_mul_f32 v39, v143, v39
        v_dual_fmac_f32 v16, v32, v98 :: v_dual_fmac_f32 v17, v33, v98
        v_dual_fmac_f32 v18, v34, v98 :: v_dual_fmac_f32 v19, v35, v98
        v_dual_fmac_f32 v20, v36, v98 :: v_dual_fmac_f32 v21, v37, v98
        v_dual_fmac_f32 v22, v38, v98 :: v_dual_fmac_f32 v23, v39, v98
        v_subrev_nc_u32 v101, 128, v101
        v_and_b32 v126, s61, v99
        v_lshrrev_b32 v99, 4, v99
        v_and_b32 v128, s61, v99
        v_and_b32 v127, s61, v100
        v_lshrrev_b32 v100, 4, v100
        v_and_b32 v129, s61, v100
        v_ldexp_f32 v101, 1.0, v101
        v_perm_b32 v130, s63, s64, v126
        v_xor_b32 v126, s62, v126
        v_perm_b32 v126, s65, s66, v126
        v_xor_b32 v126, v126, v130
        v_perm_b32 v130, s63, s64, v127
        v_xor_b32 v127, s62, v127
        v_perm_b32 v127, s65, s66, v127
        v_xor_b32 v127, v127, v130
        v_perm_b32 v130, s63, s64, v128
        v_xor_b32 v128, s62, v128
        v_perm_b32 v128, s65, s66, v128
        v_xor_b32 v128, v128, v130
        v_perm_b32 v130, s63, s64, v129
        v_xor_b32 v129, s62, v129
        v_perm_b32 v129, s65, s66, v129
        v_xor_b32 v129, v129, v130
        v_wmma_i32_16x16x16_iu8 v[80:87], v[144:145], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[146:147], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[148:149], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[150:151], v[128:129], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v136, v32 :: v_dual_mul_f32 v33, v137, v33
        v_dual_mul_f32 v34, v138, v34 :: v_dual_mul_f32 v35, v139, v35
        v_dual_mul_f32 v36, v140, v36 :: v_dual_mul_f32 v37, v141, v37
        v_dual_mul_f32 v38, v142, v38 :: v_dual_mul_f32 v39, v143, v39
        v_dual_fmac_f32 v48, v32, v101 :: v_dual_fmac_f32 v49, v33, v101
        v_dual_fmac_f32 v50, v34, v101 :: v_dual_fmac_f32 v51, v35, v101
        v_dual_fmac_f32 v52, v36, v101 :: v_dual_fmac_f32 v53, v37, v101
        v_dual_fmac_f32 v54, v38, v101 :: v_dual_fmac_f32 v55, v39, v101
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:1
        global_load_u8 v98, v2, s[4:5] offset:0
        global_load_dwordx2 v[99:100], v1, s[28:29] offset:1
        global_load_u8 v101, v2, s[28:29] offset:0
        s_sub_u32 s42, 4352, s43
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 4352
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s42, v3
        v_add_nc_u32 v4, s42, v4
        global_load_dwordx4 v[136:139], v4, s[32:33] offset:0
        global_load_dwordx4 v[140:143], v4, s[32:33] offset:16
        global_load_dwordx4 v[144:147], v3, s[32:33] offset:64
        global_load_dwordx4 v[148:151], v3, s[32:33] offset:576
        s_wait_loadcnt 0x1c
        s_wait_loadcnt 0x18
        v_subrev_nc_u32 v104, 128, v104
        v_and_b32 v120, s61, v102
        v_lshrrev_b32 v102, 4, v102
        v_and_b32 v122, s61, v102
        v_and_b32 v121, s61, v103
        v_lshrrev_b32 v103, 4, v103
        v_and_b32 v123, s61, v103
        v_ldexp_f32 v104, 1.0, v104
        v_perm_b32 v124, s63, s64, v120
        v_xor_b32 v120, s62, v120
        v_perm_b32 v120, s65, s66, v120
        v_xor_b32 v120, v120, v124
        v_perm_b32 v124, s63, s64, v121
        v_xor_b32 v121, s62, v121
        v_perm_b32 v121, s65, s66, v121
        v_xor_b32 v121, v121, v124
        v_perm_b32 v124, s63, s64, v122
        v_xor_b32 v122, s62, v122
        v_perm_b32 v122, s65, s66, v122
        v_xor_b32 v122, v122, v124
        v_perm_b32 v124, s63, s64, v123
        v_xor_b32 v123, s62, v123
        v_perm_b32 v123, s65, s66, v123
        v_xor_b32 v123, v123, v124
        v_wmma_i32_16x16x16_iu8 v[80:87], v[160:161], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[162:163], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[164:165], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[166:167], v[122:123], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v152, v32 :: v_dual_mul_f32 v33, v153, v33
        v_dual_mul_f32 v34, v154, v34 :: v_dual_mul_f32 v35, v155, v35
        v_dual_mul_f32 v36, v156, v36 :: v_dual_mul_f32 v37, v157, v37
        v_dual_mul_f32 v38, v158, v38 :: v_dual_mul_f32 v39, v159, v39
        v_dual_fmac_f32 v16, v32, v104 :: v_dual_fmac_f32 v17, v33, v104
        v_dual_fmac_f32 v18, v34, v104 :: v_dual_fmac_f32 v19, v35, v104
        v_dual_fmac_f32 v20, v36, v104 :: v_dual_fmac_f32 v21, v37, v104
        v_dual_fmac_f32 v22, v38, v104 :: v_dual_fmac_f32 v23, v39, v104
        v_subrev_nc_u32 v107, 128, v107
        v_and_b32 v126, s61, v105
        v_lshrrev_b32 v105, 4, v105
        v_and_b32 v128, s61, v105
        v_and_b32 v127, s61, v106
        v_lshrrev_b32 v106, 4, v106
        v_and_b32 v129, s61, v106
        v_ldexp_f32 v107, 1.0, v107
        v_perm_b32 v130, s63, s64, v126
        v_xor_b32 v126, s62, v126
        v_perm_b32 v126, s65, s66, v126
        v_xor_b32 v126, v126, v130
        v_perm_b32 v130, s63, s64, v127
        v_xor_b32 v127, s62, v127
        v_perm_b32 v127, s65, s66, v127
        v_xor_b32 v127, v127, v130
        v_perm_b32 v130, s63, s64, v128
        v_xor_b32 v128, s62, v128
        v_perm_b32 v128, s65, s66, v128
        v_xor_b32 v128, v128, v130
        v_perm_b32 v130, s63, s64, v129
        v_xor_b32 v129, s62, v129
        v_perm_b32 v129, s65, s66, v129
        v_xor_b32 v129, v129, v130
        v_wmma_i32_16x16x16_iu8 v[80:87], v[160:161], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[162:163], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[164:165], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[166:167], v[128:129], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v152, v32 :: v_dual_mul_f32 v33, v153, v33
        v_dual_mul_f32 v34, v154, v34 :: v_dual_mul_f32 v35, v155, v35
        v_dual_mul_f32 v36, v156, v36 :: v_dual_mul_f32 v37, v157, v37
        v_dual_mul_f32 v38, v158, v38 :: v_dual_mul_f32 v39, v159, v39
        v_dual_fmac_f32 v48, v32, v107 :: v_dual_fmac_f32 v49, v33, v107
        v_dual_fmac_f32 v50, v34, v107 :: v_dual_fmac_f32 v51, v35, v107
        v_dual_fmac_f32 v52, v36, v107 :: v_dual_fmac_f32 v53, v37, v107
        v_dual_fmac_f32 v54, v38, v107 :: v_dual_fmac_f32 v55, v39, v107
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:18
        global_load_u8 v104, v2, s[4:5] offset:17
        global_load_dwordx2 v[105:106], v1, s[28:29] offset:18
        global_load_u8 v107, v2, s[28:29] offset:17
        global_load_dwordx4 v[152:155], v4, s[32:33] offset:1088
        global_load_dwordx4 v[156:159], v4, s[32:33] offset:1104
        global_load_dwordx4 v[160:163], v3, s[32:33] offset:1152
        global_load_dwordx4 v[164:167], v3, s[32:33] offset:1664
        s_wait_loadcnt 0x1c
        s_wait_loadcnt 0x18
        v_subrev_nc_u32 v110, 128, v110
        v_and_b32 v120, s61, v108
        v_lshrrev_b32 v108, 4, v108
        v_and_b32 v122, s61, v108
        v_and_b32 v121, s61, v109
        v_lshrrev_b32 v109, 4, v109
        v_and_b32 v123, s61, v109
        v_ldexp_f32 v110, 1.0, v110
        v_perm_b32 v124, s63, s64, v120
        v_xor_b32 v120, s62, v120
        v_perm_b32 v120, s65, s66, v120
        v_xor_b32 v120, v120, v124
        v_perm_b32 v124, s63, s64, v121
        v_xor_b32 v121, s62, v121
        v_perm_b32 v121, s65, s66, v121
        v_xor_b32 v121, v121, v124
        v_perm_b32 v124, s63, s64, v122
        v_xor_b32 v122, s62, v122
        v_perm_b32 v122, s65, s66, v122
        v_xor_b32 v122, v122, v124
        v_perm_b32 v124, s63, s64, v123
        v_xor_b32 v123, s62, v123
        v_perm_b32 v123, s65, s66, v123
        v_xor_b32 v123, v123, v124
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[178:179], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[182:183], v[122:123], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v168, v32 :: v_dual_mul_f32 v33, v169, v33
        v_dual_mul_f32 v34, v170, v34 :: v_dual_mul_f32 v35, v171, v35
        v_dual_mul_f32 v36, v172, v36 :: v_dual_mul_f32 v37, v173, v37
        v_dual_mul_f32 v38, v174, v38 :: v_dual_mul_f32 v39, v175, v39
        v_dual_fmac_f32 v16, v32, v110 :: v_dual_fmac_f32 v17, v33, v110
        v_dual_fmac_f32 v18, v34, v110 :: v_dual_fmac_f32 v19, v35, v110
        v_dual_fmac_f32 v20, v36, v110 :: v_dual_fmac_f32 v21, v37, v110
        v_dual_fmac_f32 v22, v38, v110 :: v_dual_fmac_f32 v23, v39, v110
        v_subrev_nc_u32 v113, 128, v113
        v_and_b32 v126, s61, v111
        v_lshrrev_b32 v111, 4, v111
        v_and_b32 v128, s61, v111
        v_and_b32 v127, s61, v112
        v_lshrrev_b32 v112, 4, v112
        v_and_b32 v129, s61, v112
        v_ldexp_f32 v113, 1.0, v113
        v_perm_b32 v130, s63, s64, v126
        v_xor_b32 v126, s62, v126
        v_perm_b32 v126, s65, s66, v126
        v_xor_b32 v126, v126, v130
        v_perm_b32 v130, s63, s64, v127
        v_xor_b32 v127, s62, v127
        v_perm_b32 v127, s65, s66, v127
        v_xor_b32 v127, v127, v130
        v_perm_b32 v130, s63, s64, v128
        v_xor_b32 v128, s62, v128
        v_perm_b32 v128, s65, s66, v128
        v_xor_b32 v128, v128, v130
        v_perm_b32 v130, s63, s64, v129
        v_xor_b32 v129, s62, v129
        v_perm_b32 v129, s65, s66, v129
        v_xor_b32 v129, v129, v130
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[178:179], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[182:183], v[128:129], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v168, v32 :: v_dual_mul_f32 v33, v169, v33
        v_dual_mul_f32 v34, v170, v34 :: v_dual_mul_f32 v35, v171, v35
        v_dual_mul_f32 v36, v172, v36 :: v_dual_mul_f32 v37, v173, v37
        v_dual_mul_f32 v38, v174, v38 :: v_dual_mul_f32 v39, v175, v39
        v_dual_fmac_f32 v48, v32, v113 :: v_dual_fmac_f32 v49, v33, v113
        v_dual_fmac_f32 v50, v34, v113 :: v_dual_fmac_f32 v51, v35, v113
        v_dual_fmac_f32 v52, v36, v113 :: v_dual_fmac_f32 v53, v37, v113
        v_dual_fmac_f32 v54, v38, v113 :: v_dual_fmac_f32 v55, v39, v113
        global_load_dwordx2 v[108:109], v1, s[4:5] offset:35
        global_load_u8 v110, v2, s[4:5] offset:34
        global_load_dwordx2 v[111:112], v1, s[28:29] offset:35
        global_load_u8 v113, v2, s[28:29] offset:34
        global_load_dwordx4 v[168:171], v4, s[32:33] offset:2176
        global_load_dwordx4 v[172:175], v4, s[32:33] offset:2192
        global_load_dwordx4 v[176:179], v3, s[32:33] offset:2240
        global_load_dwordx4 v[180:183], v3, s[32:33] offset:2752
        s_wait_loadcnt 0x1c
        s_wait_loadcnt 0x18
        v_subrev_nc_u32 v116, 128, v116
        v_and_b32 v120, s61, v114
        v_lshrrev_b32 v114, 4, v114
        v_and_b32 v122, s61, v114
        v_and_b32 v121, s61, v115
        v_lshrrev_b32 v115, 4, v115
        v_and_b32 v123, s61, v115
        v_ldexp_f32 v116, 1.0, v116
        v_perm_b32 v124, s63, s64, v120
        v_xor_b32 v120, s62, v120
        v_perm_b32 v120, s65, s66, v120
        v_xor_b32 v120, v120, v124
        v_perm_b32 v124, s63, s64, v121
        v_xor_b32 v121, s62, v121
        v_perm_b32 v121, s65, s66, v121
        v_xor_b32 v121, v121, v124
        v_perm_b32 v124, s63, s64, v122
        v_xor_b32 v122, s62, v122
        v_perm_b32 v122, s65, s66, v122
        v_xor_b32 v122, v122, v124
        v_perm_b32 v124, s63, s64, v123
        v_xor_b32 v123, s62, v123
        v_perm_b32 v123, s65, s66, v123
        v_xor_b32 v123, v123, v124
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[196:197], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[198:199], v[122:123], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v184, v32 :: v_dual_mul_f32 v33, v185, v33
        v_dual_mul_f32 v34, v186, v34 :: v_dual_mul_f32 v35, v187, v35
        v_dual_mul_f32 v36, v188, v36 :: v_dual_mul_f32 v37, v189, v37
        v_dual_mul_f32 v38, v190, v38 :: v_dual_mul_f32 v39, v191, v39
        v_dual_fmac_f32 v16, v32, v116 :: v_dual_fmac_f32 v17, v33, v116
        v_dual_fmac_f32 v18, v34, v116 :: v_dual_fmac_f32 v19, v35, v116
        v_dual_fmac_f32 v20, v36, v116 :: v_dual_fmac_f32 v21, v37, v116
        v_dual_fmac_f32 v22, v38, v116 :: v_dual_fmac_f32 v23, v39, v116
        v_subrev_nc_u32 v119, 128, v119
        v_and_b32 v126, s61, v117
        v_lshrrev_b32 v117, 4, v117
        v_and_b32 v128, s61, v117
        v_and_b32 v127, s61, v118
        v_lshrrev_b32 v118, 4, v118
        v_and_b32 v129, s61, v118
        v_ldexp_f32 v119, 1.0, v119
        v_perm_b32 v130, s63, s64, v126
        v_xor_b32 v126, s62, v126
        v_perm_b32 v126, s65, s66, v126
        v_xor_b32 v126, v126, v130
        v_perm_b32 v130, s63, s64, v127
        v_xor_b32 v127, s62, v127
        v_perm_b32 v127, s65, s66, v127
        v_xor_b32 v127, v127, v130
        v_perm_b32 v130, s63, s64, v128
        v_xor_b32 v128, s62, v128
        v_perm_b32 v128, s65, s66, v128
        v_xor_b32 v128, v128, v130
        v_perm_b32 v130, s63, s64, v129
        v_xor_b32 v129, s62, v129
        v_perm_b32 v129, s65, s66, v129
        v_xor_b32 v129, v129, v130
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[196:197], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[198:199], v[128:129], v[32:39] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v184, v32 :: v_dual_mul_f32 v33, v185, v33
        v_dual_mul_f32 v34, v186, v34 :: v_dual_mul_f32 v35, v187, v35
        v_dual_mul_f32 v36, v188, v36 :: v_dual_mul_f32 v37, v189, v37
        v_dual_mul_f32 v38, v190, v38 :: v_dual_mul_f32 v39, v191, v39
        v_dual_fmac_f32 v48, v32, v119 :: v_dual_fmac_f32 v49, v33, v119
        v_dual_fmac_f32 v50, v34, v119 :: v_dual_fmac_f32 v51, v35, v119
        v_dual_fmac_f32 v52, v36, v119 :: v_dual_fmac_f32 v53, v37, v119
        v_dual_fmac_f32 v54, v38, v119 :: v_dual_fmac_f32 v55, v39, v119
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:52
        global_load_u8 v116, v2, s[4:5] offset:51
        global_load_dwordx2 v[117:118], v1, s[28:29] offset:52
        global_load_u8 v119, v2, s[28:29] offset:51
        s_sub_u32 s40, s40, 1
        s_sub_u32 s42, 68, s44
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 68
        s_wait_alu 0xfffe
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
        s_cmp_eq_u32 s40, 0
        s_cbranch_scc0 .Lturn1
.Lstore:
        // the last turn's loads land in registers the stores use
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_lshl_b32 s28, s27, 7
        s_add_u32 s8, s8, s28
        s_addc_u32 s9, s9, 0
        v_and_b32 v5, 15, v0
        v_lshlrev_b32 v5, 2, v5
        v_lshrrev_b32 v6, 4, v0
        v_lshlrev_b32 v6, 3, v6
        v_mul_u32_u24 v7, s17, v6
        v_add_nc_u32 v5, v5, v7
        // v5 the lane's place in its token's row, v6 the token
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v16, s[8:9] offset:0
        global_store_dword v5, v48, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v17, s[8:9] offset:0
        global_store_dword v5, v49, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v18, s[8:9] offset:0
        global_store_dword v5, v50, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v19, s[8:9] offset:0
        global_store_dword v5, v51, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v20, s[8:9] offset:0
        global_store_dword v5, v52, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v21, s[8:9] offset:0
        global_store_dword v5, v53, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v22, s[8:9] offset:0
        global_store_dword v5, v54, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v23, s[8:9] offset:0
        global_store_dword v5, v55, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s49, 16
        s_cbranch_scc1 .Ldone
        v_add_nc_u32 v6, 9, v6
        s_mul_i32 s28, s17, 9
        v_add_nc_u32 v5, s28, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v24, s[8:9] offset:0
        global_store_dword v5, v56, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v25, s[8:9] offset:0
        global_store_dword v5, v57, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v26, s[8:9] offset:0
        global_store_dword v5, v58, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v27, s[8:9] offset:0
        global_store_dword v5, v59, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v28, s[8:9] offset:0
        global_store_dword v5, v60, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v29, s[8:9] offset:0
        global_store_dword v5, v61, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v30, s[8:9] offset:0
        global_store_dword v5, v62, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v31, s[8:9] offset:0
        global_store_dword v5, v63, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
.Ldone:
        s_endpgm
